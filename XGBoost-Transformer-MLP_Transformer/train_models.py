from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "FC-B_29155_features.xlsx"
OUTPUT_FILE = BASE_DIR / "test_predictions.csv"
TEST_ROWS = 5831
SPLIT_SEED = 42

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Config:
    d_model: int = 64
    encoder_heads: int = 4
    encoder_layers: int = 2
    graph_heads: int = 4
    k_neighbors: int = 5
    dropout: float = 0.1
    batch_size: int = 512
    epochs: int = 8
    learning_rate: float = 1e-3
    seed: int = 42


class KNNGraphAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, k_neighbors: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.k_neighbors = k_neighbors
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _ = x.shape
        qkv = self.qkv(x).reshape(batch, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(1, 0, 2, 3)
        q, k, v = q.permute(1, 0, 2), k.permute(1, 0, 2), v.permute(1, 0, 2)
        score = q @ k.transpose(-2, -1) / np.sqrt(self.head_dim)
        k_count = min(self.k_neighbors + 1, batch)
        distance = torch.cdist(x, x)
        neighbours = torch.topk(-distance, k=k_count, dim=-1).indices
        adjacency = torch.zeros(batch, batch, dtype=torch.bool, device=x.device)
        adjacency.scatter_(1, neighbours, True)
        adjacency = adjacency | adjacency.transpose(0, 1)
        score = score.masked_fill(~adjacency.unsqueeze(0), -1e9)
        weight = self.dropout(F.softmax(score, dim=-1))
        context = (weight @ v).permute(1, 0, 2).reshape(batch, -1)
        return self.norm(x + self.dropout(self.proj(context)))


class DynamicBranch(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.tokens = 4
        self.token_size = 8
        self.input_proj = nn.ModuleList(
            [nn.Linear(self.token_size, config.d_model) for _ in range(self.tokens)]
        )
        self.block_embedding = nn.Parameter(torch.zeros(1, self.tokens, config.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.encoder_heads,
            dim_feedforward=2 * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.encoder_layers)
        self.knn = KNNGraphAttention(
            config.d_model,
            config.graph_heads,
            config.k_neighbors,
            config.dropout,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.candidate = nn.Linear(config.d_model, config.graph_heads)
        self.gate = nn.Linear(config.d_model, config.graph_heads)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = x.reshape(len(x), self.tokens, self.token_size)
        hidden = torch.stack(
            [projection(tokens[:, index]) for index, projection in enumerate(self.input_proj)],
            dim=1,
        )
        hidden = self.encoder(hidden + self.block_embedding)
        hidden = self.norm(hidden.mean(dim=1))
        hidden = self.knn(hidden)
        candidates = self.candidate(hidden)
        weights = F.softmax(self.gate(hidden), dim=-1)
        residual = torch.sum(weights * candidates, dim=1, keepdim=True)
        return residual, weights


class PhysicsBranch(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(32, 64),
            nn.SiLU(),
            nn.LayerNorm(64),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TransformerOnly(nn.Module):
    def __init__(self, config: Config, feature_count: int):
        super().__init__()
        self.config = config
        self.dynamic = DynamicBranch(config)
        self.register_buffer("x_mean", torch.zeros(feature_count))
        self.register_buffer("x_std", torch.ones(feature_count))
        self.register_buffer("y_mean", torch.zeros(1))
        self.register_buffer("y_std", torch.ones(1))

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> TransformerOnly:
        torch.manual_seed(self.config.seed)
        x_mean = torch.tensor(train_x.mean(axis=0), dtype=torch.float32)
        x_std = torch.tensor(train_x.std(axis=0), dtype=torch.float32)
        x_std[x_std < 1e-8] = 1
        self.x_mean.copy_(x_mean)
        self.x_std.copy_(x_std)
        self.y_mean.fill_(float(train_y.mean()))
        self.y_std.fill_(float(train_y.std() or 1.0))
        x_tensor = torch.tensor(train_x)
        y_tensor = torch.tensor(train_y).reshape(-1, 1)
        optimizer = torch.optim.AdamW(
            self.dynamic.parameters(),
            lr=self.config.learning_rate,
            weight_decay=1e-4,
        )
        generator = torch.Generator().manual_seed(self.config.seed)
        for _ in range(self.config.epochs):
            self.dynamic.train()
            order = torch.randperm(len(x_tensor), generator=generator)
            for start in range(0, len(order), self.config.batch_size):
                index = order[start : start + self.config.batch_size]
                residual, _ = self.dynamic(
                    (x_tensor[index] - self.x_mean) / self.x_std
                )
                prediction = residual * self.y_std + self.y_mean
                loss = F.mse_loss(prediction, y_tensor[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return self

    @torch.no_grad()
    def predict(self, data: np.ndarray) -> np.ndarray:
        self.dynamic.eval()
        residual, _ = self.dynamic((torch.tensor(data) - self.x_mean) / self.x_std)
        return (residual * self.y_std + self.y_mean).numpy().reshape(-1)


class TunnelStrengthModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.dynamic = DynamicBranch(config)
        self.physics = PhysicsBranch(config.dropout)
        self.register_buffer("mwd_mean", torch.zeros(32))
        self.register_buffer("mwd_std", torch.ones(32))
        self.register_buffer("ft_mean", torch.zeros(32))
        self.register_buffer("ft_std", torch.ones(32))
        self.register_buffer("y_mean", torch.zeros(1))
        self.register_buffer("y_std", torch.ones(1))

    def normalize(self, data: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (data - mean) / std

    def forward(self, mwd: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
        residual, _ = self.dynamic(self.normalize(mwd, self.mwd_mean, self.mwd_std))
        physics = self.physics(self.normalize(ft, self.ft_mean, self.ft_std)) * self.y_std + self.y_mean
        return physics + residual

    def fit(self, mwd: np.ndarray, ft: np.ndarray, y: np.ndarray) -> TunnelStrengthModel:
        torch.manual_seed(self.config.seed)
        mwd = np.asarray(mwd, dtype=float)
        ft = np.asarray(ft, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        mwd_mean = np.nanmean(mwd, axis=0)
        mwd_std = np.nanstd(mwd, axis=0)
        mwd_std[mwd_std < 1e-12] = 1.0
        ft_mean = np.nanmean(ft, axis=0)
        ft_std = np.nanstd(ft, axis=0)
        ft_std[ft_std < 1e-12] = 1.0
        mwd = np.where(np.isfinite(mwd), mwd, mwd_mean)
        ft = np.where(np.isfinite(ft), ft, ft_mean)
        self.mwd_mean.copy_(torch.tensor(mwd_mean, dtype=torch.float32))
        self.mwd_std.copy_(torch.tensor(mwd_std, dtype=torch.float32))
        self.ft_mean.copy_(torch.tensor(ft_mean, dtype=torch.float32))
        self.ft_std.copy_(torch.tensor(ft_std, dtype=torch.float32))
        self.y_mean.fill_(float(y.mean()))
        self.y_std.fill_(float(y.std() or 1.0))
        mwd_tensor = torch.tensor(mwd, dtype=torch.float32)
        ft_tensor = torch.tensor(ft, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        physics_optimizer = torch.optim.AdamW(
            self.physics.parameters(),
            lr=self.config.learning_rate,
        )
        for _ in range(self.config.epochs):
            self.physics.train()
            prediction = self.physics(
                self.normalize(ft_tensor, self.ft_mean, self.ft_std)
            ) * self.y_std + self.y_mean
            loss = F.mse_loss(prediction, y_tensor)
            physics_optimizer.zero_grad()
            loss.backward()
            physics_optimizer.step()
        for parameter in self.physics.parameters():
            parameter.requires_grad = False
        self.physics.eval()
        optimizer = torch.optim.AdamW(
            self.dynamic.parameters(),
            lr=self.config.learning_rate,
        )
        generator = torch.Generator().manual_seed(self.config.seed)
        for _ in range(self.config.epochs):
            self.dynamic.train()
            order = torch.randperm(len(mwd_tensor), generator=generator)
            for start in range(0, len(order), self.config.batch_size):
                index = order[start : start + self.config.batch_size]
                loss = F.mse_loss(self(mwd_tensor[index], ft_tensor[index]), y_tensor[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.eval()
        return self

    @torch.no_grad()
    def predict(self, mwd: np.ndarray, ft: np.ndarray) -> np.ndarray:
        mwd = np.where(np.isfinite(mwd), mwd, self.mwd_mean.numpy())
        ft = np.where(np.isfinite(ft), ft, self.ft_mean.numpy())
        prediction = self(
            torch.tensor(mwd, dtype=torch.float32),
            torch.tensor(ft, dtype=torch.float32),
        )
        return prediction.numpy().reshape(-1)


def main() -> None:
    frame = pd.read_excel(DATA_FILE, sheet_name="Data")
    feature_columns = [
        column
        for column in frame.columns
        if column.startswith(("F_K", "T_K", "dF_K", "dT_K"))
    ]
    features = frame[feature_columns].to_numpy(np.float32)
    target = frame["Rc"].to_numpy(np.float32)
    train_rows, test_rows = train_test_split(
        np.arange(len(frame)),
        test_size=TEST_ROWS,
        random_state=SPLIT_SEED,
        shuffle=True,
    )

    xgb = XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=175,
        max_depth=3,
        learning_rate=0.05,
        base_score=60.8,
        tree_method="hist",
        random_state=42,
        n_jobs=8,
    )
    xgb.fit(features[train_rows], target[train_rows])
    xgb_prediction = xgb.predict(features[test_rows])

    seed_everything(44)
    transformer = TransformerOnly(
        Config(dropout=0.1678, epochs=8, learning_rate=1e-3, seed=44),
        feature_count=features.shape[1],
    )
    transformer.fit(features[train_rows], target[train_rows])
    transformer_prediction = transformer.predict(features[test_rows])

    seed_everything(45)
    mlp_transformer = TunnelStrengthModel(
        Config(dropout=0.112, epochs=11, learning_rate=1e-3, seed=45)
    )
    mlp_transformer.fit(
        features[train_rows],
        features[train_rows],
        target[train_rows],
    )
    mlp_transformer_prediction = mlp_transformer.predict(
        features[test_rows],
        features[test_rows],
    )

    pd.DataFrame(
        {
            "actual": target[test_rows],
            "XGBoost": xgb_prediction,
            "Transformer": transformer_prediction,
            "MLP_Transformer": mlp_transformer_prediction,
        }
    ).to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()
