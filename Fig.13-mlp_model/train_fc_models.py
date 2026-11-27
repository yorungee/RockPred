"""Train and evaluate the FC-A and FC-B 

Required files in this directory:
    FC-A_features.xlsx
    FC-B_features.xlsx

Each feature workbook contains one data sheet with model inputs and the Rc
. The train/test split is generated deterministically from random seed 42.

Dependencies:
    numpy, pandas, scikit-learn, matplotlib, openpyxl

Usage:
    python train_fc_models.py
    python train_fc_models.py --combination FC-A
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "MLP_outputs"
TEST_ROWS = 2807
RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelConfig:
    data_file: str
    hidden_layers: tuple[int, ...]
    learning_rate: float
    feature_count: int


CONFIGS = {
    "FC-A": ModelConfig(
        data_file="FC-A_features.xlsx",
        hidden_layers=(25, 26, 20),
        learning_rate=1.07e-3,
        feature_count=10,
    ),
    "FC-B": ModelConfig(
        data_file="FC-B_features.xlsx",
        hidden_layers=(26, 24, 29, 32, 40),
        learning_rate=4.03e-4,
        feature_count=32,
    ),
}


def load_inputs(
    config: ModelConfig,
) -> pd.DataFrame:
    data_path = BASE_DIR / config.data_file
    if not data_path.exists():
        raise FileNotFoundError(f"Missing feature workbook: {data_path}")

    features = pd.read_excel(data_path, sheet_name=0)
    if features.shape[1] - 2 != config.feature_count:
        raise ValueError(
            f"Expected {config.feature_count} feature columns, "
            f"found {features.shape[1] - 2} in {data_path.name}"
        )
    if "Rc" not in features.columns:
        raise ValueError(f"Target column Rc is missing from {data_path.name}")
    return features


def origin_metrics(
    true_value: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    # Origin fit used for the manuscript: y = a + b*x with b fixed to 1.
    intercept = float(np.mean(predicted - true_value))
    residual = predicted - (intercept + true_value)
    r_square = float(
        1
        - np.sum(residual**2)
        / np.sum((predicted - predicted.mean()) ** 2)
    )
    return {
        "intercept": intercept,
        "slope": 1.0,
        "R2_origin": r_square,
        "Pearson_r": float(np.corrcoef(true_value, predicted)[0, 1]),
    }


def save_results(
    result_path: Path,
    full_result: pd.DataFrame,
    metrics: dict[str, float | int | str | list[int]],
) -> None:
    workbook = Workbook()
    results_sheet = workbook.active
    results_sheet.title = "Results"
    results_sheet.cell(1, 1, True)
    results_sheet.cell(1, 2, "predict")
    for row_index, row in enumerate(full_result.itertuples(index=False), start=2):
        results_sheet.cell(row_index, 1, float(row[1]))
        results_sheet.cell(row_index, 2, float(row[2]))

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(name="Arial", size=11, bold=True, color="17365D")
    thin_gray = Side(style="thin", color="A6A6A6")
    for cell in results_sheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = Border(
            left=thin_gray,
            right=thin_gray,
            top=thin_gray,
            bottom=thin_gray,
        )
    for row in results_sheet.iter_rows(min_row=2, min_col=1, max_col=2):
        for cell in row:
            cell.number_format = "0.00000"
            cell.alignment = Alignment(horizontal="right")
    results_sheet.column_dimensions["A"].width = 18
    results_sheet.column_dimensions["B"].width = 18
    results_sheet.freeze_panes = "A2"
    results_sheet.sheet_view.showGridLines = False

    metrics_sheet = workbook.create_sheet("Metrics")
    metrics_sheet.append(["Metric", "Value"])
    for key, value in metrics.items():
        rendered = ", ".join(map(str, value)) if isinstance(value, list) else value
        metrics_sheet.append([key, rendered])
    metrics_sheet.column_dimensions["A"].width = 36
    metrics_sheet.column_dimensions["B"].width = 28
    for cell in metrics_sheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")
    metrics_sheet.sheet_view.showGridLines = False
    workbook.save(result_path)


def train_combination(
    combination: str,
) -> tuple[pd.DataFrame, dict[str, float | int | str | list[int]]]:
    config = CONFIGS[combination]
    features = load_inputs(config)
    train_rows, test_rows = train_test_split(
        np.arange(len(features)),
        test_size=TEST_ROWS,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    train_rows = np.sort(train_rows)
    if test_rows.size != TEST_ROWS:
        raise ValueError(
            f"Expected {TEST_ROWS} test rows, found {test_rows.size}"
        )

    x = features.loc[:, ~features.columns.isin(["Identifier", "Rc"])]
    x = x.to_numpy(dtype=float)
    y = features["Rc"].to_numpy(dtype=float)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(x[train_rows])
    x_test = x_scaler.transform(x[test_rows])
    y_train = y_scaler.fit_transform(y[train_rows, None]).ravel()

    model = MLPRegressor(
        hidden_layer_sizes=config.hidden_layers,
        activation="relu",
        solver="adam",
        batch_size=64,
        learning_rate_init=config.learning_rate,
        max_iter=1200,
        tol=1e-8,
        n_iter_no_change=200,
        shuffle=True,
        random_state=42,
        early_stopping=False,
    )
    model.fit(x_train, y_train)
    prediction = y_scaler.inverse_transform(
        model.predict(x_test)[:, None]
    ).ravel()
    test_true = y[test_rows]
    test_result = pd.DataFrame(
        {
            "Identifier": features.iloc[test_rows]["Identifier"].to_numpy(),
            "True": test_true,
            "predict": prediction,
        }
    )
    metrics: dict[str, float | int | str | list[int]] = {
        "combination": combination,
        "input_features": config.feature_count,
        "hidden_layers": list(config.hidden_layers),
        "learning_rate": config.learning_rate,
        "optimizer": "Adam",
        "batch_size": 64,
        "epochs": int(model.n_iter_),
        "random_seed": 42,
        "train_rows": int(train_rows.size),
        "test_rows": int(test_rows.size),
        "test_MAE": float(mean_absolute_error(test_true, prediction)),
        "test_RMSE": float(mean_squared_error(test_true, prediction) ** 0.5),
        "test_standard_R2": float(r2_score(test_true, prediction)),
        **origin_metrics(test_true, prediction),
    }
    return test_result, metrics

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--combination",
        choices=["FC-A", "FC-B", "both"],
        default="both",
    )
    args = parser.parse_args()
    combinations = ["FC-A", "FC-B"] if args.combination == "both" else [args.combination]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    summaries = {}
    for combination in combinations:
        test_result, metrics = train_combination(combination)
        save_results(
            OUTPUT_DIR / f"{combination}_results.xlsx",
            test_result,
            metrics,
        )
        all_results[combination] = (test_result, metrics)
        summaries[combination] = metrics
        printable = {
            key: value
            for key, value in metrics.items()
            if key
            in {
                "combination",
                "input_features",
                "hidden_layers",
                "test_MAE",
                "test_RMSE",
                "R2_origin",
            }
        }
        print(json.dumps(printable, ensure_ascii=False))

    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
