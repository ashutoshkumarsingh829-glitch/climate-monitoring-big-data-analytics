from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import MODEL_METRICS_PATH, MODEL_PATH, PROCESSED_DATA_DIR
from processing.dataset_loader import load_processed_climate_data
from prediction.evaluate_model import evaluate_predictions


FEATURE_COLUMNS = [
    "city",
    "temperature",
    "humidity",
    "wind_speed",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_7",
    "rainfall_prev7_mean",
    "rainfall_prev7_median",
    "month",
    "day_of_year",
    "season_sin",
    "season_cos",
]
NUMERIC_FEATURE_COLUMNS = [column for column in FEATURE_COLUMNS if column != "city"]


def prepare_rainfall_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"date", "city", "temperature", "humidity", "wind_speed", "rainfall"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Missing rainfall model inputs: {', '.join(sorted(missing_columns))}"
        )

    frame = dataframe.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["city"] = frame["city"].astype("string").str.strip()
    if frame.duplicated(["city", "date"]).any():
        raise ValueError("Rainfall model input contains duplicate city/date records")
    for column in ("temperature", "humidity", "wind_speed", "rainfall"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values(["city", "date"], kind="stable")

    rainfall_by_city = frame.groupby("city", sort=False)["rainfall"]
    for lag in (1, 2, 3, 7):
        frame[f"rainfall_lag_{lag}"] = rainfall_by_city.shift(lag)
    previous_rainfall = frame.groupby("city", sort=False)["rainfall"].shift(1)
    previous_by_city = previous_rainfall.groupby(frame["city"], sort=False)
    frame["rainfall_prev7_mean"] = (
        previous_by_city.rolling(7, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    frame["rainfall_prev7_median"] = (
        previous_by_city.rolling(7, min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    frame["month"] = frame["date"].dt.month
    frame["day_of_year"] = frame["date"].dt.dayofyear
    frame["season_sin"] = np.sin(2 * np.pi * frame["day_of_year"] / 365.25)
    frame["season_cos"] = np.cos(2 * np.pi * frame["day_of_year"] / 365.25)
    frame = frame.replace([float("inf"), float("-inf")], np.nan)
    return frame.dropna(subset=FEATURE_COLUMNS + ["rainfall", "date"])


def chronological_train_test_split(
    dataframe: pd.DataFrame,
    test_fraction: float = 0.2,
):
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    frame = dataframe.sort_values("date", kind="stable")
    dates = pd.Index(frame["date"].dropna().sort_values().unique())
    if len(dates) < 2:
        raise ValueError("At least two distinct dates are required for a chronological split")
    split_index = min(max(int(len(dates) * (1 - test_fraction)), 1), len(dates) - 1)
    split_date = dates[split_index]
    train = frame.loc[frame["date"] < split_date]
    test = frame.loc[frame["date"] >= split_date]
    return train, test


def _candidate_estimators() -> dict[str, object]:
    return {
        "random_forest_absolute_error": RandomForestRegressor(
            n_estimators=120,
            random_state=42,
            min_samples_leaf=5,
            n_jobs=-1,
            criterion="absolute_error",
        ),
        "extra_trees_absolute_error": ExtraTreesRegressor(
            n_estimators=120,
            random_state=42,
            min_samples_leaf=3,
            n_jobs=-1,
            criterion="absolute_error",
        ),
        "gradient_boosting_absolute_error": GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=120,
            max_depth=2,
            learning_rate=0.03,
            min_samples_leaf=5,
            random_state=42,
        ),
        "gradient_boosting_huber": GradientBoostingRegressor(
            loss="huber",
            n_estimators=120,
            max_depth=2,
            learning_rate=0.03,
            min_samples_leaf=5,
            random_state=42,
        ),
    }


def _build_pipeline(regressor) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("city", OneHotEncoder(handle_unknown="ignore"), ["city"]),
            ("numeric", "passthrough", NUMERIC_FEATURE_COLUMNS),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("features", preprocessor),
            ("regressor", regressor),
        ]
    )


def _chronological_cross_validation(
    train: pd.DataFrame,
) -> tuple[dict[str, list[float]], list[float]]:
    dates = np.sort(train["date"].dropna().unique())
    if len(dates) < 6:
        raise ValueError(
            "At least six training dates are required for chronological validation"
        )
    split_count = min(4, max(2, len(dates) // 3))
    validation_days = min(30, max(1, len(dates) // (split_count + 2)))
    splitter = TimeSeriesSplit(n_splits=split_count, test_size=validation_days)
    candidate_scores = {
        name: [] for name in _candidate_estimators()
    }
    baseline_scores = []

    for training_indices, validation_indices in splitter.split(dates):
        fold_train_dates = dates[training_indices]
        fold_validation_dates = dates[validation_indices]
        fold_train = train.loc[train["date"].isin(fold_train_dates)]
        fold_validation = train.loc[train["date"].isin(fold_validation_dates)]
        for name, estimator in _candidate_estimators().items():
            pipeline = _build_pipeline(estimator)
            pipeline.fit(fold_train[FEATURE_COLUMNS], fold_train["rainfall"])
            prediction = np.maximum(
                pipeline.predict(fold_validation[FEATURE_COLUMNS]),
                0,
            )
            candidate_scores[name].append(
                float(mean_absolute_error(fold_validation["rainfall"], prediction))
            )
        baseline_scores.append(
            float(
                mean_absolute_error(
                    fold_validation["rainfall"],
                    fold_validation["rainfall_lag_1"],
                )
            )
        )
    return candidate_scores, baseline_scores


def train_rainfall_model(
    dataframe: pd.DataFrame,
    model_output: Path = MODEL_PATH,
    metrics_output: Path = MODEL_METRICS_PATH,
):
    prepared = prepare_rainfall_features(dataframe)
    if len(prepared) < 10:
        raise ValueError("At least 10 usable rows are required to train the model")

    train, test = chronological_train_test_split(prepared)
    cross_validation, baseline_cv_scores = _chronological_cross_validation(train)
    mean_cv_scores = {
        name: float(np.mean(scores)) for name, scores in cross_validation.items()
    }
    selected_name = min(mean_cv_scores, key=mean_cv_scores.get)
    selected_cv_mae = mean_cv_scores[selected_name]
    baseline_cv_mae = float(np.mean(baseline_cv_scores))
    selected_estimator = _candidate_estimators()[selected_name]
    model = _build_pipeline(selected_estimator)
    model.fit(train[FEATURE_COLUMNS], train["rainfall"])
    predictions = np.maximum(model.predict(test[FEATURE_COLUMNS]), 0)
    metrics = evaluate_predictions(test["rainfall"], predictions)
    baseline = evaluate_predictions(test["rainfall"], test["rainfall_lag_1"])

    model_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "model_source": "NASA_POWER_API",
            "selected_candidate": selected_name,
            "cross_validation_mae": selected_cv_mae,
            "baseline_cross_validation_mae": baseline_cv_mae,
            "training_date_range": [
                train["date"].min().date().isoformat(),
                train["date"].max().date().isoformat(),
            ],
            "testing_date_range": [
                test["date"].min().date().isoformat(),
                test["date"].max().date().isoformat(),
            ],
        },
        model_output,
    )
    metrics_output.write_text(
        json.dumps(
            {
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "r2": metrics.r2,
                "baseline_mae": baseline.mae,
                "baseline_rmse": baseline.rmse,
                "baseline_r2": baseline.r2,
                "cross_validation_mae": selected_cv_mae,
                "baseline_cross_validation_mae": baseline_cv_mae,
                "cross_validation_candidate_mae": mean_cv_scores,
                "cross_validation_folds": cross_validation,
                "validated_cv_improvement_over_baseline": (
                    selected_cv_mae < baseline_cv_mae
                ),
                "holdout_mae_improvement_over_baseline": metrics.mae < baseline.mae,
                "selected_candidate": selected_name,
                "training_rows": len(train),
                "testing_rows": len(test),
                "training_date_range": [
                    train["date"].min().date().isoformat(),
                    train["date"].max().date().isoformat(),
                ],
                "testing_date_range": [
                    test["date"].min().date().isoformat(),
                    test["date"].max().date().isoformat(),
                ],
                "evaluation": (
                    "Candidate selected by mean MAE across expanding-window "
                    "chronological folds within the training partition; evaluated "
                    "once on the later untouched chronological holdout. Same-day "
                    "observed weather and previous rainfall are inputs, so this is "
                    "an observation-based estimate, not an advance forecast."
                ),
                "feature_columns": FEATURE_COLUMNS,
                "source_counts": (
                    {
                        str(source): int(count)
                        for source, count in dataframe["data_source"]
                        .value_counts()
                        .items()
                    }
                    if "data_source" in dataframe
                    else {"UNKNOWN": len(dataframe)}
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return model, metrics


def load_processed_csv_files(directory: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    dataframe = load_processed_climate_data(directory)
    if dataframe.empty:
        raise FileNotFoundError(f"No processed CSV files found in {directory}")
    return dataframe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train rainfall estimator")
    parser.add_argument("--input-dir", type=Path, default=PROCESSED_DATA_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataframe = load_processed_csv_files(args.input_dir)
    _, metrics = train_rainfall_model(dataframe)
    print(
        f"Trained rainfall estimator: MAE={metrics.mae:.3f}, "
        f"RMSE={metrics.rmse:.3f}, R2={metrics.r2:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
