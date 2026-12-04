import json
from pathlib import Path

import pandas as pd

from prediction.evaluate_model import evaluate_predictions
from prediction.predict_rainfall import predict_rainfall
from prediction.train_model import (
    chronological_train_test_split,
    prepare_rainfall_features,
    train_rainfall_model,
)


def prediction_frame():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=30),
            "city": ["Bengaluru"] * 30,
            "temperature": [20 + index * 0.1 for index in range(30)],
            "temperature_min": [15 + index * 0.1 for index in range(30)],
            "temperature_max": [25 + index * 0.1 for index in range(30)],
            "humidity": [50 + index for index in range(30)],
            "wind_speed": [3 + index * 0.05 for index in range(30)],
            "rainfall": [float(index % 5) for index in range(30)],
        }
    )


def test_lag_features_are_generated():
    prepared = prepare_rainfall_features(prediction_frame())

    assert "rainfall_lag_1" in prepared.columns
    assert "rainfall_lag_7" in prepared.columns
    assert len(prepared) == 23


def test_model_training_evaluation_and_prediction(tmp_path):
    model_path = tmp_path / "rainfall.joblib"
    metrics_path = tmp_path / "metrics.json"

    model, metrics = train_rainfall_model(
        prediction_frame(),
        model_output=model_path,
        metrics_output=metrics_path,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()
    assert metrics.mae >= 0
    assert metrics.rmse >= 0
    saved_metrics = json.loads(metrics_path.read_text())
    assert saved_metrics["feature_columns"][0] == "city"
    assert saved_metrics["testing_date_range"][0] > saved_metrics["training_date_range"][1]
    assert saved_metrics["baseline_mae"] >= 0
    assert saved_metrics["cross_validation_mae"] >= 0
    assert saved_metrics["baseline_cross_validation_mae"] >= 0
    assert saved_metrics["selected_candidate"]

    features = {
        "city": "Bengaluru",
        "temperature": 23.0,
        "humidity": 70.0,
        "wind_speed": 4.0,
        "rainfall_lag_1": 2.0,
        "rainfall_lag_2": 1.0,
        "rainfall_lag_3": 3.0,
        "rainfall_lag_7": 1.0,
        "rainfall_prev7_mean": 1.5,
        "rainfall_prev7_median": 1.0,
        "month": 1,
        "day_of_year": 31,
        "season_sin": 0.5,
        "season_cos": 0.5,
    }
    prediction = predict_rainfall(features, model_path=model_path)
    assert prediction >= 0


def test_chronological_split_keeps_each_date_in_only_one_partition():
    dataframe = pd.DataFrame(
        {
            "date": list(pd.date_range("2024-01-01", periods=20).repeat(2)),
            "city": ["Bengaluru", "Delhi"] * 20,
        }
    )

    train, test = chronological_train_test_split(dataframe, test_fraction=0.25)

    assert train["date"].max() < test["date"].min()
    assert set(train["city"]) == {"Bengaluru", "Delhi"}
    assert set(test["city"]) == {"Bengaluru", "Delhi"}


def test_evaluate_predictions_calculates_metrics():
    metrics = evaluate_predictions([1.0, 2.0, 3.0], [1.0, 1.0, 4.0])

    assert metrics.mae >= 0
    assert metrics.rmse >= 0
