from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from config.settings import MODEL_PATH


def predict_rainfall(
    historical_features: dict,
    model_path: Path = MODEL_PATH,
) -> float:
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"Trained rainfall model not found: {model_path}. Train the model first."
        )

    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    missing = sorted(set(feature_columns).difference(historical_features))
    if missing:
        raise ValueError(f"Missing prediction features: {', '.join(missing)}")

    frame = pd.DataFrame(
        [{column: historical_features[column] for column in feature_columns}]
    )
    if "city" in frame and not str(frame.iloc[0]["city"]).strip():
        raise ValueError("Prediction city must not be empty")
    numeric_columns = [column for column in feature_columns if column != "city"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[numeric_columns].isna().any().any():
        raise ValueError("Prediction features must contain valid numeric values")
    prediction = float(model.predict(frame)[0])
    return max(prediction, 0.0)
