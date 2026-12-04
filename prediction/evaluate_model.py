from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class ModelMetrics:
    mae: float
    rmse: float
    r2: float


def evaluate_predictions(actual, predicted) -> ModelMetrics:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(actual_array, predicted_array)))
    return ModelMetrics(
        mae=float(mean_absolute_error(actual_array, predicted_array)),
        rmse=rmse,
        r2=float(r2_score(actual_array, predicted_array)),
    )
