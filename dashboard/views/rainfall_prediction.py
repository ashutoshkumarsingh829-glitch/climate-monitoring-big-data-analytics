import json

import pandas as pd
import streamlit as st

from config.settings import MODEL_METRICS_PATH, MODEL_PATH
from dashboard.data_summary import format_date_coverage, prepare_climate_dataframe
from prediction.predict_rainfall import predict_rainfall
from prediction.train_model import prepare_rainfall_features
from visualization.charts import bar_chart


def render(
    dataframe: pd.DataFrame,
    history_dataframe: pd.DataFrame | None = None,
) -> None:
    st.title("Rainfall Estimation")
    st.caption(
        "An observation-based estimate. The input date, city and weather selection "
        "follows the shared dashboard filters."
    )
    if dataframe.empty:
        st.info("No observations match the selected cities and date range.")
        return

    st.info(
        "This model estimates same-day rainfall from supplied same-day weather "
        "observations and previous rainfall. It is not a future-weather forecast: "
        "future temperature, humidity and wind observations are unavailable."
    )
    if not MODEL_METRICS_PATH.is_file() or not MODEL_PATH.is_file():
        st.warning(
            "The trained NASA POWER estimator or its evaluation metrics are "
            "unavailable. No rainfall estimate is shown."
        )
        return
    try:
        metrics = json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        st.error(f"Could not read model evaluation metrics: {error}")
        return

    selected = prepare_climate_dataframe(dataframe)
    history = prepare_climate_dataframe(
        history_dataframe if history_dataframe is not None else dataframe
    )
    model_sources = set(metrics.get("source_counts", {}))
    if "data_source" in history and model_sources:
        history = history.loc[history["data_source"].isin(model_sources)].copy()
    if history.empty:
        st.warning(
            "No historical observations from the estimator's training source "
            f"({', '.join(sorted(model_sources))}) are available."
        )
        return
    if "data_source" in selected and model_sources:
        selected = selected.loc[selected["data_source"].isin(model_sources)].copy()
    if selected.empty:
        st.warning(
            "The selected filters contain no observations from the estimator's "
            f"training source ({', '.join(sorted(model_sources))})."
        )
        return

    prepared = prepare_rainfall_features(history)
    if prepared.empty:
        st.warning(
            "There are not enough sequential observations to create the model's "
            "weather and prior-rainfall inputs."
        )
        return
    filter_start = dataframe.attrs.get("filter_start_date")
    filter_end = dataframe.attrs.get("filter_end_date")
    filter_cities = dataframe.attrs.get("filter_cities")
    if filter_start and filter_end:
        prepared = prepared.loc[
            prepared["date"].between(
                pd.Timestamp(filter_start),
                pd.Timestamp(filter_end) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1),
            )
        ]
    if filter_cities is not None:
        prepared = prepared.loc[prepared["city"].isin(filter_cities)]
    if prepared.empty:
        st.info(
            "No selected observations have the complete prior-day rainfall history "
            "needed by this estimator."
        )
        return

    summary = {
        "records": len(selected),
        "city_count": selected["city"].nunique() if "city" in selected else 0,
        "date_start": (
            pd.to_datetime(selected["date"], errors="coerce").min()
            if "date" in selected
            else None
        ),
        "date_end": (
            pd.to_datetime(selected["date"], errors="coerce").max()
            if "date" in selected
            else None
        ),
    }
    if summary["date_start"] is not None and pd.notna(summary["date_start"]):
        date_coverage = format_date_coverage(
            summary["date_start"],
            summary["date_end"],
        )
    else:
        date_coverage = "Unavailable"
    st.caption(
        f"Filtered model-source observations: {summary['records']:,} across "
        f"{summary['city_count']} cities · {date_coverage}."
    )

    cities = sorted(prepared["city"].dropna().astype(str).unique())
    city = st.selectbox("City", cities)
    city_records = prepared.loc[prepared["city"] == city].sort_values("date")
    date_values = city_records["date"].dt.strftime("%Y-%m-%d").tolist()
    if not date_values:
        st.info("No complete model inputs are available for this city.")
        return
    selected_date = st.selectbox(
        "Observed date",
        date_values,
        index=len(date_values) - 1,
        help="Choose a selected date with observed weather and rainfall lag inputs.",
    )
    observation = city_records.loc[
        city_records["date"].dt.strftime("%Y-%m-%d") == selected_date
    ].iloc[0]
    feature_columns = metrics.get("feature_columns", [])
    features = {
        column: (
            str(observation[column])
            if column == "city"
            else float(observation[column])
        )
        for column in feature_columns
    }
    try:
        estimate = predict_rainfall(features)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not estimate rainfall: {error}")
        return

    observed_rainfall = float(observation["rainfall"])
    absolute_error = abs(estimate - observed_rainfall)
    result_columns = st.columns(3)
    result_columns[0].metric("Estimated rainfall", f"{estimate:.2f} mm")
    result_columns[1].metric("Observed rainfall", f"{observed_rainfall:.2f} mm")
    result_columns[2].metric("Absolute error for this date", f"{absolute_error:.2f} mm")
    st.caption(
        f"{city} · {selected_date} · estimate uses observed same-day weather and "
        "recorded rainfall lags. This single-day error is not model performance."
    )
    estimate_chart = pd.DataFrame(
        {
            "estimate_type": ["Model estimate", "Observed"],
            "rainfall": [estimate, observed_rainfall],
        }
    )
    st.plotly_chart(
        bar_chart(
            estimate_chart,
            "estimate_type",
            "rainfall",
            color="estimate_type",
            title="Estimated versus observed rainfall (mm)",
        ),
        use_container_width=True,
    )

    st.subheader("Untouched chronological holdout performance")
    score_columns = st.columns(3)
    score_columns[0].metric("Model MAE", f"{metrics['mae']:.2f} mm")
    score_columns[1].metric("Model RMSE", f"{metrics['rmse']:.2f} mm")
    score_columns[2].metric("Model R²", f"{metrics['r2']:.3f}")
    baseline_columns = st.columns(3)
    baseline_columns[0].metric(
        "Previous-day baseline MAE",
        f"{metrics['baseline_mae']:.2f} mm",
    )
    baseline_columns[1].metric(
        "Previous-day baseline RMSE",
        f"{metrics['baseline_rmse']:.2f} mm",
    )
    baseline_columns[2].metric(
        "Previous-day baseline R²",
        f"{metrics['baseline_r2']:.3f}",
    )
    st.caption(
        f"Selected estimator: {metrics.get('selected_candidate', 'not recorded')}. "
        f"Expanding-window training-fold MAE: "
        f"{metrics.get('cross_validation_mae', float('nan')):.2f} mm; "
        f"previous-day fold MAE: "
        f"{metrics.get('baseline_cross_validation_mae', float('nan')):.2f} mm. "
        f"Training: {metrics['training_rows']:,} rows "
        f"({metrics['training_date_range'][0]} to {metrics['training_date_range'][1]}); "
        f"holdout: {metrics['testing_rows']:,} rows "
        f"({metrics['testing_date_range'][0]} to {metrics['testing_date_range'][1]})."
    )
    if metrics.get("holdout_mae_improvement_over_baseline"):
        st.info(
            "The selected model's MAE is lower than the persistence baseline on "
            "this untouched holdout only. This does not establish performance on "
            "other years or cities."
        )
    else:
        st.warning(
            "The selected model did not beat the previous-day baseline on holdout "
            "MAE; it should not be presented as a better estimator."
        )
    if not metrics.get("validated_cv_improvement_over_baseline", False):
        st.warning(
            "The selected estimator did not outperform the previous-day baseline "
            "on average across the training folds. Holdout results are therefore "
            "not consistent evidence of a general improvement."
        )

    with st.expander("Model limitations and interpretation"):
        st.markdown(
            """
            - The model estimates same-day rainfall using same-day weather inputs;
              it cannot produce an advance forecast without forecast weather.
            - Candidate selection uses expanding-window chronological folds inside
              the training period. The later chronological holdout is kept separate
              and evaluated once.
            - MAE is mean absolute error in millimetres; RMSE penalizes larger
              misses more; R² describes fit relative to the holdout mean.
            - The checked-in genuine dataset covers one year. Rainfall is
              intermittent and highly skewed, so neither the holdout nor fold
              results establish reliability for another year or city.
            - The selected-date comparison is one record, not a substitute for
              aggregate evaluation.
            """
        )
