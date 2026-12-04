import pandas as pd
import streamlit as st

from dashboard.data_summary import (
    format_date_coverage,
    prepare_climate_dataframe,
    summarize_climate_dataframe,
)
from processing.climate_analysis import (
    city_climate_comparison,
    correlation_matrix,
    detect_rainfall_anomalies,
    detect_temperature_anomalies,
    temperature_variation_by_city,
)
from visualization.charts import bar_chart, heatmap, line_chart


SEASON_MONTHS = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}
SEASON_ORDER = list(SEASON_MONTHS)


def render(dataframe: pd.DataFrame) -> None:
    st.title("Climate Analytics")
    st.caption(
        "Compare annual cycles, city-level climate summaries, observed variable "
        "relationships and statistical rainfall outliers."
    )
    if dataframe.empty:
        st.warning("No climate records are available.")
        return

    frame = prepare_climate_dataframe(dataframe)
    if not {"date", "city"}.issubset(frame.columns):
        st.error("Climate analytics require date and city fields.")
        return
    frame = frame.dropna(subset=["date", "city"])
    summary = summarize_climate_dataframe(frame)
    st.caption(
        f"{summary['records']:,} daily observations · {summary['city_count']} cities · "
        f"{format_date_coverage(summary['date_start'], summary['date_end'])}."
    )

    st.subheader("Monthly patterns")
    frame["month_start"] = frame["date"].dt.to_period("M").dt.start_time
    aggregations = {}
    if "temperature" in frame:
        aggregations["temperature"] = ("temperature", "mean")
    if "humidity" in frame:
        aggregations["humidity"] = ("humidity", "mean")
    if "rainfall" in frame:
        aggregations["rainfall"] = (
            "rainfall",
            lambda values: values.sum(min_count=1),
        )
    if aggregations:
        monthly = (
            frame.groupby(["city", "month_start"], as_index=False)
            .agg(**aggregations)
            .sort_values(["month_start", "city"])
        )
        monthly_columns = st.columns(3)
        if "temperature" in monthly and monthly["temperature"].notna().any():
            monthly_columns[0].plotly_chart(
                line_chart(
                    monthly,
                    "month_start",
                    "temperature",
                    color="city",
                    title="Monthly mean temperature (°C)",
                ),
                use_container_width=True,
            )
        if "humidity" in monthly and monthly["humidity"].notna().any():
            monthly_columns[1].plotly_chart(
                line_chart(
                    monthly,
                    "month_start",
                    "humidity",
                    color="city",
                    title="Monthly mean relative humidity (%)",
                ),
                use_container_width=True,
            )
        if "rainfall" in monthly and monthly["rainfall"].notna().any():
            monthly_columns[2].plotly_chart(
                line_chart(
                    monthly,
                    "month_start",
                    "rainfall",
                    color="city",
                    title="Monthly rainfall total (mm)",
                ),
                use_container_width=True,
            )
        st.caption(
            "Monthly temperature and humidity are daily means; monthly rainfall is "
            "the sum of daily measurements. These describe the available dates, "
            "not long-term climate normals."
        )

    st.subheader("Seasonal comparison")
    st.caption(
        "Meteorological quarters: DJF (Dec–Feb), MAM (Mar–May), "
        "JJA (Jun–Aug), and SON (Sep–Nov)."
    )
    frame["season"] = pd.Categorical(
        frame["date"].dt.month.map(
            {
                month: season
                for season, months in SEASON_MONTHS.items()
                for month in months
            }
        ),
        categories=SEASON_ORDER,
        ordered=True,
    )
    seasonal_aggregations = {}
    if "temperature" in frame:
        seasonal_aggregations["temperature"] = ("temperature", "mean")
    if "rainfall" in frame:
        seasonal_aggregations["rainfall"] = (
            "rainfall",
            lambda values: values.sum(min_count=1),
        )
    if seasonal_aggregations:
        frame["season_year"] = frame["date"].dt.year + frame["date"].dt.month.eq(12)
        season_by_year = frame.groupby(
            ["city", "season_year", "season"],
            as_index=False,
            observed=True,
        ).agg(**seasonal_aggregations)
        seasonal = (
            season_by_year.groupby(["city", "season"], as_index=False, observed=True)
            .mean(numeric_only=True)
            .sort_values(["season", "city"])
        )
        seasonal_columns = st.columns(2)
        if "temperature" in seasonal and seasonal["temperature"].notna().any():
            seasonal_columns[0].plotly_chart(
                bar_chart(
                    seasonal,
                    "season",
                    "temperature",
                    color="city",
                    title="Seasonal mean temperature (°C)",
                ),
                use_container_width=True,
            )
        if "rainfall" in seasonal and seasonal["rainfall"].notna().any():
            seasonal_columns[1].plotly_chart(
                bar_chart(
                    seasonal,
                    "season",
                    "rainfall",
                    color="city",
                    title="Seasonal rainfall total (mm)",
                ),
                use_container_width=True,
            )
        st.caption(
            "Each bar is the mean of the observed city-season totals across "
            "available years. December is grouped with the following January–"
            "February for DJF. Partial seasons are not extrapolated."
        )

    st.subheader("City comparison")
    comparison = city_climate_comparison(frame)
    temperature_variation = temperature_variation_by_city(frame)
    if "temperature_std_dev" in temperature_variation:
        comparison = comparison.merge(
            temperature_variation[["city", "temperature_std_dev"]],
            on="city",
            how="left",
        )
    if not temperature_variation.empty:
        st.markdown("**Observed temperature range by city**")
        st.caption(
            "Range is the highest minus lowest observed daily mean temperature "
            "within the selected dates; it is sensitive to coverage and outliers. "
            "The sample standard deviation is shown separately."
        )
        range_chart, deviation_chart = st.columns(2)
        range_chart.plotly_chart(
            bar_chart(
                temperature_variation,
                "city",
                "temperature_range",
                color="city",
                title="Observed daily mean temperature range by city (°C)",
            ),
            use_container_width=True,
        )
        deviation_chart.plotly_chart(
            bar_chart(
                temperature_variation,
                "city",
                "temperature_std_dev",
                color="city",
                title="Sample temperature standard deviation by city (°C)",
            ),
            use_container_width=True,
        )
        st.dataframe(
            temperature_variation.round(2),
            use_container_width=True,
            hide_index=True,
            column_config={
                "minimum_temperature": st.column_config.NumberColumn(
                    "Lowest observed mean (°C)", format="%.2f"
                ),
                "maximum_temperature": st.column_config.NumberColumn(
                    "Highest observed mean (°C)", format="%.2f"
                ),
                "temperature_range": st.column_config.NumberColumn(
                    "Observed range (°C)", format="%.2f"
                ),
                "temperature_std_dev": st.column_config.NumberColumn(
                    "Sample standard deviation (°C)", format="%.2f"
                ),
                "temperature_observations": st.column_config.NumberColumn(
                    "Valid temperature observations"
                ),
            },
        )
    metrics = [
        ("average_temperature", "Mean temperature by city"),
        ("average_humidity", "Mean humidity by city"),
        ("total_rainfall", "Accumulated rainfall by city"),
        ("temperature_std_dev", "Sample temperature standard deviation by city"),
    ]
    available_metrics = [
        (column, title)
        for column, title in metrics
        if column in comparison and comparison[column].notna().any()
    ]
    if available_metrics:
        comparison_columns = st.columns(len(available_metrics))
        for column, (metric, title) in zip(comparison_columns, available_metrics):
            column.plotly_chart(
                bar_chart(
                    comparison,
                    "city",
                    metric,
                    color="city",
                    title=title,
                ),
                use_container_width=True,
            )
    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Climate-variable correlations")
    st.caption(
        "Pearson correlations across daily observations measure linear association, "
        "not causation. The pooled view combines city-days; select a city to inspect "
        "its own observations."
    )
    numeric_columns = [
        column
        for column in ("temperature", "humidity", "wind_speed", "rainfall")
        if column in frame and frame[column].notna().any()
    ]
    if len(numeric_columns) >= 2:
        city_options = ["All cities (pooled)"] + sorted(
            frame["city"].dropna().astype(str).unique()
        )
        correlation_city = st.selectbox(
            "Correlation scope",
            city_options,
        )
        correlation_frame = (
            frame
            if correlation_city == "All cities (pooled)"
            else frame.loc[frame["city"] == correlation_city]
        )
        matrix = correlation_matrix(correlation_frame, numeric_columns)
        correlation_chart, correlation_table = st.columns([1.5, 1])
        correlation_chart.plotly_chart(
            heatmap(matrix, "Pearson correlation matrix"),
            use_container_width=True,
        )
        correlation_table.dataframe(
            matrix.round(2),
            use_container_width=True,
        )
    else:
        st.info("At least two climate variables are needed for correlation analysis.")

    st.subheader("Rainfall anomaly screening")
    st.caption(
        "The 1.5×IQR rule flags daily rainfall outside each city's own interquartile "
        "range. A statistical outlier is not, by itself, evidence of an extreme "
        "weather event or a data error. City groups with fewer than four valid "
        "rainfall observations are not screened."
    )
    if "rainfall" in frame and frame["rainfall"].notna().any():
        anomalies = detect_rainfall_anomalies(frame)
        flagged = anomalies.loc[
            anomalies["anomaly"],
            ["date", "city", "rainfall", "rainfall_lower_bound", "rainfall_upper_bound"],
        ].sort_values("rainfall", ascending=False)
        anomaly_metrics = st.columns(2)
        anomaly_metrics[0].metric("Flagged city-days", f"{len(flagged):,}")
        anomaly_metrics[1].metric(
            "Share of valid rainfall records",
            f"{100 * len(flagged) / frame['rainfall'].notna().sum():.2f}%",
        )
        if flagged.empty:
            st.success("No rainfall values fall outside the city-specific IQR bounds.")
        else:
            st.dataframe(
                flagged,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date"),
                    "rainfall": st.column_config.NumberColumn(
                        "Rainfall (mm)", format="%.2f"
                    ),
                    "rainfall_lower_bound": st.column_config.NumberColumn(
                        "Lower IQR bound (mm)", format="%.2f"
                    ),
                    "rainfall_upper_bound": st.column_config.NumberColumn(
                        "Upper IQR bound (mm)", format="%.2f"
                    ),
                },
            )
    else:
        st.info("Rainfall measurements are unavailable for anomaly screening.")

    st.subheader("Temperature anomaly screening")
    st.caption(
        "The same city-specific 1.5×IQR rule flags unusual daily mean temperatures. "
        "Flags identify statistical outliers, not confirmed errors or weather events. "
        "City groups with fewer than four valid observations are not screened."
    )
    if "temperature" in frame and frame["temperature"].notna().any():
        temperature_anomalies = detect_temperature_anomalies(frame)
        unusual_temperatures = temperature_anomalies.loc[
            temperature_anomalies["anomaly"],
            [
                "date",
                "city",
                "temperature",
                "temperature_lower_bound",
                "temperature_upper_bound",
            ],
        ].sort_values("temperature", ascending=False)
        st.metric("Flagged temperature city-days", f"{len(unusual_temperatures):,}")
        if unusual_temperatures.empty:
            st.success(
                "No selected temperatures fall outside the city-specific IQR bounds."
            )
        else:
            st.dataframe(
                unusual_temperatures,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": st.column_config.DateColumn("Date"),
                    "temperature": st.column_config.NumberColumn(
                        "Mean temperature (°C)", format="%.2f"
                    ),
                    "temperature_lower_bound": st.column_config.NumberColumn(
                        "Lower IQR bound (°C)", format="%.2f"
                    ),
                    "temperature_upper_bound": st.column_config.NumberColumn(
                        "Upper IQR bound (°C)", format="%.2f"
                    ),
                },
            )
    else:
        st.info("Temperature measurements are unavailable for anomaly screening.")
