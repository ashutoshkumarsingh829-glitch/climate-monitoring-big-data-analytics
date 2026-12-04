import pandas as pd
import streamlit as st

from dashboard.data_summary import (
    format_date_coverage,
    prepare_climate_dataframe,
    summarize_climate_dataframe,
    summarize_observation_coverage,
)
from processing.climate_analysis import (
    city_climate_comparison,
    summarize_key_climate_insights,
    temperature_variation_by_city,
)
from visualization.charts import bar_chart, line_chart


def render(dataframe: pd.DataFrame) -> None:
    st.title("Climate Monitoring Dashboard")
    st.caption(
        "Climate indicators and findings are calculated from the selected cities "
        "and dates. Use the sidebar filters to update every analysis view."
    )
    if dataframe.empty:
        st.warning("No climate observations match the selected filters.")
        return

    frame = prepare_climate_dataframe(dataframe)
    summary = summarize_climate_dataframe(frame)
    coverage = format_date_coverage(summary["date_start"], summary["date_end"])
    st.caption(
        f"{summary['city_count']} selected cities · {coverage} · "
        + ", ".join(
            f"{source} ({count:,})"
            for source, count in sorted(summary["source_counts"].items())
        )
    )

    temperature = frame.get("temperature", pd.Series(dtype=float)).dropna()
    humidity = frame.get("humidity", pd.Series(dtype=float)).dropna()
    rainfall = frame.get("rainfall", pd.Series(dtype=float)).dropna()
    completeness = summarize_observation_coverage(dataframe)

    metrics = st.columns(4)
    metrics[0].metric(
        "Mean daily temperature",
        f"{temperature.mean():.1f} °C" if not temperature.empty else "Unavailable",
    )
    metrics[1].metric(
        "Mean relative humidity",
        f"{humidity.mean():.1f}%" if not humidity.empty else "Unavailable",
    )
    metrics[2].metric(
        "Total cumulative rainfall across selected cities (mm)",
        f"{rainfall.sum():,.1f}" if not rainfall.empty else "Unavailable",
        help=(
            "Sum of valid daily rainfall observations for the selected cities "
            "and date range. Missing measurements are excluded; zero rainfall "
            "is a valid observed value."
        ),
    )
    completeness_value = completeness["completeness_percent"]
    metrics[3].metric(
        "Climate data completeness",
        f"{completeness_value:.1f}%" if completeness_value is not None else "Unavailable",
        help=(
            f"{completeness['complete_city_days']:,} complete city-days out of "
            f"{completeness['expected_city_days']:,} expected city-days. A complete "
            "day has temperature, humidity, rainfall and wind speed."
        ),
    )
    st.caption(
        f"Expected city-days: {completeness['expected_city_days']:,} · "
        f"complete observations: {completeness['complete_city_days']:,} · "
        f"missing city-days: {completeness['missing_expected_city_days']:,} · "
        f"incomplete observed city-days: "
        f"{completeness['incomplete_observed_city_days']:,} · "
        f"observed zero-rainfall city-days: {completeness['zero_rainfall_days']:,}."
    )
    missing = [
        f"{column}: {count:,}"
        for column, count in completeness["missing_values"].items()
        if count
    ]
    st.caption(
        "Missing climate measurements: " + (", ".join(missing) if missing else "none")
        + ". Missing values are not interpreted as zero rainfall."
    )

    comparison = city_climate_comparison(frame)
    variations = temperature_variation_by_city(frame)
    insights = summarize_key_climate_insights(frame)
    st.subheader("Key climate insights")
    findings = st.columns(3)
    warmest = insights["highest_mean_temperature"]
    findings[0].info(
        "**Highest mean temperature**\n\n"
        + (
            f"{warmest['city']}: {warmest['value']:.2f} °C."
            if warmest
            else "Unavailable: no valid temperature observations."
        )
    )
    wettest_city = insights["highest_cumulative_rainfall"]
    findings[1].info(
        "**Highest cumulative rainfall**\n\n"
        + (
            f"{wettest_city['city']}: {wettest_city['value']:,.2f} mm."
            if wettest_city
            else "Unavailable: no valid rainfall observations."
        )
    )
    wettest_month = insights["wettest_month"]
    findings[2].info(
        "**Month with highest rainfall**\n\n"
        + (
            f"{wettest_month['label']}: {wettest_month['value']:,.2f} mm "
            "across selected cities."
            if wettest_month
            else "Unavailable: no valid rainfall observations."
        )
    )

    next_findings = st.columns(3)
    largest_std_dev = insights["largest_temperature_std_dev"]
    next_findings[0].info(
        "**Largest temperature variation (sample SD)**\n\n"
        + (
            f"{largest_std_dev['city']}: {largest_std_dev['value']:.2f} °C "
            f"across {largest_std_dev['observations']:,} valid observations."
            if largest_std_dev
            else "Unavailable: at least two valid city observations are required."
        )
    )
    correlation = insights["temperature_humidity_correlation"]
    next_findings[1].info(
        "**Temperature–humidity correlation**\n\n"
        + (
            f"Pearson r = {correlation['coefficient']:+.3f} across "
            f"{correlation['observations']:,} paired selected city-days "
            f"({correlation['interpretation']}; not causation)."
            if correlation
            else "Unavailable: at least three non-constant paired observations "
            "are required."
        )
    )
    rainfall_anomalies = insights["rainfall_anomalies"]
    temperature_anomalies = insights["temperature_anomalies"]
    anomaly_detail = (
        f"{len(rainfall_anomalies):,} rainfall and "
        f"{len(temperature_anomalies):,} temperature flags. "
    )
    for label, anomalies, column, unit in (
        ("Rainfall", rainfall_anomalies, "rainfall", "mm"),
        ("Temperature", temperature_anomalies, "temperature", "°C"),
    ):
        if not anomalies.empty:
            unusual = anomalies.sort_values(column, ascending=False).iloc[0]
            anomaly_detail += (
                f"Highest flagged {label.lower()}: {unusual['city']} "
                f"{unusual[column]:.2f} {unit} on "
                f"{unusual['date']:%b %d, %Y}. "
            )
    next_findings[2].info(
        "**Unusual climate observations**\n\n"
        + anomaly_detail
        + "City-specific 1.5×IQR screening; groups with fewer than four valid "
        "measurements are not screened."
    )

    st.subheader("How the selected cities compare")
    st.caption(
        "Averages and rainfall totals use available observations within the "
        "selected date range. Rainfall totals are cumulative, not normalized for "
        "different data coverage."
    )
    temperature_chart, rainfall_chart = st.columns(2)
    if (
        "average_temperature" in comparison
        and comparison["average_temperature"].notna().any()
    ):
        temperature_chart.plotly_chart(
            bar_chart(
                comparison,
                "city",
                "average_temperature",
                color="city",
                title="Mean daily temperature by city (°C)",
            ),
            use_container_width=True,
        )
    if "total_rainfall" in comparison and comparison["total_rainfall"].notna().any():
        rainfall_chart.plotly_chart(
            bar_chart(
                comparison,
                "city",
                "total_rainfall",
                color="city",
                title="Accumulated rainfall by city (mm)",
            ),
            use_container_width=True,
        )
    comparison_with_variation = comparison.merge(
        variations[["city", "temperature_std_dev"]],
        on="city",
        how="left",
    )
    st.dataframe(
        comparison_with_variation.round(2),
        use_container_width=True,
        hide_index=True,
        column_config={
            "record_count": st.column_config.NumberColumn("Daily records"),
            "average_temperature": st.column_config.NumberColumn(
                "Mean temperature (°C)", format="%.2f"
            ),
            "average_humidity": st.column_config.NumberColumn(
                "Mean humidity (%)", format="%.2f"
            ),
            "temperature_std_dev": st.column_config.NumberColumn(
                "Sample temperature SD (°C)", format="%.2f"
            ),
            "total_rainfall": st.column_config.NumberColumn(
                "Accumulated rainfall (mm)", format="%.2f"
            ),
        },
    )

    st.subheader("Monthly climate pattern")
    frame["month"] = frame["date"].dt.to_period("M").dt.start_time
    monthly_aggregations = {}
    if "temperature" in frame:
        monthly_aggregations["temperature"] = ("temperature", "mean")
    if "rainfall" in frame:
        monthly_aggregations["rainfall"] = (
            "rainfall",
            lambda values: values.sum(min_count=1),
        )
    monthly = frame.groupby(["month", "city"], as_index=False).agg(
        **monthly_aggregations
    )
    monthly_temperature, monthly_rainfall = st.columns(2)
    if "temperature" in monthly and monthly["temperature"].notna().any():
        monthly_temperature.plotly_chart(
            line_chart(
                monthly,
                "month",
                "temperature",
                color="city",
                title="Monthly mean temperature by city (°C)",
            ),
            use_container_width=True,
        )
    if "rainfall" in monthly and monthly["rainfall"].notna().any():
        monthly_rainfall.plotly_chart(
            line_chart(
                monthly,
                "month",
                "rainfall",
                color="city",
                title="Monthly rainfall total by city (mm)",
            ),
            use_container_width=True,
        )
    st.caption(
        "Temperature is averaged across valid daily observations in each month; "
        "rainfall is summed while preserving missing values. These are descriptive "
        "statistics, not forecasts."
    )
