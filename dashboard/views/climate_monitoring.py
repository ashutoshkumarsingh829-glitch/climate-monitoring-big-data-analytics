import pandas as pd
import streamlit as st

from dashboard.data_summary import (
    aggregate_climate_trends,
    format_date_coverage,
    prepare_climate_dataframe,
    summarize_climate_dataframe,
)
from dashboard.reporting import build_filtered_csv, build_pdf_report
from visualization.charts import line_chart


def render(dataframe: pd.DataFrame) -> None:
    st.title("Climate Monitoring")
    st.caption(
        "Temperature, humidity and rainfall trends for the shared sidebar date "
        "and city selection. Change those filters to update this page and the "
        "other climate analysis pages."
    )
    if dataframe.empty:
        st.info("No observations match the selected cities and date range.")
        return

    frame = prepare_climate_dataframe(dataframe)
    if not {"date", "city"}.issubset(frame.columns):
        st.error("Climate trends require date and city fields.")
        return
    frame = frame.dropna(subset=["date", "city"])
    if frame.empty:
        st.warning("No records have a valid date and city.")
        return

    summary = summarize_climate_dataframe(frame)
    cities = dataframe.attrs.get("filter_cities", summary["cities"])
    st.caption(
        f"{summary['records']:,} daily observations across {len(cities)} selected "
        f"cities · {format_date_coverage(summary['date_start'], summary['date_end'])}."
    )
    frequency = st.selectbox(
        "Chart interval",
        options=("Daily", "Weekly", "Monthly", "Yearly"),
        index=1,
        help="Temperature and humidity show means; rainfall shows interval totals.",
    )
    trends = aggregate_climate_trends(frame, frequency)
    period_column = "period"
    if frequency == "Yearly":
        trends["period_label"] = trends["period"].dt.strftime("%Y")
        period_column = "period_label"

    totals = st.columns(3)
    totals[0].metric("Filtered records", f"{len(frame):,}")
    if "temperature" in frame and frame["temperature"].notna().any():
        totals[1].metric(
            "Mean temperature",
            f"{frame['temperature'].mean():.1f} °C",
        )
    if "rainfall" in frame and frame["rainfall"].notna().any():
        totals[2].metric(
            "Total cumulative rainfall across selected cities (mm)",
            f"{frame['rainfall'].sum():,.1f}",
            help="Missing rainfall is excluded; zero is a valid measured value.",
        )

    report_charts = []
    st.subheader(f"Temperature · {frequency.lower()} observations")
    if "temperature" in trends and trends["temperature"].notna().any():
        figure = line_chart(
            trends,
            period_column,
            "temperature",
            color="city",
            title="Mean air temperature (°C)",
        )
        st.plotly_chart(figure, use_container_width=True)
        report_charts.append(("Mean air temperature (°C)", figure))
        st.caption(
            "Click a city in the legend to show or hide its series; hover over "
            "a line to inspect its period and measurement."
        )
        st.caption(
            f"Each point is the mean of valid daily temperature observations for "
            f"that city within the selected {frequency.lower()} interval."
        )
    else:
        st.info("Temperature observations are unavailable for this selection.")

    humidity_column, rainfall_column = st.columns(2)
    with humidity_column:
        st.subheader("Relative humidity")
        if "humidity" in trends and trends["humidity"].notna().any():
            figure = line_chart(
                trends,
                period_column,
                "humidity",
                color="city",
                title="Mean relative humidity (%)",
            )
            st.plotly_chart(figure, use_container_width=True)
            report_charts.append(("Mean relative humidity (%)", figure))
            st.caption(
                "Points show the mean of valid daily relative-humidity observations "
                "for each selected interval."
            )
        else:
            st.info("Humidity observations are unavailable for this selection.")
    with rainfall_column:
        st.subheader("Rainfall")
        if "rainfall" in trends and trends["rainfall"].notna().any():
            figure = line_chart(
                trends,
                period_column,
                "rainfall",
                color="city",
                title="Rainfall total (mm)",
            )
            st.plotly_chart(figure, use_container_width=True)
            report_charts.append(("Rainfall total (mm)", figure))
            st.caption(
                "Rainfall is summed over valid daily observations in each interval. "
                "Missing values are excluded, not counted as zero."
            )
        else:
            st.info("Rainfall observations are unavailable for this selection.")

    st.subheader("Filtered data and reports")
    start_date = dataframe.attrs.get("filter_start_date", summary["date_start"])
    end_date = dataframe.attrs.get("filter_end_date", summary["date_end"])
    safe_cities = "-".join(str(city).lower().replace(" ", "_") for city in cities)
    csv_name = f"climate_{start_date}_to_{end_date}_{safe_cities or 'no_cities'}.csv"
    csv_bytes = build_filtered_csv(frame)
    st.download_button(
        "Download all filtered observations (CSV)",
        data=csv_bytes,
        file_name=csv_name,
        mime="text/csv",
    )
    with st.expander("Preview filtered observations"):
        st.dataframe(frame, use_container_width=True, hide_index=True)

    if st.button("Generate filtered PDF analysis report"):
        with st.spinner("Building the report and rendering its charts..."):
            try:
                pdf_bytes = build_pdf_report(frame, report_charts)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                st.error(f"PDF report generation failed: {error}")
            else:
                st.download_button(
                    "Download filtered climate report (PDF)",
                    data=pdf_bytes,
                    file_name=f"climate_report_{start_date}_to_{end_date}.pdf",
                    mime="application/pdf",
                )
                st.caption(
                    "The PDF includes the filtered summaries, city comparisons, "
                    "monthly trends, key insights, anomaly findings, completeness "
                    "methodology, model limitations and rendered charts. The CSV "
                    "contains every filtered observation."
                )
