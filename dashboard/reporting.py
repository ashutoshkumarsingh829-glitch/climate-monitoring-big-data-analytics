from __future__ import annotations

import calendar
from io import BytesIO

import pandas as pd

from dashboard.data_summary import (
    format_date_coverage,
    prepare_climate_dataframe,
    summarize_observation_coverage,
)
from processing.climate_analysis import (
    city_climate_comparison,
    summarize_key_climate_insights,
    temperature_variation_by_city,
)


def build_filtered_csv(dataframe: pd.DataFrame) -> bytes:
    """Serialize only the records supplied by the shared dashboard filters."""
    frame = prepare_climate_dataframe(dataframe)
    return frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")


def _report_findings(dataframe: pd.DataFrame) -> list[str]:
    frame = prepare_climate_dataframe(dataframe)
    if frame.empty:
        return ["No observations match the selected cities and date range."]

    summary = summarize_observation_coverage(dataframe)
    insights = summarize_key_climate_insights(frame)
    findings = [
        f"Selected dates: {format_date_coverage(summary['date_start'], summary['date_end'])}",
        "Selected cities: " + (", ".join(summary["cities"]) or "none"),
        f"Filtered observations: {len(frame):,}",
        f"Complete expected city-days: {summary['complete_city_days']:,} / "
        f"{summary['expected_city_days']:,} "
        f"({summary['completeness_percent']:.1f}%)"
        if summary["completeness_percent"] is not None
        else "Completeness unavailable: no expected city-days.",
    ]

    if "temperature" in frame and frame["temperature"].notna().any():
        findings.append(
            f"Temperature: mean {frame['temperature'].mean():.2f} °C; "
            f"minimum {frame['temperature'].min():.2f} °C; "
            f"maximum {frame['temperature'].max():.2f} °C "
            f"({frame['temperature'].notna().sum():,} valid observations)."
        )
    if "humidity" in frame and frame["humidity"].notna().any():
        findings.append(
            f"Relative humidity: mean {frame['humidity'].mean():.2f}%; "
            f"minimum {frame['humidity'].min():.2f}%; "
            f"maximum {frame['humidity'].max():.2f}% "
            f"({frame['humidity'].notna().sum():,} valid observations)."
        )
    if "rainfall" in frame and frame["rainfall"].notna().any():
        findings.append(
            f"Rainfall: cumulative total {frame['rainfall'].sum():,.2f} mm; "
            f"mean {frame['rainfall'].mean():.2f} mm per valid observation "
            f"({frame['rainfall'].notna().sum():,} valid; "
            f"{frame['rainfall'].isna().sum():,} missing)."
        )
    highest_temperature = insights["highest_mean_temperature"]
    if highest_temperature is not None:
        findings.append(
            f"Highest city mean temperature: {highest_temperature['city']} "
            f"({highest_temperature['value']:.2f} °C)."
        )
    highest_rainfall = insights["highest_cumulative_rainfall"]
    if highest_rainfall is not None:
        findings.append(
            f"Highest city cumulative rainfall: {highest_rainfall['city']} "
            f"({highest_rainfall['value']:,.2f} mm)."
        )
    wettest_month = insights["wettest_month"]
    if wettest_month is not None:
        findings.append(
            f"Wettest observed month: {wettest_month['label']} "
            f"({wettest_month['value']:,.2f} mm across selected cities)."
        )
    largest_std_dev = insights["largest_temperature_std_dev"]
    if largest_std_dev is not None:
        findings.append(
            f"Largest temperature standard deviation: "
            f"{largest_std_dev['city']} ({largest_std_dev['value']:.2f} °C; "
            f"sample standard deviation from "
            f"{largest_std_dev['observations']:,} observations)."
        )
    correlation = insights["temperature_humidity_correlation"]
    if correlation is not None:
        findings.append(
            f"Temperature-humidity Pearson correlation: "
            f"r = {correlation['coefficient']:+.3f} "
            f"({correlation['interpretation']}; "
            f"{correlation['observations']:,} paired selected city-days; "
            "correlation does not imply causation)."
        )
    else:
        findings.append(
            "Temperature-humidity correlation unavailable: at least three "
            "non-constant paired observations are required."
        )
    rainfall_anomalies = insights["rainfall_anomalies"]
    temperature_anomalies = insights["temperature_anomalies"]
    findings.append(
        f"Unusual observations: {len(rainfall_anomalies):,} rainfall and "
        f"{len(temperature_anomalies):,} temperature flags. "
        f"{insights['anomaly_method']}"
    )
    for label, anomalies, column, unit in (
        ("Rainfall", rainfall_anomalies, "rainfall", "mm"),
        ("Temperature", temperature_anomalies, "temperature", "°C"),
    ):
        if not anomalies.empty:
            example = anomalies.sort_values(column, ascending=False).iloc[0]
            date_label = (
                example["date"].strftime("%b %d, %Y")
                if "date" in example and pd.notna(example["date"])
                else "date unavailable"
            )
            findings.append(
                f"Highest flagged {label.lower()} observation: {example['city']} "
                f"on {date_label} "
                f"({example[column]:.2f} {unit})."
            )
    findings.append(
        "Completeness methodology: complete city-days with temperature, "
        "humidity, rainfall and wind speed present divided by selected cities "
        "times inclusive calendar days. Missing expected city-days and "
        "incomplete observed days are separate; zero rainfall is valid, not "
        "missing. Missing selected measurements: "
        + (
            ", ".join(
                f"{column} {count:,}"
                for column, count in summary["missing_values"].items()
            )
            or "none"
        )
        + f"; observed zero-rainfall city-days: {summary['zero_rainfall_days']:,}."
    )
    findings.append(
        "Model limitation: the rainfall estimator uses same-day weather "
        "observations and prior recorded rainfall, so it is not an advance "
        "forecast. Its available evaluation is limited to the chronological "
        "holdout and does not establish skill for other years or cities."
    )
    return findings


def _monthly_trend_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = prepare_climate_dataframe(dataframe)
    if not {"date", "city"}.issubset(frame.columns):
        return pd.DataFrame()
    frame = frame.dropna(subset=["date", "city"]).copy()
    if frame.empty:
        return pd.DataFrame()
    frame["_month_start"] = frame["date"].dt.to_period("M").dt.start_time
    frame["_month_number"] = frame["date"].dt.month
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
    if not aggregations:
        return pd.DataFrame()
    by_city_month = frame.groupby(
        ["city", "_month_start", "_month_number"],
        as_index=False,
    ).agg(**aggregations)
    monthly_means = (
        by_city_month.groupby(["city", "_month_number"], as_index=False)
        .agg({column: "mean" for column in aggregations})
        .sort_values(["city", "_month_number"])
    )
    monthly_means.insert(
        1,
        "calendar_month",
        monthly_means["_month_number"].map(lambda month: calendar.month_name[month]),
    )
    return monthly_means.drop(columns="_month_number")


def build_pdf_report(
    dataframe: pd.DataFrame,
    charts: list[tuple[str, object]],
) -> bytes:
    from plotly.io import to_image
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Filtered Climate Analysis Report",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            alignment=TA_LEFT,
            leading=14,
            spaceAfter=5,
        )
    )
    frame = prepare_climate_dataframe(dataframe)
    findings = _report_findings(frame)
    story = [
        Paragraph("Filtered Climate Analysis Report", styles["Title"]),
        Paragraph(
            "Descriptive results are calculated only from the selected dataset. "
            "This report does not imply causation or provide a climate forecast.",
            styles["ReportBody"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph("Key findings", styles["Heading2"]),
    ]
    story.extend(
        Paragraph(f"• {finding}", styles["ReportBody"])
        for finding in findings
    )

    summary_rows = [["Measure", "Valid observations", "Summary"]]
    for column, label, unit in (
        ("temperature", "Temperature", "°C"),
        ("humidity", "Relative humidity", "%"),
        ("rainfall", "Rainfall", "mm"),
    ):
        if column not in frame:
            continue
        values = frame[column].dropna()
        if values.empty:
            summary_text = "No valid observations"
        elif column == "rainfall":
            summary_text = (
                f"Total {values.sum():,.2f} {unit}; "
                f"mean {values.mean():.2f} {unit}; "
                f"minimum {values.min():.2f} {unit}; "
                f"maximum {values.max():.2f} {unit}"
            )
        else:
            summary_text = (
                f"Mean {values.mean():.2f} {unit}; "
                f"minimum {values.min():.2f} {unit}; "
                f"maximum {values.max():.2f} {unit}"
            )
        summary_rows.append([label, f"{len(values):,}", summary_text])
    summary_table = Table(summary_rows, repeatRows=1, hAlign="LEFT")
    summary_table.setStyle(_report_table_style(colors, font_size=8))
    story.extend(
        [
            Spacer(1, 0.12 * inch),
            Paragraph("Selected-period climate summaries", styles["Heading2"]),
            summary_table,
        ]
    )

    comparison = (
        city_climate_comparison(frame)
        if "city" in frame
        else pd.DataFrame()
    )
    variations = temperature_variation_by_city(frame)
    if not comparison.empty:
        city_table = comparison.merge(
            variations[["city", "temperature_range", "temperature_std_dev"]],
            on="city",
            how="left",
        )
        headers = [
            "City",
            "Records",
            "Mean temperature (°C)",
            "Mean humidity (%)",
            "Rainfall total (mm)",
            "Temperature range (°C)",
            "Sample temperature SD (°C)",
        ]
        table_rows = [headers]
        for row in city_table.itertuples(index=False):
            average_temperature = getattr(row, "average_temperature", None)
            average_humidity = getattr(row, "average_humidity", None)
            total_rainfall = getattr(row, "total_rainfall", None)
            table_rows.append(
                [
                    str(row.city),
                    f"{row.record_count:,}",
                    f"{average_temperature:.2f}"
                    if pd.notna(average_temperature)
                    else "—",
                    f"{average_humidity:.2f}"
                    if pd.notna(average_humidity)
                    else "—",
                    f"{total_rainfall:,.2f}"
                    if pd.notna(total_rainfall)
                    else "—",
                    f"{row.temperature_range:.2f}"
                    if pd.notna(row.temperature_range)
                    else "—",
                    f"{row.temperature_std_dev:.2f}"
                    if pd.notna(row.temperature_std_dev)
                    else "—",
                ]
            )
        table = Table(table_rows, repeatRows=1, hAlign="LEFT")
        table.setStyle(_report_table_style(colors, font_size=7))
        story.extend(
            [
                Spacer(1, 0.12 * inch),
                Paragraph("City comparison", styles["Heading2"]),
                table,
            ]
        )

    monthly = _monthly_trend_summary(frame)
    if not monthly.empty:
        monthly_headers = [
            "City",
            "Month",
            "Mean daily temperature (°C)",
            "Mean daily humidity (%)",
            "Mean monthly rainfall total (mm)",
        ]
        monthly_rows = [monthly_headers]
        for row in monthly.itertuples(index=False):
            monthly_rows.append(
                [
                    str(row.city),
                    str(row.calendar_month),
                    f"{row.temperature:.2f}"
                    if hasattr(row, "temperature") and pd.notna(row.temperature)
                    else "—",
                    f"{row.humidity:.2f}"
                    if hasattr(row, "humidity") and pd.notna(row.humidity)
                    else "—",
                    f"{row.rainfall:.2f}"
                    if hasattr(row, "rainfall") and pd.notna(row.rainfall)
                    else "—",
                ]
            )
        monthly_table = Table(monthly_rows, repeatRows=1, hAlign="LEFT")
        monthly_table.setStyle(_report_table_style(colors, font_size=7))
        story.extend(
            [
                Spacer(1, 0.12 * inch),
                Paragraph(
                    "Monthly trends (mean across observed years)",
                    styles["Heading2"],
                ),
                Paragraph(
                    "Daily temperature and humidity are averaged within each "
                    "city-month first. Rainfall is summed within each city-month, "
                    "then averaged across observed years; missing months are not "
                    "filled or treated as zero.",
                    styles["ReportBody"],
                ),
                monthly_table,
            ]
        )

    insights = summarize_key_climate_insights(frame)
    anomaly_rows = [["Variable", "Date", "City", "Observed value", "IQR bounds"]]
    for label, column, unit in (
        ("Rainfall", "rainfall", "mm"),
        ("Temperature", "temperature", "°C"),
    ):
        flagged = insights[f"{column}_anomalies"]
        if flagged.empty:
            continue
        lower = f"{column}_lower_bound"
        upper = f"{column}_upper_bound"
        for row in flagged.sort_values(column, ascending=False).head(10).itertuples():
            anomaly_rows.append(
                [
                    label,
                    (
                        row.date.strftime("%Y-%m-%d")
                        if hasattr(row, "date") and pd.notna(row.date)
                        else "—"
                    ),
                    str(row.city),
                    f"{getattr(row, column):.2f} {unit}",
                    f"{getattr(row, lower):.2f}–{getattr(row, upper):.2f} {unit}",
                ]
            )
    if len(anomaly_rows) > 1:
        anomaly_table = Table(anomaly_rows, repeatRows=1, hAlign="LEFT")
        anomaly_table.setStyle(_report_table_style(colors, font_size=8))
        story.extend(
            [
                Spacer(1, 0.12 * inch),
                Paragraph("Unusual observations", styles["Heading2"]),
                Paragraph(
                    f"{insights['anomaly_method']} The table lists up to ten "
                    "highest flagged values per variable; total flag counts appear "
                    "in Key findings.",
                    styles["ReportBody"],
                ),
                anomaly_table,
            ]
        )

    for title, figure in charts:
        image_bytes = to_image(figure, format="png", width=1400, height=650, scale=1)
        story.extend(
            [
                Spacer(1, 0.2 * inch),
                Paragraph(title, styles["Heading2"]),
                Image(BytesIO(image_bytes), width=9.4 * inch, height=4.36 * inch),
            ]
        )

    document.build(story)
    return output.getvalue()


def _report_table_style(colors, font_size: int):
    from reportlab.platypus import TableStyle

    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15354d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b7c8d3")),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [colors.white, colors.HexColor("#edf4f7")],
            ),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )
