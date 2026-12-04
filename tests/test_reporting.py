from io import BytesIO

import pandas as pd

from dashboard.data_summary import aggregate_climate_trends, filter_climate_dataframe
from dashboard.reporting import (
    _monthly_trend_summary,
    build_filtered_csv,
    build_pdf_report,
)
from processing.climate_analysis import (
    city_climate_comparison,
    summarize_key_climate_insights,
)
from visualization.charts import line_chart


def test_pdf_monthly_trends_average_city_month_summaries_across_years():
    monthly = _monthly_trend_summary(
        pd.DataFrame(
            {
                "date": ["2023-01-01", "2023-01-02", "2024-01-01"],
                "city": ["Delhi"] * 3,
                "temperature": [10.0, 20.0, 30.0],
                "humidity": [40.0, 50.0, 60.0],
                "rainfall": [1.0, 3.0, 10.0],
            }
        )
    )

    january = monthly.loc[monthly["calendar_month"] == "January"].iloc[0]
    assert january["temperature"] == 22.5
    assert january["humidity"] == 52.5
    assert january["rainfall"] == 7.0


def test_pdf_report_renders_filtered_climate_summaries_and_charts():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4).repeat(2),
            "city": ["Delhi", "Mumbai"] * 4,
            "temperature": [20.0, 25.0, 21.0, 26.0, 22.0, 27.0, 23.0, 28.0],
            "humidity": [50.0, 60.0, 52.0, 62.0, 54.0, 64.0, 56.0, 66.0],
            "wind_speed": [2.0] * 8,
            "rainfall": [0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0],
        }
    )
    filtered = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2024-01-02").date(),
        pd.Timestamp("2024-01-04").date(),
        ["Delhi"],
    )
    trends = aggregate_climate_trends(filtered, "Daily")
    comparison = city_climate_comparison(filtered)
    insights = summarize_key_climate_insights(filtered)
    csv_records = pd.read_csv(BytesIO(build_filtered_csv(filtered)))
    figure = line_chart(
        filtered,
        "date",
        "temperature",
        color="city",
        title="Filtered temperature (°C)",
    )

    report = build_pdf_report(filtered, [("Temperature trend", figure)])

    assert len(csv_records) == 3
    assert filtered["temperature"].mean() == 22.0
    assert trends["rainfall"].sum() == 3.0
    assert comparison.loc[0, "total_rainfall"] == 3.0
    assert insights["highest_mean_temperature"]["city"] == "Delhi"
    assert insights["wettest_month"]["label"] == "January 2024"
    assert csv_records["city"].unique().tolist() == ["Delhi"]
    assert csv_records["date"].tolist() == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]
    assert report.startswith(b"%PDF-")
    assert len(report) > 10_000
