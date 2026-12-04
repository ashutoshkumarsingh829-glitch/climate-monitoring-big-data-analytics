from pathlib import Path

import pandas as pd
import pytest

from dashboard.app import PAGE_RENDERERS, load_processed_dataframe
from dashboard.reporting import build_filtered_csv
from dashboard.data_summary import (
    aggregate_climate_trends,
    filter_climate_dataframe,
    format_date_coverage,
    observed_climate_dataframe,
    summarize_observation_coverage,
)
from processing.climate_analysis import (
    city_climate_comparison,
    detect_rainfall_anomalies,
    detect_temperature_anomalies,
    summarize_key_climate_insights,
)
from processing.dataset_loader import load_processed_climate_data
import run_pipeline
from visualization.charts import CITY_COLORS, bar_chart, line_chart


def test_dashboard_navigation_registers_each_render_page_once():
    titles = [title for title, _, renderer in PAGE_RENDERERS]

    assert titles == [
        "Dashboard Overview",
        "Climate Monitoring",
        "Rainfall Estimation",
        "Climate Analytics",
        "Big Data Processing",
        "Dataset Management",
    ]
    assert all(callable(renderer) for _, _, renderer in PAGE_RENDERERS)
    assert len({url_path for _, url_path, _ in PAGE_RENDERERS}) == len(titles)


def test_dashboard_loads_bundled_nasa_data_when_processed_data_is_absent(
    tmp_path,
    monkeypatch,
):
    root = tmp_path
    (root / "data" / "processed").mkdir(parents=True)
    bundled = root / "data" / "raw" / "nasa_power_2024_six_cities"
    bundled.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "city": ["Delhi", "Delhi"],
            "temperature": [18.0, 19.0],
            "data_source": ["NASA_POWER_API", "NASA_POWER_API"],
        }
    ).to_csv(bundled / "nasa_power_india_6cities_2024.csv", index=False)
    monkeypatch.setattr("dashboard.app.PROJECT_ROOT", root)

    dataframe = load_processed_dataframe()

    assert len(dataframe) == 2
    assert set(dataframe["data_source"]) == {"NASA_POWER_API"}


def test_climate_chart_uses_human_readable_axis_labels():
    chart = bar_chart(
        pd.DataFrame({"city": ["Delhi"], "average_temperature": [25.0]}),
        "city",
        "average_temperature",
        title="Average Temperature by City (C)",
    )

    assert chart.layout.xaxis.title.text == "City"
    assert chart.layout.yaxis.title.text == "Mean temperature (°C)"
    assert chart.layout.plot_bgcolor == "rgba(0, 0, 0, 0)"


def test_city_chart_colors_remain_consistent_and_legend_is_interactive():
    chart = line_chart(
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "city": ["Mumbai", "Delhi"],
                "temperature": [25.0, 20.0],
                "rainfall": [3.0, 0.0],
            }
        ),
        "date",
        "temperature",
        color="city",
        title="Temperature by city",
    )

    colors_by_city = {trace.name: trace.line.color for trace in chart.data}
    assert colors_by_city == {
        "Mumbai": CITY_COLORS["Mumbai"],
        "Delhi": CITY_COLORS["Delhi"],
    }
    assert chart.layout.legend.itemclick == "toggle"
    assert chart.layout.hovermode == "x unified"


def test_date_coverage_is_readable_and_handles_missing_dates():
    assert format_date_coverage("2024-01-01", "2024-12-31") == (
        "Jan 01, 2024 - Dec 31, 2024"
    )
    assert format_date_coverage(None, "2024-12-31") == "Unavailable"
    assert format_date_coverage("not-a-date", "2024-12-31") == "Unavailable"


def test_available_observation_years_exclude_unknown_and_synthetic_sources():
    observations = observed_climate_dataframe(
        pd.DataFrame(
            {
                "date": [
                    "2022-01-01",
                    "2023-01-01",
                    "2024-01-01",
                    "2025-01-01",
                ],
                "city": ["Delhi"] * 4,
                "data_source": [
                    "SYNTHETIC_DEVELOPMENT_SAMPLE",
                    "UNKNOWN",
                    "NASA_POWER_API",
                    "USER_UPLOAD",
                ],
            }
        )
    )

    assert observations["date"].dt.year.tolist() == [2024, 2025]


def test_climate_trend_aggregation_uses_means_and_rainfall_totals():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-03", "2024-01-09"],
            "city": ["Delhi", "Delhi", "Delhi"],
            "temperature": [20.0, 24.0, 28.0],
            "humidity": [50.0, 70.0, 80.0],
            "rainfall": [1.0, 3.0, 2.0],
        }
    )

    weekly = aggregate_climate_trends(dataframe, "Weekly")
    monthly = aggregate_climate_trends(dataframe, "Monthly")

    assert weekly["temperature"].tolist() == [22.0, 28.0]
    assert weekly["humidity"].tolist() == [60.0, 80.0]
    assert weekly["rainfall"].tolist() == [4.0, 2.0]
    assert monthly.loc[0, "temperature"] == 24.0
    assert monthly.loc[0, "rainfall"] == 6.0


def test_daily_weekly_monthly_and_yearly_trends_aggregate_raw_observations():
    dataframe = pd.DataFrame(
        {
            "date": [
                "2023-12-31",
                "2024-01-01",
                "2024-01-03",
                "2024-01-08",
                "2024-02-01",
                "2025-01-01",
            ],
            "city": ["Delhi"] * 6,
            "temperature": [10.0, 20.0, 30.0, 40.0, 60.0, 80.0],
            "humidity": [40.0, 50.0, 70.0, 90.0, 100.0, 30.0],
            "rainfall": [0.0, 2.0, 4.0, None, 8.0, 16.0],
        }
    )

    daily = aggregate_climate_trends(dataframe, "Daily")
    weekly = aggregate_climate_trends(dataframe, "Weekly")
    monthly = aggregate_climate_trends(dataframe, "Monthly")
    yearly = aggregate_climate_trends(dataframe, "Yearly")

    assert daily["temperature"].tolist() == [10, 20, 30, 40, 60, 80]
    assert daily["humidity"].tolist() == [40, 50, 70, 90, 100, 30]
    assert daily["rainfall"].iloc[0] == 0
    assert weekly["temperature"].tolist() == [10, 25, 40, 60, 80]
    assert weekly["humidity"].tolist() == [40, 60, 90, 100, 30]
    assert weekly["rainfall"].iloc[:2].tolist() == [0, 6]
    assert pd.isna(weekly.loc[2, "rainfall"])
    assert monthly["temperature"].tolist() == [10, 30, 60, 80]
    assert monthly["rainfall"].tolist() == [0, 6, 8, 16]
    assert yearly["temperature"].tolist() == [10, 37.5, 80]
    assert yearly["rainfall"].tolist() == [0, 14, 16]


def test_climate_trends_reject_unsupported_interval():
    with pytest.raises(ValueError, match="Unsupported climate trend frequency"):
        aggregate_climate_trends(pd.DataFrame(), "Quarterly")


def test_shared_date_city_filter_preserves_requested_coverage_context():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"],
            "city": ["Delhi", "Delhi", "Mumbai", "Delhi"],
            "temperature": [20.0, 21.0, 22.0, 23.0],
            "humidity": [50.0, 55.0, 60.0, 65.0],
            "wind_speed": [2.0, 2.5, 3.0, 3.5],
            "rainfall": [0.0, None, 2.0, 1.0],
        }
    )

    filtered = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2024-01-01").date(),
        pd.Timestamp("2024-01-03").date(),
        ["Delhi"],
    )
    coverage = summarize_observation_coverage(filtered)

    assert len(filtered) == 3
    assert coverage["expected_city_days"] == 3
    assert coverage["complete_city_days"] == 2
    assert coverage["missing_expected_city_days"] == 0
    assert coverage["incomplete_observed_city_days"] == 1
    assert coverage["missing_values"]["rainfall"] == 1
    assert coverage["zero_rainfall_days"] == 1
    assert coverage["completeness_percent"] == 100 * 2 / 3


def test_custom_filter_supports_multiple_years_and_empty_city_selection():
    dataframe = pd.DataFrame(
        {
            "date": ["2023-12-31", "2024-01-01", "2025-01-01"],
            "city": ["Delhi", "Delhi", "Mumbai"],
            "temperature": [10.0, 20.0, 30.0],
        }
    )

    multi_year = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2023-12-31").date(),
        pd.Timestamp("2024-01-01").date(),
        ["Delhi"],
    )
    no_cities = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2023-01-01").date(),
        pd.Timestamp("2025-12-31").date(),
        [],
    )

    assert multi_year["date"].dt.year.tolist() == [2023, 2024]
    assert multi_year.attrs["filter_start_date"] == "2023-12-31"
    assert multi_year.attrs["filter_end_date"] == "2024-01-01"
    assert no_cities.empty


def test_filter_rejects_reversed_date_range():
    with pytest.raises(ValueError, match="start date"):
        filter_climate_dataframe(
            pd.DataFrame(
                {"date": ["2024-01-01"], "city": ["Delhi"]}
            ),
            pd.Timestamp("2024-01-02").date(),
            pd.Timestamp("2024-01-01").date(),
            ["Delhi"],
        )


def test_key_insights_update_from_the_selected_city_and_date_range():
    dataframe = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2023-12-31",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                ]
            ),
            "city": ["Delhi"] * 6 + ["Mumbai"] * 5,
            "temperature": [5, 10, 20, 30, 40, 100, 22, 23, 24, 25, 26],
            "humidity": [90, 80, 70, 60, 50, 10, 50, 52, 54, 56, 58],
            "rainfall": [1, 0, 1, 2, 3, 200, 5, 4, 3, 2, 1],
        }
    )

    first_period = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2024-01-01").date(),
        pd.Timestamp("2024-01-04").date(),
        ["Delhi"],
    )
    full_period = filter_climate_dataframe(
        dataframe,
        pd.Timestamp("2023-12-31").date(),
        pd.Timestamp("2024-01-05").date(),
        ["Delhi", "Mumbai"],
    )
    first_insights = summarize_key_climate_insights(first_period)
    full_insights = summarize_key_climate_insights(full_period)

    assert first_insights["highest_mean_temperature"]["city"] == "Delhi"
    assert first_insights["highest_cumulative_rainfall"]["value"] == 6
    assert first_insights["wettest_month"]["label"] == "January 2024"
    assert first_insights["temperature_humidity_correlation"]["observations"] == 4
    assert first_insights["largest_temperature_std_dev"]["value"] == pytest.approx(
        12.909944
    )
    assert full_insights["highest_mean_temperature"]["value"] > first_insights[
        "highest_mean_temperature"
    ]["value"]
    assert len(full_insights["rainfall_anomalies"]) == 1
    assert len(full_insights["temperature_anomalies"]) == 1


def test_insights_handle_missing_and_insufficient_observations():
    insights = summarize_key_climate_insights(
        pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02"],
                "city": ["Delhi", "Delhi"],
                "temperature": [20.0, None],
                "humidity": [None, 50.0],
                "rainfall": [None, 0.0],
            }
        )
    )

    assert insights["highest_mean_temperature"]["value"] == 20
    assert insights["highest_cumulative_rainfall"]["value"] == 0
    assert insights["temperature_humidity_correlation"] is None
    assert insights["largest_temperature_std_dev"] is None
    assert insights["rainfall_anomalies"].empty
    assert insights["temperature_anomalies"].empty


def test_all_missing_rainfall_period_remains_missing_in_chart_aggregation():
    trends = aggregate_climate_trends(
        pd.DataFrame(
            {
                "date": ["2024-01-01"],
                "city": ["Delhi"],
                "rainfall": [None],
            }
        ),
        "Monthly",
    )

    assert pd.isna(trends.loc[0, "rainfall"])


def test_dashboard_loads_available_processed_csv(tmp_path):
    csv_path = tmp_path / "processed.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "temperature": [25.0],
            "humidity": [60.0],
            "rainfall": [5.0],
        }
    ).to_csv(csv_path, index=False)

    dataframe = load_processed_dataframe(tmp_path)

    assert len(dataframe) == 1
    assert dataframe.iloc[0]["city"] == "Delhi"


def test_dashboard_returns_empty_dataframe_when_no_data(tmp_path):
    dataframe = load_processed_dataframe(tmp_path)

    assert dataframe.empty


def test_real_source_excludes_synthetic_rows_and_deduplicates_city_dates(tmp_path):
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "city": ["Delhi", "Delhi"],
            "data_source": [
                "SYNTHETIC_DEVELOPMENT_SAMPLE",
                "SYNTHETIC_DEVELOPMENT_SAMPLE",
            ],
        }
    ).to_csv(tmp_path / "legacy.csv", index=False)
    pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "temperature": [18.0],
            "data_source": ["NASA_POWER_API"],
        }
    ).to_csv(tmp_path / "observed.csv", index=False)
    pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "temperature": [99.0],
            "data_source": ["USER_UPLOAD"],
        }
    ).to_csv(tmp_path / "upload.csv", index=False)

    dataframe = load_processed_climate_data(tmp_path)

    assert len(dataframe) == 1
    assert dataframe.iloc[0]["data_source"] == "NASA_POWER_API"
    assert dataframe.iloc[0]["temperature"] == 18.0
    assert dataframe.attrs["synthetic_rows_excluded"] == 2
    assert dataframe.attrs["duplicate_city_date_rows_removed"] == 1


def test_city_comparison_handles_optional_climate_columns():
    comparison = city_climate_comparison(
        pd.DataFrame(
            {
                "city": ["Delhi", "Delhi", "Mumbai"],
                "temperature": [20.0, None, 25.0],
            }
        )
    )

    assert comparison["city"].tolist() == ["Delhi", "Mumbai"]
    assert comparison["record_count"].tolist() == [2, 1]
    assert comparison["average_temperature"].tolist() == [20.0, 25.0]


def test_rainfall_anomalies_use_city_specific_ranges():
    dataframe = pd.DataFrame(
        {
            "city": ["Delhi"] * 11 + ["Mumbai"] * 10,
            "rainfall": list(range(10)) + [100] + list(range(1000, 1010)),
        }
    )

    anomalies = detect_rainfall_anomalies(dataframe)

    assert anomalies.loc[10, "anomaly"]
    assert not anomalies.loc[11:, "anomaly"].any()


def test_temperature_anomalies_use_city_specific_ranges():
    dataframe = pd.DataFrame(
        {
            "city": ["Delhi"] * 11 + ["Mumbai"] * 10,
            "temperature": list(range(10)) + [100] + list(range(1000, 1010)),
        }
    )

    anomalies = detect_temperature_anomalies(dataframe)

    assert anomalies.loc[10, "anomaly"]
    assert not anomalies.loc[11:, "anomaly"].any()
