from __future__ import annotations

from functools import partial
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.views.big_data_processing import render as render_big_data
from dashboard.views.climate_analytics import render as render_analytics
from dashboard.views.climate_monitoring import render as render_monitoring
from dashboard.views.dashboard_overview import render as render_overview
from dashboard.views.dataset_management import render as render_dataset
from dashboard.views.rainfall_prediction import render as render_prediction
from dashboard.data_summary import (
    filter_climate_dataframe,
    observed_climate_dataframe,
)
from processing.dataset_loader import load_processed_climate_data


PAGE_RENDERERS = (
    ("Dashboard Overview", "dashboard_overview", render_overview),
    ("Climate Monitoring", "climate_monitoring", render_monitoring),
    ("Rainfall Estimation", "rainfall_estimation", render_prediction),
    ("Climate Analytics", "climate_analytics", render_analytics),
    ("Big Data Processing", "big_data_processing", render_big_data),
    ("Dataset Management", "dataset_management", render_dataset),
)


def load_processed_dataframe(
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    use_bundled_fallback = processed_dir is None
    processed_dir = processed_dir or PROJECT_ROOT / "data" / "processed"
    dataframe = load_processed_climate_data(processed_dir)
    if not dataframe.empty or not use_bundled_fallback:
        return dataframe

    bundled_dataset = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "nasa_power_2024_six_cities"
        / "nasa_power_india_6cities_2024.csv"
    )
    return load_processed_climate_data(bundled_dataset)


def build_navigation_pages(
    dataframe: pd.DataFrame,
    selected_dataframe: pd.DataFrame | None = None,
):
    selected = dataframe if selected_dataframe is None else selected_dataframe
    pages = []
    for index, (title, url_path, renderer) in enumerate(PAGE_RENDERERS):
        page_dataframe = (
            dataframe
            if url_path in {"big_data_processing", "dataset_management"}
            else selected
        )
        if url_path == "big_data_processing":
            page_renderer = partial(
                renderer,
                page_dataframe,
                filtered_dataframe=selected,
            )
        elif url_path == "rainfall_estimation":
            page_renderer = partial(
                renderer,
                page_dataframe,
                history_dataframe=dataframe,
            )
        else:
            page_renderer = partial(renderer, page_dataframe)
        pages.append(
            st.Page(
                page_renderer,
                title=title,
                url_path=url_path,
                default=index == 0,
            )
        )
    return pages


def select_dashboard_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = observed_climate_dataframe(dataframe)
    if frame.empty or not {"date", "city"}.issubset(frame.columns):
        st.sidebar.info(
            "Climate filters are unavailable until explicitly sourced observations "
            "with date and city values are loaded."
        )
        return frame

    valid_dates = frame["date"].dropna()
    cities = sorted(frame["city"].dropna().astype(str).unique())
    if valid_dates.empty or not cities:
        st.sidebar.info("Climate filters are unavailable until valid records are loaded.")
        return frame

    minimum_date = valid_dates.min().date()
    maximum_date = valid_dates.max().date()
    years = sorted(valid_dates.dt.year.unique().tolist())
    st.sidebar.subheader("Climate filters")
    selected_cities = st.sidebar.multiselect(
        "Cities",
        options=cities,
        default=cities,
        help="These selections apply to all climate analysis pages.",
    )
    st.sidebar.caption(
        f"Available observations: {minimum_date:%b %d, %Y} – "
        f"{maximum_date:%b %d, %Y}"
    )
    st.sidebar.caption(
        "Years with observations: " + ", ".join(str(year) for year in years)
    )
    date_selection = st.sidebar.selectbox(
        "Date selection",
        options=["Custom range", *(str(year) for year in years)],
        help="Choose a year with observations or select a custom multi-year range.",
    )
    if date_selection == "Custom range":
        selected_dates = st.sidebar.date_input(
            "Observation date range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key=f"climate_custom_dates_{minimum_date}_{maximum_date}",
            help="Choose any date range within the available dataset.",
        )
        if isinstance(selected_dates, (tuple, list)):
            if len(selected_dates) == 2:
                start_date, end_date = selected_dates
            elif len(selected_dates) == 1:
                start_date = end_date = selected_dates[0]
            else:
                st.sidebar.info("Choose a start and end date.")
                return filter_climate_dataframe(
                    frame, minimum_date, maximum_date, selected_cities
                ).iloc[0:0]
        else:
            start_date = end_date = selected_dates
    else:
        selected_year = int(date_selection)
        dates_in_year = valid_dates.loc[valid_dates.dt.year == selected_year]
        start_date = dates_in_year.min().date()
        end_date = dates_in_year.max().date()
        st.sidebar.caption(
            f"Selected year coverage: {start_date:%b %d, %Y} – "
            f"{end_date:%b %d, %Y}"
        )

    return filter_climate_dataframe(
        frame,
        start_date,
        end_date,
        selected_cities,
    )


def main() -> None:
    st.set_page_config(
        page_title="Climate Monitoring and Big Data Analytics",
        page_icon="C",
        layout="wide",
    )

    st.sidebar.markdown("### Climate Monitoring and Big Data Analytics")
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at 86% 0%, rgba(35, 122, 132, 0.13), transparent 34%),
                #071426;
            color: #dff7ff;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1d33 0%, #09182a 100%);
            border-right: 1px solid rgba(164, 196, 220, 0.12);
        }
        [data-testid="stMetricValue"] {
            color: #49d7ff;
            font-size: clamp(1.2rem, 1.6vw, 1.6rem);
            line-height: 1.15;
            white-space: normal;
        }
        [data-testid="stMetricLabel"] {
            color: #b7cde0;
            font-size: .85rem;
            white-space: normal;
            overflow-wrap: anywhere;
            line-height: 1.2;
        }
        [data-testid="stMetricLabel"] p {
            white-space: normal;
            overflow-wrap: anywhere;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(20, 48, 73, .94), rgba(13, 35, 56, .94));
            border: 1px solid rgba(121, 177, 205, .18);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            min-height: 108px;
        }
        .stButton > button {
            background: #167f83;
            color: white;
            border: 1px solid rgba(107, 227, 216, .28);
            border-radius: 9px;
            font-weight: 600;
        }
        .stButton > button:hover { background: #1c9695; color: white; }
        h1 { font-size: clamp(1.8rem, 4vw, 2.65rem); line-height: 1.15; letter-spacing: -.025em; }
        h2, h3 { letter-spacing: -.015em; }
        [data-testid="stCaptionContainer"] { color: #a7bfd1; }
        [data-testid="stTabs"] button { font-weight: 600; }
        div[data-testid="stAlert"] { border-radius: 12px; }
        .block-container {
            max-width: 1600px;
            padding: 2rem clamp(1rem, 3vw, 3rem) 3rem;
        }
        [data-testid="stPlotlyChart"] {
            margin: .25rem 0 1rem;
            border: 1px solid rgba(121, 177, 205, .13);
            border-radius: 14px;
            overflow: hidden;
        }
        [data-testid="stDataFrame"] { margin: .5rem 0 1rem; }
        @media (max-width: 980px) {
            .block-container { padding: 1rem 1rem 2rem; }
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
                gap: 0.75rem;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 calc(50% - 0.75rem);
                min-width: calc(50% - 0.75rem) !important;
            }
        }
        @media (max-width: 560px) {
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100%;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    dataframe = load_processed_dataframe()
    selected_dataframe = select_dashboard_data(dataframe)
    page = st.navigation(
        build_navigation_pages(dataframe, selected_dataframe),
        position="sidebar",
    )
    page.run()


if __name__ == "__main__":
    main()
