import plotly.express as px
import plotly.graph_objects as go


CHART_LABELS = {
    "date": "Date",
    "period": "Date",
    "period_label": "Year",
    "city": "City",
    "temperature": "Temperature (°C)",
    "average_temperature": "Mean temperature (°C)",
    "temperature_min": "Minimum temperature (°C)",
    "temperature_max": "Maximum temperature (°C)",
    "temperature_range": "Temperature range (°C)",
    "temperature_std_dev": "Temperature standard deviation (°C)",
    "rainfall": "Rainfall (mm)",
    "total_rainfall": "Total rainfall (mm)",
    "humidity": "Relative humidity (%)",
    "average_humidity": "Mean relative humidity (%)",
    "wind_speed": "Wind speed (m/s)",
    "month": "Month",
    "month_start": "Month",
    "season": "Season",
    "estimate_type": "Comparison",
}

CITY_COLORS = {
    "Bengaluru": "#49d7c8",
    "Delhi": "#f4b860",
    "Mumbai": "#7aa2f7",
    "Chennai": "#ef6f8b",
    "Kolkata": "#bb8cf2",
    "Hyderabad": "#a9d77b",
}


def _style_chart(figure, title):
    figure.update_layout(
        template="plotly_dark",
        title={"text": title, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font={"size": 13, "color": "#d9e7f2"},
        margin={"l": 24, "r": 20, "t": 58, "b": 72},
        colorway=["#49d7c8", "#f4b860", "#7aa2f7", "#ef6f8b", "#bb8cf2", "#a9d77b"],
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "left",
            "x": 0,
            "itemclick": "toggle",
            "itemdoubleclick": "toggleothers",
        },
        hovermode="x unified",
        hoverlabel={"font": {"size": 13}},
    )
    figure.update_xaxes(automargin=True, showgrid=False)
    figure.update_yaxes(
        automargin=True,
        gridcolor="rgba(223, 247, 255, 0.12)",
        zerolinecolor="rgba(223, 247, 255, 0.2)",
    )
    return figure


def line_chart(dataframe, x, y, color=None, title=None):
    hover_data = {
        column: True
        for column in dataframe.columns
        if column not in {x, y, color}
    }
    figure = px.line(
        dataframe,
        x=x,
        y=y,
        color=color,
        labels=CHART_LABELS,
        markers=len(dataframe) <= 72,
        hover_data=hover_data,
        color_discrete_map=CITY_COLORS if color == "city" else None,
    )
    figure.update_traces(connectgaps=False)
    return _style_chart(figure, title)


def bar_chart(dataframe, x, y, color=None, title=None):
    figure = px.bar(
        dataframe,
        x=x,
        y=y,
        color=color,
        labels=CHART_LABELS,
        hover_data={
            column: True
            for column in dataframe.columns
            if column not in {x, y, color}
        },
        color_discrete_map=CITY_COLORS if color in {"city", "estimate_type"} else None,
    )
    return _style_chart(figure, title)


def histogram(dataframe, column, title=None):
    figure = px.histogram(
        dataframe,
        x=column,
        nbins=30,
        labels=CHART_LABELS,
    )
    return _style_chart(figure, title)


def heatmap(dataframe, title, colorbar_title="Correlation"):
    figure = go.Figure(
        go.Heatmap(
            z=dataframe.to_numpy(),
            x=list(dataframe.columns),
            y=list(dataframe.index),
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[
                [0, "#4677a8"],
                [0.5, "#152b43"],
                [1, "#49d7c8"],
            ],
            colorbar={"title": colorbar_title},
            text=dataframe.round(2).to_numpy(),
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        )
    )
    return _style_chart(figure, title)


def gauge(value, title):
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            gauge={"axis": {"range": [0, max(float(value) * 2, 100)]}},
        )
    )
    return _style_chart(figure, title)
