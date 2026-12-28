"""Plotly charts. Colours are colour-blind safe and set for light and dark mode."""

import plotly.graph_objects as go

from .metrics import GROUPS

LIGHT = {
    "surface": "#ffffff",
    "ink": "#191919",
    "muted": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "series": ["#257de0", "#f47230", "#00b894"],
    "groups": ["#84b9f3", "#257de0", "#0e3d7e"],
    "ramp": ["#ffffff", "#84b9f3", "#0e3d7e"],
}
DARK = {
    "surface": "#191919",
    "ink": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#303030",
    "axis": "#474747",
    "series": ["#338ced", "#e76624", "#00a888"],
    "groups": ["#1757ac", "#338ced", "#b6d5f8"],
    "ramp": ["#191919", "#1757ac", "#b6d5f8"],
}
SYMBOLS = ["circle", "diamond", "square"]


def base(theme, height=380, y_format=None, legend=True):
    fig = go.Figure()
    axis = {
        "gridcolor": theme["grid"],
        "linecolor": theme["axis"],
        "zeroline": False,
        "tickfont": {"color": theme["muted"]},
        "title": {"font": {"color": theme["muted"]}},
        "automargin": True,
    }
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 36 if legend else 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "system-ui, sans-serif", "color": theme["ink"], "size": 13},
        showlegend=legend,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": theme["surface"], "font": {"color": theme["ink"]}},
        xaxis={**axis, "showgrid": False},
        yaxis={**axis, "tickformat": y_format},
    )
    return fig


def lines(theme, frame, colors=None, y_format=",.0f", hover=",.2f", height=380, title=None):
    """One line per column. Colours follow the column order given in `colors`."""
    colors = colors or theme["series"]
    fig = base(theme, height, y_format, legend=frame.shape[1] > 1)
    for name, color in zip(frame, colors, strict=False):
        fig.add_scatter(
            x=frame.index,
            y=frame[name],
            name=name,
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate=f"%{{y:{hover}}}",
        )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text=title)
    return fig


def area_below_zero(theme, series, title):
    fig = lines(theme, series.to_frame(), y_format=".0%", hover=".1%", height=240, title=title)
    fig.update_traces(fill="tozeroy", line={"width": 1.5})
    return fig


def label_side(table, code):
    """Put a name beside its marker when another marker sits just above it."""
    x, y = table["volatility"], table["yearly_return"]
    above = (y - y[code]).between(1e-9, 0.09 * (y.max() - y.min()))
    close = (x - x[code]).abs() < 0.06 * (x.max() - x.min())
    return "middle right" if (above & close).any() else "top center"


def risk_return(theme, table, selected=None):
    """Scatter of volatility and return, one marker style per risk group."""
    fig = base(theme, 470, ".0%")
    for i, group in enumerate(GROUPS):
        part = table[table["group"] == group]
        fig.add_scatter(
            x=part["volatility"],
            y=part["yearly_return"],
            name=group,
            mode="markers+text",
            text=part.index,
            textposition=[label_side(table, code) for code in part.index],
            textfont={"size": 10, "color": theme["muted"]},
            customdata=part[["name", "max_drawdown"]],
            marker={
                "size": 12,
                "color": theme["groups"][i],
                "symbol": SYMBOLS[i],
                "line": {"width": 2, "color": theme["surface"]},
            },
            hovertemplate="<b>%{customdata[0]}</b><br>Return %{y:.1%} a year"
            "<br>Volatility %{x:.1%}<br>Deepest fall %{customdata[1]:.0%}<extra></extra>",
        )
    fig.update_xaxes(title_text="Volatility (a year)", tickformat=".0%")
    fig.update_yaxes(title_text="Return (a year)")
    return fig


def bars(theme, series, x_format=".1%", title=None, reference=None, reference_name=""):
    """Horizontal bars in the order given, first item on top."""
    fig = base(theme, 80 + 24 * len(series), legend=False)
    fig.add_bar(
        x=series.values,
        y=list(series.index),
        orientation="h",
        marker={"color": theme["series"][0], "cornerradius": 4},
        hovertemplate=f"<b>%{{y}}</b><br>%{{x:{x_format}}}<extra></extra>",
    )
    fig.update_layout(bargap=0.35)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, tickformat=x_format, title_text=title)
    if reference is not None:
        fig.add_vline(x=reference, line={"color": theme["ink"], "width": 1})
        fig.add_annotation(
            x=reference, y=1, yref="paper", yanchor="bottom", text=reference_name, showarrow=False
        )
        fig.update_layout(margin={"t": 32})
    return fig


def share_bars(theme, table):
    """Two bars per stock: part of the money and part of the risk."""
    fig = base(theme, 110 + 44 * len(table))
    for name, color in zip(table, theme["series"], strict=False):
        fig.add_bar(
            x=table[name],
            y=list(table.index),
            name=name,
            orientation="h",
            marker={"color": color, "cornerradius": 4},
            hovertemplate="%{y}: %{x:.1%}<extra>" + name + "</extra>",
        )
    fig.update_layout(bargap=0.3, bargroupgap=0.1)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, tickformat=".0%")
    return fig


def correlation(theme, corr):
    fig = base(theme, 640, legend=False)
    ramp = [[i / 2, color] for i, color in enumerate(theme["ramp"])]
    fig.add_heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        zmin=0,
        zmax=1,
        colorscale=ramp,
        xgap=2,
        ygap=2,
        colorbar={"title": "", "thickness": 10, "outlinewidth": 0},
        hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
    )
    fig.update_xaxes(tickangle=-90, tickfont={"size": 10}, dtick=1)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont={"size": 10}, dtick=1)
    return fig
