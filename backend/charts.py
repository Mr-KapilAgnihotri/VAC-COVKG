"""
VISUALISATION: answer -> one Plotly figure (sent to the UI as JSON) + the table behind it.

Chart choice follows the job the data does (as in the prototype):
    ranking / comparison         -> horizontal bar (sorted, longest on top)
    parts of a whole (share)     -> donut (top 6 + "Other"; more slices are unreadable)
    change over time (trend)     -> lines (one per place, at most 8)
    "where" by country           -> world choropleth (one hue, light -> dark)
    breakdown                    -> bar, labelled with the share when shares are valid
Colour rules (colour-blind-validated palette): categorical hues in a FIXED order, never cycled;
magnitude in ONE hue, light -> dark (never a rainbow); recessive grid, thin marks, automargin on axes.
Maps use the bundled TopoJSON (frontend/static/topojson): no CDN needed, also for the PDF.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_SCALE = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
FOCUS, CONTEXT, MUTED = SERIES[0], "#a9a8a1", "#898781"
GRID = "rgba(137,135,129,0.22)"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MAX_LINES, MAX_BARS, DONUT_TOP = 8, 25, 6
MAP_WORDS = re.compile(r"\b(map|where|geograph\w*|world|globe|spatial\w*)\b", re.I)


def _layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 460,
            legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", y=0.98, yref="container", yanchor="top", font=dict(size=15)),
        font=dict(family=FONT, size=13), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=30, t=95 if legend else 60, b=40), height=height, showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font=dict(family=FONT)), bargap=0.25)
    fig.update_xaxes(title_text=x_title, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED),
                     automargin=True)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED),
                     automargin=True)
    return fig


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}"


LABEL_MAX = 38


def bar(df: pd.DataFrame, title: str, value_label: str, highlight: list | None = None,
        share: bool = False) -> go.Figure:
    d = df.sort_values("value", ascending=True).tail(MAX_BARS)
    colors = [FOCUS if not highlight or n in highlight else CONTEXT for n in d["name"]]
    text = [f"{fmt(v)}  ({s:.1f}%{' of deaths' if 'mentioning' in value_label else ''})" if share and pd.notna(s) else fmt(v)
            for v, s in zip(d["value"], d["share"] if "share" in d else [np.nan] * len(d))]
    # long category names (CDC: "Intentional and unintentional injury, poisoning, and other adverse events")
    # squeeze the plot: shortened on the axis, in full on hover
    short = [n if len(str(n)) <= LABEL_MAX else str(n)[:LABEL_MAX - 1].rstrip(" ,") + "…" for n in d["name"]]
    fig = go.Figure(go.Bar(y=short, x=d["value"], orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=text, textposition="outside", cliponaxis=False, customdata=list(d["name"]),
                           hovertemplate="%{customdata}<br>" + value_label + ": %{x:,.0f}<extra></extra>"))
    fig = _layout(fig, title, value_label, "", height=max(320, 34 * len(d) + 120), legend=False)
    if len(d) and d["value"].max() > 0:      # room for the value labels outside the longest bars
        fig.update_xaxes(range=[0, float(d["value"].max()) * (1.45 if share else 1.18)])
    return fig


def donut(df: pd.DataFrame, title: str, value_label: str) -> go.Figure:
    d = df.sort_values("value", ascending=False)
    if len(d) > DONUT_TOP + 1:
        rest = d.iloc[DONUT_TOP:]
        d = pd.concat([d.head(DONUT_TOP), pd.DataFrame([{"name": f"Other ({len(rest)})", "value": rest["value"].sum()}])])
    colors = SERIES[: len(d)] if len(d) <= DONUT_TOP else SERIES[:DONUT_TOP] + [CONTEXT]
    fig = go.Figure(go.Pie(labels=d["name"], values=d["value"], hole=0.55, sort=False, direction="clockwise",
                           marker=dict(colors=colors, line=dict(color="rgba(255,255,255,0.9)", width=2)),
                           textinfo="percent", textposition="outside",
                           hovertemplate="%{label}<br>" + value_label + ": %{value:,.0f}<br>%{percent}<extra></extra>"))
    fig = _layout(fig, title, height=460)
    fig.update_layout(legend=dict(orientation="v", x=1.02, y=0.5, xanchor="left", yanchor="middle"))
    return fig


def _period_axis(periods: pd.Series, grain: str) -> pd.Series:
    if grain == "year":
        return periods.astype(str)
    return pd.to_datetime(periods, format="%Y-%m" if grain == "month" else "%Y-%m-%d", errors="coerce")


def lines(df: pd.DataFrame, title: str, value_label: str, grain: str) -> go.Figure:
    """df: period, series, value."""
    fig = go.Figure()
    order = df.groupby("series")["value"].sum().sort_values(ascending=False).index.tolist()[:MAX_LINES]
    hover_x = {"day": "%{x|%d %b %Y}", "month": "%{x|%b %Y}", "year": "%{x}"}[grain]
    for i, s in enumerate(order):
        sub = df[df["series"] == s].sort_values("period")
        fig.add_scatter(x=_period_axis(sub["period"], grain), y=sub["value"], mode="lines+markers" if len(sub) < 40 else "lines",
                        name=s, line=dict(color=SERIES[i], width=2), marker=dict(size=5),
                        hovertemplate=hover_x + "<br>" + s + ": %{y:,.0f}<extra></extra>")
    fig = _layout(fig, title, "", f"{value_label} per {grain}", legend=len(order) > 1)
    fig.update_layout(hovermode="x unified")
    return fig


def choropleth(df: pd.DataFrame, title: str, value_label: str) -> go.Figure:
    fig = go.Figure(go.Choropleth(
        locations=df["name"], locationmode="country names", z=df["value"], text=df["name"],
        colorscale=SEQ_SCALE, zmin=0, marker_line_color="rgba(255,255,255,0.8)", marker_line_width=0.5,
        colorbar=dict(title=dict(text=value_label, side="right"), thickness=12, outlinewidth=0),
        hovertemplate="%{text}<br>" + value_label + ": %{z:,.0f}<extra></extra>"))
    fig.update_geos(showcountries=True, countrycolor="rgba(137,135,129,0.5)", showcoastlines=False,
                    showland=True, landcolor="rgba(137,135,129,0.10)", showocean=False, showframe=False,
                    projection_type="natural earth", bgcolor="rgba(0,0,0,0)", resolution=110,
                    fitbounds="locations")                     # zoom to the countries shown
    fig = _layout(fig, title, height=520, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=10))
    return fig


def build(op: str, plans: list[dict], data: list[list[dict]], question: str, title: str,
          highlight: list | None = None, mentions: bool = False) -> tuple[str | None, list[dict], str]:
    """(figure JSON, table rows, chart kind). op = the user's operation; plans/data as Answer holds them."""
    if not plans or not any(data):
        return None, [], "none"
    measure = plans[0].get("measure")
    label = "New deaths" if measure == "Deaths" else "New cases"
    if mentions:                      # overlapping conditions: counts of death records mentioning each one
        label = "COVID deaths mentioning it"
    if op in ("trend", "profile"):
        df = pd.DataFrame([r for rows in data for r in rows])
        grain = plans[0]["time"]["grain"]
        table = df[["period", "series", "value"]].to_dict("records")
        return lines(df, title, label, grain).to_json(), table, "lines"
    df = pd.DataFrame([r for rows in data for r in rows]).rename(columns={"group": "name"})
    df = df.drop_duplicates(subset=["name", "value"])
    level = plans[0].get("group_by")
    table = [{k: r[k] for k in ("name", "value", "share") if k in r and pd.notna(r[k])} for r in df.to_dict("records")]
    if op == "share" and len(df) >= 2:
        return donut(df, title, label).to_json(), table, "donut"
    if level == "country" and len(plans) == 1 and len(df) >= 3 and MAP_WORDS.search(question):
        return choropleth(df, title, label).to_json(), table, "map"
    share = "share" in df and df["share"].notna().any()
    return bar(df, title, label, highlight, share).to_json(), table, "bar"
