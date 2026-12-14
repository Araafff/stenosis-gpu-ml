"""Stenosis Non-Newtonian Effect Explorer (Hugging Face Space edition).

Streamlit app: predict E (%) with the trained MLP, compare it with saved
OpenLB CUDA CFD results for artery shapes the network never saw, and inspect
the saved Newtonian and Carreau-Yasuda flow fields. Every chart can be
downloaded as a 600 dpi PNG.

Repository edition: the results table and trained model come from ../results;
the trained network's exact weights are evaluated with NumPy (mlp_numpy.py),
so PyTorch is not needed. The CFD flow fields are optional: put them in
../data/cases (see tools/build_field_data.py) to enable the Flow contours tab.
"""

from __future__ import annotations

import io
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

from mlp_numpy import NumpyMLP

REPO = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO / "results"
DATASET_CSV = RESULTS_DIR / "dataset.csv"
MODEL_DIR = RESULTS_DIR / "model"
SOLVER_TIMES_CSV = RESULTS_DIR / "cfd_solver_times.csv"
CASES_DIR = REPO / "data" / "cases"          # optional CFD field data, not in the repository

H_MM = 3.0                    # channel height
CENTRE_MM = 24.0              # stenosis centre (same for every case)
DOMAIN_MM = 60.0
REF_WINDOW_MM = (4 * H_MM, 5 * H_MM)        # upstream Newtonian reference
DOWN_WINDOW_MM = (9 * H_MM, 14 * H_MM)      # downstream averaging window
THRESHOLD = 10.0
CLOSE_PP = 0.5                # "close to the threshold" note
SPEEDS = (0.01, 0.05, 0.10, 0.20)
FLUID_MATERIALS = (1, 3, 4)
DPI = 600
SCREEN_DPI = 96               # Plotly lays out in CSS pixels (96 per inch)

# ---- colours (Okabe-Ito-style, colour-blind safe; CFD in black)
INK = "#000000"
INK_2 = "#444444"
C_MLP = "#0072b2"
C_BASE = "#e69f00"
C_NEWT = "#009e73"
C_CY = "#cc3d8f"
C_THRESH = "#d62728"
STATUS = {
    "above": ("#c0392b", "#fdeeee", "#f3b9b9", "▲"),
    "below": ("#1e8449", "#ebf8ee", "#a9dfb3", "▼"),
}
PARULA = ["#352a87", "#0f5cdd", "#1481d6", "#06a4ca", "#2eb7a4", "#87bf77", "#d1bb59", "#fec832", "#f9fb0e"]
COLORMAPS = {
    "Parula": [[i / (len(PARULA) - 1), c] for i, c in enumerate(PARULA)],
    "Viridis": "Viridis",
    "Cividis": "Cividis",
}
DIVERGING = "RdBu_r"
MARKER_RAMP = [[0.0, "#9ecae1"], [0.35, "#4292c6"], [0.7, "#08519c"], [1.0, "#08306b"]]
FONT = "Arial, 'Liberation Sans', Helvetica, sans-serif"

FIELDS = {
    "Velocity magnitude": dict(col="speed", unit="m/s", scale=1.0, fmt=".4f", log=False),
    "Axial velocity uₓ": dict(col="ux", unit="m/s", scale=1.0, fmt=".4f", log=False),
    "Viscosity": dict(col="visc", unit="mPa·s", scale=1e3, fmt=".3f", log=True),
    "Shear rate": dict(col="shear", unit="1/s", scale=1.0, fmt=".1f", log=True),
    "Gauge pressure": dict(col="p", unit="Pa", scale=1.0, fmt=".2f", log=False),
}

st.set_page_config(
    page_title="Stenosis Non-Newtonian Effect Explorer",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1320px;}
.hero {background: linear-gradient(120deg, #4c0d12 0%, #7f1820 55%, #a8323a 100%);
       border-radius: 18px; padding: 24px 30px 22px; color: #fff; margin-bottom: 16px;
       box-shadow: 0 10px 28px rgba(76, 13, 18, .20);}
.hero h1 {color: #fff !important; font-size: 2.0rem; margin: 0 0 8px; font-weight: 750; padding: 0;}
.hero p {color: rgba(255,255,255,.92); margin: 0; max-width: 940px; font-size: 1.02rem; line-height: 1.55;}
.hero .chips {margin-top: 14px;}
.hero .chip {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.24);
             color: #fff; padding: 3px 11px; border-radius: 999px; font-size: .8rem; margin: 0 6px 4px 0;}
.card {background: #fff; border: 1px solid rgba(11,11,11,.09); border-radius: 14px; padding: 15px 18px 14px;
       box-shadow: 0 2px 10px rgba(0,0,0,.035); height: 100%; min-height: 118px;}
.card .t {font-size: .78rem; color: #555; font-weight: 650; letter-spacing: .03em; text-transform: uppercase;
          display: flex; align-items: center; gap: 8px;}
.card .sw {width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none;}
.card .v {font-size: 2.0rem; font-weight: 750; color: #111; margin: 6px 0 2px; line-height: 1.1;}
.card .v small {font-size: 1.0rem; color: #555; font-weight: 600;}
.card .s {font-size: .84rem; color: #555; line-height: 1.4;}
.status {border-radius: 14px; padding: 14px 18px; margin: 16px 0 6px; border: 1px solid;
         display: flex; gap: 14px; align-items: flex-start;}
.status .ic {font-size: 1.25rem; line-height: 1.35; font-weight: 700;}
.status .h {font-weight: 700; color: #111; font-size: 1.02rem;}
.status .b {color: #333; font-size: .92rem; line-height: 1.5; margin-top: 2px;}
.section {font-size: 1.12rem; font-weight: 700; color: #111; margin: 22px 0 2px;}
.sub {color: #555; font-size: .9rem; margin-bottom: 8px; line-height: 1.5;}
.step {display: flex; gap: 12px; align-items: flex-start; margin: 10px 0;}
.step .n {flex: none; width: 28px; height: 28px; border-radius: 50%; background: #7f1820; color: #fff;
          font-weight: 700; display: flex; align-items: center; justify-content: center; font-size: .9rem;}
.step .x {line-height: 1.5; color: #222;}
.note {background: #f7f7f8; border-radius: 12px; padding: 12px 16px; color: #333; font-size: .9rem;
       line-height: 1.55; border: 1px solid rgba(11,11,11,.06); margin: 8px 0;}
section[data-testid="stSidebar"] .sidebrand {font-weight: 750; font-size: 1.05rem; color: #7f1820; margin-bottom: 2px;}
.stTabs [data-baseweb="tab-list"] {gap: 4px; border-bottom: 1px solid #e7e7e7;}
.stTabs [data-baseweb="tab"] {height: 44px; padding: 0 16px; font-weight: 600;}
div[data-testid="stDownloadButton"] {display: flex; justify-content: flex-end; margin-top: -6px;}
.lim {font-size: .84rem; color: #7f1820; font-weight: 650; margin: 2px 0 -4px;}
.result {display: grid; grid-template-columns: 1.25fr 1fr 1fr; border: 1px solid rgba(11,11,11,.10);
         border-radius: 18px; background: #fff; box-shadow: 0 6px 20px rgba(0,0,0,.05); margin: 18px 0 6px;
         overflow: hidden;}
.result > div {padding: 22px 26px;}
.result > div + div {border-left: 1px solid #ececec;}
.result .lbl {font-size: .78rem; text-transform: uppercase; color: #555; font-weight: 650; letter-spacing: .03em;}
.result .big {font-size: 3.3rem; font-weight: 800; color: #111; line-height: 1.05; margin: 8px 0 6px;}
.result .big small {font-size: 1.5rem; color: #555; font-weight: 650;}
.result .mid {font-size: 1.35rem; font-weight: 750; margin: 10px 0 6px; line-height: 1.25;}
.result .small {font-size: .88rem; color: #555; line-height: 1.45;}
</style>
"""


# --------------------------------------------------------------------------- data

def find_run_dir() -> Path:
    needed = ("metrics.json", "mlp_weights.json", "scaler.json", "heldout_predictions.csv")
    missing = [n for n in needed if not (MODEL_DIR / n).exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files in {MODEL_DIR}: {', '.join(missing)}")
    return MODEL_DIR


@st.cache_resource(show_spinner=False)
def load_model(run_dir: str):
    run = Path(run_dir)
    scaler = json.loads((run / "scaler.json").read_text(encoding="utf-8"))
    return NumpyMLP(run), scaler


@st.cache_data(show_spinner=False)
def load_tables(run_dir: str):
    run = Path(run_dir)
    data = pd.read_csv(DATASET_CSV)
    held = pd.read_csv(run / "heldout_predictions.csv")
    held = held[["case_id", "mlp_E_percent", "baseline_E_percent",
                 "mlp_absolute_error_pp", "baseline_absolute_error_pp"]]
    cases = data.merge(held, on="case_id", how="left", validate="one_to_one")
    cases["S_pct"] = (cases["S_height_reduction"] * 100).round(2)
    cases["L_mm"] = (cases["full_stenosis_length_m"] * 1000).round(3)
    cases["U"] = cases["Umean_m_per_s"].round(4)
    geoms = (cases.groupby("geometry_id", as_index=False)
             .agg(S_pct=("S_pct", "first"), L_mm=("L_mm", "first"), n_speeds=("U", "size"))
             .sort_values(["S_pct", "L_mm"]))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    return cases, geoms, metrics


def predict(model, scaler, s_frac, l_m, u):
    return model.predict(s_frac, l_m, u)


@st.cache_data(show_spinner=False, max_entries=16)
def load_field(case_id: str, model_dir: str):
    with np.load(CASES_DIR / case_id / model_dir / "field.npz") as z:
        dx = float(z["dx_m"])
        ny, nx = z["material"].shape
        out = {"x_mm": np.arange(nx) * dx * 1e3, "y_mm": np.arange(ny) * dx * 1e3}
        for name in ("ux", "p", "shear", "visc"):
            out[name] = z[name]
        out["speed"] = np.hypot(z["ux"].astype(np.float64), z["uy"].astype(np.float64)).astype(np.float32)
    return out


@st.cache_data(show_spinner=False, max_entries=32)
def load_wss(case_id: str, model_dir: str) -> pd.DataFrame:
    df = pd.read_csv(CASES_DIR / case_id / model_dir / "wall_wss.csv.gz",
                     usecols=["x_m", "y_m", "wall", "WSS_magnitude_Pa"])
    df["x_mm"] = df["x_m"] * 1e3
    return df


def wall_profile(s_frac: float, l_mm: float, x_mm: np.ndarray) -> np.ndarray:
    inside = np.abs(x_mm - CENTRE_MM) <= l_mm / 2
    b = s_frac * H_MM / 4 * (1 + np.cos(2 * np.pi * (x_mm - CENTRE_MM) / l_mm))
    return np.where(inside, b, 0.0)


def status_of(e: float) -> str:
    return "above" if e > THRESHOLD else "below"


# --------------------------------------------------------------------------- figure export

@lru_cache(maxsize=48)
def _png_600dpi(fig_json: str, width_in: float, height_in: float) -> bytes:
    from PIL import Image

    fig = pio.from_json(fig_json)
    png = fig.to_image(format="png", width=round(width_in * SCREEN_DPI), height=round(height_in * SCREEN_DPI),
                       scale=DPI / SCREEN_DPI)
    image = Image.open(io.BytesIO(png))
    out = io.BytesIO()
    image.save(out, format="PNG", dpi=(DPI, DPI))
    return out.getvalue()


@st.cache_data(show_spinner=False)
def cfd_pair_minutes() -> tuple[float, float]:
    """Median and maximum GPU solver wall time (minutes) of one Newtonian + Carreau-Yasuda pair."""
    try:
        minutes = pd.read_csv(SOLVER_TIMES_CSV)["pair_solver_wall_s"].to_numpy() / 60
    except (OSError, KeyError, ValueError):
        return float("nan"), float("nan")
    return (float(np.median(minutes)), float(np.max(minutes))) if len(minutes) else (float("nan"), float("nan"))


def speedup_text(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.0f} million×"
    if x >= 1e3:
        return f"{x / 1e3:.0f} thousand×"
    return f"{x:.0f}×"


def show(fig: go.Figure, name: str, size_in: tuple[float, float]) -> None:
    """Render a chart and offer a 600 dpi PNG (generated only when clicked)."""
    st.plotly_chart(fig, width="stretch", key=f"chart_{name}", config={"displayModeBar": False})
    fig_json = fig.to_json()
    st.download_button(
        f"600 dpi PNG ({size_in[0]:g} × {size_in[1]:g} in)",
        data=lambda: _png_600dpi(fig_json, size_in[0], size_in[1]),
        file_name=f"{name}_600dpi.png", mime="image/png", on_click="ignore",
        key=f"dl_{name}", type="tertiary", icon=":material/download:",
    )


# --------------------------------------------------------------------------- UI helpers

def card(title: str, value: str, sub: str, swatch: str | None = None) -> str:
    sw = f'<span class="sw" style="background:{swatch}"></span>' if swatch else ""
    return f'<div class="card"><div class="t">{sw}{title}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def status_banner(e: float) -> str:
    key = status_of(e)
    color, bg, border, icon = STATUS[key]
    if key == "above":
        head = f"Above the 10 % threshold: non-Newtonian modelling recommended (E ≈ {e:.1f} %)"
        body = ("The shear-thinning Carreau–Yasuda model changes the downstream wall shear stress by about "
                f"{e:.0f} % of the upstream Newtonian value, so a Newtonian simulation would misrepresent it.")
    else:
        head = f"At or below the 10 % threshold: a Newtonian model is adequate (E ≈ {e:.1f} %)"
        body = "The shear-thinning effect on downstream wall shear stress stays within the 10 % screening tolerance."
    if abs(e - THRESHOLD) < CLOSE_PP:
        body += f" This case is close to the threshold (within {CLOSE_PP:g} pp)."
    return (f'<div class="status" style="background:{bg};border-color:{border}">'
            f'<div class="ic" style="color:{color}">{icon}</div>'
            f'<div><div class="h">{head}</div><div class="b">{body}</div></div></div>')


def pub(fig: go.Figure, height: int, legend: bool = True, top: int | None = None) -> go.Figure:
    """Publication style: white background, black left/bottom axis lines, outside ticks, no gridlines."""
    fig.update_layout(
        template="simple_white", height=height,
        font=dict(family=FONT, size=14, color=INK),
        margin=dict(l=70, r=24, t=top if top is not None else (64 if legend else 24), b=60),
        paper_bgcolor="white", plot_bgcolor="white",
        hoverlabel=dict(bgcolor="white", bordercolor="#888", font=dict(family=FONT, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=13), bgcolor="rgba(0,0,0,0)", itemwidth=30),
    )
    axis = dict(showline=True, linecolor=INK, linewidth=1, mirror=False, ticks="outside", ticklen=5,
                tickwidth=1, tickcolor=INK, showgrid=False, zeroline=False,
                title_font=dict(size=15, color=INK), tickfont=dict(size=13, color=INK))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font=dict(family=FONT, size=14, color=INK))
    # Subplot titles (paper-referenced) sit a little above their panel so they never touch the data.
    fig.for_each_annotation(lambda a: a.update(yanchor="bottom", yshift=8) if a.yref == "paper" else None)
    return fig


def threshold_line(fig: go.Figure, x_range, **kwargs) -> None:
    """Dotted 10 % line, named in the legend so no label sits on the data."""
    fig.add_trace(go.Scatter(x=list(x_range), y=[THRESHOLD, THRESHOLD], mode="lines", name="10 % threshold",
                             line=dict(color=C_THRESH, width=1.5, dash="dot"), hoverinfo="skip", **kwargs))


def section(title: str, sub: str = "", top: int | None = None) -> None:
    style = f' style="margin-top:{top}px"' if top is not None else ""
    st.markdown(f'<div class="section"{style}>{title}</div>' + (f'<div class="sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def geom_label(row) -> str:
    return f"{row.geometry_id}  ·  {row.S_pct:.0f} % narrowing  ·  {row.L_mm:.2f} mm long"


def speed_label(u: float) -> str:
    return f"{u:.2f} m/s"


def log_ticks(lo: float, hi: float):
    vals = [m * 10.0 ** k for k in range(-3, 6) for m in (1, 2, 5)]
    vals = [v for v in vals if lo <= np.log10(v) <= hi]
    return [float(np.log10(v)) for v in vals], [f"{v:g}" for v in vals]


# --------------------------------------------------------------------------- figures

def geometry_figure(s_frac: float, l_mm: float, speed: float) -> go.Figure:
    x = np.linspace(0, DOMAIN_MM, 1201)
    b = wall_profile(s_frac, l_mm, x)
    fig = go.Figure()
    for x0, x1, label in ((*REF_WINDOW_MM, "Reference"), (*DOWN_WINDOW_MM, "Downstream window")):
        fig.add_shape(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=0, y1=H_MM, fillcolor="#bbbbbb",
                      opacity=0.3, line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=H_MM + 0.45, text=label, showarrow=False, yanchor="bottom",
                           font=dict(size=12, color=INK_2))
    wall_fill = "#c8c8c8"
    fig.add_trace(go.Scatter(x=x, y=np.full_like(x, -0.35), line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=b, fill="tonexty", fillcolor=wall_fill, line=dict(color=INK, width=1.5),
                             hovertemplate="x = %{x:.2f} mm<br>bottom wall = %{y:.3f} mm<extra></extra>",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=H_MM - b, line=dict(color=INK, width=1.5),
                             hovertemplate="x = %{x:.2f} mm<br>top wall = %{y:.3f} mm<extra></extra>",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=np.full_like(x, H_MM + 0.35), fill="tonexty", fillcolor=wall_fill,
                             line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_annotation(x=1.0, y=H_MM / 2, xanchor="left", showarrow=False,
                       text=f"<b>→ U = {speed:.2f} m/s</b>", font=dict(size=13, color=INK))
    fig.add_annotation(x=CENTRE_MM + l_mm / 2 + 1.0, y=H_MM / 2, xanchor="left", showarrow=False,
                       text=f"throat {H_MM * (1 - s_frac):.2f} mm", font=dict(size=12, color=INK_2))
    fig.update_xaxes(range=[0, DOMAIN_MM], title="x (mm)")
    fig.update_yaxes(range=[-0.35, H_MM + 1.25], title="y (mm)", tickvals=[0, 3])
    return pub(fig, 270, legend=False)


def speed_curve_figure(model, scaler, s_frac, l_m, cases, gid, speed) -> go.Figure:
    us = np.array(SPEEDS)
    mlp = predict(model, scaler, np.full(4, s_frac), np.full(4, l_m), us)
    base = np.array([cases.loc[cases["U"] == round(u, 4), "E_percent"].median() for u in us])
    fig = go.Figure()
    threshold_line(fig, (0.008, 0.25))
    fig.add_trace(go.Scatter(x=us, y=base, name="Baseline", mode="markers",
                             marker=dict(symbol="square-open", size=12, color=C_BASE, line=dict(width=2)),
                             hovertemplate="%{x:.2f} m/s<br>baseline %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=us, y=mlp, name="MLP", mode="lines+markers",
                             line=dict(color=C_MLP, width=2), marker=dict(size=8),
                             hovertemplate="%{x:.2f} m/s<br>MLP %{y:.2f} %<extra></extra>"))
    if gid is not None:
        cfd = cases[cases["geometry_id"] == gid].sort_values("U")
        fig.add_trace(go.Scatter(x=cfd["U"], y=cfd["E_percent"], name="CFD", mode="markers",
                                 marker=dict(symbol="diamond", size=10, color=INK),
                                 hovertemplate="%{x:.2f} m/s<br>CFD %{y:.2f} %<extra></extra>"))
    sel = float(predict(model, scaler, s_frac, l_m, speed)[0])
    fig.add_trace(go.Scatter(x=[speed], y=[sel], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=C_MLP, width=2))))
    fig.update_xaxes(type="log", tickvals=list(SPEEDS), ticktext=[f"{u:.2f}" for u in SPEEDS],
                     range=[np.log10(0.008), np.log10(0.25)], title="Inlet mean speed U (m/s)")
    fig.update_yaxes(title="E (%)", range=[0, 105])
    return pub(fig, 330)


def field_figure(fn: dict, fc: dict, field: str, x_range, show_recirc: bool, cmap, s_frac, l_mm) -> go.Figure:
    spec = FIELDS[field]
    x = fn["x_mm"]
    keep = np.where((x >= x_range[0]) & (x <= x_range[1]))[0]
    stride = max(1, int(np.ceil(len(keep) / 900)))
    keep = keep[::stride]
    xs, ys = x[keep], fn["y_mm"]
    a = fn[spec["col"]][:, keep] * spec["scale"]
    b = fc[spec["col"]][:, keep] * spec["scale"]
    diff = b - a
    unit = spec["unit"]
    if spec["log"]:
        a_plot, b_plot = np.log10(np.clip(a, 1e-3, None)), np.log10(np.clip(b, 1e-3, None))
    else:
        a_plot, b_plot = a, b
    lo = float(np.nanmin([np.nanmin(a_plot), np.nanmin(b_plot)]))
    hi = float(np.nanmax([np.nanmax(a_plot), np.nanmax(b_plot)]))
    dmax = float(np.nanpercentile(np.abs(diff), 99.5)) or float(np.nanmax(np.abs(diff))) or 1.0

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.11,
                        subplot_titles=("(a) Newtonian", "(b) Carreau–Yasuda", "(c) Difference (b) − (a)"))
    hover = "x = %{x:.2f} mm<br>y = %{y:.3f} mm<br>%{customdata:" + spec["fmt"] + "} " + unit + "<extra></extra>"
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=a_plot, customdata=a, coloraxis="coloraxis", hovertemplate=hover),
                  row=1, col=1)
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=b_plot, customdata=b, coloraxis="coloraxis", hovertemplate=hover),
                  row=2, col=1)
    fig.add_trace(go.Heatmap(x=xs, y=ys, z=diff, customdata=diff, coloraxis="coloraxis2",
                             hovertemplate=hover.replace("<br>%{customdata", "<br>Δ %{customdata")), row=3, col=1)
    wall = wall_profile(s_frac, l_mm, xs)
    for row in (1, 2, 3):
        for yy in (wall, H_MM - wall):
            fig.add_trace(go.Scatter(x=xs, y=yy, mode="lines", line=dict(color=INK, width=1.2),
                                     hoverinfo="skip", showlegend=False), row=row, col=1)
    if show_recirc:
        for row, f in ((1, fn), (2, fc)):
            ux = f["ux"][:, keep]
            if np.nanmin(ux) < 0:
                fig.add_trace(go.Contour(x=xs, y=ys, z=ux, showscale=False, contours=dict(
                    start=0, end=0, size=1, coloring="none"), line=dict(color="white", width=2, dash="dash"),
                    hoverinfo="skip", showlegend=False), row=row, col=1)
    cbar = dict(thickness=14, outlinewidth=1, outlinecolor=INK, ticks="outside", ticklen=4,
                tickfont=dict(size=12, color=INK))
    title = f"{field} ({unit})"
    main_bar = dict(cbar, title=dict(text=title, side="right", font=dict(size=13)), len=0.62, y=0.69)
    if spec["log"]:
        tv, tt = log_ticks(lo, hi)
        main_bar.update(tickvals=tv, ticktext=tt)
    fig.update_layout(
        coloraxis=dict(colorscale=cmap, cmin=lo, cmax=hi, colorbar=main_bar),
        coloraxis2=dict(colorscale=DIVERGING, cmid=0, cmin=-dmax, cmax=dmax,
                        colorbar=dict(cbar, title=dict(text=f"Δ ({unit})", side="right", font=dict(size=13)),
                                      len=0.28, y=0.13)),
    )
    for r in (1, 2, 3):
        fig.update_yaxes(title="y (mm)", range=[0, H_MM], tickvals=[0, 1.5, 3], row=r, col=1)
    fig.update_xaxes(range=[xs[0], xs[-1]])
    fig.update_xaxes(title="x (mm)", row=3, col=1)
    fig = pub(fig, 660, legend=False, top=48)
    fig.update_layout(plot_bgcolor="#bdbdbd", margin=dict(r=110))
    fig.update_annotations(font=dict(size=14, color=INK), xanchor="left", x=0, yanchor="bottom", yshift=6)
    return fig


def wss_figure(wn: pd.DataFrame, wc: pd.DataFrame, wall: str) -> go.Figure:
    fig = go.Figure()
    for x0, x1 in (REF_WINDOW_MM, DOWN_WINDOW_MM):
        fig.add_vrect(x0=x0, x1=x1, fillcolor="#bbbbbb", opacity=0.25, line_width=0, layer="below")
    for df, name, color, dash in ((wn, "Newtonian", C_NEWT, "solid"), (wc, "Carreau–Yasuda", C_CY, "dash")):
        d = df[df["wall"] == wall].sort_values("x_mm")
        fig.add_trace(go.Scatter(x=d["x_mm"], y=d["WSS_magnitude_Pa"], name=name, mode="lines",
                                 line=dict(color=color, width=2, dash=dash),
                                 hovertemplate="x = %{x:.2f} mm<br>|τw| = %{y:.4f} Pa<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Reference / downstream windows",
                             marker=dict(symbol="square", size=12, color="rgba(187,187,187,.5)")))
    fig.update_xaxes(title="x (mm)", range=[0, DOMAIN_MM])
    fig.update_yaxes(title="|τw| (Pa)", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return pub(fig, 340)


# --------------------------------------------------------------------------- app

st.markdown(CSS, unsafe_allow_html=True)

try:
    RUN_DIR = find_run_dir()
    MODEL, SCALER = load_model(str(RUN_DIR))
    CASES, GEOMS, METRICS = load_tables(str(RUN_DIR))
except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
    st.error(f"Could not load the trained model or dataset: {exc}")
    st.stop()

N_CASES, N_GEOMS = len(CASES), len(GEOMS)
GEOM_ROWS = {r.geometry_id: r for r in GEOMS.itertuples(index=False)}
GEOM_IDS = list(GEOMS["geometry_id"])

st.session_state.setdefault("S_pct", 40)
st.session_state.setdefault("L_mm", 4.50)
st.session_state.setdefault("U", 0.10)
st.session_state.setdefault("pick_geom", "geometry_010" if "geometry_010" in GEOM_ROWS else GEOM_IDS[0])
st.session_state.setdefault("flow_geom", st.session_state["pick_geom"])


def load_shape_into_inputs(gid_key: str) -> None:
    row = GEOM_ROWS[st.session_state[gid_key]]
    st.session_state["S_pct"] = int(round(row.S_pct))
    st.session_state["L_mm"] = float(row.L_mm)


S_FRAC = st.session_state["S_pct"] / 100
L_MM = float(st.session_state["L_mm"])
L_M = L_MM / 1000
U = float(st.session_state["U"])

# ---- hero
st.markdown(
    '<div class="hero">'
    "<h1>Stenosis Non-Newtonian Effect Explorer</h1>"
    "<p>An interactive tool for our 2D artery-stenosis CFD study. Enter a narrowing, stenosis length and inlet "
    "speed, and a GPU-trained neural network predicts <b>E</b>, the downstream wall-shear-stress difference "
    "between Carreau–Yasuda and Newtonian blood flow; E above 10 % means a non-Newtonian simulation is needed.</p>"
    "</div>",
    unsafe_allow_html=True,
)

tab_pred, tab_unseen, tab_flow, tab_perf, tab_calc, tab_guide = st.tabs(
    ["🎯  Predict", "🧪  Unseen-shape test", "🌊  Flow contours", "📊  Model performance", "⚡  Instant calculator",
     "📘  How to use"]
)

# ---- Predict
with tab_pred:
    with st.container(border=True):
        section("Artery inputs", "Set the narrowed artery and the inlet flow. Results below update instantly.", top=0)
        p1, p2, p3 = st.columns(3, gap="large")
        with p1:
            st.slider("Narrowing (height reduction, %)", min_value=20, max_value=60, step=5, key="S_pct",
                      help="How much of the 3 mm channel height is blocked at the throat. "
                           "40 % means the throat is 60 % of the normal height.")
        with p2:
            st.slider("Stenosis length (mm)", min_value=3.0, max_value=6.0, step=0.25, key="L_mm", format="%.2f",
                      help="Full axial length of the smooth cosine-shaped narrowing.")
        with p3:
            st.radio("Inlet mean speed (m/s)", SPEEDS, key="U", horizontal=True, format_func=lambda u: f"{u:.2f}",
                     help="The four inlet speeds simulated with CFD and used to train the network.")
    e_mlp = float(predict(MODEL, SCALER, S_FRAC, L_M, U)[0])
    e_base = float(CASES.loc[CASES["U"] == round(U, 4), "E_percent"].median())
    match = GEOMS[(np.isclose(GEOMS["S_pct"], S_FRAC * 100)) & (np.isclose(GEOMS["L_mm"], L_MM))]
    gid = match["geometry_id"].iloc[0] if len(match) else None
    cfd_row = CASES[(CASES["geometry_id"] == gid) & (CASES["U"] == round(U, 4))] if gid else CASES.iloc[0:0]

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        section("Artery geometry", "2D channel, 3 mm high and 60 mm long, with a cosine-shaped narrowing. "
                                   "Shaded bands mark where wall shear stress is measured for E.")
        show(geometry_figure(S_FRAC, L_MM, U), "geometry", (7.0, 2.4))
    with right:
        section("E across the four inlet speeds", "The ring marks your selected speed.")
        show(speed_curve_figure(MODEL, SCALER, S_FRAC, L_M, CASES, gid, U), "E_vs_speed", (5.0, 3.6))

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("MLP prediction", f"{e_mlp:.2f} <small>%</small>",
                     "Neural network trained on all CFD pairs", C_MLP), unsafe_allow_html=True)
    c2.markdown(card("Speed-only baseline", f"{e_base:.2f} <small>%</small>",
                     f"Median CFD E of all shapes at {U:.2f} m/s", C_BASE), unsafe_allow_html=True)
    if len(cfd_row):
        r = cfd_row.iloc[0]
        c3.markdown(card("CFD result", f"{r.E_percent:.2f} <small>%</small>",
                         f"{r.case_id} · {gid} · OpenLB CUDA", INK), unsafe_allow_html=True)
    elif gid:
        c3.markdown(card("CFD result", "—", f"{gid} was not simulated at {U:.2f} m/s"), unsafe_allow_html=True)
    else:
        same_u = GEOMS[GEOMS["geometry_id"].isin(CASES.loc[CASES["U"] == round(U, 4), "geometry_id"])]
        d = np.hypot((same_u["S_pct"] - S_FRAC * 100) / 40, (same_u["L_mm"] - L_MM) / 3)
        near = same_u.iloc[int(np.argmin(d))]
        near_e = CASES[(CASES["geometry_id"] == near.geometry_id) & (CASES["U"] == round(U, 4))]["E_percent"].iloc[0]
        c3.markdown(card("Nearest CFD shape", f"{near_e:.2f} <small>%</small>",
                         f"{near.S_pct:.0f} % · {near.L_mm:.2f} mm ({near.geometry_id})", INK),
                    unsafe_allow_html=True)

    st.markdown(status_banner(e_mlp), unsafe_allow_html=True)
    if len(cfd_row):
        st.caption("This shape is in the training data. For a prediction on a truly unseen shape, use the "
                   "**Unseen-shape test** tab.")

# ---- Instant calculator
with tab_calc:
    section("Instant E calculator",
            "Enter any artery inside the tested range and press <b>Compute E</b>. The trained network returns E "
            "in a fraction of a millisecond, instead of running a Newtonian and a Carreau–Yasuda CFD simulation.")
    s_lo, s_hi = float(CASES["S_pct"].min()), float(CASES["S_pct"].max())
    l_lo, l_hi = float(CASES["L_mm"].min()), float(CASES["L_mm"].max())
    st.session_state.setdefault("calc_S", 42.5)
    st.session_state.setdefault("calc_L", 4.20)
    st.session_state.setdefault("calc_U", 0.10)
    with st.form("calc_form", border=True):
        i1, i2, i3 = st.columns(3, gap="large")
        with i1:
            st.markdown(f'<div class="lim">Choose a value between {s_lo:g} and {s_hi:g} %</div>',
                        unsafe_allow_html=True)
            st.number_input("Narrowing (height reduction, %)", min_value=s_lo, max_value=s_hi, step=0.5,
                            format="%.1f", key="calc_S")
        with i2:
            st.markdown(f'<div class="lim">Choose a value between {l_lo:.2f} and {l_hi:.2f} mm</div>',
                        unsafe_allow_html=True)
            st.number_input("Stenosis length (mm)", min_value=l_lo, max_value=l_hi, step=0.05, format="%.2f",
                            key="calc_L")
        with i3:
            st.markdown('<div class="lim">Choose one of ' + ", ".join(f"{u:.2f}" for u in SPEEDS) + " m/s</div>",
                        unsafe_allow_html=True)
            st.selectbox("Inlet mean speed (m/s)", SPEEDS, format_func=lambda u: f"{u:.2f}", key="calc_U")
        st.form_submit_button("Compute E", type="primary", icon=":material/bolt:", width="stretch")

    s_c, l_c, u_c = float(st.session_state["calc_S"]), float(st.session_state["calc_L"]), float(st.session_state["calc_U"])
    reps = 200
    t0 = time.perf_counter()
    for _ in range(reps):
        e_c = float(predict(MODEL, SCALER, s_c / 100, l_c / 1000, u_c)[0])
    ms = (time.perf_counter() - t0) / reps * 1e3
    at_u = CASES[CASES["U"] == round(u_c, 4)]
    mae_u = float(at_u["mlp_absolute_error_pp"].mean())
    med_min, max_min = cfd_pair_minutes()
    exact = at_u[np.isclose(at_u["S_pct"], s_c) & np.isclose(at_u["L_mm"], l_c)]
    if len(exact):
        # A CFD simulation exists for exactly these inputs: report its result and verdict,
        # with the network's value alongside for comparison.
        sim = exact.iloc[0]
        e_show = float(sim.E_percent)
        main_label = "CFD result · simulated case"
        main_sub = (f"{sim.case_id} · network prediction {e_c:.2f} % "
                    f"(difference {abs(e_c - e_show):.2f} pp)")
    else:
        e_show = e_c
        main_label = "Predicted E"
        main_sub = f"± {mae_u:.2f} pp typical error at {u_c:.2f} m/s"
    verdict_key = status_of(e_show)
    v_color = STATUS[verdict_key][0]
    v_icon = STATUS[verdict_key][3]
    v_text = ("Non-Newtonian simulation needed" if verdict_key == "above"
              else "Non-Newtonian simulation not needed")
    v_sub = ("E is above the 10 % threshold." if verdict_key == "above"
             else "E is at or below the 10 % threshold: a Newtonian simulation is adequate.")
    st.markdown(
        '<div class="result">'
        f'<div><div class="lbl">{main_label}</div><div class="big">{e_show:.2f}<small> %</small></div>'
        f'<div class="small">{main_sub}<br>'
        f"Narrowing {s_c:.1f} % · length {l_c:.2f} mm · U = {u_c:.2f} m/s</div></div>"
        f'<div><div class="lbl">Verdict</div><div class="mid" style="color:{v_color}">{v_icon} {v_text}</div>'
        f'<div class="small">{v_sub}</div></div>'
        f'<div><div class="lbl">Computation time</div><div class="mid">{ms:.2f} ms</div>'
        f'<div class="small">CFD for the same answer: Newtonian + Carreau–Yasuda pair, median '
        f"{med_min:.0f} min (up to {max_min / 60:.1f} h) on an A100 GPU — about "
        f"{speedup_text(med_min * 60e3 / ms)} faster.</div></div>"
        "</div>",
        unsafe_allow_html=True)

# ---- Unseen-shape test
with tab_unseen:
    section("How well does the network predict an artery shape it has never seen?",
            "For each of the 48 shapes, the network was retrained from scratch without that shape (all of its "
            "speeds removed), then asked to predict it. The baseline uses only the median CFD E at the same speed "
            "from the other shapes.")
    a, b = st.columns([2.2, 1])
    with a:
        st.selectbox("Choose a held-out artery shape", GEOM_IDS, key="pick_geom",
                     format_func=lambda g: geom_label(GEOM_ROWS[g]))
    with b:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        st.button("Load this shape into Predict ↗", on_click=load_shape_into_inputs, args=("pick_geom",),
                  width="stretch")
    g = st.session_state["pick_geom"]
    sub = CASES[CASES["geometry_id"] == g].sort_values("U")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(card("Speeds simulated", f"{len(sub)}", ", ".join(f"{u:.2f}" for u in sub["U"]) + " m/s"),
                unsafe_allow_html=True)
    k2.markdown(card("MLP error", f"{sub['mlp_absolute_error_pp'].mean():.2f} <small>pp</small>",
                     "Mean |prediction − CFD| on this shape", C_MLP), unsafe_allow_html=True)
    k3.markdown(card("Baseline error", f"{sub['baseline_absolute_error_pp'].mean():.2f} <small>pp</small>",
                     "Mean |baseline − CFD| on this shape", C_BASE), unsafe_allow_html=True)
    agree = sum(status_of(m) == status_of(c) for m, c in zip(sub["mlp_E_percent"], sub["E_percent"]))
    k4.markdown(card("Verdict agreement", f"{agree}/{len(sub)}",
                     "MLP and CFD on the same side of 10 %"), unsafe_allow_html=True)

    l, r = st.columns([1, 1.15], gap="large")
    with l:
        section("Prediction error by speed", "Positive bars: the model over-predicts E.")
        fig = go.Figure()
        xs = [speed_label(u) for u in sub["U"]]
        fig.add_trace(go.Bar(x=xs, y=sub["mlp_E_percent"] - sub["E_percent"], name="MLP (held-out)",
                             marker=dict(color=C_MLP, line=dict(color=INK, width=0.8)),
                             hovertemplate="%{x}<br>MLP − CFD = %{y:+.2f} pp<extra></extra>"))
        fig.add_trace(go.Bar(x=xs, y=sub["baseline_E_percent"] - sub["E_percent"], name="Speed-only baseline",
                             marker=dict(color=C_BASE, line=dict(color=INK, width=0.8)),
                             hovertemplate="%{x}<br>baseline − CFD = %{y:+.2f} pp<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=INK, width=1))
        fig.update_layout(barmode="group", bargap=0.4, bargroupgap=0.1)
        fig.update_xaxes(title="Inlet mean speed")
        fig.update_yaxes(title="Prediction − CFD (pp)")
        show(pub(fig, 350), f"heldout_error_{g}", (5.0, 3.6))
    with r:
        section("Values", "E in %, errors in percentage points (pp).")
        tbl = pd.DataFrame({
            "Speed (m/s)": sub["U"].map(lambda u: f"{u:.2f}"),
            "Case": sub["case_id"],
            "CFD E": sub["E_percent"],
            "MLP E": sub["mlp_E_percent"],
            "Baseline E": sub["baseline_E_percent"],
            "MLP error": sub["mlp_absolute_error_pp"],
            "Baseline error": sub["baseline_absolute_error_pp"],
            "CFD verdict": sub["E_percent"].map(lambda e: "▲ > 10 %" if status_of(e) == "above" else "▼ ≤ 10 %"),
        })
        num = st.column_config.NumberColumn(format="%.2f")
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={c: num for c in ("CFD E", "MLP E", "Baseline E", "MLP error", "Baseline error")})
        st.markdown(
            '<div class="note">Each prediction here comes from a model that never saw this shape (48 separate '
            "leave-one-shape-out models). The <b>Predict</b> tab uses the final model trained on every shape.</div>",
            unsafe_allow_html=True)

# ---- Flow contours
def render_flow_tab() -> None:
    section("CFD flow fields: Newtonian vs Carreau–Yasuda",
            "OpenLB GPU results on the 2001 × 101 lattice. Grey areas are the artery walls. The vertical scale is "
            "stretched so the thin channel is readable.")
    f1, f2, f3, f4, f5 = st.columns([2.1, 1.0, 1.3, 1.0, 1.3])
    with f1:
        fg = st.selectbox("Artery shape", GEOM_IDS, key="flow_geom",
                          format_func=lambda g: geom_label(GEOM_ROWS[g]))
    avail = CASES[CASES["geometry_id"] == fg].sort_values("U")
    with f2:
        fu = st.selectbox("Inlet speed", list(avail["U"]), format_func=speed_label, key="flow_speed",
                          index=len(avail) - 1)
    with f3:
        field = st.selectbox("Quantity", list(FIELDS), key="flow_field")
    with f4:
        cmap_name = st.selectbox("Colour map", list(COLORMAPS), key="flow_cmap")
    with f5:
        view = st.selectbox("View", ["Stenosis region", "Full domain"], key="flow_view")
    show_recirc = st.toggle("Outline recirculation zones (white dashed line, uₓ = 0)", value=True)
    case = avail[avail["U"] == fu].iloc[0]
    if not (CASES_DIR / case.case_id / "newtonian" / "field.npz").exists():
        st.info("The CFD flow-field data (about 700 MB) is not included in this repository, so the contour "
                "and wall-shear plots are unavailable here. Every other tab works from the files in `results/`. "
                "See the README for how to add the field data to `data/cases/`.")
        return
    x_range = (6.0, 45.0) if view == "Stenosis region" else (0.0, DOMAIN_MM)

    with st.spinner("Loading CFD fields…"):
        try:
            fn = load_field(case.case_id, "newtonian")
            fc = load_field(case.case_id, "carreau_yasuda")
            wn = load_wss(case.case_id, "newtonian")
            wc = load_wss(case.case_id, "carreau_yasuda")
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Could not read the fields for {case.case_id}: {exc}")
            return

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(card("CFD E", f"{case.E_percent:.2f} <small>%</small>", f"{case.case_id}", INK),
                unsafe_allow_html=True)
    m2.markdown(card("Held-out MLP E", f"{case.mlp_E_percent:.2f} <small>%</small>",
                     f"error {case.mlp_absolute_error_pp:.2f} pp", C_MLP), unsafe_allow_html=True)
    m3.markdown(card("Pressure drop", f"{case.newtonian_pressure_drop_Pa:.2f} <small>Pa</small>",
                     f"Newtonian · Carreau–Yasuda {case.carreau_yasuda_pressure_drop_Pa:.2f} Pa"),
                unsafe_allow_html=True)
    m4.markdown(card("Downstream mean WSS", f"{case.newtonian_downstream_mean_WSS_Pa:.3f} <small>Pa</small>",
                     f"Newtonian · Carreau–Yasuda {case.carreau_yasuda_downstream_mean_WSS_Pa:.3f} Pa"),
                unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    field_slug = field.split()[0].lower()
    show(field_figure(fn, fc, field, x_range, show_recirc, COLORMAPS[cmap_name],
                      case.S_height_reduction, case.full_stenosis_length_m * 1000),
         f"contour_{case.case_id}_{field_slug}_{cmap_name.lower()}", (7.2, 6.4))
    if FIELDS[field]["log"]:
        st.caption(f"{field} spans several orders of magnitude, so its colour scale is logarithmic.")

    section("Wall shear stress along the wall",
            "E compares the two curves inside the downstream window, normalised by the Newtonian WSS "
            "in the upstream reference window (both shaded). E uses both walls; pick one to view.")
    wall = st.radio("Wall", ["bottom", "top"], horizontal=True, key="flow_wall",
                    format_func=lambda w: w.capitalize() + " wall", label_visibility="collapsed")
    show(wss_figure(wn, wc, wall), f"wss_{case.case_id}_{wall}", (7.2, 3.0))


with tab_flow:
    render_flow_tab()

# ---- Model performance
with tab_perf:
    ov = METRICS["overall"]["same_scored_rows"]
    mlp_mae, base_mae = ov["mlp"]["mae_pp"], ov["velocity_only_baseline"]["mae_pp"]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(card("MLP held-out error", f"{mlp_mae:.2f} <small>pp</small>",
                     f"MAE over {N_CASES} cases · RMSE {ov['mlp']['rmse_pp']:.2f} pp", C_MLP),
                unsafe_allow_html=True)
    k2.markdown(card("Baseline held-out error", f"{base_mae:.2f} <small>pp</small>",
                     f"MAE · RMSE {ov['velocity_only_baseline']['rmse_pp']:.2f} pp", C_BASE),
                unsafe_allow_html=True)
    k3.markdown(card("E range in CFD", f"{CASES.E_percent.min():.1f}–{CASES.E_percent.max():.1f} <small>%</small>",
                     "Across all shapes and speeds", INK), unsafe_allow_html=True)
    spread = CASES.groupby("U")["E_percent"].agg(lambda s: s.max() - s.min()).max()
    k4.markdown(card("Max shape effect", f"{spread:.1f} <small>pp</small>",
                     "Largest E spread across shapes at one speed"), unsafe_allow_html=True)

    st.markdown(
        '<div class="note" style="margin-top:14px"><b>Key finding.</b> Inlet speed sets E almost on its own: '
        "about 99 % at 0.01 m/s, 30 % at 0.05, 17.6 % at 0.10 and 10 % at 0.20 m/s. In slow flow the shear rate "
        "is low, so shear-thinning blood is far more viscous than the Newtonian model assumes. Narrowing and "
        "length shift E by only 1–2 pp, which is why a speed-only baseline is already very accurate.</div>",
        unsafe_allow_html=True)

    section("Held-out predictions vs CFD",
            "One panel per speed, each zoomed to its own range. Points on the dashed line are perfect predictions.")
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"U = {speed_label(u)}" for u in SPEEDS],
                        horizontal_spacing=0.11, vertical_spacing=0.17)
    for i, u in enumerate(SPEEDS):
        rr, cc = i // 2 + 1, i % 2 + 1
        d = CASES[CASES["U"] == round(u, 4)]
        lo = min(d.E_percent.min(), d.mlp_E_percent.min(), d.baseline_E_percent.min())
        hi = max(d.E_percent.max(), d.mlp_E_percent.max(), d.baseline_E_percent.max())
        pad = (hi - lo) * 0.08 + 0.05
        fig.add_trace(go.Scatter(x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines",
                                 line=dict(color=INK, width=1, dash="dash"), hoverinfo="skip",
                                 showlegend=i == 0, name="y = x"), row=rr, col=cc)
        fig.add_trace(go.Scatter(x=d.E_percent, y=d.baseline_E_percent, mode="markers", name="Speed-only baseline",
                                 marker=dict(symbol="square-open", size=8, color=C_BASE, line=dict(width=1.5)),
                                 showlegend=i == 0, customdata=d[["case_id", "geometry_id"]],
                                 hovertemplate="%{customdata[0]} · %{customdata[1]}<br>CFD %{x:.2f} %<br>"
                                               "baseline %{y:.2f} %<extra></extra>"), row=rr, col=cc)
        fig.add_trace(go.Scatter(x=d.E_percent, y=d.mlp_E_percent, mode="markers", name="MLP (held-out)",
                                 marker=dict(size=7, color=C_MLP, line=dict(color=INK, width=0.5)),
                                 showlegend=i == 0, customdata=d[["case_id", "geometry_id"]],
                                 hovertemplate="%{customdata[0]} · %{customdata[1]}<br>CFD %{x:.2f} %<br>"
                                               "MLP %{y:.2f} %<extra></extra>"), row=rr, col=cc)
        fig.update_xaxes(range=[lo - pad, hi + pad], row=rr, col=cc)
        fig.update_yaxes(range=[lo - pad, hi + pad], row=rr, col=cc)
    fig.update_xaxes(title="CFD E (%)", row=2)
    fig.update_yaxes(title="Predicted E (%)", col=1)
    fig = pub(fig, 660, top=90)
    fig.update_layout(legend=dict(y=1.075))
    show(fig, "pred_vs_cfd_by_speed", (7.0, 6.4))

    section("Per-speed summary", "Mean absolute error (MAE) in percentage points on held-out shapes.")
    rows = []
    for u in SPEEDS:
        d = CASES[CASES["U"] == round(u, 4)]
        rows.append({"Speed (m/s)": f"{u:.2f}", "Cases": len(d), "CFD E min": d.E_percent.min(),
                     "CFD E median": d.E_percent.median(), "CFD E max": d.E_percent.max(),
                     "MLP MAE": d.mlp_absolute_error_pp.mean(), "Baseline MAE": d.baseline_absolute_error_pp.mean()})
    num = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: num for c in ("CFD E min", "CFD E median", "CFD E max", "MLP MAE",
                                                 "Baseline MAE")})

    section("How much does the shape matter?",
            "CFD E against narrowing at each speed; marker colour shows stenosis length.")
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"U = {speed_label(u)}" for u in SPEEDS],
                        vertical_spacing=0.17, horizontal_spacing=0.11)
    for i, u in enumerate(SPEEDS):
        d = CASES[CASES["U"] == round(u, 4)]
        fig.add_trace(go.Scatter(
            x=d.S_pct, y=d.E_percent, mode="markers", showlegend=False,
            marker=dict(size=9, color=d.L_mm, coloraxis="coloraxis", line=dict(color=INK, width=0.5)),
            customdata=d[["case_id", "L_mm"]],
            hovertemplate="%{customdata[0]}<br>narrowing %{x:.0f} %<br>length %{customdata[1]:.2f} mm"
                          "<br>CFD E %{y:.2f} %<extra></extra>"), row=i // 2 + 1, col=i % 2 + 1)
    fig.update_layout(coloraxis=dict(colorscale=MARKER_RAMP, colorbar=dict(
        title=dict(text="Length (mm)", side="right"), thickness=14, outlinewidth=1, outlinecolor=INK,
        ticks="outside", len=0.9)))
    fig.update_xaxes(title="Narrowing (%)", row=2)
    fig.update_yaxes(title="CFD E (%)", col=1)
    show(pub(fig, 640, legend=False, top=50), "E_vs_narrowing", (7.0, 6.2))

    section("The 10 % threshold at 0.20 m/s",
            "Every 0.20 m/s case sorted by CFD E. Grey lines join each CFD value to its held-out MLP prediction.")
    d = CASES[CASES["U"] == 0.2].sort_values("E_percent").reset_index(drop=True)
    fig = go.Figure()
    threshold_line(fig, (-1, len(d)))
    for idx, row in d.iterrows():
        fig.add_trace(go.Scatter(x=[idx, idx], y=[row.E_percent, row.mlp_E_percent], mode="lines",
                                 line=dict(color="#aaaaaa", width=1.2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d.index, y=d.mlp_E_percent, mode="markers", name="MLP (held-out)",
                             marker=dict(size=8, color=C_MLP, line=dict(color=INK, width=0.5)),
                             customdata=d[["case_id", "geometry_id"]],
                             hovertemplate="%{customdata[0]} · %{customdata[1]}<br>MLP %{y:.2f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=d.index, y=d.E_percent, mode="markers", name="CFD",
                             marker=dict(symbol="diamond", size=9, color=INK),
                             customdata=d[["case_id", "geometry_id", "S_pct", "L_mm"]],
                             hovertemplate="%{customdata[0]} · %{customdata[1]}<br>%{customdata[2]:.0f} % · "
                                           "%{customdata[3]:.2f} mm<br>CFD %{y:.2f} %<extra></extra>"))
    fig = pub(fig, 400)
    fig.update_xaxes(title="Cases at 0.20 m/s, sorted by CFD E", showticklabels=False, ticks="",
                     range=[-1, len(d)])
    fig.update_yaxes(title="E (%)")
    show(fig, "threshold_0p20", (7.0, 3.6))
    low = CASES[CASES.E_percent <= THRESHOLD]
    caught = int((low.mlp_E_percent <= THRESHOLD).sum())
    st.markdown(
        f'<div class="note"><b>{len(low)} of {N_CASES}</b> CFD cases fall at or below 10 %. All are at 0.20 m/s with '
        f"{low.S_pct.min():.0f}–{low.S_pct.max():.0f} % narrowing, between {low.E_percent.min():.2f} % and "
        f"{low.E_percent.max():.2f} %. Because they sit so close to the line, they are the hardest cases to "
        f"classify: the held-out MLP places {caught} of {len(low)} below 10 %.</div>",
        unsafe_allow_html=True)

# ---- Guide
with tab_guide:
    g1, g2 = st.columns([1.15, 1], gap="large")
    with g1:
        section("Using the explorer, tab by tab")
        steps = [
            "<b>Predict</b>: set <b>narrowing</b>, <b>stenosis length</b> and <b>inlet speed</b> with the sliders at "
            "the top of the tab. It shows the network's E, the speed-only baseline and the CFD value for that shape, "
            "with the verdict: ▲ above 10 % (non-Newtonian model recommended) or ▼ at/below 10 % "
            "(Newtonian model adequate).",
            "<b>Unseen-shape test</b>: pick any of the 48 shapes. Its predictions come from a model trained "
            "<i>without</i> that shape, so this is the fair test of generalisation. "
            "<i>Load this shape into Predict</i> copies it to the Predict tab.",
            "<b>Flow contours</b>: CFD fields (velocity, viscosity, shear rate, pressure) for both blood models and "
            "their difference, in Parula, Viridis or Cividis. White dashed lines outline recirculation. The "
            "wall-shear plot below shows exactly what E measures.",
            "<b>Model performance</b>: overall accuracy, per-speed errors, the effect of shape and the "
            "0.20 m/s threshold cases.",
            "<b>Instant calculator</b>: type any narrowing and length inside the limits shown above each box, "
            "choose a speed and press <b>Compute E</b>. You get E, the verdict and the computation time.",
        ]
        for i, s in enumerate(steps, 1):
            st.markdown(f'<div class="step"><div class="n">{i}</div><div class="x">{s}</div></div>',
                        unsafe_allow_html=True)
        section("Saving figures")
        st.markdown(
            "Every chart has a **600 dpi PNG** link under it. The file is rendered at print size "
            "(the size is shown on the link) with publication styling, ready for a report or slides.")
        section("Tips for a live demo")
        st.markdown(
            "- Start on **Predict** at 0.01 m/s and step through the speeds: E falls from about 99 % to about 10 %.\n"
            "- On **Predict**, move the narrowing slider at a fixed speed: E barely changes, which is the key finding.\n"
            "- In **Unseen-shape test**, choose `geometry_010` (50 % · 3.00 mm). Its 0.20 m/s case is 9.92 %, "
            "just below the threshold.\n"
            "- In **Flow contours**, choose **Viscosity** at 0.01 m/s, then at 0.20 m/s, to show why: shear-thinning "
            "blood is far more viscous in slow flow.\n"
            "- Hover over any chart for exact values."
        )
    with g2:
        section("What E means")
        st.latex(r"E = 100\,\frac{\langle\, \big|\,|\tau_{CY}| - |\tau_{N}|\,\big| \,\rangle_{9H\text{–}14H}}"
                 r"{\langle\, |\tau_{N}| \,\rangle_{4H\text{–}5H}}\ \%")
        st.markdown(
            "τ is wall shear stress, H = 3 mm is the channel height and ⟨·⟩ is an arc-length average over "
            "**both** walls. The numerator is taken downstream of the narrowing; the denominator is the upstream "
            "Newtonian WSS. **E > 10 %** means the non-Newtonian effect is large enough that a Newtonian "
            "simulation is not sufficient."
        )
        section("Models and data")
        st.markdown(
            f"- **CFD**: OpenLB lattice-Boltzmann on CUDA GPUs, 100 cells across the height, double precision. "
            f"Each case pairs a Newtonian run (μ = 3.5 mPa·s) with a Carreau–Yasuda run (μ₀ = 160 mPa·s, "
            f"μ∞ = 3.5 mPa·s, λ = 8.2 s, a = 0.64, n = 0.2128).\n"
            f"- **Dataset**: {N_CASES} paired cases, {N_GEOMS} shapes, generated on three GPU VMs. Every E was "
            f"recomputed from the wall-shear profiles.\n"
            f"- **Network**: PyTorch MLP, 3 inputs → 8 ReLU → 1 output, trained on the GPU. Inputs and target are "
            f"standardised using training rows only. This online version evaluates the same trained weights "
            f"with NumPy.\n"
            f"- **Validation**: leave-one-shape-out (48 folds), compared with a speed-only median baseline."
        )
        section("Range of validity")
        st.markdown(
            "- Inlet speeds 0.01, 0.05, 0.10 and 0.20 m/s; narrowing 20–60 %; length 3–6 mm.\n"
            "- Idealised 2D, steady flow with rigid walls."
        )
