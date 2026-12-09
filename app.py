"""
Streamlit app - AI method for predicting the strength of concrete using Ugwuegu sandstone.
Author: MBEYI, PASCHAL AGHA  |  Matric No: 2021100000511

Redesign: UI only. Model, inference and recommendation logic are unchanged.
"""
import json
import time
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import *
from src import inference as inf

st.set_page_config(page_title="Concrete Strength Prediction", layout="wide")

TITLE = "ARTIFICIAL INTELLIGENCE METHOD FOR PREDICTING THE STRENGTH OF CONCRETE USING UGWUEGU SANDSTONE"
AUTHOR = "MBEYI, PASCHAL AGHA"

# Chart palette (kept deliberately small)
NAVY = "#1D2B49"
BLUE = "#1F5FBF"
SKY = "#8DB8EA"
PALE = "#DCE9F8"
ALERT = "#C0392B"
GRID = "#E3EAF3"
INK = "#52525B"




# =====================================================================================
#  THEME: clean blue background + rocks + sand (inline SVG), wave loader, panels
# =====================================================================================
def _background_svg():
    rocks = [(120, 800, 90, 55, 0), (260, 835, 60, 38, 1), (520, 815, 110, 62, 0), (700, 845, 55, 32, 1),
             (980, 810, 100, 58, 0), (1180, 840, 70, 40, 1), (1380, 805, 120, 70, 0), (1520, 845, 60, 34, 1)]
    r = ""
    for cx, cy, rx, ry, k in rocks:
        fill = "url(%23rk1)" if k == 0 else "url(%23rk2)"
        r += (f"<ellipse cx='{cx}' cy='{cy}' rx='{rx}' ry='{ry}' fill='{fill}'/>"
              f"<ellipse cx='{cx - rx * .25}' cy='{cy - ry * .35}' rx='{rx * .35}' ry='{ry * .22}' fill='white' opacity='.18'/>")
    pebbles = "".join(f"<circle cx='{x}' cy='{y}' r='{s}' fill='%238d99a6' opacity='.85'/>"
                      for x, y, s in [(60, 880, 9), (210, 872, 7), (400, 884, 10), (610, 876, 8), (860, 882, 9),
                                      (1090, 874, 7), (1290, 883, 10), (1450, 876, 8), (1570, 884, 9)])
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' preserveAspectRatio='xMidYMax slice'>"
           "<defs><linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>"
           "<stop offset='0' stop-color='%230b4a8f'/><stop offset='.5' stop-color='%231f78c8'/>"
           "<stop offset='.85' stop-color='%2368b0ea'/><stop offset='1' stop-color='%23b7def8'/></linearGradient>"
           "<linearGradient id='sand' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='%23f1d58a'/>"
           "<stop offset='1' stop-color='%23c9a24f'/></linearGradient>"
           "<radialGradient id='rk1' cx='.35' cy='.3' r='.8'><stop offset='0' stop-color='%23a7b1bb'/>"
           "<stop offset='1' stop-color='%234a5560'/></radialGradient>"
           "<radialGradient id='rk2' cx='.35' cy='.3' r='.8'><stop offset='0' stop-color='%23c3b79a'/>"
           "<stop offset='1' stop-color='%237a6a4f'/></radialGradient></defs>"
           "<rect width='1600' height='900' fill='url(%23sky)'/>"
           "<path d='M0 700 Q200 660 400 700 T800 700 T1200 700 T1600 700 V900 H0Z' fill='%23ffffff' opacity='.12'/>"
           "<path d='M0 745 Q220 700 440 745 T880 745 T1320 745 T1760 745 V900 H0Z' fill='%23ffffff' opacity='.16'/>"
           "<path d='M0 790 Q300 740 600 785 T1200 780 T1600 770 V900 H0Z' fill='url(%23sand)'/>"
           "<path d='M0 840 Q250 805 500 840 T1000 838 T1600 826 V900 H0Z' fill='%23d9b866'/>"
           + r + pebbles + "</svg>")
    return svg.replace("#", "%23") if "%23" not in svg else svg


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&family=Libre+Baskerville:wght@400;700&display=swap');

:root { --navy:#1D2B49; --navy-800:#24385C; --blue:#1F5FBF; --blue-600:#184E9E; --blue-700:#133F82;
        --blue-50:#F2F7FD; --blue-100:#E3EEFA; --line:#D6E3F3; --ink:#52525B; --muted:#71717A; }

/* ---------- base typography (icon fonts are left untouched) ---------- */
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp input, .stApp textarea,
.stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
  font-family: 'Sora', 'Segoe UI', sans-serif;
}
.stApp h2, .stApp h3 { font-family: 'Libre Baskerville', Georgia, serif; color: var(--navy); font-weight: 700; letter-spacing: .005em; }
.stApp h2 { font-size: 1.3rem; } .stApp h3 { font-size: 1.1rem; }
[data-testid="stHeaderActionElements"] { display: none; }

/* ---------- background and page frame ---------- */
.stApp {
  background-image: url("data:image/svg+xml;utf8,__SVG__");
  background-size: cover; background-position: bottom center; background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
.main .block-container, [data-testid="stMainBlockContainer"] {
  background: rgba(255,255,255,0.97); border-radius: 16px; padding: 1.6rem 2.2rem 2rem 2.2rem;
  margin-top: 1rem; margin-bottom: 2rem; max-width: 1280px;
  box-shadow: 0 10px 40px rgba(0,0,0,.18);
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--navy); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color: #E6EEF9; }
.side-brand { font-family:'Libre Baskerville',Georgia,serif; font-weight:700; font-size:1.05rem; color:#fff; line-height:1.4; margin-top:.4rem; }
.side-sub { font-size:.75rem; color:#9DB8E0; margin:.15rem 0 1.2rem 0; }
.side-hr { border:0; border-top:1px solid rgba(255,255,255,.16); margin:1.1rem 0; }
.sk { font-size:.7rem; color:#9DB8E0; margin-top:.8rem; }
.sv { font-size:.92rem; color:#fff; font-weight:600; line-height:1.35; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
[data-testid="stSidebar"] label[data-baseweb="radio"] {
  padding: .65rem .9rem; border-radius: 10px; width: 100%; margin: 0; border-left: 3px solid transparent;
}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) { background: rgba(255,255,255,.13); border-left-color: #6FA8F0; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { font-size: .9rem; font-weight: 500; }

/* ---------- hero ---------- */
.hero { background: var(--navy); border-radius: 14px; padding: 1.7rem 2rem 1.4rem 2rem; margin-bottom: 1.6rem; border-bottom: 4px solid var(--blue); }
.hero .title { font-family:'Libre Baskerville',Georgia,serif; color:#fff; font-size:1.28rem; font-weight:700; line-height:1.6; letter-spacing:.04em; max-width: 62rem; }
.hero .meta { display:flex; gap:3rem; flex-wrap:wrap; margin-top:1.2rem; padding-top:.9rem; border-top:1px solid rgba(255,255,255,.2); }
.hero .meta div { color:#fff; font-size:.92rem; font-weight:600; letter-spacing:.03em; }
.hero .meta span { display:block; font-size:.72rem; font-weight:400; color:#9DB8E0; letter-spacing:0; margin-bottom:.15rem; }

/* ---------- page and section headings ---------- */
.ph { margin: .2rem 0 1.1rem 0; }
.ph-t { font-family:'Libre Baskerville',Georgia,serif; font-size:1.55rem; font-weight:700; color:var(--navy); }
.ph-s { font-size:.86rem; color:var(--ink); margin-top:.3rem; max-width:48rem; line-height:1.55; }
.sec { margin: 1.8rem 0 .7rem 0; padding-bottom:.45rem; border-bottom: 1px solid var(--line); }
.sec .t { font-family:'Libre Baskerville',Georgia,serif; font-size:1.08rem; font-weight:700; color:var(--navy); }
.sec .s { font-size:.78rem; color:var(--muted); margin-top:.15rem; }
.panel-head { font-size:.95rem; font-weight:700; color:var(--navy); margin:.2rem 0 .7rem 0; }
.panel-head span { font-weight:400; font-size:.78rem; color:var(--muted); margin-left:.5rem; }

/* ---------- input fields ---------- */
[data-testid="stForm"] { background: var(--blue-50); border: 1px solid var(--line); border-radius: 16px; padding: 1.3rem 1.3rem 1.1rem 1.3rem; }
[data-testid="stWidgetLabel"] p { font-size: .78rem; font-weight: 600; color: var(--navy); }
div[data-baseweb="input"], div[data-baseweb="select"] > div {
  background: #fff !important; border: 1px solid #BCCDE4 !important; border-radius: 10px !important; min-height: 2.6rem;
}
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
  border-color: var(--blue) !important; box-shadow: 0 0 0 1px var(--blue);
}
div[data-baseweb="input"] input { background: #fff !important; color: var(--navy); font-weight: 500; font-size: .92rem; }
[data-testid="stNumberInputContainer"] button { background: var(--blue-50); color: var(--navy); border: 0; }
[data-testid="stNumberInputContainer"] button:hover { background: var(--blue-100); color: var(--blue); }
[data-testid="stSlider"] [role="slider"] { background-color: var(--blue) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--navy); }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 10px; background: #fff; }
[data-testid="stExpander"] summary p { font-size: .82rem; font-weight: 600; color: var(--navy); }
[data-testid="stCaptionContainer"] { color: var(--ink); }

/* ---------- buttons ---------- */
[data-testid="stFormSubmitButton"] button, .stDownloadButton button {
  border-radius: 10px; font-weight: 600; font-size: .9rem; padding: .6rem 1.2rem; transition: background 200ms ease;
}
[data-testid="stFormSubmitButton"] button { width: 100%; background: var(--blue); color: #fff; border: 1px solid var(--blue); }
[data-testid="stFormSubmitButton"] button:hover { background: var(--blue-600); border-color: var(--blue-600); color: #fff; }
.stDownloadButton button { background: #fff; color: var(--blue); border: 1px solid var(--blue); }
.stDownloadButton button:hover { background: var(--blue-50); color: var(--blue-700); border-color: var(--blue-700); }

/* ---------- output: indicators ---------- */
.kpi { background:#fff; border:1px solid var(--line); border-top:3px solid var(--blue); border-radius:12px; padding:.85rem 1rem .9rem 1rem;
       box-shadow: 0 1px 3px rgba(0,0,0,.06), 0 8px 24px rgba(0,0,0,.04); height:100%; }
.kpi .l { font-size:.74rem; font-weight:500; color:var(--muted); line-height:1.35; min-height:2rem; }
.kpi .v { font-size:1.5rem; font-weight:700; color:var(--navy); line-height:1.2; margin-top:.15rem; white-space:nowrap; }
.kpi .v.sm { font-size:1.05rem; white-space:normal; }
.kpi.pass { border-top-color:#16A34A; } .kpi.pass .v { color:#15803D; }
.kpi.warn { border-top-color:#F59E0B; } .kpi.warn .v { color:#B45309; }
.kpi.bad  { border-top-color:#DC2626; } .kpi.bad .v  { color:#B91C1C; }

/* ---------- output: notes and steps ---------- */
.card { border-radius:10px; padding:.8rem 1rem; margin-bottom:.55rem; color:var(--navy); background:var(--blue-50);
        border:1px solid var(--line); border-left:4px solid var(--blue); font-size:.86rem; line-height:1.6; }
.card.good { background:#F3FAF5; border-color:#D5ECDC; border-left-color:#16A34A; }
.card.warn { background:#FFF9EC; border-color:#F6E3B4; border-left-color:#F59E0B; }
.card.bad  { background:#FEF3F3; border-color:#F5CFCF; border-left-color:#DC2626; }
.step { padding:.55rem .9rem; border-radius:8px; margin:.3rem 0; background:var(--blue-50); color:var(--navy);
        border-left:3px solid var(--blue); font-size:.82rem; line-height:1.5; }
.step b { color:var(--blue-700); }

/* ---------- loader (rocks, sand and waves kept) ---------- */
.wave-box { position:relative; height:200px; border-radius:14px; overflow:hidden; margin-bottom:.6rem;
            background: linear-gradient(180deg,#0b4a8f,#2a86d6); }
.wave-box .txt { position:absolute; top:30%; width:100%; text-align:center; color:#fff; font-weight:600; font-size:1rem; z-index:5; padding:0 1rem; }
.wave-box svg { position:absolute; bottom:0; left:0; width:200%; height:120px; }
.w1 { animation: wv 6s linear infinite; } .w2 { animation: wv 9s linear infinite reverse; } .w3 { animation: wv 4.5s linear infinite; }
@keyframes wv { from { transform: translateX(0); } to { transform: translateX(-50%); } }
.rock { position:absolute; bottom:6px; background: radial-gradient(circle at 30% 30%,#b7c0c9,#4a5560); border-radius:50% 50% 45% 45%; z-index:4; }
.sandbed { position:absolute; bottom:0; width:100%; height:26px; background: linear-gradient(180deg,#f1d58a,#c9a24f); z-index:3; }
.pulse { display:inline-block; animation: pl 1.4s ease-in-out infinite; } @keyframes pl { 50% { opacity:.55; } }

/* ---------- tables and tabs ---------- */
.stMarkdown table { border-collapse: collapse; font-size: .84rem; width: 100%; }
.stMarkdown th { background: var(--blue-50); color: var(--navy); }
.stMarkdown th, .stMarkdown td { border: 1px solid var(--line); padding: .5rem .75rem; }
.stTabs [data-baseweb="tab"] p { font-size: .84rem; font-weight: 600; }
.stTabs [aria-selected="true"] p { color: var(--blue); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--blue); }

.foot { text-align:center; color:var(--muted); font-size:.78rem; margin-top:2rem; padding-top:1rem; border-top:1px solid var(--line); }
</style>
""".replace("__SVG__", _background_svg())
st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================================
#  Small UI helpers
# =====================================================================================
def wave_html(msg):
    path = "M0 40 Q100 0 200 40 T400 40 T600 40 T800 40 T1000 40 T1200 40 T1400 40 T1600 40 V120 H0Z"
    return f"""
<div class="wave-box">
  <div class="txt"><span class="pulse">{msg}</span></div>
  <div class="rock" style="left:8%;width:70px;height:38px"></div><div class="rock" style="left:62%;width:92px;height:50px"></div>
  <div class="rock" style="left:84%;width:54px;height:30px"></div>
  <svg class="w3" viewBox="0 0 1600 120" preserveAspectRatio="none"><path d="{path}" fill="#7fc0f2" opacity=".35"/></svg>
  <svg class="w2" viewBox="0 0 1600 120" preserveAspectRatio="none" style="bottom:8px"><path d="{path}" fill="#a9d6f7" opacity=".55"/></svg>
  <svg class="w1" viewBox="0 0 1600 120" preserveAspectRatio="none" style="bottom:-8px"><path d="{path}" fill="#e6f3fc" opacity=".8"/></svg>
  <div class="sandbed"></div>
</div>"""


def hero():
    st.markdown(f"""
<div class="hero">
<div class="title">{TITLE}</div>
<div class="meta"><div><span>Researcher</span>{AUTHOR}</div><div><span>Matric number</span>{MATRIC_NO}</div></div>
</div>""", unsafe_allow_html=True)


def page_head(title, sub=None):
    s = f'<div class="ph-s">{sub}</div>' if sub else ""
    st.markdown(f'<div class="ph"><div class="ph-t">{title}</div>{s}</div>', unsafe_allow_html=True)


def section(title, sub=None):
    s = f'<div class="s">{sub}</div>' if sub else ""
    st.markdown(f'<div class="sec"><div class="t">{title}</div>{s}</div>', unsafe_allow_html=True)


def panel_head(title, sub=""):
    s = f"<span>{sub}</span>" if sub else ""
    st.markdown(f'<div class="panel-head">{title}{s}</div>', unsafe_allow_html=True)


def card(kind, text):
    st.markdown(f'<div class="card {kind}">{text}</div>', unsafe_allow_html=True)


def kpi(label, value, tone="", small=False):
    cls = "v sm" if small else "v"
    return f'<div class="kpi {tone}"><div class="l">{label}</div><div class="{cls}">{value}</div></div>'


# =====================================================================================
#  Chart helpers (one consistent, restrained style)
# =====================================================================================
def style_ax(ax, title, xlabel=None, ylabel=None, grid_axis="both"):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=NAVY, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK, labelpad=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#C9D5E5")
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.grid(True, axis=grid_axis, color=GRID, lw=.8)
    ax.set_axisbelow(True)


def _interp(x0, xs, ys):
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    o = np.argsort(xs)
    return float(np.interp(x0, xs[o], ys[o]))


def chart_strength(ag, R, lo_f, hi_f):
    fig, ax = plt.subplots(figsize=(6, 3.9), constrained_layout=True)
    lo, hi = ag.pred * min(lo_f, hi_f), ag.pred * max(lo_f, hi_f)
    ax.fill_between(ag.age_days, lo, hi, color=PALE, label="90 % interval", zorder=1)
    ax.plot(ag.age_days, ag.pred, color=NAVY, lw=2.4, marker="o", ms=5.5, mfc="white", mew=1.8,
            label="Predicted strength", zorder=3)
    ax.axhline(R["tgt"], color=ALERT, lw=1.4, ls=(0, (5, 3)), label=f"Target mean {R['tgt']:.1f} MPa", zorder=2)
    ax.scatter([28], [R["pred28"]], s=80, color=BLUE, zorder=4)
    ax.annotate(f"{R['pred28']:.1f} MPa at 28 d", (28, R["pred28"]), xytext=(10, -18), textcoords="offset points",
                fontsize=8, color=NAVY, fontweight="bold")
    ax.set_xticks([1, 7, 14, 28, 56, 90])
    style_ax(ax, "Strength development", "Curing age (days)", "Compressive strength (MPa)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    return fig


def chart_sweep(x, y, cur_x, tgt, title, xlabel, cur_label, color, fmt):
    fig, ax = plt.subplots(figsize=(6, 3.9), constrained_layout=True)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    o = np.argsort(x)
    ax.plot(x[o], y[o], color=color, lw=2.4, marker="o", ms=4.5, mfc="white", mew=1.6, zorder=3, label="Predicted 28-day strength")
    ax.axhline(tgt, color=ALERT, lw=1.4, ls=(0, (5, 3)), label=f"Target mean {tgt:.1f} MPa", zorder=2)
    ax.axvline(cur_x, color=NAVY, lw=1.1, ls=":", zorder=1)
    cy = _interp(cur_x, x, y)
    ax.scatter([cur_x], [cy], s=80, color=NAVY, zorder=4, label=cur_label)
    ax.annotate(f"{cy:.1f} MPa", (cur_x, cy), xytext=(8, 9), textcoords="offset points", fontsize=8,
                color=NAVY, fontweight="bold")
    style_ax(ax, title, xlabel, "28-day strength (MPa)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt.format(v)))
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    return fig


def chart_committee(res, best_name):
    comm = pd.Series(res["committee"]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.9), constrained_layout=True)
    ref = res["prediction"]
    ypos = np.arange(len(comm))
    ax.axvspan(res["lower"], res["upper"], color=PALE, zorder=0, label="90 % interval")
    ax.axvline(ref, color=NAVY, lw=1.4, ls=(0, (5, 3)), zorder=1, label=f"Deployed prediction {ref:.1f} MPa")
    for y_, (name, v) in zip(ypos, comm.items()):
        ax.plot([ref, v], [y_, y_], color=SKY, lw=2.2, zorder=2, solid_capstyle="round")
        is_best = (name == best_name)
        ax.scatter([v], [y_], s=130 if is_best else 95, color=NAVY if is_best else BLUE,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(v, y_ + 0.32, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=NAVY, fontweight="bold")
    ax.set_yticks(ypos)
    ax.set_yticklabels(comm.index, fontsize=9, color=NAVY)
    lo_x = min(comm.min(), res["lower"])
    hi_x = max(comm.max(), res["upper"])
    pad = max((hi_x - lo_x) * 0.12, 0.5)
    ax.set_xlim(lo_x - pad, hi_x + pad)
    ax.set_ylim(-0.7, len(comm) - 0.3 + 0.35)
    style_ax(ax, "Model committee agreement", "Predicted strength (MPa)", None, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    return fig


def chart_target(pred28, tgt, status):
    fig, ax = plt.subplots(figsize=(6, 1.55), constrained_layout=True)
    xmax = max(pred28, tgt) * 1.25
    bar_color = {"PASS": "#16A34A", "MARGINAL": "#F59E0B", "FAIL": "#DC2626"}.get(status, BLUE)
    ax.barh([0], [xmax], height=.62, color="#EAF1FA", zorder=1)
    ax.barh([0], [pred28], height=.3, color=bar_color, zorder=2)
    ax.plot([tgt, tgt], [-.42, .42], color=NAVY, lw=2.6, zorder=3)
    ax.text(tgt, .52, f"Target {tgt:.1f}", ha="center", va="bottom", fontsize=8, color=NAVY, fontweight="bold")
    ax.text(pred28, -.46, f"Predicted {pred28:.1f} MPa", ha="center", va="top", fontsize=8, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#C9D5E5")
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.set_title("28-day strength against design target", loc="left", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    return fig


# =====================================================================================
#  Artifacts (auto-retrain if the saved models do not match this machine's scikit-learn)
# =====================================================================================
@st.cache_resource(show_spinner=False)
def get_artifacts():
    try:
        return inf.load_artifacts()
    except Exception as e:
        with st.spinner("Saved models were built with a different scikit-learn version - retraining (about 2-3 min, one time)..."):
            from src.train import run_pipeline
            run_pipeline(fast=True, make_figs=True, log=lambda *_: None)
        return inf.load_artifacts()


@st.cache_data(show_spinner=False)
def load_csv(name):
    p = RESULT_DIR / name
    return pd.read_csv(p) if p.exists() else None


def show_fig(name, caption=None):
    p = FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.info(f"Figure {name} not found - run `python -m src.train` to generate it.")


meta, best_model, committee = get_artifacts()
metrics = load_csv("model_metrics.csv")

# =====================================================================================
#  Sidebar navigation
# =====================================================================================
PAGES = ["Predict & Recommend", "Overview", "Model Evaluation"]
with st.sidebar:
    st.markdown('<div class="side-brand">Concrete Strength Prediction</div>'
                '<div class="side-sub">Ugwuegu sandstone concrete</div>', unsafe_allow_html=True)
    page = st.radio("Go to", PAGES, label_visibility="collapsed")
    st.markdown(
        '<hr class="side-hr">'
        f'<div class="sk">Researcher</div><div class="sv">{AUTHOR}</div>'
        f'<div class="sk">Matric number</div><div class="sv">{MATRIC_NO}</div>'
        '<hr class="side-hr">'
        f'<div class="sk">Deployed model</div><div class="sv">{meta["best_model"]}</div>'
        f'<div class="sk">Test R²</div><div class="sv">{meta["best_test_metrics"]["Test_R2"]:.3f}</div>'
        f'<div class="sk">Test RMSE</div><div class="sv">{meta["best_test_metrics"]["Test_RMSE"]:.2f} MPa</div>'
        f'<div class="sk">Specimens / mixes</div><div class="sv">{meta["n_specimens"]:,} / {meta["n_mixes"]:,}</div>',
        unsafe_allow_html=True)

hero()

# =====================================================================================
#  PAGE - Overview
# =====================================================================================
if page == "Overview":
    page_head("Overview", "Aim, objectives, research questions and the outcome of the three hypotheses.")
    c1, c2, c3, c4 = st.columns(4)
    bt = meta["best_test_metrics"]
    c1.markdown(kpi("Deployed model (validation-selected)", meta["best_model"], small=True), unsafe_allow_html=True)
    c2.markdown(kpi("Test R² (unseen mixes)", f"{bt['Test_R2']:.3f}"), unsafe_allow_html=True)
    c3.markdown(kpi("Test RMSE (MPa)", f"{bt['Test_RMSE']:.2f}"), unsafe_allow_html=True)
    c4.markdown(kpi("Test MAPE", f"{bt['Test_MAPE']:.1f}%"), unsafe_allow_html=True)
    st.markdown("")
    st.subheader("Aim")
    st.write("To develop and evaluate artificial-intelligence models for predicting the compressive strength of concrete "
             "incorporating Ugwuegu sandstone as a partial replacement for granite aggregate.")
    a, b = st.columns(2)
    with a:
        st.subheader("Objectives")
        st.markdown("""
1. Develop AI models that predict compressive strength from mix-design parameters and curing age.
2. Compare a baseline (Multiple Linear Regression) with Decision Tree, Random Forest, Extra Trees, SVR, a tuned **MLP neural network** and the gradient-boosting family (Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost).
3. Optimise (hyper-parameter tune) every model with mix-grouped cross-validation.
4. Validate the optimised models on **unseen mixes** (independent test set) and on the researcher's own Ugwuegu laboratory mixes (leave-one-mix-out).
5. Identify the most influential inputs (permutation importance / SHAP / partial dependence).
6. Convert predictions into an engineering decision: strength class, maximum sandstone replacement and corrective advice.
""")
        st.subheader("Research questions")
        st.markdown("""
- Can AI models accurately predict the strength of concrete containing Ugwuegu sandstone?
- How do the machine-learning models compare with Multiple Linear Regression?
- How does replacing granite with Ugwuegu sandstone affect compressive strength?
- Which input variable has the greatest influence on strength?
- Which model gives the best balance between accuracy and generalisation?
""")
    with b:
        st.subheader("Hypotheses")
        h = meta["hypotheses"]
        h1, h2, h3 = h["H1"], h["H2"]["friedman_test_errors"], h["H3"]["ols"]
        st.markdown(f"""
| Hypothesis | Statement (H₀) | Result |
|---|---|---|
| **H₀₁** | No significant relationship between constituents, curing age and strength | **{'Rejected' if h1['reject_H0'] else 'Not rejected'}** (F = {h1['F']:.1f}, p = {h1['p']:.2g}) |
| **H₀₂** | No significant difference between the models' predictive performance | **{'Rejected' if h2['reject_H0'] else 'Not rejected'}** (Friedman χ² = {h2['chi2']:.1f}, p = {h2['p']:.2g}) |
| **H₀₃** | Sandstone replacement has no significant effect on strength | **{'Rejected' if h3['reject_H0'] else 'Not rejected'}** (slope = {h3['slope_per_pct']:.2f} MPa/%, p = {h3['p_slope']:.2g}) |
""")
        st.subheader("Input variables")
        st.markdown("Cement, fine aggregate (sand), granite, **Ugwuegu sandstone**, water, water-cement ratio, "
                    "curing age; *optional:* fly ash, GGBS, superplasticizer. **Target:** compressive strength (MPa).")
        card("warn", "<b>Scope note:</b> only conventional concretes from the merged dataset are used (UHPC, geopolymer, "
                     "recycled-aggregate and foamed concretes are excluded). Sandstone-bearing specimens are few "
                     "(20 own-lab + 17 literature), so treat sandstone predictions as indicative.")

# =====================================================================================
#  PAGE - Predict & Recommend
# =====================================================================================
elif page == "Predict & Recommend":
    page_head("Predict & Recommend",
              "Enter a concrete mix to obtain its predicted compressive strength, a 90 % prediction interval "
              "and an engineering recommendation against your design target.")
    MODE_RATIO = "Mix ratio  (cement : sand : coarse)"
    MODE_DIRECT = "Direct quantities  (kg/m³)"
    LAB = dict(mode=MODE_RATIO, ratio="1 : 2 : 4", auto=False, cement=300, wc=0.50, age=28)
    PRESETS = {
        "Custom mix": None,
        "Lab Mix 1 - control (0 % sandstone)": dict(LAB, pct=0),
        "Lab Mix 2 - 5 % sandstone": dict(LAB, pct=5),
        "Lab Mix 3 - 10 % sandstone": dict(LAB, pct=10),
        "Lab Mix 4 - 15 % sandstone": dict(LAB, pct=15),
        "Lab Mix 5 - 20 % sandstone": dict(LAB, pct=20),
        "Nominal 1 : 3 : 6 (10 % sandstone)": dict(mode=MODE_RATIO, ratio="1 : 3 : 6", auto=True, wc=0.55, pct=10, age=28),
        "Structural mix (C30 attempt, 10 % sandstone)": dict(mode=MODE_DIRECT, cement=380, fine=700, coarse=1100, pct=10, wc=0.45, age=28),
    }
    defaults = dict(mode=MODE_RATIO, ratio="1 : 2 : 4", rs=2.0, rg=4.0, auto=True, cement=300, fine=600, coarse=1200,
                    pct=10, wc=0.50, age=28, fly=0, ggbs=0, sp=0, fck=25, sd=5.0)
    for k, v in defaults.items():
        st.session_state.setdefault("in_" + k, v)

    def apply_preset():
        p = PRESETS[st.session_state["preset"]]
        if p:
            for k, v in p.items():
                st.session_state["in_" + k] = v

    st.selectbox("Mix preset (optional)", list(PRESETS.keys()), key="preset", on_change=apply_preset)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        # choices that change which fields appear sit OUTSIDE the form so they react immediately
        panel_head("Mix design", "choose how the mix is entered")
        mode = st.radio("Input method", [MODE_RATIO, MODE_DIRECT], key="in_mode", horizontal=True,
                        label_visibility="collapsed")
        ratio_mode = mode == MODE_RATIO
        if ratio_mode:
            r1, r2 = st.columns(2)
            ratio_name = r1.selectbox("Nominal mix ratio  1 : sand : coarse", list(RATIO_PRESETS) + [CUSTOM_RATIO], key="in_ratio")
            if ratio_name == CUSTOM_RATIO:
                rs = r2.number_input("Sand parts", 0.5, 10.0, step=0.5, key="in_rs")
                rg = r2.number_input("Coarse parts", 1.0, 20.0, step=0.5, key="in_rg")
            else:
                rs, rg = RATIO_PRESETS[ratio_name]
                r2.markdown(f'<div style="padding-top:1.9rem;color:#52525B">cement 1 : sand <b>{rs:g}</b> : coarse <b>{rg:g}</b></div>',
                            unsafe_allow_html=True)
            auto = st.checkbox("Work out cement content from the ratio and w/c (absolute-volume method)", key="in_auto")
        with st.form("mixform"):
            c1, c2 = st.columns(2)
            if ratio_mode:
                cement = None if auto else c1.number_input("Cement (kg/m³)", 50, 700, step=5, key="in_cement")
                fine = coarse = None
            else:
                cement = c1.number_input("Cement (kg/m³)", 50, 700, step=5, key="in_cement")
                fine = c2.number_input("Fine aggregate / sand (kg/m³)", 300, 1300, step=10, key="in_fine")
                coarse = c1.number_input("Total coarse aggregate (kg/m³)", 300, 1600, step=10, key="in_coarse")
            pct = c2.select_slider("Ugwuegu sandstone replacing granite (%)", options=SANDSTONE_LEVELS, key="in_pct")
            wc = c1.number_input("Water-cement ratio", 0.20, 1.00, step=0.01, format="%.2f", key="in_wc")
            age = c2.number_input("Curing age (days)", 1, 365, step=1, key="in_age")
            with st.expander("Optional supplementary materials and admixture"):
                d1, d2, d3 = st.columns(3)
                fly = d1.number_input("Fly ash (kg/m³)", 0, 400, step=5, key="in_fly")
                ggbs = d2.number_input("GGBS (kg/m³)", 0, 400, step=5, key="in_ggbs")
                sp = d3.number_input("Superplasticizer (kg/m³)", 0.0, 35.0, step=0.5, key="in_sp")
            if ratio_mode:
                q = inf.ratio_to_mix(rs, rg, wc, pct, cement, fly, ggbs)
            else:
                q = dict(cement=cement, fine=fine, coarse=coarse, granite=coarse * (1 - pct / 100),
                         sandstone=coarse * pct / 100, water=wc * cement)
            st.caption(f"Resulting batch per m³ - cement **{q['cement']:.0f}**, sand **{q['fine']:.0f}**, granite **{q['granite']:.0f}**, "
                       f"sandstone **{q['sandstone']:.0f}**, water **{q['water']:.0f}** kg "
                       f"(ratio 1 : {q['fine'] / q['cement']:.2f} : {q['coarse'] / q['cement']:.2f}).")
            st.markdown("")
            panel_head("Design target")
            e1, e2 = st.columns(2)
            fck = e1.selectbox("Characteristic strength class f_ck (N/mm²)", GRADES, key="in_fck")
            sd = e2.number_input("Assumed standard deviation (MPa)", 2.0, 10.0, step=0.5, key="in_sd")
            go = st.form_submit_button("Predict Strength")

    with right:
        out = st.empty()
        if not go and "result" not in st.session_state:
            out.markdown(wave_html("Choose a mix ratio (or quantities) and select <b>Predict Strength</b>"), unsafe_allow_html=True)

        if go:
            cement, fine = q["cement"], q["fine"]
            water, granite, sand = q["water"], q["granite"], q["sandstone"]
            mix = dict(cement=cement, fine=fine, granite=granite, sandstone=sand, water=water, wc=wc, age=age,
                       fly=fly, ggbs=ggbs, sp=sp,
                       ratio=f"1 : {fine / cement:.2f} : {q['coarse'] / cement:.2f}")
            trace = []
            def show_steps(msg):
                out.markdown(wave_html(msg) + "".join(f'<div class="step">{t}</div>' for t in trace), unsafe_allow_html=True)

            show_steps("Step 1/6 - validating inputs against the data domain...")
            time.sleep(0.5)
            X = inf.mix_to_frame(cement, fine, granite, sand, water, age, fly, ggbs, sp, wc)
            flags = inf.domain_check(meta, X)
            trace.append(f"<b>1 · Input validation</b> - {len([f for f in flags if f[0] in ('high', 'medium')])} range warning(s)")
            show_steps("Step 2/6 - engineering features (sandstone % of coarse, w/c)...")
            time.sleep(0.5)
            trace.append(f"<b>2 · Feature engineering</b> - 10 inputs + sandstone % = {X.iloc[0]['sandstone_pct']:.1f} % of coarse aggregate")
            show_steps("Step 3/6 - running the model committee...")
            time.sleep(0.5)
            res = inf.predict(meta, best_model, committee, X)
            trace.append(f"<b>3 · Model committee</b> - {', '.join(f'{k}: {v:.1f}' for k, v in res['committee'].items())} MPa")
            show_steps("Step 4/6 - estimating the 90 % prediction interval...")
            time.sleep(0.5)
            trace.append(f"<b>4 · Uncertainty</b> - best model <b>{meta['best_model']}</b> = {res['prediction']:.1f} MPa, "
                         f"90 % interval {res['lower']:.1f}-{res['upper']:.1f} MPa (from unseen-mix test residuals)")
            show_steps("Step 5/6 - checking the 28-day design target...")
            time.sleep(0.5)
            X28 = inf.mix_to_frame(cement, fine, granite, sand, water, 28, fly, ggbs, sp, wc)
            pred28 = float(best_model.predict(X28)[0])
            grade = inf.achievable_grade(pred28, sd)
            trace.append(f"<b>5 · 28-day design check</b> - predicted {pred28:.1f} MPa; highest class satisfied: "
                         f"{'C' + str(grade) if grade else 'below C15'}")
            show_steps("Step 6/6 - generating recommendations (model sweeps)...")
            time.sleep(0.5)
            status, tgt, recs = inf.recommendations(meta, best_model, mix, pred28, fck, sd)
            trace.append(f"<b>6 · Decision</b> - status <b>{status}</b> against target mean {tgt:.1f} MPa")
            show_steps("Done")
            time.sleep(0.4)
            st.session_state["result"] = dict(mix=mix, res=res, flags=flags, pred28=pred28, grade=grade, status=status,
                                              tgt=tgt, recs=recs, trace=trace, fck=fck, sd=sd, X=X)
            out.empty()

        R = st.session_state.get("result")
        if R:
            res, mix = R["res"], R["mix"]
            tone = {"PASS": "pass", "MARGINAL": "warn", "FAIL": "bad"}[R["status"]]
            panel_head("Result")
            k1, k2, k3 = st.columns(3)
            k1.markdown(kpi(f"Predicted strength at {mix['age']:g} d (MPa)", f"{res['prediction']:.1f}"), unsafe_allow_html=True)
            k2.markdown(kpi("90 % prediction interval (MPa)", f"{res['lower']:.1f} - {res['upper']:.1f}"), unsafe_allow_html=True)
            k3.markdown(kpi(f"Design check C{R['fck']} at 28 d", R["status"], tone), unsafe_allow_html=True)
            st.markdown("")
            k4, k5, k6 = st.columns(3)
            k4.markdown(kpi("28-day prediction (MPa)", f"{R['pred28']:.1f}"), unsafe_allow_html=True)
            k5.markdown(kpi("Highest class met", f"C{R['grade']}" if R["grade"] else "< C15"), unsafe_allow_html=True)
            k6.markdown(kpi("Committee spread (± MPa)", f"{res['spread']:.1f}"), unsafe_allow_html=True)
            st.markdown("")
            fig = chart_target(R["pred28"], R["tgt"], R["status"])
            st.pyplot(fig); plt.close(fig)

    R = st.session_state.get("result")
    if R:
        section("How the pipeline reached the decision")
        for t in R["trace"]:
            st.markdown(f'<div class="step">{t}</div>', unsafe_allow_html=True)

        section("Recommendations")
        for kind, text in R["recs"]:
            card(kind, text)
        for lvl, text in R["flags"]:
            card({"high": "bad", "medium": "warn", "info": "info"}[lvl], f"<b>Applicability:</b> {text}")

        mix = R["mix"]; sd_ = R["sd"]; res = R["res"]
        ag = inf.age_sweep(best_model, mix, ages=(1, 3, 7, 14, 21, 28, 56, 90))
        sw = inf.sandstone_sweep(best_model, mix)
        ws = inf.wc_sweep(best_model, mix)
        lo_f, hi_f = 1 + meta["rel_resid_q05"], 1 + meta["rel_resid_q95"]
        cur = 100 * mix["sandstone"] / max(mix["granite"] + mix["sandstone"], 1e-9)

        section("Graphical analysis", "Model sweeps around your mix. The dashed red line is the required target mean strength.")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            fig = chart_strength(ag, R, lo_f, hi_f)
            st.pyplot(fig); plt.close(fig)
        with g2:
            fig = chart_sweep(sw.sandstone_pct, sw.pred_28d, cur, R["tgt"], "Sandstone replacement sweep",
                              "Sandstone replacing granite (%)", f"Your mix ({cur:.0f} %)", "#3B82D6", "{:.0f}")
            st.pyplot(fig); plt.close(fig)
        g3, g4 = st.columns(2, gap="large")
        with g3:
            fig = chart_sweep(ws.wc, ws.pred_28d, mix["wc"], R["tgt"], "Water-cement ratio sweep (cement fixed)",
                              "Water-cement ratio", f"Your w/c ({mix['wc']:.2f})", BLUE, "{:.2f}")
            st.pyplot(fig); plt.close(fig)
        with g4:
            fig = chart_committee(res, meta["best_model"])
            st.pyplot(fig); plt.close(fig)

        rep = pd.DataFrame({"Item": ["Mix ratio (c:s:coarse)", "Sandstone % of coarse", "Cement", "Sand", "Granite", "Sandstone", "Water", "W/C", "Age (d)", "Fly ash", "GGBS", "SP",
                                     "Predicted (MPa)", "Lower 90%", "Upper 90%", "28-day pred", "Status"],
                            "Value": [mix["ratio"], round(100 * mix["sandstone"] / max(mix["granite"] + mix["sandstone"], 1e-9)), mix["cement"], mix["fine"], mix["granite"], mix["sandstone"], mix["water"], mix["wc"], mix["age"],
                                      mix["fly"], mix["ggbs"], mix["sp"], round(res["prediction"], 2), round(res["lower"], 2),
                                      round(res["upper"], 2), round(R["pred28"], 2), R["status"]]})
        st.markdown("")
        st.download_button("Download this prediction (CSV)", rep.to_csv(index=False), "prediction_report.csv", "text/csv")
    st.markdown("")
    card("warn", "Predictions support preliminary mix proportioning only - they do not replace laboratory cube tests "
                 "(BS EN 12390 / ASTM C39) or the requirements of the applicable design code.")

# =====================================================================================
#  PAGE - Model evaluation
# =====================================================================================
else:
    page_head("Model Evaluation", "Performance of every tuned model on training, validation and unseen test mixes.")
    st.markdown("All models were tuned with **mix-grouped 5-fold CV** on 80 % of the mixes and evaluated once on the "
                "remaining **20 % unseen mixes**. The deployed model is the one with the best combined rank on **validation (CV) RMSE** and **leave-one-mix-out RMSE on the researcher's own Ugwuegu mixes**, among models that pass an engineering-physics check (more water → weaker, more cement → stronger, older → stronger). The test set is never used for selection.")
    if metrics is not None:
        show = metrics[["Rank", "Model", "CV_R2", "CV_RMSE", "Train_R2", "Test_R2", "Test_RMSE", "Test_MAE", "Test_MAPE",
                        "Test_Within10pct", "Overfit_gap_R2", "Physics_score", "Ugwuegu_LOMO_R2", "Ugwuegu_LOMO_RMSE"]].copy()
        st.dataframe(show.round(3))
        st.download_button("Download metrics (CSV)", metrics.to_csv(index=False), "model_metrics.csv", "text/csv")
    t = st.tabs(["Comparison", "Predicted vs measured", "Best-model diagnostics", "Cross-validation", "Over-fitting", "Learning curve", "Error analysis"])
    with t[0]:
        show_fig("09_model_comparison.png"); show_fig("10_model_radar.png"); show_fig("11_3d_bar_r2.png")
    with t[1]:
        show_fig("12_predicted_vs_measured_all_models.png")
    with t[2]:
        show_fig("13_best_model_diagnostics.png")
    with t[3]:
        show_fig("14_cross_validation_boxplot.png")
    with t[4]:
        show_fig("15_overfitting_check.png")
    with t[5]:
        show_fig("16_learning_curve.png")
    with t[6]:
        show_fig("17_error_by_range.png")

st.markdown(f'<div class="foot">{AUTHOR}, Matric No. {MATRIC_NO}</div>', unsafe_allow_html=True)
