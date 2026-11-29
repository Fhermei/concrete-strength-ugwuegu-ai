# """
# Streamlit app - Artificial Intelligence Method for Predicting the Strength of Concrete Using Ugwuegu Sandstone.
# Author: MBEYI, PASCHAL AGHA  |  Matric No: 2021100000511

# Design: EduFlow UI Bible (Sora, navy + primary action colour, 16 px cards, soft shadows, 200 ms transitions)
# re-coloured in blue, with a restrained academic layout.
# """
# import json
# import time
# import urllib.parse
# from pathlib import Path

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import streamlit as st

# from src.config import *
# from src import inference as inf

# st.set_page_config(page_title="Concrete Strength Prediction | Ugwuegu Sandstone", layout="wide")

# # -------------------------------------------------------------------------------------
# #  Design tokens (UI Bible, blue edition)
# # -------------------------------------------------------------------------------------
# PRIMARY = "#1D5FA8"      # primary action (replaces the Bible's orange)
# PRIMARY_D = "#174C87"
# NAVY = "#0B2A4A"         # secondary / navigation
# NAVY_2 = "#12385F"
# INK = "#0B2A4A"
# MUTED = "#5B6B7F"
# LINE = "#D5E0EE"
# SOFT = "#EEF4FB"
# MID = "#5B9BD5"
# LIGHT = "#BBD6F0"
# OK, WARN, ERR = "#16A34A", "#D97706", "#DC2626"


# # =====================================================================================
# #  THEME: clean blue background, faint rocks + sand, wave loader, cards
# # =====================================================================================
# def _background_svg():
#     rocks = [(120, 800, 90, 55, 0), (260, 835, 60, 38, 1), (520, 815, 110, 62, 0), (700, 845, 55, 32, 1),
#              (980, 810, 100, 58, 0), (1180, 840, 70, 40, 1), (1380, 805, 120, 70, 0), (1520, 845, 60, 34, 1)]
#     r = ""
#     for cx, cy, rx, ry, k in rocks:
#         fill = "url(%23rk1)" if k == 0 else "url(%23rk2)"
#         r += (f"<ellipse cx='{cx}' cy='{cy}' rx='{rx}' ry='{ry}' fill='{fill}'/>"
#               f"<ellipse cx='{cx - rx * .25}' cy='{cy - ry * .35}' rx='{rx * .35}' ry='{ry * .22}' fill='white' opacity='.18'/>")
#     pebbles = "".join(f"<circle cx='{x}' cy='{y}' r='{s}' fill='%238d99a6' opacity='.85'/>"
#                       for x, y, s in [(60, 880, 9), (210, 872, 7), (400, 884, 10), (610, 876, 8), (860, 882, 9),
#                                       (1090, 874, 7), (1290, 883, 10), (1450, 876, 8), (1570, 884, 9)])
#     svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' preserveAspectRatio='xMidYMax slice'>"
#            "<defs><linearGradient id='sand' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='%23f1d58a'/>"
#            "<stop offset='1' stop-color='%23c9a24f'/></linearGradient>"
#            "<radialGradient id='rk1' cx='.35' cy='.3' r='.8'><stop offset='0' stop-color='%23a7b1bb'/>"
#            "<stop offset='1' stop-color='%234a5560'/></radialGradient>"
#            "<radialGradient id='rk2' cx='.35' cy='.3' r='.8'><stop offset='0' stop-color='%23c3b79a'/>"
#            "<stop offset='1' stop-color='%237a6a4f'/></radialGradient></defs>"
#            "<path d='M0 790 Q300 740 600 785 T1200 780 T1600 770 V900 H0Z' fill='url(%23sand)'/>"
#            "<path d='M0 840 Q250 805 500 840 T1000 838 T1600 826 V900 H0Z' fill='%23d9b866'/>"
#            + r + pebbles + "</svg>")
#     return svg.replace("#", "%23") if "%23" not in svg else svg


# CSS = """
# <style>
# @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&display=swap');

# :root{
#   --primary:__PRIMARY__; --primary-d:__PRIMARY_D__; --navy:__NAVY__; --navy2:__NAVY_2__;
#   --ink:__INK__; --muted:__MUTED__; --line:__LINE__; --soft:__SOFT__;
#   --shadow-sm:0 1px 3px rgba(11,42,74,.06),0 8px 24px rgba(11,42,74,.05);
#   --shadow-md:0 4px 12px rgba(11,42,74,.10);
# }

# /* ---------- base ---------- */
# .stApp{ background: linear-gradient(180deg,#D6E6F7 0%,#E3EEFA 55%,#EAF2FB 100%); color:var(--ink); }
# .stApp::after{ content:""; position:fixed; left:0; right:0; bottom:0; height:22vh; z-index:0; pointer-events:none;
#   background-image:url("data:image/svg+xml;utf8,__SVG__"); background-size:cover; background-position:bottom center; opacity:.22; }
# .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
# .stApp input, .stApp textarea, .stApp button, .stApp table, .stApp [data-testid="stMarkdownContainer"],
# .stApp [data-testid="stCaptionContainer"]{ font-family:'Sora',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; }
# [data-testid="stHeader"]{ background:transparent; }
# [data-testid="stHeaderActionElements"]{ display:none; }
# [data-testid="stMainBlockContainer"], .main .block-container{ padding:1.6rem 2.2rem 3rem 2.2rem; max-width:1280px; position:relative; z-index:1; }
# h1,h2,h3,h4,h5{ color:var(--navy); letter-spacing:-.01em; }
# h2{ font-size:1.35rem !important; font-weight:700 !important; margin-top:.6rem; }
# h3{ font-size:1.05rem !important; font-weight:600 !important; }
# p, li{ font-size:.92rem; line-height:1.65; color:#1E3A5C; }
# hr{ border:none; border-top:1px solid var(--line); margin:1.4rem 0; }
# .stCaption, [data-testid="stCaptionContainer"]{ color:var(--muted); }

# /* ---------- sidebar ---------- */
# [data-testid="stSidebar"]{ background:var(--navy); border-right:none; }
# [data-testid="stSidebar"] *{ color:#DCE9F8; }
# [data-testid="stSidebar"] .brand{ font-weight:700; font-size:.95rem; letter-spacing:.02em; color:#fff; line-height:1.35; }
# [data-testid="stSidebar"] .brand small{ display:block; font-weight:400; font-size:.7rem; letter-spacing:.14em; color:#8FB4DD; margin-top:.35rem; text-transform:uppercase; }
# [data-testid="stSidebar"] .sec{ font-size:.66rem; letter-spacing:.16em; text-transform:uppercase; color:#8FB4DD; margin:1.4rem 0 .5rem 0; font-weight:600; }
# [data-testid="stSidebar"] hr{ border-top:1px solid rgba(255,255,255,.12); }
# [data-testid="stSidebar"] [role="radiogroup"]{ gap:.2rem; }
# [data-testid="stSidebar"] [role="radiogroup"] label{ padding:.6rem .85rem; border-radius:10px; width:100%; cursor:pointer;
#   transition:background 200ms ease; border-left:3px solid transparent; }
# [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{ display:none; }
# [data-testid="stSidebar"] [role="radiogroup"] label:hover{ background:rgba(255,255,255,.07); }
# [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){ background:rgba(255,255,255,.12); border-left-color:#7DB4EA; }
# [data-testid="stSidebar"] [role="radiogroup"] label p{ font-size:.86rem; font-weight:500; margin:0; color:#DCE9F8; }
# [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{ color:#fff; font-weight:600; }
# .kv{ display:flex; justify-content:space-between; gap:.6rem; padding:.42rem 0; border-bottom:1px solid rgba(255,255,255,.09); font-size:.8rem; }
# .kv span:first-child{ color:#8FB4DD; } .kv span:last-child{ color:#fff; font-weight:600; text-align:right; }

# /* ---------- hero ---------- */
# .hero{ background:var(--navy); color:#fff; border-radius:20px; padding:1.9rem 2.2rem 1.5rem 2.2rem; margin-bottom:1.4rem;
#   box-shadow:var(--shadow-md); position:relative; overflow:hidden; }
# .hero .rule{ width:56px; height:3px; background:#7DB4EA; border-radius:3px; margin-bottom:1.1rem; }
# .hero h1{ color:#fff !important; font-size:1.5rem !important; font-weight:700 !important; line-height:1.4; letter-spacing:.04em;
#   margin:0 0 1.3rem 0; max-width:900px; text-transform:uppercase; }
# .hero .meta{ display:flex; flex-wrap:wrap; gap:2.4rem; border-top:1px solid rgba(255,255,255,.16); padding-top:1rem; }
# .hero .meta .k{ font-size:.66rem; letter-spacing:.16em; text-transform:uppercase; color:#8FB4DD; font-weight:600; }
# .hero .meta .v{ font-size:.98rem; font-weight:600; color:#fff; letter-spacing:.03em; margin-top:.15rem; }

# /* ---------- cards ---------- */
# .stat-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:1rem; margin-bottom:1rem; }
# .stat{ background:#fff; border-radius:16px; padding:1.05rem 1.2rem; box-shadow:var(--shadow-sm); border-top:3px solid var(--primary);
#   transition:box-shadow 200ms ease; }
# .stat:hover{ box-shadow:var(--shadow-md); }
# .stat .l{ font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); font-weight:600; }
# .stat .v{ font-size:1.6rem; font-weight:700; color:var(--navy); line-height:1.2; margin-top:.35rem; }
# .stat .v small{ font-size:.75rem; font-weight:500; color:var(--muted); margin-left:.25rem; }
# .stat.sm .v{ font-size:1.25rem; }
# .stat.ok{ border-top-color:__OK__; } .stat.warn{ border-top-color:__WARN__; } .stat.bad{ border-top-color:__ERR__; }

# .result{ display:grid; grid-template-columns:1.6fr 1fr; gap:1rem; margin-bottom:1rem; }
# .result-main{ background:var(--navy); color:#fff; border-radius:16px; padding:1.4rem 1.6rem; box-shadow:var(--shadow-md); }
# .result-main .l{ font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; color:#8FB4DD; font-weight:600; }
# .result-main .n{ font-size:3rem; font-weight:700; line-height:1.1; margin:.4rem 0 .2rem 0; }
# .result-main .n span{ font-size:1rem; font-weight:500; color:#8FB4DD; margin-left:.4rem; }
# .result-main .s{ font-size:.85rem; color:#C7DBF1; }
# .result-status{ background:#fff; border-radius:16px; padding:1.4rem 1.4rem; box-shadow:var(--shadow-sm); display:flex; flex-direction:column; justify-content:center; }
# .result-status .l{ font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); font-weight:600; }
# .badge{ display:inline-block; margin-top:.6rem; padding:.45rem 1.1rem; border-radius:9999px; font-weight:700; letter-spacing:.1em; font-size:.95rem; width:fit-content; }
# .badge.PASS{ background:#DCFCE7; color:#15803D; } .badge.MARGINAL{ background:#FEF3C7; color:#B45309; } .badge.FAIL{ background:#FEE2E2; color:#B91C1C; }
# .result-status .t{ font-size:.78rem; color:var(--muted); margin-top:.7rem; }

# .card{ border-radius:12px; padding:.85rem 1.1rem; margin-bottom:.6rem; color:#1E3A5C; background:#fff; border-left:4px solid var(--primary);
#   box-shadow:var(--shadow-sm); font-size:.9rem; line-height:1.6; }
# .card.good{ border-left-color:__OK__; } .card.warn{ border-left-color:__WARN__; } .card.bad{ border-left-color:__ERR__; } .card.info{ border-left-color:var(--primary); }
# .panel-title{ font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:var(--primary); font-weight:700; margin:.2rem 0 .7rem 0; }
# .section-title{ font-size:1.05rem; font-weight:700; color:var(--navy); margin:1.8rem 0 .2rem 0; }
# .section-sub{ font-size:.82rem; color:var(--muted); margin-bottom:.9rem; }

# .steps{ background:#fff; border-radius:16px; padding:.4rem 1.2rem; box-shadow:var(--shadow-sm); }
# .step{ display:flex; gap:.9rem; padding:.7rem 0; border-bottom:1px solid var(--soft); color:#1E3A5C; font-size:.86rem; line-height:1.55; }
# .step:last-child{ border-bottom:none; }
# .step .no{ flex:0 0 1.7rem; height:1.7rem; border-radius:9999px; background:var(--soft); color:var(--primary); font-weight:700; font-size:.78rem;
#   display:flex; align-items:center; justify-content:center; }

# /* ---------- inputs ---------- */
# [data-testid="stForm"]{ background:#fff; border:none; border-radius:16px; padding:1.4rem 1.5rem 1.2rem 1.5rem; box-shadow:var(--shadow-sm); }
# [data-testid="stForm"] h5{ font-size:.7rem !important; letter-spacing:.16em; text-transform:uppercase; color:var(--primary) !important; font-weight:700 !important; margin:.2rem 0 .4rem 0; }
# .stApp label p, [data-testid="stWidgetLabel"] p{ font-size:.78rem !important; font-weight:600 !important; color:var(--navy) !important; letter-spacing:.01em; }
# [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"]{
#   background:#F6F9FD !important; border-radius:10px !important; border:1px solid var(--line) !important; min-height:42px; transition:all 200ms ease; }
# [data-baseweb="input"]:hover, [data-baseweb="select"] > div:hover{ border-color:#9DBCE0 !important; }
# [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within{
#   border-color:var(--primary) !important; background:#fff !important; box-shadow:0 0 0 3px rgba(29,95,168,.15); }
# [data-baseweb="input"] input{ font-weight:600; color:var(--navy); background:transparent !important; }
# [data-testid="stNumberInputContainer"]{ border-radius:10px; }
# [data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"]{ background:transparent !important; color:var(--primary) !important; }
# [data-baseweb="select"] div{ color:var(--navy); font-weight:500; }
# [data-testid="stSlider"] [role="slider"]{ background:var(--primary) !important; box-shadow:0 0 0 4px rgba(29,95,168,.18); }
# [data-testid="stSlider"] [data-testid="stThumbValue"]{ color:var(--primary) !important; font-weight:700; }
# [data-testid="stExpander"]{ background:#F6F9FD; border:1px solid var(--line); border-radius:12px; }
# [data-testid="stExpander"] summary p{ font-size:.82rem; font-weight:600; color:var(--navy); }

# /* ---------- buttons ---------- */
# .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button{
#   background:var(--primary); color:#fff !important; border:none; border-radius:10px; height:2.9rem; padding:0 1.6rem; font-weight:600;
#   letter-spacing:.03em; font-size:.88rem; transition:all 200ms ease; box-shadow:0 2px 6px rgba(29,95,168,.25); }
# [data-testid="stFormSubmitButton"] > button{ width:100%; margin-top:.6rem; }
# .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover{
#   background:var(--primary-d); transform:scale(1.02); box-shadow:var(--shadow-md); color:#fff !important; }
# .stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p{ color:#fff !important; font-weight:600; font-size:.88rem; }
# .stDownloadButton > button{ background:#fff; color:var(--primary) !important; border:1px solid var(--primary); box-shadow:none; }
# .stDownloadButton > button p{ color:var(--primary) !important; }
# .stDownloadButton > button:hover{ background:var(--primary); color:#fff !important; } .stDownloadButton > button:hover p{ color:#fff !important; }

# /* ---------- tabs, tables, images ---------- */
# [data-baseweb="tab-list"]{ gap:.4rem; border-bottom:1px solid var(--line); }
# [data-baseweb="tab"]{ padding:.55rem 1rem; border-radius:8px 8px 0 0; }
# [data-baseweb="tab"] p{ font-size:.82rem; font-weight:600; color:var(--muted); }
# [data-baseweb="tab"][aria-selected="true"] p{ color:var(--primary); }
# [data-baseweb="tab-highlight"]{ background:var(--primary) !important; height:3px !important; }
# [data-testid="stMarkdownContainer"] table{ width:100%; border-collapse:collapse; background:#fff; border-radius:12px; overflow:hidden; box-shadow:var(--shadow-sm); font-size:.84rem; }
# [data-testid="stMarkdownContainer"] th{ background:var(--navy); color:#fff; font-weight:600; text-align:left; padding:.65rem .8rem; font-size:.74rem; letter-spacing:.08em; text-transform:uppercase; }
# [data-testid="stMarkdownContainer"] td{ padding:.65rem .8rem; border-bottom:1px solid var(--soft); color:#1E3A5C; }
# [data-testid="stDataFrame"]{ border-radius:12px; overflow:hidden; box-shadow:var(--shadow-sm); }
# [data-testid="stImage"] img{ border-radius:12px; background:#fff; box-shadow:var(--shadow-sm); }
# [data-testid="stPyplot"] img, [data-testid="stImage"]{ background:transparent; }

# /* ---------- wave loader (kept) ---------- */
# .wave-box{ position:relative; height:210px; border-radius:16px; overflow:hidden; background:linear-gradient(180deg,#0B2A4A,#1D5FA8); box-shadow:var(--shadow-md); }
# .wave-box .txt{ position:absolute; top:34%; width:100%; text-align:center; color:#fff; font-weight:600; font-size:1rem; letter-spacing:.02em; z-index:5; padding:0 1rem; }
# .wave-box svg{ position:absolute; bottom:0; left:0; width:200%; height:120px; }
# .w1{ animation:wv 6s linear infinite; } .w2{ animation:wv 9s linear infinite reverse; } .w3{ animation:wv 4.5s linear infinite; }
# @keyframes wv{ from{ transform:translateX(0); } to{ transform:translateX(-50%); } }
# .rock{ position:absolute; bottom:6px; background:radial-gradient(circle at 30% 30%,#b7c0c9,#4a5560); border-radius:50% 50% 45% 45%; z-index:4; }
# .sandbed{ position:absolute; bottom:0; width:100%; height:26px; background:linear-gradient(180deg,#f1d58a,#c9a24f); z-index:3; }
# .pulse{ display:inline-block; animation:pl 1.2s ease-in-out infinite; } @keyframes pl{ 50%{ opacity:.45; } }
# @keyframes slideIn{ from{ transform:translateY(10px); opacity:0; } to{ transform:translateY(0); opacity:1; } }
# .result, .stat-grid, .steps, .card{ animation:slideIn 240ms ease-out; }

# .foot{ text-align:center; color:var(--muted); font-size:.72rem; letter-spacing:.1em; margin-top:2.5rem; text-transform:uppercase; }

# @media (max-width:768px){
#   [data-testid="stMainBlockContainer"], .main .block-container{ padding:1rem .9rem 2rem .9rem; }
#   .hero{ padding:1.3rem 1.2rem; } .hero h1{ font-size:1.05rem !important; } .hero .meta{ gap:1.2rem; }
#   .result{ grid-template-columns:1fr; } .result-main .n{ font-size:2.4rem; }
# }
# </style>
# """
# for k, v in {"__PRIMARY_D__": PRIMARY_D, "__PRIMARY__": PRIMARY, "__NAVY_2__": NAVY_2, "__NAVY__": NAVY, "__INK__": INK,
#              "__MUTED__": MUTED, "__LINE__": LINE, "__SOFT__": SOFT, "__OK__": OK, "__WARN__": WARN, "__ERR__": ERR,
#              "__SVG__": _background_svg()}.items():
#     CSS = CSS.replace(k, v)
# st.markdown(CSS, unsafe_allow_html=True)

# # ---------- matplotlib theme: one consistent, clean chart style ----------
# plt.rcParams.update({
#     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
#     "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "axes.titlecolor": NAVY,
#     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": NAVY,
#     "axes.spines.top": False, "axes.spines.right": False,
#     "axes.grid": True, "grid.color": "#E6EEF8", "grid.linewidth": .8, "axes.axisbelow": True,
#     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
#     "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
#     "legend.frameon": False, "font.family": "sans-serif",
# })


# def wave_html(msg):
#     path = "M0 40 Q100 0 200 40 T400 40 T600 40 T800 40 T1000 40 T1200 40 T1400 40 T1600 40 V120 H0Z"
#     return f"""
# <div class="wave-box">
#   <div class="txt"><span class="pulse">{msg}</span></div>
#   <div class="rock" style="left:8%;width:70px;height:38px"></div><div class="rock" style="left:62%;width:92px;height:50px"></div>
#   <div class="rock" style="left:84%;width:54px;height:30px"></div>
#   <svg class="w3" viewBox="0 0 1600 120" preserveAspectRatio="none"><path d="{path}" fill="#7DB4EA" opacity=".35"/></svg>
#   <svg class="w2" viewBox="0 0 1600 120" preserveAspectRatio="none" style="bottom:8px"><path d="{path}" fill="#5B9BD5" opacity=".55"/></svg>
#   <svg class="w1" viewBox="0 0 1600 120" preserveAspectRatio="none" style="bottom:-8px"><path d="{path}" fill="#DCEBFA" opacity=".75"/></svg>
#   <div class="sandbed"></div>
# </div>"""


# def hero():
#     st.markdown(f"""<div class="hero"><div class="rule"></div><h1>{TOPIC.upper()}</h1>
# <div class="meta"><div><div class="k">Researcher</div><div class="v">{STUDENT_NAME.upper()}</div></div>
# <div><div class="k">Matric No.</div><div class="v">{MATRIC_NO}</div></div></div></div>""", unsafe_allow_html=True)


# def card(kind, text):
#     st.markdown(f'<div class="card {kind}">{text}</div>', unsafe_allow_html=True)


# def stat(label, value, kind="", small=False):
#     return f'<div class="stat {kind} {"sm" if small else ""}"><div class="l">{label}</div><div class="v">{value}</div></div>'


# def stat_grid(items):
#     st.markdown('<div class="stat-grid">' + "".join(items) + "</div>", unsafe_allow_html=True)


# def section(title, sub=""):
#     st.markdown(f'<div class="section-title">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""),
#                 unsafe_allow_html=True)


# def kv(k, v):
#     return f'<div class="kv"><span>{k}</span><span>{v}</span></div>'


# def clean_ax(ax, grid_axis="y"):
#     ax.grid(False)
#     ax.grid(True, axis=grid_axis)
#     ax.tick_params(length=0)
#     for s in ("left", "bottom"):
#         ax.spines[s].set_color(LINE)


# # =====================================================================================
# #  Artifacts (auto-retrain if the saved models do not match this machine's scikit-learn)
# # =====================================================================================
# @st.cache_resource(show_spinner=False)
# def get_artifacts():
#     try:
#         return inf.load_artifacts()
#     except Exception as e:
#         with st.spinner("Saved models were built with a different scikit-learn version - retraining (about 2-3 min, one time)..."):
#             from src.train import run_pipeline
#             run_pipeline(fast=True, make_figs=True, log=lambda *_: None)
#         return inf.load_artifacts()


# @st.cache_data(show_spinner=False)
# def load_csv(name):
#     p = RESULT_DIR / name
#     return pd.read_csv(p) if p.exists() else None


# @st.cache_data(show_spinner=False)
# def load_dataset():
#     return pd.read_csv(MODEL_CSV)


# def show_fig(name, caption=None):
#     p = FIG_DIR / name
#     if p.exists():
#         st.image(str(p), caption=caption)
#     else:
#         st.info(f"Figure {name} not found - run `python -m src.train` to generate it.")


# meta, best_model, committee = get_artifacts()
# metrics = load_csv("model_metrics.csv")

# # =====================================================================================
# #  Sidebar navigation
# # =====================================================================================
# PAGES = ["Research Overview", "Prediction & Recommendation", "Model Evaluation"]
# with st.sidebar:
#     st.markdown('<div class="brand">Concrete Strength<br>Prediction System<small>Ugwuegu Sandstone</small></div>', unsafe_allow_html=True)
#     st.markdown('<div class="sec">Navigation</div>', unsafe_allow_html=True)
#     page = st.radio("Go to", PAGES, label_visibility="collapsed")
#     st.markdown('<div class="sec">Deployed model</div>', unsafe_allow_html=True)
#     st.markdown(kv("Model", meta["best_model"]) + kv("Test R²", f"{meta['best_test_metrics']['Test_R2']:.3f}")
#                 + kv("Test RMSE", f"{meta['best_test_metrics']['Test_RMSE']:.2f} MPa")
#                 + kv("Specimens", f"{meta['n_specimens']:,}") + kv("Mixes", f"{meta['n_mixes']:,}"), unsafe_allow_html=True)

# hero()

# # =====================================================================================
# #  PAGE 1 - Overview
# # =====================================================================================
# if page == PAGES[0]:
#     bt = meta["best_test_metrics"]
#     stat_grid([stat("Deployed model", meta["best_model"], small=True),
#                stat("Test R² (unseen mixes)", f"{bt['Test_R2']:.3f}"),
#                stat("Test RMSE (MPa)", f"{bt['Test_RMSE']:.2f}"),
#                stat("Test MAPE", f"{bt['Test_MAPE']:.1f}%")])
#     st.subheader("Aim")
#     st.write("To develop and evaluate artificial-intelligence models for predicting the compressive strength of concrete "
#              "incorporating Ugwuegu sandstone as a partial replacement for granite aggregate.")
#     a, b = st.columns(2, gap="large")
#     with a:
#         st.subheader("Objectives")
#         st.markdown("""
# 1. Develop AI models that predict compressive strength from mix-design parameters and curing age.
# 2. Compare a baseline (Multiple Linear Regression) with Decision Tree, Random Forest, Extra Trees, SVR, a tuned **MLP neural network** and the gradient-boosting family (Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, CatBoost).
# 3. Optimise (hyper-parameter tune) every model with mix-grouped cross-validation.
# 4. Validate the optimised models on **unseen mixes** (independent test set) and on the researcher's own Ugwuegu laboratory mixes (leave-one-mix-out).
# 5. Identify the most influential inputs (permutation importance / SHAP / partial dependence).
# 6. Convert predictions into an engineering decision: strength class, maximum sandstone replacement and corrective advice.
# """)
#         st.subheader("Research questions")
#         st.markdown("""
# - Can AI models accurately predict the strength of concrete containing Ugwuegu sandstone?
# - How do the machine-learning models compare with Multiple Linear Regression?
# - How does replacing granite with Ugwuegu sandstone affect compressive strength?
# - Which input variable has the greatest influence on strength?
# - Which model gives the best balance between accuracy and generalisation?
# """)
#     with b:
#         st.subheader("Hypotheses")
#         h = meta["hypotheses"]
#         h1, h2, h3 = h["H1"], h["H2"]["friedman_test_errors"], h["H3"]["ols"]
#         st.markdown(f"""
# | Hypothesis | Statement (H₀) | Result |
# |---|---|---|
# | **H₀₁** | No significant relationship between constituents, curing age and strength | **{'Rejected' if h1['reject_H0'] else 'Not rejected'}** (F = {h1['F']:.1f}, p = {h1['p']:.2g}) |
# | **H₀₂** | No significant difference between the models' predictive performance | **{'Rejected' if h2['reject_H0'] else 'Not rejected'}** (Friedman χ² = {h2['chi2']:.1f}, p = {h2['p']:.2g}) |
# | **H₀₃** | Sandstone replacement has no significant effect on strength | **{'Rejected' if h3['reject_H0'] else 'Not rejected'}** (slope = {h3['slope_per_pct']:.2f} MPa/%, p = {h3['p_slope']:.2g}) |
# """)
#         st.subheader("Input variables")
#         st.markdown("Cement · Fine aggregate (sand) · Granite · **Ugwuegu sandstone** · Water · Water-cement ratio · "
#                     "Curing age · *optional:* Fly ash · GGBS · Superplasticizer. **Target:** compressive strength (MPa).")
#         card("warn", "<b>Scope note:</b> only conventional concretes from the merged dataset are used (UHPC, geopolymer, "
#                      "recycled-aggregate and foamed concretes are excluded). Sandstone-bearing specimens are few "
#                      "(20 own-lab + 17 literature), so sandstone predictions should be treated as indicative.")
#     show_fig("01_pipeline_flow.png")

# # =====================================================================================
# #  PAGE 2 - Predict & Recommend
# # =====================================================================================
# elif page == PAGES[1]:
#     st.header("Strength Prediction & Recommendation")
#     st.markdown('<div class="section-sub">Enter a mix design to obtain the predicted compressive strength, its 90 % interval and a '
#                 'design-class check with corrective advice.</div>', unsafe_allow_html=True)
#     PRESETS = {
#         "Custom mix": None,
#         "Lab Mix 1 - control (0 % sandstone)": dict(cement=300, fine=600, coarse=1200, pct=0, wc=0.50, age=28),
#         "Lab Mix 2 - 5 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=5, wc=0.50, age=28),
#         "Lab Mix 3 - 10 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=10, wc=0.50, age=28),
#         "Lab Mix 4 - 15 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=15, wc=0.50, age=28),
#         "Lab Mix 5 - 20 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=20, wc=0.50, age=28),
#         "Structural mix (C30 attempt, 10 % sandstone)": dict(cement=380, fine=700, coarse=1100, pct=10, wc=0.45, age=28),
#     }
#     defaults = dict(cement=300, fine=600, coarse=1200, pct=10, wc=0.50, age=28, fly=0, ggbs=0, sp=0, fck=25, sd=5.0)
#     for k, v in defaults.items():
#         st.session_state.setdefault("in_" + k, v)

#     def apply_preset():
#         p = PRESETS[st.session_state["preset"]]
#         if p:
#             for k, v in p.items():
#                 st.session_state["in_" + k] = v

#     st.selectbox("Start from a preset (optional)", list(PRESETS.keys()), key="preset", on_change=apply_preset)
#     left, right = st.columns([1, 1.25], gap="large")
#     with left:
#         with st.form("mixform"):
#             st.markdown("##### Mix proportions (per m³ of concrete)")
#             c1, c2 = st.columns(2)
#             cement = c1.number_input("Cement (kg/m³)", 50, 700, step=5, key="in_cement")
#             fine = c2.number_input("Fine aggregate / sand (kg/m³)", 300, 1300, step=10, key="in_fine")
#             coarse = c1.number_input("Total coarse aggregate (kg/m³)", 300, 1600, step=10, key="in_coarse")
#             pct = c2.slider("Ugwuegu sandstone replacing granite (%)", 0, 100, key="in_pct")
#             wc = c1.number_input("Water-cement ratio", 0.20, 1.00, step=0.01, format="%.2f", key="in_wc")
#             age = c2.number_input("Curing age (days)", 1, 365, step=1, key="in_age")
#             st.caption(f"Water content will be computed as w/c × cement = **{wc * cement:.1f} kg/m³**; "
#                        f"granite = **{coarse * (1 - pct / 100):.0f}**, sandstone = **{coarse * pct / 100:.0f} kg/m³**.")
#             with st.expander("Optional supplementary materials / admixture"):
#                 d1, d2, d3 = st.columns(3)
#                 fly = d1.number_input("Fly ash (kg/m³)", 0, 400, step=5, key="in_fly")
#                 ggbs = d2.number_input("GGBS (kg/m³)", 0, 400, step=5, key="in_ggbs")
#                 sp = d3.number_input("Superplasticizer (kg/m³)", 0.0, 35.0, step=0.5, key="in_sp")
#             st.markdown("##### Design target")
#             e1, e2 = st.columns(2)
#             fck = e1.selectbox("Required characteristic strength class f_ck (N/mm²)", GRADES, key="in_fck")
#             sd = e2.number_input("Assumed standard deviation (MPa)", 2.0, 10.0, step=0.5, key="in_sd")
#             go = st.form_submit_button("Predict strength")

#     with right:
#         out = st.empty()
#         if not go and "result" not in st.session_state:
#             out.markdown(wave_html("Enter a mix and press <b>Predict strength</b>"), unsafe_allow_html=True)

#         if go:
#             water = wc * cement
#             granite = coarse * (1 - pct / 100)
#             sand = coarse * pct / 100
#             mix = dict(cement=cement, fine=fine, granite=granite, sandstone=sand, water=water, wc=wc, age=age,
#                        fly=fly, ggbs=ggbs, sp=sp)
#             trace = []

#             def _steps_html():
#                 if not trace:
#                     return ""
#                 return '<div class="steps">' + "".join(
#                     f'<div class="step"><div class="no">{i + 1}</div><div>{t}</div></div>' for i, t in enumerate(trace)) + "</div>"

#             def show_steps(msg):
#                 out.markdown(wave_html(msg) + '<div style="height:.8rem"></div>' + _steps_html(), unsafe_allow_html=True)

#             show_steps("Step 1/6 - validating inputs against the data domain...")
#             time.sleep(0.5)
#             X = inf.mix_to_frame(cement, fine, granite, sand, water, age, fly, ggbs, sp, wc)
#             flags = inf.domain_check(meta, X)
#             trace.append(f"<b>Input validation</b> - {len([f for f in flags if f[0] in ('high', 'medium')])} range warning(s)")
#             show_steps("Step 2/6 - engineering features (sandstone % of coarse, w/c)...")
#             time.sleep(0.5)
#             trace.append(f"<b>Feature engineering</b> - 10 inputs + sandstone % = {X.iloc[0]['sandstone_pct']:.1f} % of coarse aggregate")
#             show_steps("Step 3/6 - running the model committee...")
#             time.sleep(0.5)
#             res = inf.predict(meta, best_model, committee, X)
#             trace.append(f"<b>Model committee</b> - {', '.join(f'{k}: {v:.1f}' for k, v in res['committee'].items())} MPa")
#             show_steps("Step 4/6 - estimating the 90 % prediction interval...")
#             time.sleep(0.5)
#             trace.append(f"<b>Uncertainty</b> - best model <b>{meta['best_model']}</b> = {res['prediction']:.1f} MPa, "
#                          f"90 % interval {res['lower']:.1f}-{res['upper']:.1f} MPa (from unseen-mix test residuals)")
#             show_steps("Step 5/6 - checking the 28-day design target...")
#             time.sleep(0.5)
#             X28 = inf.mix_to_frame(cement, fine, granite, sand, water, 28, fly, ggbs, sp, wc)
#             pred28 = float(best_model.predict(X28)[0])
#             grade = inf.achievable_grade(pred28, sd)
#             trace.append(f"<b>28-day design check</b> - predicted {pred28:.1f} MPa; highest class satisfied: "
#                          f"{'C' + str(grade) if grade else 'below C15'}")
#             show_steps("Step 6/6 - generating recommendations (model sweeps)...")
#             time.sleep(0.5)
#             status, tgt, recs = inf.recommendations(meta, best_model, mix, pred28, fck, sd)
#             trace.append(f"<b>Decision</b> - status <b>{status}</b> against target mean {tgt:.1f} MPa")
#             show_steps("Complete")
#             time.sleep(0.4)
#             st.session_state["result"] = dict(mix=mix, res=res, flags=flags, pred28=pred28, grade=grade, status=status,
#                                               tgt=tgt, recs=recs, trace=trace, fck=fck, sd=sd, X=X)
#             out.empty()

#         R = st.session_state.get("result")
#         if R:
#             res, mix = R["res"], R["mix"]
#             st.markdown(f"""
# <div class="result">
#   <div class="result-main"><div class="l">Predicted compressive strength at {mix['age']:g} days</div>
#     <div class="n">{res['prediction']:.1f}<span>MPa</span></div>
#     <div class="s">90 % prediction interval: {res['lower']:.1f} to {res['upper']:.1f} MPa</div></div>
#   <div class="result-status"><div class="l">Design check - class C{R['fck']} at 28 days</div>
#     <div class="badge {R['status']}">{R['status']}</div>
#     <div class="t">Target mean strength {R['tgt']:.1f} MPa</div></div>
# </div>""", unsafe_allow_html=True)
#             stat_grid([stat("28-day prediction (MPa)", f"{R['pred28']:.1f}", small=True),
#                        stat("Highest class met", f"C{R['grade']}" if R["grade"] else "&lt; C15", small=True),
#                        stat("Committee spread (±MPa)", f"{res['spread']:.1f}", small=True)])

#             # --- interval vs target graphic (display only) ---
#             lo_f, hi_f = 1 + meta["rel_resid_q05"], 1 + meta["rel_resid_q95"]
#             rows = [(f"At {mix['age']:g} d", res["prediction"], res["lower"], res["upper"]),
#                     ("At 28 d", R["pred28"], R["pred28"] * min(lo_f, hi_f), R["pred28"] * max(lo_f, hi_f))]
#             if abs(mix["age"] - 28) < 1e-9:
#                 rows = rows[:1]
#             fig, ax = plt.subplots(figsize=(6.4, 1.2 + 0.7 * len(rows)))
#             for i, (lab, p, lo, hi) in enumerate(rows):
#                 y = len(rows) - 1 - i
#                 ax.hlines(y, lo, hi, color=LIGHT, lw=16, capstyle="round", zorder=2)
#                 ax.plot(p, y, "o", color=NAVY, ms=10, zorder=4, mec="white", mew=2)
#                 ax.text(p, y + .34, f"{p:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY)
#                 ax.text(lo, y - .34, f"{lo:.1f}", ha="center", va="top", fontsize=7.5, color=MUTED)
#                 ax.text(hi, y - .34, f"{hi:.1f}", ha="center", va="top", fontsize=7.5, color=MUTED)
#             ax.axvline(R["tgt"], color=ERR, ls=(0, (4, 3)), lw=1.4, zorder=3)
#             ax.text(R["tgt"], len(rows) - .35, f"  target {R['tgt']:.1f}", color=ERR, fontsize=8, va="bottom", fontweight="bold")
#             ax.set_yticks(range(len(rows)))
#             ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5, color=NAVY)
#             ax.set_ylim(-.9, len(rows) + .1)
#             ax.set_xlabel("Compressive strength (MPa)")
#             ax.set_title("Prediction and 90 % interval against design target")
#             clean_ax(ax, "x")
#             ax.spines["left"].set_visible(False)
#             st.pyplot(fig)
#             plt.close(fig)

#     R = st.session_state.get("result")
#     if R:
#         section("How the pipeline reached the decision")
#         st.markdown('<div class="steps">' + "".join(
#             f'<div class="step"><div class="no">{i + 1}</div><div>{t}</div></div>' for i, t in enumerate(R["trace"])) + "</div>",
#             unsafe_allow_html=True)
#         section("Recommendations")
#         for kind, text in R["recs"]:
#             card(kind, text)
#         for lvl, text in R["flags"]:
#             card({"high": "bad", "medium": "warn", "info": "info"}[lvl], f"<b>Applicability:</b> {text}")

#         mix = R["mix"]; sd_ = R["sd"]
#         ag = inf.age_sweep(best_model, mix, ages=(1, 3, 7, 14, 21, 28, 56, 90))
#         sw = inf.sandstone_sweep(best_model, mix)
#         ws = inf.wc_sweep(best_model, mix)
#         lo_f, hi_f = 1 + meta["rel_resid_q05"], 1 + meta["rel_resid_q95"]
#         section("Sensitivity of the mix", "How the predicted strength responds to curing age, sandstone replacement and water-cement ratio.")
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             fig, ax = plt.subplots(figsize=(5, 3.8))
#             ax.fill_between(ag.age_days, ag.pred * min(lo_f, hi_f), ag.pred * max(lo_f, hi_f), color=LIGHT, alpha=.55, lw=0, label="90 % band")
#             ax.plot(ag.age_days, ag.pred, "-o", color=NAVY, lw=2.2, ms=5, mec="white", mew=1.2, label="Predicted")
#             ax.axhline(R["tgt"], ls=(0, (4, 3)), color=ERR, lw=1.3, label=f"Target {R['tgt']:.1f}")
#             ax.axvline(28, ls=":", color=MUTED, lw=1)
#             ax.set_xlabel("Curing age (days)"); ax.set_ylabel("Strength (MPa)"); ax.set_title("Strength development")
#             ax.legend(loc="lower right"); clean_ax(ax)
#             st.pyplot(fig); plt.close(fig)
#         with c2:
#             fig, ax = plt.subplots(figsize=(5, 3.8))
#             ax.plot(sw.sandstone_pct, sw.pred_28d, "-o", color=PRIMARY, lw=2.2, ms=4.5, mec="white", mew=1)
#             ax.axhline(R["tgt"], ls=(0, (4, 3)), color=ERR, lw=1.3, label=f"Target {R['tgt']:.1f}")
#             cur = 100 * mix["sandstone"] / max(mix["granite"] + mix["sandstone"], 1e-9)
#             ax.axvline(cur, ls=":", color=NAVY, lw=1.3, label=f"Your mix ({cur:.0f} %)")
#             ax.plot([cur], [np.interp(cur, sw.sandstone_pct, sw.pred_28d)], "o", color=NAVY, ms=9, mec="white", mew=2, zorder=5)
#             ax.set_xlabel("Sandstone replacement (%)"); ax.set_ylabel("28-day strength (MPa)"); ax.set_title("Sandstone replacement")
#             ax.legend(loc="best"); clean_ax(ax)
#             st.pyplot(fig); plt.close(fig)
#         with c3:
#             fig, ax = plt.subplots(figsize=(5, 3.8))
#             ax.plot(ws.wc, ws.pred_28d, "-o", color=MID, lw=2.2, ms=4.5, mec="white", mew=1)
#             ax.axhline(R["tgt"], ls=(0, (4, 3)), color=ERR, lw=1.3, label=f"Target {R['tgt']:.1f}")
#             ax.axvline(mix["wc"], ls=":", color=NAVY, lw=1.3, label=f"Your w/c ({mix['wc']:.2f})")
#             ax.plot([mix["wc"]], [np.interp(mix["wc"], ws.wc, ws.pred_28d)], "o", color=NAVY, ms=9, mec="white", mew=2, zorder=5)
#             ax.set_xlabel("Water-cement ratio"); ax.set_ylabel("28-day strength (MPa)"); ax.set_title("Water-cement ratio (cement fixed)")
#             ax.legend(loc="best"); clean_ax(ax)
#             st.pyplot(fig); plt.close(fig)

#         # --- model committee agreement (redesigned) ---
#         comm = pd.Series(res["committee"]).sort_values()
#         section("Model committee agreement", "Each model's prediction for this mix. The shaded band spans the lowest to the highest committee value.")
#         fig, ax = plt.subplots(figsize=(9, 1.5 + 0.6 * len(comm)))
#         best_name = meta["best_model"]
#         n = len(comm)
#         pad = max((comm.max() - comm.min()) * 0.45, 1.5)
#         x0, x1 = comm.min() - pad, comm.max() + pad
#         ax.axvspan(comm.min(), comm.max(), color=SOFT, zorder=0)
#         ax.axvline(res["prediction"], color=NAVY, ls=(0, (4, 3)), lw=1.3, zorder=1)
#         ax.text(res["prediction"], n - .35, f"Deployed model  {res['prediction']:.1f}", ha="center", va="bottom", fontsize=8,
#                 fontweight="bold", color=NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LINE, lw=.8), zorder=6)
#         for i, (k, v) in enumerate(comm.items()):
#             is_best = (k == best_name)
#             c = NAVY if is_best else MID
#             ax.hlines(i, x0, v, color="#D8E6F5", lw=2.2, zorder=2)
#             ax.plot(v, i, "o", ms=15 if is_best else 12, color=c, mec="white", mew=2, zorder=5)
#             ax.text(v, i + .38, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=NAVY, zorder=6,
#                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.9))
#         ax.set_yticks(range(n))
#         ax.set_yticklabels(comm.index, fontsize=9, color=NAVY)
#         ax.set_xlim(x0, x1)
#         ax.set_ylim(-.7, n + .35)
#         ax.set_xlabel("Predicted strength (MPa)")
#         ax.set_title("Predicted strength by committee model")
#         clean_ax(ax, "x")
#         ax.spines["left"].set_visible(False)
#         st.pyplot(fig); plt.close(fig)

#         rep = pd.DataFrame({"Item": ["Cement", "Sand", "Granite", "Sandstone", "Water", "W/C", "Age (d)", "Fly ash", "GGBS", "SP",
#                                      "Predicted (MPa)", "Lower 90%", "Upper 90%", "28-day pred", "Status"],
#                             "Value": [mix["cement"], mix["fine"], mix["granite"], mix["sandstone"], mix["water"], mix["wc"], mix["age"],
#                                       mix["fly"], mix["ggbs"], mix["sp"], round(res["prediction"], 2), round(res["lower"], 2),
#                                       round(res["upper"], 2), round(R["pred28"], 2), R["status"]]})
#         st.download_button("Download this prediction (CSV)", rep.to_csv(index=False), "prediction_report.csv", "text/csv")
#     st.markdown("")
#     card("warn", "Predictions support preliminary mix proportioning only - they do not replace laboratory cube tests "
#                  "(BS EN 12390 / ASTM C39) or the requirements of the applicable design code.")

# # =====================================================================================
# #  PAGE 3 - Model evaluation
# # =====================================================================================
# else:
#     st.header("Model Evaluation")
#     st.markdown("All models were tuned with **mix-grouped 5-fold CV** on 80 % of the mixes and evaluated once on the "
#                 "remaining **20 % unseen mixes**. The deployed model is the one with the best combined rank on **validation (CV) RMSE** and **leave-one-mix-out RMSE on the researcher's own Ugwuegu mixes**, among models that pass an engineering-physics check (more water → weaker, more cement → stronger, older → stronger). The test set is never used for selection.")
#     if metrics is not None:
#         show = metrics[["Rank", "Model", "CV_R2", "CV_RMSE", "Train_R2", "Test_R2", "Test_RMSE", "Test_MAE", "Test_MAPE",
#                         "Test_Within10pct", "Overfit_gap_R2", "Physics_score", "Ugwuegu_LOMO_R2", "Ugwuegu_LOMO_RMSE"]].copy()
#         st.dataframe(show.round(3))
#         st.download_button("Download metrics (CSV)", metrics.to_csv(index=False), "model_metrics.csv", "text/csv")
#     st.markdown("")
#     t = st.tabs(["Comparison", "Predicted vs measured", "Best-model diagnostics", "Cross-validation", "Over-fitting", "Learning curve", "Error analysis"])
#     with t[0]:
#         show_fig("09_model_comparison.png"); show_fig("10_model_radar.png"); show_fig("11_3d_bar_r2.png")
#     with t[1]:
#         show_fig("12_predicted_vs_measured_all_models.png")
#     with t[2]:
#         show_fig("13_best_model_diagnostics.png")
#     with t[3]:
#         show_fig("14_cross_validation_boxplot.png")
#     with t[4]:
#         show_fig("15_overfitting_check.png")
#     with t[5]:
#         show_fig("16_learning_curve.png")
#     with t[6]:
#         show_fig("17_error_by_range.png")

# st.markdown(f'<div class="foot">{STUDENT_NAME.upper()} &nbsp;·&nbsp; {MATRIC_NO}</div>', unsafe_allow_html=True)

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
    PRESETS = {
        "Custom mix": None,
        "Lab Mix 1 - control (0 % sandstone)": dict(cement=300, fine=600, coarse=1200, pct=0, wc=0.50, age=28),
        "Lab Mix 2 - 5 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=5, wc=0.50, age=28),
        "Lab Mix 3 - 10 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=10, wc=0.50, age=28),
        "Lab Mix 4 - 15 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=15, wc=0.50, age=28),
        "Lab Mix 5 - 20 % sandstone": dict(cement=300, fine=600, coarse=1200, pct=20, wc=0.50, age=28),
        "Structural mix (C30 attempt, 10 % sandstone)": dict(cement=380, fine=700, coarse=1100, pct=10, wc=0.45, age=28),
    }
    defaults = dict(cement=300, fine=600, coarse=1200, pct=10, wc=0.50, age=28, fly=0, ggbs=0, sp=0, fck=25, sd=5.0)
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
        with st.form("mixform"):
            panel_head("Mix proportions", "per m³ of concrete")
            c1, c2 = st.columns(2)
            cement = c1.number_input("Cement (kg/m³)", 50, 700, step=5, key="in_cement")
            fine = c2.number_input("Fine aggregate / sand (kg/m³)", 300, 1300, step=10, key="in_fine")
            coarse = c1.number_input("Total coarse aggregate (kg/m³)", 300, 1600, step=10, key="in_coarse")
            pct = c2.slider("Ugwuegu sandstone replacing granite (%)", 0, 100, key="in_pct")
            wc = c1.number_input("Water-cement ratio", 0.20, 1.00, step=0.01, format="%.2f", key="in_wc")
            age = c2.number_input("Curing age (days)", 1, 365, step=1, key="in_age")
            st.caption(f"Water content will be computed as w/c × cement = **{wc * cement:.1f} kg/m³**; "
                       f"granite = **{coarse * (1 - pct / 100):.0f}**, sandstone = **{coarse * pct / 100:.0f} kg/m³**.")
            with st.expander("Optional supplementary materials and admixture"):
                d1, d2, d3 = st.columns(3)
                fly = d1.number_input("Fly ash (kg/m³)", 0, 400, step=5, key="in_fly")
                ggbs = d2.number_input("GGBS (kg/m³)", 0, 400, step=5, key="in_ggbs")
                sp = d3.number_input("Superplasticizer (kg/m³)", 0.0, 35.0, step=0.5, key="in_sp")
            st.markdown("")
            panel_head("Design target")
            e1, e2 = st.columns(2)
            fck = e1.selectbox("Characteristic strength class f_ck (N/mm²)", GRADES, key="in_fck")
            sd = e2.number_input("Assumed standard deviation (MPa)", 2.0, 10.0, step=0.5, key="in_sd")
            go = st.form_submit_button("Predict Strength")

    with right:
        out = st.empty()
        if not go and "result" not in st.session_state:
            out.markdown(wave_html("Enter a mix and select <b>Predict Strength</b>"), unsafe_allow_html=True)

        if go:
            water = wc * cement
            granite = coarse * (1 - pct / 100)
            sand = coarse * pct / 100
            mix = dict(cement=cement, fine=fine, granite=granite, sandstone=sand, water=water, wc=wc, age=age,
                       fly=fly, ggbs=ggbs, sp=sp)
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

        rep = pd.DataFrame({"Item": ["Cement", "Sand", "Granite", "Sandstone", "Water", "W/C", "Age (d)", "Fly ash", "GGBS", "SP",
                                     "Predicted (MPa)", "Lower 90%", "Upper 90%", "28-day pred", "Status"],
                            "Value": [mix["cement"], mix["fine"], mix["granite"], mix["sandstone"], mix["water"], mix["wc"], mix["age"],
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
