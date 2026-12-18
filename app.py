"""
app.py  —  TikTok Analytics Platform (PACE Pipeline)
A generic binary-classification web app: upload any CSV, pick target + text columns,
run the full PACE pipeline (EDA → Feature Engineering → Training → Evaluation → Export → Predict).
"""

import io
import hashlib
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import model_pipeline as mp
import executive_report as er
import gamification as gm

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TikTok Analytics Platform",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS injection
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Background ── */
    .stApp { background-color: #010101 !important; color: #FFFFFF; }

    /* ── Hide default header / footer ── */
    header[data-testid="stHeader"] { display: none !important; }
    footer { display: none !important; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: #0D0D0D !important;
        border-left: 3px solid #FE2C55;
    }
    section[data-testid="stSidebar"] * { color: #FFFFFF !important; }

    /* ── Metric cards ── */
    .metric-card {
        background: #1A1A2E;
        border: 1px solid #2A2A3E;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #8A8A8A;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FE2C55, #25F4EE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(90deg, #FE2C55, #25F4EE) !important;
        color: #010101 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.5rem 2rem !important;
        transition: box-shadow 0.3s ease;
    }
    .stButton > button:hover {
        box-shadow: 0 0 20px rgba(254, 44, 85, 0.6) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] { background: #1A1A2E; border-radius: 12px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { color: #8A8A8A !important; background: transparent; border-radius: 10px; }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #FE2C55, #25F4EE) !important;
        color: #010101 !important;
        font-weight: 700 !important;
    }

    /* ── Progress bars ── */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #FE2C55, #25F4EE) !important;
    }

    /* ── Neon divider ── */
    .neon-divider {
        height: 2px;
        background: linear-gradient(90deg, #FE2C55, #25F4EE, #FE2C55);
        border: none;
        border-radius: 2px;
        margin: 16px 0;
    }

    /* ── Champion banner ── */
    .champion-banner {
        background: linear-gradient(135deg, #1A1A2E 0%, #2A0A14 50%, #0A1A2E 100%);
        border: 1px solid #FE2C55;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-bottom: 24px;
    }
    .champion-banner h2 {
        background: linear-gradient(90deg, #FE2C55, #25F4EE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 1.8rem;
        font-weight: 900;
    }

    /* ── Export cards ── */
    .export-card {
        background: #1A1A2E;
        border: 1px solid #2A2A3E;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        height: 100%;
    }
    .export-card-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #25F4EE;
        margin-bottom: 8px;
    }
    .export-card-desc {
        font-size: 0.85rem;
        color: #8A8A8A;
        margin-bottom: 16px;
    }

    /* ── Feature cards on landing ── */
    /* ── Predict result cards ── */
    .predict-claim {
        background: linear-gradient(135deg, #2A0A14 0%, #1A0A0E 100%);
        border: 2px solid #FE2C55;
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        margin: 16px 0;
    }
    .predict-opinion {
        background: linear-gradient(135deg, #0A1A1E 0%, #0A1A2A 100%);
        border: 2px solid #25F4EE;
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        margin: 16px 0;
    }
    .predict-label {
        font-size: 2.5rem;
        font-weight: 900;
        margin-bottom: 8px;
    }
    .predict-prob {
        font-size: 1rem;
        color: #8A8A8A;
        margin-bottom: 16px;
    }

    /* ── General text colours ── */
    h1, h2, h3, h4 { color: #FFFFFF !important; }
    p, label, span { color: #FFFFFF; }
    .stDataFrame { background: #1A1A2E !important; }

    /* ── Pulse animation on status dot ── */
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0   rgba(254,44,85,0.7); }
        70%  { box-shadow: 0 0 0 8px rgba(254,44,85,0);   }
        100% { box-shadow: 0 0 0 0   rgba(254,44,85,0);   }
    }
    .status-dot-active { animation: pulse 2s infinite; }

    /* ── Neon divider pulse ── */
    @keyframes neonPulse {
        0%, 100% { opacity: 1;   }
        50%       { opacity: 0.5; }
    }
    .neon-divider { animation: neonPulse 2s ease-in-out infinite; }

    /* ── Tab content fade-in ── */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0);    }
    }
    [data-testid='stTabsContent'] > div {
        animation: fadeIn 0.4s ease forwards;
    }

    /* ── Hover card lift ── */
    .hover-card {
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        cursor: pointer;
    }
    .hover-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: 0 12px 32px rgba(254,44,85,0.3);
    }

    /* ── 2026 interface layer: glass, depth and a quiet data grid ── */
    :root {
        color-scheme: dark;
        --surface: rgba(17, 22, 33, 0.84);
        --surface-raised: rgba(25, 32, 46, 0.92);
        --line: rgba(158, 177, 207, 0.14);
        --muted: #A9B4C7;
        --cyan-glow: rgba(37, 244, 238, 0.12);
        --pink-glow: rgba(254, 44, 85, 0.12);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 2%, var(--pink-glow), transparent 30rem),
            radial-gradient(ellipse at 88% 12%, var(--cyan-glow), transparent 34rem),
            linear-gradient(145deg, #080A10 0%, #0B0E16 52%, #090B12 100%) !important;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        opacity: 0.16;
        background-image: linear-gradient(rgba(150, 175, 210, .08) 1px, transparent 1px),
                          linear-gradient(90deg, rgba(150, 175, 210, .08) 1px, transparent 1px);
        background-size: 48px 48px;
        mask-image: linear-gradient(to bottom, black, transparent 78%);
    }
    [data-testid="stAppViewContainer"] > .main,
    [data-testid="stSidebar"] > div:first-child { position: relative; z-index: 1; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1500px;
        margin-left: auto;
        margin-right: auto;
        padding-top: 1.3rem;
    }

    /* Frosted navigation rail */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15, 19, 29, .97), rgba(9, 12, 19, .96)) !important;
        border-right: 1px solid rgba(37, 244, 238, .22);
        border-left: 0;
        box-shadow: 14px 0 45px rgba(0, 0, 0, .22);
        backdrop-filter: blur(18px);
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: rgba(20, 27, 39, .72);
        border: 1px dashed rgba(37, 244, 238, .42);
        border-radius: 16px;
    }

    /* A raised, tactile layer for controls and data surfaces */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #FE2C55 0%, #C92C76 48%, #25AEBB 100%) !important;
        color: #fff !important;
        border: 1px solid rgba(255,255,255,.2) !important;
        border-radius: 13px !important;
        box-shadow: 0 7px 0 rgba(5, 8, 14, .8), 0 12px 28px rgba(254,44,85,.18),
                    inset 0 1px 0 rgba(255,255,255,.24) !important;
        transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px);
        filter: saturate(1.18) brightness(1.08);
        box-shadow: 0 9px 0 rgba(5, 8, 14, .8), 0 18px 36px rgba(37,244,238,.16) !important;
    }
    .stButton > button:active, .stDownloadButton > button:active {
        transform: translateY(2px);
        box-shadow: 0 3px 0 rgba(5, 8, 14, .8) !important;
    }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
    [data-baseweb="tab"]:focus-visible {
        outline: 2px solid #25F4EE !important;
        outline-offset: 3px;
    }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"],
    [data-testid="stTable"], [data-testid="stAlert"] {
        border: 1px solid var(--line);
        border-radius: 18px;
        overflow: hidden;
        box-shadow: 0 16px 42px rgba(0, 0, 0, .2), inset 0 1px 0 rgba(255,255,255,.035);
    }
    [data-testid="stPlotlyChart"] { background: var(--surface); padding: 8px; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(16, 21, 32, .78);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 6px;
        backdrop-filter: blur(16px);
    }
    .stTabs [data-baseweb="tab"] { border-radius: 11px; transition: background .2s ease, transform .2s ease; }
    .stTabs [data-baseweb="tab"]:hover { background: rgba(255,255,255,.06); transform: translateY(-1px); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, rgba(254,44,85,.22), rgba(37,244,238,.15)) !important;
        color: #fff !important;
        box-shadow: inset 0 0 0 1px rgba(37,244,238,.28), 0 5px 18px rgba(37,244,238,.08);
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(25,32,46,.86), rgba(13,17,27,.9));
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 16px 18px;
        box-shadow: 0 12px 28px rgba(0,0,0,.2), inset 0 1px rgba(255,255,255,.05);
        transition: transform .22s ease, border-color .22s ease;
    }
    [data-testid="stMetric"]:hover { transform: translateY(-3px); border-color: rgba(37,244,238,.38); }
    h1, h2, h3 { letter-spacing: -.025em; }
    p, [data-testid="stMarkdownContainer"] li { color: #D1D8E5; }
    [data-testid="stCaptionContainer"], small { color: var(--muted) !important; }
    .neon-divider { height: 1px; opacity: .72; animation: none; }

    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding: .8rem 1rem 2rem; }
        .stTabs [data-baseweb="tab-list"] { overflow-x: auto; }
        .stTabs [data-baseweb="tab"] { padding: .45rem .65rem; }
        [data-testid="stMetric"] { padding: 12px; }
        .stButton > button, .stDownloadButton > button { width: 100%; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: .01ms !important;
        }
    }

    /* ── Colorful product hero and hand-built 3D artwork ── */
    .brand-hero {
        isolation: isolate;
        position: relative;
        display: grid;
        grid-template-columns: minmax(0, 1.12fr) minmax(260px, .88fr);
        align-items: center;
        min-height: 255px;
        gap: 1.2rem;
        margin: 10px 0 14px;
        padding: clamp(22px, 3.2vw, 34px);
        overflow: hidden;
        border: 1px solid rgba(202, 213, 255, .19);
        border-radius: 30px;
        background:
            radial-gradient(ellipse at 82% 8%, rgba(37,244,238,.22), transparent 29%),
            radial-gradient(ellipse at 14% 100%, rgba(254,44,85,.24), transparent 37%),
            linear-gradient(118deg, rgba(31,27,53,.98), rgba(15,23,39,.97) 55%, rgba(11,30,40,.98));
        box-shadow: 0 26px 70px rgba(0,0,0,.34), inset 0 1px rgba(255,255,255,.12);
    }
    .brand-hero::before {
        content: ""; position: absolute; inset: 0; z-index: -1; opacity: .25;
        background-image: radial-gradient(rgba(255,255,255,.5) .7px, transparent .7px);
        background-size: 19px 19px;
        mask-image: linear-gradient(110deg, transparent 15%, black 100%);
    }
    .hero-copy { position: relative; z-index: 2; max-width: 620px; }
    .hero-kicker {
        display: inline-flex; align-items: center; gap: 9px;
        padding: 7px 12px; border-radius: 999px;
        border: 1px solid rgba(37,244,238,.32);
        background: rgba(37,244,238,.08); color: #A8FFFA;
        font-size: .72rem; font-weight: 800; letter-spacing: .16em;
    }
    .hero-kicker::before {
        content: ""; width: 7px; height: 7px; border-radius: 50%;
        background: #7CFFD8; box-shadow: 0 0 13px #7CFFD8;
    }
    .hero-title {
        margin: 18px 0 11px; max-width: 620px;
        color: #F7F8FF; font-size: clamp(2.15rem, 4.8vw, 4.1rem);
        line-height: .99; letter-spacing: -.055em; font-weight: 900;
    }
    .hero-title span {
        color: transparent !important;
        background: linear-gradient(95deg, #FF648C 0%, #FFCB69 43%, #5CF5E9 100%);
        -webkit-background-clip: text; background-clip: text;
    }
    .hero-description { max-width: 530px; color: #C1CADD !important; font-size: 1rem; line-height: 1.65; }
    .hero-art { position: relative; min-height: 205px; display: grid; place-items: center; perspective: 900px; }
    .hero-orbit {
        position: absolute; width: 285px; height: 142px; left: 50%; top: 53%;
        border: 1px solid rgba(123,240,255,.42); border-radius: 50%;
        transform: translate(-50%,-50%) rotate(-27deg) rotateX(62deg);
        box-shadow: 0 0 26px rgba(37,244,238,.1), inset 0 0 18px rgba(37,244,238,.08);
    }
    .tiktok-emblem {
        position: relative; z-index: 2; display: grid; place-items: center;
        width: 178px; height: 178px; border-radius: 42px;
        background: linear-gradient(145deg, rgba(38,45,64,.96), rgba(14,20,33,.98));
        border: 1px solid rgba(255,255,255,.22);
        box-shadow: 0 26px 48px rgba(0,0,0,.42), inset 0 1px rgba(255,255,255,.22),
                    inset 0 -12px 24px rgba(0,0,0,.18);
        transform: perspective(500px) rotateY(-12deg) rotateX(8deg);
        animation: emblemFloat 5s ease-in-out infinite;
    }
    .tiktok-emblem::before {
        content: ""; position: absolute; inset: 9px; border-radius: 35px;
        background: radial-gradient(circle at 25% 20%, rgba(255,255,255,.13), transparent 45%);
        border: 1px solid rgba(255,255,255,.07);
    }
    .tiktok-emblem svg { position: relative; z-index: 1; width: 112px; height: 112px; overflow: visible; filter: drop-shadow(0 9px 12px rgba(0,0,0,.32)); }
    .brand-hero.has-data { min-height: 180px; padding-top: 20px; padding-bottom: 20px; }
    .brand-hero.has-data .hero-art { min-height: 145px; }
    .brand-hero.has-data .tiktok-emblem { width: 128px; height: 128px; }
    .brand-hero.has-data .tiktok-emblem svg { width: 80px; height: 80px; }
    .pace-progress {
        display: flex; align-items: center; gap: 0; margin: 10px 0 12px;
        padding: 13px 18px; border: 1px solid rgba(175,190,220,.13);
        border-radius: 13px; background: rgba(16,20,30,.74);
    }
    .pace-stage { display: flex; align-items: center; gap: 8px; color: #8791A4; white-space: nowrap; }
    .pace-stage span:last-child { font-size: .69rem; font-weight: 700; letter-spacing: .08em; }
    .pace-dot { width: 7px; height: 7px; flex: 0 0 7px; border-radius: 50%; background: #475064; }
    .pace-stage.active { color: #F4F6FA; }
    .pace-stage.active .pace-dot { background: #FE2C55; box-shadow: 0 0 10px rgba(254,44,85,.55); }
    .pace-stage.done { color: #77DBCB; }
    .pace-stage.done .pace-dot { background: #25BDAE; }
    .pace-connector { height: 1px; flex: 1; min-width: 16px; margin: 0 12px; background: rgba(145,158,180,.22); }
    .empty-state {
        max-width: 650px; margin: 24px auto 44px; padding: 25px 28px;
        border: 1px solid rgba(175,190,220,.14); border-radius: 17px;
        background: linear-gradient(140deg, rgba(21,26,39,.92), rgba(14,18,28,.9));
        box-shadow: 0 15px 34px rgba(0,0,0,.2);
    }
    .empty-state h2 { margin: 0 0 7px; font-size: 1.12rem; color: #F4F6FA !important; }
    .empty-state p { margin: 0; color: #A9B4C7 !important; font-size: .91rem; line-height: 1.55; }
    .empty-state .requirements { margin-top: 12px; font-size: .77rem; color: #8791A4 !important; }
    @keyframes emblemFloat { 0%,100% { margin-top: 0; } 50% { margin-top: -8px; } }
    @media (max-width: 780px) {
        .brand-hero { grid-template-columns: 1fr; padding: 25px; }
        .hero-art { min-height: 165px; }
        .tiktok-emblem { width: 150px; height: 150px; }
        .tiktok-emblem svg { width: 94px; height: 94px; }
        .hero-orbit { width: 220px; }
        .pace-progress { padding: 12px 10px; }
        .pace-connector { min-width: 8px; margin: 0 6px; }
        .pace-stage { gap: 5px; }
        .pace-stage span:last-child { font-size: .58rem; letter-spacing: .025em; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Product hero: compact TikTok identity and one clear product message.
_hero_class = "brand-hero has-data" if st.session_state.get("df_raw") is not None else "brand-hero"
st.markdown(
    f"""
    <section class="{_hero_class}" aria-label="TikTok Analytics Platform">
      <div class="hero-copy">
        <div class="hero-kicker">TIKTOK ANALYTICS · PACE</div>
        <h1 class="hero-title">De datos a <span>decisiones.</span></h1>
        <p class="hero-description">Analiza contenido, entrena modelos y convierte señales en decisiones claras.</p>
      </div>
      <div class="hero-art" role="img" aria-label="Logo de TikTok con relieve y los colores de la plataforma">
        <div class="hero-orbit"></div>
        <div class="tiktok-emblem">
          <svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
            <path d="M27.8 4v25.1a8.2 8.2 0 1 1-7.3-8.1v7a2.9 2.9 0 1 0 2.6 2.9V4h4.7Zm0 0c.6 5.2 3.8 8.1 9.2 8.5v6.1c-3.6-.1-6.7-1.2-9.2-3.1" transform="translate(-1 1)" stroke="#25F4EE" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M27.8 4v25.1a8.2 8.2 0 1 1-7.3-8.1v7a2.9 2.9 0 1 0 2.6 2.9V4h4.7Zm0 0c.6 5.2 3.8 8.1 9.2 8.5v6.1c-3.6-.1-6.7-1.2-9.2-3.1" transform="translate(1 -1)" stroke="#FE2C55" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M27.8 4v25.1a8.2 8.2 0 1 1-7.3-8.1v7a2.9 2.9 0 1 0 2.6 2.9V4h4.7Zm0 0c.6 5.2 3.8 8.1 9.2 8.5v6.1c-3.6-.1-6.7-1.2-9.2-3.1" stroke="white" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)


for key in [
    "df_raw", "df_clean", "df_eng",
    "X_train", "X_val", "X_test",
    "y_train", "y_val", "y_test",
    "rf_cv", "xgb_cv",
    "rf_model", "xgb_model",
    "champion_name", "champion_model",
    "val_results", "cv_scores",
    "test_metrics",
    "feature_cols",
    "demo_mode",
    "training_config",
    "data_signature",
    "gamification_eda_reviewed",
    "report_downloaded",
    "training_runs",
    "game_goal_metric",
    "game_goal_target",
]:
    if key not in st.session_state:
        st.session_state[key] = None

if st.session_state["gamification_eda_reviewed"] is None:
    st.session_state["gamification_eda_reviewed"] = False
if st.session_state["report_downloaded"] is None:
    st.session_state["report_downloaded"] = False
if st.session_state["training_runs"] is None:
    st.session_state["training_runs"] = []
if st.session_state["game_goal_metric"] is None:
    st.session_state["game_goal_metric"] = "recall"
if st.session_state["game_goal_target"] is None:
    st.session_state["game_goal_target"] = 0.80


def _reset_training_results() -> None:
    for key in (
        "df_clean", "df_eng", "X_train", "X_val", "X_test",
        "y_train", "y_val", "y_test", "rf_cv", "xgb_cv",
        "rf_model", "xgb_model", "champion_name", "champion_model",
        "val_results", "cv_scores", "test_metrics", "feature_cols",
        "training_config",
    ):
        st.session_state[key] = None
    st.session_state["gamification_eda_reviewed"] = False
    st.session_state["report_downloaded"] = False
    st.session_state["training_runs"] = []


def _mark_report_downloaded() -> None:
    st.session_state["report_downloaded"] = True


# ─────────────────────────────────────────────────────────────────────────────
# Cached loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_csv(raw_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw_bytes))


@st.cache_data(show_spinner=False)
def _make_demo_dataset(rows: int = 700, seed: int = 42) -> pd.DataFrame:
    """Create a repeatable TikTok-style dataset for safe UI demonstrations."""
    rng = np.random.default_rng(seed)
    is_claim = rng.random(rows) < 0.5
    labels = np.where(is_claim, "claim", "opinion")

    views = np.where(
        is_claim,
        rng.lognormal(mean=11.15, sigma=0.62, size=rows),
        rng.lognormal(mean=9.75, sigma=0.72, size=rows),
    ).astype(int)
    like_rate = rng.uniform(0.035, 0.16, size=rows)
    share_rate = rng.uniform(0.008, 0.065, size=rows)
    comment_rate = rng.uniform(0.002, 0.028, size=rows)
    duration = np.clip(
        rng.normal(np.where(is_claim, 27, 34), 9, size=rows), 5, 90
    ).astype(int)
    verified = np.where(
        rng.random(rows) < np.where(is_claim, 0.38, 0.24), "verified", "not verified"
    )
    ban_status = rng.choice(
        ["active", "under review", "banned"], size=rows, p=[0.69, 0.22, 0.09]
    )

    claim_text = [
        "Research confirms this result with evidence",
        "Studies show a measurable effect in the data",
        "New findings support this scientific claim",
    ]
    opinion_text = [
        "In my opinion this trend is interesting",
        "Personally I feel this content is useful",
        "I think this is a matter of perspective",
    ]
    transcripts = [
        rng.choice(claim_text if claim else opinion_text)
        + " "
        + "short video analysis " * int(rng.integers(0, 4))
        for claim in is_claim
    ]

    data = pd.DataFrame({
        "claim_status": labels,
        "video_id": [f"demo-{index:06d}" for index in range(rows)],
        "video_duration_sec": duration,
        "video_view_count": views,
        "video_like_count": (views * like_rate).astype(int),
        "video_share_count": (views * share_rate).astype(int),
        "video_comment_count": (views * comment_rate).astype(int),
        "verified_status": verified,
        "author_ban_status": ban_status,
        "video_transcription_text": transcripts,
    })
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Plotly shared layout
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="#1A1A2E",
    plot_bgcolor="#1A1A2E",
    font=dict(color="#FFFFFF"),
    colorway=["#FE2C55", "#25F4EE", "#FF6B6B", "#4ECDC4"],
    xaxis=dict(gridcolor="#2A2A3E", zerolinecolor="#2A2A3E"),
    yaxis=dict(gridcolor="#2A2A3E", zerolinecolor="#2A2A3E"),
)


def apply_plotly_layout(fig):
    """Apply global TikTok Plotly layout to any figure."""
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    # Small TikTok logo + title
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; padding:8px 0 4px 0;">
            <svg width="40" height="40" viewBox="0 0 48 48" fill="none">
                <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89
                         2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73
                         0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                      fill="#25F4EE" transform="translate(2,2)"/>
                <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89
                         2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73
                         0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                      fill="#FE2C55" transform="translate(-1,-1)"/>
                <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89
                         2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73
                         0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                      fill="#FFFFFF" transform="translate(0.5,0.5)"/>
            </svg>
            <span style="font-weight:800; font-size:1rem;">Analytics</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    st.markdown("**Datos**")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], label_visibility="collapsed")

    if st.button("Cargar demo ficticia", use_container_width=True, disabled=uploaded is not None):
        demo_signature = "demo-tiktok-700-v1"
        if st.session_state.get("data_signature") != demo_signature:
            _reset_training_results()
        st.session_state["df_raw"] = _make_demo_dataset()
        st.session_state["demo_mode"] = True
        st.session_state["data_signature"] = demo_signature
        st.rerun()

    if uploaded is not None or st.session_state["df_raw"] is not None:
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            file_signature = hashlib.sha256(raw_bytes).hexdigest()
            if st.session_state.get("data_signature") != file_signature:
                _reset_training_results()
            st.session_state["data_signature"] = file_signature
            st.session_state["demo_mode"] = False
            df_raw = _load_csv(raw_bytes)
            st.session_state["df_raw"] = df_raw
        else:
            df_raw = st.session_state["df_raw"]

        data_source_label = "Demo ficticia" if st.session_state.get("demo_mode") else "Datos cargados"
        st.markdown(
            f"""<div style="background:#1A1A2E; border:1px solid #2A2A3E; border-radius:10px;
                            padding:8px 12px; margin:8px 0; font-size:0.82rem;">
                    <span class="status-dot-active" style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#00C851;"></span>
                    <strong style="color:#FFFFFF;"> {data_source_label}</strong>
                    <span style="color:#8A8A8A;"> — {df_raw.shape[0]:,} filas × {df_raw.shape[1]} columnas</span>
                </div>""",
            unsafe_allow_html=True,
        )

        all_cols = df_raw.columns.tolist()

        st.markdown("**Objetivo y variables**")
        target_col = st.selectbox(
            "Columna objetivo",
            options=all_cols,
            index=0,
            help="Binary column to predict (e.g. claim_status)",
        )

        text_col_options = ["(none)"] + all_cols
        text_col_sel = st.selectbox(
            "Columna de texto (opcional)",
            options=text_col_options,
            index=0,
            help="Se calculará la longitud del texto y se quitará la columna original.",
        )
        text_col = None if text_col_sel == "(none)" else text_col_sel

        st.markdown("**División de datos**")
        train_pct = st.slider("Entrenamiento %", 50, 80, 60, 5)
        val_pct   = st.slider("Validación %", 10, 30, 20, 5)
        test_pct  = 100 - train_pct - val_pct
        if test_pct <= 0:
            st.error("Entrenamiento + validación debe ser menor que 100 %")
            test_pct = 10
        st.info(f"Prueba (automático): **{test_pct}%**")

        st.markdown("**Ajustes**")
        seed = st.number_input("Semilla aleatoria", value=42, step=1, min_value=0)

    else:
        # Status badge — awaiting upload
        st.markdown(
            """<div style="background:#1A1A2E; border:1px solid #2A2A3E; border-radius:10px;
                           padding:8px 12px; margin:8px 0; font-size:0.82rem;">
                   <span style="color:#FE2C55;">●</span>
                    <strong style="color:#FFFFFF;"> Sin datos</strong>
               </div>""",
            unsafe_allow_html=True,
        )
        target_col = None
        text_col = None
        train_pct, val_pct, test_pct, seed = 60, 20, 20, 42

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="color:#8A8A8A; font-size:0.72rem; text-align:center;">TikTok Analytics v2.0</div>',
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Compact text-only PACE progress; the sidebar remains the single upload/configuration area.
def _stepper_html() -> str:
    has_file = st.session_state["df_raw"] is not None
    has_trained = st.session_state["rf_cv"] is not None
    has_champion = st.session_state["champion_model"] is not None
    current = 4 if has_champion else 3 if has_trained else 1 if has_file else 0
    labels = ["PLAN", "ANALIZAR", "CONSTRUIR", "EJECUTAR"]
    parts = []
    for index, label in enumerate(labels):
        state = "done" if index < current else "active" if index == current else ""
        parts.append(f"<div class='pace-stage {state}'><span class='pace-dot'></span><span>{label}</span></div>")
        if index < len(labels) - 1:
            parts.append("<div class='pace-connector'></div>")
    return "<div class='pace-progress' aria-label='Progreso PACE'>" + "".join(parts) + "</div>"


st.markdown(_stepper_html(), unsafe_allow_html=True)

# Main area — tabs or landing
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state["df_raw"] is None:
    st.markdown(
        """
        <section class="empty-state">
          <h2>Comienza con tus datos</h2>
          <p>Sube un CSV o carga la demo ficticia desde el panel lateral para recorrer el análisis.</p>
          <p class="requirements">Los datos reales requieren al menos 50 filas y una columna objetivo con dos clases.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
else:
    # ── TABS ──────────────────────────────────────────────────────────────────
    if st.session_state.get("demo_mode"):
        st.info(
            "Modo demostración: estos datos son sintéticos y solo sirven para recorrer el análisis. "
            "No representan resultados reales de TikTok."
        )

    _game_metrics = st.session_state.get("test_metrics") or {}
    _goal_metric = st.session_state["game_goal_metric"]
    _goal_value = _game_metrics.get(_goal_metric)
    _goal_reached = (
        _goal_value is not None
        and float(_goal_value) >= float(st.session_state["game_goal_target"])
    )
    _missions = gm.build_missions(
        has_dataset=st.session_state["df_raw"] is not None,
        reviewed_eda=st.session_state["gamification_eda_reviewed"],
        has_trained=st.session_state["champion_model"] is not None,
        compared_runs=len(st.session_state["training_runs"]) >= 2,
        reached_goal=_goal_reached,
        downloaded_report=st.session_state["report_downloaded"],
    )
    _mission_summary = gm.mission_progress(_missions)
    with st.expander(
        f"Misiones y progreso · {_mission_summary['points']}/100 puntos",
        expanded=False,
    ):
        st.progress(
            _mission_summary["points"] / 100,
            text=f"Progreso de la sesión · {_mission_summary['points']} de 100 puntos",
        )
        _game_cols = st.columns(3)
        _game_cols[0].metric("Puntos", f"{_mission_summary['points']}/100")
        _game_cols[1].metric("Insignias", len(_mission_summary["badges"]))
        _game_cols[2].metric("Racha PACE", f"{_mission_summary['streak']}/5 hitos")
        st.caption(
            "La racha cuenta los hitos PACE consecutivos desde el inicio del flujo. "
            "El progreso y las insignias viven solo en esta sesión."
        )

        _mission_cols = st.columns(2)
        for _index, _mission in enumerate(_missions):
            _status = "Completada" if _mission["complete"] else "Pendiente"
            _mission_cols[_index % 2].write(
                f"**{_status}** · {_mission['title']} · {_mission['points']} pts"
            )

        if _mission_summary["badges"]:
            st.caption("Insignias obtenidas: " + " · ".join(_mission_summary["badges"]))

        st.markdown("**Meta personal de rendimiento**")
        _goal_labels = {
            "recall": "Recall",
            "f1": "F1",
            "precision": "Precisión",
            "accuracy": "Exactitud",
        }
        _goal_pick, _goal_threshold = st.columns([2, 1])
        with _goal_pick:
            st.selectbox(
                "Métrica objetivo",
                options=list(_goal_labels),
                format_func=lambda value: _goal_labels[value],
                key="game_goal_metric",
            )
        with _goal_threshold:
            st.slider(
                "Meta (0–1)",
                min_value=0.50,
                max_value=1.00,
                step=0.05,
                key="game_goal_target",
            )
        if _goal_value is None:
            st.caption("Entrena un modelo para ver tu avance hacia la meta.")
        else:
            _goal_fraction = min(
                1.0, float(_goal_value) / max(0.01, float(st.session_state["game_goal_target"]))
            )
            st.progress(
                _goal_fraction,
                text=(
                    f"{_goal_labels[_goal_metric]}: {_goal_value:.3f} / "
                    f"{st.session_state['game_goal_target']:.2f}"
                ),
            )
            if _goal_reached:
                st.success("Meta alcanzada en el conjunto de prueba.")
            else:
                st.caption("La meta se evalúa con la métrica del conjunto de prueba.")

        st.markdown("**Comparación de experimentos**")
        _runs = st.session_state["training_runs"]
        if len(_runs) < 2:
            st.caption("Completa dos entrenamientos para comparar sus métricas y configuraciones.")
        else:
            _previous_run, _latest_run = _runs[-2], _runs[-1]
            _metric_keys = ["recall", "f1", "precision", "accuracy"]
            _run_frame = pd.DataFrame(
                [
                    {"Métrica": key.capitalize(), "Valor": _previous_run["metrics"][key], "Ejecución": "Anterior"}
                    for key in _metric_keys
                ]
                + [
                    {"Métrica": key.capitalize(), "Valor": _latest_run["metrics"][key], "Ejecución": "Actual"}
                    for key in _metric_keys
                ]
            )
            _run_fig = px.bar(
                _run_frame,
                x="Métrica",
                y="Valor",
                color="Ejecución",
                barmode="group",
                range_y=[0, 1],
                color_discrete_map={"Anterior": "#25F4EE", "Actual": "#FE2C55"},
            )
            apply_plotly_layout(_run_fig)
            _run_fig.update_layout(
                height=300,
                margin=dict(l=8, r=8, t=12, b=8),
                legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
            )
            st.plotly_chart(_run_fig, use_container_width=True)
            st.caption(
                f"Ejecución anterior: {_previous_run['timestamp']} · {_previous_run['champion']}. "
                f"Actual: {_latest_run['timestamp']} · {_latest_run['champion']}. "
                f"¿Cambió la configuración?: {'Sí' if _previous_run['config'] != _latest_run['config'] else 'No'}."
            )

    tab_eda, tab_feat, tab_train, tab_eval, tab_export, tab_predict = st.tabs(
        ["Explorar", "Preparar", "Entrenar", "Evaluación", "Exportar", "Predecir"]
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — EDA
    # ─────────────────────────────────────────────────────────────────────────
    with tab_eda:
        df = st.session_state["df_raw"]

        # ── KPI cards ────────────────────────────────────────────────────────
        missing_pct = round(df.isna().mean().mean() * 100, 1)
        n_classes = df[target_col].dropna().nunique() if target_col and target_col in df.columns else 0

        if target_col and target_col in df.columns:
            vc = df[target_col].astype(str).value_counts()
            balance_ratio = round(vc.min() / vc.max() * 100, 1) if len(vc) >= 2 else 0.0
            balance_is_num = len(vc) >= 2
        else:
            balance_ratio = 0.0
            balance_is_num = False

        total_records = df.shape[0]

        _kpi_html = f"""
<div style='display:grid; grid-template-columns: repeat(4,1fr); gap:16px; margin-bottom:24px;'>
  <div class='metric-card' style='background:#1A1A2E;border:1px solid #2A2A3E;border-radius:16px;padding:20px;text-align:center;'>
    <div style='font-size:0.85rem;color:#8A8A8A;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;' title='Total rows after removing missing values'>📊 Total Records</div>
    <div id='cnt0' style='font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#FE2C55,#25F4EE);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>0</div>
  </div>
  <div class='metric-card' style='background:#1A1A2E;border:1px solid #2A2A3E;border-radius:16px;padding:20px;text-align:center;'>
    <div style='font-size:0.85rem;color:#8A8A8A;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;' title='Number of unique values in the target column'>🎯 Target Classes</div>
    <div id='cnt1' style='font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#FE2C55,#25F4EE);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>0</div>
  </div>
  <div class='metric-card' style='background:#1A1A2E;border:1px solid #2A2A3E;border-radius:16px;padding:20px;text-align:center;'>
    <div style='font-size:0.85rem;color:#8A8A8A;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;' title='Percentage of cells with null/NaN before cleaning'>❓ Missing %</div>
    <div id='cnt2' style='font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#FE2C55,#25F4EE);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>0%</div>
  </div>
  <div class='metric-card' style='background:#1A1A2E;border:1px solid #2A2A3E;border-radius:16px;padding:20px;text-align:center;'>
    <div style='font-size:0.85rem;color:#8A8A8A;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;' title='Percentage of the majority class — values near 50% are ideal'>⚖️ Class Balance</div>
    <div id='cnt3' style='font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#FE2C55,#25F4EE);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>{'0%' if balance_is_num else '—'}</div>
  </div>
</div>
<script>
function animateCount(id, target, decimals, suffix) {{
  if (target === null) return;
  var el = document.getElementById(id);
  var duration = 1200;
  var start = performance.now();
  function update(now) {{
    var t = Math.min((now - start) / duration, 1);
    var ease = 1 - Math.pow(1 - t, 4);
    var val = (target * ease).toFixed(decimals);
    el.textContent = val + suffix;
    if (t < 1) requestAnimationFrame(update);
  }}
  requestAnimationFrame(update);
}}
animateCount('cnt0', {total_records}, 0, '');
animateCount('cnt1', {n_classes}, 0, '');
animateCount('cnt2', {missing_pct}, 1, '%');
{'animateCount(\'cnt3\', ' + str(balance_ratio) + ', 1, \'%\');' if balance_is_num else ''}
</script>
"""
        components.html(_kpi_html, height=140)

        _quality = gm.assess_data_quality(df, target_col)
        st.markdown("### Calidad del conjunto")
        _quality_cols = st.columns(4)
        _quality_cols[0].metric("Índice heurístico", f"{_quality['score']}/100")
        _quality_cols[1].metric("Celdas vacías", f"{_quality['missing_rate']:.1%}")
        _quality_cols[2].metric("Filas duplicadas", f"{_quality['duplicate_rate']:.1%}")
        _quality_cols[3].metric(
            "Clase minoritaria",
            f"{_quality['minority_share']:.1%}" if _quality["is_binary"] else "N/D",
        )
        st.progress(_quality["score"] / 100, text="Indicador orientativo; no mide el rendimiento del modelo.")
        with st.expander("Ver cálculo y recomendaciones", expanded=False):
            st.caption(
                "Parte de 100 y resta hasta 40 puntos por vacíos, 20 por duplicados y "
                "40 por desequilibrio. El cálculo es una señal inicial, no sustituye la revisión del dataset."
            )
            st.write(
                f"Descuentos: vacíos −{_quality['penalties']['missing']:.1f}, "
                f"duplicados −{_quality['penalties']['duplicates']:.1f}, "
                f"desequilibrio −{_quality['penalties']['imbalance']:.1f} puntos."
            )
            for _recommendation in _quality["recommendations"]:
                st.write(f"• {_recommendation}")
        st.checkbox(
            "Ya revisé calidad, valores faltantes y distribución de clases",
            key="gamification_eda_reviewed",
        )

        st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

        # ── Column types expander ─────────────────────────────────────────────
        with st.expander("📋 Column Types", expanded=False):
            dtype_df = pd.DataFrame({
                "Column": df.dtypes.index,
                "Type": df.dtypes.astype(str).values,
                "Non-null": df.notna().sum().values,
                "Unique": df.nunique().values,
            })
            st.dataframe(dtype_df, use_container_width=True)

        # ── Missing values chart ──────────────────────────────────────────────
        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
        st.subheader("Missing Values")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.success("✅ No missing values found.")
        else:
            fig_mv = px.bar(
                x=missing.index,
                y=missing.values,
                labels={"x": "Column", "y": "Missing count"},
                title="Missing Values per Column",
                color=missing.values,
                color_continuous_scale=["#1A1A2E", "#FE2C55"],
            )
            apply_plotly_layout(fig_mv)
            fig_mv.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_mv, use_container_width=True)

        # ── Class balance ─────────────────────────────────────────────────────
        if target_col and target_col in df.columns:
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader("Class Balance")
            vc = df[target_col].astype(str).value_counts()
            fig_pie = px.pie(
                values=vc.values,
                names=vc.index,
                title=f"Class distribution — {target_col}",
                color_discrete_sequence=["#FE2C55", "#25F4EE"],
            )
            apply_plotly_layout(fig_pie)
            fig_pie.update_traces(textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

            if n_classes != 2:
                st.error(
                    f"⚠️ Target column `{target_col}` has {n_classes} unique values. "
                    "The pipeline requires exactly 2 classes."
                )

        # ── Descriptive stats ─────────────────────────────────────────────────
        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        # ── Correlation heatmap (interactive go.Heatmap with hover) ──────────
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] >= 2:
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader("Correlation Heatmap")
            corr = num_df.corr().round(3)
            fig_corr = go.Figure(go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale=[[0, '#25F4EE'], [0.5, '#1A1A2E'], [1, '#FE2C55']],
                text=corr.values.round(2),
                texttemplate='%{text}',
                hovertemplate='%{x} vs %{y}: %{z}<extra></extra>',
                showscale=True,
                zmin=-1, zmax=1,
            ))
            fig_corr.update_layout(**PLOTLY_LAYOUT, title='Feature Correlation Matrix')
            st.plotly_chart(fig_corr, use_container_width=True)

            # ── 2D Scatter — class separation ─────────────────────────────────
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader("Class Separation Scatter")
            top2 = df.select_dtypes(include='number').var().nlargest(2).index.tolist()
            if len(top2) >= 2 and target_col and target_col in df.columns:
                _classes_sorted = sorted(df[target_col].astype(str).dropna().unique())
                _class0 = _classes_sorted[0] if len(_classes_sorted) > 0 else None
                _class1 = _classes_sorted[1] if len(_classes_sorted) > 1 else None
                _cmap = {}
                if _class0 is not None:
                    _cmap[_class0] = '#25F4EE'
                if _class1 is not None:
                    _cmap[_class1] = '#FE2C55'
                _plot_df = df[[top2[0], top2[1], target_col]].copy()
                _plot_df[target_col] = _plot_df[target_col].astype(str)
                fig_scatter = px.scatter(
                    _plot_df, x=top2[0], y=top2[1],
                    color=target_col,
                    color_discrete_map=_cmap,
                    opacity=0.6,
                    title=f'Class Separation: {top2[0]} vs {top2[1]}',
                    labels={top2[0]: top2[0], top2[1]: top2[1]},
                )
                fig_scatter.update_traces(marker=dict(size=5))
                fig_scatter.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_scatter, use_container_width=True)

            # ── Interactive 3D feature space (bounded sample for browser performance) ──
            _three_d_features = num_df.drop(
                columns=[target_col] if target_col in num_df.columns else [],
                errors="ignore",
            )
            if _three_d_features.shape[1] >= 3:
                with st.expander("🌐 Explore the feature space in 3D", expanded=False):
                    st.caption(
                        "Rotate, zoom and inspect observations across three numeric features. "
                        "Large datasets are sampled to keep the chart responsive."
                    )
                    _default_axes = _three_d_features.var().nlargest(3).index.tolist()
                    _axis_cols = st.columns(3)
                    _axis_x = _axis_cols[0].selectbox(
                        "X axis", _three_d_features.columns, index=list(_three_d_features.columns).index(_default_axes[0]), key="eda_3d_x"
                    )
                    _axis_y = _axis_cols[1].selectbox(
                        "Y axis", _three_d_features.columns, index=list(_three_d_features.columns).index(_default_axes[1]), key="eda_3d_y"
                    )
                    _axis_z = _axis_cols[2].selectbox(
                        "Z axis", _three_d_features.columns, index=list(_three_d_features.columns).index(_default_axes[2]), key="eda_3d_z"
                    )
                    _plot_columns = [_axis_x, _axis_y, _axis_z]
                    if target_col in df.columns:
                        _plot_columns.append(target_col)
                    _space_df = df[_plot_columns].dropna().copy()
                    if len(_space_df) > 1200:
                        _space_df = _space_df.sample(n=1200, random_state=42)
                    if target_col in _space_df.columns:
                        _space_df[target_col] = _space_df[target_col].astype(str)
                        _class_labels = sorted(_space_df[target_col].unique())
                        _space_colors = {
                            label: color for label, color in zip(
                                _class_labels, ["#25F4EE", "#FE2C55", "#B794F6", "#F6C85F"]
                            )
                        }
                        fig_3d = px.scatter_3d(
                            _space_df, x=_axis_x, y=_axis_y, z=_axis_z,
                            color=target_col, color_discrete_map=_space_colors,
                            opacity=0.78, hover_data=[target_col],
                        )
                    else:
                        fig_3d = px.scatter_3d(_space_df, x=_axis_x, y=_axis_y, z=_axis_z, opacity=0.78)
                    fig_3d.update_traces(marker=dict(size=3, line=dict(width=0)))
                    fig_3d.update_layout(
                        **PLOTLY_LAYOUT,
                        height=560,
                        margin=dict(l=0, r=0, t=28, b=0),
                        scene=dict(
                            bgcolor="rgba(10, 14, 23, .65)",
                            xaxis=dict(title=_axis_x, backgroundcolor="rgba(17,22,33,.5)", gridcolor="rgba(169,180,199,.16)", color="#D8E1EF"),
                            yaxis=dict(title=_axis_y, backgroundcolor="rgba(17,22,33,.5)", gridcolor="rgba(169,180,199,.16)", color="#D8E1EF"),
                            zaxis=dict(title=_axis_z, backgroundcolor="rgba(17,22,33,.5)", gridcolor="rgba(169,180,199,.16)", color="#D8E1EF"),
                            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
                        ),
                        legend_title_text=target_col if target_col in _space_df.columns else "",
                    )
                    st.plotly_chart(fig_3d, use_container_width=True, config={"scrollZoom": False})

            # ── Animated histograms (marginal box) ────────────────────────────
            if target_col and target_col in df.columns:
                _classes_sorted2 = sorted(df[target_col].astype(str).dropna().unique())
                _c0 = _classes_sorted2[0] if len(_classes_sorted2) > 0 else None
                _c1 = _classes_sorted2[1] if len(_classes_sorted2) > 1 else None
                _cmap2 = {}
                if _c0 is not None:
                    _cmap2[_c0] = '#25F4EE'
                if _c1 is not None:
                    _cmap2[_c1] = '#FE2C55'
                with st.expander('📊 Feature Distributions by Class'):
                    _num_cols = df.select_dtypes(include='number').columns[:4]
                    _hist_df = df[list(_num_cols) + [target_col]].copy()
                    _hist_df[target_col] = _hist_df[target_col].astype(str)
                    for _col in _num_cols:
                        fig_hist = px.histogram(
                            _hist_df, x=_col, color=target_col,
                            barmode='overlay',
                            marginal='box',
                            opacity=0.75,
                            color_discrete_map=_cmap2,
                            title=f'Distribution of {_col}',
                            nbins=40,
                        )
                        fig_hist.update_layout(**PLOTLY_LAYOUT)
                        st.plotly_chart(fig_hist, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 — Feature Engineering
    # ─────────────────────────────────────────────────────────────────────────
    with tab_feat:
        df = st.session_state["df_raw"]
        st.subheader("🔧 Feature Engineering Preview")

        if target_col not in df.columns:
            st.error(f"Target column `{target_col}` not found in the dataset.")
        else:
            try:
                df_clean = mp.load_and_clean(df, target_col, text_col)
                df_eng   = mp.engineer_features(df_clean, text_col)
                st.session_state["df_clean"] = df_clean
                st.session_state["df_eng"]   = df_eng

                if text_col and "text_length" in df_eng.columns:
                    st.subheader(f"text_length distribution by class ({target_col})")
                    orig_classes = sorted(df[target_col].astype(str).dropna().unique())
                    label_map = {i: c for i, c in enumerate(orig_classes)}
                    plot_df = df_eng[["text_length", target_col]].copy()
                    plot_df[target_col] = (
                        plot_df[target_col].map(label_map).fillna(plot_df[target_col].astype(str))
                    )
                    fig_tl = px.histogram(
                        plot_df,
                        x="text_length",
                        color=target_col,
                        barmode="overlay",
                        nbins=40,
                        opacity=0.65,
                        title="text_length by class",
                        color_discrete_sequence=["#FE2C55", "#25F4EE"],
                    )
                    apply_plotly_layout(fig_tl)
                    st.plotly_chart(fig_tl, use_container_width=True)

                st.subheader("Encoding Summary")
                orig_obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
                for c in [target_col, text_col]:
                    if c in orig_obj_cols:
                        orig_obj_cols.remove(c)

                new_dummy_cols = [
                    c for c in df_eng.columns
                    if any(c.startswith(f"{o}_") for o in orig_obj_cols)
                ]

                enc1, enc2 = st.columns(2)
                enc1.markdown(
                    f"""<div class="metric-card">
                            <div class="metric-label">Original categorical columns</div>
                            <div class="metric-value">{len(orig_obj_cols)}</div>
                        </div>""",
                    unsafe_allow_html=True,
                )
                enc2.markdown(
                    f"""<div class="metric-card">
                            <div class="metric-label">Dummy columns created</div>
                            <div class="metric-value">{len(new_dummy_cols)}</div>
                        </div>""",
                    unsafe_allow_html=True,
                )

                with st.expander("View engineered feature columns", expanded=False):
                    feat_cols = [c for c in df_eng.columns if c != target_col]
                    st.write(feat_cols)
                    st.caption(f"Total features: {len(feat_cols)}")

                with st.expander("Sample engineered data (first 5 rows)", expanded=False):
                    st.dataframe(df_eng.head(), use_container_width=True)

            except Exception as e:
                st.error(f"Feature engineering error: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 — Model Training
    # ─────────────────────────────────────────────────────────────────────────
    with tab_train:
        st.subheader("Entrenamiento de modelos")
        st.markdown(
            "Compara **Random Forest** y **XGBoost** con validación cruzada. "
            "El recall es la métrica principal y F1 se usa como desempate."
        )

        with st.expander("Panel de hiperparámetros", expanded=True):
            rf_panel, xgb_panel = st.columns(2)
            with rf_panel:
                with st.container(border=True):
                    st.markdown("#### Random Forest")
                    rf_estimators = st.multiselect(
                        "Cantidad de árboles", [50, 100, 200], default=[100, 200], key="rf_grid_estimators"
                    )
                    rf_depths_ui = st.multiselect(
                        "Profundidad", ["Sin límite", 5, 10], default=["Sin límite", 5, 10], key="rf_grid_depths"
                    )
                    rf_leaf_sizes = st.multiselect(
                        "Muestras mínimas por hoja", [1, 2, 4], default=[1, 2], key="rf_grid_leaf"
                    )
            with xgb_panel:
                with st.container(border=True):
                    st.markdown("#### XGBoost")
                    xgb_estimators = st.multiselect(
                        "Cantidad de árboles", [50, 100, 200], default=[100, 200], key="xgb_grid_estimators"
                    )
                    xgb_depths = st.multiselect(
                        "Profundidad máxima", [3, 5, 7], default=[3, 5], key="xgb_grid_depths"
                    )
                    xgb_rates = st.multiselect(
                        "Learning rate", [0.05, 0.1, 0.3], default=[0.1, 0.3], key="xgb_grid_rates"
                    )
            cv_folds = st.select_slider(
                "Pliegues de validación cruzada", options=[3, 5], value=5, key="cv_fold_count"
            )

        rf_grid = {
            "n_estimators": rf_estimators,
            "max_depth": [None if depth == "Sin límite" else depth for depth in rf_depths_ui],
            "min_samples_leaf": rf_leaf_sizes,
        }
        xgb_grid = {
            "n_estimators": xgb_estimators,
            "max_depth": xgb_depths,
            "learning_rate": xgb_rates,
        }
        grid_valid = all((rf_estimators, rf_depths_ui, rf_leaf_sizes, xgb_estimators, xgb_depths, xgb_rates))
        rf_combinations = len(rf_estimators) * len(rf_depths_ui) * len(rf_leaf_sizes)
        xgb_combinations = len(xgb_estimators) * len(xgb_depths) * len(xgb_rates)
        st.caption(
            f"Búsquedas: {rf_combinations} combinaciones RF + {xgb_combinations} XGBoost, "
            f"con {cv_folds} pliegues ({(rf_combinations + xgb_combinations) * cv_folds} ajustes CV estimados)."
        )

        df = st.session_state["df_raw"]
        ready = True

        if target_col not in df.columns:
            st.error(f"No se encontró la columna objetivo `{target_col}`.")
            ready = False
        elif df[target_col].dropna().nunique() != 2:
            st.error("La columna objetivo debe tener exactamente dos clases no vacías.")
            ready = False
        elif len(df) < 50:
            st.error("El dataset debe tener al menos 50 filas.")
            ready = False
        elif df[target_col].value_counts().min() < cv_folds:
            st.error(
                f"La clase objetivo más pequeña tiene menos de {cv_folds} filas. "
                "Elige menos pliegues o carga más datos etiquetados."
            )
            ready = False

        if ready:
            if not grid_valid:
                st.warning("Selecciona al menos un valor para cada hiperparámetro.")
            run_btn = st.button("Ejecutar entrenamiento", type="primary", disabled=not grid_valid)

            if run_btn:
                try:
                    st.session_state["training_config"] = {
                        "cv": cv_folds,
                        "random_forest": rf_grid,
                        "xgboost": xgb_grid,
                        "train_pct": train_pct,
                        "validation_pct": val_pct,
                        "test_pct": test_pct,
                        "seed": int(seed),
                        "target": target_col,
                        "text_column": text_col,
                    }
                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Preparing data…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("🔄 Cleaning and engineering features…"):
                        df_clean = mp.load_and_clean(df, target_col, text_col)
                        df_eng   = mp.engineer_features(df_clean, text_col)
                        y = df_eng[target_col]
                        X = df_eng.drop(columns=[target_col])
                        X = X.select_dtypes(include="number")
                        st.session_state["feature_cols"] = X.columns.tolist()

                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Splitting data…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("✂️ Splitting into train / validation / test sets…"):
                        val_frac  = val_pct  / 100
                        test_frac = test_pct / 100
                        X_train, X_val, X_test, y_train, y_val, y_test = mp.prepare_splits(
                            X, y, val_size=val_frac, test_size=test_frac, seed=int(seed)
                        )
                        st.session_state.update({
                            "X_train": X_train, "X_val": X_val, "X_test": X_test,
                            "y_train": y_train, "y_val": y_val, "y_test": y_test,
                        })

                    split_info = st.empty()
                    split_info.info(
                        f"Split sizes — Train: {len(X_train):,} | "
                        f"Val: {len(X_val):,} | Test: {len(X_test):,}"
                    )

                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Training Random Forest…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("🌲 Training Random Forest (GridSearchCV, 5-fold)…"):
                        model_n_jobs = 1 if st.session_state.get("demo_mode") else -1
                        rf_cv = mp.train_rf(
                            X_train, y_train, param_grid=rf_grid, cv=cv_folds, n_jobs=model_n_jobs
                        )
                        st.session_state["rf_cv"] = rf_cv
                        st.session_state["rf_model"] = rf_cv.best_estimator_

                    st.success(f"✅ RF best recall (CV): **{rf_cv.best_score_:.4f}**")

                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Training XGBoost…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("⚡ Training XGBoost (GridSearchCV, 5-fold)…"):
                        xgb_cv = mp.train_xgb(
                            X_train, y_train, param_grid=xgb_grid, cv=cv_folds, n_jobs=model_n_jobs
                        )
                        st.session_state["xgb_cv"] = xgb_cv
                        st.session_state["xgb_model"] = xgb_cv.best_estimator_

                    st.success(f"✅ XGB best recall (CV): **{xgb_cv.best_score_:.4f}**")

                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Selecting champion…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("🏆 Selecting champion…"):
                        champion_name, champion_model, val_results, cv_scores = mp.select_champion(
                            rf_cv, xgb_cv, X_val, y_val
                        )
                        st.session_state["champion_name"]  = champion_name
                        st.session_state["champion_model"] = champion_model
                        st.session_state["val_results"]    = val_results
                        st.session_state["cv_scores"]      = cv_scores

                    components.html("""
<div style='display:flex;flex-direction:column;align-items:center;padding:1rem 2rem;'>
  <svg width='48' height='48' viewBox='0 0 24 24' style='animation:spin 1s linear infinite;'>
    <style>@keyframes spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}</style>
    <path d='M19.59 6.69a4.83 4.83 0 01-3.77-4.25V2h-3.45v13.67a2.89 2.89 0 01-2.88 2.5 2.89 2.89 0 01-2.89-2.89 2.89 2.89 0 012.89-2.89c.28 0 .54.04.79.1V9.01a6.3 6.3 0 00-.79-.05 6.34 6.34 0 00-6.34 6.34 6.34 6.34 0 006.34 6.34 6.34 6.34 0 006.33-6.34V8.69a8.19 8.19 0 004.79 1.52V6.76a4.85 4.85 0 01-1.02-.07z' fill='#FE2C55'/>
  </svg>
  <p style='color:#FE2C55;font-weight:700;margin-top:0.5rem;font-size:1rem;'>Evaluating on test set…</p>
  <p style='color:#8A8A8A;font-size:0.8rem;margin-top:0;'>This may take a minute...</p>
</div>
""", height=130)
                    with st.spinner("📊 Evaluating champion on test set…"):
                        test_metrics = mp.evaluate_on_test(champion_model, X_test, y_test)
                        st.session_state["test_metrics"] = test_metrics
                    _run_record = {
                        "timestamp": pd.Timestamp.now(tz="America/Santiago").strftime("%d-%m-%Y %H:%M"),
                        "champion": champion_name,
                        "metrics": {
                            key: float(test_metrics[key])
                            for key in ("recall", "f1", "precision", "accuracy")
                        },
                        "config": dict(st.session_state["training_config"]),
                    }
                    st.session_state["training_runs"] = (
                        st.session_state["training_runs"] + [_run_record]
                    )[-5:]

                    st.balloons()
                    st.success(
                        f"🏆 Champion: **{champion_name}** | "
                        f"Test Recall: **{test_metrics['recall']:.4f}**"
                    )
                    # Refresh the mission summary and comparison panel with this run.
                    st.rerun()

                except Exception as e:
                    st.error(f"Training failed: {e}")
                    st.exception(e)

            # ── Show results if already trained ──────────────────────────────
            if st.session_state["rf_cv"] is not None:
                st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
                st.subheader("Mejores hiperparámetros y métricas de validación")
                cv_scores = st.session_state["cv_scores"]
                champion_name = st.session_state["champion_name"]

                if cv_scores is not None:
                    # Comparison dataframe with trophy emoji on champion row
                    rows = []
                    for model_name in ["Random Forest", "XGBoost"]:
                        s = cv_scores[model_name]
                        model_label = f"{model_name} (campeón)" if model_name == champion_name else model_name
                        rows.append({
                            "Modelo": model_label,
                            "Recall CV": f"{s['cv_recall']:.4f}",
                            "F1 CV": f"{s['cv_f1']:.4f}",
                            "Precisión CV": f"{s['cv_precision']:.4f}",
                            "Exactitud CV": f"{s['cv_accuracy']:.4f}",
                        })
                    cmp_df = pd.DataFrame(rows)
                    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

                    for model_name in ["Random Forest", "XGBoost"]:
                        s = cv_scores[model_name]
                        is_champ = model_name == champion_name
                        with st.expander(
                            f"{'Parámetros del campeón' if is_champ else 'Parámetros'} — {model_name}",
                            expanded=is_champ,
                        ):
                            st.json(s["best_params"])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 — Evaluation
    # ─────────────────────────────────────────────────────────────────────────
    with tab_eval:
        if st.session_state["champion_model"] is None:
            st.info("Run the training pipeline in the **🤖 Model Training** tab first.")
        else:
            champion_name  = st.session_state["champion_name"]
            val_results    = st.session_state["val_results"]
            test_metrics   = st.session_state["test_metrics"]
            champion_model = st.session_state["champion_model"]
            rf_cv          = st.session_state["rf_cv"]
            xgb_cv         = st.session_state["xgb_cv"]
            feature_cols   = st.session_state["feature_cols"]
            cv_scores      = st.session_state["cv_scores"]
            X_val          = st.session_state["X_val"]
            y_val          = st.session_state["y_val"]
            X_train        = st.session_state["X_train"]
            y_train        = st.session_state["y_train"]
            rf_model       = st.session_state["rf_model"]
            xgb_model      = st.session_state["xgb_model"]

            # ── Champion banner ───────────────────────────────────────────────
            st.markdown(
                f"""<div class="champion-banner">
                        <h2>🏆 Champion Model: {champion_name}</h2>
                        <div style="color:#8A8A8A; margin-top:4px;">
                            Test Recall: <strong style="color:#FE2C55;">{test_metrics['recall']:.4f}</strong>
                            &nbsp;|&nbsp;
                            F1: <strong style="color:#25F4EE;">{test_metrics['f1']:.4f}</strong>
                        </div>
                    </div>""",
                unsafe_allow_html=True,
            )

            # ── Confusion matrices ────────────────────────────────────────────
            st.subheader("Validation Set — Confusion Matrices")
            col_rf, col_xgb = st.columns(2)

            for col_widget, model_name in [(col_rf, "Random Forest"), (col_xgb, "XGBoost")]:
                cm = val_results[model_name]["confusion_matrix"]
                is_champ = model_name == champion_name
                title_txt = f"{'🏆 ' if is_champ else ''}{model_name}"
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["Pred 0", "Pred 1"],
                        y=["Actual 0", "Actual 1"],
                        text=cm,
                        texttemplate="%{text}",
                        colorscale=["#1A1A2E", "#FE2C55"],
                        showscale=False,
                    )
                )
                fig_cm.update_layout(title=title_txt, **PLOTLY_LAYOUT)
                col_widget.plotly_chart(fig_cm, use_container_width=True)
                col_widget.metric("Val Recall",    f"{val_results[model_name]['recall']:.4f}")
                col_widget.metric("Val F1",        f"{val_results[model_name]['f1']:.4f}")
                col_widget.metric("Val Precision", f"{val_results[model_name]['precision']:.4f}")
                col_widget.metric("Val Accuracy",  f"{val_results[model_name]['accuracy']:.4f}")

            st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

            # ── Test confusion matrix ─────────────────────────────────────────
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader(f"🏆 {champion_name} — Test Set Confusion Matrix")
            cm_test = test_metrics["confusion_matrix"]
            fig_test_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_test,
                    x=["Pred 0", "Pred 1"],
                    y=["Actual 0", "Actual 1"],
                    text=cm_test,
                    texttemplate="%{text}",
                    colorscale=["#1A1A2E", "#FE2C55"],
                    showscale=False,
                )
            )
            fig_test_cm.update_layout(
                title=f"Test Set Confusion Matrix — {champion_name}",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_test_cm, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            for col_widget, label, val in [
                (m1, "Recall",    test_metrics["recall"]),
                (m2, "F1",        test_metrics["f1"]),
                (m3, "Precision", test_metrics["precision"]),
                (m4, "Accuracy",  test_metrics["accuracy"]),
            ]:
                col_widget.markdown(
                    f"""<div class="metric-card">
                            <div class="metric-label">{label}</div>
                            <div class="metric-value">{val:.4f}</div>
                        </div>""",
                    unsafe_allow_html=True,
                )

            with st.expander("Full Classification Report", expanded=False):
                st.code(test_metrics["classification_report"], language="text")

            # ── Feature importance (horizontal bar) ───────────────────────────
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader("Feature Importance — Top 15")
            try:
                importances = champion_model.feature_importances_
                fi_df = pd.DataFrame({
                    "feature": feature_cols,
                    "importance": importances,
                }).sort_values("importance", ascending=True).tail(15)

                fig_fi = px.bar(
                    fi_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title=f"Top 15 Feature Importances — {champion_name}",
                    color="importance",
                    color_continuous_scale=["#25F4EE", "#FE2C55"],
                )
                apply_plotly_layout(fig_fi)
                fig_fi.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_fi, use_container_width=True)
            except AttributeError:
                st.warning("Feature importances not available for this model.")

            # ── Radar chart: RF vs XGB ────────────────────────────────────────
            st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2A2A3E,transparent);margin:2rem 0;"></div>', unsafe_allow_html=True)
            st.subheader("Model Comparison — Radar Chart")
            if cv_scores is not None:
                rf_s  = cv_scores["Random Forest"]
                xgb_s = cv_scores["XGBoost"]
                categories = ["Recall", "Precision", "F1", "Accuracy"]

                fig_radar = go.Figure()
                for model_name, s, color, fill_color in [
                    ("Random Forest", rf_s, "#FE2C55", "rgba(254,44,85,0.15)"),
                    ("XGBoost", xgb_s, "#25F4EE", "rgba(37,244,238,0.15)"),
                ]:
                    vals = [
                        s["cv_recall"], s["cv_precision"],
                        s["cv_f1"],     s["cv_accuracy"],
                    ]
                    vals_closed = vals + [vals[0]]
                    cats_closed = categories + [categories[0]]
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=vals_closed,
                            theta=cats_closed,
                            fill="toself",
                            name=model_name,
                            line=dict(color=color, width=2),
                            fillcolor=fill_color,
                        )
                    )

                fig_radar.update_layout(
                    polar=dict(
                        bgcolor="#1A1A2E",
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1],
                            gridcolor="#2A2A3E",
                            tickfont=dict(color="#8A8A8A"),
                        ),
                        angularaxis=dict(gridcolor="#2A2A3E"),
                    ),
                    paper_bgcolor="#1A1A2E",
                    plot_bgcolor="#1A1A2E",
                    font=dict(color="#FFFFFF"),
                    title="RF vs XGB — CV Metric Comparison",
                    legend=dict(bgcolor="#1A1A2E"),
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            # ─────────────────────────────────────────────────────────────────
            # FEATURE A — Enhanced Metrics
            # ─────────────────────────────────────────────────────────────────
            st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
            st.subheader("📉 Enhanced Evaluation Metrics")

            from sklearn.metrics import roc_curve, auc, precision_recall_curve

            # ── A1. ROC / AUC Curve ───────────────────────────────────────────
            with st.expander("ROC / AUC Curve — RF vs XGB", expanded=True):
                try:
                    rf_proba  = rf_model.predict_proba(X_val)[:, 1]
                    xgb_proba = xgb_model.predict_proba(X_val)[:, 1]

                    rf_fpr,  rf_tpr,  _ = roc_curve(y_val, rf_proba)
                    xgb_fpr, xgb_tpr, _ = roc_curve(y_val, xgb_proba)
                    rf_auc  = auc(rf_fpr,  rf_tpr)
                    xgb_auc = auc(xgb_fpr, xgb_tpr)

                    fig_roc = go.Figure()
                    # Diagonal reference
                    fig_roc.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1],
                        mode="lines",
                        line=dict(color="#8A8A8A", dash="dash", width=1),
                        name="Random Classifier",
                        showlegend=True,
                    ))
                    fig_roc.add_trace(go.Scatter(
                        x=rf_fpr, y=rf_tpr,
                        mode="lines",
                        line=dict(color="#FE2C55", width=2),
                        name=f"Random Forest (AUC={rf_auc:.3f})",
                    ))
                    fig_roc.add_trace(go.Scatter(
                        x=xgb_fpr, y=xgb_tpr,
                        mode="lines",
                        line=dict(color="#25F4EE", width=2),
                        name=f"XGBoost (AUC={xgb_auc:.3f})",
                    ))
                    fig_roc.update_layout(
                        title="ROC Curve Comparison",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        legend=dict(bgcolor="#1A1A2E"),
                        **PLOTLY_LAYOUT,
                    )
                    st.plotly_chart(fig_roc, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not plot ROC curve: {e}")

            # ── A2. Precision-Recall Curve ────────────────────────────────────
            with st.expander("Precision-Recall Curve — RF vs XGB", expanded=True):
                try:
                    rf_proba  = rf_model.predict_proba(X_val)[:, 1]
                    xgb_proba = xgb_model.predict_proba(X_val)[:, 1]

                    rf_prec,  rf_rec,  _ = precision_recall_curve(y_val, rf_proba)
                    xgb_prec, xgb_rec, _ = precision_recall_curve(y_val, xgb_proba)

                    fig_pr = go.Figure()
                    fig_pr.add_trace(go.Scatter(
                        x=rf_rec, y=rf_prec,
                        mode="lines",
                        line=dict(color="#FE2C55", width=2),
                        name="Random Forest",
                    ))
                    fig_pr.add_trace(go.Scatter(
                        x=xgb_rec, y=xgb_prec,
                        mode="lines",
                        line=dict(color="#25F4EE", width=2),
                        name="XGBoost",
                    ))
                    fig_pr.update_layout(
                        title="Precision-Recall Curve Comparison",
                        xaxis_title="Recall",
                        yaxis_title="Precision",
                        legend=dict(bgcolor="#1A1A2E"),
                        **PLOTLY_LAYOUT,
                    )
                    st.plotly_chart(fig_pr, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not plot Precision-Recall curve: {e}")

            # ── A3. Learning Curve ────────────────────────────────────────────
            with st.expander("Learning Curve — Champion Model", expanded=False):
                try:
                    from sklearn.model_selection import learning_curve as sk_learning_curve
                    with st.spinner("Computing learning curve (this may take a moment)…"):
                        train_sizes_abs, train_scores, val_scores = sk_learning_curve(
                            champion_model,
                            X_train,
                            y_train,
                            cv=5,
                            scoring="recall",
                            train_sizes=np.linspace(0.1, 1.0, 10),
                            n_jobs=-1,
                        )

                    train_mean = train_scores.mean(axis=1)
                    train_std  = train_scores.std(axis=1)
                    val_mean   = val_scores.mean(axis=1)
                    val_std    = val_scores.std(axis=1)

                    fig_lc = go.Figure()

                    # Training score band (upper then lower, fill between)
                    fig_lc.add_trace(go.Scatter(
                        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
                        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(254,44,85,0.15)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Train ± std",
                        showlegend=True,
                    ))
                    fig_lc.add_trace(go.Scatter(
                        x=train_sizes_abs, y=train_mean,
                        mode="lines+markers",
                        line=dict(color="#FE2C55", width=2),
                        name="Train Score",
                    ))

                    # Validation score band
                    fig_lc.add_trace(go.Scatter(
                        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
                        y=np.concatenate([val_mean + val_std, (val_mean - val_std)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(37,244,238,0.15)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Val ± std",
                        showlegend=True,
                    ))
                    fig_lc.add_trace(go.Scatter(
                        x=train_sizes_abs, y=val_mean,
                        mode="lines+markers",
                        line=dict(color="#25F4EE", width=2),
                        name="Validation Score",
                    ))

                    fig_lc.update_layout(
                        title=f"Learning Curve — Champion Model ({champion_name})",
                        xaxis_title="Training Set Size",
                        yaxis_title="Recall",
                        legend=dict(bgcolor="#1A1A2E"),
                        **PLOTLY_LAYOUT,
                    )
                    st.plotly_chart(fig_lc, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not compute learning curve: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 5 — Export
    # ─────────────────────────────────────────────────────────────────────────
    with tab_export:
        if st.session_state["champion_model"] is None:
            st.info("Run the training pipeline in the **🤖 Model Training** tab first.")
        else:
            champion_name  = st.session_state["champion_name"]
            champion_model = st.session_state["champion_model"]
            test_metrics   = st.session_state["test_metrics"]
            X_test         = st.session_state["X_test"]
            y_test         = st.session_state["y_test"]

            st.subheader(f"💾 Export — Champion: {champion_name}")

            source_df = st.session_state["df_raw"]
            class_values = sorted(source_df[target_col].dropna().astype(str).unique().tolist())
            training_config = st.session_state.get("training_config") or {}
            feature_importance_rows = []
            if hasattr(champion_model, "feature_importances_"):
                feature_names = st.session_state.get("feature_cols") or []
                importances = np.asarray(champion_model.feature_importances_)
                feature_importance_rows = sorted(
                    zip(feature_names, importances.tolist()),
                    key=lambda item: item[1],
                    reverse=True,
                )[:8]

            executive_html = er.build_executive_report_html({
                "generated_at": pd.Timestamp.now(tz="America/Santiago").strftime("%d-%m-%Y %H:%M"),
                "demo_mode": st.session_state.get("demo_mode", False),
                "rows": len(source_df),
                "target": target_col,
                "classes": class_values,
                "feature_count": len(st.session_state.get("feature_cols") or []),
                "cv_folds": training_config.get("cv", "N/D"),
                "train_rows": len(st.session_state["X_train"]),
                "validation_rows": len(st.session_state["X_val"]),
                "test_rows": len(X_test),
                "champion_name": champion_name,
                "test_metrics": test_metrics,
                "cv_scores": st.session_state.get("cv_scores") or {},
                "top_features": feature_importance_rows,
            })
            with st.container(border=True):
                report_col, report_download_col = st.columns([3, 1])
                with report_col:
                    st.markdown("### Informe ejecutivo")
                    st.caption(
                        "Resumen de rendimiento, comparación de modelos, hiperparámetros y variables principales. "
                        "El archivo es autónomo y permite imprimirlo o guardarlo como PDF."
                    )
                with report_download_col:
                    st.download_button(
                        "Descargar informe",
                        data=executive_html.encode("utf-8"),
                        file_name="informe_ejecutivo_tiktok_analytics.html",
                        mime="text/html",
                        use_container_width=True,
                        on_click=_mark_report_downloaded,
                    )

            col1, col2, col3 = st.columns(3)

            # Build download data
            model_bytes = pickle.dumps(champion_model)

            pred_df = X_test.copy()
            pred_df["actual"]    = y_test.values
            pred_df["predicted"] = test_metrics["y_pred"]
            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")

            report_text = (
                f"Champion Model: {champion_name}\n\n"
                f"{test_metrics['classification_report']}\n\n"
                f"Accuracy : {test_metrics['accuracy']:.4f}\n"
                f"Recall   : {test_metrics['recall']:.4f}\n"
                f"Precision: {test_metrics['precision']:.4f}\n"
                f"F1       : {test_metrics['f1']:.4f}\n"
            )

            with col1:
                st.markdown(
                    """<div class="export-card hover-card">
                           <div class="export-card-title">🤖 Champion Model</div>
                           <div class="export-card-desc">Serialised scikit-learn / XGBoost estimator</div>
                       </div>""",
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="⬇️ Download model.pkl",
                    data=model_bytes,
                    file_name="champion_model.pkl",
                    mime="application/octet-stream",
                    use_container_width=True,
                )
                st.caption(f"Model: {champion_name}")

            with col2:
                st.markdown(
                    f"""<div class="export-card hover-card">
                               <div class="export-card-title">📄 Predictions CSV</div>
                               <div class="export-card-desc">{len(pred_df):,} rows with actual vs predicted</div>
                           </div>""",
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="⬇️ Download predictions.csv",
                    data=csv_bytes,
                    file_name="predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with col3:
                st.markdown(
                    """<div class="export-card hover-card">
                           <div class="export-card-title">📋 Classification Report</div>
                           <div class="export-card-desc">Full metrics summary as plain text</div>
                       </div>""",
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="⬇️ Download report.txt",
                    data=report_text.encode("utf-8"),
                    file_name="classification_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
            st.subheader("Preview: Predictions")
            st.dataframe(pred_df.head(20), use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 6 — 🔮 Predict
    # ─────────────────────────────────────────────────────────────────────────
    with tab_predict:
        st.subheader("🔮 Predict — Individual & Batch")

        if st.session_state["champion_model"] is None:
            st.info(
                "⚠️ No trained model found. Run the **🤖 Model Training** pipeline first, "
                "then come back here to make predictions."
            )
        else:
            champion_model = st.session_state["champion_model"]
            champion_name  = st.session_state["champion_name"]
            X_train        = st.session_state["X_train"]
            feature_cols   = st.session_state["feature_cols"]

            # ── B1. Individual prediction form ────────────────────────────────
            st.markdown("### 🎯 Individual Prediction")

            all_features = list(X_train.columns)
            show_features = all_features[:15]
            if len(all_features) > 15:
                st.caption(
                    f"Showing top 15 most important features out of {len(all_features)} total."
                )

            # Determine feature types from training data
            with st.form("predict_form"):
                input_vals = {}
                # Render inputs in a 3-column grid
                n_cols = 3
                rows_needed = (len(show_features) + n_cols - 1) // n_cols
                for row_i in range(rows_needed):
                    cols = st.columns(n_cols)
                    for col_i, col_widget in enumerate(cols):
                        feat_idx = row_i * n_cols + col_i
                        if feat_idx >= len(show_features):
                            break
                        feat = show_features[feat_idx]
                        col_series = X_train[feat]
                        unique_vals = col_series.dropna().unique()
                        # Binary 0/1 feature
                        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                            choice = col_widget.selectbox(
                                feat,
                                options=["No (0)", "Yes (1)"],
                                key=f"pred_{feat}",
                            )
                            input_vals[feat] = 1 if choice == "Yes (1)" else 0
                        else:
                            # Numeric input — use mean as default
                            default_val = float(col_series.mean()) if not col_series.empty else 0.0
                            min_val = float(col_series.min()) if not col_series.empty else 0.0
                            max_val = float(col_series.max()) if not col_series.empty else 1.0
                            input_vals[feat] = col_widget.number_input(
                                feat,
                                value=default_val,
                                min_value=min_val,
                                max_value=max_val,
                                key=f"pred_{feat}",
                            )

                predict_btn = st.form_submit_button("🔮 Predict", type="primary")

            if predict_btn:
                try:
                    # Build input row aligned to full feature set
                    input_row = pd.DataFrame(
                        [{f: input_vals.get(f, float(X_train[f].mean())) for f in all_features}]
                    )

                    pred_label  = champion_model.predict(input_row)[0]
                    pred_proba  = champion_model.predict_proba(input_row)[0]
                    # Probability of the positive class (class 1 = claim)
                    prob_claim  = float(pred_proba[1])
                    prob_shown  = prob_claim if pred_label == 1 else (1.0 - prob_claim)

                    if pred_label == 1:
                        st.markdown(
                            f"""<div class="predict-claim">
                                    <div class="predict-label" style="color:#FE2C55;">🚨 CLAIM</div>
                                    <div class="predict-prob">
                                        The model predicts this video makes a <strong>factual claim</strong>.
                                    </div>
                                    <div style="color:#FE2C55; font-size:1.4rem; font-weight:800;">
                                        Confidence: {prob_claim:.1%}
                                    </div>
                                </div>""",
                            unsafe_allow_html=True,
                        )
                        st.progress(prob_claim, text=f"Claim probability: {prob_claim:.1%}")
                    else:
                        st.markdown(
                            f"""<div class="predict-opinion">
                                    <div class="predict-label" style="color:#25F4EE;">💬 OPINION</div>
                                    <div class="predict-prob">
                                        The model predicts this video expresses an <strong>opinion</strong>.
                                    </div>
                                    <div style="color:#25F4EE; font-size:1.4rem; font-weight:800;">
                                        Confidence: {1.0 - prob_claim:.1%}
                                    </div>
                                </div>""",
                            unsafe_allow_html=True,
                        )
                        st.progress(1.0 - prob_claim, text=f"Opinion probability: {1.0 - prob_claim:.1%}")

                    # ── B2. SHAP explanation ──────────────────────────────────
                    st.markdown("#### 🧠 Why this prediction? — SHAP Feature Contributions")
                    try:
                        import shap
                        explainer   = shap.TreeExplainer(champion_model)
                        shap_values = explainer.shap_values(input_row)

                        # For binary classifiers shap_values may be a list [class0, class1]
                        if isinstance(shap_values, list):
                            sv = shap_values[1][0]
                        else:
                            # Single array — use as-is (class 1 direction)
                            sv = shap_values[0] if shap_values.ndim == 2 else shap_values

                        shap_df = pd.DataFrame({
                            "feature": all_features,
                            "shap_value": sv,
                        }).sort_values("shap_value", key=abs, ascending=False).head(10)

                        shap_df["color"] = shap_df["shap_value"].apply(
                            lambda v: "#FE2C55" if v > 0 else "#25F4EE"
                        )

                        fig_shap = px.bar(
                            shap_df,
                            x="shap_value",
                            y="feature",
                            orientation="h",
                            title="Why this prediction? — SHAP Feature Contributions",
                            color="shap_value",
                            color_continuous_scale=["#25F4EE", "#1A1A2E", "#FE2C55"],
                            color_continuous_midpoint=0,
                        )
                        apply_plotly_layout(fig_shap)
                        fig_shap.update_layout(coloraxis_showscale=False)
                        st.plotly_chart(fig_shap, use_container_width=True)
                        st.caption(
                            "Red bars push toward **CLAIM** (positive SHAP). "
                            "Cyan bars push toward **OPINION** (negative SHAP)."
                        )
                    except ImportError:
                        st.warning(
                            "SHAP is not installed. Install it with `pip install shap>=0.44` "
                            "to see feature contribution explanations."
                        )
                    except Exception as shap_err:
                        st.warning(f"SHAP explanation unavailable: {shap_err}")

                except Exception as pred_err:
                    st.error(f"Prediction failed: {pred_err}")
                    st.exception(pred_err)

            st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

            # ── B3. Batch prediction ──────────────────────────────────────────
            st.markdown("### 📦 Batch Prediction")
            st.markdown(
                "Upload a CSV without the target column. "
                "Predictions will be added and you can download the results."
            )

            batch_file = st.file_uploader(
                "Upload batch CSV (no target column required)",
                type=["csv"],
                key="batch_upload",
            )

            if batch_file is not None:
                try:
                    batch_raw = pd.read_csv(io.BytesIO(batch_file.read()))
                    st.info(f"Loaded {len(batch_raw):,} rows × {batch_raw.shape[1]} columns.")

                    with st.spinner("Preprocessing batch data…"):
                        # Encode categoricals the same way as training
                        batch_enc = pd.get_dummies(batch_raw, drop_first=True, dtype=int)
                        # Align columns to training feature set
                        batch_aligned = batch_enc.reindex(columns=all_features, fill_value=0)

                    with st.spinner("Running batch predictions…"):
                        batch_preds  = champion_model.predict(batch_aligned)
                        batch_probas = champion_model.predict_proba(batch_aligned)[:, 1]

                    result_df = batch_raw.copy()
                    result_df["prediction"]   = batch_preds
                    result_df["prediction_label"] = [
                        "CLAIM" if p == 1 else "OPINION" for p in batch_preds
                    ]
                    result_df["claim_probability"] = np.round(batch_probas, 4)

                    # Style the prediction_label column
                    def _color_pred(val):
                        if val == "CLAIM":
                            return "background-color: rgba(254,44,85,0.3); color: #FE2C55; font-weight: bold;"
                        return "background-color: rgba(37,244,238,0.3); color: #25F4EE; font-weight: bold;"

                    styled = result_df.style.applymap(_color_pred, subset=["prediction_label"])
                    st.dataframe(styled, use_container_width=True)

                    # Download button
                    batch_csv = result_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download batch predictions CSV",
                        data=batch_csv,
                        file_name="batch_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except Exception as batch_err:
                    st.error(f"Batch prediction failed: {batch_err}")
                    st.exception(batch_err)
