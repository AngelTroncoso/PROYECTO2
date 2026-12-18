"""
app.py  —  TikTok Analytics Platform (PACE Pipeline)
A generic binary-classification web app: upload any CSV, pick target + text columns,
run the full PACE pipeline (EDA → Feature Engineering → Training → Evaluation → Export).
"""

import io
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

import model_pipeline as mp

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
    .feature-cards-row {
        display: flex;
        gap: 16px;
        flex-wrap: wrap;
        margin-top: 24px;
    }
    .feature-card {
        flex: 1;
        min-width: 180px;
        background: #1A1A2E;
        border: 1px solid #2A2A3E;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
    }
    .feature-card-icon { font-size: 2rem; margin-bottom: 8px; }
    .feature-card-title { color: #FFFFFF; font-weight: 700; margin-bottom: 4px; }
    .feature-card-desc { color: #8A8A8A; font-size: 0.8rem; }

    /* ── General text colours ── */
    h1, h2, h3, h4 { color: #FFFFFF !important; }
    p, label, span { color: #FFFFFF; }
    .stDataFrame { background: #1A1A2E !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# TikTok-branded page header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="display:flex; align-items:center; gap:18px; padding:16px 0 8px 0;">
        <svg width="48" height="48" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
            <!-- Cyan shadow layer -->
            <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89 2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73 0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                  fill="#25F4EE" transform="translate(2,2)"/>
            <!-- Red main layer -->
            <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89 2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73 0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                  fill="#FE2C55" transform="translate(-1,-1)"/>
            <!-- White center -->
            <path d="M19.59 6.69a4.83 4.83 0 0 1-4.77-4.78V0h-5.37v32.73a2.89 2.89 0 1 1-2.89-2.89 2.84 2.84 0 0 1 .79.11V24.5a8.28 8.28 0 1 0 7.47 8.23V15.86a16.73 16.73 0 0 0 9.78 3.12V13.6a4.85 4.85 0 0 1-4.78-4.77"
                  fill="#FFFFFF" transform="translate(0.5,0.5)"/>
        </svg>
        <div>
            <div style="font-size:2rem; font-weight:900;
                        background:linear-gradient(90deg,#FE2C55,#25F4EE);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                        background-clip:text; line-height:1.1;">
                TikTok Analytics Platform
            </div>
            <div style="color:#8A8A8A; font-size:0.85rem; letter-spacing:2px; text-transform:uppercase;">
                PACE Pipeline — Claim vs Opinion Classifier
            </div>
        </div>
    </div>
    <div class="neon-divider"></div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────────────────
for key in [
    "df_raw", "df_clean", "df_eng",
    "X_train", "X_val", "X_test",
    "y_train", "y_val", "y_test",
    "rf_cv", "xgb_cv",
    "champion_name", "champion_model",
    "val_results", "cv_scores",
    "test_metrics",
    "feature_cols",
]:
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────────────────────────────────────
# Cached loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_csv(raw_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw_bytes))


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

    # ── 📂 Data section ──
    st.markdown("**📂 Data Upload**")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        raw_bytes = uploaded.read()
        df_raw = _load_csv(raw_bytes)
        st.session_state["df_raw"] = df_raw

        # Status badge — ready
        st.markdown(
            f"""<div style="background:#1A1A2E; border:1px solid #2A2A3E; border-radius:10px;
                            padding:8px 12px; margin:8px 0; font-size:0.82rem;">
                    <span style="color:#00C851;">●</span>
                    <strong style="color:#FFFFFF;"> Ready</strong>
                    <span style="color:#8A8A8A;"> — {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols</span>
                </div>""",
            unsafe_allow_html=True,
        )

        all_cols = df_raw.columns.tolist()

        st.markdown("**🎯 Target & Features**")
        target_col = st.selectbox(
            "Target Column",
            options=all_cols,
            index=0,
            help="Binary column to predict (e.g. claim_status)",
        )

        text_col_options = ["(none)"] + all_cols
        text_col_sel = st.selectbox(
            "Text Column (optional)",
            options=text_col_options,
            index=0,
            help="Free-text column — text_length will be derived and the raw column dropped.",
        )
        text_col = None if text_col_sel == "(none)" else text_col_sel

        st.markdown("**📐 Split Ratios**")
        train_pct = st.slider("Train %", 50, 80, 60, 5)
        val_pct   = st.slider("Validation %", 10, 30, 20, 5)
        test_pct  = 100 - train_pct - val_pct
        if test_pct <= 0:
            st.error("Train + Validation must be < 100 %")
            test_pct = 10
        st.info(f"Test % (auto): **{test_pct}%**")

        st.markdown("**⚙️ Settings**")
        seed = st.number_input("🌱 Random Seed", value=42, step=1, min_value=0)

    else:
        # Status badge — awaiting upload
        st.markdown(
            """<div style="background:#1A1A2E; border:1px solid #2A2A3E; border-radius:10px;
                           padding:8px 12px; margin:8px 0; font-size:0.82rem;">
                   <span style="color:#FE2C55;">●</span>
                   <strong style="color:#FFFFFF;"> Upload data</strong>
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
# Main area — tabs or landing
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state["df_raw"] is None:
    # ── LANDING — no file uploaded ────────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center; padding: 48px 0 32px 0;">
            <div style="font-size:5rem; line-height:1;">🎵</div>
            <div style="font-size:2.4rem; font-weight:900; margin-top:16px;
                        background:linear-gradient(90deg,#FE2C55,#25F4EE);
                        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                        background-clip:text;">
                TikTok Analytics Platform
            </div>
            <div style="color:#8A8A8A; margin-top:8px; font-size:1rem; letter-spacing:1px;">
                Upload a CSV on the left to launch the PACE Pipeline
            </div>
        </div>
        <div class="feature-cards-row">
            <div class="feature-card">
                <div class="feature-card-icon">📊</div>
                <div class="feature-card-title">EDA</div>
                <div class="feature-card-desc">Distribution, missing values, correlations</div>
            </div>
            <div class="feature-card">
                <div class="feature-card-icon">🔧</div>
                <div class="feature-card-title">Feature Engineering</div>
                <div class="feature-card-desc">Auto encoding, text length, dummy variables</div>
            </div>
            <div class="feature-card">
                <div class="feature-card-icon">🤖</div>
                <div class="feature-card-title">Model Training</div>
                <div class="feature-card-desc">RF & XGBoost with GridSearchCV 5-fold CV</div>
            </div>
            <div class="feature-card">
                <div class="feature-card-icon">🏆</div>
                <div class="feature-card-title">Champion Selection</div>
                <div class="feature-card-desc">Automatic champion by recall + F1</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    # ── TABS ──────────────────────────────────────────────────────────────────
    tab_eda, tab_feat, tab_train, tab_eval, tab_export = st.tabs(
        ["📊 EDA", "🔧 Feature Engineering", "🤖 Model Training", "📈 Evaluation", "💾 Export"]
    )

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 — EDA
    # ─────────────────────────────────────────────────────────────────────────
    with tab_eda:
        df = st.session_state["df_raw"]

        # ── KPI cards ────────────────────────────────────────────────────────
        missing_pct = round(df.isna().mean().mean() * 100, 1)
        n_classes = df[target_col].dropna().nunique() if target_col and target_col in df.columns else "—"

        if target_col and target_col in df.columns:
            vc = df[target_col].astype(str).value_counts()
            balance_ratio = round(vc.min() / vc.max() * 100, 1) if len(vc) >= 2 else "—"
        else:
            balance_ratio = "—"

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        for col_widget, label, value in [
            (kpi1, "Total Records", f"{df.shape[0]:,}"),
            (kpi2, "Target Classes", str(n_classes)),
            (kpi3, "Missing %", f"{missing_pct}%"),
            (kpi4, "Class Balance", f"{balance_ratio}%" if balance_ratio != "—" else "—"),
        ]:
            col_widget.markdown(
                f"""<div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>""",
                unsafe_allow_html=True,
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
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        # ── Correlation heatmap ───────────────────────────────────────────────
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] >= 2:
            st.subheader("Correlation Heatmap")
            corr = num_df.corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale=["#1A1A2E", "#25F4EE", "#FE2C55"],
                zmin=-1,
                zmax=1,
                title="Pearson Correlation",
                aspect="auto",
            )
            apply_plotly_layout(fig_corr)
            st.plotly_chart(fig_corr, use_container_width=True)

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
        st.subheader("🤖 Model Training — GridSearchCV")
        st.markdown(
            "Trains **Random Forest** and **XGBoost** using 5-fold cross-validation "
            "with Recall as the primary scoring metric."
        )

        df = st.session_state["df_raw"]
        ready = True

        if target_col not in df.columns:
            st.error(f"Target column `{target_col}` not found.")
            ready = False
        elif df[target_col].dropna().nunique() != 2:
            st.error("Target column must have exactly 2 unique non-null values.")
            ready = False
        elif len(df) < 50:
            st.error("Dataset must have at least 50 rows.")
            ready = False

        if ready:
            run_btn = st.button("🚀 Run Training Pipeline", type="primary")

            if run_btn:
                try:
                    with st.spinner("🔄 Cleaning and engineering features…"):
                        df_clean = mp.load_and_clean(df, target_col, text_col)
                        df_eng   = mp.engineer_features(df_clean, text_col)
                        y = df_eng[target_col]
                        X = df_eng.drop(columns=[target_col])
                        X = X.select_dtypes(include="number")
                        st.session_state["feature_cols"] = X.columns.tolist()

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

                    with st.spinner("🌲 Training Random Forest (GridSearchCV, 5-fold)…"):
                        rf_cv = mp.train_rf(X_train, y_train)
                        st.session_state["rf_cv"] = rf_cv

                    st.success(f"✅ RF best recall (CV): **{rf_cv.best_score_:.4f}**")

                    with st.spinner("⚡ Training XGBoost (GridSearchCV, 5-fold)…"):
                        xgb_cv = mp.train_xgb(X_train, y_train)
                        st.session_state["xgb_cv"] = xgb_cv

                    st.success(f"✅ XGB best recall (CV): **{xgb_cv.best_score_:.4f}**")

                    with st.spinner("🏆 Selecting champion…"):
                        champion_name, champion_model, val_results, cv_scores = mp.select_champion(
                            rf_cv, xgb_cv, X_val, y_val
                        )
                        st.session_state["champion_name"]  = champion_name
                        st.session_state["champion_model"] = champion_model
                        st.session_state["val_results"]    = val_results
                        st.session_state["cv_scores"]      = cv_scores

                    with st.spinner("📊 Evaluating champion on test set…"):
                        test_metrics = mp.evaluate_on_test(champion_model, X_test, y_test)
                        st.session_state["test_metrics"] = test_metrics

                    st.balloons()
                    st.success(
                        f"🏆 Champion: **{champion_name}** | "
                        f"Test Recall: **{test_metrics['recall']:.4f}**"
                    )

                except Exception as e:
                    st.error(f"Training failed: {e}")
                    st.exception(e)

            # ── Show results if already trained ──────────────────────────────
            if st.session_state["rf_cv"] is not None:
                st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)
                st.subheader("Best Parameters & CV Scores")
                cv_scores = st.session_state["cv_scores"]
                champion_name = st.session_state["champion_name"]

                if cv_scores is not None:
                    # Comparison dataframe with trophy emoji on champion row
                    rows = []
                    for model_name in ["Random Forest", "XGBoost"]:
                        s = cv_scores[model_name]
                        trophy = "🏆 " if model_name == champion_name else ""
                        rows.append({
                            "Model": f"{trophy}{model_name}",
                            "CV Recall": f"{s['cv_recall']:.4f}",
                            "CV F1": f"{s['cv_f1']:.4f}",
                            "CV Precision": f"{s['cv_precision']:.4f}",
                            "CV Accuracy": f"{s['cv_accuracy']:.4f}",
                        })
                    cmp_df = pd.DataFrame(rows)
                    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

                    for model_name in ["Random Forest", "XGBoost"]:
                        s = cv_scores[model_name]
                        is_champ = model_name == champion_name
                        with st.expander(
                            f"{'🏆 ' if is_champ else ''}Best Params — {model_name}",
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
            st.subheader("Model Comparison — Radar Chart")
            if cv_scores is not None:
                rf_s  = cv_scores["Random Forest"]
                xgb_s = cv_scores["XGBoost"]
                categories = ["Recall", "Precision", "F1", "Accuracy"]

                fig_radar = go.Figure()
                for model_name, s, color in [
                    ("Random Forest", rf_s, "#FE2C55"),
                    ("XGBoost",       xgb_s, "#25F4EE"),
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
                            fillcolor=color.replace("#", "rgba(").rstrip(")") + ",0.15)",
                            # simple rgba workaround: use known colours
                        )
                    )
                # Override fill with named colours since hex->rgba string building is fragile
                fig_radar.data[0].fillcolor = "rgba(254,44,85,0.15)"
                fig_radar.data[1].fillcolor = "rgba(37,244,238,0.15)"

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
                    """<div class="export-card">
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
                    f"""<div class="export-card">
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
                    """<div class="export-card">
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
