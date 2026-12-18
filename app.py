"""
app.py  —  Ad Data Analytics Platform (PACE Pipeline)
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
    page_title="Ad Data Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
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
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.markdown("---")

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded is not None:
        raw_bytes = uploaded.read()
        df_raw = _load_csv(raw_bytes)
        st.session_state["df_raw"] = df_raw

        st.success(f"✅ Loaded: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

        all_cols = df_raw.columns.tolist()

        target_col = st.selectbox(
            "🎯 Target Column",
            options=all_cols,
            index=0,
            help="Binary column to predict (e.g. claim_status)",
        )

        text_col_options = ["(none)"] + all_cols
        text_col_sel = st.selectbox(
            "📝 Text Column (optional)",
            options=text_col_options,
            index=0,
            help="Free-text column — text_length will be derived and the raw column dropped.",
        )
        text_col = None if text_col_sel == "(none)" else text_col_sel

        st.markdown("---")
        st.subheader("📐 Split Ratios")

        train_pct = st.slider("Train %", 50, 80, 60, 5)
        val_pct   = st.slider("Validation %", 10, 30, 20, 5)
        test_pct  = 100 - train_pct - val_pct
        if test_pct <= 0:
            st.error("Train + Validation must be < 100 %")
            test_pct = 10
        st.info(f"Test % (auto): **{test_pct}%**")

        seed = st.number_input("🌱 Random Seed", value=42, step=1, min_value=0)

    else:
        st.info("👆 Upload a CSV to begin.")
        target_col = None
        text_col = None
        train_pct, val_pct, test_pct, seed = 60, 20, 20, 42

# ─────────────────────────────────────────────────────────────────────────────
# Main area — tabs
# ─────────────────────────────────────────────────────────────────────────────
st.title("📊 Ad Data Analytics Platform — PACE Pipeline")
st.caption("Generic binary-classification pipeline. Works with any CSV.")

tab_eda, tab_feat, tab_train, tab_eval, tab_export = st.tabs(
    ["📊 EDA", "🔧 Feature Engineering", "🤖 Model Training", "📈 Evaluation", "💾 Export"]
)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — EDA
# ─────────────────────────────────────────────────────────────────────────────
with tab_eda:
    if st.session_state["df_raw"] is None:
        st.info("Upload a CSV in the sidebar to start.")
    else:
        df = st.session_state["df_raw"]

        # ── Shape ──
        st.subheader("Dataset Overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{df.shape[0]:,}")
        c2.metric("Columns", df.shape[1])
        c3.metric("Duplicates", int(df.duplicated().sum()))

        # ── Dtypes ──
        with st.expander("Column Types", expanded=False):
            dtype_df = pd.DataFrame({
                "Column": df.dtypes.index,
                "Type": df.dtypes.astype(str).values,
                "Non-null": df.notna().sum().values,
                "Unique": df.nunique().values,
            })
            st.dataframe(dtype_df, use_container_width=True)

        # ── Missing values ──
        st.subheader("Missing Values")
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.success("No missing values found.")
        else:
            fig_mv = px.bar(
                x=missing.index, y=missing.values,
                labels={"x": "Column", "y": "Missing count"},
                title="Missing Values per Column",
                color=missing.values,
                color_continuous_scale="Reds",
                template="plotly_dark",
            )
            fig_mv.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_mv, use_container_width=True)

        # ── Class balance ──
        if target_col and target_col in df.columns:
            st.subheader("Class Balance")
            vc = df[target_col].astype(str).value_counts()
            fig_pie = px.pie(
                values=vc.values, names=vc.index,
                title=f"Class distribution — {target_col}",
                color_discrete_sequence=px.colors.qualitative.Set2,
                template="plotly_dark",
            )
            fig_pie.update_traces(textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

            # Validate binary
            n_classes = df[target_col].dropna().nunique()
            if n_classes != 2:
                st.error(
                    f"⚠️ Target column `{target_col}` has {n_classes} unique values. "
                    "The pipeline requires exactly 2 classes."
                )

        # ── Descriptive stats ──
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        # ── Correlation heatmap ──
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] >= 2:
            st.subheader("Correlation Heatmap")
            corr = num_df.corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title="Pearson Correlation",
                template="plotly_dark",
                aspect="auto",
            )
            st.plotly_chart(fig_corr, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
with tab_feat:
    if st.session_state["df_raw"] is None:
        st.info("Upload a CSV in the sidebar to start.")
    else:
        df = st.session_state["df_raw"]

        st.subheader("Feature Engineering Preview")

        # Validate target
        if target_col not in df.columns:
            st.error(f"Target column `{target_col}` not found in the dataset.")
        else:
            # Apply cleaning + engineering for preview
            try:
                df_clean = mp.load_and_clean(df, target_col, text_col)
                df_eng   = mp.engineer_features(df_clean, text_col)
                st.session_state["df_clean"] = df_clean
                st.session_state["df_eng"]   = df_eng

                # Text length distribution
                if text_col and "text_length" in df_eng.columns:
                    st.subheader(f"text_length distribution by class ({target_col})")
                    # Map numeric target back to original labels for display
                    orig_classes = sorted(df[target_col].astype(str).dropna().unique())
                    label_map = {i: c for i, c in enumerate(orig_classes)}
                    plot_df = df_eng[["text_length", target_col]].copy()
                    plot_df[target_col] = plot_df[target_col].map(label_map).fillna(plot_df[target_col].astype(str))
                    fig_tl = px.histogram(
                        plot_df,
                        x="text_length",
                        color=target_col,
                        barmode="overlay",
                        nbins=40,
                        opacity=0.65,
                        title="text_length by class",
                        template="plotly_dark",
                        color_discrete_sequence=px.colors.qualitative.Pastel,
                    )
                    st.plotly_chart(fig_tl, use_container_width=True)

                # Dummy encoding summary
                st.subheader("Encoding Summary")
                orig_obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
                # Remove target and text col from list
                for c in [target_col, text_col]:
                    if c in orig_obj_cols:
                        orig_obj_cols.remove(c)

                new_dummy_cols = [c for c in df_eng.columns if any(c.startswith(f"{o}_") for o in orig_obj_cols)]
                col_a, col_b = st.columns(2)
                col_a.metric("Original categorical columns", len(orig_obj_cols))
                col_b.metric("Dummy columns created", len(new_dummy_cols))

                with st.expander("View engineered feature columns", expanded=False):
                    feat_cols = [c for c in df_eng.columns if c != target_col]
                    st.write(feat_cols)
                    st.caption(f"Total features: {len(feat_cols)}")

                with st.expander("Sample engineered data (first 5 rows)", expanded=False):
                    st.dataframe(df_eng.head(), use_container_width=True)

            except Exception as e:
                st.error(f"Feature engineering error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model Training
# ─────────────────────────────────────────────────────────────────────────────
with tab_train:
    if st.session_state["df_raw"] is None:
        st.info("Upload a CSV in the sidebar to start.")
    else:
        st.subheader("Model Training — GridSearchCV")
        st.markdown(
            "Trains **Random Forest** and **XGBoost** using 5-fold cross-validation "
            "with Recall as the primary scoring metric."
        )

        # Validate prerequisites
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
                    # ── Prepare data ──────────────────────────────────────────
                    with st.spinner("Cleaning and engineering features…"):
                        df_clean = mp.load_and_clean(df, target_col, text_col)
                        df_eng   = mp.engineer_features(df_clean, text_col)

                        y = df_eng[target_col]
                        X = df_eng.drop(columns=[target_col])

                        # Ensure all numeric
                        X = X.select_dtypes(include="number")

                        st.session_state["feature_cols"] = X.columns.tolist()

                    with st.spinner("Splitting into train / validation / test sets…"):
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

                    # ── Train RF ──────────────────────────────────────────────
                    with st.spinner("Training Random Forest (GridSearchCV, 5-fold)…"):
                        rf_cv = mp.train_rf(X_train, y_train)
                        st.session_state["rf_cv"] = rf_cv

                    st.success(f"✅ RF best recall (CV): **{rf_cv.best_score_:.4f}**")

                    # ── Train XGB ─────────────────────────────────────────────
                    with st.spinner("Training XGBoost (GridSearchCV, 5-fold)…"):
                        xgb_cv = mp.train_xgb(X_train, y_train)
                        st.session_state["xgb_cv"] = xgb_cv

                    st.success(f"✅ XGB best recall (CV): **{xgb_cv.best_score_:.4f}**")

                    # ── Champion selection ────────────────────────────────────
                    with st.spinner("Selecting champion…"):
                        champion_name, champion_model, val_results, cv_scores = mp.select_champion(
                            rf_cv, xgb_cv, X_val, y_val
                        )
                        st.session_state["champion_name"]  = champion_name
                        st.session_state["champion_model"] = champion_model
                        st.session_state["val_results"]    = val_results
                        st.session_state["cv_scores"]      = cv_scores

                    # ── Test evaluation ───────────────────────────────────────
                    with st.spinner("Evaluating champion on test set…"):
                        test_metrics = mp.evaluate_on_test(champion_model, X_test, y_test)
                        st.session_state["test_metrics"] = test_metrics

                    st.balloons()
                    st.success(f"🏆 Champion: **{champion_name}** | Test Recall: **{test_metrics['recall']:.4f}**")

                except Exception as e:
                    st.error(f"Training failed: {e}")
                    st.exception(e)

            # ── Show results if already trained ──────────────────────────────
            if st.session_state["rf_cv"] is not None:
                st.markdown("---")
                st.subheader("Best Parameters & CV Scores")
                cv_scores = st.session_state["cv_scores"]

                for model_name in ["Random Forest", "XGBoost"]:
                    if cv_scores is None:
                        break
                    scores = cv_scores[model_name]
                    is_champ = model_name == st.session_state["champion_name"]
                    header = f"{'🏆 ' if is_champ else ''}**{model_name}**"
                    with st.expander(header, expanded=is_champ):
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("CV Recall",    f"{scores['cv_recall']:.4f}")
                        c2.metric("CV F1",        f"{scores['cv_f1']:.4f}")
                        c3.metric("CV Precision", f"{scores['cv_precision']:.4f}")
                        c4.metric("CV Accuracy",  f"{scores['cv_accuracy']:.4f}")
                        st.json(scores["best_params"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Evaluation
# ─────────────────────────────────────────────────────────────────────────────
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

        # ── Validation confusion matrices (side-by-side) ──────────────────────
        st.subheader("Validation Set — Confusion Matrices")
        col_rf, col_xgb = st.columns(2)

        for col_widget, model_name in [(col_rf, "Random Forest"), (col_xgb, "XGBoost")]:
            cm = val_results[model_name]["confusion_matrix"]
            is_champ = model_name == champion_name
            title = f"{'🏆 ' if is_champ else ''}{model_name}"
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                title=title,
                labels={"x": "Predicted", "y": "Actual"},
                template="plotly_dark",
                aspect="equal",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            col_widget.plotly_chart(fig_cm, use_container_width=True)
            col_widget.metric("Val Recall",    f"{val_results[model_name]['recall']:.4f}")
            col_widget.metric("Val F1",        f"{val_results[model_name]['f1']:.4f}")
            col_widget.metric("Val Precision", f"{val_results[model_name]['precision']:.4f}")
            col_widget.metric("Val Accuracy",  f"{val_results[model_name]['accuracy']:.4f}")

        st.markdown("---")

        # ── Test set metrics for champion ─────────────────────────────────────
        st.subheader(f"🏆 Champion: {champion_name} — Test Set Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recall",    f"{test_metrics['recall']:.4f}")
        m2.metric("F1",        f"{test_metrics['f1']:.4f}")
        m3.metric("Precision", f"{test_metrics['precision']:.4f}")
        m4.metric("Accuracy",  f"{test_metrics['accuracy']:.4f}")

        with st.expander("Full Classification Report", expanded=False):
            st.code(test_metrics["classification_report"], language="text")

        # Test confusion matrix
        fig_test_cm = px.imshow(
            test_metrics["confusion_matrix"],
            text_auto=True,
            color_continuous_scale="Greens",
            title=f"Test Set Confusion Matrix — {champion_name}",
            labels={"x": "Predicted", "y": "Actual"},
            template="plotly_dark",
            aspect="equal",
        )
        fig_test_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_test_cm, use_container_width=True)

        # ── Feature importance ────────────────────────────────────────────────
        st.subheader("Feature Importance — Top 15")
        try:
            importances = champion_model.feature_importances_
            fi_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": importances,
            }).sort_values("importance", ascending=False).head(15)

            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top 15 Feature Importances — {champion_name}",
                color="importance",
                color_continuous_scale="Viridis",
                template="plotly_dark",
            )
            fig_fi.update_layout(yaxis={"autorange": "reversed"}, coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)
        except AttributeError:
            st.warning("Feature importances not available for this model.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Export
# ─────────────────────────────────────────────────────────────────────────────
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

        # ── Download model pickle ─────────────────────────────────────────────
        with col1:
            st.markdown("#### 🤖 Champion Model")
            model_bytes = pickle.dumps(champion_model)
            st.download_button(
                label="⬇️ Download model.pkl",
                data=model_bytes,
                file_name="champion_model.pkl",
                mime="application/octet-stream",
            )
            st.caption(f"Model: {champion_name}")

        # ── Download predictions CSV ──────────────────────────────────────────
        with col2:
            st.markdown("#### 📄 Predictions CSV")
            pred_df = X_test.copy()
            pred_df["actual"]    = y_test.values
            pred_df["predicted"] = test_metrics["y_pred"]
            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download predictions.csv",
                data=csv_bytes,
                file_name="predictions.csv",
                mime="text/csv",
            )
            st.caption(f"{len(pred_df):,} rows")

        # ── Download classification report ────────────────────────────────────
        with col3:
            st.markdown("#### 📋 Classification Report")
            report_text = (
                f"Champion Model: {champion_name}\n\n"
                f"{test_metrics['classification_report']}\n\n"
                f"Accuracy : {test_metrics['accuracy']:.4f}\n"
                f"Recall   : {test_metrics['recall']:.4f}\n"
                f"Precision: {test_metrics['precision']:.4f}\n"
                f"F1       : {test_metrics['f1']:.4f}\n"
            )
            st.download_button(
                label="⬇️ Download report.txt",
                data=report_text.encode("utf-8"),
                file_name="classification_report.txt",
                mime="text/plain",
            )

        st.markdown("---")
        st.subheader("Preview: Predictions")
        st.dataframe(pred_df.head(20), use_container_width=True)
