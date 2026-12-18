# Ad Data Analytics Platform — PACE Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)
![Plotly](https://img.shields.io/badge/Plotly-5.20%2B-purple?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Description

A generic, end-to-end binary classification web application built on the **PACE framework** (Plan → Analyze → Construct → Execute).  
Upload **any CSV** with a binary target column and the platform automatically:

- explores the data (EDA)
- engineers features (including text-length from a free-text column)
- trains **Random Forest** and **XGBoost** models with `GridSearchCV` (optimising **Recall**)
- selects the **champion model** based on validation recall and F1
- evaluates on a held-out test set and exports everything

The included sample dataset replicates the **TikTok Claim Classification** use-case, but any company can substitute their own data.

---

## Features

- 📂 **CSV upload** — drag-and-drop any file; the app auto-detects columns
- 🔎 **Interactive EDA** — shape, dtypes, missing-value chart, class balance, correlation heatmap (Plotly)
- 🔧 **Feature Engineering** — optional text-length derivation, dummy encoding summary
- 🧪 **Fictional demo data** — load a clearly labeled, reproducible TikTok-style dataset in the app
- 🤖 **Tunable model search** — configure Random Forest and XGBoost hyperparameter grids and CV folds
- 📈 **Side-by-side evaluation** — confusion matrices, champion highlighting, test-set metrics
- 🎯 **Session missions** — points, earned badges, sequential PACE milestones and a personal metric goal
- 🧭 **Data quality signal** — explainable heuristic for missing values, duplicate rows and binary class balance
- 🔬 **Experiment comparison** — compare the latest two model runs and see whether their configurations changed
- 🏆 **Feature importance** — top-15 features bar chart
- 💾 **Executive export** — download a self-contained HTML report, plus model (`.pkl`), predictions (`.csv`), and classification report (`.txt`)
- ⚡ **State management** — `st.session_state` + `st.cache_data` prevent redundant recomputation

Gamification is private to the current browser session and reflects actions completed in the app. The data quality index is an orientation heuristic, not a model-quality score. A report mission is completed when the download control is used.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/AngelTroncoso/PROYECTO2.git
cd PROYECTO2

# 2. (Optional) create a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` in your browser.

---

## Usage Walkthrough

### Step 1 — Generate sample data (first time only)
```bash
python sample_data_generator.py
```
This creates `tiktok_dataset.csv` with 5 000 rows of realistic TikTok-style data.

### Step 2 — Upload your CSV
In the sidebar, click **"Browse files"** and select your CSV (e.g., `tiktok_dataset.csv`).  
To explore the interface without a file, select **Cargar demo ficticia** in the sidebar. Demo results are labeled as synthetic in the app and report.

### Step 3 — Configure columns and splits
- Select the **Target Column** (binary label).
- Optionally select a **Text Column** to derive `text_length` as a feature.
- Adjust **train / validation / test** split sliders (default 60 / 20 / 20).
- Set a **random seed** for reproducibility.

> _Screenshot placeholder: sidebar with column selectors and sliders_

### Step 4 — Explore data and engineer features
Navigate to **📊 EDA** and **🔧 Feature Engineering** tabs to understand your dataset before training.

> _Screenshot placeholder: EDA tab showing class balance pie chart and correlation heatmap_

### Step 5 — Train, evaluate, and export
In **Entrenar**, configure the Random Forest and XGBoost search grids and the number of cross-validation folds, then run training. The app shows the estimated number of CV fits before starting.

Review **Evaluación** and download the executive report from **Exportar**. The standalone HTML report can be printed or saved as PDF from a browser.

> _Screenshot placeholder: Evaluation tab with side-by-side confusion matrices_

---

## PACE Framework

| Phase | Description |
|-------|-------------|
| **Plan** | Define the business problem, success metrics (Recall primary, F1 tie-break), and data requirements |
| **Analyze** | EDA — distributions, missing values, class balance, feature correlations |
| **Construct** | Feature engineering, model training (RF + XGB with GridSearchCV), champion selection |
| **Execute** | Test-set evaluation, interpretation (feature importance), model export |

---

## Expected Columns / Auto-Detection

| Column type | Requirement |
|-------------|-------------|
| **Target** | Any binary column (string or integer). You select it in the sidebar. |
| **Features** | All remaining numeric and categorical columns are used automatically. |
| **Text** _(optional)_ | A free-text column; the app derives `text_length` and drops the raw text. |
| **ID columns** _(auto-dropped)_ | Columns where every value is unique and non-numeric are removed. |

The dataset must have **at least 50 rows** and a **binary target** (exactly 2 unique non-null values).

---

## Tech Stack

| Tool | Role |
|------|------|
| [Streamlit](https://streamlit.io) | Web UI framework |
| [pandas](https://pandas.pydata.org) | Data manipulation |
| [NumPy](https://numpy.org) | Numerical operations |
| [scikit-learn](https://scikit-learn.org) | ML models, GridSearchCV, metrics |
| [XGBoost](https://xgboost.readthedocs.io) | Gradient-boosted trees |
| [Plotly](https://plotly.com/python/) | Interactive charts |

---

## Project Structure

```
PROYECTO2/
├── app.py                        # Streamlit application (UI only)
├── model_pipeline.py             # Business logic (no Streamlit imports)
├── sample_data_generator.py      # Generates tiktok_dataset.csv
├── requirements.txt
├── README.md
├── .gitignore
└── TikTok_Claim_Classification_PACE_Pipeline.ipynb  # Original notebook
```

---

## License

MIT © Angel Troncoso
