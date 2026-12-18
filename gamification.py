"""Transparent, data-based engagement signals for the analytics workspace."""

import pandas as pd


MISSION_POINTS = {
    "dataset": 10,
    "review": 15,
    "training": 25,
    "comparison": 20,
    "goal": 20,
    "report": 10,
}


def build_missions(
    *,
    has_dataset: bool,
    reviewed_eda: bool,
    has_trained: bool,
    compared_runs: bool,
    reached_goal: bool,
    downloaded_report: bool,
) -> list[dict]:
    """Create an honest session mission board from completed app actions."""
    statuses = {
        "dataset": has_dataset,
        "review": reviewed_eda,
        "training": has_trained,
        "comparison": compared_runs,
        "goal": reached_goal,
        "report": downloaded_report,
    }
    titles = {
        "dataset": "Cargar un conjunto de datos",
        "review": "Revisar calidad y distribución",
        "training": "Entrenar los modelos",
        "comparison": "Comparar dos ejecuciones",
        "goal": "Alcanzar tu meta de rendimiento",
        "report": "Descargar el informe ejecutivo",
    }
    return [
        {
            "id": key,
            "title": titles[key],
            "points": points,
            "complete": bool(statuses[key]),
        }
        for key, points in MISSION_POINTS.items()
    ]


def mission_progress(missions: list[dict]) -> dict:
    """Summarize earned points, badges and sequential PACE streak."""
    earned = sum(item["points"] for item in missions if item["complete"])
    badges = [item["title"] for item in missions if item["complete"]]
    # The optional personal goal is a side mission, outside the ordered PACE streak.
    core = [item for item in missions if item["id"] != "goal"]
    streak = 0
    for item in core:
        if not item["complete"]:
            break
        streak += 1
    return {"points": earned, "badges": badges, "streak": streak}


def assess_data_quality(df: pd.DataFrame, target_col: str | None) -> dict:
    """Return a 0-100 heuristic score with each deduction exposed."""
    cell_count = max(1, int(df.shape[0] * df.shape[1]))
    missing_rate = float(df.isna().sum().sum() / cell_count)
    duplicate_rate = float(df.duplicated().mean()) if len(df) else 0.0

    if target_col and target_col in df.columns:
        counts = df[target_col].dropna().value_counts()
    else:
        counts = pd.Series(dtype="int64")

    is_binary = len(counts) == 2
    if is_binary and counts.sum():
        minority_share = float(counts.min() / counts.sum())
        balance_ratio = float(counts.min() / counts.max())
        imbalance_penalty = min(40.0, (1.0 - balance_ratio) * 40.0)
    else:
        minority_share = 0.0
        balance_ratio = 0.0
        imbalance_penalty = 40.0

    missing_penalty = min(40.0, missing_rate * 400.0)
    duplicate_penalty = min(20.0, duplicate_rate * 200.0)
    score = max(0, round(100 - missing_penalty - duplicate_penalty - imbalance_penalty))

    recommendations = []
    if not is_binary:
        recommendations.append("El objetivo debe tener exactamente dos clases no vacías para este pipeline.")
    if missing_rate > 0.05:
        recommendations.append("Revisa los campos vacíos y define cómo tratarlos antes de entrenar.")
    if duplicate_rate > 0.02:
        recommendations.append("Revisa filas duplicadas; pueden sesgar la evaluación del modelo.")
    if is_binary and balance_ratio < 0.5:
        recommendations.append("La clase minoritaria está poco representada; revisa recall por clase.")
    if not recommendations:
        recommendations.append("Sin alertas principales. Confirma representatividad y posibles variables con fuga del objetivo.")

    return {
        "score": score,
        "missing_rate": missing_rate,
        "duplicate_rate": duplicate_rate,
        "minority_share": minority_share,
        "balance_ratio": balance_ratio,
        "is_binary": is_binary,
        "penalties": {
            "missing": round(missing_penalty, 1),
            "duplicates": round(duplicate_penalty, 1),
            "imbalance": round(imbalance_penalty, 1),
        },
        "recommendations": recommendations,
    }
