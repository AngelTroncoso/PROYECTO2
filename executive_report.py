"""Build a self-contained, printable executive report for pipeline results."""

from datetime import datetime
from html import escape
from typing import Any


def _value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return escape(str(value))


def build_executive_report_html(data: dict[str, Any]) -> str:
    """Return a standalone HTML report with no external assets or dependencies."""
    metrics = data["test_metrics"]
    scores = data.get("cv_scores") or {}
    champion = data.get("champion_name", "Modelo")
    demo_mode = bool(data.get("demo_mode"))
    generated_at = data.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M")

    metric_cards = "".join(
        f"<article class='metric'><span>{escape(label)}</span><strong>{float(metrics[key]):.3f}</strong></article>"
        for key, label in (
            ("recall", "Recall"),
            ("f1", "F1 score"),
            ("precision", "Precisión"),
            ("accuracy", "Exactitud"),
        )
    )

    model_rows = []
    for model_name, values in scores.items():
        params = escape(str(values.get("best_params", {})))
        champion_class = " class='champion'" if model_name == champion else ""
        model_rows.append(
            f"<tr{champion_class}><td>{escape(model_name)}{' · seleccionado' if model_name == champion else ''}</td>"
            f"<td>{float(values.get('cv_recall', 0)):.3f}</td>"
            f"<td>{float(values.get('cv_f1', 0)):.3f}</td>"
            f"<td>{float(values.get('cv_precision', 0)):.3f}</td>"
            f"<td>{float(values.get('cv_accuracy', 0)):.3f}</td><td>{params}</td></tr>"
        )

    feature_rows = []
    features = data.get("top_features", [])[:8]
    max_importance = max((float(value) for _, value in features), default=0) or 1
    for name, importance in features:
        percent = max(2, float(importance) / max_importance * 100)
        feature_rows.append(
            f"<div class='feature-row'><span>{escape(str(name))}</span>"
            f"<div class='track'><i style='width:{percent:.1f}%'></i></div>"
            f"<b>{float(importance):.3f}</b></div>"
        )

    data_label = "DEMO FICTICIA" if demo_mode else "DATOS DEL USUARIO"
    disclaimer = (
        "Los resultados de esta demostración usan datos sintéticos. Sirven para revisar el flujo y la descarga, "
        "no para estimar el rendimiento con videos reales."
        if demo_mode
        else "Los resultados corresponden al dataset cargado y al conjunto de prueba reservado. "
        "Confirma que los datos representen el uso previsto antes de tomar decisiones operativas."
    )

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe ejecutivo - TikTok Analytics</title>
<style>
:root{{--ink:#172033;--muted:#667085;--line:#e5e9f0;--paper:#fff;--canvas:#f3f5f9;--pink:#fe2c55;--cyan:#079caa;--navy:#12192a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--canvas);font:15px/1.55 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink)}}
.page{{max-width:1000px;margin:34px auto;padding:0 22px}}.sheet{{background:var(--paper);border:1px solid var(--line);border-radius:20px;overflow:hidden;box-shadow:0 18px 60px #1b294012}}
.topline{{height:6px;background:linear-gradient(90deg,var(--pink),#a34ee8,var(--cyan))}}header{{padding:38px 44px 30px;background:linear-gradient(130deg,#fff 42%,#f2fbfc)}}
.eyebrow{{font-size:11px;font-weight:800;letter-spacing:.15em;color:var(--cyan);text-transform:uppercase}}h1{{margin:9px 0 4px;font-size:34px;line-height:1.15;letter-spacing:-.04em}}.subtitle{{margin:0;color:var(--muted)}}
.badge{{display:inline-block;margin-top:17px;padding:6px 10px;border-radius:99px;background:#fff0f2;color:#c31e43;font-size:10px;font-weight:800;letter-spacing:.09em;border:1px solid #ffd5dd}}
main{{padding:30px 44px 40px}}section{{margin:0 0 28px}}h2{{font-size:16px;margin:0 0 12px;letter-spacing:-.015em}}.summary{{color:#485368;margin:0}}
.facts{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:20px}}.fact{{padding:13px 14px;border:1px solid var(--line);border-radius:12px;background:#fbfcfe}}.fact span,.metric span{{display:block;color:var(--muted);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em}}.fact b{{display:block;margin-top:4px;font-size:14px;overflow-wrap:anywhere}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:11px}}.metric{{padding:16px;border:1px solid var(--line);border-radius:13px;background:linear-gradient(145deg,#fff,#f8fafc)}}.metric strong{{display:block;margin-top:5px;font-size:28px;letter-spacing:-.04em;color:var(--navy)}}.metric:first-child strong{{color:var(--pink)}}
.callout{{padding:15px 17px;border-left:3px solid var(--cyan);background:#f1fbfc;border-radius:0 10px 10px 0;color:#3d5061}}
table{{width:100%;border-collapse:collapse;font-size:12px}}th{{text-align:left;padding:10px 9px;background:#f4f6fa;color:#5e697c;font-size:10px;text-transform:uppercase;letter-spacing:.06em}}td{{padding:10px 9px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}}tr.champion td:first-child{{font-weight:800;color:#b51d40}}td:last-child{{max-width:270px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:10px;color:#566174}}
.feature-row{{display:grid;grid-template-columns:150px 1fr 55px;align-items:center;gap:12px;margin:10px 0;font-size:12px}}.feature-row span{{overflow-wrap:anywhere}}.feature-row b{{text-align:right;font-variant-numeric:tabular-nums}}.track{{height:8px;border-radius:99px;background:#edf0f5;overflow:hidden}}.track i{{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--pink),#9f52cf,var(--cyan))}}
.footer{{display:flex;justify-content:space-between;gap:15px;padding-top:15px;border-top:1px solid var(--line);color:#7b8494;font-size:10px}}
.actions{{display:flex;justify-content:flex-end;margin:0 0 14px}}button{{border:0;border-radius:9px;padding:10px 15px;background:var(--navy);color:#fff;font-weight:700;cursor:pointer}}
@media(max-width:650px){{.page{{margin:0;padding:0}}.sheet{{border-radius:0}}header,main{{padding:25px 22px}}h1{{font-size:28px}}.facts,.metrics{{grid-template-columns:repeat(2,1fr)}}.feature-row{{grid-template-columns:100px 1fr 45px}}table{{font-size:10px}}th,td{{padding:7px 5px}}}}
@media print{{body{{background:white}}.page{{max-width:none;margin:0;padding:0}}.sheet{{border:0;border-radius:0;box-shadow:none}}.actions{{display:none}}header,main{{padding-left:28px;padding-right:28px}}section{{break-inside:avoid}}}}
</style></head><body><div class="page"><div class="actions"><button onclick="window.print()">Imprimir o guardar como PDF</button></div>
<div class="sheet"><div class="topline"></div><header><div class="eyebrow">TikTok Analytics · PACE</div><h1>Informe ejecutivo</h1>
<p class="subtitle">Clasificación de contenido · generado {escape(str(generated_at))}</p><span class="badge">{data_label}</span></header><main>
<section><h2>Resumen</h2><p class="summary">El modelo seleccionado es <strong>{escape(str(champion))}</strong>. Se eligió con recall como criterio principal y F1 como desempate. Las métricas siguientes se calcularon sobre el conjunto de prueba reservado.</p>
<div class="facts"><div class="fact"><span>Registros</span><b>{_value(data.get('rows', 'N/D'))}</b></div><div class="fact"><span>Objetivo</span><b>{_value(data.get('target', 'N/D'))}</b></div><div class="fact"><span>Clases</span><b>{_value(', '.join(map(str, data.get('classes', []))) or 'N/D')}</b></div><div class="fact"><span>Variables</span><b>{_value(data.get('feature_count', 'N/D'))}</b></div><div class="fact"><span>Validación cruzada</span><b>{_value(data.get('cv_folds', 'N/D'))} pliegues</b></div><div class="fact"><span>Entrenamiento</span><b>{_value(data.get('train_rows', 'N/D'))} filas</b></div><div class="fact"><span>Validación</span><b>{_value(data.get('validation_rows', 'N/D'))} filas</b></div><div class="fact"><span>Prueba</span><b>{_value(data.get('test_rows', 'N/D'))} filas</b></div></div></section>
<section><h2>Rendimiento en prueba</h2><div class="metrics">{metric_cards}</div></section>
<section><h2>Comparación y configuración</h2><div style="overflow-x:auto"><table><thead><tr><th>Modelo</th><th>Recall CV</th><th>F1 CV</th><th>Precisión CV</th><th>Exactitud CV</th><th>Mejores hiperparámetros</th></tr></thead><tbody>{''.join(model_rows)}</tbody></table></div></section>
{f"<section><h2>Variables más influyentes</h2>{''.join(feature_rows)}</section>" if feature_rows else ""}
<section><h2>Lectura ejecutiva</h2><div class="callout">{escape(disclaimer)}</div><p class="summary" style="margin-top:12px">Siguiente paso recomendado: revisar errores y falsos positivos/negativos con el equipo responsable antes de usar predicciones en un flujo operativo.</p></section>
<div class="footer"><span>TikTok Analytics Platform · PACE Pipeline</span><span>Evaluación holdout · Reproducibilidad según semilla configurada</span></div>
</main></div></div></body></html>"""
