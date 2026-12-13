"""Self-contained HTML report export."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from .profiling import Profile, cleaning_script

CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:30px auto;color:#1a1d23}
h1{color:#10294f}h2{border-bottom:2px solid #e3e9f4;padding-bottom:4px;color:#10294f}
table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #ccd;padding:4px 8px}
th{background:#e3e9f4}.high{color:#b23a3a;font-weight:bold}.medium{color:#9a6b00}.low{color:#555}
pre{background:#f3f5f9;padding:10px;overflow-x:auto}.kpi{display:inline-block;margin-right:24px}"""


def _md_to_html(md: str) -> str:
    out = []
    for line in md.splitlines():
        t = html.escape(line)
        t = t.replace("**", "")
        if line.startswith("#"):
            out.append(f"<h3>{t.lstrip('#').strip()}</h3>")
        elif line.strip().startswith(("-", "*")):
            out.append(f"<li>{t.strip()[1:].strip()}</li>")
        elif line.strip():
            out.append(f"<p>{t}</p>")
    return "\n".join(out)


def build_report(df: pd.DataFrame, p: Profile, score: int, model_result: dict | None,
                 insights: str | None) -> str:
    parts = [f"<html><head><meta charset='utf-8'><title>AutoEDA report</title><style>{CSS}</style></head><body>",
             "<h1>AutoEDA Copilot report</h1>",
             f"<p>Generated {datetime.now():%Y-%m-%d %H:%M}</p>",
             f"<div><span class='kpi'><b>Rows</b> {p.n_rows:,}</span><span class='kpi'><b>Columns</b> {p.n_cols}"
             f"</span><span class='kpi'><b>Duplicates</b> {p.duplicates}</span>"
             f"<span class='kpi'><b>Quality score</b> {score}/100</span></div>",
             "<h2>Column types</h2>",
             pd.DataFrame({"type": p.column_types}).to_html()]
    parts.append("<h2>Data-quality issues</h2>")
    if p.issues:
        rows = "".join(f"<tr><td class='{i.severity}'>{i.severity}</td><td>{html.escape(str(i.column))}</td>"
                       f"<td>{i.kind}</td><td>{html.escape(i.message)}</td></tr>" for i in p.issues)
        parts.append(f"<table><tr><th>Severity</th><th>Column</th><th>Issue</th><th>Detail</th></tr>{rows}</table>")
        parts.append(f"<h3>Cleaning script</h3><pre>{html.escape(cleaning_script(p.issues))}</pre>")
    else:
        parts.append("<p>No issues found.</p>")
    if len(p.numeric_summary):
        parts += ["<h2>Numeric summary</h2>", p.numeric_summary.round(3).to_html()]
    if len(p.outliers):
        parts += ["<h2>Outliers (IQR rule)</h2>", p.outliers.round(3).to_html(index=False)]
    if model_result:
        parts += [f"<h2>Baseline models ({model_result['task']}, {model_result['folds']}-fold CV)</h2>",
                  model_result["leaderboard"].round(4).to_html(index=False),
                  "<h3>Top features (permutation importance)</h3>",
                  model_result["importance"].head(10).round(4).to_html(index=False)]
    if insights:
        parts += ["<h2>Insights</h2>", _md_to_html(insights)]
    parts.append("</body></html>")
    return "\n".join(parts)
