"""Plain-language insights: an LLM writes them when an API key is given,
otherwise a rule-based writer produces them offline."""
from __future__ import annotations

import json
import os

import requests

from .profiling import Profile


def facts_from(profile: Profile, model_result: dict | None) -> dict:
    """Compact, numbers-only summary that is sent to the LLM (never the raw data)."""
    facts = {
        "rows": profile.n_rows, "columns": profile.n_cols,
        "column_types": profile.column_types,
        "duplicate_rows": profile.duplicates,
        "missing_percent": profile.missing["percent"].to_dict() if len(profile.missing) else {},
        "issues": [{"severity": i.severity, "column": i.column, "kind": i.kind, "message": i.message}
                   for i in profile.issues[:25]],
    }
    if model_result:
        lb = model_result["leaderboard"]
        facts["model"] = {
            "task": model_result["task"], "primary_metric": model_result["primary_metric"],
            "leaderboard": lb.round(4).to_dict(orient="records"),
            "top_features": model_result["importance"].head(8).round(4).to_dict(orient="records"),
        }
    return facts


def rule_based_insights(profile: Profile, model_result: dict | None) -> str:
    out = [f"- The dataset has **{profile.n_rows:,} rows and {profile.n_cols} columns**."]
    high = [i for i in profile.issues if i.severity == "high"]
    if high:
        out.append(f"- **{len(high)} high-severity issue(s)** need attention first: "
                   + "; ".join(f"`{i.column}` ({i.kind})" for i in high[:5]) + ".")
    else:
        out.append("- No high-severity data-quality issues were found.")
    if len(profile.missing):
        worst = profile.missing.index[0]
        out.append(f"- Most missing values are in `{worst}` ({profile.missing.iloc[0]['percent']}%).")
    if profile.duplicates:
        out.append(f"- {profile.duplicates} duplicate rows should be removed before modelling.")
    if len(profile.outliers) and profile.outliers["outliers"].sum():
        top = profile.outliers.sort_values("outliers", ascending=False).iloc[0]
        out.append(f"- `{top['column']}` has the most IQR outliers ({int(top['outliers'])}).")
    if model_result:
        lb = model_result["leaderboard"]
        m = model_result["primary_metric"]
        best = lb.iloc[0]
        base = lb[lb["model"].str.startswith("Baseline")].iloc[0]
        out.append(f"- Task detected: **{model_result['task']}**. Best model: **{best['model']}** with "
                   f"{m} = {best[f'{m}_mean']:.3f} ± {best[f'{m}_std']:.3f} "
                   f"({model_result['folds']}-fold CV), versus {base[f'{m}_mean']:.3f} for the naive baseline.")
        feats = model_result["importance"].head(3)["feature"].tolist()
        out.append(f"- The most influential features are: {', '.join(f'`{f}`' for f in feats)}.")
    return "\n".join(out)


PROMPT = ("You are a senior data scientist. Using ONLY the JSON facts below about a dataset, write a short "
          "report in Markdown with three headings: 'Key findings', 'Data quality risks', 'Recommended next "
          "steps'. Use bullet points, cite exact numbers from the facts, do not invent columns or values, and "
          "keep it under 250 words.\n\nFACTS:\n")


def llm_insights(facts: dict, provider: str, api_key: str, timeout: int = 60) -> str:
    """Call Google Gemini or Groq with the facts and return Markdown text."""
    prompt = PROMPT + json.dumps(facts, default=str)[:12000]
    if provider == "Gemini":
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               "gemini-2.0-flash:generateContent")
        r = requests.post(url, params={"key": api_key}, timeout=timeout,
                          json={"contents": [{"parts": [{"text": prompt}]}]})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    if provider == "Groq":
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {api_key}"},
                          json={"model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
                                "messages": [{"role": "user", "content": prompt}], "temperature": 0.2})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    raise ValueError(f"Unknown provider: {provider}")


def generate_insights(profile: Profile, model_result: dict | None,
                      provider: str | None = None, api_key: str | None = None) -> tuple[str, str]:
    """Return (markdown, source). Falls back to rule-based text if the LLM call fails."""
    if provider and api_key:
        try:
            return llm_insights(facts_from(profile, model_result), provider, api_key), f"{provider} LLM"
        except Exception as e:  # network error, bad key, quota
            text = rule_based_insights(profile, model_result)
            return text + f"\n\n_(LLM call failed: {type(e).__name__}; showing offline insights.)_", "rule-based"
    return rule_based_insights(profile, model_result), "rule-based"
