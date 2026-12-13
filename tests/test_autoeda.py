"""Unit and integration tests for AutoEDA Copilot. Run: pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import datasets

from autoeda import cleaning_script, detect_task, generate_insights, profile_dataframe, quality_score, run_baselines
from autoeda.profiling import infer_column_type, iqr_outliers
from autoeda.report import build_report

DEMO = Path(__file__).parents[1] / "sample_data" / "customer_churn_messy.csv"


@pytest.fixture(scope="module")
def demo():
    return pd.read_csv(DEMO)


def kinds(profile):
    return {(i.column, i.kind) for i in profile.issues}


# ---------- unit tests ----------
def test_iqr_outliers_known_values():
    s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 100])
    n, lo, hi = iqr_outliers(s)
    assert n == 1 and hi < 100


def test_type_inference():
    assert infer_column_type(pd.Series(range(100))) == "id"
    assert infer_column_type(pd.Series(np.random.default_rng(0).normal(size=100))) == "numeric"
    assert infer_column_type(pd.Series(["a", "b", "c"] * 30)) == "categorical"
    assert infer_column_type(pd.Series(["2024-01-0%d" % (i % 9 + 1) for i in range(50)])) == "datetime"


def test_detect_task():
    assert detect_task(pd.Series([0, 1, 1, 0])) == "classification"
    assert detect_task(pd.Series(["yes", "no"])) == "classification"
    assert detect_task(pd.Series(np.linspace(0, 1, 50))) == "regression"


# ---------- every planted problem in the demo data must be detected ----------
def test_detects_planted_issues(demo):
    p = profile_dataframe(demo, "churn")
    k = kinds(p)
    assert ("monthly_bill_pkr", "missing") in k
    assert ("city", "missing") in k
    assert p.duplicates == 25
    assert ("country", "constant") in k
    assert ("customer_id", "identifier") in k
    assert ("cancellation_fee_paid", "possible data leakage") in k
    assert ("monthly_bill_pkr", "outliers") in k
    assert any(i.kind == "multicollinearity" for i in p.issues)
    assert any(i.kind == "skew" and i.column == "data_usage_gb" for i in p.issues)
    assert 0 <= quality_score(p) < 100


def test_clean_dataset_has_no_high_issues():
    df = datasets.load_wine(as_frame=True).frame
    p = profile_dataframe(df, "target")
    assert not [i for i in p.issues if i.severity == "high"]


def test_cleaning_script_runs_and_fixes(demo, tmp_path):
    p = profile_dataframe(demo, "churn")
    script = cleaning_script(p.issues).replace("your_file.csv", str(DEMO)).replace(
        "cleaned.csv", str(tmp_path / "cleaned.csv"))
    exec(compile(script, "clean_data.py", "exec"), {})
    cleaned = pd.read_csv(tmp_path / "cleaned.csv")
    assert cleaned.duplicated().sum() == 0
    assert "cancellation_fee_paid" not in cleaned.columns
    assert cleaned["monthly_bill_pkr"].isna().sum() == 0


# ---------- modelling ----------
def test_classification_baselines_beat_dummy():
    df = datasets.load_breast_cancer(as_frame=True).frame
    r = run_baselines(df, "target", folds=3)
    lb = r["leaderboard"]
    assert r["task"] == "classification"
    best = lb.iloc[0]
    dummy = lb[lb.model.str.startswith("Baseline")].iloc[0]
    assert best["macro_f1_mean"] > 0.9 > dummy["macro_f1_mean"]
    assert len(r["importance"]) == df.shape[1] - 1


def test_regression_baselines():
    df = datasets.load_diabetes(as_frame=True).frame
    r = run_baselines(df, "target", folds=3)
    assert r["task"] == "regression"
    assert r["leaderboard"].iloc[0]["r2_mean"] > 0.3


def test_leakage_inflates_score(demo):
    """Shows why the leakage check matters: the leaky column makes the model look near-perfect."""
    with_leak = run_baselines(demo.drop_duplicates(), "churn", folds=3)
    no_leak = run_baselines(demo.drop_duplicates().drop(columns=["cancellation_fee_paid"]), "churn", folds=3)
    assert with_leak["leaderboard"].iloc[0]["macro_f1_mean"] > 0.95
    assert no_leak["leaderboard"].iloc[0]["macro_f1_mean"] < 0.9


# ---------- insights and report ----------
def test_offline_insights_and_report(demo):
    p = profile_dataframe(demo, "churn")
    r = run_baselines(demo, "churn", folds=3)
    text, source = generate_insights(p, r)
    assert source == "rule-based" and "rows" in text
    html = build_report(demo, p, quality_score(p), r, text)
    assert "<html>" in html and "Baseline models" in html


def test_llm_failure_falls_back(demo):
    p = profile_dataframe(demo, "churn")
    text, source = generate_insights(p, None, provider="Groq", api_key="invalid-key")
    assert source == "rule-based" and "LLM call failed" in text


def test_edge_cases():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [None, None, None]})
    p = profile_dataframe(df)
    assert p.n_rows == 3 and quality_score(p) <= 100
