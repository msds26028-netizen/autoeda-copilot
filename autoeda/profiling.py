"""Data profiling and data-quality checks used by AutoEDA Copilot."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Issue:
    """One data-quality finding, with a severity and a suggested fix."""
    severity: str  # "high", "medium" or "low"
    column: str
    kind: str
    message: str
    fix_code: str = ""


@dataclass
class Profile:
    n_rows: int
    n_cols: int
    memory_mb: float
    column_types: dict
    missing: pd.DataFrame
    duplicates: int
    numeric_summary: pd.DataFrame
    outliers: pd.DataFrame
    high_correlations: pd.DataFrame
    issues: list = field(default_factory=list)


def infer_column_type(s: pd.Series) -> str:
    """Classify a column as numeric, categorical, datetime, text, boolean or id."""
    n = len(s)
    nunique = s.nunique(dropna=True)
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        if nunique == 2:
            return "boolean"
        if n > 20 and nunique >= 0.95 * n and pd.api.types.is_integer_dtype(s):
            diffs = pd.Series(np.sort(s.dropna().unique())).diff().dropna()
            if len(diffs) and (diffs == 1).mean() > 0.95:
                return "id"
        return "numeric"
    # object / string columns
    non_null = s.dropna().astype(str)
    if len(non_null) == 0:
        return "categorical"
    if nunique > 0.9 * max(len(non_null), 1) and n > 20:
        avg_len = non_null.str.len().mean()
        return "text" if avg_len > 30 else "id"
    sample = non_null.head(50)
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() > 0.9 and not sample.str.fullmatch(r"-?\d+(\.\d+)?").all():
            return "datetime"
    except (TypeError, ValueError):
        pass
    if non_null.str.len().mean() > 50:
        return "text"
    return "categorical"


def iqr_outliers(s: pd.Series) -> tuple[int, float, float]:
    """Count values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR."""
    x = s.dropna()
    if len(x) < 4:
        return 0, np.nan, np.nan
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((x < lo) | (x > hi)).sum()), float(lo), float(hi)


def profile_dataframe(df: pd.DataFrame, target: str | None = None) -> Profile:
    """Run every check and collect issues with ready-to-use pandas fixes."""
    types = {c: infer_column_type(df[c]) for c in df.columns}
    issues: list[Issue] = []

    # Missing values
    miss = df.isna().sum()
    missing = (pd.DataFrame({"missing": miss, "percent": (miss / max(len(df), 1) * 100).round(2)})
               .query("missing > 0").sort_values("percent", ascending=False))
    for col, row in missing.iterrows():
        pct = row["percent"]
        if pct >= 50:
            issues.append(Issue("high", col, "missing",
                                f"{pct:.1f}% of values are missing; consider dropping the column.",
                                f"df = df.drop(columns=['{col}'])"))
        elif types[col] == "numeric":
            issues.append(Issue("medium" if pct >= 5 else "low", col, "missing",
                                f"{pct:.1f}% missing; median imputation is robust to outliers.",
                                f"df['{col}'] = df['{col}'].fillna(df['{col}'].median())"))
        else:
            issues.append(Issue("medium" if pct >= 5 else "low", col, "missing",
                                f"{pct:.1f}% missing; fill with the most frequent value or 'Unknown'.",
                                f"df['{col}'] = df['{col}'].fillna('Unknown')"))

    # Duplicates
    dups = int(df.duplicated().sum())
    if dups:
        issues.append(Issue("medium", "(all)", "duplicates",
                            f"{dups} fully duplicated rows found.", "df = df.drop_duplicates()"))

    # Constant and ID-like columns
    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:
            issues.append(Issue("medium", col, "constant",
                                "Column has a single value and carries no information.",
                                f"df = df.drop(columns=['{col}'])"))
        elif types[col] == "id" and col != target:
            issues.append(Issue("low", col, "identifier",
                                "Looks like an ID column; exclude it from model features.",
                                f"df = df.drop(columns=['{col}'])"))

    # Numeric summary and outliers (IQR rule)
    num_cols = [c for c, t in types.items() if t == "numeric"]
    numeric_summary = df[num_cols].describe().T if num_cols else pd.DataFrame()
    if num_cols:
        numeric_summary["skew"] = df[num_cols].skew()
    out_rows = []
    for col in num_cols:
        n_out, lo, hi = iqr_outliers(df[col])
        out_rows.append({"column": col, "outliers": n_out,
                         "percent": round(n_out / max(df[col].notna().sum(), 1) * 100, 2),
                         "lower_fence": lo, "upper_fence": hi})
        x = df[col].dropna()
        far = int(((x < lo - 1.5 * (hi - lo) / 4) | (x > hi + 1.5 * (hi - lo) / 4)).sum()) if n_out else 0
        if n_out and (n_out / max(len(x), 1) > 0.01 or far):
            issues.append(Issue("low", col, "outliers",
                                f"{n_out} values outside the IQR fences [{lo:.3g}, {hi:.3g}]; "
                                "cap them or check for data-entry errors.",
                                f"df['{col}'] = df['{col}'].clip({lo:.6g}, {hi:.6g})"))
        if col in numeric_summary.index and abs(numeric_summary.loc[col, "skew"]) > 2 and df[col].min() >= 0:
            issues.append(Issue("low", col, "skew",
                                f"Strongly right-skewed (skew = {numeric_summary.loc[col, 'skew']:.2f}); "
                                "a log transform may help linear models.",
                                f"df['{col}_log'] = np.log1p(df['{col}'])"))
    outliers = pd.DataFrame(out_rows)

    # High correlations between numeric features (multicollinearity)
    high = []
    feats = [c for c in num_cols if c != target]
    if len(feats) >= 2:
        corr = df[feats].corr(method="spearman").abs()  # rank-based: robust to outliers
        for i, a in enumerate(feats):
            for b in feats[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and v >= 0.9:
                    high.append({"feature_a": a, "feature_b": b, "abs_corr": round(float(v), 3)})
    high_correlations = pd.DataFrame(high)
    for _, r in high_correlations.iterrows():
        issues.append(Issue("low", f"{r.feature_a} / {r.feature_b}", "multicollinearity",
                            f"Spearman |rho| = {r.abs_corr}; keep one of the two for linear models.",
                            f"df = df.drop(columns=['{r.feature_b}'])"))

    # Mixed types inside object columns (e.g. numbers stored as text)
    for col in df.columns:
        if df[col].dtype == object:
            as_num = pd.to_numeric(df[col], errors="coerce")
            share = as_num.notna().mean()
            if 0.8 <= share < 1 and df[col].notna().mean() > 0:
                issues.append(Issue("medium", col, "mixed types",
                                    f"{share:.0%} of values are numbers stored as text.",
                                    f"df['{col}'] = pd.to_numeric(df['{col}'], errors='coerce')"))

    if target is not None and target in df.columns:
        issues.extend(target_checks(df, target, types))

    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: order[i.severity])
    return Profile(len(df), df.shape[1], round(df.memory_usage(deep=True).sum() / 1e6, 3), types,
                   missing, dups, numeric_summary, outliers, high_correlations, issues)


def target_checks(df: pd.DataFrame, target: str, types: dict) -> list[Issue]:
    """Data-leakage and class-imbalance checks relative to the target column."""
    issues: list[Issue] = []
    y = df[target]
    if y.isna().any():
        issues.append(Issue("high", target, "target missing",
                            f"{int(y.isna().sum())} rows have no target value; drop them before training.",
                            f"df = df.dropna(subset=['{target}'])"))
    task = detect_task(y)
    if task == "classification":
        share = y.value_counts(normalize=True)
        if len(share) >= 2 and share.min() < 0.1:
            issues.append(Issue("medium", target, "class imbalance",
                                f"Smallest class is only {share.min():.1%} of rows; use stratified splits, "
                                "class weights and macro-F1 instead of accuracy.",
                                "model = RandomForestClassifier(class_weight='balanced')"))
    # Leakage: a single feature that on its own predicts the target almost perfectly.
    # Each feature is tested alone with a depth-3 decision tree and 3-fold cross-validation.
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    data = df.dropna(subset=[target])
    if len(data) > 5000:
        data = data.sample(5000, random_state=0)
    yy = data[target]
    if task == "classification":
        yy = pd.Series(pd.factorize(yy.astype(str))[0], index=yy.index)
        est, metric, cut = DecisionTreeClassifier(max_depth=3, random_state=0), "f1_macro", 0.97
    else:
        est, metric, cut = DecisionTreeRegressor(max_depth=3, random_state=0), "r2", 0.97
    for col in [c for c in df.columns if c != target][:60]:
        if types.get(col) in ("id", "text", "datetime"):
            continue
        x = data[col]
        if x.nunique(dropna=True) <= 1:
            continue
        if pd.api.types.is_numeric_dtype(x):
            X1 = x.fillna(x.median()).to_frame()
        else:
            X1 = pd.Series(pd.factorize(x.astype(str))[0], index=x.index).to_frame()
        try:
            score = cross_val_score(est, X1, yy, cv=3, scoring=metric).mean()
        except ValueError:
            continue
        if score >= cut:
            issues.append(Issue("high", col, "possible data leakage",
                                f"This single column predicts the target with {metric} = {score:.3f}; it may "
                                "contain the answer (e.g. recorded after the outcome).",
                                f"df = df.drop(columns=['{col}'])"))
    return issues


def detect_task(y: pd.Series) -> str:
    """Return 'classification' or 'regression' for a target column."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    n_unique = y.nunique(dropna=True)
    if n_unique <= 15 and (y.dropna() == y.dropna().round()).all():
        return "classification"
    return "regression"


def cleaning_script(issues: list[Issue]) -> str:
    """Combine every suggested fix into one runnable pandas script.
    Column drops run first, and later fixes for a dropped column are skipped."""
    import re
    lines = ["import numpy as np", "import pandas as pd", "", "df = pd.read_csv('your_file.csv')", ""]
    fixes = [i for i in issues if i.fix_code and not i.fix_code.startswith("model =")]
    drops = [i for i in fixes if "drop(columns" in i.fix_code]
    others = [i for i in fixes if i not in drops]
    dropped, seen = set(), set()
    for i in drops + others:
        cols = set(re.findall(r"\['([^']+)'\]", i.fix_code))
        if i in others and cols & dropped:
            continue
        if i.fix_code in seen:
            continue
        lines.append(f"# [{i.severity}] {i.kind}: {i.column}")
        lines.append(i.fix_code)
        seen.add(i.fix_code)
        if i in drops:
            dropped |= cols
    lines += ["", "df.to_csv('cleaned.csv', index=False)"]
    return "\n".join(lines)


def quality_score(p: Profile) -> int:
    """0-100 data-quality score: starts at 100 and subtracts per issue severity."""
    penalty = {"high": 15, "medium": 6, "low": 2}
    return max(0, 100 - sum(penalty[i.severity] for i in p.issues))
