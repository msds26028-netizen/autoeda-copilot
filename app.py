"""AutoEDA Copilot - Streamlit app.
Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import datasets

from autoeda import cleaning_script, generate_insights, profile_dataframe, quality_score, run_baselines
from autoeda.report import build_report

st.set_page_config(page_title="AutoEDA Copilot", page_icon="📊", layout="wide")
SAMPLES = Path(__file__).parent / "sample_data"


@st.cache_data
def load_builtin(name: str) -> pd.DataFrame:
    if name == "Customer churn (messy demo)":
        return pd.read_csv(SAMPLES / "customer_churn_messy.csv")
    loader = {"Breast cancer (classification)": datasets.load_breast_cancer,
              "Wine (classification)": datasets.load_wine,
              "Diabetes progression (regression)": datasets.load_diabetes}[name]
    d = loader(as_frame=True)
    return d.frame


st.title("📊 AutoEDA Copilot")
st.caption("Upload any CSV and get a data-quality audit, EDA charts, leakage checks, a ready-to-run "
           "cleaning script, a baseline ML leaderboard and AI-written insights in under a minute.")

with st.sidebar:
    st.header("1. Data")
    up = st.file_uploader("Upload a CSV file", type=["csv"])
    sample = st.selectbox("...or try a sample dataset",
                          ["Customer churn (messy demo)", "Breast cancer (classification)",
                           "Wine (classification)", "Diabetes progression (regression)"])
    st.header("2. AI insights (optional)")
    provider = st.selectbox("LLM provider", ["None (offline insights)", "Gemini", "Groq"])
    api_key = st.text_input("API key", type="password",
                            help="Used only for this session to send a numeric summary (never raw rows).")
    st.markdown("---")
    st.caption("Built by Junaid Shabir (MSDS26028), ITU Lahore")

try:
    df = pd.read_csv(up) if up is not None else load_builtin(sample)
except Exception as e:  # malformed CSV
    st.error(f"Could not read the file: {e}")
    st.stop()

if df.empty or df.shape[1] < 2:
    st.warning("The file needs at least one row and two columns.")
    st.stop()

default_target = df.columns[-1]
target = st.selectbox("Target column (what you want to predict), optional",
                      ["(none)"] + list(df.columns), index=list(df.columns).index(default_target) + 1)
target = None if target == "(none)" else target

profile = profile_dataframe(df, target)
score = quality_score(profile)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{profile.n_rows:,}")
c2.metric("Columns", profile.n_cols)
c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
c4.metric("Duplicate rows", profile.duplicates)
c5.metric("Data-quality score", f"{score}/100")

tabs = st.tabs(["🔎 Overview", "⚠️ Data quality", "📈 Distributions", "🔗 Correlations",
                "🤖 Baseline models", "🧠 AI insights", "📄 Report"])

with tabs[0]:
    st.subheader("Preview")
    st.dataframe(df.head(20), width="stretch")
    st.subheader("Detected column types")
    st.dataframe(pd.DataFrame({"type": profile.column_types,
                               "unique values": df.nunique(),
                               "pandas dtype": df.dtypes.astype(str)}), width="stretch")

with tabs[1]:
    st.subheader(f"{len(profile.issues)} issues found")
    if profile.issues:
        st.dataframe(pd.DataFrame([vars(i) for i in profile.issues])
                     [["severity", "column", "kind", "message"]], width="stretch")
        st.subheader("Auto-generated cleaning script")
        script = cleaning_script(profile.issues)
        st.code(script, language="python")
        st.download_button("Download cleaning script", script, "clean_data.py")
    else:
        st.success("No issues found.")
    if len(profile.missing):
        st.subheader("Missing values by column")
        st.plotly_chart(px.bar(profile.missing.reset_index(), x="index", y="percent",
                               labels={"index": "column", "percent": "% missing"}), width="stretch")

with tabs[2]:
    num_cols = [c for c, t in profile.column_types.items() if t == "numeric"]
    cat_cols = [c for c, t in profile.column_types.items() if t in ("categorical", "boolean")]
    if num_cols:
        col = st.selectbox("Numeric column", num_cols)
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(df, x=col, color=target if target in cat_cols else None,
                                    marginal="box", nbins=40), width="stretch")
        a.caption("Histogram with box plot: dots beyond the whiskers are IQR outliers.")
        if len(profile.outliers):
            b.dataframe(profile.outliers, width="stretch")
    if cat_cols:
        col = st.selectbox("Categorical column", cat_cols)
        vc = df[col].astype(str).value_counts().head(20).reset_index()
        vc.columns = [col, "count"]
        st.plotly_chart(px.bar(vc, x=col, y="count"), width="stretch")

with tabs[3]:
    num_cols = [c for c, t in profile.column_types.items() if t == "numeric"]
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  aspect="auto"), width="stretch")
        if len(profile.high_correlations):
            st.warning("Highly correlated feature pairs (|r| ≥ 0.9):")
            st.dataframe(profile.high_correlations, width="stretch")
    else:
        st.info("At least two numeric columns are needed for a correlation matrix.")

if "model_result" not in st.session_state:
    st.session_state.model_result = None
    st.session_state.model_key = None
model_key = (up.name if up is not None else sample, target, df.shape)

with tabs[4]:
    if not target:
        st.info("Choose a target column above to train baseline models.")
    else:
        st.write("Trains four models with k-fold cross-validation (stratified for classification) and "
                 "compares them against a naive baseline.")
        flagged = sorted({i.column for i in profile.issues
                          if i.kind in ("possible data leakage", "identifier", "constant")})
        exclude = st.multiselect("Columns to exclude from the models (pre-selected: leakage, ID and constant "
                                 "columns flagged above)", [c for c in df.columns if c != target], default=flagged)
        model_key = model_key + (tuple(exclude),)
        if st.session_state.model_key != model_key:
            st.session_state.model_result = None
        if st.button("Train baseline models", type="primary"):
            with st.spinner("Cross-validating models..."):
                try:
                    st.session_state.model_result = run_baselines(df, target, exclude=exclude)
                    st.session_state.model_key = model_key
                except Exception as e:
                    st.error(f"Modelling failed: {e}")
        res = st.session_state.model_result
        if res:
            m = res["primary_metric"]
            st.success(f"Task: **{res['task']}** · best model: **{res['best_model']}** · "
                       f"{res['folds']}-fold CV on {res['n_rows_used']:,} rows")
            st.dataframe(res["leaderboard"].round(4), width="stretch")
            top = res["leaderboard"].iloc[0]
            if top[f"{m}_mean"] > 0.98:
                st.warning("A near-perfect score usually means data leakage. Check the excluded columns.")
            st.plotly_chart(px.bar(res["leaderboard"], x="model", y=f"{m}_mean", error_y=f"{m}_std",
                                   labels={f"{m}_mean": m}), width="stretch")
            st.subheader("Permutation feature importance (best model)")
            st.plotly_chart(px.bar(res["importance"].head(15), x="importance", y="feature", orientation="h",
                                   error_x="std").update_yaxes(autorange="reversed"), width="stretch")

with tabs[5]:
    use_llm = provider != "None (offline insights)" and api_key
    if st.button("Generate insights", type="primary"):
        with st.spinner("Writing insights..."):
            text, source = generate_insights(profile, st.session_state.model_result,
                                             provider if use_llm else None, api_key if use_llm else None)
        st.session_state.insights = (text, source)
    if st.session_state.get("insights"):
        text, source = st.session_state.insights
        st.caption(f"Source: {source}")
        st.markdown(text)

with tabs[6]:
    ins = st.session_state.get("insights", (None, None))[0]
    html = build_report(df, profile, score, st.session_state.model_result, ins)
    st.download_button("Download full HTML report", html, "autoeda_report.html", mime="text/html")
    st.caption("A self-contained report you can share or attach to an assignment.")
