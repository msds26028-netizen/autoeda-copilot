# 📊 AutoEDA Copilot

**An AI-based data science tool that audits, explores and models any CSV file in under a minute.**

Term Project, Option 2 (AI-Based Data Science Tool), *Tools and Techniques for Data Science*, ITU Lahore
Author: **Junaid Shabir (MSDS26028)**

---

## Why this tool?

Data scientists spend most of their time on the first hour of every project: checking missing values, outliers,
duplicates and leakage, then training a quick baseline to see whether the data is useful at all. AutoEDA Copilot
automates that first hour and explains the results in plain language.

## Features

| Area | What it does |
|---|---|
| **Smart type detection** | Classifies every column as numeric, categorical, boolean, datetime, text or ID |
| **Data-quality audit** | Missing values, duplicates, constant columns, ID columns, numbers stored as text |
| **Outliers** | IQR rule (Q1 − 1.5·IQR, Q3 + 1.5·IQR), plus extreme values beyond 3·IQR |
| **Skew and multicollinearity** | Skewness with log-transform suggestions; Spearman \|ρ\| ≥ 0.9 feature pairs |
| **Data-leakage detection** | Each feature is tested **alone** with a depth-3 decision tree and 3-fold CV; a feature that predicts the target with score ≥ 0.97 is flagged |
| **Class imbalance** | Warns when the smallest class is < 10% and recommends macro-F1 and class weights |
| **Cleaning script** | Generates a runnable pandas script that fixes every issue (drops run first, so it never breaks) |
| **Quality score** | 0-100 score from issue severities |
| **EDA charts** | Interactive histograms with box plots, bar charts and a correlation heatmap (Plotly) |
| **Baseline AutoML** | Auto-detects classification or regression and compares 4 models plus a naive baseline with (stratified) k-fold CV; flagged leakage/ID columns are excluded by default |
| **Explainability** | Permutation feature importance for the best model |
| **AI insights** | An LLM (Google Gemini or Groq Llama 3.3) writes key findings, risks and next steps; only a numeric summary is sent, never raw rows. Without a key, an offline rule-based writer is used |
| **HTML report** | One-click, self-contained report to share |

## Quick start

```bash
git clone https://github.com/<your-username>/autoeda-copilot.git
cd autoeda-copilot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Try the built-in **Customer churn (messy demo)** dataset, or upload your own CSV.

### Optional: AI insights
Get a free API key from [Google AI Studio](https://aistudio.google.com/) (Gemini) or [Groq](https://console.groq.com/),
choose the provider in the sidebar and paste the key. The key is used only in your session.

## Running the tests

```bash
pytest -q
```

14 automated tests cover:
- unit tests for IQR outliers, type inference and task detection
- **detection of every problem planted in the demo dataset** (missing values, duplicates, constant, ID,
  leakage, outliers, skew, multicollinearity)
- the generated cleaning script runs end-to-end and actually fixes the data
- baselines beat the naive model on real datasets (breast cancer, diabetes)
- a leakage experiment showing that the leaky column inflates macro-F1 above 0.95, and the score falls to a
  realistic level once it is removed
- LLM failure falls back to offline insights
- full UI tests with Streamlit's `AppTest` (load, train, generate insights, switch datasets)

## Sample data

`sample_data/customer_churn_messy.csv` is **synthetic** data, made by `sample_data/make_demo.py` with known
problems planted on purpose (8% missing bills, 25 duplicate rows, data-entry errors, a constant column, an ID
column, a near-duplicate feature and a leakage column, `cancellation_fee_paid`). Built-in scikit-learn datasets
(breast cancer, wine, diabetes) are also available offline.

## Project structure

```
autoeda-copilot/
├── app.py                  # Streamlit user interface
├── autoeda/
│   ├── profiling.py        # type detection, quality checks, leakage, cleaning script, score
│   ├── modeling.py         # cross-validated baseline models + permutation importance
│   ├── insights.py         # LLM (Gemini / Groq) and offline insight writers
│   └── report.py           # HTML report export
├── sample_data/            # messy demo dataset and its generator
├── tests/                  # pytest unit, integration and UI tests
└── requirements.txt
```

## Tech stack
Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · Gemini / Groq LLM APIs · pytest

## Roadmap
- Time-series checks (trend, seasonality, date gaps)
- SHAP explanations and hyperparameter tuning
- Natural-language Q&A over the dataset

## License
MIT
