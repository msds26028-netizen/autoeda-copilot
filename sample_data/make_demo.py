"""Generates customer_churn_messy.csv: a synthetic (clearly fake) dataset with
planted problems so every AutoEDA check can be demonstrated."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1500
tenure = rng.integers(1, 72, n)
monthly = np.round(rng.normal(3500, 900, n).clip(800), 0)
complaints = rng.poisson(1.2, n)
contract = rng.choice(["Monthly", "Yearly", "Two-year"], n, p=[0.55, 0.3, 0.15])
city = rng.choice(["Lahore", "Karachi", "Islamabad", "Faisalabad", "Multan"], n)
logit = -1.2 + 0.6 * complaints - 0.04 * tenure + 0.0003 * (monthly - 3500) + (contract == "Monthly") * 1.1
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "customer_id": np.arange(100001, 100001 + n),
    "city": city,
    "contract": contract,
    "tenure_months": tenure,
    "monthly_bill_pkr": monthly,
    "yearly_bill_pkr": monthly * 12 + rng.normal(0, 50, n),        # multicollinearity
    "data_usage_gb": np.round(rng.lognormal(2.5, 0.9, n), 2),      # skewed with outliers
    "complaints_last_6m": complaints,
    "country": "Pakistan",                                        # constant column
    "cancellation_fee_paid": churn * rng.integers(500, 2000, n),  # leakage: only churners pay
    "churn": churn,
})
miss = rng.random(n)
df.loc[miss < 0.08, "monthly_bill_pkr"] = np.nan
df.loc[rng.random(n) < 0.12, "city"] = np.nan
df.loc[rng.choice(n, 6, replace=False), "monthly_bill_pkr"] = 95000                    # entry errors
df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)                 # duplicates
df.to_csv("customer_churn_messy.csv", index=False)
print(df.shape, df["churn"].mean().round(3))
