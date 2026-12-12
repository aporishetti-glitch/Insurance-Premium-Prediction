"""
AI-Based Insurance Premium Cost Prediction System
Task: AI-ML-013

Run:  python train_model.py
Output: charts/ folder (all graphs), model files (.joblib), results.csv
"""

import os
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join("charts", name), dpi=150)
    plt.close()


# ---------------------------------------------------------------
# STEP 1: DATA LOADING
# ---------------------------------------------------------------
print("\n=== STEP 1: DATA LOADING ===")
df = pd.read_csv("insurance.csv")
# The dataset calls the target "expenses"; the task calls it "charges"
if "expenses" in df.columns:
    df = df.rename(columns={"expenses": "charges"})

print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary statistics:\n", df[["age", "bmi", "children", "charges"]].describe())

# ---------------------------------------------------------------
# STEP 2: DATA PREPROCESSING
# ---------------------------------------------------------------
print("\n=== STEP 2: DATA PREPROCESSING ===")
# Missing values: median for numeric columns
for col in ["age", "bmi", "children", "charges"]:
    df[col] = df[col].fillna(df[col].median())
# Missing values: mode for categorical columns
for col in ["sex", "smoker", "region"]:
    df[col] = df[col].fillna(df[col].mode()[0])

# Outlier trimming on BMI only (1st to 99th percentile)
low, high = df["bmi"].quantile(0.01), df["bmi"].quantile(0.99)
before = len(df)
df = df[(df["bmi"] >= low) & (df["bmi"] <= high)].reset_index(drop=True)
print(f"BMI outlier trimming: {before} -> {len(df)} rows")

# Keep a copy for EDA plots (readable labels)
eda = df.copy()

# Encoding
df["sex"] = (df["sex"] == "male").astype(int)          # binary
df["smoker"] = (df["smoker"] == "yes").astype(int)     # binary
df = pd.get_dummies(df, columns=["region"], dtype=int)  # one-hot

# ---------------------------------------------------------------
# STEP 3: FEATURE ENGINEERING
# ---------------------------------------------------------------
print("\n=== STEP 3: FEATURE ENGINEERING ===")
df["bmi_smoker"] = df["bmi"] * df["smoker"]
df["obese"] = (df["bmi"] >= 30).astype(int)
df["obese_smoker"] = df["obese"] * df["smoker"]
df["age_smoker"] = df["age"] * df["smoker"]
df["age2"] = df["age"] ** 2
print("New features: bmi_smoker, obese, obese_smoker, age_smoker, age2")

# ---------------------------------------------------------------
# STEP 4: EDA VISUALIZATION
# ---------------------------------------------------------------
print("\n=== STEP 4: EDA VISUALIZATION ===")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.histplot(eda["age"], kde=True, ax=axes[0, 0], color="#2a9d8f")
axes[0, 0].set_title("Age Distribution")
sns.histplot(eda["bmi"], kde=True, ax=axes[0, 1], color="#e9c46a")
axes[0, 1].set_title("BMI Distribution")
sns.countplot(x="children", data=eda, ax=axes[1, 0], color="#f4a261")
axes[1, 0].set_title("Number of Children")
sns.histplot(eda["charges"], kde=True, ax=axes[1, 1], color="#e76f51")
axes[1, 1].set_title("Charges Distribution (right-skewed)")
save_fig("01_distributions.png")

plt.figure(figsize=(8, 5))
sns.boxplot(x="smoker", y="charges", data=eda, palette="Set2")
plt.title("Smoker vs Charges")
save_fig("02_smoker_analysis.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(x="age", y="charges", hue="smoker", data=eda, alpha=0.7)
plt.title("Age vs Charges")
save_fig("03_age_vs_charges.png")

plt.figure(figsize=(8, 5))
sns.barplot(x="region", y="charges", data=eda, palette="viridis")
plt.title("Average Charges by Region")
save_fig("04_region_analysis.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(x="bmi", y="charges", hue="smoker", data=eda, alpha=0.7)
plt.title("BMI vs Charges")
save_fig("05_bmi_vs_charges.png")

plt.figure(figsize=(12, 9))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 6})
plt.title("Correlation Heatmap")
save_fig("06_correlation_heatmap.png")
print("EDA charts saved in charts/ folder")

# ---------------------------------------------------------------
# STEP 5: DATA PARTITIONING + LOG TRANSFORM + SCALING
# ---------------------------------------------------------------
print("\n=== STEP 5: PARTITIONING, LOG TRANSFORM, SCALING ===")
X = df.drop(columns=["charges"])
y_raw = df["charges"]
y = np.log1p(y_raw)  # fixes right-skew

feature_columns = list(X.columns)

X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
    X, y, y_raw, test_size=0.20, random_state=RANDOM_STATE
)

scaler = StandardScaler()  # fit ONLY on training data (no data leakage)
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_columns)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_columns)
print("Train:", X_train_s.shape, " Test:", X_test_s.shape)

# ---------------------------------------------------------------
# STEP 6: MODEL TRAINING
# ---------------------------------------------------------------
print("\n=== STEP 6: MODEL TRAINING ===")

xgb_search = RandomizedSearchCV(
    XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions={
        "n_estimators": randint(100, 500),
        "max_depth": randint(2, 6),
        "learning_rate": uniform(0.01, 0.15),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "min_child_weight": randint(1, 8),
    },
    n_iter=20, cv=5, scoring="r2", random_state=RANDOM_STATE, n_jobs=-1,
)
rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions={
        "n_estimators": randint(100, 400),
        "max_depth": randint(3, 12),
        "min_samples_split": randint(2, 12),
        "min_samples_leaf": randint(1, 8),
        "max_features": ["sqrt", "log2", 0.7, 1.0],
    },
    n_iter=15, cv=5, scoring="r2", random_state=RANDOM_STATE, n_jobs=-1,
)

print("Tuning XGBoost (RandomizedSearchCV, 5-fold)...")
xgb_search.fit(X_train_s, y_train)
print("Best XGBoost params:", xgb_search.best_params_)

print("Tuning Random Forest (RandomizedSearchCV, 5-fold)...")
rf_search.fit(X_train_s, y_train)
print("Best Random Forest params:", rf_search.best_params_)

models = {
    "XGBoost": xgb_search.best_estimator_,
    "Random Forest": rf_search.best_estimator_,
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.001, max_iter=10000),
}
models["Ridge"].fit(X_train_s, y_train)
models["Lasso"].fit(X_train_s, y_train)

# 5-fold cross validation on the log-transformed target
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_s, y_train, cv=5, scoring="r2")
    cv_results[name] = (scores.mean(), scores.std())
    print(f"{name}: CV R2 = {scores.mean():.4f} +/- {scores.std():.4f}")

# ---------------------------------------------------------------
# STEP 7: EVALUATION (in dollars)
# ---------------------------------------------------------------
print("\n=== STEP 7: EVALUATION ===")
rows = []
predictions = {}
for name, model in models.items():
    pred = np.expm1(model.predict(X_test_s))  # back to dollars
    predictions[name] = pred
    actual = y_test_raw.values
    rel_err = np.abs(pred - actual) / actual
    rows.append({
        "Model": name,
        "R2": r2_score(actual, pred),
        "RMSE ($)": np.sqrt(mean_squared_error(actual, pred)),
        "MAE ($)": mean_absolute_error(actual, pred),
        "Within 10% (%)": (rel_err <= 0.10).mean() * 100,
        "Within 20% (%)": (rel_err <= 0.20).mean() * 100,
        "CV R2 mean": cv_results[name][0],
        "CV R2 std": cv_results[name][1],
    })

results = pd.DataFrame(rows).round(4)
print(results.to_string(index=False))
results.to_csv("results.csv", index=False)

best_row = results.sort_values("R2", ascending=False).iloc[0]
best_name = best_row["Model"]
best_model = models[best_name]
best_pred = predictions[best_name]
print(f"\nBEST MODEL: {best_name}  (R2 = {best_row['R2']:.4f})")
if best_row["R2"] >= 0.85:
    print("Requirement met: R2 >= 85%")
else:
    print("WARNING: R2 is below 85%")

# Charts: model comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(x="Model", y="R2", data=results, ax=axes[0], palette="viridis")
axes[0].set_title("R2 Score Comparison")
axes[0].set_ylim(0, 1)
sns.barplot(x="Model", y="RMSE ($)", data=results, ax=axes[1], palette="magma")
axes[1].set_title("RMSE Comparison ($)")
sns.barplot(x="Model", y="MAE ($)", data=results, ax=axes[2], palette="crest")
axes[2].set_title("MAE Comparison ($)")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
save_fig("07_model_comparison.png")

# Actual vs Predicted
actual = y_test_raw.values
plt.figure(figsize=(7, 7))
plt.scatter(actual, best_pred, alpha=0.6, color="#2a9d8f")
lims = [min(actual.min(), best_pred.min()), max(actual.max(), best_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual Charges ($)")
plt.ylabel("Predicted Charges ($)")
plt.title(f"Actual vs Predicted ({best_name})")
plt.legend()
save_fig("08_actual_vs_predicted.png")

# Residual plots
residuals = actual - best_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(best_pred, residuals, alpha=0.6, color="#e76f51")
axes[0].axhline(0, color="black", linestyle="--")
axes[0].set_xlabel("Predicted Charges ($)")
axes[0].set_ylabel("Residual ($)")
axes[0].set_title("Residuals vs Predicted")
sns.histplot(residuals, kde=True, ax=axes[1], color="#264653")
axes[1].set_title("Residual Distribution")
axes[1].set_xlabel("Residual ($)")
save_fig("09_residual_analysis.png")

# Feature importance (top 10)
if hasattr(best_model, "feature_importances_"):
    importance = best_model.feature_importances_
else:
    importance = np.abs(best_model.coef_)
imp = pd.Series(importance, index=feature_columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 6))
sns.barplot(x=imp.values, y=imp.index, palette="viridis")
plt.title(f"Top 10 Feature Importance ({best_name})")
plt.xlabel("Importance")
save_fig("10_feature_importance.png")
print("\nTop 10 features:\n", imp.round(4))

# ---------------------------------------------------------------
# STEP 8: SAVE MODEL FOR FLASK APP
# ---------------------------------------------------------------
joblib.dump(best_model, "best_model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(feature_columns, "feature_columns.joblib")
with open("model_info.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "r2": float(best_row["R2"]),
        "rmse": float(best_row["RMSE ($)"]),
        "mae": float(best_row["MAE ($)"]),
    }, f)

print("\nAll done! Saved: best_model.joblib, scaler.joblib, feature_columns.joblib, results.csv")
print("Charts are in the 'charts' folder.")
