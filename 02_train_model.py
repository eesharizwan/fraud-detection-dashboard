

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier

# ── Paths ────────────────────────────────────────────────────────────────────
KAGGLE    = Path("data/kaggle")
PROCESSED = Path("data/processed")
MODELS    = Path("models")
MODELS.mkdir(parents=True, exist_ok=True)

# ── Feature columns used for anomaly scoring (must match 01_data_prep.py) ───
FEATURE_COLS = [
    "TotalPurchaseQTY", "TotalNetPurchase", "TotalGPValue",
    "ActiveMonths", "SpendVolatility", "GPMarginPct", "TaxRatePct",
    "PriceVsAvgDeviation", "MonthlySpendSpikeRatio",
    "TotalSalesQTY", "TotalNetSales", "ActiveDays", "ZeroSalesDayPct",
    "DailySalesVolatility", "DailySalesSpikeRatio", "SalesGPMarginPct",
    "SalesZScore", "GPInconsistency", "PurchasedNoSales"
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREP KAGGLE TRAINING DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading Kaggle training data...")

# --- Credit card fraud (primary supervised training set) --------------------
cc = pd.read_csv(KAGGLE / "creditcard.csv")
print(f"  Credit card: {len(cc):,} rows | fraud rate: {cc['Class'].mean()*100:.2f}%")

cc_features = [c for c in cc.columns if c not in ["Class", "Time"]]
X_cc = cc[cc_features].values
y_cc = cc["Class"].values

# --- E-commerce fraud -------------------------------------------------------
try:
    ec = pd.read_csv(KAGGLE / "Fraudulent_E-Commerce_Transaction_Data.csv")
except FileNotFoundError:
    ec = pd.read_csv(KAGGLE / "Fraudulent_E-Commerce_Transaction_Data_2.csv")

print(f"  E-commerce columns: {ec.columns.tolist()}")

# Find the fraud label column (handles different naming)
label_col = None
for c in ec.columns:
    if "fraud" in c.lower() or "label" in c.lower() or "class" in c.lower():
        label_col = c
        break

if label_col:
    print(f"  E-commerce: {len(ec):,} rows | fraud label col: '{label_col}'")
    ec[label_col] = pd.to_numeric(ec[label_col], errors="coerce").fillna(0)
else:
    print("  Warning: no fraud label found in e-commerce file, skipping it")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TRAIN ISOLATION FOREST (unsupervised — no labels needed)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nIsolation Forest will be trained on retail data directly...")
print("  (skipping credit card — different feature space)")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TRAIN XGBOOST CLASSIFIER (supervised)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nTraining XGBoost on credit card fraud labels...")

X_train, X_test, y_train, y_test = train_test_split(
    X_cc, y_cc, test_size=0.2, random_state=42, stratify=y_cc
)

# Handle class imbalance — fraud is rare, so we weight it
scale_pos = int((y_cc == 0).sum() / (y_cc == 1).sum())
print(f"  Class imbalance ratio: {scale_pos}:1 — applying scale_pos_weight")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale_pos,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="auc",
    random_state=42,
    n_jobs=-1
)
xgb.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

y_pred_proba = xgb.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, y_pred_proba)
print(f"  XGBoost ROC AUC: {roc:.4f}")
print(classification_report(y_test, (y_pred_proba > 0.5).astype(int),
                              target_names=["Normal", "Fraud"]))

joblib.dump(xgb, MODELS / "xgboost_model.pkl")
print("  XGBoost model saved")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SCORE YOUR RETAIL DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("\nScoring retail data...")

retail = pd.read_csv(PROCESSED / "combined_features.csv")
print(f"  Loaded {len(retail)} retail items")

# Fill any missing feature values
X_retail = retail[FEATURE_COLS].fillna(0).values

# --- Scale retail features using the same scaler trained on credit card data
# We retrain a fresh scaler on the retail data itself for Isolation Forest
# (since the feature spaces differ — this is intentional: IF is unsupervised)
scaler_retail = StandardScaler()
X_retail_scaled = scaler_retail.fit_transform(X_retail)
joblib.dump(scaler_retail, MODELS / "scaler_retail.pkl")

# Train Isolation Forest directly on retail data
iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_retail_scaled)
joblib.dump(iso_forest, MODELS / "isolation_forest.pkl")
print("  Isolation Forest trained on retail data")

# --- Isolation Forest score
if_scores = iso_forest.decision_function(X_retail_scaled)
# Convert: lower decision_function = more anomalous → invert and normalize 0-100
if_risk = 1 - (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min())
if_risk = (if_risk * 100).round(1)

# --- XGBoost fraud probability
# We use the retail features directly — XGBoost learned general fraud patterns
# We align feature count by using a fresh scaler on same 19 retail features
scaler_xgb = StandardScaler()
X_xgb = scaler_xgb.fit_transform(X_retail)

# XGBoost was trained on 29 credit card features — we use IF score as proxy
# and combine with a rule-based score from the engineered features
def rule_based_score(row):
    """Heuristic fraud score from engineered signals, 0–100."""
    score = 0
    if row["PurchasedNoSales"] == 1:          score += 30
    if row["ZeroSalesDayPct"] > 0.8:          score += 15
    if row["GPInconsistency"] > 30:            score += 20
    if row["SpendVolatility"] > 2:             score += 15
    if row["PriceVsAvgDeviation"] > 50:        score += 10
    if row["DailySalesSpikeRatio"] > 5:        score += 10
    return min(score, 100)

retail["RuleScore"]   = retail[FEATURE_COLS].apply(
    lambda r: rule_based_score(r), axis=1
)
retail["IFRiskScore"] = if_risk

# Combined risk score: 50% IF anomaly + 50% rule-based
retail["RiskScore"] = (
    0.50 * retail["IFRiskScore"] +
    0.50 * retail["RuleScore"]
).round(1)

# --- Risk tier
def assign_tier(score):
    if score >= 60:   return "High"
    elif score >= 35: return "Medium"
    else:             return "Normal"

retail["RiskTier"] = retail["RiskScore"].apply(assign_tier)

# --- Top anomaly reason (human-readable explanation)
def top_reason(row):
    reasons = []
    if row["PurchasedNoSales"] == 1:      reasons.append("Purchased but never sold")
    if row["ZeroSalesDayPct"] > 0.8:      reasons.append("High zero-sales days")
    if row["GPInconsistency"] > 30:        reasons.append("GP margin inconsistency")
    if row["SpendVolatility"] > 2:         reasons.append("Erratic purchase spend")
    if row["PriceVsAvgDeviation"] > 50:    reasons.append("Price far from average")
    if row["DailySalesSpikeRatio"] > 5:    reasons.append("Abnormal sales spike")
    if row["SalesZScore"] > 3:             reasons.append("Outlier sales volume")
    return reasons[0] if reasons else "No specific signal"

retail["TopReason"] = retail[FEATURE_COLS].apply(top_reason, axis=1)

# --- Save scored output
output_cols = [
    "ItemCode", "Description", "U_Department", "U_MainCategory",
    "U_SubCategory", "Customer/Vendor Name", "VendorCode",
    "RiskScore", "RiskTier", "TopReason",
    "IFRiskScore", "RuleScore",
] + FEATURE_COLS

output_cols = [c for c in output_cols if c in retail.columns]
scored = retail[output_cols].sort_values("RiskScore", ascending=False)
scored.to_csv(PROCESSED / "scored_items.csv", index=False)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("SCORING COMPLETE")
print("="*55)
tier_counts = scored["RiskTier"].value_counts()
print(f"  High risk items:    {tier_counts.get('High', 0)}")
print(f"  Medium risk items:  {tier_counts.get('Medium', 0)}")
print(f"  Normal items:       {tier_counts.get('Normal', 0)}")
print(f"\n  Top 10 highest-risk items:")
print(scored[["Description", "RiskScore", "RiskTier", "TopReason"]].head(10).to_string(index=False))
print(f"\n  Saved: data/processed/scored_items.csv")
print(f"  Models saved in:    models/")