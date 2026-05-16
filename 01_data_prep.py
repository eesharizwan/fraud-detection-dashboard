

import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
RAW       = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PURCHASE DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading purchase data...")
df_p = pd.read_excel(RAW / "Purchase_Analysis_Report.xlsx")

# --- Melt monthly columns into long format -----------------------------------
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

id_cols = [
    "WhsCode", "U_Department", "U_MainCategory", "U_SubCategory",
    "ItemCode", "Description", "TaxCode", "TaxPresent",
    "Customer/Vendor Code", "Customer/Vendor Name",
    "OnHand", "Avgprice", "MRPPrice"
]

# Build column maps for each month (handles slight naming inconsistencies)
def find_col(df, month, suffix):
    """Case-insensitive column search."""
    candidates = [c for c in df.columns if month.lower() in c.lower() and suffix.lower() in c.lower()]
    return candidates[0] if candidates else None

monthly_records = []
for m in MONTHS:
    qty_col  = find_col(df_p, m, "QTY")
    net_col  = find_col(df_p, m, "NetPurchase")
    tax_col  = find_col(df_p, m, "TaxAmount")
    gp_col   = find_col(df_p, m, "GP")

    if not all([qty_col, net_col, tax_col, gp_col]):
        print(f"  Skipping {m} — some columns not found")
        continue

    temp = df_p[id_cols + [qty_col, net_col, tax_col, gp_col]].copy()
    temp.columns = id_cols + ["PurchaseQTY", "NetPurchase", "TaxAmount", "GPValue"]
    temp["Month"] = m
    monthly_records.append(temp)

df_pm = pd.concat(monthly_records, ignore_index=True)

# Filter months with actual activity
df_pm = df_pm[df_pm["PurchaseQTY"] > 0].copy()
print(f"  Purchase long format: {len(df_pm)} active month-item rows")

# --- Purchase feature engineering (item-level aggregates) -------------------
def safe_div(a, b, fill=0.0):
    return np.where(b != 0, a / b, fill)

pf = df_pm.groupby("ItemCode").agg(
    TotalPurchaseQTY   = ("PurchaseQTY",  "sum"),
    TotalNetPurchase   = ("NetPurchase",  "sum"),
    TotalTaxAmount     = ("TaxAmount",    "sum"),
    TotalGPValue       = ("GPValue",      "sum"),
    ActiveMonths       = ("Month",        "nunique"),
    AvgMonthlySpend    = ("NetPurchase",  "mean"),
    StdMonthlySpend    = ("NetPurchase",  "std"),
    MaxMonthlySpend    = ("NetPurchase",  "max"),
    MinMonthlySpend    = ("NetPurchase",  "min"),
).reset_index()

# Spend volatility — high std/mean = erratic purchasing pattern
pf["SpendVolatility"] = safe_div(pf["StdMonthlySpend"], pf["AvgMonthlySpend"])
pf["SpendVolatility"] = pf["SpendVolatility"].fillna(0)

# GP margin — negative or near-zero is suspicious
pf["GPMarginPct"] = safe_div(pf["TotalGPValue"], pf["TotalNetPurchase"]) * 100

# Tax rate consistency
pf["TaxRatePct"] = safe_div(pf["TotalTaxAmount"], pf["TotalNetPurchase"]) * 100

# Price vs avg — how far the effective price deviates from the recorded AvgPrice
meta = df_p[["ItemCode", "Avgprice", "MRPPrice", "OnHand",
             "TaxPresent", "Customer/Vendor Code",
             "U_Department", "U_MainCategory", "U_SubCategory",
             "Description", "Customer/Vendor Name"]].drop_duplicates("ItemCode")
pf = pf.merge(meta, on="ItemCode", how="left")

pf["EffectivePricePerUnit"] = safe_div(pf["TotalNetPurchase"], pf["TotalPurchaseQTY"])
pf["PriceVsAvgDeviation"]   = safe_div(
    abs(pf["EffectivePricePerUnit"] - pf["Avgprice"]),
    pf["Avgprice"]
) * 100  # % deviation from avg price

# Vendor concentration flag — items tied to only 1 vendor
pf["VendorCode"] = pf["Customer/Vendor Code"]

# Spike ratio — max month vs average (large ratio = suspicious spike)
pf["MonthlySpendSpikeRatio"] = safe_div(pf["MaxMonthlySpend"], pf["AvgMonthlySpend"])

pf.to_csv(PROCESSED / "purchase_features.csv", index=False)
print(f"  Saved purchase_features.csv — {len(pf)} items, {len(pf.columns)} features")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SALES DATA
# ═══════════════════════════════════════════════════════════════════════════════
print("\nLoading sales data...")
df_s = pd.read_excel(RAW / "Day-wise_sales_report.xlsx", header=1)
# Rename index column if present
if "#" in df_s.columns:
    df_s = df_s.drop(columns=["#"])

# --- Melt day columns into long format ----------------------------------------
day_qty_cols = [c for c in df_s.columns if "SalesQty" in c]
day_net_cols = [c for c in df_s.columns if "NetSales" in c]
day_tax_cols = [c for c in df_s.columns if "TaxAmount" in c and "Day" in c]
day_gp_cols  = [c for c in df_s.columns if "GP Value" in c and "Day" in c]

s_id_cols = [
    "WhsCode", "U_Department", "U_MainCategory", "U_SubCategory",
    "ItemCode", "Description", "TaxCode", "TaxPresent",
    "Customer/Vendor Code", "Customer/Vendor Name",
    "OnHand", "Avgprice", "MRPPrice"
]
s_id_cols = [c for c in s_id_cols if c in df_s.columns]

day_records = []
for qty_col in day_qty_cols:
    day_num = qty_col.replace(" SalesQty", "")  # e.g. "Day1"
    net_col = day_num + " NetSales"
    tax_col = day_num + " TaxAmount"
    gp_col  = day_num + "GP Value"

    cols_needed = [net_col, tax_col, gp_col]
    if not all(c in df_s.columns for c in cols_needed):
        continue

    temp = df_s[s_id_cols + [qty_col, net_col, tax_col, gp_col]].copy()
    temp.columns = s_id_cols + ["SalesQty", "NetSales", "TaxAmount", "GPValue"]
    temp["Day"] = day_num
    day_records.append(temp)

df_sm = pd.concat(day_records, ignore_index=True)
df_sm["ItemCode"] = df_sm["ItemCode"].astype(str).str.strip()
df_sm["SalesQty"] = pd.to_numeric(df_sm["SalesQty"], errors="coerce").fillna(0)
df_sm["NetSales"] = pd.to_numeric(df_sm["NetSales"], errors="coerce").fillna(0)

df_sm_active = df_sm[df_sm["SalesQty"] > 0].copy()
print(f"  Sales long format: {len(df_sm_active)} active day-item rows")

# --- Sales feature engineering (item-level aggregates) ----------------------
sf = df_sm.groupby("ItemCode").agg(
    TotalSalesQTY      = ("SalesQty",  "sum"),
    TotalNetSales      = ("NetSales",  "sum"),
    TotalSalesTax      = ("TaxAmount", "sum"),
    TotalSalesGP       = ("GPValue",   "sum"),
    ActiveDays         = ("SalesQty",  lambda x: (x > 0).sum()),
    TotalDays          = ("SalesQty",  "count"),
    AvgDailySales      = ("NetSales",  "mean"),
    StdDailySales      = ("NetSales",  "std"),
    MaxDailySales      = ("NetSales",  "max"),
).reset_index()

# Zero-sales streak — what fraction of days had zero sales
sf["ZeroSalesDayPct"] = 1 - safe_div(sf["ActiveDays"], sf["TotalDays"])

# Daily volatility
sf["DailySalesVolatility"] = safe_div(sf["StdDailySales"], sf["AvgDailySales"])
sf["DailySalesVolatility"] = sf["DailySalesVolatility"].fillna(0)

# Spike ratio — max day vs daily average
sf["DailySalesSpikeRatio"] = safe_div(sf["MaxDailySales"], sf["AvgDailySales"])

# Sales GP margin
sf["SalesGPMarginPct"] = safe_div(sf["TotalSalesGP"], sf["TotalNetSales"]) * 100

# Z-score of total sales across all items (outlier flagging)
mean_sales = sf["TotalNetSales"].mean()
std_sales  = sf["TotalNetSales"].std()
sf["SalesZScore"] = safe_div(sf["TotalNetSales"] - mean_sales, std_sales)

sf["ItemCode"] = sf["ItemCode"].astype(str)
sf.to_csv(PROCESSED / "sales_features.csv", index=False)
print(f"  Saved sales_features.csv — {len(sf)} items, {len(sf.columns)} features")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. JOIN & COMBINED FEATURE SET
# ═══════════════════════════════════════════════════════════════════════════════
print("\nJoining purchase and sales features...")

pf["ItemCode"] = pf["ItemCode"].astype(str)
sf["ItemCode"] = sf["ItemCode"].astype(str)

combined = pf.merge(sf, on="ItemCode", how="outer", suffixes=("_purch", "_sales"))

# Cross-dataset anomaly signals
# 1. GP inconsistency — purchase GP vs sales GP (should correlate)
combined["GPInconsistency"] = abs(
    combined["GPMarginPct"].fillna(0) - combined["SalesGPMarginPct"].fillna(0)
)

# 2. Price coherence — effective purchase price vs sales avg price
combined["EffectivePricePerUnit"] = combined["EffectivePricePerUnit"].fillna(0)
combined["Avgprice_purch"]        = combined["Avgprice"].fillna(0)

# 3. Dormant purchased items — purchased but zero sales days
combined["PurchasedNoSales"] = (
    (combined["TotalPurchaseQTY"].fillna(0) > 0) &
    (combined["TotalSalesQTY"].fillna(0)   == 0)
).astype(int)

# 4. Overall anomaly feature vector (numeric only, NaN → 0)
feature_cols = [
    "TotalPurchaseQTY", "TotalNetPurchase", "TotalGPValue",
    "ActiveMonths", "SpendVolatility", "GPMarginPct", "TaxRatePct",
    "PriceVsAvgDeviation", "MonthlySpendSpikeRatio",
    "TotalSalesQTY", "TotalNetSales", "ActiveDays", "ZeroSalesDayPct",
    "DailySalesVolatility", "DailySalesSpikeRatio", "SalesGPMarginPct",
    "SalesZScore", "GPInconsistency", "PurchasedNoSales"
]

for col in feature_cols:
    combined[col] = pd.to_numeric(combined[col], errors="coerce").fillna(0)

combined.to_csv(PROCESSED / "combined_features.csv", index=False)
print(f"  Saved combined_features.csv — {len(combined)} items, {len(combined.columns)} columns")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("DATA PREP COMPLETE")
print("="*55)
print(f"  Purchase items:        {len(pf)}")
print(f"  Sales items:           {len(sf)}")
print(f"  Combined (all items):  {len(combined)}")
print(f"  Feature columns:       {len(feature_cols)}")
print(f"\n  Anomaly signal preview:")
print(f"  Items purchased but never sold:  {combined['PurchasedNoSales'].sum()}")
print(f"  Items with >50% zero-sale days:  {(combined['ZeroSalesDayPct'] > 0.5).sum()}")
print(f"  Items with spike ratio > 3x:     {(combined['MonthlySpendSpikeRatio'] > 3).sum()}")
print(f"  Items with GP inconsistency >20: {(combined['GPInconsistency'] > 20).sum()}")
print(f"\n  Output files in: data/processed/")