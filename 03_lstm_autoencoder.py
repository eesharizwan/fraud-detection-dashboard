"""
Phase 3b — LSTM Autoencoder for Sales Sequence Anomaly Detection

The model learns the normal shape of a daily sales curve across 17 days.
Items whose curves it cannot reconstruct accurately are flagged as anomalous.

Inputs:
  data/raw/Day-wise_sales_report.xlsx
  data/processed/scored_items.csv

Outputs:
  models/lstm_autoencoder.keras
  models/lstm_scaler.pkl
  data/processed/lstm_scores.csv       ← reconstruction error per item
  data/processed/sales_sequences.csv   ← normalized day sequences for dashboard
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF info logs

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers

RAW       = Path("data/raw")
PROCESSED = Path("data/processed")
MODELS    = Path("models")
MODELS.mkdir(parents=True, exist_ok=True)

# ── Day columns present in the file ──────────────────────────────────────────
DAY_NET_COLS = [
    "Day1 NetSales",  "Day2 NetSales",  "Day3 NetSales",  "Day4 NetSales",
    "Day5 NetSales",  "Day6 NetSales",  "Day7 NetSales",  "Day8 NetSales",
    "Day9 NetSales",  "Day10 NetSales", "Day11 NetSales", "Day12 NetSales",
    "Day25 NetSales", "Day26 NetSales", "Day27 NetSales", "Day28 NetSales"
]
N_DAYS = len(DAY_NET_COLS)  # 16 time steps


# ═══════════════════════════════════════════════════════════════════════════════
# 1. BUILD SEQUENCES
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading sales data...")
df_s = pd.read_excel(RAW / "Day-wise_sales_report.xlsx", header=1)

# Keep only columns we need
keep = ["ItemCode", "Description", "U_Department", "U_MainCategory",
        "U_SubCategory", "Customer/Vendor Name"] + DAY_NET_COLS
keep = [c for c in keep if c in df_s.columns]
df_s = df_s[keep].copy()

df_s["ItemCode"] = df_s["ItemCode"].astype(str).str.strip()
for col in DAY_NET_COLS:
    df_s[col] = pd.to_numeric(df_s[col], errors="coerce").fillna(0)

print(f"  {len(df_s)} items loaded with {N_DAYS} day time steps each")

# Raw sequences array: (n_items, n_days)
sequences_raw = df_s[DAY_NET_COLS].values.astype(float)

# Per-item min-max normalization so the model learns curve shape, not magnitude
# This is critical — otherwise high-revenue items dominate reconstruction error
scaler = MinMaxScaler()
sequences_norm = np.zeros_like(sequences_raw)
for i in range(len(sequences_raw)):
    row = sequences_raw[i].reshape(-1, 1)
    row_max = row.max()
    if row_max > 0:
        sequences_norm[i] = (row / row_max).flatten()
    # If all zeros, leave as zeros

joblib.dump(scaler, MODELS / "lstm_scaler.pkl")

# Reshape for LSTM: (samples, timesteps, features)
X = sequences_norm.reshape((len(sequences_norm), N_DAYS, 1))
print(f"  Sequence array shape: {X.shape}")

# ── Split: train only on "normal" items (low rule score) ─────────────────────
scored = pd.read_csv(PROCESSED / "scored_items.csv")
scored["ItemCode"] = scored["ItemCode"].astype(str).str.strip()

# Merge to get rule scores for each sales item
df_s_merged = df_s[["ItemCode"]].merge(
    scored[["ItemCode", "RuleScore"]].drop_duplicates("ItemCode"),
    on="ItemCode", how="left"
)
df_s_merged["RuleScore"] = df_s_merged["RuleScore"].fillna(0)

# Train on items with rule score == 0 (cleanest baseline)
normal_mask = df_s_merged["RuleScore"].values == 0
X_train = X[normal_mask]
print(f"  Training set (normal items): {len(X_train)} items")
print(f"  Full scoring set:            {len(X)} items")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. BUILD & TRAIN LSTM AUTOENCODER
# ═══════════════════════════════════════════════════════════════════════════════
print("\nBuilding LSTM Autoencoder...")

def build_lstm_autoencoder(n_timesteps, n_features=1, encoding_dim=8):
    inputs = keras.Input(shape=(n_timesteps, n_features))

    # Encoder
    x = layers.LSTM(32, activation="tanh", return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(encoding_dim, activation="tanh", return_sequences=False)(x)

    # Bottleneck — compressed representation
    encoded = layers.RepeatVector(n_timesteps)(x)

    # Decoder
    x = layers.LSTM(encoding_dim, activation="tanh", return_sequences=True)(encoded)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32, activation="tanh", return_sequences=True)(x)
    outputs = layers.TimeDistributed(layers.Dense(n_features))(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model

model = build_lstm_autoencoder(N_DAYS)
model.summary()

print("\nTraining...")
history = model.fit(
    X_train, X_train,
    epochs=60,
    batch_size=32,
    validation_split=0.1,
    shuffle=True,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        )
    ]
)

model.save(MODELS / "lstm_autoencoder.keras")
print(f"  Model saved — final val_loss: {min(history.history['val_loss']):.6f}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. COMPUTE RECONSTRUCTION ERROR FOR ALL ITEMS
# ═══════════════════════════════════════════════════════════════════════════════
print("\nComputing reconstruction errors for all items...")

X_reconstructed = model.predict(X, verbose=0)

# Mean squared error per item across all time steps
reconstruction_errors = np.mean(np.square(X - X_reconstructed), axis=(1, 2))

# Normalize to 0–100 risk score
err_min = reconstruction_errors.min()
err_max = reconstruction_errors.max()
lstm_risk = ((reconstruction_errors - err_min) / (err_max - err_min) * 100).round(1)

print(f"  Reconstruction error range: {err_min:.6f} – {err_max:.6f}")
print(f"  LSTM risk score range: {lstm_risk.min():.1f} – {lstm_risk.max():.1f}")

# Threshold: flag items in top 10% reconstruction error
threshold = np.percentile(reconstruction_errors, 90)
lstm_flagged = (reconstruction_errors >= threshold).astype(int)
print(f"  Items flagged (top 10% error): {lstm_flagged.sum()}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SAVE SCORES + SEQUENCES FOR DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

# LSTM scores CSV
lstm_df = df_s[["ItemCode", "Description", "U_Department",
                 "U_MainCategory", "U_SubCategory"]].copy()
lstm_df["LSTMRiskScore"]       = lstm_risk
lstm_df["ReconstructionError"] = reconstruction_errors.round(6)
lstm_df["LSTMFlagged"]         = lstm_flagged

lstm_df.to_csv(PROCESSED / "lstm_scores.csv", index=False)
print(f"\n  Saved lstm_scores.csv — {len(lstm_df)} items")

# Sequences CSV — actual and reconstructed day values for dashboard charts
seq_records = []
for i, row in df_s.iterrows():
    actual       = sequences_norm[i]          # normalized actual
    reconstructed = X_reconstructed[i].flatten()  # normalized reconstructed
    actual_raw   = sequences_raw[i]           # raw revenue values

    seq_records.append({
        "ItemCode":    row["ItemCode"],
        "Description": row.get("Description", ""),
        **{f"Actual_Day{d+1}":        actual[d]        for d in range(N_DAYS)},
        **{f"Reconstructed_Day{d+1}": reconstructed[d] for d in range(N_DAYS)},
        **{f"Raw_Day{d+1}":           actual_raw[d]    for d in range(N_DAYS)},
    })

seq_df = pd.DataFrame(seq_records)
seq_df.to_csv(PROCESSED / "sales_sequences.csv", index=False)
print(f"  Saved sales_sequences.csv — {len(seq_df)} items")

# Merge LSTM scores back into scored_items.csv
scored_updated = scored.merge(
    lstm_df[["ItemCode", "LSTMRiskScore", "ReconstructionError", "LSTMFlagged"]],
    on="ItemCode", how="left"
)
scored_updated["LSTMRiskScore"]       = scored_updated["LSTMRiskScore"].fillna(0)
scored_updated["ReconstructionError"] = scored_updated["ReconstructionError"].fillna(0)
scored_updated["LSTMFlagged"]         = scored_updated["LSTMFlagged"].fillna(0).astype(int)

# Update combined risk score: 40% IF + 30% Rule + 30% LSTM
scored_updated["RiskScore"] = (
    0.40 * scored_updated["IFRiskScore"] +
    0.30 * scored_updated["RuleScore"] +
    0.30 * scored_updated["LSTMRiskScore"]
).round(1)

def assign_tier(score):
    if score >= 60:   return "High"
    elif score >= 35: return "Medium"
    else:             return "Normal"

scored_updated["RiskTier"] = scored_updated["RiskScore"].apply(assign_tier)
scored_updated.to_csv(PROCESSED / "scored_items.csv", index=False)
print(f"  Updated scored_items.csv with LSTM scores")
print(f"  New tier breakdown: {scored_updated['RiskTier'].value_counts().to_dict()}")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("LSTM AUTOENCODER COMPLETE")
print("="*55)
top10 = lstm_df.sort_values("LSTMRiskScore", ascending=False).head(10)
print("\nTop 10 items by LSTM reconstruction error:")
print(top10[["Description", "U_Department", "LSTMRiskScore", "ReconstructionError"]].to_string(index=False))
print(f"\nOutputs saved in data/processed/ and models/")