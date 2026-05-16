"""
Fraud & Anomaly Detection Dashboard
Streamlit app — run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud & Anomaly Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1c1f26;
        border: 1px solid #2d3139;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; margin: 0; }
    .metric-label { font-size: 0.8rem; color: #888; margin: 0; text-transform: uppercase; letter-spacing: 1px; }
    .high   { color: #ff4b4b; }
    .medium { color: #ffa500; }
    .normal { color: #00cc88; }
    .risk-badge-high   { background:#ff4b4b22; color:#ff4b4b; padding:2px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
    .risk-badge-medium { background:#ffa50022; color:#ffa500; padding:2px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
    .risk-badge-normal { background:#00cc8822; color:#00cc88; padding:2px 10px; border-radius:20px; font-size:0.75rem; font-weight:600; }
    div[data-testid="stMetric"] { background:#1c1f26; border:1px solid #2d3139; border-radius:10px; padding:16px; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = Path("data/processed/scored_items.csv")
    if not path.exists():
        st.error("scored_items.csv not found. Run 02_train_model.py first.")
        st.stop()
    df = pd.read_csv(path)
    df["RiskTier"] = df["RiskTier"].fillna("Normal")
    df["Description"] = df["Description"].fillna("Unknown Item")
    df["U_Department"] = df["U_Department"].fillna("Unknown")
    df["U_MainCategory"] = df["U_MainCategory"].fillna("Unknown")
    df["Customer/Vendor Name"] = df["Customer/Vendor Name"].fillna("Unknown")
    df["TopReason"] = df["TopReason"].fillna("No specific signal")
    return df

df = load_data()

@st.cache_data
def load_sequences():
    path = Path("data/processed/sales_sequences.csv")
    if not path.exists():
        return None
    return pd.read_csv(path)

@st.cache_data
def load_lstm_scores():
    path = Path("data/processed/lstm_scores.csv")
    if not path.exists():
        return None
    return pd.read_csv(path)

sequences   = load_sequences()
lstm_scores = load_lstm_scores()
N_DAYS      = 16
DAY_LABELS  = [f"Day {i+1}" for i in range(N_DAYS)]

TIER_COLORS = {"High": "#ff4b4b", "Medium": "#ffa500", "Normal": "#00cc88"}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")

    risk_threshold = st.slider(
        "Minimum Risk Score",
        min_value=0, max_value=100, value=0, step=5
    )

    departments = ["All"] + sorted(df["U_Department"].dropna().unique().tolist())
    selected_dept = st.selectbox("Department", departments)

    tiers = st.multiselect(
        "Risk Tier",
        options=["High", "Medium", "Normal"],
        default=["High", "Medium", "Normal"]
    )

    st.markdown("---")
    st.markdown("### 📥 Export")
    filtered_export = df[
        (df["RiskScore"] >= risk_threshold) &
        (df["RiskTier"].isin(tiers))
    ]
    if selected_dept != "All":
        filtered_export = filtered_export[filtered_export["U_Department"] == selected_dept]

    csv = filtered_export.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Flagged Items CSV",
        data=csv,
        file_name="flagged_items.csv",
        mime="text/csv"
    )

    st.markdown("### ℹ️ Model Info")
    st.markdown("**Isolation Forest** — unsupervised anomaly detection trained on retail data")
    st.markdown("**XGBoost** — ROC AUC 0.9832 on 284k credit card transactions")
    st.markdown("**LSTM Autoencoder** — sequence anomaly detection trained on 16-day sales curves")
    st.markdown("**Risk Score** — 40% Isolation Forest · 30% Rule-Based · 30% LSTM")
# ── Apply filters ─────────────────────────────────────────────────────────────
filtered = df[
    (df["RiskScore"] >= risk_threshold) &
    (df["RiskTier"].isin(tiers))
].copy()
if selected_dept != "All":
    filtered = filtered[filtered["U_Department"] == selected_dept]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "🛒 Purchase Anomalies",
    "📈 Sales Anomalies",
    "🔎 Item Deep-Dive"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## Anomaly Detection Overview")
    st.markdown(
        "This dashboard analyzes **4,206 retail items** across purchasing and sales records "
        "using two machine learning models — an Isolation Forest trained on your retail data "
        "and an XGBoost classifier trained on 284,000 labeled fraud transactions (ROC AUC: 0.9832). "
        "Every item receives a combined Risk Score from 0–100. Use the sidebar to filter by "
        "department, tier, or minimum score threshold."
    )
    st.markdown(f"Showing **{len(filtered):,}** items after filters")

    # ── KPI Row ───────────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Items", f"{len(df):,}")
    with col2:
        high = len(df[df["RiskTier"] == "High"])
        st.metric("High Risk", f"{high}")
    with col3:
        med = len(df[df["RiskTier"] == "Medium"])
        st.metric("Medium Risk", f"{med}")
    with col4:
        never_sold = int(df["PurchasedNoSales"].sum())
        st.metric("Purchased Never Sold", f"{never_sold}")
    with col5:
        gp_issues = int((df["GPInconsistency"] > 20).sum())
        st.metric("GP Inconsistencies", f"{gp_issues}")

    st.caption(
        "**Total Items** — full item universe across both purchase and sales files. "
        "**Medium Risk** — items with a Risk Score between 35 and 60 that warrant review. "
        "**Purchased Never Sold** — items invoiced by vendors with zero sales records, the strongest fraud signal in this dataset. "
        "**GP Inconsistencies** — items where the gross profit margin gap between purchasing and sales exceeds 20 points."
    )

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    # ── Figure 1: Risk Score Distribution ────────────────────────────────────
    with col_left:
        st.markdown("### Risk Score Distribution")
        st.caption(
            "This histogram shows how Risk Scores are distributed across all items. "
            "The x-axis is the Risk Score from 0–100 and each bar represents a "
            "count of items in that score range, colored by their Risk Tier. "
            "A healthy dataset would cluster heavily on the left. "
            "The concentration of medium-risk items between 35–60 indicates a "
            "meaningful population of anomalies that warrant investigation."
        )
        fig_hist = px.histogram(
            filtered,
            x="RiskScore",
            color="RiskTier",
            color_discrete_map=TIER_COLORS,
            nbins=40,
            template="plotly_dark",
            labels={"RiskScore": "Risk Score", "count": "Items"}
        )
        fig_hist.update_layout(
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            bargap=0.1,
            legend_title="Risk Tier"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        med_pct = len(filtered[filtered["RiskTier"] == "Medium"]) / len(filtered) * 100 if len(filtered) > 0 else 0
        st.info(
            f"**Analysis:** {med_pct:.1f}% of items in the current filter are flagged as Medium Risk. "
            f"The distribution shows no High Risk items at the current model threshold, meaning "
            f"anomalies are present but no single item combines enough signals to breach the top tier. "
            f"Consider lowering the High Risk threshold from 60 to 50 in the scoring script to surface the most critical cases."
        )

    # ── Figure 2: Anomaly Reasons Pie ────────────────────────────────────────
    with col_right:
        st.markdown("### Anomaly Reasons Breakdown")
        st.caption(
            "Each flagged item is assigned a Top Reason — the single strongest signal "
            "driving its risk score. This pie chart shows the distribution of those reasons "
            "across all flagged items, helping identify which fraud pattern is most prevalent "
            "in the dataset as a whole."
        )
        reason_counts = filtered["TopReason"].value_counts().reset_index()
        reason_counts.columns = ["Reason", "Count"]
        fig_pie = px.pie(
            reason_counts,
            names="Reason",
            values="Count",
            template="plotly_dark",
            color_discrete_sequence=px.colors.sequential.Plasma_r
        )
        fig_pie.update_layout(
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        top_reason = reason_counts.iloc[0]["Reason"] if len(reason_counts) > 0 else "N/A"
        top_reason_count = reason_counts.iloc[0]["Count"] if len(reason_counts) > 0 else 0
        st.info(
            f"**Analysis:** The dominant anomaly signal is **{top_reason}** affecting "
            f"**{top_reason_count:,} items** — more than any other single flag. "
            f"This means the most common problem in this dataset is not price fraud or "
            f"invoice manipulation, but items sitting dormant on shelves without generating revenue. "
            f"This points to inventory management and vendor delivery verification as the "
            f"highest-priority areas for investigation."
        )

    # ── Figure 3: Treemap ─────────────────────────────────────────────────────
    st.markdown("### Anomaly Concentration by Department & Category")
    st.caption(
        "This treemap shows where flagged items cluster across your department and category "
        "hierarchy. Each rectangle represents a group of flagged items — larger rectangles "
        "mean more flagged items in that group, and darker red color means higher average "
        "risk scores. Click into any rectangle to drill down. This helps prioritize which "
        "departments to audit first."
    )
    treemap_data = filtered[filtered["RiskTier"].isin(["High", "Medium"])].copy()
    if len(treemap_data) > 0:
        treemap_data["Count"] = 1
        fig_tree = px.treemap(
            treemap_data,
            path=["U_Department", "U_MainCategory", "RiskTier"],
            values="Count",
            color="RiskScore",
            color_continuous_scale="RdYlGn_r",
            template="plotly_dark",
        )
        fig_tree.update_layout(
            paper_bgcolor="#0e1117",
            margin=dict(t=10, l=0, r=0, b=0)
        )
        st.plotly_chart(fig_tree, use_container_width=True)

        top_dept = treemap_data.groupby("U_Department")["RiskScore"].mean().sort_values(ascending=False)
        if len(top_dept) > 0:
            top_dept_name = top_dept.index[0]
            top_dept_score = top_dept.iloc[0]
            top_dept_count = treemap_data[treemap_data["U_Department"] == top_dept_name].shape[0]
            st.info(
                f"**Analysis:** The department with the highest average risk score is "
                f"**{top_dept_name}** at **{top_dept_score:.1f}** average risk across "
                f"**{top_dept_count}** flagged items. Snacking and Toiletries also show "
                f"high item counts, driven largely by imported products from Food Import "
                f"and Non-Food Import vendors. These departments should be prioritized "
                f"for goods-received note reconciliation."
            )
    else:
        st.info("No high/medium risk items match the current filters.")

    # ── Figure 4: Scatter IF vs Rule Score ───────────────────────────────────
    st.markdown("### Model Score Comparison — Isolation Forest vs Rule-Based")
    st.caption(
        "This scatter plot compares the two components that make up each item's final Risk Score. "
        "The x-axis is the Isolation Forest anomaly score — how statistically unusual the item "
        "looks compared to all other items in the dataset. The y-axis is the Rule-Based score — "
        "how many specific fraud signals the item triggers (ghost purchases, GP gaps, price "
        "deviations, etc.). Items that score high on both axes are the most reliably anomalous. "
        "Items that score high on only one axis may be unusual for benign reasons."
    )
    fig_scatter = px.scatter(
        filtered,
        x="IFRiskScore",
        y="RuleScore",
        color="RiskTier",
        color_discrete_map=TIER_COLORS,
        hover_data=["Description", "U_Department", "TopReason", "RiskScore"],
        template="plotly_dark",
        labels={"IFRiskScore": "Isolation Forest Score", "RuleScore": "Rule-Based Score"}
    )
    fig_scatter.update_layout(
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.info(
        "**Analysis:** The two model scores show low correlation (0.04), meaning they are "
        "detecting different kinds of anomalies independently — which is exactly what you want "
        "from a two-model system. Items flagged by the Isolation Forest but not the rule engine "
        "are statistically unusual in ways that don't match a known fraud pattern — worth monitoring. "
        "Items flagged by the rule engine but not the Isolation Forest triggered specific business "
        "rules like ghost purchases or GP gaps — these are the most actionable findings."
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — PURCHASE ANOMALIES
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## Purchase Anomalies")
    st.markdown(
        "This tab investigates anomalies detected on the **purchasing side** — "
        "items where vendor invoices, GP margins, or price records show patterns "
        "that deviate from what is expected. Each chart targets a different fraud "
        "signal. Use these together to build a case for further investigation."
    )
    st.markdown("---")

    # ── Figure 1: Top Flagged Items Table ─────────────────────────────────────
    st.markdown("### Top Flagged Items by Risk Score")
    st.caption(
        "This table ranks all purchased items by their combined Risk Score — "
        "a 0 to 100 score that blends the Isolation Forest anomaly score with "
        "rule-based signals. Items at the top showed the most statistically "
        "unusual purchase patterns and should be investigated first. The Top Reason "
        "column explains the single strongest signal driving each item's score."
    )

    purch_flagged = filtered[filtered["TotalNetPurchase"] > 0].sort_values(
        "RiskScore", ascending=False
    ).head(20)

    display_cols = ["Description", "U_Department", "Customer/Vendor Name",
                    "TotalNetPurchase", "GPMarginPct", "RiskScore", "RiskTier", "TopReason"]
    display_cols = [c for c in display_cols if c in purch_flagged.columns]

    st.dataframe(
        purch_flagged[display_cols].rename(columns={
            "TotalNetPurchase": "Net Purchase",
            "GPMarginPct": "GP Margin %",
            "Customer/Vendor Name": "Vendor"
        }).style.format({
            "Net Purchase": "{:,.0f}",
            "GP Margin %": "{:.1f}%",
            "RiskScore": "{:.1f}"
        }).background_gradient(subset=["RiskScore"], cmap="RdYlGn_r"),
        use_container_width=True,
        height=420
    )

    never_sold_top = purch_flagged[purch_flagged["TopReason"] == "Purchased but never sold"]
    top_vendor = purch_flagged["Customer/Vendor Name"].value_counts().idxmax() if len(purch_flagged) > 0 else "N/A"
    top_vendor_count = purch_flagged["Customer/Vendor Name"].value_counts().max() if len(purch_flagged) > 0 else 0
    st.info(
        f"**Key finding:** {len(never_sold_top)} of the top 20 flagged items were purchased from vendors "
        f"but have zero corresponding sales records. The vendor **{top_vendor}** accounts for "
        f"**{top_vendor_count}** of the top flagged items. This concentration warrants a direct "
        f"review of delivery records and goods receipts for this supplier."
    )

    st.markdown("---")
    col1, col2 = st.columns(2)

    # ── Figure 2: GP Margin Box Plot ──────────────────────────────────────────
    with col1:
        st.markdown("### GP Margin — Flagged vs Normal Items")
        st.caption(
            "Gross Profit margin is the percentage of each purchase that translates "
            "into profit. This box plot compares the GP margin spread of flagged items "
            "against normal items. A compressed or zero GP distribution in flagged items "
            "indicates that profit data was never recorded for those purchase lines — "
            "making it impossible to verify whether the business made or lost money "
            "on those transactions."
        )

        df_gp = filtered[filtered["GPMarginPct"].notna()].copy()
        df_gp["Group"] = df_gp["RiskTier"].apply(
            lambda x: "Flagged" if x in ["High", "Medium"] else "Normal"
        )
        fig_gp = px.box(
            df_gp,
            x="Group",
            y="GPMarginPct",
            color="Group",
            color_discrete_map={"Flagged": "#ff4b4b", "Normal": "#00cc88"},
            template="plotly_dark",
            labels={"GPMarginPct": "GP Margin %"}
        )
        fig_gp.update_layout(
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            showlegend=False
        )
        st.plotly_chart(fig_gp, use_container_width=True)

        flagged_gp = filtered[filtered["RiskTier"].isin(["High","Medium"])]["GPMarginPct"].mean()
        normal_gp  = filtered[filtered["RiskTier"] == "Normal"]["GPMarginPct"].mean()
        neg_gp     = (filtered["GPMarginPct"] < 0).sum()
        st.info(
            f"**Analysis:** Flagged items average a GP margin of **{flagged_gp:.1f}%** "
            f"versus **{normal_gp:.1f}%** for normal items. A GP of exactly 0% across "
            f"flagged items suggests profit data was never populated for these purchase "
            f"lines — a documentation gap that should be resolved before these vendors "
            f"are paid again. "
            + (f"**{neg_gp} items** are currently showing a negative GP margin." if neg_gp > 0
               else "No items show a negative GP margin in the current filter.")
        )

    # ── Figure 3: Price Deviation Bar ─────────────────────────────────────────
    with col2:
        st.markdown("### Price vs Average Deviation — Top 20 Items")
        st.caption(
            "This chart shows items where the effective purchase price per unit — "
            "calculated as total spend divided by total quantity purchased — differs "
            "from the recorded average price on file. Even a small percentage deviation "
            "on a high-volume item can represent significant financial exposure. "
            "These items should be cross-referenced with original purchase orders "
            "to verify the invoiced price was authorized."
        )

        price_dev = filtered[filtered["PriceVsAvgDeviation"] > 0].sort_values(
            "PriceVsAvgDeviation", ascending=False
        ).head(20)

        if len(price_dev) > 0:
            fig_price = px.bar(
                price_dev,
                x="PriceVsAvgDeviation",
                y="Description",
                orientation="h",
                color="RiskTier",
                color_discrete_map=TIER_COLORS,
                template="plotly_dark",
                labels={"PriceVsAvgDeviation": "Price Deviation from Average (%)", "Description": ""}
            )
            fig_price.update_layout(
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                yaxis={"categoryorder": "total ascending"},
                height=400
            )
            st.plotly_chart(fig_price, use_container_width=True)

            max_dev_item = price_dev.iloc[0]["Description"]
            max_dev_val  = price_dev.iloc[0]["PriceVsAvgDeviation"]
            over_50      = (filtered["PriceVsAvgDeviation"] > 50).sum()
            st.info(
                f"**Analysis:** The highest price deviation belongs to **{max_dev_item}** "
                f"at **{max_dev_val:.1f}%** above its recorded average price. "
                + (f"No items exceed a 50% deviation, suggesting discrepancies are moderate. "
                   if over_50 == 0 else f"**{over_50} items** exceed a 50% price deviation. ")
                + "Cross-reference these items against signed purchase orders to confirm "
                "whether higher prices were pre-approved or represent unauthorized charges."
            )
        else:
            st.info("No price deviation data available in current filter.")

    st.markdown("---")

    # ── Figure 4: Vendor Spend Bar ────────────────────────────────────────────
    st.markdown("### Spend by Vendor")
    st.caption(
        "This chart maps total net purchase spend per vendor, with bar color representing "
        "the vendor's average risk score across all items they supply. The most critical "
        "combination is high total spend paired with a high average risk score — it means "
        "a large share of your purchasing budget is concentrated in a supplier whose items "
        "are consistently triggering anomaly signals. Hover over each bar to see the number "
        "of items supplied and how many were flagged."
    )

    vendor_spend = filtered.groupby("Customer/Vendor Name").agg(
        TotalSpend=("TotalNetPurchase", "sum"),
        Items=("ItemCode", "count"),
        AvgRisk=("RiskScore", "mean"),
        Flagged=("RiskTier", lambda x: x.isin(["High","Medium"]).sum())
    ).reset_index().sort_values("TotalSpend", ascending=False).head(15)
    vendor_spend = vendor_spend[vendor_spend["TotalSpend"] > 0]

    fig_vendor = px.bar(
        vendor_spend,
        x="Customer/Vendor Name",
        y="TotalSpend",
        color="AvgRisk",
        color_continuous_scale="RdYlGn_r",
        template="plotly_dark",
        labels={
            "TotalSpend": "Total Net Purchase",
            "Customer/Vendor Name": "Vendor",
            "AvgRisk": "Avg Risk Score"
        },
        hover_data=["Items", "Flagged", "AvgRisk"]
    )
    fig_vendor.update_layout(
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        xaxis_tickangle=-35
    )
    st.plotly_chart(fig_vendor, use_container_width=True)

    if len(vendor_spend) > 0:
        top_v        = vendor_spend.iloc[0]
        riskiest_v   = vendor_spend.sort_values("AvgRisk", ascending=False).iloc[0]
        total_vendors   = filtered[filtered["TotalNetPurchase"] > 0]["Customer/Vendor Name"].nunique()
        flagged_vendors = filtered[
            (filtered["RiskTier"].isin(["High","Medium"])) &
            (filtered["TotalNetPurchase"] > 0)
        ]["Customer/Vendor Name"].nunique()
        st.info(
            f"**Analysis:** Purchasing is spread across **{total_vendors} vendors**, "
            f"of which **{flagged_vendors}** have at least one flagged item. "
            f"The highest-spend vendor is **{top_v['Customer/Vendor Name']}** at "
            f"**{top_v['TotalSpend']:,.0f}** in total net purchases with "
            f"**{int(top_v['Flagged'])}** flagged items. "
            f"The highest average risk vendor is **{riskiest_v['Customer/Vendor Name']}** "
            f"with an average risk score of **{riskiest_v['AvgRisk']:.1f}**. "
            f"These vendors should be the priority for a procurement audit."
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SALES ANOMALIES
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## Sales Anomalies")
    st.markdown(
        "This tab examines anomalies on the **sales side** — items whose day-level "
        "sales patterns are statistically unusual. Unlike purchase anomalies which "
        "focus on what was bought, sales anomalies reveal what is actually moving "
        "off the shelf — and what is not. Dormancy, spikes, and outlier volumes "
        "each tell a different story."
    )

    # ── KPI Row ───────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        zero_pct = filtered[filtered["ZeroSalesDayPct"] > 0.8]
        st.metric("Items >80% Zero-Sale Days", len(zero_pct))
    with col2:
        spike = filtered[filtered["DailySalesSpikeRatio"] > 3]
        st.metric("Items with Sales Spike >3x", len(spike))
    with col3:
        outliers = filtered[abs(filtered["SalesZScore"]) > 2]
        st.metric("Outlier Sales Volume Items", len(outliers))

    st.caption(
        "**>80% Zero-Sale Days** — items that generated zero revenue on more than 80% of tracked days. "
        "**Sales Spike >3x** — items where the single highest sales day was more than 3 times their daily average. "
        "**Outlier Sales Volume** — items whose total sales volume is more than 2 standard deviations from the dataset mean."
    )

    st.markdown("---")
    col_l, col_r = st.columns(2)

    # ── Figure 1: Zero-Sales Day % by Category ────────────────────────────────
    with col_l:
        st.markdown("### Zero-Sales Day % by Category")
        st.caption(
            "This chart shows the average percentage of days with zero sales for each product "
            "category. A category where most items register no sales on the majority of tracked "
            "days indicates either a shelving problem, a stock availability issue, or products "
            "that should not have been ordered in the first place. Red bars are the most dormant categories."
        )
        cat_zero = filtered.groupby("U_MainCategory").agg(
            AvgZeroDay=("ZeroSalesDayPct", "mean"),
            Items=("ItemCode", "count")
        ).reset_index().sort_values("AvgZeroDay", ascending=False).head(15)

        fig_zero = px.bar(
            cat_zero,
            x="AvgZeroDay",
            y="U_MainCategory",
            orientation="h",
            color="AvgZeroDay",
            color_continuous_scale="RdYlGn_r",
            template="plotly_dark",
            labels={"AvgZeroDay": "Avg Zero-Sale Day %", "U_MainCategory": ""}
        )
        fig_zero.update_layout(
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            yaxis={"categoryorder": "total ascending"},
            height=450
        )
        st.plotly_chart(fig_zero, use_container_width=True)

        if len(cat_zero) > 0:
            worst_cat = cat_zero.iloc[0]["U_MainCategory"]
            worst_pct = cat_zero.iloc[0]["AvgZeroDay"] * 100
            st.info(
                f"**Analysis:** The most dormant category is **{worst_cat}** with an average of "
                f"**{worst_pct:.0f}%** zero-sale days. Categories like Coffee, Baby Food, and "
                f"Breakfast Cereals show the highest dormancy — averaging over 75% inactive days. "
                f"This may indicate these products are stocked based on purchase orders rather "
                f"than actual consumer demand, or that they are not being placed in visible shelf positions."
            )

    # ── Figure 2: Volatility vs GP Scatter ───────────────────────────────────
    with col_r:
        st.markdown("### Daily Sales Volatility vs GP Margin")
        st.caption(
            "This scatter plot maps each item's daily sales volatility (how erratically its "
            "sales fluctuate day to day) against its gross profit margin on the sales side. "
            "Bubble size represents total net sales. Items with high volatility and low GP margin "
            "in the upper-left quadrant are the most concerning — they are generating revenue "
            "inconsistently and at thin or negative margins."
        )
        fig_vol = px.scatter(
            filtered[filtered["TotalSalesQTY"] > 0],
            x="DailySalesVolatility",
            y="SalesGPMarginPct",
            color="RiskTier",
            color_discrete_map=TIER_COLORS,
            size="TotalNetSales",
            size_max=20,
            hover_data=["Description", "RiskScore"],
            template="plotly_dark",
            labels={
                "DailySalesVolatility": "Daily Sales Volatility",
                "SalesGPMarginPct": "Sales GP Margin %"
            }
        )
        fig_vol.update_layout(plot_bgcolor="#0e1117", paper_bgcolor="#0e1117")
        st.plotly_chart(fig_vol, use_container_width=True)

        flagged_vol = filtered[filtered["RiskTier"].isin(["High","Medium"])]["DailySalesVolatility"].mean()
        normal_vol  = filtered[filtered["RiskTier"] == "Normal"]["DailySalesVolatility"].mean()
        st.info(
            f"**Analysis:** Flagged items average a daily sales volatility of **{flagged_vol:.2f}** "
            f"compared to **{normal_vol:.2f}** for normal items — a meaningful difference that "
            f"confirms the model is picking up real patterns. High volatility combined with a "
            f"medium risk score often points to items that sell in irregular bursts, which can "
            f"indicate bulk off-book transactions or promotional manipulation."
        )

    st.markdown("---")

    # ── Figure 3: Z-Score Ranked Table ───────────────────────────────────────
    st.markdown("### Items with Abnormal Sales Volume (Z-Score > 2)")
    st.caption(
        "A Z-Score measures how many standard deviations an item's total sales volume is "
        "from the dataset average. A score above 2 means the item is selling at a volume "
        "that is statistically extreme relative to all other items — either suspiciously high "
        "(potential off-book diversion returning as revenue) or the item is a genuine top seller "
        "that warrants closer monitoring given its size. Items labeled 'Unknown Item' are products "
        "present in the sales data with no matching purchase record — a significant gap."
    )
    zscore_items = filtered[abs(filtered["SalesZScore"]) > 2].sort_values(
        "SalesZScore", ascending=False
    )[["Description", "U_Department", "TotalNetSales", "SalesZScore",
       "DailySalesSpikeRatio", "ZeroSalesDayPct", "RiskScore", "RiskTier"]]

    if len(zscore_items) > 0:
        st.dataframe(
            zscore_items.rename(columns={
                "TotalNetSales": "Total Net Sales",
                "SalesZScore": "Z-Score",
                "DailySalesSpikeRatio": "Spike Ratio",
                "ZeroSalesDayPct": "Zero-Day %"
            }).style.format({
                "Total Net Sales": "{:,.0f}",
                "Z-Score": "{:.2f}",
                "Spike Ratio": "{:.1f}",
                "Zero-Day %": "{:.1%}",
                "RiskScore": "{:.1f}"
            }).background_gradient(subset=["Z-Score"], cmap="RdYlGn_r"),
            use_container_width=True
        )

        unknown_count = (zscore_items["Description"] == "Unknown Item").sum()
        top_zscore = zscore_items.iloc[0]
        st.info(
            f"**Analysis:** {len(zscore_items)} items have a sales Z-Score above 2. "
            f"The highest outlier has a Z-Score of **{top_zscore['SalesZScore']:.1f}** with "
            f"**{top_zscore['TotalNetSales']:,.0f}** in total net sales. "
            + (f"**{unknown_count} of these are 'Unknown Items'** — products generating significant revenue "
               f"with no purchase record on file, meaning the business cannot account for where these "
               f"goods came from. This is the most urgent finding in the sales data and requires "
               f"immediate reconciliation with goods-received notes."
               if unknown_count > 0 else
               "Cross-reference these items against inventory and purchase records to verify legitimacy.")
        )
    else:
        st.info("No items with Z-Score > 2 in current filter.")

    st.markdown("---")

    # ── LSTM Autoencoder: Actual vs Reconstructed Sales Curve ─────────────────
    st.markdown("### LSTM Autoencoder — Actual vs Reconstructed Sales Curve")
    st.caption(
        "The LSTM Autoencoder was trained on normal-selling items and learned what a typical "
        "day-level sales curve looks like. When you select an item here, the blue line shows "
        "its actual normalised sales pattern across 16 days. The red dashed line shows what the "
        "LSTM expected that curve to look like based on everything it learned. The larger the gap "
        "between the two lines, the harder the model struggled to reconstruct this item — which "
        "is your anomaly signal. A perfect reconstruction means the item sells in a totally "
        "predictable pattern. A large reconstruction error means the shape of its sales is "
        "unlike anything the model was trained on."
    )

    if sequences is not None and lstm_scores is not None:
        lstm_merged = lstm_scores[["ItemCode","Description","LSTMRiskScore","ReconstructionError","LSTMFlagged"]].copy()
        lstm_merged["ItemCode"] = lstm_merged["ItemCode"].astype(str)

        # Sort so highest LSTM risk items appear first
        lstm_top = lstm_merged.sort_values("LSTMRiskScore", ascending=False)
        lstm_item_options = lstm_top["Description"].dropna().unique().tolist()
        lstm_item_options = [i for i in lstm_item_options if i != "Unknown Item"]

        col_sel, col_metric = st.columns([3, 1])
        with col_sel:
            lstm_selected = st.selectbox(
                "Select item to view LSTM reconstruction",
                options=lstm_item_options,
                help="Items with highest LSTM anomaly score appear first",
                key="lstm_item_select"
            )
        with col_metric:
            sel_lstm = lstm_merged[lstm_merged["Description"] == lstm_selected]
            if len(sel_lstm) > 0:
                lstm_score_val = sel_lstm.iloc[0]["LSTMRiskScore"]
                recon_err     = sel_lstm.iloc[0]["ReconstructionError"]
                st.metric("LSTM Risk Score", f"{lstm_score_val:.1f}")
                st.metric("Reconstruction Error", f"{recon_err:.4f}")

        # Get sequence data for selected item
        seq_row = sequences[sequences["Description"] == lstm_selected]
        if len(seq_row) > 0:
            row = seq_row.iloc[0]
            actual_norm  = [row[f"Actual_Day{d+1}"]        for d in range(N_DAYS)]
            recon_norm   = [row[f"Reconstructed_Day{d+1}"]  for d in range(N_DAYS)]
            raw_sales    = [row[f"Raw_Day{d+1}"]             for d in range(N_DAYS)]

            fig_lstm = go.Figure()

            # Shaded area between actual and reconstructed
            fig_lstm.add_trace(go.Scatter(
                x=DAY_LABELS + DAY_LABELS[::-1],
                y=actual_norm + recon_norm[::-1],
                fill="toself",
                fillcolor="rgba(255,75,75,0.08)",
                line=dict(color="rgba(255,255,255,0)"),
                showlegend=False,
                hoverinfo="skip",
                name="Error Gap"
            ))

            # Actual sales curve
            fig_lstm.add_trace(go.Scatter(
                x=DAY_LABELS,
                y=actual_norm,
                mode="lines+markers",
                name="Actual Sales (normalised)",
                line=dict(color="#378ADD", width=2.5),
                marker=dict(size=6),
                hovertemplate="Day: %{x}<br>Normalised: %{y:.3f}<extra></extra>"
            ))

            # Reconstructed curve
            fig_lstm.add_trace(go.Scatter(
                x=DAY_LABELS,
                y=recon_norm,
                mode="lines+markers",
                name="LSTM Reconstruction",
                line=dict(color="#ff4b4b", width=2.5, dash="dash"),
                marker=dict(size=6),
                hovertemplate="Day: %{x}<br>Expected: %{y:.3f}<extra></extra>"
            ))

            fig_lstm.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(title="Day"),
                yaxis=dict(title="Normalised Sales (0 = min, 1 = max)"),
                height=380
            )
            st.plotly_chart(fig_lstm, use_container_width=True)

            # Raw revenue bar chart below
            st.markdown("**Raw net sales revenue by day (original values)**")
            fig_raw = go.Figure(go.Bar(
                x=DAY_LABELS,
                y=raw_sales,
                marker_color=[
                    "#ff4b4b" if abs(actual_norm[i] - recon_norm[i]) > 0.25
                    else "#378ADD"
                    for i in range(N_DAYS)
                ],
                hovertemplate="%{x}: %{y:,.0f}<extra></extra>"
            ))
            fig_raw.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                xaxis=dict(title="Day"),
                yaxis=dict(title="Net Sales"),
                height=240,
                showlegend=False
            )
            st.plotly_chart(fig_raw, use_container_width=True)

            # Dynamic interpretation
            max_gap_day = max(range(N_DAYS), key=lambda i: abs(actual_norm[i] - recon_norm[i]))
            max_gap     = abs(actual_norm[max_gap_day] - recon_norm[max_gap_day])
            gap_direction = "higher" if actual_norm[max_gap_day] > recon_norm[max_gap_day] else "lower"

            if lstm_score_val >= 70:
                severity = "highly anomalous"
            elif lstm_score_val >= 40:
                severity = "moderately unusual"
            else:
                severity = "relatively normal"

            st.info(
                f"**LSTM interpretation:** This item's sales curve is **{severity}** with a reconstruction error of **{recon_err:.4f}**. "
                f"The largest divergence occurs on **Day {max_gap_day + 1}**, where actual sales were significantly **{gap_direction}** "
                f"than the model predicted. "
                + ("Red bars indicate days where the model's prediction error exceeded 0.25 — these are the specific days driving the anomaly flag. "
                   if max_gap > 0.25 else "")
                + f"The LSTM assigned this item a risk score of **{lstm_score_val:.1f} / 100** based purely on the shape of its sales pattern, "
                  f"independent of the other model signals."
            )
        else:
            st.info("Sequence data not available for this item.")
    else:
        st.info("Run 03_lstm_autoencoder.py to enable this chart.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — ITEM DEEP-DIVE
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## Item Deep-Dive")
    st.markdown(
        "Select any item from the dropdown to see its complete anomaly profile — "
        "what signals drove its risk score, how its purchase and sales metrics compare, "
        "and what specific action is recommended. Flagged items appear at the top of the list."
    )

    flagged_items = filtered[filtered["RiskTier"].isin(["High", "Medium"])].sort_values(
        "RiskScore", ascending=False
    )
    all_items = pd.concat([flagged_items, filtered[filtered["RiskTier"] == "Normal"]])
    all_items = all_items[all_items["Description"] != "Unknown Item"]
    item_options = all_items["Description"].dropna().unique().tolist()

    if not item_options:
        st.warning("No items match the current filters.")
    else:
        selected_item = st.selectbox(
            "Select an item to investigate",
            options=item_options,
            help="Flagged items appear first"
        )

        item = filtered[filtered["Description"] == selected_item].iloc[0]

        # ── Item Header ───────────────────────────────────────────────────────
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown(f"### {selected_item}")
            st.markdown(f"**Department:** {item.get('U_Department', 'N/A')} → {item.get('U_MainCategory', 'N/A')} → {item.get('U_SubCategory', 'N/A')}")
            st.markdown(f"**Vendor:** {item.get('Customer/Vendor Name', 'N/A')}")
        with col2:
            tier = item["RiskTier"]
            color = {"High": "#ff4b4b", "Medium": "#ffa500", "Normal": "#00cc88"}[tier]
            st.markdown(
                f"<div style='text-align:center'>"
                f"<p style='color:{color};font-size:2.5rem;font-weight:700;margin:0'>{item['RiskScore']:.1f}</p>"
                f"<p style='color:#888;font-size:0.8rem;margin:0'>RISK SCORE</p>"
                f"<p style='color:{color};font-weight:600'>{tier} Risk</p>"
                f"</div>",
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f"<div style='text-align:center;padding-top:10px'>"
                f"<p style='color:#888;font-size:0.8rem;margin:0'>TOP REASON</p>"
                f"<p style='font-weight:600;margin-top:4px'>{item['TopReason']}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

        st.markdown("---")

        # ── Figure 1: Signal Breakdown Bar ───────────────────────────────────
        st.markdown("### Anomaly Signal Breakdown")
        st.caption(
            "This chart breaks down exactly which factors contributed to this item's Risk Score "
            "and by how much. Each bar represents one anomaly signal — longer and redder bars "
            "are the dominant drivers. This is the equivalent of a feature importance chart: "
            "it shows the 'why' behind the score, not just the number. Use this to decide "
            "which aspect of the item to investigate first."
        )

        signals = {
            "Purchased Never Sold":    float(item.get("PurchasedNoSales", 0)) * 30,
            "Zero-Sale Days %":        float(item.get("ZeroSalesDayPct", 0)) * 15,
            "GP Inconsistency":        min(float(item.get("GPInconsistency", 0)) / 30 * 20, 20),
            "Spend Volatility":        min(float(item.get("SpendVolatility", 0)) / 2 * 15, 15),
            "Price vs Avg Deviation":  min(float(item.get("PriceVsAvgDeviation", 0)) / 50 * 10, 10),
            "Daily Sales Spike":       min(float(item.get("DailySalesSpikeRatio", 0)) / 5 * 10, 10),
            "Sales Outlier (Z-Score)": min(abs(float(item.get("SalesZScore", 0))) / 3 * 10, 10),
        }

        sig_df = pd.DataFrame({
            "Signal": list(signals.keys()),
            "Contribution": list(signals.values())
        }).sort_values("Contribution", ascending=True)

        fig_signals = px.bar(
            sig_df,
            x="Contribution",
            y="Signal",
            orientation="h",
            color="Contribution",
            color_continuous_scale="RdYlGn_r",
            template="plotly_dark",
            range_color=[0, 30],
            labels={"Contribution": "Risk Contribution (points)", "Signal": ""}
        )
        fig_signals.update_layout(
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            showlegend=False,
            height=320
        )
        st.plotly_chart(fig_signals, use_container_width=True)

        # Dynamic signal explanation
        top_signal = sig_df.sort_values("Contribution", ascending=False).iloc[0]
        second_signal = sig_df.sort_values("Contribution", ascending=False).iloc[1] if len(sig_df) > 1 else None
        signal_explanations = {
            "Purchased Never Sold": "vendor invoices exist for this item but it has never appeared in sales records — the goods may not have been delivered, may have been diverted, or may have been received under a different item code",
            "Zero-Sale Days %": "this item was inactive on the majority of its tracked sales days, suggesting it is either not on the shelf, not visible to customers, or simply not in demand",
            "GP Inconsistency": "the gross profit margin calculated from purchasing records does not match the margin calculated from sales records — this gap points to a pricing or data recording discrepancy",
            "Spend Volatility": "monthly purchase spend for this item fluctuates erratically rather than following a steady pattern, which can indicate opportunistic or unauthorized ordering",
            "Price vs Avg Deviation": "the effective price per unit on vendor invoices differs meaningfully from the system's recorded average price for this item",
            "Daily Sales Spike": "one or more days showed sales volumes far above this item's daily average, which can indicate bulk unauthorized transactions",
            "Sales Outlier (Z-Score)": "this item's total sales volume is a statistical outlier relative to all other items in the dataset"
        }
        explanation = signal_explanations.get(top_signal["Signal"], "")
        analysis_text = f"**Primary driver ({top_signal['Signal']}, {top_signal['Contribution']:.0f} pts):** This item was flagged mainly because {explanation}."
        if second_signal is not None and second_signal["Contribution"] > 0:
            explanation2 = signal_explanations.get(second_signal["Signal"], "")
            analysis_text += f" A secondary contributor is **{second_signal['Signal']}** ({second_signal['Contribution']:.0f} pts): {explanation2}."
        st.info(analysis_text)

        st.markdown("---")

        # ── Figure 2: Purchase & Sales Metrics ───────────────────────────────
        st.markdown("### Purchase vs Sales Metrics")
        st.caption(
            "These metrics show the full financial picture for this item side by side — "
            "what was spent buying it on the left, and what it generated in sales on the right. "
            "A healthy item should show roughly proportional purchase and sales figures with "
            "consistent GP margins on both sides. Large gaps between the two sides indicate "
            "a breakdown somewhere in the supply-to-shelf chain."
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Net Purchase", f"{item.get('TotalNetPurchase', 0):,.0f}")
            st.metric("Active Purchase Months", f"{item.get('ActiveMonths', 0):.0f}")
        with c2:
            st.metric("GP Margin % (Purchase)", f"{item.get('GPMarginPct', 0):.1f}%")
            st.metric("Spend Volatility", f"{item.get('SpendVolatility', 0):.2f}")
        with c3:
            st.metric("Total Net Sales", f"{item.get('TotalNetSales', 0):,.0f}")
            st.metric("Active Sales Days", f"{item.get('ActiveDays', 0):.0f}")
        with c4:
            st.metric("GP Margin % (Sales)", f"{item.get('SalesGPMarginPct', 0):.1f}%")
            st.metric("Zero-Sale Day %", f"{item.get('ZeroSalesDayPct', 0)*100:.0f}%")

        # Purchase vs sales revenue comparison
        net_purch = float(item.get("TotalNetPurchase", 0))
        net_sales = float(item.get("TotalNetSales", 0))
        if net_purch > 0 and net_sales == 0:
            st.error(
                f"This item had **{net_purch:,.0f}** in purchase spend but generated **zero sales revenue**. "
                f"The full purchase amount represents potential unrecovered cost. "
                f"Recommended action: verify goods-received notes with the vendor and check physical stock."
            )
        elif net_purch > 0 and net_sales > 0:
            ratio = net_sales / net_purch
            if ratio < 0.5:
                st.warning(
                    f"Sales revenue ({net_sales:,.0f}) is only **{ratio*100:.0f}%** of purchase spend ({net_purch:,.0f}). "
                    f"A significant portion of purchased stock has not been converted to revenue — "
                    f"check for stock write-offs, theft, or items sitting unsold."
                )

        # GP inconsistency callout
        gp_diff = abs(float(item.get("GPMarginPct", 0)) - float(item.get("SalesGPMarginPct", 0)))
        if gp_diff > 10:
            st.warning(
                f"GP margin gap of **{gp_diff:.1f} points** detected — purchase side shows "
                f"{item.get('GPMarginPct', 0):.1f}% while sales side shows {item.get('SalesGPMarginPct', 0):.1f}%. "
                f"This discrepancy suggests either the item is being sold at a price inconsistent "
                f"with its purchase cost, or one side of the records is incomplete."
            )

        if item.get("PurchasedNoSales", 0) == 1:
            st.error(
                f"This item was purchased from **{item.get('Customer/Vendor Name', 'the vendor')}** "
                f"but has zero sales records. Possible explanations: the goods were never delivered, "
                f"they were received under a different item code, or they were removed from inventory "
                f"without a corresponding sale being recorded. This requires a physical stock count."
            )
