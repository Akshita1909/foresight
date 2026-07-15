"""
app/dashboard.py — Project FORESIGHT — D5: Planning Dashboard
Run locally: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="FORESIGHT — NorthBay Living",
    page_icon="📦",
    layout="wide",
)

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"

@st.cache_data
def load_data():
    weekly = pd.read_parquet(PROC / "weekly_sales.parquet")
    sku    = pd.read_parquet(PROC / "sku_master_clean.parquet")
    fc     = pd.read_parquet(PROC / "lgb_forecasts.parquet")
    risk   = pd.read_parquet(PROC / "risk_scores.parquet")
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    fc["week_start"]     = pd.to_datetime(fc["week_start"])
    weekly = weekly.merge(sku[["sku_id","category","subcategory"]], on="sku_id", how="left")
    return weekly, sku, fc, risk

try:
    weekly, sku, fc, risk = load_data()
    data_loaded = True
except FileNotFoundError as e:
    data_loaded = False
    missing_file = str(e)

if not data_loaded:
    st.error("⚠️ Data files not found.")
    st.markdown(f"""
    **Missing:** `{missing_file}`

    Place these files in `data/processed/`:
    - `weekly_sales.parquet`
    - `sku_master_clean.parquet`
    - `lgb_forecasts.parquet`
    - `risk_scores.parquet`

    These come from your Colab Week 3 outputs zip.
    """)
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("📦 FORESIGHT")
st.sidebar.caption("NorthBay Living — Planning Dashboard")
st.sidebar.divider()

categories = ["All"] + sorted(weekly["category"].dropna().unique().tolist())
selected_cat = st.sidebar.selectbox("Category", categories)

quadrant_options = ["All"] + sorted(risk["quadrant"].unique().tolist())
selected_quadrant = st.sidebar.selectbox("Risk Quadrant", quadrant_options)

sku_list = sorted(weekly["sku_id"].unique().tolist())
selected_sku = st.sidebar.selectbox("Drill into SKU (optional)", ["— None —"] + sku_list)

st.sidebar.divider()
st.sidebar.caption(f"Data through: {weekly['week_start'].max().date()}")
st.sidebar.caption(f"Forecast horizon: {fc['week_start'].nunique()} weeks")

# ── Filter risk table ─────────────────────────────────────────────────────────
risk_filtered = risk.copy()
if selected_cat != "All":
    risk_filtered = risk_filtered[risk_filtered["category"] == selected_cat]
if selected_quadrant != "All":
    risk_filtered = risk_filtered[risk_filtered["quadrant"] == selected_quadrant]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Demand & Inventory Planning Dashboard")
st.caption("Project FORESIGHT · NorthBay Living · LightGBM forecast · WAPE 31.0% vs baseline 37.6%")

# ── KPI cards ─────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🔴 Reorder Now",
              f"{(risk_filtered['quadrant']=='REORDER NOW').sum()} SKUs")
with col2:
    st.metric("🟣 Markdown / Clear",
              f"{(risk_filtered['quadrant']=='MARKDOWN/CLEAR').sum()} SKUs")
with col3:
    st.metric("💰 Revenue at Risk",
              f"₹{risk_filtered['stockout_rupee'].sum()/1e6:.1f}M")
with col4:
    st.metric("🔒 Capital Locked",
              f"₹{risk_filtered['overstock_rupee'].sum()/1e6:.1f}M")

st.divider()

if len(risk_filtered) == 0:
    st.info("No SKUs match the current filters.")
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📋 Action List", "📊 Risk Grid", "📈 SKU Forecast"])

with tab1:
    st.subheader("Prioritised Action List")
    action_filter = st.radio("Show:", ["Reorder Now","Markdown / Clear","Watch / Volatile","All"], horizontal=True)
    quad_map = {"Reorder Now":"REORDER NOW","Markdown / Clear":"MARKDOWN/CLEAR",
                "Watch / Volatile":"WATCH/VOLATILE","All":None}
    target_quad = quad_map[action_filter]
    display_df = risk_filtered.copy()
    if target_quad:
        display_df = display_df[display_df["quadrant"]==target_quad]
    display_df = display_df.sort_values(
        "stockout_rupee" if target_quad in [None,"REORDER NOW"] else "overstock_rupee",
        ascending=False)

    if len(display_df) == 0:
        st.info(f"No SKUs in '{action_filter}'.")
    else:
        show = display_df[["sku_id","category","quadrant","on_hand_units",
                            "avg_weekly_demand","stockout_risk","overstock_risk",
                            "action","stockout_rupee","overstock_rupee"]].copy()
        show.columns = ["SKU","Category","Status","On Hand","Avg Wkly Demand",
                        "Stockout Risk","Overstock Risk","Action","₹ At Risk","₹ Locked"]
        show["Avg Wkly Demand"] = show["Avg Wkly Demand"].round(1)
        show["Stockout Risk"]   = show["Stockout Risk"].round(2)
        show["Overstock Risk"]  = show["Overstock Risk"].round(2)
        show["₹ At Risk"] = show["₹ At Risk"].apply(lambda x: f"₹{x:,.0f}")
        show["₹ Locked"]  = show["₹ Locked"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(show, use_container_width=True, hide_index=True, height=450)
        st.caption(f"{len(show)} SKUs")

with tab2:
    st.subheader("SKU Risk Decisioning Grid")
    st.caption("Bubble size = revenue at stake · green = healthy · red = reorder now")
    Q_COLORS = {"REORDER NOW":"#F03E3E","MARKDOWN/CLEAR":"#7950F2",
                "WATCH/VOLATILE":"#F59F00","HEALTHY":"#40C057"}
    fig = px.scatter(
        risk_filtered, x="overstock_risk", y="stockout_risk",
        color="quadrant", color_discrete_map=Q_COLORS,
        size=risk_filtered["stockout_rupee"].clip(lower=1000),
        hover_data=["sku_id","category","on_hand_units","avg_weekly_demand"],
        size_max=40,
        labels={"overstock_risk":"Overstock Risk →","stockout_risk":"↑ Stockout Risk"},
    )
    fig.add_hline(y=0.45, line_dash="dash", line_color="grey")
    fig.add_vline(x=0.45, line_dash="dash", line_color="grey")
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Forecast vs Actual — SKU Detail")
    all_skus = sorted(risk["sku_id"].unique().tolist())
    target_sku = selected_sku if selected_sku != "— None —" else st.selectbox(
        "Select SKU", all_skus)

    if target_sku:
        hist    = weekly[weekly["sku_id"]==target_sku].sort_values("week_start")
        sku_fc  = fc[fc["sku_id"]==target_sku].sort_values("week_start")
        sku_row = risk[risk["sku_id"]==target_sku]

        if len(hist) == 0:
            st.warning("No history for this SKU.")
        else:
            c1,c2,c3 = st.columns(3)
            with c1: st.metric("Category", hist["category"].iloc[0] if "category" in hist.columns else "—")
            with c2: st.metric("Status", sku_row["quadrant"].iloc[0] if len(sku_row)>0 else "—")
            with c3: st.metric("On Hand", int(sku_row["on_hand_units"].iloc[0]) if len(sku_row)>0 else "—")

            fig2 = go.Figure()
            recent = hist.tail(30)
            fig2.add_trace(go.Scatter(x=recent["week_start"], y=recent["units_sold"],
                mode="lines+markers", name="Actual", line=dict(color="#4C6EF5", width=2)))
            if len(sku_fc) > 0:
                fig2.add_trace(go.Scatter(x=sku_fc["week_start"], y=sku_fc["forecast_lgb"],
                    mode="lines+markers", name="LightGBM forecast",
                    line=dict(color="#40C057", width=2.5)))
                if "forecast_baseline" in sku_fc.columns:
                    fig2.add_trace(go.Scatter(x=sku_fc["week_start"], y=sku_fc["forecast_baseline"],
                        mode="lines", name="Baseline", line=dict(color="#F03E3E", width=1.5, dash="dash")))
            fig2.update_layout(title=f"{target_sku} — Demand & Forecast",
                               xaxis_title="Week", yaxis_title="Units", height=420)
            st.plotly_chart(fig2, use_container_width=True)

            if len(sku_row) > 0:
                r = sku_row.iloc[0]
                st.info(f"**Action:** {r['action']} · Stockout risk: {r['stockout_risk']:.2f} · "
                        f"Overstock risk: {r['overstock_risk']:.2f}")

st.divider()
st.caption("Project FORESIGHT · Zidio Internship · LightGBM WAPE 31.0% vs seasonal-naive baseline 37.6%")
