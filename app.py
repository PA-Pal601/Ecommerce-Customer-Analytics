"""
InsightEngine — E-Commerce Customer Analytics Dashboard
=========================================================
A Streamlit dashboard that ties together the full analytics pipeline:
Dataset -> Cleaning -> EDA -> RFM -> Segmentation -> Churn -> Recommendations.

Run with:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="InsightEngine | E-Commerce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

SEGMENT_COLORS = {
    "Champions": "#16a34a",
    "Loyal Customers": "#2563eb",
    "Potential Loyalists": "#f59e0b",
    "At Risk": "#dc2626",
}


# --------------------------------------------------------------------------
# Data / model loading (cached)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading transaction data...")
def load_data():
    missing = [
        f.name for f in [
            DATA_DIR / "cleaned_data.csv",
            DATA_DIR / "customer_features_churn.csv",
            DATA_DIR / "item_similarity.csv",
            DATA_DIR / "purchase_matrix.csv",
            DATA_DIR / "product_catalog.csv",
        ] if not f.exists()
    ]
    if missing:
        return None

    df = pd.read_csv(DATA_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"])
    customers = pd.read_csv(DATA_DIR / "customer_features_churn.csv")
    item_sim = pd.read_csv(DATA_DIR / "item_similarity.csv", index_col=0)
    item_sim.columns = item_sim.columns.astype(str)
    item_sim.index = item_sim.index.astype(str)
    purchase_matrix = pd.read_csv(DATA_DIR / "purchase_matrix.csv", index_col=0)
    purchase_matrix.columns = purchase_matrix.columns.astype(str)
    product_catalog = (
        pd.read_csv(DATA_DIR / "product_catalog.csv", index_col=0)["Description"].to_dict()
    )
    return df, customers, item_sim, purchase_matrix, product_catalog


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    kmeans_path = MODELS_DIR / "kmeans_model.pkl"
    churn_path = MODELS_DIR / "churn_model.pkl"
    label_map_path = MODELS_DIR / "cluster_label_map.json"

    if not (kmeans_path.exists() and churn_path.exists() and label_map_path.exists()):
        return None

    kmeans_pipeline = joblib.load(kmeans_path)
    with open(label_map_path) as f:
        cluster_label_map = {int(k): v for k, v in json.load(f).items()}
    churn_artifact = joblib.load(churn_path)
    return kmeans_pipeline, cluster_label_map, churn_artifact


data_bundle = load_data()
model_bundle = load_models()

if data_bundle is None or model_bundle is None:
    st.error(
        "⚠️ Required data or model files are missing.\n\n"
        "Please run the notebooks in order first "
        "(`01_data_cleaning` → `02_eda` → `03_segmentation` → `04_churn` → "
        "`05_recommender`) so that `data/` and `models/` are populated, "
        "then restart the app."
    )
    st.stop()

df, customers, item_sim, purchase_matrix, product_catalog = data_bundle
kmeans_pipeline, cluster_label_map, churn_artifact = model_bundle
churn_model = churn_artifact["model"]
feature_cols = churn_artifact["feature_cols"]
churn_window_days = churn_artifact["churn_window_days"]

# churn probability for every known customer (used across a few tabs)
customers = customers.copy()
customers["ChurnProbability"] = churn_model.predict_proba(customers[feature_cols])[:, 1]


# --------------------------------------------------------------------------
# Shared helper functions
# --------------------------------------------------------------------------
def kpi_card(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


def predict_segment(recency, frequency, monetary):
    feats = pd.DataFrame(
        {
            "Recency": [recency],
            "Frequency": [np.log1p(frequency)],
            "Monetary": [np.log1p(max(monetary, 0))],
        }
    )
    cluster = int(kmeans_pipeline.predict(feats)[0])
    return cluster_label_map.get(cluster, f"Segment {cluster}")


def recommend_for_customer(customer_id, top_n=5):
    if customer_id not in purchase_matrix.index:
        return popularity_fallback(top_n), "popularity (new customer)"

    customer_vector = purchase_matrix.loc[customer_id]
    already_bought = customer_vector[customer_vector > 0].index
    if len(already_bought) == 0:
        return popularity_fallback(top_n), "popularity (no purchase history)"

    scores = item_sim[already_bought].dot(customer_vector[already_bought])
    scores = scores.drop(index=already_bought, errors="ignore")
    scores = scores.sort_values(ascending=False).head(top_n)

    if scores.empty or scores.max() == 0:
        return popularity_fallback(top_n), "popularity (no similar items found)"

    out = pd.DataFrame(
        {
            "StockCode": scores.index,
            "Description": [product_catalog.get(s, "UNKNOWN") for s in scores.index],
            "Score": scores.values.round(3),
        }
    )
    return out, "item-based collaborative filtering"


def popularity_fallback(top_n=5):
    pop = (
        df.groupby("StockCode")
        .agg(Revenue=("TotalPrice", "sum"))
        .sort_values("Revenue", ascending=False)
        .head(top_n)
        .reset_index()
    )
    pop["Description"] = pop["StockCode"].map(product_catalog)
    return pop[["StockCode", "Description", "Revenue"]]


def similar_products(stock_code, top_n=5):
    if stock_code not in item_sim.columns:
        return pd.DataFrame(columns=["StockCode", "Description", "Similarity"])
    scores = item_sim[stock_code].drop(index=stock_code).sort_values(ascending=False).head(top_n)
    return pd.DataFrame(
        {
            "StockCode": scores.index,
            "Description": [product_catalog.get(s, "UNKNOWN") for s in scores.index],
            "Similarity": scores.values.round(3),
        }
    )


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
st.sidebar.title("📊 InsightEngine")
st.sidebar.caption("E-Commerce Customer Analytics Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview",
        "🔍 Exploratory Analysis",
        "🎯 RFM & Segmentation",
        "⚠️ Churn Prediction",
        "🛒 Recommendations",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Pipeline:** Dataset → Cleaning → EDA → RFM → Segmentation → "
    "Churn → Recommendations → Dashboard"
)
st.sidebar.caption(f"Data through {df['InvoiceDate'].max().date()} · "
                    f"{customers.shape[0]:,} customers · {df.shape[0]:,} line items")


# ==========================================================================
# PAGE 1: OVERVIEW
# ==========================================================================
if page == "🏠 Overview":
    st.title("🏠 Business Overview")
    st.caption("High-level snapshot of revenue, customers, and churn risk.")

    total_revenue = df["TotalPrice"].sum()
    n_orders = df["InvoiceNo"].nunique()
    n_customers = customers.shape[0]
    aov = total_revenue / n_orders
    churn_rate = customers["Churned"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_card(c1, "Total Revenue", f"${total_revenue:,.0f}")
    kpi_card(c2, "Total Orders", f"{n_orders:,}")
    kpi_card(c3, "Unique Customers", f"{n_customers:,}")
    kpi_card(c4, "Avg Order Value", f"${aov:,.2f}")
    kpi_card(c5, "Churn Rate", f"{churn_rate:.1%}",
              help_text=f"No purchase in last {churn_window_days} days")

    st.divider()

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Monthly Revenue Trend")
        monthly = (
            df.set_index("InvoiceDate").resample("MS")["TotalPrice"].sum().reset_index()
        )
        fig = px.line(monthly, x="InvoiceDate", y="TotalPrice", markers=True)
        fig.update_traces(line_color="#2563eb")
        fig.update_layout(yaxis_title="Revenue ($)", xaxis_title="Month", height=380)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Customer Segments")
        seg_counts = customers["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Customers"]
        fig = px.pie(
            seg_counts, names="Segment", values="Customers", hole=0.5,
            color="Segment", color_discrete_map=SEGMENT_COLORS,
        )
        fig.update_layout(height=380, showlegend=True, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Revenue Contribution by Segment")
    seg_revenue = (
        customers.groupby("Segment")["Monetary"].sum().sort_values(ascending=False).reset_index()
    )
    fig = px.bar(
        seg_revenue, x="Segment", y="Monetary", color="Segment",
        color_discrete_map=SEGMENT_COLORS, text_auto=".2s",
    )
    fig.update_layout(yaxis_title="Revenue ($)", showlegend=False, height=350)
    st.plotly_chart(fig, width="stretch")


# ==========================================================================
# PAGE 2: EXPLORATORY ANALYSIS
# ==========================================================================
elif page == "🔍 Exploratory Analysis":
    st.title("🔍 Exploratory Data Analysis")
    st.caption("Sales trends, top products, and customer behavior patterns.")

    with st.expander("Filters", expanded=False):
        countries = sorted(df["Country"].unique())
        selected_countries = st.multiselect("Country", countries, default=[])
        min_date, max_date = df["InvoiceDate"].min().date(), df["InvoiceDate"].max().date()
        date_range = st.slider(
            "Date range", min_value=min_date, max_value=max_date,
            value=(min_date, max_date),
        )

    filtered = df.copy()
    if selected_countries:
        filtered = filtered[filtered["Country"].isin(selected_countries)]
    filtered = filtered[
        (filtered["InvoiceDate"].dt.date >= date_range[0])
        & (filtered["InvoiceDate"].dt.date <= date_range[1])
    ]

    if filtered.empty:
        st.warning("No data for the selected filters.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 Products by Revenue")
        top_products = (
            filtered.groupby("Description")["TotalPrice"].sum()
            .sort_values(ascending=False).head(10).reset_index()
        )
        fig = px.bar(
            top_products.sort_values("TotalPrice"), x="TotalPrice", y="Description",
            orientation="h", color_discrete_sequence=["#f59e0b"],
        )
        fig.update_layout(xaxis_title="Revenue ($)", yaxis_title="", height=400)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Top 10 Countries by Revenue")
        top_countries = (
            filtered.groupby("Country")["TotalPrice"].sum()
            .sort_values(ascending=False).head(10).reset_index()
        )
        fig = px.bar(
            top_countries.sort_values("TotalPrice"), x="TotalPrice", y="Country",
            orientation="h", color_discrete_sequence=["#dc2626"],
        )
        fig.update_layout(xaxis_title="Revenue ($)", yaxis_title="", height=400)
        st.plotly_chart(fig, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Orders by Day of Week")
        wk = filtered.drop_duplicates("InvoiceNo").assign(
            weekday=lambda d: d["InvoiceDate"].dt.day_name()
        )
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        wk_counts = wk["weekday"].value_counts().reindex(order).reset_index()
        wk_counts.columns = ["Weekday", "Orders"]
        fig = px.bar(wk_counts, x="Weekday", y="Orders", color_discrete_sequence=["#2563eb"])
        fig.update_layout(height=350)
        st.plotly_chart(fig, width="stretch")

    with col4:
        st.subheader("Order Value Distribution")
        order_value = filtered.groupby("InvoiceNo")["TotalPrice"].sum()
        order_value = order_value[order_value < order_value.quantile(0.99)]
        fig = px.histogram(order_value, nbins=40, color_discrete_sequence=["#7c3aed"])
        fig.update_layout(
            xaxis_title="Order Value ($)", yaxis_title="Count", showlegend=False, height=350
        )
        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"Showing {filtered['InvoiceNo'].nunique():,} orders from "
        f"{filtered['CustomerID'].nunique():,} customers in the selected range."
    )


# ==========================================================================
# PAGE 3: RFM & SEGMENTATION
# ==========================================================================
elif page == "🎯 RFM & Segmentation":
    st.title("🎯 RFM Analysis & Customer Segmentation")
    st.caption(
        "Recency, Frequency, and Monetary value clustered into segments with K-Means."
    )

    seg_summary = (
        customers.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            TotalRevenue=("Monetary", "sum"),
        )
        .round(1)
        .sort_values("TotalRevenue", ascending=False)
    )
    st.subheader("Segment Summary")
    st.dataframe(
        seg_summary.style.format(
            {"AvgRecency": "{:.0f} days", "AvgFrequency": "{:.1f}",
             "AvgMonetary": "${:,.2f}", "TotalRevenue": "${:,.0f}"}
        ),
        width="stretch",
    )

    st.subheader("Segment Scatter Plots")
    tab1, tab2, tab3 = st.tabs(["Frequency vs Monetary", "Recency vs Frequency", "Recency vs Monetary"])
    scatter_kwargs = dict(
        color="Segment", color_discrete_map=SEGMENT_COLORS,
        hover_data=["CustomerID", "Recency", "Frequency", "Monetary"], opacity=0.65,
    )
    with tab1:
        fig = px.scatter(customers, x="Frequency", y="Monetary", **scatter_kwargs)
        fig.update_layout(height=450)
        st.plotly_chart(fig, width="stretch")
    with tab2:
        fig = px.scatter(customers, x="Recency", y="Frequency", **scatter_kwargs)
        fig.update_layout(height=450)
        st.plotly_chart(fig, width="stretch")
    with tab3:
        fig = px.scatter(customers, x="Recency", y="Monetary", **scatter_kwargs)
        fig.update_layout(height=450)
        st.plotly_chart(fig, width="stretch")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔎 Look up a customer")
        cust_id = st.selectbox(
            "Customer ID", sorted(customers["CustomerID"].unique()), key="rfm_lookup"
        )
        row = customers[customers["CustomerID"] == cust_id].iloc[0]
        st.markdown(f"**Segment:** :{'green' if row['Segment']=='Champions' else 'blue'}[{row['Segment']}]")
        m1, m2, m3 = st.columns(3)
        m1.metric("Recency", f"{row['Recency']:.0f} days")
        m2.metric("Frequency", f"{row['Frequency']:.0f} orders")
        m3.metric("Monetary", f"${row['Monetary']:,.2f}")

    with col2:
        st.subheader("🧮 Score a hypothetical customer")
        with st.form("segment_form"):
            r = st.number_input("Recency (days since last purchase)", min_value=0, value=30)
            f = st.number_input("Frequency (number of orders)", min_value=1, value=5)
            m = st.number_input("Monetary (total spend $)", min_value=0.0, value=500.0, step=10.0)
            submitted = st.form_submit_button("Predict Segment")
        if submitted:
            segment = predict_segment(r, f, m)
            color = SEGMENT_COLORS.get(segment, "#666")
            st.markdown(
                f"<div style='padding:14px;border-radius:10px;background:{color}22;"
                f"border:1px solid {color};'>Predicted segment: "
                f"<b style='color:{color};'>{segment}</b></div>",
                unsafe_allow_html=True,
            )


# ==========================================================================
# PAGE 4: CHURN PREDICTION
# ==========================================================================
elif page == "⚠️ Churn Prediction":
    st.title("⚠️ Churn Prediction")
    st.caption(
        f"A customer is labeled **churned** if they haven't purchased in "
        f"{churn_window_days}+ days. Model: **{churn_artifact['model_name']}**."
    )

    c1, c2, c3 = st.columns(3)
    kpi_card(c1, "Overall Churn Rate", f"{customers['Churned'].mean():.1%}")
    kpi_card(c2, "Customers at High Risk", f"{(customers['ChurnProbability'] > 0.7).sum():,}",
              help_text="Predicted churn probability > 70%")
    kpi_card(c3, "Active Customers", f"{(customers['Churned'] == 0).sum():,}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Rate by Segment")
        churn_by_seg = customers.groupby("Segment")["Churned"].mean().reset_index()
        fig = px.bar(
            churn_by_seg.sort_values("Churned", ascending=False),
            x="Segment", y="Churned", color="Segment", color_discrete_map=SEGMENT_COLORS,
        )
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Churn Rate", showlegend=False, height=380)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Churn Probability Distribution")
        fig = px.histogram(
            customers, x="ChurnProbability", nbins=30, color_discrete_sequence=["#dc2626"]
        )
        fig.update_layout(xaxis_title="Predicted Churn Probability", height=380)
        st.plotly_chart(fig, width="stretch")

    st.subheader("🚨 Top 15 At-Risk Customers (Active, High Predicted Churn Risk)")
    at_risk = (
        customers[customers["Churned"] == 0]
        .sort_values("ChurnProbability", ascending=False)
        .head(15)[["CustomerID", "Segment", "Recency", "Frequency", "Monetary", "ChurnProbability"]]
    )
    st.dataframe(
        at_risk.style.format({"Monetary": "${:,.2f}", "ChurnProbability": "{:.1%}"}),
        width="stretch", hide_index=True,
    )

    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🔎 Look up a customer's churn risk")
        cust_id = st.selectbox(
            "Customer ID", sorted(customers["CustomerID"].unique()), key="churn_lookup"
        )
        row = customers[customers["CustomerID"] == cust_id].iloc[0]
        prob = row["ChurnProbability"]
        status = "🔴 Churned" if row["Churned"] == 1 else "🟢 Active"
        st.metric("Predicted Churn Probability", f"{prob:.1%}", help=f"Actual status: {status}")
        st.progress(min(max(prob, 0.0), 1.0))

    with col4:
        st.subheader("🧮 Predict churn for a hypothetical customer")
        with st.form("churn_form"):
            freq = st.number_input("Frequency (orders)", min_value=1, value=5)
            mon = st.number_input("Monetary (total spend $)", min_value=0.0, value=500.0, step=10.0)
            n_products = st.number_input("Distinct products bought", min_value=1, value=8)
            n_countries = st.number_input("Distinct checkout countries", min_value=1, value=1)
            total_items = st.number_input("Total items purchased", min_value=1, value=20)
            tenure = st.number_input("Tenure (days since first purchase)", min_value=0, value=180)
            submitted = st.form_submit_button("Predict Churn")
        if submitted:
            avg_order_value = mon / freq
            input_df = pd.DataFrame(
                [[freq, mon, avg_order_value, n_products, n_countries, total_items, tenure]],
                columns=feature_cols,
            )
            proba = churn_model.predict_proba(input_df)[0, 1]
            risk_color = "#dc2626" if proba > 0.5 else "#16a34a"
            risk_label = "High risk" if proba > 0.5 else "Low risk"
            st.markdown(
                f"<div style='padding:14px;border-radius:10px;background:{risk_color}22;"
                f"border:1px solid {risk_color};'>Predicted churn probability: "
                f"<b style='color:{risk_color};'>{proba:.1%}</b> ({risk_label})</div>",
                unsafe_allow_html=True,
            )


# ==========================================================================
# PAGE 5: RECOMMENDATIONS
# ==========================================================================
elif page == "🛒 Recommendations":
    st.title("🛒 Product Recommendations")
    st.caption(
        "A simple item-based collaborative filtering engine — "
        "\"customers who bought this also bought...\" — with a popularity "
        "fallback for new/cold-start customers."
    )

    tab1, tab2 = st.tabs(["👤 Recommend for a customer", "📦 Similar products"])

    with tab1:
        cust_id = st.selectbox(
            "Customer ID", sorted(customers["CustomerID"].unique()), key="rec_customer"
        )
        top_n = st.slider("Number of recommendations", 3, 10, 5, key="rec_topn")
        recs, method = recommend_for_customer(cust_id, top_n=top_n)
        st.caption(f"Method used: **{method}**")
        st.dataframe(recs, width="stretch", hide_index=True)

        with st.expander("This customer's purchase history"):
            history = (
                df[df["CustomerID"] == cust_id]
                .groupby(["StockCode", "Description"])
                .agg(TotalQty=("Quantity", "sum"), TotalSpend=("TotalPrice", "sum"))
                .sort_values("TotalSpend", ascending=False)
                .reset_index()
            )
            st.dataframe(history, width="stretch", hide_index=True)

    with tab2:
        product_options = sorted(product_catalog.items(), key=lambda kv: kv[1])
        product_choice = st.selectbox(
            "Product", product_options, format_func=lambda kv: f"{kv[1]} ({kv[0]})", key="rec_product"
        )
        top_n2 = st.slider("Number of similar products", 3, 10, 5, key="rec_topn2")
        sims = similar_products(product_choice[0], top_n=top_n2)
        st.dataframe(sims, width="stretch", hide_index=True)
