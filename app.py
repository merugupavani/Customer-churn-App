import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# Load Files
# -------------------------------
model = joblib.load("best_customer_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("cleaned_customer_churn.xls")
importance = pd.read_csv("feature_importance.xls")

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Dashboard",
        "Prediction",
        "Feature Importance",
        "Dataset"
    ]
)

# ===================================================
# DASHBOARD
# ===================================================

if page == "Dashboard":

    st.title("📊 Customer Churn Analytics Dashboard")

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("Customers",len(df))

    col2.metric(
        "Average Monthly Fee",
        f"${df['monthly_fee'].mean():.2f}"
    )

    col3.metric(
        "Average Tenure",
        f"{df['tenure_months'].mean():.1f}"
    )

    churn_rate=df["churn"].mean()*100

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    fig=px.histogram(
        df,
        x="monthly_fee",
        color="churn",
        title="Monthly Fee Distribution"
    )

    st.plotly_chart(fig,use_container_width=True)

    fig=px.box(
        df,
        x="churn",
        y="tenure_months",
        title="Tenure vs Churn"
    )

    st.plotly_chart(fig,use_container_width=True)

    fig=px.histogram(
        df,
        x="contract_type",
        color="churn",
        title="Contract Type vs Churn"
    )

    st.plotly_chart(fig,use_container_width=True)

# ===================================================
# PREDICTION
# ===================================================

elif page=="Prediction":

    st.title("🤖 Predict Customer Churn")

    monthly_fee=st.number_input("Monthly Fee",0.0,500.0,50.0)

    tenure=st.number_input("Tenure Months",0,100,12)

    monthly_logins=st.number_input("Monthly Logins",0,500,30)

    weekly_active_days=st.number_input(
        "Weekly Active Days",
        0,
        7,
        4
    )

    support_tickets=st.number_input(
        "Support Tickets",
        0,
        20,
        1
    )

    csat=st.slider(
        "CSAT Score",
        1,
        5,
        4
    )

    nps=st.slider(
        "NPS Score",
        0,
        10,
        7
    )

    if st.button("Predict"):

        st.warning(
        "⚠ Replace this sample input with the exact feature vector used during model training."
        )

        st.success(
        "Once the feature order matches your training dataset, predictions will work correctly."
        )

# ===================================================
# FEATURE IMPORTANCE
# ===================================================

elif page=="Feature Importance":

    st.title("📈 Top Important Features")

    top=importance.head(15)

    fig=px.bar(
        top,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Important Features"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ===================================================
# DATASET
# ===================================================

else:

    st.title("📄 Dataset")

    st.dataframe(df)

    st.download_button(

        "Download Dataset",

        data=df.to_csv(index=False),

        file_name="cleaned_customer_churn.xls",

        mime="text/csv"

    )