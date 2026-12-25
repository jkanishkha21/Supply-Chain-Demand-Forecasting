import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Supply Chain Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Supply Chain Demand Forecasting")
st.write("AI-powered retail demand forecasting using XGBoost.")

@st.cache_data
def load_data():
    df = pd.read_csv("demand_forecasting_sample.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

data = load_data()

st.success("Dataset loaded successfully!")

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Records", f"{len(data):,}")
col2.metric("Products", data["item_id"].nunique())
col3.metric("Stores", data["store_id"].nunique())

st.divider()

st.subheader("Historical Demand Analysis")

selected_id = st.selectbox(
    "Select Product-Store Combination",
    sorted(data["id"].unique())
)

product_data = data[
    data["id"] == selected_id
].sort_values("date")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    product_data["date"],
    product_data["sales"],
    label="Actual Sales"
)

ax.set_title("Historical Daily Demand")
ax.set_xlabel("Date")
ax.set_ylabel("Units Sold")
ax.grid(alpha=0.3)
ax.legend()

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.divider()

st.subheader("Project Information")

st.write(
    "This project uses historical sales, calendar information, "
    "price availability, lag features and rolling averages "
    "to forecast retail demand using XGBoost."
)

st.info(
    "This dashboard displays historical demand analysis. "
    "The trained XGBoost model and evaluation results are "
    "available in the project repository."
)


