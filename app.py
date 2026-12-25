app_code = r'''
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Supply Chain Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Supply Chain Demand Forecasting")
st.write("Retail demand prediction using XGBoost Machine Learning.")

@st.cache_resource
def load_model():
    return joblib.load("xgboost_demand_forecasting.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("demand_forecasting_sample.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

model = load_model()
data = load_data()

categorical_features = [
    "cat_id", "dept_id", "store_id",
    "state_id", "event_type_1", "event_type_2"
]

numerical_features = [
    "sell_price", "price_available", "day",
    "day_of_week", "week_of_year", "month",
    "quarter", "is_weekend", "is_month_start",
    "is_month_end", "snap_CA", "snap_TX", "snap_WI",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

features = categorical_features + numerical_features

model_features = model.get_booster().feature_names

st.success("XGBoost model and dataset loaded successfully!")

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Records", f"{len(data):,}")
col2.metric("Products", data["item_id"].nunique())
col3.metric("Stores", data["store_id"].nunique())

st.divider()

st.subheader("Demand Prediction")

selected_id = st.selectbox(
    "Select Product-Store Combination",
    sorted(data["id"].unique())
)

product_data = data[
    data["id"] == selected_id
].sort_values("date").copy()

# Prepare model input using the original training features
X_product = pd.get_dummies(
    product_data[features],
    columns=categorical_features
)

X_product = X_product.reindex(
    columns=model_features,
    fill_value=0
)

# Generate non-negative predictions
product_data["predicted_sales"] = np.maximum(
    model.predict(X_product),
    0
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Actual Demand",
    f"{product_data['sales'].mean():.2f}"
)

col2.metric(
    "Average Predicted Demand",
    f"{product_data['predicted_sales'].mean():.2f}"
)

mae = np.mean(
    np.abs(
        product_data["sales"] -
        product_data["predicted_sales"]
    )
)

col3.metric("Prediction MAE", f"{mae:.2f}")

st.subheader("Actual vs Predicted Demand")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    product_data["date"],
    product_data["sales"],
    label="Actual Sales"
)

ax.plot(
    product_data["date"],
    product_data["predicted_sales"],
    label="XGBoost Predictions"
)

ax.set_xlabel("Date")
ax.set_ylabel("Units Sold")
ax.legend()
ax.grid(alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

st.caption(
    "These are model estimates for historical observations, "
    "not forecasts of future dates. The application uses "
    "pre-engineered historical features from the dataset sample."
)

st.subheader("Prediction Results")

display_data = product_data[
    ["date", "sales", "predicted_sales"]
].copy()

display_data["absolute_error"] = np.abs(
    display_data["sales"] -
    display_data["predicted_sales"]
)

st.dataframe(
    display_data,
    use_container_width=True
)

st.divider()

st.subheader("About the Project")

st.write(
    "This project combines historical retail sales, calendar "
    "events, pricing information, lag features and rolling "
    "averages to estimate product demand using XGBoost."
)
'''


