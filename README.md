# 📦 Supply Chain Demand Forecasting

## Project Overview

An AI-powered retail demand forecasting system developed using Machine Learning to predict product demand from historical sales, calendar events, and pricing information.

This project uses the Walmart M5 Forecasting dataset and an XGBoost regression model to analyze historical demand patterns and generate forecasts.

## 🎯 Project Objectives

- Analyze historical retail sales patterns.
- Perform data preprocessing and exploratory data analysis.
- Engineer time-series features.
- Develop a seasonal naive forecasting baseline.
- Train an XGBoost regression model.
- Evaluate forecasting performance using MAE, RMSE, and WMAPE.
- Explain model predictions using SHAP.
- Develop an interactive Streamlit dashboard.

## 📊 Dataset

**Dataset:** Walmart M5 Forecasting Dataset

The project uses a sample of 500 product-store combinations.

- 956,500 daily observations before feature preparation.
- 500 product-store combinations.
- 10 Walmart stores.
- Three product categories: Foods, Household, and Hobbies.
- Historical period: January 2011 – April 2016.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Google Colab

## ⚙️ Methodology

1. Data collection and preprocessing.
2. Integration of sales, calendar, and price datasets.
3. Missing-value analysis and treatment.
4. Date-based feature engineering.
5. Lag features: 7, 14, and 28 days.
6. Rolling mean features: 7 and 28 days.
7. Chronological train-test split.
8. Seasonal naive baseline development.
9. XGBoost model training and evaluation.
10. SHAP-based model explainability.

## 📈 Model Performance

| Metric | Seasonal Naive Baseline | XGBoost |
|---|---:|---:|
| MAE | 1.0695 | 0.8755 |
| RMSE | 2.4243 | 1.8112 |
| WMAPE | 91.58% | 74.96% |

XGBoost achieved:

- 18.14% improvement in MAE.
- 25.29% improvement in RMSE.
- 18.14% improvement in WMAPE.

## 🔍 Model Explainability

SHAP (SHapley Additive exPlanations) was used to understand the contribution of individual features to model predictions.

### SHAP Summary Plot

![SHAP Summary](demand_forecasting_shap.png)

### Model Comparison


