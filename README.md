# 💠 RetailPulse: AI-Powered Analytics & Forecasting Platform

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59-FF4B4B.svg)
![Pandas](https://img.shields.io/badge/Pandas-Data_Engineering-150458.svg)
![Plotly](https://img.shields.io/badge/Plotly-Data_Visualization-3F4F75.svg)

> **RetailPulse** is an end-to-end data science and business intelligence platform designed to bridge the gap between raw transactional data and strategic supply chain decisions. By integrating predictive demand forecasting, customer churn analysis, and automated inventory optimization, this platform empowers retail operators to minimize stockouts, allocate capital efficiently, and maximize customer lifetime value.

### 🔗 Quick Links
* **Live Web Application:** [Launch RetailPulse Dashboard](https://retailpulse-ai-analytics.streamlit.app/)
* **Project Walkthrough Video:** [Watch Demo on Google Drive](https://drive.google.com/file/d/14vd8cWUFfZojHKSvMG8emdr45G7lkRqM/view?usp=drivesdk)

---

## 🚀 Key Features & Analytical Modules

### 1. 📊 Predictive Demand Forecasting
* **30-Day Revenue Projections:** Utilizes time-series modeling to project future demand with a 90% confidence interval, accounting for market volatility.
* **Trend Smoothing & Seasonality:** Isolates day-of-week seasonality and tracks 7-day rolling averages to filter noise and detect genuine macro-trends.
* **Anomaly Detection:** Employs statistical variance tracking (via Box Plots) to instantly flag revenue anomalies and outliers.

### 2. 👥 Customer Insights & Churn Prediction
* **RFM Behavioral Clustering:** Automatically segments users into actionable tiers (Champions, Loyalists, At-Risk) based on Recency, Frequency, and Monetary value.
* **Predictive Risk Modeling:** Calculates individual churn probability densities, visualizing the exact amount of business capital currently "At Risk."
* **Targeted Retention:** Generates dynamic, color-coded execution lists of high-value customers nearing churn, allowing marketing teams to intervene immediately.

### 3. 📦 AI-Driven Inventory Optimization
* **Automated Capital Allocation:** Cross-references forecasted demand against current warehouse stock and supplier lead times to calculate exact optimal reorder points and safety stock levels.
* **Critical Stockout Alerts:** Instantly flags SKUs that have fallen below required thresholds and maps them on a visual Treemap.
* **One-Click Procurement:** Generates a downloadable CSV action-list detailing exactly which items to order and the precise capital required to fulfill the purchase order.

---

## 🛠️ Technical Architecture

The application is built entirely in Python, utilizing modern data engineering and visualization libraries to render complex machine learning insights into a fast, interactive user interface.

* **Frontend Framework:** Streamlit
* **Data Manipulation & Aggregation:** Pandas, NumPy
* **Interactive Visualization:** Plotly Express, Plotly Graph Objects
* **Deployment & Hosting:** Streamlit Community Cloud

---

## 💻 Local Installation & Usage

To run the RetailPulse dashboard on your local machine for development or testing, follow these steps:

**1. Clone the repository**
```bash
git clone [https://github.com/23h51a05b4/RetailPulse-Analytics.git](https://github.com/23h51a05b4/RetailPulse-Analytics.git)
cd RetailPulse-Analytics
## Live Demo

https://retailpulse-analytics1-8cpvhr4zs2rppvpr3rvhh7.streamlit.app
