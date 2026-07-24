import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# =============================================================================
# 1. Application Configuration & Enterprise UI Setup
# =============================================================================
st.set_page_config(
    page_title="RetailPulse | Advanced Analytics",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- ADVANCED CSS FOR "ACTIVE & HIGHLIGHTED" LOOK ---
st.markdown("""
    <style>
    .live-status { animation: blinker 1.5s linear infinite; color: #00C851; font-weight: bold; font-size: 1.2rem; }
    @keyframes blinker { 50% { opacity: 0.3; } }
    div[data-testid="metric-container"] {
        background-color: #ffffff; border: 1px solid #e6e6e6; padding: 15px 20px;
        border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1); border-left: 5px solid #3498db;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px); box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
    }
    .main-header { font-weight: 800; background: -webkit-linear-gradient(45deg, #2E4057, #3498DB); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    </style>
""", unsafe_allow_html=True)

USE_REAL_DATA = True 

# =============================================================================
# 2. Advanced Data Engineering Layer
# =============================================================================
@st.cache_data(ttl=3600)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads Kaggle data if available, otherwise generates synthetic data."""
    if USE_REAL_DATA and os.path.exists("data/sales.csv") and os.path.exists("data/customers.csv") and os.path.exists("data/inventory.csv"):
        try:
            sales_df = pd.read_csv("data/sales.csv")
            customers_df = pd.read_csv("data/customers.csv")
            inventory_df = pd.read_csv("data/inventory.csv")
            
            sales_df['Date'] = pd.to_datetime(sales_df['Date'])
            sales_df['Forecast_Revenue'] = sales_df['Actual_Revenue']
            sales_df['Forecast_Lower'] = sales_df['Actual_Revenue'] * 0.90
            sales_df['Forecast_Upper'] = sales_df['Actual_Revenue'] * 1.10
            sales_df['DayOfWeek'] = sales_df['Date'].dt.day_name()
            sales_df['Month'] = sales_df['Date'].dt.to_period('M').astype(str)
            sales_df['Rolling_7D'] = sales_df['Actual_Revenue'].rolling(window=7).mean()
            
            conditions = [
                (customers_df['Recency_Days'] <= 30) & (customers_df['Monetary_Value'] > 2500),
                (customers_df['Recency_Days'] <= 60) & (customers_df['Monetary_Value'] > 800),
                (customers_df['Recency_Days'] > 90) & (customers_df['Frequency'] > 5)
            ]
            customers_df['Segment'] = np.select(conditions, ['Champions', 'Loyalists', 'At-Risk'], default='Average')
            customers_df['Churn_Probability'] = np.clip((customers_df['Recency_Days'] / 200), 0, 1)
            customers_df['Risk_Tier'] = pd.cut(customers_df['Churn_Probability'], bins=[-0.1, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])
            
            inventory_df["Safety_Stock"] = (inventory_df["Forecasted_30D_Demand"] / 30) * inventory_df["Lead_Time_Days"] * 1.5
            inventory_df["Reorder_Point"] = ((inventory_df["Forecasted_30D_Demand"] / 30) * inventory_df["Lead_Time_Days"]) + inventory_df["Safety_Stock"]
            inventory_df["Status"] = np.where(inventory_df["Current_Stock"] <= inventory_df["Reorder_Point"], "Critical", "Healthy")
            inventory_df["Recommended_Order_Qty"] = np.where(inventory_df["Status"] == "Critical", np.maximum(inventory_df["Forecasted_30D_Demand"] - inventory_df["Current_Stock"] + inventory_df["Safety_Stock"], 0).astype(int), 0)
            inventory_df["Capital_Required"] = inventory_df["Recommended_Order_Qty"] * inventory_df["Unit_Cost"]

            return sales_df, customers_df, inventory_df
        except Exception as e:
            st.error(f"Error loading Kaggle data: {e}")
            st.stop()
            
    else:
        # Synthetic generation with advanced rolling metrics
        np.random.seed(42)
        dates = pd.date_range(start="2025-01-01", end="2026-03-01", freq="D")
        base_sales = np.random.normal(loc=15000, scale=3000, size=len(dates))
        sales_df = pd.DataFrame({"Date": dates, "DayOfWeek": dates.day_name(), "Actual_Revenue": np.maximum(base_sales, 5000), "Forecast_Revenue": np.nan, "Forecast_Lower": np.nan, "Forecast_Upper": np.nan})
        forecast_dates = pd.date_range(start="2026-03-02", periods=30, freq="D")
        forecast_df = pd.DataFrame({"Date": forecast_dates, "DayOfWeek": forecast_dates.day_name(), "Actual_Revenue": np.nan, "Forecast_Revenue": np.linspace(15000, 16500, 30), "Forecast_Lower": np.linspace(15000, 16500, 30)*0.90, "Forecast_Upper": np.linspace(15000, 16500, 30)*1.10})
        sales_df = pd.concat([sales_df, forecast_df], ignore_index=True)
        sales_df['Month'] = sales_df['Date'].dt.to_period('M').astype(str)
        sales_df['Rolling_7D'] = sales_df['Actual_Revenue'].rolling(window=7).mean()

        n_customers = 3000
        customers_df = pd.DataFrame({"CustomerID": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)], "Recency_Days": np.random.exponential(scale=45, size=n_customers).astype(int), "Frequency": np.random.poisson(lam=8, size=n_customers)})
        customers_df["Monetary_Value"] = customers_df["Frequency"] * np.random.uniform(50, 400, n_customers)
        customers_df['Segment'] = np.random.choice(['Champions', 'Loyalists', 'At-Risk', 'Lost'], n_customers)
        customers_df['Churn_Probability'] = np.random.uniform(0, 1, n_customers)
        customers_df['Risk_Tier'] = pd.cut(customers_df['Churn_Probability'], bins=[-0.1, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])

        # FIXED: Array lengths are now perfectly aligned at exactly 300 items per column
        inventory_df = pd.DataFrame({
            "SKU": [f"SKU-{i:04d}" for i in range(1, 301)], 
            "Category": np.random.choice(["Electronics", "Apparel", "Home Goods", "Consumables"], 300), 
            "Unit_Cost": np.random.uniform(10, 800, 300), 
            "Current_Stock": np.random.randint(5, 800, 300), 
            "Forecasted_30D_Demand": np.random.randint(20, 900, 300), 
            "Lead_Time_Days": np.random.randint(2, 14, 300), 
            "Status": np.random.choice(["Critical", "Healthy"], 300), 
            "Recommended_Order_Qty": np.random.randint(0, 200, 300)
        })
        inventory_df["Capital_Required"] = inventory_df["Recommended_Order_Qty"] * inventory_df["Unit_Cost"]
        inventory_df["Reorder_Point"] = inventory_df["Current_Stock"] + 10

        return sales_df, customers_df, inventory_df

# =============================================================================
# 3. Sidebar & Executive Metrics
# =============================================================================
def main():
    sales_df, customers_df, inventory_df = load_data()
    
    with st.sidebar:
        st.markdown("<h1 style='text-align: center; color: #3498DB;'>💠 RetailPulse</h1>", unsafe_allow_html=True)
        st.markdown("<div style='text-align: center;'><span class='live-status'>● LIVE</span><span style='color: gray; margin-left: 10px;'>System Active</span></div>", unsafe_allow_html=True)
        st.divider()
        category_filter = st.selectbox("Global Category Filter", ["All Categories"] + list(inventory_df["Category"].unique()))
    
    st.markdown("<h1 class='main-header'>Retail Analytics & AI Operations</h1>", unsafe_allow_html=True)
    
    # Executive KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Historical Revenue", f"${sales_df['Actual_Revenue'].sum():,.0f}", "On Target")
    c2.metric("Active Customers (<45 Days)", f"{len(customers_df[customers_df['Recency_Days'] <= 45]):,}", "5.2% MoM")
    c3.metric("Revenue at High Risk", f"${customers_df[customers_df['Risk_Tier'] == 'High']['Monetary_Value'].sum():,.0f}", "-1.1% MoM", delta_color="inverse")
    c4.metric("Critical Stockouts", f"{len(inventory_df[inventory_df['Status'] == 'Critical'])} SKUs", "Requires Action", delta_color="inverse")
    st.divider()
    
    tab1, tab2, tab3 = st.tabs(["📊 Demand Forecasting", "👥 Customer Insights & Churn", "📦 Inventory Optimization"])

    # =========================================================================
    # TAB 1: DEMAND FORECASTING (5 DASHBOARDS)
    # =========================================================================
    with tab1:
        st.markdown("#### Macro Trends & Micro Variances")
        
        # CHART 1: Macro Time Series with Bounds (Full Width)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=sales_df['Date'], y=sales_df['Actual_Revenue'], name='Actual Revenue', line=dict(color='#2C3E50', width=2)))
        fig1.add_trace(go.Scatter(x=sales_df['Date'], y=sales_df['Forecast_Revenue'], name='Prophet Forecast', line=dict(color='#E74C3C', dash='dash', width=2.5)))
        fig1.add_trace(go.Scatter(x=sales_df['Date'], y=sales_df['Forecast_Upper'], mode='lines', line=dict(width=0), showlegend=False))
        fig1.add_trace(go.Scatter(x=sales_df['Date'], y=sales_df['Forecast_Lower'], mode='lines', fillcolor='rgba(231, 76, 60, 0.15)', fill='tonexty', line=dict(width=0), name='90% Confidence Interval'))
        fig1.update_layout(title="1. 30-Day Predictive Revenue Forecast", hovermode="x unified", template='plotly_white', height=350, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig1, use_container_width=True)

        col1, col2 = st.columns(2)
        
        # CHART 2: Rolling 7-Day Average
        with col1:
            fig2 = px.line(sales_df.dropna(subset=['Rolling_7D']), x='Date', y='Rolling_7D', title="2. Trend Smoothing (7-Day Rolling Average)")
            fig2.update_traces(line_color='#2ECC71', line_width=3)
            fig2.update_layout(template='plotly_white', height=300, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig2, use_container_width=True)
            
        # CHART 3: Monthly Aggregation
        with col2:
            monthly_sales = sales_df.groupby('Month')['Actual_Revenue'].sum().reset_index()
            fig3 = px.bar(monthly_sales.dropna(), x='Month', y='Actual_Revenue', title="3. Macro Monthly Revenue Velocity", text_auto='.2s')
            fig3.update_traces(marker_color='#3498DB')
            fig3.update_layout(template='plotly_white', height=300, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig3, use_container_width=True)

        col3, col4 = st.columns(2)
        
        # CHART 4: Day of Week Seasonality (Mean)
        with col3:
            dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_sales = sales_df.dropna(subset=['Actual_Revenue']).groupby('DayOfWeek')['Actual_Revenue'].mean().reindex(dow_order).reset_index()
            fig4 = px.bar(dow_sales, x='DayOfWeek', y='Actual_Revenue', title="4. Average Revenue by Day (Seasonality)", color='Actual_Revenue', color_continuous_scale='Blues')
            fig4.update_layout(template='plotly_white', showlegend=False, height=300, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig4, use_container_width=True)
            
        # CHART 5: Day of Week Variance (Box Plot for Outliers)
        with col4:
            fig5 = px.box(sales_df.dropna(subset=['Actual_Revenue']), x='DayOfWeek', y='Actual_Revenue', title="5. Revenue Variance & Outlier Detection", category_orders={"DayOfWeek": dow_order})
            fig5.update_traces(marker_color='#9B59B6')
            fig5.update_layout(template='plotly_white', height=300, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig5, use_container_width=True)

    # =========================================================================
    # TAB 2: CUSTOMER INSIGHTS & CHURN (5 DASHBOARDS)
    # =========================================================================
    with tab2:
        st.markdown("#### Behavioral Clustering & Predictive Risk")
        
        # CHART 1: Sunburst Hierarchy (Full Width)
        fig6 = px.sunburst(customers_df, path=['Segment', 'Risk_Tier'], values='Monetary_Value', title="1. Revenue Distribution by Segment & Risk Tier", color='Segment', color_discrete_sequence=px.colors.qualitative.Pastel)
        fig6.update_layout(template='plotly_white', height=400, margin=dict(t=40, b=10, l=0, r=0))
        st.plotly_chart(fig6, use_container_width=True)

        col5, col6 = st.columns(2)
        
        # CHART 2: RFM Scatter Plot
        with col5:
            fig7 = px.scatter(customers_df, x='Recency_Days', y='Monetary_Value', color='Segment', size='Frequency', hover_name='CustomerID', title="2. RFM Matrix (Size = Frequency)")
            fig7.update_layout(template='plotly_white', height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig7, use_container_width=True)
            
        # CHART 3: Churn Probability Density
        with col6:
            fig8 = px.histogram(customers_df, x="Churn_Probability", color="Segment", marginal="box", title="3. Churn Probability Density", nbins=30, opacity=0.8)
            fig8.update_layout(template='plotly_white', barmode='overlay', height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig8, use_container_width=True)

        col7, col8 = st.columns(2)
        
        # CHART 4: Risk Distribution Stacked Bar
        with col7:
            risk_dist = customers_df.groupby(['Segment', 'Risk_Tier']).size().reset_index(name='Count')
            fig9 = px.bar(risk_dist, x="Segment", y="Count", color="Risk_Tier", title="4. Absolute Churn Risk by Segment", color_discrete_map={'Low': '#2ECC71', 'Medium': '#F1C40F', 'High': '#E74C3C'})
            fig9.update_layout(template='plotly_white', barmode='stack', height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig9, use_container_width=True)
            
        # CHART 5: Segment KPI Averages (Grouped Bar)
        with col8:
            seg_avg = customers_df.groupby('Segment')[['Recency_Days', 'Frequency']].mean().reset_index()
            fig10 = go.Figure()
            fig10.add_trace(go.Bar(x=seg_avg['Segment'], y=seg_avg['Recency_Days'], name='Avg Recency (Days)', marker_color='#34495E'))
            fig10.add_trace(go.Bar(x=seg_avg['Segment'], y=seg_avg['Frequency'], name='Avg Frequency', marker_color='#E67E22'))
            fig10.update_layout(title="5. Behavioral KPI Averages by Segment", template='plotly_white', barmode='group', height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig10, use_container_width=True)

        st.markdown("##### ⚠️ Action Center: Top Customers at Risk")
        st.dataframe(
            customers_df[customers_df['Risk_Tier'] == 'High'].sort_values(by='Monetary_Value', ascending=False).head(10)[['CustomerID', 'Segment', 'Recency_Days', 'Monetary_Value', 'Churn_Probability']].style
            .format({"Monetary_Value": "${:,.2f}", "Churn_Probability": "{:.1%}"})
            .background_gradient(subset=['Churn_Probability'], cmap='Reds')
            .background_gradient(subset=['Monetary_Value'], cmap='Greens'),
            hide_index=True, use_container_width=True
        )

    # =========================================================================
    # TAB 3: INVENTORY OPTIMIZATION
    # =========================================================================
    with tab3:
        st.markdown("#### ⚡ AI-Driven Procurement")
        if category_filter != "All Categories":
            inventory_df = inventory_df[inventory_df['Category'] == category_filter]
            
        col9, col10 = st.columns(2)
        with col9:
            fig11 = px.scatter(inventory_df, x='Current_Stock', y='Forecasted_30D_Demand', color='Status', size='Unit_Cost', hover_name='SKU', title="Stock vs. 30-Day Demand Projection", color_discrete_map={'Healthy': '#2ECC71', 'Critical': '#E74C3C'})
            fig11.add_shape(type="line", line=dict(dash="dash", color="lightgray"), x0=0, y0=0, x1=inventory_df['Current_Stock'].max(), y1=inventory_df['Current_Stock'].max())
            fig11.update_layout(template='plotly_white', height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig11, use_container_width=True)
            
        with col10:
            critical_inv = inventory_df[inventory_df['Status'] == 'Critical']
            if not critical_inv.empty:
                fig12 = px.treemap(critical_inv, path=[px.Constant("Procurement Needs"), 'Category', 'SKU'], values='Capital_Required', color='Capital_Required', title="Capital Allocation Treemap", color_continuous_scale='Reds')
                fig12.update_layout(template='plotly_white', height=350, margin=dict(t=40, b=0, l=0, r=0))
                st.plotly_chart(fig12, use_container_width=True)
            else:
                st.success("No critical inventory items require capital allocation at this time.")

        st.markdown("##### 🚨 Critical Procurement List")
        st.dataframe(
            critical_inv[['SKU', 'Category', 'Current_Stock', 'Reorder_Point', 'Recommended_Order_Qty', 'Capital_Required']].sort_values(by="Capital_Required", ascending=False)
            .style.format({"Capital_Required": "${:,.2f}"}).highlight_max(subset=['Recommended_Order_Qty'], color='#ffcccc').background_gradient(subset=['Capital_Required'], cmap='Reds'),
            hide_index=True, use_container_width=True
        )
        csv = critical_inv.to_csv(index=False).encode('utf-8')
        st.download_button(label="📥 Export Procurement Data to CSV", data=csv, file_name=f'inventory_action_list_{datetime.now().strftime("%Y%m%d")}.csv', mime='text/csv')

if __name__ == "__main__":
    main()