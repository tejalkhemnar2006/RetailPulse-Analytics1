import pandas as pd
import numpy as np
from datetime import timedelta

print("Loading raw Kaggle dataset...")
# Load the Kaggle dataset (handling encoding issues common in this specific dataset)
raw_df = pd.read_csv('data/data.csv', encoding='unicode_escape')

# 1. Clean the raw data
raw_df['InvoiceDate'] = pd.to_datetime(raw_df['InvoiceDate'])
raw_df = raw_df[(raw_df['Quantity'] > 0) & (raw_df['UnitPrice'] > 0)] # Remove returns/errors
raw_df = raw_df.dropna(subset=['CustomerID']) # Keep only known customers
raw_df['Revenue'] = raw_df['Quantity'] * raw_df['UnitPrice']
raw_df['CustomerID'] = raw_df['CustomerID'].astype(int).astype(str)

print("Generating sales.csv...")
# 2. Generate Sales Time-Series (sales.csv)
raw_df['Date'] = raw_df['InvoiceDate'].dt.date
sales_df = raw_df.groupby('Date')['Revenue'].sum().reset_index()
sales_df.rename(columns={'Revenue': 'Actual_Revenue'}, inplace=True)
sales_df.to_csv('data/sales.csv', index=False)

print("Generating customers.csv...")
# 3. Generate RFM Customer Analytics (customers.csv)
max_date = raw_df['InvoiceDate'].max()
customers_df = raw_df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (max_date - x.max()).days, # Recency
    'InvoiceNo': 'nunique',                             # Frequency
    'Revenue': 'sum'                                    # Monetary
}).reset_index()

customers_df.rename(columns={'InvoiceDate': 'Recency_Days', 'InvoiceNo': 'Frequency', 'Revenue': 'Monetary_Value'}, inplace=True)
# Add a "CUST-" prefix to match our dashboard style
customers_df['CustomerID'] = 'CUST-' + customers_df['CustomerID']
customers_df.to_csv('data/customers.csv', index=False)

print("Generating inventory.csv...")
# 4. Generate Inventory & Procurement (inventory.csv)
# Kaggle doesn't provide warehouse stock, so we calculate demand and simulate stock levels realistically
inventory_df = raw_df.groupby(['StockCode', 'Description']).agg({
    'UnitPrice': 'mean',
    'Quantity': 'sum'
}).reset_index()

inventory_df.rename(columns={'StockCode': 'SKU', 'UnitPrice': 'Unit_Cost', 'Quantity': 'Total_Historical_Sold'}, inplace=True)

# Generate required inventory columns based on the historical data
np.random.seed(42)
inventory_df['Category'] = np.random.choice(['Electronics', 'Apparel', 'Home Goods', 'Consumables'], len(inventory_df))
inventory_df['Forecasted_30D_Demand'] = (inventory_df['Total_Historical_Sold'] * 0.1).astype(int) + 5
inventory_df['Current_Stock'] = (inventory_df['Forecasted_30D_Demand'] * np.random.uniform(0.5, 2.0, len(inventory_df))).astype(int)
inventory_df['Lead_Time_Days'] = np.random.randint(2, 14, len(inventory_df))

# Clean up SKU names and save
inventory_df['SKU'] = 'SKU-' + inventory_df['SKU'].astype(str)
inventory_df[['SKU', 'Category', 'Unit_Cost', 'Current_Stock', 'Forecasted_30D_Demand', 'Lead_Time_Days']].to_csv('data/inventory.csv', index=False)

print("✅ Success! Your Kaggle data has been transformed into sales.csv, customers.csv, and inventory.csv in the /data/ folder.")