import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Step 1: Generate Synthetic Retail Sales Data
print("Generating synthetic retail sales data...")

np.random.seed(42)
dates = pd.date_range(start='2022-01-01', end='2025-06-30', freq='D')
stores = [f'Store_{i}' for i in range(1, 6)]
products = ['Electronics', 'Clothing', 'Groceries', 'Books', 'Toys']

data = []
for date in dates:
    for store in stores:
        for product in products:
            base_sales = np.random.randint(50, 500)
            # Add trends and seasonality
            day_of_week = date.dayofweek
            month = date.month
            seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * month / 12)  # Yearly seasonality
            weekend_factor = 1.3 if day_of_week >= 5 else 1.0
            sales = int(base_sales * seasonal_factor * weekend_factor * (1 + 0.01 * (date - dates[0]).days / 365))
            sales = max(10, sales)
            data.append({
                'Date': date,
                'Store': store,
                'Product': product,
                'Sales': sales,
                'DayOfWeek': day_of_week,
                'Month': month
            })

df = pd.DataFrame(data)
df.to_csv('retail_sales_data.csv', index=False)
print(f"Data generated with {len(df)} rows. Saved to retail_sales_data.csv")

# Step 2: Exploratory Data Analysis (EDA)
print("\nPerforming EDA...")

daily_sales = df.groupby('Date')['Sales'].sum().reset_index()

plt.figure(figsize=(12, 6))
plt.plot(daily_sales['Date'], daily_sales['Sales'])
plt.title('Total Daily Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.grid(True)
plt.savefig('total_sales_trend.png')
plt.close()

store_sales = df.groupby('Store')['Sales'].sum()
product_sales = df.groupby('Product')['Sales'].sum()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
store_sales.plot(kind='bar', ax=axes[0], title='Sales by Store')
product_sales.plot(kind='bar', ax=axes[1], title='Sales by Product')
plt.tight_layout()
plt.savefig('sales_by_store_product.png')
plt.close()

print("EDA plots saved.")

# Step 3: Prepare data for Prophet
print("\nPreparing data for forecasting...")

prophet_df = daily_sales.rename(columns={'Date': 'ds', 'Sales': 'y'})

train_size = int(len(prophet_df) * 0.8)
train = prophet_df.iloc[:train_size]
test = prophet_df.iloc[train_size:]

# Step 4: Train Prophet Model
print("Training Prophet model...")

model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
model.fit(train)

# Step 5: Forecast
future = model.make_future_dataframe(periods=len(test) + 90)
forecast = model.predict(future)

# Step 6: Evaluate
test_forecast = forecast.iloc[-len(test):]
mae = mean_absolute_error(test['y'], test_forecast['yhat'])
rmse = np.sqrt(mean_squared_error(test['y'], test_forecast['yhat']))

print(f"\nModel Evaluation:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Plots
fig1 = model.plot(forecast)
plt.title('Sales Forecast with Prophet')
plt.savefig('sales_forecast.png')
plt.close()

fig2 = model.plot_components(forecast)
plt.savefig('forecast_components.png')
plt.close()

print("Forecast plots saved.")

forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(100).to_csv('sales_forecast_results.csv', index=False)
print("Forecast results saved.")

# Per-Store Example
print("\nExample: Forecasting for Store_1")
store1_df = df[df['Store'] == 'Store_1'].groupby('Date')['Sales'].sum().reset_index()
store1_prophet = store1_df.rename(columns={'Date': 'ds', 'Sales': 'y'})
model_store = Prophet(yearly_seasonality=True, weekly_seasonality=True)
model_store.fit(store1_prophet)
future_store = model_store.make_future_dataframe(periods=90)
forecast_store = model_store.predict(future_store)
model_store.plot(forecast_store)
plt.title('Forecast for Store_1')
plt.savefig('store1_forecast.png')
plt.close()

print("\n✅ Project complete! Check generated files/plots.")