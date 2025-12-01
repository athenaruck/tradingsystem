"""
Convert Binance hourly BTCUSDT data to daily format for PySystemTrade
"""
import pandas as pd
import os

# Read hourly data
print("Reading hourly BTCUSDT data...")
df = pd.read_csv('btcusdt_1h_latest.csv')

# Parse date column
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Resample to daily OHLC
print("Converting to daily OHLC...")
daily = pd.DataFrame()
daily['OPEN'] = df['open'].resample('D').first()
daily['HIGH'] = df['high'].resample('D').max()
daily['LOW'] = df['low'].resample('D').min()
daily['CLOSE'] = df['close'].resample('D').last()
daily['VOLUME'] = df['volume'].resample('D').sum()

# Remove any rows with NaN (no data for that day)
daily = daily.dropna()

# PySystemTrade expects a specific format
# For futures it expects columns: OPEN, HIGH, LOW, FINAL, VOLUME
# We'll use CLOSE as FINAL
daily['FINAL'] = daily['CLOSE']

print(f"\nDaily data shape: {daily.shape}")
print(f"Date range: {daily.index[0]} to {daily.index[-1]}")
print(f"\nFirst few rows:")
print(daily.head())
print(f"\nLast few rows:")
print(daily.tail())

# Create directory structure if it doesn't exist
data_dir = 'pysystemtrade/data/crypto/adjusted_prices_csv'
os.makedirs(data_dir, exist_ok=True)

# Save to CSV in the expected location
output_path = os.path.join(data_dir, 'BTCUSDT.csv')
daily.to_csv(output_path)
print(f"\nSaved daily data to: {output_path}")

# Also create a version with just PRICE column (simpler format)
price_only = pd.DataFrame()
price_only['price'] = daily['CLOSE']
price_output = os.path.join(data_dir, 'BTCUSDT_price.csv')
price_only.to_csv(price_output)
print(f"Saved price-only data to: {price_output}")

print("\nData preparation complete!")
