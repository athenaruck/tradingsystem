"""
Diagnose why risk overlay isn't triggering
"""
import pandas as pd
import numpy as np

# Load data
prices = pd.read_csv('pysystemtrade/data/crypto/adjusted_prices_csv/BTCUSDT_price.csv',
                     index_col=0, parse_dates=True)['price']
returns = prices.pct_change()

# Volatility
def robust_vol_calc(x, days=35):
    vol = x.ewm(span=days, min_periods=10).std()
    vol[vol < 0.0000000001] = 0.0000000001
    vol_floor = vol.rolling(500, min_periods=100).quantile(0.05)
    vol = pd.concat([vol, vol_floor], axis=1).max(axis=1)
    return vol

vol = robust_vol_calc(returns, days=35)

# EWMAC and position (simplified)
def ewmac(price, vol, Lfast, Lslow):
    fast_ema = price.ewm(span=Lfast).mean()
    slow_ema = price.ewm(span=Lslow).mean()
    raw = fast_ema - slow_ema
    return raw / (vol * price).ffill()

forecast = ewmac(prices, vol, 16, 64)
forecast = (forecast * 4.0).clip(-20, 20)  # Simplified

# Position sizing
notional_capital = 100000
percentage_vol_target = 25.0
daily_cash_vol_target = notional_capital * (percentage_vol_target / 100.0) / 16.0

price_vol = vol * prices
vol_scalar = daily_cash_vol_target / price_vol
position = vol_scalar * forecast / 10.0

# Calculate actual risk metrics
per_contract_value = prices
notional_exposure = position.abs() * per_contract_value
leverage = notional_exposure / notional_capital
normal_risk = leverage * vol
shocked_risk = leverage * vol * 3.0

print("="*80)
print("RISK DIAGNOSTICS")
print("="*80)

print(f"\nConfig:")
print(f"  Capital: ${notional_capital:,.0f}")
print(f"  Vol Target: {percentage_vol_target}%")
print(f"  Vol Target (decimal): {percentage_vol_target/100:.2f}")

print(f"\nRisk Overlay Limits:")
print(f"  max_risk_fraction_normal: 1.3 × {percentage_vol_target/100:.2f} = {1.3 * percentage_vol_target/100:.3f}")
print(f"  max_risk_fraction_shocked: 5.0 × {percentage_vol_target/100:.2f} = {5.0 * percentage_vol_target/100:.3f}")
print(f"  max_leverage: 5.0")

print(f"\nActual Risk Levels:")
print(f"  Leverage:")
print(f"    Mean: {leverage.mean():.4f}")
print(f"    Max: {leverage.max():.4f}")
print(f"    95th percentile: {leverage.quantile(0.95):.4f}")

print(f"\n  Normal Risk (leverage × vol):")
print(f"    Mean: {normal_risk.mean():.4f}")
print(f"    Max: {normal_risk.max():.4f}")
print(f"    95th percentile: {normal_risk.quantile(0.95):.4f}")

print(f"\n  Shocked Risk (leverage × vol × 3):")
print(f"    Mean: {shocked_risk.mean():.4f}")
print(f"    Max: {shocked_risk.max():.4f}")
print(f"    95th percentile: {shocked_risk.quantile(0.95):.4f}")

print(f"\nWhen would risk overlay trigger?")
risk_limit_normal = 1.3 * percentage_vol_target / 100.0
risk_limit_shocked = 5.0 * percentage_vol_target / 100.0
print(f"  Normal risk > {risk_limit_normal:.3f}: {(normal_risk > risk_limit_normal).sum()} days")
print(f"  Shocked risk > {risk_limit_shocked:.3f}: {(shocked_risk > risk_limit_shocked).sum()} days")
print(f"  Leverage > 5.0: {(leverage > 5.0).sum()} days")

print(f"\nPosition Stats:")
print(f"  Mean: {position.mean():.4f}")
print(f"  Std: {position.std():.4f}")
print(f"  Max: {position.max():.4f}")
print(f"  Min: {position.min():.4f}")

print(f"\nPrice stats:")
print(f"  Current: ${prices.iloc[-1]:,.2f}")
print(f"  Max: ${prices.max():,.2f}")
print(f"  Notional exposure at max price with mean position:")
print(f"    {position.mean():.4f} × ${prices.max():,.2f} = ${position.mean() * prices.max():,.2f}")
print(f"  That's {position.mean() * prices.max() / notional_capital:.2%} of capital")

# Show a high leverage period
high_lev_idx = leverage.nlargest(10).index
print(f"\nHighest leverage days:")
for idx in high_lev_idx[:5]:
    print(f"  {idx.date()}: leverage={leverage[idx]:.3f}, position={position[idx]:.3f}, price=${prices[idx]:,.0f}")
