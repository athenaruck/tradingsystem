"""
Simplified BTCUSDT Backtest - Direct implementation of PySystemTrade formulas
No IB dependencies required
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("="*80)
print("BTCUSDT BACKTESTING - PYSYSTEMTRADE FORMULAS")
print("="*80)

# Load data
print("\n1. Loading BTCUSDT data...")
prices = pd.read_csv('pysystemtrade/data/crypto/adjusted_prices_csv/BTCUSDT_price.csv',
                     index_col=0, parse_dates=True)['price']
print(f"   Loaded {len(prices)} daily prices")
print(f"   Date range: {prices.index[0]} to {prices.index[-1]}")
print(f"   Price range: ${prices.min():,.2f} to ${prices.max():,.2f}")

# Calculate returns and volatility
print("\n2. Calculating volatility...")
returns = prices.pct_change()

# Robust volatility calculation (from syscore.algos)
def robust_vol_calc(x, days=35, min_periods=10, vol_abs_min=0.0000000001):
    """
    Robust volatility calculation with floor
    Based on PySystemTrade's mixed_vol_calc
    """
    # Exponential vol
    vol = x.ewm(span=days, min_periods=min_periods).std()

    # Floor at minimum
    vol[vol < vol_abs_min] = vol_abs_min

    # Floor at 5th percentile over 500 days
    vol_floor = vol.rolling(500, min_periods=100).quantile(0.05)
    vol = pd.concat([vol, vol_floor], axis=1).max(axis=1)

    return vol

vol = robust_vol_calc(returns, days=35)
print(f"   Current volatility: {vol.iloc[-1]:.4f} ({vol.iloc[-1]*100:.2f}%)")
print(f"   Mean volatility: {vol.mean():.4f} ({vol.mean()*100:.2f}%)")

# ============================================================================
# TRADING RULES - EWMAC (Exponentially Weighted Moving Average Crossover)
# ============================================================================
print("\n3. Calculating EWMAC trading rules...")

def ewmac(price, vol, Lfast, Lslow):
    """
    EWMAC trading rule from systems.provided.rules.ewmac

    Returns:
        Raw forecast (normalized by volatility)
    """
    fast_ema = price.ewm(span=Lfast, min_periods=int(np.ceil(Lfast/2))).mean()
    slow_ema = price.ewm(span=Lslow, min_periods=int(np.ceil(Lslow/2))).mean()

    # Raw EWMAC
    raw_ewmac = fast_ema - slow_ema

    # Normalize by volatility (using price, not %)
    price_vol = vol * price

    # Forecast
    forecast = raw_ewmac / price_vol.ffill()

    return forecast

# Define multiple EWMAC variations
rules = {
    'ewmac2_8': (2, 8),
    'ewmac4_16': (4, 16),
    'ewmac8_32': (8, 32),
    'ewmac16_64': (16, 64),
    'ewmac32_128': (32, 128),
}

raw_forecasts = {}
for name, (Lfast, Lslow) in rules.items():
    raw_forecasts[name] = ewmac(prices, vol, Lfast, Lslow)
    print(f"   {name}: Lfast={Lfast}, Lslow={Lslow}")

# ============================================================================
# FORECAST SCALING
# ============================================================================
print("\n4. Scaling forecasts...")

def forecast_scalar(forecast, target_abs=10.0, window=250000, min_periods=500):
    """
    Calculate adaptive forecast scalar
    Based on sysquant.estimators.forecast_scalar
    """
    # Remove zeros
    forecast_copy = forecast.copy()
    forecast_copy[forecast_copy == 0.0] = np.nan

    # Average absolute value
    avg_abs = forecast_copy.abs().rolling(window=window, min_periods=min_periods).mean()

    # Scalar = target / average
    scalar = target_abs / avg_abs

    # Use last scalar value (expanding window means we use all history)
    return scalar.iloc[-1] if pd.notna(scalar.iloc[-1]) else 1.0

scaled_forecasts = {}
scalars = {}

for name, raw_fc in raw_forecasts.items():
    # Calculate scalar
    scalar = forecast_scalar(raw_fc, target_abs=10.0)
    scalars[name] = scalar

    # Scale forecast
    scaled = raw_fc * scalar

    # Cap at +/- 20
    scaled = scaled.clip(-20, 20)

    scaled_forecasts[name] = scaled

    print(f"   {name}: scalar={scalar:.3f}, mean={scaled.mean():.2f}, std={scaled.std():.2f}")

# ============================================================================
# FORECAST COMBINATION
# ============================================================================
print("\n5. Combining forecasts...")

# Equal weights
weights = {name: 0.2 for name in rules.keys()}

# Combine
combined_forecast = pd.DataFrame(scaled_forecasts).mul(pd.Series(weights)).sum(axis=1)

# Forecast Diversification Multiplier (FDM) = 1.0 for now
fdm = 1.0
combined_forecast = combined_forecast * fdm

# Cap again
combined_forecast = combined_forecast.clip(-20, 20)

print(f"   Combined forecast mean: {combined_forecast.mean():.2f}")
print(f"   Combined forecast std: {combined_forecast.std():.2f}")
print(f"   FDM: {fdm}")

# ============================================================================
# POSITION SIZING
# ============================================================================
print("\n6. Position sizing...")

# Config
notional_capital = 100000  # $100k
percentage_vol_target = 25.0  # 25% annual
daily_cash_vol_target = notional_capital * (percentage_vol_target / 100.0) / 16.0

print(f"   Capital: ${notional_capital:,.0f}")
print(f"   Vol target: {percentage_vol_target}% annual")
print(f"   Daily cash vol target: ${daily_cash_vol_target:,.2f}")

# Instrument value volatility
price_vol = vol * prices  # $ volatility per contract
instrument_value_vol = price_vol  # Assuming 1:1 contract size

# Volatility scalar
vol_scalar = daily_cash_vol_target / instrument_value_vol

# Subsystem position
avg_abs_forecast = 10.0
subsystem_position = vol_scalar * combined_forecast / avg_abs_forecast

# Portfolio position (only 1 instrument, so same as subsystem)
instrument_weight = 1.0
idm = 1.0  # Instrument Diversification Multiplier
portfolio_position = subsystem_position * instrument_weight * idm

print(f"   Current position: {portfolio_position.iloc[-1]:.4f} contracts")
print(f"   Position mean: {portfolio_position.mean():.4f}")
print(f"   Position std: {portfolio_position.std():.4f}")

# ============================================================================
# PERFORMANCE
# ============================================================================
print("\n7. Performance Analysis...")
print("="*80)

# Calculate returns
position_lagged = portfolio_position.shift(1)  # Use yesterday's position
strategy_returns = position_lagged * returns

# Cumulative returns
cum_returns = (1 + strategy_returns).cumprod()
cum_returns_pct = (cum_returns - 1) * 100

# Buy and hold
bh_returns = (prices / prices.iloc[0] - 1) * 100

# Stats
def calc_stats(returns_series, annual_factor=365):
    """Calculate annualized stats"""
    total_return = (returns_series + 1).prod() - 1
    annual_return = (1 + total_return) ** (annual_factor / len(returns_series)) - 1
    annual_vol = returns_series.std() * np.sqrt(annual_factor)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0

    return annual_return * 100, annual_vol * 100, sharpe

annual_ret, annual_vol, sharpe = calc_stats(strategy_returns.dropna())

print(f"\n   STRATEGY PERFORMANCE:")
print(f"     Annual return: {annual_ret:.2f}%")
print(f"     Annual volatility: {annual_vol:.2f}%")
print(f"     Sharpe ratio: {sharpe:.2f}")
print(f"     Total return: {cum_returns_pct.iloc[-1]:.2f}%")

# Drawdown
cum_max = cum_returns.cummax()
drawdown = (cum_returns - cum_max) / cum_max * 100
max_dd = drawdown.min()
print(f"     Max drawdown: {max_dd:.2f}%")

# Buy and hold stats
bh_final = bh_returns.iloc[-1]
print(f"\n   BUY & HOLD PERFORMANCE:")
print(f"     Total return: {bh_final:.2f}%")

# Year by year
print("\n   ANNUAL RETURNS:")
annual_rets = cum_returns_pct.resample('Y').last().pct_change() * 100
for year, ret in annual_rets.items():
    if pd.notna(ret):
        print(f"     {year.year}: {ret:+.2f}%")

# ============================================================================
# PLOTS
# ============================================================================
print("\n8. Generating plots...")

fig, axes = plt.subplots(5, 1, figsize=(14, 14))

# Price
axes[0].plot(prices, label='BTCUSDT', linewidth=1)
axes[0].set_title('BTCUSDT Price', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Price ($)')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Individual forecasts
axes[1].set_title('Individual EWMAC Forecasts (Scaled)', fontsize=12, fontweight='bold')
for name, fc in scaled_forecasts.items():
    axes[1].plot(fc, label=name, alpha=0.6, linewidth=0.8)
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1].axhline(y=20, color='r', linestyle='--', alpha=0.2)
axes[1].axhline(y=-20, color='r', linestyle='--', alpha=0.2)
axes[1].set_ylabel('Forecast')
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc='upper left', fontsize=8)

# Combined forecast
axes[2].plot(combined_forecast, label='Combined Forecast', linewidth=1, color='darkblue')
axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[2].axhline(y=20, color='r', linestyle='--', alpha=0.3)
axes[2].axhline(y=-20, color='r', linestyle='--', alpha=0.3)
axes[2].fill_between(combined_forecast.index, 0, combined_forecast,
                      where=(combined_forecast > 0), alpha=0.3, color='green', label='Long')
axes[2].fill_between(combined_forecast.index, 0, combined_forecast,
                      where=(combined_forecast < 0), alpha=0.3, color='red', label='Short')
axes[2].set_title('Combined Forecast', fontsize=12, fontweight='bold')
axes[2].set_ylabel('Forecast')
axes[2].grid(True, alpha=0.3)
axes[2].legend()

# Position
axes[3].plot(portfolio_position, label='Position', linewidth=1, color='purple')
axes[3].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[3].fill_between(portfolio_position.index, 0, portfolio_position,
                      where=(portfolio_position > 0), alpha=0.3, color='green')
axes[3].fill_between(portfolio_position.index, 0, portfolio_position,
                      where=(portfolio_position < 0), alpha=0.3, color='red')
axes[3].set_title('Position (contracts)', fontsize=12, fontweight='bold')
axes[3].set_ylabel('Position')
axes[3].grid(True, alpha=0.3)

# Equity curve comparison
axes[4].plot(cum_returns_pct, label='Strategy', linewidth=2, color='darkgreen')
axes[4].plot(bh_returns, label='Buy & Hold', linewidth=1, alpha=0.7, color='blue')
axes[4].fill_between(cum_returns_pct.index, 0, cum_returns_pct, alpha=0.2, color='green')
axes[4].set_title(f'Cumulative Returns (Strategy: {cum_returns_pct.iloc[-1]:.1f}% | B&H: {bh_final:.1f}%)',
                  fontsize=12, fontweight='bold')
axes[4].set_ylabel('Return (%)')
axes[4].grid(True, alpha=0.3)
axes[4].legend()

plt.tight_layout()
plt.savefig('btcusdt_backtest_results.png', dpi=150, bbox_inches='tight')
print("   Saved plot to: btcusdt_backtest_results.png")

print("\n" + "="*80)
print("BACKTEST COMPLETE!")
print("="*80)
print(f"\nSummary:")
print(f"  Strategy Sharpe: {sharpe:.2f}")
print(f"  Strategy Return: {cum_returns_pct.iloc[-1]:.2f}%")
print(f"  Buy & Hold Return: {bh_final:.2f}%")
print(f"  Max Drawdown: {max_dd:.2f}%")
