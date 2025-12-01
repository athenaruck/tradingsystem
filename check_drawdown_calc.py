"""
Check drawdown calculation
"""
import pandas as pd
import numpy as np

# Recreate the backtest quickly
prices = pd.read_csv('pysystemtrade/data/crypto/adjusted_prices_csv/BTCUSDT_price.csv',
                     index_col=0, parse_dates=True)['price']
returns = prices.pct_change()

# Dummy position (simplified)
vol = returns.ewm(span=35).std()
forecast = ((prices.ewm(span=16).mean() - prices.ewm(span=64).mean()) / (vol * prices)).clip(-20, 20) * 4
position = (1562.5 / (vol * prices)) * forecast / 10.0
position_lagged = position.shift(1)

# Strategy returns
strategy_returns = position_lagged * returns

print("="*80)
print("DRAWDOWN CALCULATION CHECK")
print("="*80)

print(f"\nStrategy Returns:")
print(f"  Mean: {strategy_returns.mean():.6f}")
print(f"  Std: {strategy_returns.std():.6f}")
print(f"  Min: {strategy_returns.min():.6f}")
print(f"  Max: {strategy_returns.max():.6f}")
print(f"  Count < -1.0 (losing >100%): {(strategy_returns < -1.0).sum()}")
print(f"  Count < -0.5 (losing >50%): {(strategy_returns < -0.5).sum()}")

# Check for extreme days
extreme_days = strategy_returns[strategy_returns.abs() > 0.2]
print(f"\n Extreme return days (>20%):")
if len(extreme_days) > 0:
    for idx in extreme_days.nlargest(10).index[:5]:
        print(f"  {idx.date()}: return={strategy_returns[idx]:.4f}, position={position[idx]:.4f}, price_ret={returns[idx]:.4f}")

# Cumulative equity
cum_equity = (1 + strategy_returns).cumprod()

print(f"\nCumulative Equity:")
print(f"  Start: {cum_equity.iloc[0]:.4f}")
print(f"  End: {cum_equity.iloc[-1]:.4f}")
print(f"  Min: {cum_equity.min():.4f}")
print(f"  Max: {cum_equity.max():.4f}")

# Check if it goes negative
negative_days = cum_equity[cum_equity < 0]
print(f"\n  Days with negative equity: {len(negative_days)}")
if len(negative_days) > 0:
    print(f"  First negative: {negative_days.index[0]}")
    print(f"  Most negative: {cum_equity.min():.4f} on {cum_equity.idxmin().date()}")

# Drawdown calculation - CORRECT way
peak = cum_equity.cummax()
drawdown_pct = (cum_equity / peak - 1) * 100

print(f"\nDrawdown:")
print(f"  Max: {drawdown_pct.min():.2f}%")
print(f"  When: {drawdown_pct.idxmin().date()}")
print(f"  Equity at that point: {cum_equity[drawdown_pct.idxmin()]:.4f}")
print(f"  Peak before: {peak[drawdown_pct.idxmin()]:.4f}")

# Check if the problem is compounding
print(f"\nChecking compounding issue...")
print(f"  If equity goes to 0.01 (lost 99%), one more -50% day makes it:")
print(f"  0.01 × (1 + -0.5) = {0.01 * 0.5:.4f}")
print(f"  That's a {(0.005 / 1.0 - 1) * 100:.2f}% total drawdown from starting equity")

# Show the worst drawdown period
worst_dd_date = drawdown_pct.idxmin()
period_start = drawdown_pct[:worst_dd_date].index[max(0, len(drawdown_pct[:worst_dd_date])-30)]
period_end = min(worst_dd_date + pd.Timedelta(days=30), drawdown_pct.index[-1])

print(f"\nWorst Drawdown Period ({period_start.date()} to {period_end.date()}):")
period_data = pd.DataFrame({
    'price': prices[period_start:period_end],
    'position': position[period_start:period_end],
    'return': returns[period_start:period_end],
    'strat_ret': strategy_returns[period_start:period_end],
    'equity': cum_equity[period_start:period_end],
    'dd': drawdown_pct[period_start:period_end]
})
print(period_data.head(20).to_string())
