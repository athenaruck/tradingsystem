"""
BTCUSDT Backtest - PROPERLY FIXED
Implements:
1. Mixed volatility (fast + slow components)
2. Maximum position limits
3. Risk overlay
4. Capital multiplier
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("="*80)
print("BTCUSDT BACKTEST - PROPERLY RISK MANAGED")
print("="*80)

# Load data
prices = pd.read_csv('pysystemtrade/data/crypto/adjusted_prices_csv/BTCUSDT_price.csv',
                     index_col=0, parse_dates=True)['price']
returns = prices.pct_change()
print(f"\n1. Data: {len(prices)} days from {prices.index[0].date()} to {prices.index[-1].date()}")

# ============================================================================
# MIXED VOLATILITY (Fast + Slow components)
# ============================================================================
print("\n2. Calculating MIXED volatility...")

def mixed_vol_calc(returns, fast_span=35, slow_years=10, proportion_slow=0.3,
                   vol_abs_min=0.0000000001):
    """
    Mixed volatility: blend of fast and slow vol
    This prevents over-sizing in low-vol regimes
    """
    # Fast vol (35 days)
    vol_fast = returns.ewm(span=fast_span, min_periods=10).std()

    # Slow vol (10 years = 3650 days)
    vol_slow = returns.ewm(span=slow_years*365, min_periods=100).std()

    # Mix: 30% slow, 70% fast
    vol_mixed = proportion_slow * vol_slow + (1 - proportion_slow) * vol_fast

    # Floor at minimum
    vol_mixed[vol_mixed < vol_abs_min] = vol_abs_min

    # Floor at 5th percentile over 500 days
    vol_floor = vol_mixed.rolling(500, min_periods=100).quantile(0.05)
    vol_mixed = pd.concat([vol_mixed, vol_floor], axis=1).max(axis=1)

    return vol_mixed, vol_fast, vol_slow

vol, vol_fast, vol_slow = mixed_vol_calc(returns, fast_span=35, slow_years=10, proportion_slow=0.3)

print(f"   Current vol (mixed): {vol.iloc[-1]:.4f} ({vol.iloc[-1]*100:.2f}%)")
print(f"   Current vol (fast only): {vol_fast.iloc[-1]:.4f}")
print(f"   Current vol (slow only): {vol_slow.iloc[-1]:.4f}")
print(f"   Mean vol: {vol.mean():.4f}")

# ============================================================================
# EWMAC RULES
# ============================================================================
print("\n3. Calculating EWMAC rules...")

def ewmac(price, vol, Lfast, Lslow):
    fast_ema = price.ewm(span=Lfast, min_periods=int(np.ceil(Lfast/2))).mean()
    slow_ema = price.ewm(span=Lslow, min_periods=int(np.ceil(Lslow/2))).mean()
    raw = fast_ema - slow_ema
    forecast = raw / (vol * price).ffill()
    return forecast

def forecast_scalar(forecast, target_abs=10.0, window=250000, min_periods=500):
    fc = forecast.copy()
    fc[fc == 0.0] = np.nan
    avg_abs = fc.abs().rolling(window=window, min_periods=min_periods).mean()
    scalar = target_abs / avg_abs
    return scalar.iloc[-1] if pd.notna(scalar.iloc[-1]) else 1.0

rules = {
    'ewmac2_8': (2, 8),
    'ewmac4_16': (4, 16),
    'ewmac8_32': (8, 32),
    'ewmac16_64': (16, 64),
    'ewmac32_128': (32, 128),
}

scaled_forecasts = {}
for name, (Lfast, Lslow) in rules.items():
    raw = ewmac(prices, vol, Lfast, Lslow)
    scalar = forecast_scalar(raw)
    scaled = (raw * scalar).clip(-20, 20)
    scaled_forecasts[name] = scaled

combined_forecast = pd.DataFrame(scaled_forecasts).mul(0.2, axis=1).sum(axis=1)
combined_forecast = combined_forecast.clip(-20, 20)

print(f"   Combined forecast: mean={combined_forecast.mean():.2f}, std={combined_forecast.std():.2f}")

# ============================================================================
# POSITION SIZING
# ============================================================================
print("\n4. Position sizing with vol targeting...")

notional_capital = 100000
percentage_vol_target = 16.0  # REDUCED from 25% (more conservative)
daily_cash_vol_target = notional_capital * (percentage_vol_target / 100.0) / 16.0

print(f"   Capital: ${notional_capital:,.0f}")
print(f"   Vol target: {percentage_vol_target}%")
print(f"   Daily cash vol target: ${daily_cash_vol_target:,.2f}")

price_vol = vol * prices
vol_scalar = daily_cash_vol_target / price_vol
subsystem_position = vol_scalar * combined_forecast / 10.0

# ============================================================================
# MAXIMUM POSITION LIMITS (CRITICAL!)
# ============================================================================
print("\n5. Applying maximum position limits...")

MAX_POSITION = 3.0  # Maximum ±3 contracts per instrument

notional_position_uncapped = subsystem_position * 1.0 * 1.0  # × instrument_weight × IDM
notional_position = notional_position_uncapped.clip(-MAX_POSITION, MAX_POSITION)

times_capped = (notional_position_uncapped.abs() > MAX_POSITION).sum()
print(f"   Max position limit: ±{MAX_POSITION} contracts")
print(f"   Times position was capped: {times_capped} days ({times_capped/len(notional_position)*100:.1f}%)")
print(f"   Position mean: {notional_position.mean():.4f}")
print(f"   Position std: {notional_position.std():.4f}")

# ============================================================================
# RISK OVERLAY
# ============================================================================
print("\n6. Applying risk overlay...")

def calculate_risk_metrics(position, prices, vol, capital):
    per_contract_value = prices
    notional_exposure = position.abs() * per_contract_value
    leverage = notional_exposure / capital
    normal_risk = leverage * vol
    shocked_risk = leverage * vol * 3.0
    return leverage, normal_risk, shocked_risk

leverage, normal_risk, shocked_risk = calculate_risk_metrics(notional_position, prices, vol, notional_capital)

def get_risk_multiplier(normal_risk, shocked_risk, leverage, vol_target_pct,
                        max_normal=1.3, max_shocked=5.0, max_lev=3.0):
    vol_target = vol_target_pct / 100.0
    mult_normal = (max_normal * vol_target / normal_risk.clip(lower=0.0001)).clip(upper=1.0)
    mult_shocked = (max_shocked * vol_target / shocked_risk.clip(lower=0.0001)).clip(upper=1.0)
    mult_lev = (max_lev / leverage.clip(lower=0.0001)).clip(upper=1.0)

    all_mults = pd.concat([mult_normal, mult_shocked, mult_lev], axis=1)
    all_mults.columns = ['normal', 'shocked', 'leverage']
    joint_mult = all_mults.min(axis=1)
    return joint_mult, all_mults

risk_mult, risk_components = get_risk_multiplier(
    normal_risk, shocked_risk, leverage, percentage_vol_target,
    max_normal=1.3, max_shocked=5.0, max_lev=3.0  # Tighter leverage limit
)

position_with_risk = notional_position * risk_mult

times_risk_reduced = (risk_mult < 0.99).sum()
print(f"   Times risk overlay reduced position: {times_risk_reduced} days ({times_risk_reduced/len(risk_mult)*100:.1f}%)")
print(f"   Risk multiplier: mean={risk_mult.mean():.4f}, min={risk_mult.min():.4f}")

# ============================================================================
# CAPITAL MULTIPLIER
# ============================================================================
capital_multiplier = 1.0
actual_position = position_with_risk * capital_multiplier

print(f"\n7. Final position:")
print(f"   Mean: {actual_position.mean():.4f}")
print(f"   Std: {actual_position.std():.4f}")
print(f"   Max: {actual_position.max():.4f}")
print(f"   Min: {actual_position.min():.4f}")

# ============================================================================
# PERFORMANCE
# ============================================================================
print("\n8. Performance Analysis...")
print("="*80)

position_lagged = actual_position.shift(1)
strategy_returns = position_lagged * returns

# Check for blowup
extreme_losses = strategy_returns[strategy_returns < -0.5]
print(f"\n   Checking for blowup risks:")
print(f"   Days with >50% loss: {len(extreme_losses)}")
if len(extreme_losses) > 0:
    print(f"   Worst day: {strategy_returns.min():.4f} on {strategy_returns.idxmin().date()}")

cum_equity = (1 + strategy_returns).cumprod()
cum_returns_pct = (cum_equity - 1) * 100

# Check for negative equity
negative_days = cum_equity[cum_equity < 0]
print(f"   Days with negative equity: {len(negative_days)}")
if len(negative_days) > 0:
    print(f"   *** WARNING: Equity went negative! ***")
    print(f"   First: {negative_days.index[0].date()}")
    print(f"   Worst: {cum_equity.min():.4f} on {cum_equity.idxmin().date()}")

def calc_stats(ret_series):
    total_ret = (ret_series + 1).prod() - 1
    annual_ret = (1 + total_ret) ** (365 / len(ret_series)) - 1
    annual_vol = ret_series.std() * np.sqrt(365)
    sharpe = annual_ret / annual_vol if annual_vol > 0 else 0
    return annual_ret * 100, annual_vol * 100, sharpe

annual_ret, annual_vol, sharpe = calc_stats(strategy_returns.dropna())

print(f"\n   STRATEGY (with all protections):")
print(f"     Annual return: {annual_ret:.2f}%")
print(f"     Annual volatility: {annual_vol:.2f}%")
print(f"     Sharpe ratio: {sharpe:.2f}")
print(f"     Total return: {cum_returns_pct.iloc[-1]:.2f}%")

# Drawdown
peak = cum_equity.cummax()
drawdown = (cum_equity / peak - 1) * 100
max_dd = drawdown.min()
print(f"     Max drawdown: {max_dd:.2f}%")

# Buy & hold
bh_returns = (prices / prices.iloc[0] - 1) * 100
print(f"\n   BUY & HOLD:")
print(f"     Total return: {bh_returns.iloc[-1]:.2f}%")

# Without position limits (for comparison)
position_no_limits = subsystem_position.shift(1)
returns_no_limits = position_no_limits * returns
ann_ret_nl, ann_vol_nl, sharpe_nl = calc_stats(returns_no_limits.dropna())
print(f"\n   WITHOUT POSITION LIMITS (would have):")
print(f"     Annual return: {ann_ret_nl:.2f}%")
print(f"     Sharpe: {sharpe_nl:.2f}")

# ============================================================================
# PLOTS
# ============================================================================
print("\n9. Generating plots...")

fig, axes = plt.subplots(7, 1, figsize=(14, 18))

# Price
axes[0].plot(prices, linewidth=1)
axes[0].set_title('BTCUSDT Price', fontweight='bold')
axes[0].set_ylabel('Price ($)')
axes[0].grid(True, alpha=0.3)

# Volatility comparison
axes[1].plot(vol_fast * 100, label='Fast (35d)', alpha=0.7, linewidth=1)
axes[1].plot(vol_slow * 100, label='Slow (10y)', alpha=0.7, linewidth=1)
axes[1].plot(vol * 100, label='Mixed', linewidth=2, color='black')
axes[1].set_title('Volatility Components', fontweight='bold')
axes[1].set_ylabel('Vol (%)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Combined forecast
axes[2].plot(combined_forecast, linewidth=1)
axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[2].axhline(y=20, color='r', linestyle='--', alpha=0.2)
axes[2].axhline(y=-20, color='r', linestyle='--', alpha=0.2)
axes[2].set_title('Combined Forecast', fontweight='bold')
axes[2].set_ylabel('Forecast')
axes[2].grid(True, alpha=0.3)

# Position: uncapped vs capped
axes[3].plot(notional_position_uncapped, label='Without Limits', alpha=0.5, linewidth=1, color='red')
axes[3].plot(notional_position, label='With Max ±3 Limit', linewidth=1.5, color='green')
axes[3].axhline(y=MAX_POSITION, color='r', linestyle='--', alpha=0.5, label='Limit')
axes[3].axhline(y=-MAX_POSITION, color='r', linestyle='--', alpha=0.5)
axes[3].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[3].set_title('Position Limits Impact', fontweight='bold')
axes[3].set_ylabel('Position')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

# Risk multiplier
axes[4].plot(risk_components['normal'], label='Normal Risk', alpha=0.6, linewidth=1)
axes[4].plot(risk_components['shocked'], label='Shocked Vol', alpha=0.6, linewidth=1)
axes[4].plot(risk_components['leverage'], label='Leverage', alpha=0.6, linewidth=1)
axes[4].plot(risk_mult, label='Final', linewidth=2, color='black')
axes[4].axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
axes[4].set_title('Risk Overlay Components', fontweight='bold')
axes[4].set_ylabel('Multiplier')
axes[4].legend(fontsize=8)
axes[4].grid(True, alpha=0.3)
axes[4].set_ylim([0, 1.1])

# Leverage
axes[5].plot(leverage, linewidth=1, color='orange')
axes[5].axhline(y=3.0, color='r', linestyle='--', alpha=0.5, label='Max Leverage')
axes[5].axhline(y=1.0, color='g', linestyle='--', alpha=0.3, label='1x')
axes[5].set_title('Leverage', fontweight='bold')
axes[5].set_ylabel('Leverage')
axes[5].legend()
axes[5].grid(True, alpha=0.3)

# Equity curves
axes[6].plot(cum_returns_pct, label=f'Strategy (Sharpe: {sharpe:.2f})', linewidth=2, color='darkgreen')
axes[6].plot(bh_returns, label='Buy & Hold', linewidth=1, alpha=0.7)
axes[6].set_title('Cumulative Returns', fontweight='bold')
axes[6].set_ylabel('Return (%)')
axes[6].legend()
axes[6].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('btcusdt_backtest_FIXED.png', dpi=150)
print("   Saved: btcusdt_backtest_FIXED.png")

print("\n" + "="*80)
print("BACKTEST COMPLETE")
print("="*80)
print(f"\nKEY IMPROVEMENTS:")
print(f"  Mixed volatility: prevents over-sizing in low-vol regimes")
print(f"  Position limits: prevents extreme positions (capped {times_capped} times)")
print(f"  Risk overlay: reduces positions when risk too high ({times_risk_reduced} times)")
print(f"  Lower vol target: 16% vs 25% (more conservative)")
print(f"\n  Result: Sharpe = {sharpe:.2f}, Max DD = {max_dd:.2f}%")
