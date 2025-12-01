"""
BTCUSDT Backtest with PROPER Risk Management
Implements PySystemTrade's Risk Overlay system
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("="*80)
print("BTCUSDT BACKTESTING - WITH RISK OVERLAY")
print("="*80)

# Load data
print("\n1. Loading BTCUSDT data...")
prices = pd.read_csv('pysystemtrade/data/crypto/adjusted_prices_csv/BTCUSDT_price.csv',
                     index_col=0, parse_dates=True)['price']
print(f"   Loaded {len(prices)} daily prices")
print(f"   Date range: {prices.index[0]} to {prices.index[-1]}")

returns = prices.pct_change()

# ============================================================================
# VOLATILITY
# ============================================================================
print("\n2. Calculating volatility...")

def robust_vol_calc(x, days=35, min_periods=10, vol_abs_min=0.0000000001):
    """Robust volatility calculation"""
    vol = x.ewm(span=days, min_periods=min_periods).std()
    vol[vol < vol_abs_min] = vol_abs_min
    vol_floor = vol.rolling(500, min_periods=100).quantile(0.05)
    vol = pd.concat([vol, vol_floor], axis=1).max(axis=1)
    return vol

vol = robust_vol_calc(returns, days=35)
print(f"   Current volatility: {vol.iloc[-1]:.4f} ({vol.iloc[-1]*100:.2f}%)")

# ============================================================================
# EWMAC RULES
# ============================================================================
print("\n3. Calculating EWMAC rules...")

def ewmac(price, vol, Lfast, Lslow):
    """EWMAC trading rule"""
    fast_ema = price.ewm(span=Lfast, min_periods=int(np.ceil(Lfast/2))).mean()
    slow_ema = price.ewm(span=Lslow, min_periods=int(np.ceil(Lslow/2))).mean()
    raw_ewmac = fast_ema - slow_ema
    price_vol = vol * price
    forecast = raw_ewmac / price_vol.ffill()
    return forecast

def forecast_scalar(forecast, target_abs=10.0, window=250000, min_periods=500):
    """Calculate forecast scalar"""
    forecast_copy = forecast.copy()
    forecast_copy[forecast_copy == 0.0] = np.nan
    avg_abs = forecast_copy.abs().rolling(window=window, min_periods=min_periods).mean()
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
    raw_fc = ewmac(prices, vol, Lfast, Lslow)
    scalar = forecast_scalar(raw_fc, target_abs=10.0)
    scaled = (raw_fc * scalar).clip(-20, 20)
    scaled_forecasts[name] = scaled
    print(f"   {name}: scalar={scalar:.3f}")

# Combined forecast
weights = {name: 0.2 for name in rules.keys()}
combined_forecast = pd.DataFrame(scaled_forecasts).mul(pd.Series(weights)).sum(axis=1)
fdm = 1.0
combined_forecast = (combined_forecast * fdm).clip(-20, 20)

print(f"\n4. Combined forecast mean: {combined_forecast.mean():.2f}")

# ============================================================================
# POSITION SIZING (without risk overlay yet)
# ============================================================================
print("\n5. Position sizing...")

notional_capital = 100000
percentage_vol_target = 25.0
daily_cash_vol_target = notional_capital * (percentage_vol_target / 100.0) / 16.0

price_vol = vol * prices
instrument_value_vol = price_vol
vol_scalar = daily_cash_vol_target / instrument_value_vol

avg_abs_forecast = 10.0
subsystem_position = vol_scalar * combined_forecast / avg_abs_forecast

# Portfolio (1 instrument)
instrument_weight = 1.0
idm = 1.0
notional_position = subsystem_position * instrument_weight * idm

print(f"   Notional position mean: {notional_position.mean():.4f}")
print(f"   Notional position std: {notional_position.std():.4f}")

# ============================================================================
# RISK OVERLAY - THE CRITICAL MISSING PIECE!
# ============================================================================
print("\n6. Applying Risk Overlay...")

def calculate_portfolio_risk(
    position: pd.Series,
    per_contract_value: pd.Series,
    instrument_vol: pd.Series
) -> pd.Series:
    """
    Calculate portfolio risk as % of capital

    Risk = |position| × per_contract_value × volatility / capital
    """
    notional_exposure = position.abs() * per_contract_value
    portfolio_risk = notional_exposure * instrument_vol / notional_capital
    return portfolio_risk

def calculate_shocked_vol_risk(
    position: pd.Series,
    per_contract_value: pd.Series,
    instrument_vol: pd.Series,
    shock_multiplier: float = 3.0
) -> pd.Series:
    """
    Calculate risk assuming volatility spikes by shock_multiplier
    """
    shocked_vol = instrument_vol * shock_multiplier
    notional_exposure = position.abs() * per_contract_value
    shocked_risk = notional_exposure * shocked_vol / notional_capital
    return shocked_risk

def calculate_leverage(
    position: pd.Series,
    per_contract_value: pd.Series
) -> pd.Series:
    """
    Calculate leverage = |position| × value / capital
    """
    notional_exposure = position.abs() * per_contract_value
    leverage = notional_exposure / notional_capital
    return leverage

def get_risk_multiplier(
    normal_risk: pd.Series,
    shocked_vol_risk: pd.Series,
    leverage: pd.Series,
    percentage_vol_target: float,
    max_risk_fraction_normal: float = 1.3,
    max_risk_fraction_shocked: float = 5.0,
    max_leverage: float = 5.0
) -> pd.Series:
    """
    Calculate risk multiplier based on multiple risk measures

    The multiplier is between 0 and 1:
    - 1.0 = no reduction
    - 0.5 = cut positions in half
    - 0.1 = cut positions to 10%

    Takes the MINIMUM (most conservative) of all multipliers
    """
    vol_target_decimal = percentage_vol_target / 100.0

    # 1. Normal risk limit
    risk_limit_normal = max_risk_fraction_normal * vol_target_decimal
    mult_normal = risk_limit_normal / normal_risk.clip(lower=0.0001)
    mult_normal = mult_normal.clip(upper=1.0)

    # 2. Shocked volatility limit
    risk_limit_shocked = max_risk_fraction_shocked * vol_target_decimal
    mult_shocked = risk_limit_shocked / shocked_vol_risk.clip(lower=0.0001)
    mult_shocked = mult_shocked.clip(upper=1.0)

    # 3. Leverage limit
    mult_leverage = max_leverage / leverage.clip(lower=0.0001)
    mult_leverage = mult_leverage.clip(upper=1.0)

    # Take minimum (most conservative)
    all_mults = pd.concat([mult_normal, mult_shocked, mult_leverage], axis=1)
    all_mults.columns = ['normal_risk', 'shocked_vol', 'leverage']

    joint_mult = all_mults.min(axis=1)

    return joint_mult, all_mults

# Calculate per-contract value
per_contract_value = prices  # 1 BTC per contract

# Calculate risk measures BEFORE applying overlay
normal_risk = calculate_portfolio_risk(notional_position, per_contract_value, vol)
shocked_vol_risk = calculate_shocked_vol_risk(notional_position, per_contract_value, vol, shock_multiplier=3.0)
leverage = calculate_leverage(notional_position, per_contract_value)

# Get risk multiplier
risk_multiplier, risk_components = get_risk_multiplier(
    normal_risk=normal_risk,
    shocked_vol_risk=shocked_vol_risk,
    leverage=leverage,
    percentage_vol_target=percentage_vol_target,
    max_risk_fraction_normal=1.3,
    max_risk_fraction_shocked=5.0,
    max_leverage=5.0
)

# Apply risk overlay
position_with_risk_overlay = notional_position * risk_multiplier

print(f"   Risk multiplier mean: {risk_multiplier.mean():.4f}")
print(f"   Risk multiplier min: {risk_multiplier.min():.4f}")
print(f"   Times risk kicked in: {(risk_multiplier < 0.99).sum()} days ({(risk_multiplier < 0.99).sum()/len(risk_multiplier)*100:.1f}%)")

# ============================================================================
# CAPITAL MULTIPLIER (usually 1.0 for backtesting)
# ============================================================================
capital_multiplier = 1.0
actual_position = position_with_risk_overlay * capital_multiplier

print(f"\n7. Final positions:")
print(f"   Actual position mean: {actual_position.mean():.4f}")
print(f"   Actual position std: {actual_position.std():.4f}")
print(f"   Current position: {actual_position.iloc[-1]:.4f}")

# ============================================================================
# PERFORMANCE
# ============================================================================
print("\n8. Performance Analysis...")
print("="*80)

# Strategy returns
position_lagged = actual_position.shift(1)
strategy_returns = position_lagged * returns

# Cumulative
cum_returns = (1 + strategy_returns).cumprod()
cum_returns_pct = (cum_returns - 1) * 100

# Buy and hold
bh_returns = (prices / prices.iloc[0] - 1) * 100

# Stats
def calc_stats(returns_series, annual_factor=365):
    total_return = (returns_series + 1).prod() - 1
    annual_return = (1 + total_return) ** (annual_factor / len(returns_series)) - 1
    annual_vol = returns_series.std() * np.sqrt(annual_factor)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0
    return annual_return * 100, annual_vol * 100, sharpe

annual_ret, annual_vol, sharpe = calc_stats(strategy_returns.dropna())

print(f"\n   STRATEGY PERFORMANCE (with risk overlay):")
print(f"     Annual return: {annual_ret:.2f}%")
print(f"     Annual volatility: {annual_vol:.2f}%")
print(f"     Sharpe ratio: {sharpe:.2f}")
print(f"     Total return: {cum_returns_pct.iloc[-1]:.2f}%")

# Drawdown
cum_max = cum_returns.cummax()
drawdown = (cum_returns - cum_max) / cum_max * 100
max_dd = drawdown.min()
print(f"     Max drawdown: {max_dd:.2f}%")

print(f"\n   BUY & HOLD:")
print(f"     Total return: {bh_returns.iloc[-1]:.2f}%")

# Without risk overlay comparison
position_no_risk = notional_position.shift(1)
returns_no_risk = position_no_risk * returns
cum_no_risk = (1 + returns_no_risk).cumprod()
cum_no_risk_pct = (cum_no_risk - 1) * 100
annual_ret_no_risk, annual_vol_no_risk, sharpe_no_risk = calc_stats(returns_no_risk.dropna())

print(f"\n   WITHOUT RISK OVERLAY (for comparison):")
print(f"     Annual return: {annual_ret_no_risk:.2f}%")
print(f"     Annual volatility: {annual_vol_no_risk:.2f}%")
print(f"     Sharpe ratio: {sharpe_no_risk:.2f}")

# ============================================================================
# PLOTS
# ============================================================================
print("\n9. Generating plots...")

fig, axes = plt.subplots(6, 1, figsize=(14, 16))

# Price
axes[0].plot(prices, linewidth=1, color='blue')
axes[0].set_title('BTCUSDT Price', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Price ($)')
axes[0].grid(True, alpha=0.3)

# Combined forecast
axes[1].plot(combined_forecast, linewidth=1, color='darkblue')
axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[1].axhline(y=20, color='r', linestyle='--', alpha=0.3)
axes[1].axhline(y=-20, color='r', linestyle='--', alpha=0.3)
axes[1].fill_between(combined_forecast.index, 0, combined_forecast,
                      where=(combined_forecast > 0), alpha=0.3, color='green')
axes[1].fill_between(combined_forecast.index, 0, combined_forecast,
                      where=(combined_forecast < 0), alpha=0.3, color='red')
axes[1].set_title('Combined Forecast', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Forecast')
axes[1].grid(True, alpha=0.3)

# Risk multiplier components
axes[2].plot(risk_components['normal_risk'], label='Normal Risk', linewidth=1, alpha=0.7)
axes[2].plot(risk_components['shocked_vol'], label='Shocked Vol', linewidth=1, alpha=0.7)
axes[2].plot(risk_components['leverage'], label='Leverage', linewidth=1, alpha=0.7)
axes[2].plot(risk_multiplier, label='Final (Min)', linewidth=2, color='black')
axes[2].axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
axes[2].set_title('Risk Multiplier Components', fontsize=12, fontweight='bold')
axes[2].set_ylabel('Multiplier')
axes[2].legend(loc='upper left', fontsize=8)
axes[2].grid(True, alpha=0.3)
axes[2].set_ylim([0, 1.1])

# Position comparison
axes[3].plot(notional_position, label='Without Risk Overlay', linewidth=1, alpha=0.6, color='red')
axes[3].plot(actual_position, label='With Risk Overlay', linewidth=1.5, color='darkgreen')
axes[3].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes[3].set_title('Position Comparison', fontsize=12, fontweight='bold')
axes[3].set_ylabel('Position (contracts)')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

# Volatility
axes[4].plot(vol * 100, linewidth=1, color='orange')
axes[4].set_title('Daily Volatility', fontsize=12, fontweight='bold')
axes[4].set_ylabel('Vol (%)')
axes[4].grid(True, alpha=0.3)

# Equity curves
axes[5].plot(cum_returns_pct, label=f'With Risk Overlay (Sharpe: {sharpe:.2f})',
             linewidth=2, color='darkgreen')
axes[5].plot(cum_no_risk_pct, label=f'Without Risk Overlay (Sharpe: {sharpe_no_risk:.2f})',
             linewidth=1, alpha=0.7, color='red', linestyle='--')
axes[5].plot(bh_returns, label='Buy & Hold', linewidth=1, alpha=0.5, color='blue')
axes[5].set_title(f'Cumulative Returns Comparison', fontsize=12, fontweight='bold')
axes[5].set_ylabel('Return (%)')
axes[5].legend()
axes[5].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('btcusdt_backtest_with_risk_overlay.png', dpi=150, bbox_inches='tight')
print("   Saved: btcusdt_backtest_with_risk_overlay.png")

print("\n" + "="*80)
print("BACKTEST COMPLETE!")
print("="*80)
print(f"\nIMPACT OF RISK OVERLAY:")
print(f"  Sharpe WITH overlay:    {sharpe:.2f}")
print(f"  Sharpe WITHOUT overlay: {sharpe_no_risk:.2f}")
print(f"  Improvement: {((sharpe/sharpe_no_risk - 1) * 100):.1f}%")
print(f"\n  Max DD WITH overlay:    {max_dd:.2f}%")
print(f"  Times risk reduced positions: {(risk_multiplier < 0.99).sum()} days")
