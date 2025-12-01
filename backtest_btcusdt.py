"""
BTCUSDT Backtesting Script using PySystemTrade
Demonstrates the framework's trading formulas applied to crypto
"""
import sys
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# Add pysystemtrade to path
sys.path.insert(0, os.path.join(os.getcwd(), 'pysystemtrade'))

from sysdata.sim.csv_futures_sim_data import csvFuturesSimData
from sysdata.config.configdata import Config
from systems.forecasting import Rules
from systems.basesystem import System
from systems.forecast_scale_cap import ForecastScaleCap
from systems.forecast_combine import ForecastCombine
from systems.positionsizing import PositionSizing
from systems.portfolio import Portfolios
from systems.accounts.accounts_stage import Account
from systems.rawdata import RawData

print("="*80)
print("BTCUSDT BACKTESTING WITH PYSYSTEMTRADE")
print("="*80)

# Load configuration
print("\n1. Loading configuration...")
config = Config("btcusdt_config.yaml")
print(f"   Instruments: {config.instruments}")
print(f"   Trading rules: {list(config.trading_rules.keys())}")
print(f"   Vol target: {config.percentage_vol_target}%")
print(f"   Capital: ${config.notional_trading_capital:,.0f}")

# Load data
print("\n2. Loading BTCUSDT data...")

class CryptoData(csvFuturesSimData):
    """Custom data loader for crypto"""
    def __init__(self):
        super().__init__(csv_data_paths={
            "csvFuturesInstrumentData": "pysystemtrade/data/futures/csvconfig",
            "csvRollParametersData": "pysystemtrade/data/futures",
        })

    def _get_csv_prices_for_code(self, instrument_code):
        """Override to load from crypto directory"""
        filename = f"pysystemtrade/data/crypto/adjusted_prices_csv/{instrument_code}_price.csv"
        try:
            df = pd.read_csv(filename, index_col=0, parse_dates=True)
            return df['price']
        except Exception as e:
            print(f"   Error loading {filename}: {e}")
            raise

data = CryptoData()

# Try to load the price data
try:
    prices = data.get_raw_price("BTCUSDT")
    print(f"   Loaded {len(prices)} daily prices")
    print(f"   Date range: {prices.index[0]} to {prices.index[-1]}")
    print(f"   Price range: ${prices.min():,.2f} to ${prices.max():,.2f}")
except Exception as e:
    print(f"   ERROR: Could not load data: {e}")
    sys.exit(1)

# Build system
print("\n3. Building trading system...")
print("   Stages: RawData → Rules → ForecastScaleCap → ForecastCombine → PositionSizing → Portfolio → Accounts")

system = System([
    Account(),
    Portfolios(),
    PositionSizing(),
    ForecastCombine(),
    ForecastScaleCap(),
    Rules(),
    RawData()
], data, config)

print("   System built successfully!")

# Analyze forecasts
print("\n4. Analyzing trading rules...")
print("-" * 80)

for rule_name in config.trading_rules.keys():
    try:
        # Get raw forecast
        forecast = system.rules.get_raw_forecast("BTCUSDT", rule_name)

        # Get scaled forecast
        scaled = system.forecastScaleCap.get_capped_forecast("BTCUSDT", rule_name)

        # Get scalar
        scalar = system.forecastScaleCap.get_forecast_scalar("BTCUSDT", rule_name)

        print(f"\n   {rule_name}:")
        print(f"     Raw forecast mean: {forecast.mean():.2f}, std: {forecast.std():.2f}")
        print(f"     Scaled forecast mean: {scaled.mean():.2f}, std: {scaled.std():.2f}")
        print(f"     Forecast scalar: {scalar:.3f}")
        print(f"     Last 5 values: {scaled.tail(5).values}")
    except Exception as e:
        print(f"     Error: {e}")

# Combined forecast
print("\n5. Combined forecast...")
try:
    combined = system.combForecast.get_combined_forecast("BTCUSDT")
    print(f"   Mean: {combined.mean():.2f}")
    print(f"   Std: {combined.std():.2f}")
    print(f"   Last 5 values: {combined.tail(5).values}")
except Exception as e:
    print(f"   Error: {e}")

# Position sizing
print("\n6. Position sizing...")
try:
    # Volatility
    vol = system.rawdata.daily_returns_volatility("BTCUSDT")
    print(f"   Current volatility: {vol.iloc[-1]:.4f}")

    # Position
    position = system.portfolio.get_notional_position("BTCUSDT")
    print(f"   Position mean: {position.mean():.2f}")
    print(f"   Position std: {position.std():.2f}")
    print(f"   Current position: {position.iloc[-1]:.2f} contracts")
    print(f"   Last 10 positions: {position.tail(10).values}")
except Exception as e:
    print(f"   Error: {e}")

# Performance
print("\n7. Performance Analysis...")
print("="*80)

try:
    # Get account curve
    account = system.accounts.portfolio()

    # Stats
    print("\n   GROSS PERFORMANCE (before costs):")
    gross_stats = account.gross.percent.stats()
    print(f"     Annual return: {gross_stats[0]:.2f}%")
    print(f"     Annual vol: {gross_stats[1]:.2f}%")
    print(f"     Sharpe ratio: {gross_stats[2]:.2f}")

    # Check if we have costs
    try:
        print("\n   NET PERFORMANCE (after costs):")
        net_stats = account.net.percent.stats()
        print(f"     Annual return: {net_stats[0]:.2f}%")
        print(f"     Annual vol: {net_stats[1]:.2f}%")
        print(f"     Sharpe ratio: {net_stats[2]:.2f}")
    except:
        print("\n   (Cost data not available)")

    # Drawdown
    curve = account.gross.percent.curve()
    cum_max = curve.cummax()
    drawdown = (curve - cum_max) / cum_max * 100
    print(f"\n   Max drawdown: {drawdown.min():.2f}%")

    # Year by year
    print("\n   ANNUAL RETURNS:")
    returns_by_year = curve.resample('Y').last().pct_change() * 100
    for year, ret in returns_by_year.items():
        if pd.notna(ret):
            print(f"     {year.year}: {ret:+.2f}%")

except Exception as e:
    print(f"   Error calculating performance: {e}")
    import traceback
    traceback.print_exc()

# Create plots
print("\n8. Generating plots...")
try:
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    # Price
    axes[0].plot(prices)
    axes[0].set_title('BTCUSDT Price')
    axes[0].set_ylabel('Price ($)')
    axes[0].grid(True)

    # Combined forecast
    axes[1].plot(combined)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1].axhline(y=20, color='r', linestyle='--', alpha=0.3)
    axes[1].axhline(y=-20, color='r', linestyle='--', alpha=0.3)
    axes[1].set_title('Combined Forecast')
    axes[1].set_ylabel('Forecast')
    axes[1].grid(True)

    # Position
    axes[2].plot(position)
    axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[2].set_title('Position (contracts)')
    axes[2].set_ylabel('Position')
    axes[2].grid(True)

    # Equity curve
    axes[3].plot(curve)
    axes[3].set_title('Cumulative Returns (%)')
    axes[3].set_ylabel('Return (%)')
    axes[3].grid(True)

    plt.tight_layout()
    plt.savefig('btcusdt_backtest_results.png', dpi=150)
    print("   Saved plot to: btcusdt_backtest_results.png")

except Exception as e:
    print(f"   Error creating plots: {e}")

print("\n" + "="*80)
print("BACKTEST COMPLETE!")
print("="*80)
