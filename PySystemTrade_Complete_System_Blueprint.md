# PySystemTrade Complete System Blueprint

## Table of Contents
1. [System Architecture Overview](#system-architecture-overview)
2. [Core Trading Strategies](#core-trading-strategies)
3. [Data Pipeline & Processing](#data-pipeline--processing)
4. [Risk Management Framework](#risk-management-framework)
5. [Position Sizing & Portfolio Management](#position-sizing--portfolio-management)
6. [Execution System](#execution-system)
7. [Configuration & Customization](#configuration--customization)
8. [Implementation for Crypto](#implementation-for-crypto)

---

## System Architecture Overview

PySystemTrade is a sophisticated systematic trading framework built on a modular, stage-based architecture. The system processes market data through multiple stages, each handling specific aspects of the trading process.

### Core Architecture Components

```
System
├── RawData Stage          # Data preprocessing and volatility calculations
├── Rules Stage            # Trading rule execution and signal generation
├── ForecastScaleCap Stage # Signal scaling and capping
├── ForecastCombine Stage  # Signal combination and diversification
├── PositionSizing Stage   # Position sizing calculations
├── Portfolio Stage       # Portfolio-level risk management
└── Accounts Stage        # P&L tracking and performance metrics
```

### Key Design Principles

1. **Modularity**: Each stage is independent and can be swapped or modified
2. **Caching**: Intelligent caching system prevents redundant calculations
3. **Configuration-Driven**: All parameters controlled via YAML configuration
4. **Risk-First**: Multiple layers of risk management throughout the system
5. **Extensibility**: Easy to add new strategies, data sources, or execution methods

---

## Core Trading Strategies

### 1. EWMAC (Exponentially Weighted Moving Average Crossover)

**Core Logic**: Trend-following strategy using two exponential moving averages
- **Formula**: `(fast_ewma - slow_ewma) / volatility`
- **Parameters**: 
  - `Lfast`: Fast EMA period (typically 4-64)
  - `Lslow`: Slow EMA period (typically 16-256)
  - `vol_days`: Volatility calculation period (default 35)

**Implementation Details**:
```python
def ewmac(price, vol, Lfast, Lslow):
    fast_ewma = price.ewm(span=Lfast).mean()
    slow_ewma = price.ewm(span=Lslow).mean()
    return (fast_ewma - slow_ewma) / vol.ffill()
```

**Variations**:
- `ewmac2_8`: Lfast=2, Lslow=8 (very short-term)
- `ewmac4_16`: Lfast=4, Lslow=16 (short-term)
- `ewmac8_32`: Lfast=8, Lslow=32 (medium-term)
- `ewmac16_64`: Lfast=16, Lslow=64 (long-term)
- `ewmac32_128`: Lfast=32, Lslow=128 (very long-term)
- `ewmac64_256`: Lfast=64, Lslow=256 (ultra long-term)

### 2. Breakout Strategy

**Core Logic**: Identifies breakouts from recent price ranges
- **Formula**: `40.0 * ((price - roll_mean) / (roll_max - roll_min))`
- **Parameters**:
  - `lookback`: Rolling window period (default 10)
  - `smooth`: Optional smoothing period

**Implementation**:
```python
def breakout(price, lookback=10, smooth=None):
    roll_max = price.rolling(lookback).max()
    roll_min = price.rolling(lookback).min()
    roll_mean = price.rolling(lookback).mean()
    
    signal = 40.0 * ((price - roll_mean) / (roll_max - roll_min))
    
    if smooth:
        signal = signal.ewm(span=smooth).mean()
    
    return signal
```

### 3. Carry Strategy

**Core Logic**: Exploits roll yield differences in futures markets
- **Formula**: `(raw_carry - median_carry) / vol_normalized`
- **Parameters**:
  - `smooth_days`: Smoothing period (default 90)

**Implementation**:
```python
def carry(raw_carry, smooth_days=90):
    return raw_carry.ewm(smooth_days).mean()

def relative_carry(smoothed_carry_this_instrument, median_carry_for_asset_class):
    return smoothed_carry_this_instrument - median_carry_for_asset_class
```

### 4. Relative Momentum Strategy

**Core Logic**: Compares instrument performance to asset class average
- **Formula**: `average_outperformance_over_horizon`
- **Parameters**:
  - `horizon`: Lookback period (default 250)
  - `ewma_span`: Smoothing period

**Implementation**:
```python
def relative_momentum(normalised_price_this_instrument, normalised_price_for_asset_class, horizon=250, ewma_span=None):
    outperformance = normalised_price_this_instrument - normalised_price_for_asset_class
    avg_outperformance = outperformance.rolling(horizon).mean()
    
    if ewma_span:
        avg_outperformance = avg_outperformance.ewm(span=ewma_span).mean()
    
    return avg_outperformance
```

### 5. Cross-Sectional Mean Reversion

**Core Logic**: Contrarian strategy based on relative performance
- **Formula**: `-outperformance_relative_to_asset_class`
- **Parameters**:
  - `horizon`: Lookback period (default 250)
  - `ewma_span`: Smoothing period

**Implementation**:
```python
def cross_sectional_mean_reversion(normalised_price_this_instrument, normalised_price_for_asset_class, horizon=250, ewma_span=None):
    outperformance = normalised_price_this_instrument - normalised_price_for_asset_class
    avg_outperformance = outperformance.rolling(horizon).mean()
    
    if ewma_span:
        avg_outperformance = avg_outperformance.ewm(span=ewma_span).mean()
    
    return -avg_outperformance  # Contrarian signal
```

### 6. Acceleration Strategy

**Core Logic**: Captures momentum acceleration using EWMAC differences
- **Formula**: `ewmac_signal - lagged_ewmac_signal`
- **Parameters**:
  - `Lfast`: Fast EMA period (default 4)

**Implementation**:
```python
def accel(price, vol, Lfast=4):
    ewmac_signal = ewmac(price, vol, Lfast, Lfast*4)
    lagged_signal = ewmac_signal.shift(1)
    return ewmac_signal - lagged_signal
```

### 7. Mean Reversion Wings

**Core Logic**: Contrarian strategy triggered by extreme EWMAC signals
- **Formula**: `-ewmac_signal` (when |ewmac| > 3*std)
- **Parameters**:
  - `Lfast`: Fast EMA period (default 4)

**Implementation**:
```python
def mr_wings(price, vol, Lfast=4):
    ewmac_signal = ewmac(price, vol, Lfast, Lfast*4)
    signal_std = ewmac_signal.rolling(250).std()
    
    extreme_signal = abs(ewmac_signal) > 3 * signal_std
    return -ewmac_signal * extreme_signal
```

### 8. Factor Trading Rules

**Core Logic**: Generic framework for factor-based strategies
- **Formula**: `factor_value_normalized_and_smoothed`
- **Parameters**:
  - `smooth`: Smoothing period (default 90)

**Implementation**:
```python
def factor_trading_rule(demean_factor_value, smooth=90):
    factor_vol = demean_factor_value.rolling(250).std()
    normalized_factor = demean_factor_value / factor_vol
    return normalized_factor.ewm(span=smooth).mean()
```

---

## Data Pipeline & Processing

### RawData Stage Architecture

The RawData stage is the foundation of the system, handling all data preprocessing and providing clean, standardized data to downstream stages.

#### Key Data Processing Functions

1. **Price Data Processing**:
   - Daily price extraction and alignment
   - Hourly price data for intraday strategies
   - Natural frequency price handling

2. **Volatility Calculations**:
   ```python
   def daily_returns_volatility(self, instrument_code):
       volconfig = copy(self.config.volatility_calculation)
       which_returns = volconfig.pop("name_returns_attr_in_rawdata")
       returns_func = getattr(self, which_returns)
       price_returns = returns_func(instrument_code)
       
       vol_multiplier = volconfig.pop("multiplier_to_get_daily_vol")
       volfunction = resolve_function(volconfig.pop("func"))
       raw_vol = volfunction(price_returns, **volconfig)
       
       return vol_multiplier * raw_vol
   ```

3. **Returns Processing**:
   - Daily returns calculation
   - Percentage returns for volatility normalization
   - Volatility-normalized returns for strategy inputs

4. **Carry Data Processing**:
   - Raw futures roll calculations
   - Annualized roll calculations
   - Carry normalization by volatility

#### Data Quality Controls

1. **Missing Data Handling**:
   - Forward filling for price continuity
   - Proper alignment of different data frequencies
   - Error handling for missing instruments

2. **Data Validation**:
   - Length checks for sufficient history
   - Volatility bounds checking
   - Price continuity validation

### Data Flow Architecture

```
Raw Market Data
    ↓
Data Validation & Cleaning
    ↓
Volatility Calculations
    ↓
Returns Processing
    ↓
Strategy-Specific Data Preparation
    ↓
Cached Results for Downstream Stages
```

---

## Risk Management Framework

### Multi-Layer Risk Management

The system implements multiple layers of risk management to protect capital and ensure consistent performance.

#### 1. Forecast Scaling & Capping

**Purpose**: Normalize signals across different strategies and instruments

**Implementation**:
```python
def get_capped_forecast(self, instrument_code, rule_variation_name):
    scaled_forecast = self.get_scaled_forecast(instrument_code, rule_variation_name)
    upper_cap = self.get_forecast_cap()
    lower_floor = self.get_forecast_floor()
    
    return scaled_forecast.clip(upper=upper_cap, lower=lower_floor)
```

**Key Parameters**:
- `forecast_cap`: Maximum forecast value (default 20)
- `forecast_floor`: Minimum forecast value (default -20)
- `forecast_scalar`: Scaling factor for each strategy

#### 2. Forecast Combination & Diversification

**Purpose**: Combine multiple strategies with proper diversification

**Implementation**:
```python
def get_combined_forecast(self, instrument_code):
    raw_multiplied_combined_forecast = self.get_raw_combined_forecast_before_mapping(instrument_code)
    
    mapping_and_capping_function, mapping_and_capping_kwargs = self._get_forecast_mapping_function(instrument_code)
    
    combined_forecast = mapping_and_capping_function(
        raw_multiplied_combined_forecast, **mapping_and_capping_kwargs
    )
    
    return combined_forecast
```

**Key Components**:
- **Forecast Weights**: Dynamic or fixed weights for each strategy
- **Diversification Multiplier**: Accounts for correlation between strategies
- **Cost-Based Filtering**: Removes expensive strategies based on turnover costs

#### 3. Position Sizing Risk Controls

**Purpose**: Convert forecasts to position sizes with proper risk scaling

**Core Formula**:
```python
def get_subsystem_position(self, instrument_code):
    avg_abs_forecast = self.avg_abs_forecast()
    vol_scalar = self.get_average_position_at_subsystem_level(instrument_code)
    forecast = self.get_combined_forecast(instrument_code)
    
    vol_scalar = vol_scalar.reindex(forecast.index, method="ffill")
    
    subsystem_position_raw = vol_scalar * forecast / avg_abs_forecast
    subsystem_position = self._apply_long_only_constraint_to_position(
        position=subsystem_position_raw, instrument_code=instrument_code
    )
    
    return subsystem_position
```

**Risk Components**:
- **Volatility Targeting**: Positions sized to achieve target volatility
- **Capital Scaling**: Positions scaled by available capital
- **Long-Only Constraints**: Optional constraints for certain instruments

#### 4. Portfolio-Level Risk Overlay

**Purpose**: Portfolio-wide risk management across all positions

**Implementation**:
```python
def get_risk_multiplier(risk_overlay_config, normal_risk, shocked_vol_risk, sum_abs_risk, leverage, percentage_vol_target):
    # Normal risk limit
    risk_limit_for_normal_risk = risk_overlay_config["max_risk_fraction_normal_risk"] * percentage_vol_target / 100.0
    risk_multiplier_for_normal_risk = multiplier_given_series_and_limit(normal_risk, risk_limit_for_normal_risk)
    
    # Shocked volatility risk limit
    risk_limit_for_shocked_risk = risk_overlay_config["max_risk_fraction_stdev_risk"] * percentage_vol_target / 100.0
    risk_multiplier_for_shocked_stdev = multiplier_given_series_and_limit(shocked_vol_risk, risk_limit_for_shocked_risk)
    
    # Sum absolute risk limit
    risk_limit_for_sum_abs_risk = risk_overlay_config["max_risk_limit_sum_abs_risk"] * percentage_vol_target / 100.0
    risk_multiplier_for_sum_abs_risk = multiplier_given_series_and_limit(sum_abs_risk, risk_limit_for_sum_abs_risk)
    
    # Leverage limit
    risk_limit_for_leverage = risk_overlay_config["max_risk_leverage"]
    risk_multiplier_for_leverage = multiplier_given_series_and_limit(leverage, risk_limit_for_leverage)
    
    # Take the most conservative (minimum) multiplier
    all_mult = pd.concat([risk_multiplier_for_shocked_stdev, risk_multiplier_for_normal_risk, 
                         risk_multiplier_for_sum_abs_risk, risk_multiplier_for_leverage], axis=1)
    joint_mult = all_mult.min(axis=1)
    
    return joint_mult
```

**Risk Components**:
- **Normal Risk**: Expected portfolio risk based on current positions
- **Shocked Volatility**: Risk under stressed volatility conditions
- **Sum Absolute Risk**: Sum of absolute position risks
- **Leverage Control**: Maximum leverage limits

#### 5. Buffer Management

**Purpose**: Prevent excessive trading due to small position changes

**Implementation**:
```python
def calculate_buffers(instrument_code, position, log, config, idm, instr_weights, vol_scalar):
    # Buffer calculation based on position size and volatility
    buffer_method = config.get_element_or_default("buffer_method", "fixed")
    
    if buffer_method == "fixed":
        buffer = config.get_element_or_default("buffer_size", 0.1)
    elif buffer_method == "volatility":
        buffer = vol_scalar * config.get_element_or_default("buffer_vol_multiplier", 0.1)
    else:
        buffer = 0.0
    
    return buffer
```

---

## Position Sizing & Portfolio Management

### Position Sizing Framework

The position sizing system converts forecasts into actual position sizes while managing risk at multiple levels.

#### 1. Subsystem Position Calculation

**Core Logic**: Convert combined forecasts to position sizes
```python
def get_subsystem_position(self, instrument_code):
    avg_abs_forecast = self.avg_abs_forecast()  # Target forecast magnitude
    vol_scalar = self.get_average_position_at_subsystem_level(instrument_code)
    forecast = self.get_combined_forecast(instrument_code)
    
    vol_scalar = vol_scalar.reindex(forecast.index, method="ffill")
    
    subsystem_position_raw = vol_scalar * forecast / avg_abs_forecast
    subsystem_position = self._apply_long_only_constraint_to_position(
        position=subsystem_position_raw, instrument_code=instrument_code
    )
    
    return subsystem_position
```

#### 2. Volatility Scalar Calculation

**Purpose**: Size positions to achieve target volatility

**Implementation**:
```python
def get_average_position_at_subsystem_level(self, instrument_code):
    instr_value_vol = self.get_instrument_value_vol(instrument_code)
    cash_vol_target = self.get_daily_cash_vol_target()
    
    vol_scalar = cash_vol_target / instr_value_vol
    return vol_scalar
```

**Key Components**:
- **Instrument Value Volatility**: Volatility of instrument in base currency
- **Cash Volatility Target**: Target daily volatility in cash terms
- **FX Conversion**: Proper currency conversion for multi-currency portfolios

#### 3. Portfolio-Level Position Management

**Purpose**: Apply portfolio-level risk management and diversification

**Implementation**:
```python
def get_notional_position(self, instrument_code):
    notional_position_without_risk_scalar = self.get_notional_position_before_risk_scaling(instrument_code)
    
    try:
        risk_scalar = self.get_risk_scalar()
    except missingData:
        notional_position = notional_position_without_risk_scalar
    else:
        risk_scalar_reindex = risk_scalar.reindex(notional_position_without_risk_scalar.index)
        notional_position = notional_position_without_risk_scalar * risk_scalar_reindex.ffill()
    
    return notional_position
```

#### 4. Instrument Weight Management

**Purpose**: Allocate capital across instruments

**Fixed Weights**:
```python
def get_raw_fixed_instrument_weights(self, instrument_code):
    fixed_weights = self._get_fixed_forecast_weights_as_dict(instrument_code)
    rule_variation_list = sorted(fixed_weights.keys())
    
    forecasts = self.get_all_forecasts(instrument_code, rule_variation_list)
    forecasts_time_index = forecasts.index
    
    forecast_weights = from_dict_of_values_to_df(
        fixed_weights, forecasts_time_index, columns=forecast_columns_to_align
    )
    
    return forecast_weights
```

**Estimated Weights**:
```python
def get_raw_estimated_instrument_weights(self, instrument_code):
    optimiser = self.calculation_of_raw_instrument_weights()
    instrument_weights = optimiser.weights()
    
    instrument_weights_with_zeros = self._add_zero_weights_to_instrument_weights_df(instrument_weights)
    
    return instrument_weights_with_zeros
```

#### 5. Diversification Multiplier

**Purpose**: Account for correlation between instruments

**Fixed IDM**:
```python
def get_fixed_instrument_diversification_multiplier(self):
    div_mult = self.config.instrument_div_multiplier
    weight_ts = self.get_instrument_weights().index
    ts_idm = from_scalar_values_to_ts(div_mult, weight_ts)
    return ts_idm
```

**Estimated IDM**:
```python
def get_estimated_instrument_diversification_multiplier(self):
    div_mult_params = copy(self.config.instrument_div_mult_estimate)
    idm_func = resolve_function(div_mult_params.pop("func"))
    
    correlation_list = self.get_instrument_correlation_matrix()
    weight_df = self.get_instrument_weights()
    
    ts_idm = idm_func(correlation_list, weight_df, **div_mult_params)
    return ts_idm
```

---

## Execution System

### Order Management Architecture

The execution system handles the conversion of position targets into actual trades through a sophisticated order management system.

#### 1. Order Hierarchy

**Order Types**:
- **Instrument Orders**: High-level position changes
- **Contract Orders**: Specific contract-level orders
- **Broker Orders**: Actual exchange orders

**Order Stack Structure**:
```
Instrument Order Stack
    ↓ (spawns children)
Contract Order Stack
    ↓ (spawns children)
Broker Order Stack
    ↓ (executes)
Market Execution
```

#### 2. Order Object Structure

**Core Order Class**:
```python
class Order(object):
    def __init__(self, tradeable_object, trade, fill=None, filled_price=None, 
                 fill_datetime=None, locked=False, order_id=no_order_id, 
                 parent=no_parent, children=no_children, active=True, 
                 order_type=orderType("market"), **order_info):
        self._tradeable_object = tradeable_object
        self._trade = resolved_trade
        self._fill = resolved_fill
        self._filled_price = filled_price
        self._fill_datetime = fill_datetime
        self._locked = locked
        self._order_id = order_id
        self._parent = parent
        self._children = children
        self._active = active
        self._order_type = order_type
        self._order_info = order_info
```

**Key Order Properties**:
- **Tradeable Object**: What instrument/contract to trade
- **Trade Quantity**: Desired trade size
- **Fill Information**: Actual fills received
- **Order Relationships**: Parent-child relationships in order hierarchy
- **Order State**: Active/inactive, locked/unlocked status

#### 3. Order Stack Management

**Stack Operations**:
```python
class orderStackData(object):
    def put_order_on_stack(self, new_order):
        order_id = self._put_order_on_stack_and_get_order_id(new_order)
        return order_id
    
    def get_order_with_id_from_stack(self, order_id):
        # Retrieve order by ID
        pass
    
    def change_fill_quantity_for_order(self, order_id, fill_qty, filled_price=None, fill_datetime=None):
        # Update order with fill information
        pass
    
    def deactivate_order(self, order_id):
        # Mark order as completed/cancelled
        pass
```

**Order Lifecycle**:
1. **Creation**: Order created with target quantity
2. **Submission**: Order placed on appropriate stack
3. **Execution**: Order filled (partially or completely)
4. **Completion**: Order marked as inactive
5. **Cleanup**: Order removed from stack

#### 4. Order Processing Pipeline

**Stack Handler Operations**:
```python
class stackHandler(stackHandlerForSpawning, stackHandlerForRolls, 
                   stackHandlerCreateBrokerOrders, stackHandlerCancelAndModify, 
                   stackHandlerChecks, stackHandlerAdditionalSampling):
    
    def safe_stack_removal(self):
        # Cancel any partially or unfilled broker orders
        self.cancel_and_confirm_all_broker_orders(log_critical_on_timeout=True)
        
        # Process fills
        self.process_fills_stack()
        
        # Handle completions
        self.handle_completed_orders(allow_partial_completions=True, allow_zero_completions=True)
        
        # Remove deactivated orders
        self.remove_all_deactivated_orders_from_stack()
```

**Key Processing Steps**:
1. **Order Spawning**: Create child orders from parent orders
2. **Roll Management**: Handle contract rollovers
3. **Broker Order Creation**: Convert contract orders to broker orders
4. **Fill Processing**: Update orders with execution information
5. **Order Completion**: Mark completed orders as inactive
6. **Stack Cleanup**: Remove completed orders from stacks

#### 5. Execution Algorithms

**Market Orders**:
```python
class algo_market(algo):
    def execute_order(self, broker_order):
        # Execute market order immediately
        pass
```

**Limit Orders**:
```python
class algo_limit_orders(algo):
    def execute_order(self, broker_order):
        # Place limit order and manage execution
        pass
```

**Adaptive Orders**:
```python
class algo_adaptive(algo):
    def execute_order(self, broker_order):
        # Adaptive execution based on market conditions
        pass
```

---

## Configuration & Customization

### Configuration Architecture

The system is highly configurable through YAML configuration files, allowing for easy customization without code changes.

#### 1. Trading Rules Configuration

**Example Configuration**:
```yaml
trading_rules:
  ewmac8:
    func: systems.provided.rules.ewmac.ewmac_forecast_with_defaults
    other_args:
      Lfast: 8
      Lslow: 32
    forecast_scalar: 5.3
  
  ewmac16:
    func: systems.provided.rules.ewmac.ewmac_forecast_with_defaults
    other_args:
      Lfast: 16
      Lslow: 64
    forecast_scalar: 5.3
  
  carry:
    func: systems.provided.rules.carry.carry
    other_args:
      smooth_days: 90
    forecast_scalar: 10.6
```

#### 2. Forecast Combination Configuration

**Fixed Weights**:
```yaml
forecast_weights:
  EDOLLAR:
    ewmac8: 0.5
    ewmac16: 0.5
  US10:
    ewmac8: 0.3
    ewmac16: 0.7
```

**Auto-Grouping**:
```yaml
forecast_weights:
  auto_weight_from_grouping:
    parameters:
      use_approx_DM: True
      apply_forecast_post_ceiling_cost_SR_before_weighting: True
    groups:
      trendy:
        weight: 0.7
        accel:
          weight: 0.3
```

#### 3. Risk Management Configuration

**Risk Overlay**:
```yaml
risk_overlay:
  max_risk_fraction_normal_risk: 1.0
  max_risk_fraction_stdev_risk: 0.5
  max_risk_limit_sum_abs_risk: 0.3
  max_risk_leverage: 2.0
```

**Volatility Calculation**:
```yaml
volatility_calculation:
  func: sysquant.estimators.vol.robust_vol_calc
  days: 35
  min_periods: 10
  vol_abs_min: 0.0000001
  vol_abs_max: 1.0
  vol_floor: True
  floor_min_quant: 0.05
  floor_min_periods: 32
  floor_days: 500
  name_returns_attr_in_rawdata: daily_returns
  multiplier_to_get_daily_vol: 1.0
```

#### 4. Position Sizing Configuration

**Basic Parameters**:
```yaml
percentage_vol_target: 16.0
notional_trading_capital: 1000000
base_currency: USD
average_absolute_forecast: 10.0
```

**Instrument Weights**:
```yaml
instrument_weights:
  EDOLLAR: 0.1
  US10: 0.9
```

**Diversification Multiplier**:
```yaml
instrument_div_multiplier: 1.2
```

#### 5. System Defaults

**Default Configuration Values**:
```python
DEFAULT_CONFIG = {
    "forecast_cap": 20.0,
    "forecast_floor": -20.0,
    "forecast_scalar": 1.0,
    "percentage_vol_target": 16.0,
    "notional_trading_capital": 1000000,
    "base_currency": "USD",
    "average_absolute_forecast": 10.0,
    "instrument_div_multiplier": 1.0,
    "forecast_div_multiplier": 1.0,
    "buffer_method": "fixed",
    "buffer_size": 0.1,
    "forecast_weight_ewma_span": 90,
    "instrument_weight_ewma_span": 90,
}
```

---

## Implementation for Crypto

### Crypto-Specific Adaptations

#### 1. Data Source Modifications

**Crypto Data Handler**:
```python
class CryptoDataHandler(baseData):
    def __init__(self, exchange_api, symbols):
        self.exchange_api = exchange_api
        self.symbols = symbols
        super().__init__()
    
    def get_daily_prices(self, symbol):
        # Fetch daily OHLCV data from exchange
        ohlcv = self.exchange_api.fetch_ohlcv(symbol, '1d')
        prices = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        prices['timestamp'] = pd.to_datetime(prices['timestamp'], unit='ms')
        prices.set_index('timestamp', inplace=True)
        return prices['close']
    
    def get_hourly_prices(self, symbol):
        # Fetch hourly data for intraday strategies
        ohlcv = self.exchange_api.fetch_ohlcv(symbol, '1h')
        prices = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        prices['timestamp'] = pd.to_datetime(prices['timestamp'], unit='ms')
        prices.set_index('timestamp', inplace=True)
        return prices['close']
```

#### 2. Crypto-Specific Trading Rules

**Crypto EWMAC with 24/7 Markets**:
```python
def crypto_ewmac(price, vol, Lfast, Lslow, timezone='UTC'):
    # Crypto markets trade 24/7, so we use continuous time series
    price_utc = price.tz_convert(timezone)
    
    fast_ewma = price_utc.ewm(span=Lfast).mean()
    slow_ewma = price_utc.ewm(span=Lslow).mean()
    
    signal = (fast_ewma - slow_ewma) / vol.ffill()
    return signal
```

**Crypto Breakout with High Volatility**:
```python
def crypto_breakout(price, lookback=10, volatility_adjustment=True):
    roll_max = price.rolling(lookback).max()
    roll_min = price.rolling(lookback).min()
    roll_mean = price.rolling(lookback).mean()
    
    signal = 40.0 * ((price - roll_mean) / (roll_max - roll_min))
    
    if volatility_adjustment:
        # Adjust for crypto's higher volatility
        vol_ratio = price.rolling(250).std() / price.rolling(250).mean()
        signal = signal / (1 + vol_ratio)
    
    return signal
```

#### 3. Crypto Risk Management

**Crypto-Specific Risk Overlay**:
```python
def crypto_risk_overlay(positions, crypto_config):
    # Higher volatility limits for crypto
    max_risk_fraction_normal_risk = crypto_config.get('max_risk_fraction_normal_risk', 0.8)
    max_risk_fraction_stdev_risk = crypto_config.get('max_risk_fraction_stdev_risk', 0.4)
    max_risk_limit_sum_abs_risk = crypto_config.get('max_risk_limit_sum_abs_risk', 0.25)
    max_risk_leverage = crypto_config.get('max_risk_leverage', 1.5)
    
    # Apply crypto-specific risk limits
    risk_multiplier = get_risk_multiplier(
        risk_overlay_config=crypto_config,
        normal_risk=positions.portfolio_risk,
        shocked_vol_risk=positions.shocked_vol_risk,
        sum_abs_risk=positions.sum_abs_risk,
        leverage=positions.leverage,
        percentage_vol_target=crypto_config['percentage_vol_target']
    )
    
    return risk_multiplier
```

#### 4. Crypto Execution System

**Crypto Order Execution**:
```python
class CryptoOrderExecutor:
    def __init__(self, exchange_api):
        self.exchange_api = exchange_api
    
    def execute_market_order(self, symbol, side, amount):
        try:
            order = self.exchange_api.create_market_order(symbol, side, amount)
            return order
        except Exception as e:
            self.log.error(f"Failed to execute market order: {e}")
            return None
    
    def execute_limit_order(self, symbol, side, amount, price):
        try:
            order = self.exchange_api.create_limit_order(symbol, side, amount, price)
            return order
        except Exception as e:
            self.log.error(f"Failed to execute limit order: {e}")
            return None
```

#### 5. Crypto Configuration Example

**Crypto System Configuration**:
```yaml
# Crypto-specific configuration
crypto_config:
  exchange: "binance"
  base_currency: "USDT"
  percentage_vol_target: 20.0  # Higher vol target for crypto
  notional_trading_capital: 10000
  
  # Crypto-specific risk limits
  risk_overlay:
    max_risk_fraction_normal_risk: 0.8
    max_risk_fraction_stdev_risk: 0.4
    max_risk_limit_sum_abs_risk: 0.25
    max_risk_leverage: 1.5
  
  # Crypto trading rules
  trading_rules:
    crypto_ewmac_fast:
      func: crypto_strategies.crypto_ewmac
      other_args:
        Lfast: 4
        Lslow: 16
      forecast_scalar: 3.0
    
    crypto_breakout:
      func: crypto_strategies.crypto_breakout
      other_args:
        lookback: 8
        volatility_adjustment: true
      forecast_scalar: 2.5
  
  # Crypto instruments
  instruments:
    BTCUSDT: 0.4
    ETHUSDT: 0.3
    ADAUSDT: 0.2
    SOLUSDT: 0.1
```

#### 6. Crypto Implementation Checklist

**Data Requirements**:
- [ ] Real-time price feeds from crypto exchanges
- [ ] Historical data for backtesting
- [ ] Volume data for liquidity analysis
- [ ] Funding rate data for carry strategies

**Strategy Adaptations**:
- [ ] Adjust volatility calculations for crypto's higher volatility
- [ ] Modify time horizons for 24/7 markets
- [ ] Implement crypto-specific carry strategies using funding rates
- [ ] Add momentum strategies optimized for crypto market cycles

**Risk Management**:
- [ ] Implement higher volatility limits
- [ ] Add exchange-specific risk controls
- [ ] Implement position limits per exchange
- [ ] Add liquidity-based position sizing

**Execution Considerations**:
- [ ] Handle exchange API rate limits
- [ ] Implement proper error handling for network issues
- [ ] Add slippage estimation for large orders
- [ ] Implement exchange-specific order types

**Monitoring & Alerts**:
- [ ] Real-time position monitoring
- [ ] Exchange connectivity monitoring
- [ ] Risk limit breach alerts
- [ ] Performance tracking and reporting

---

## Conclusion

PySystemTrade provides a comprehensive, production-ready framework for systematic trading that can be adapted for crypto markets. The modular architecture allows for easy customization while maintaining robust risk management and execution capabilities.

Key advantages for crypto implementation:
1. **Proven Risk Management**: Multi-layer risk controls adapted for crypto volatility
2. **Flexible Strategy Framework**: Easy to implement crypto-specific strategies
3. **Robust Execution System**: Handles complex order management and execution
4. **Comprehensive Configuration**: YAML-based configuration for easy customization
5. **Production Ready**: Built-in monitoring, logging, and error handling

The system's architecture provides a solid foundation for building sophisticated crypto trading strategies while maintaining the discipline and risk management principles essential for successful systematic trading.
