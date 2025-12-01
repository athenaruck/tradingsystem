from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# 1) Load hourly BTCUSDT klines and resample to daily
def load_btc_daily(path: str) -> pd.DataFrame:
    """
    Load Binance 1h kline data and resample to daily OHLCV.
    """
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    # Resample to daily OHLCV
    daily = df.resample("1D").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )

    daily = daily.dropna(subset=["close"])

    return daily


# 2) EWMAC forecast (single rule)
def ewmac_forecast(
    price: pd.Series,
    Lfast: int = 16,
    Lslow: int = 64,
    vol_lookback: int = 35,
) -> pd.Series:
    """
    Simplified EWMAC:
    - fast and slow EWMA on price
    - divide their difference by a rolling volatility of price changes
    """
    fast = price.ewm(span=Lfast, min_periods=1).mean()
    slow = price.ewm(span=Lslow, min_periods=1).mean()
    raw = fast - slow  # in price units

    # Volatility of daily price changes (also in price units)
    price_diff = price.diff()
    vol = price_diff.rolling(vol_lookback).std()

    forecast = raw / vol
    return forecast


def atr_breakout_forecast(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    atr_lookback: int = 20,
    k: float = 1.0,
) -> pd.Series:
    """
    ATR volatility breakout forecast.

    Steps:
    - Compute ATR over `atr_lookback`
    - Raw signal:
        +1 if close > prev_close + k * ATR
        -1 if close < prev_close - k * ATR
         0 otherwise
    - Smooth with an EWMA to get a continuous forecast in [-1, 1].
    """
    prev_close = close.shift(1)

    # True Range
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR as simple moving average
    atr = tr.rolling(atr_lookback).mean()

    # Breakout conditions
    up_break = close > (prev_close + k * atr)
    down_break = close < (prev_close - k * atr)

    raw = up_break.astype(int) - down_break.astype(int)  # +1, 0, -1

    # Smooth the signal a bit so it's not too jumpy
    smooth = raw.ewm(span=atr_lookback, min_periods=1).mean()
    smooth = smooth.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return smooth


def scale_forecast_to_target_abs(
    f_raw: pd.Series,
    target_abs: float = 10.0,
) -> pd.Series:
    """
    Scale a forecast so its mean absolute value matches target_abs.
    Falls back to zeros when scaling is undefined.
    """
    mean_abs = f_raw.abs().mean()
    if mean_abs == 0 or not np.isfinite(mean_abs):
        return f_raw * 0.0

    scalar = target_abs / mean_abs
    return f_raw * scalar


# 3) Simple performance stats helper
def performance_stats(strategy_ret: pd.Series, freq: int = 365) -> dict:
    """
    Basic performance metrics for a daily strategy on 24/7 crypto.
    freq=365 makes more sense than 252 here.
    """
    strategy_ret = strategy_ret.dropna()
    if len(strategy_ret) == 0:
        return {
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }

    total_ret = (1.0 + strategy_ret).prod()
    ann_return = total_ret ** (freq / len(strategy_ret)) - 1.0

    ann_vol = strategy_ret.std() * np.sqrt(freq)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Max drawdown on cumulative equity
    equity = (1.0 + strategy_ret).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_dd = drawdown.min()

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


# 4) Optimise forecast weights from per-rule P&Ls
def optimise_forecast_weights(
    rule_returns: pd.DataFrame,
    freq: int = 365,
    shrink_mu: float = 0.9,
    shrink_corr: float = 0.5,
) -> pd.Series:
    """
    rule_returns: TxK DataFrame of per-rule strategy returns (daily).
    Returns: K-length Series of weights (sum of abs(weights) = 1).
    """
    # Drop rows where any rule is NaN to keep alignment clean
    rr = rule_returns.dropna(how="any")
    if rr.shape[0] < 2 or rr.shape[1] == 0:
        # Fallback: equal weights
        equal_w = np.ones(rr.shape[1]) / rr.shape[1]
        return pd.Series(equal_w, index=rr.columns)

    # Daily mean & covariance
    mu_daily = rr.mean()
    cov_daily = rr.cov()

    # Annualise
    mu_ann = mu_daily * freq
    cov_ann = cov_daily * freq

    # Shrink expected returns towards zero (Sharpe shrink)
    mu_shrunk = (1.0 - shrink_mu) * mu_ann  # shrink_mu=0.9 keeps 10% of the mean

    # Handle degenerate covariances
    # Compute correlation matrix + stdevs
    std = np.sqrt(np.diag(cov_ann.values))
    std[std == 0] = 1e-8  # avoid division by zero

    corr = cov_ann.values / np.outer(std, std)

    # Shrink correlation matrix towards identity
    K = corr.shape[0]
    I = np.eye(K)
    corr_shrunk = (1.0 - shrink_corr) * corr + shrink_corr * I

    # Rebuild shrunk covariance
    D = np.diag(std)
    cov_shrunk = D @ corr_shrunk @ D

    # Compute raw Markowitz weights: w ∝ Σ^{-1} μ
    try:
        cov_inv = np.linalg.pinv(cov_shrunk)
        w_raw = cov_inv @ mu_shrunk.values
    except Exception:
        # Fallback equal weights
        w_raw = np.ones(K)

    # Normalise by sum(abs(weights)) to keep overall "risk budget" at 1
    sum_abs = np.sum(np.abs(w_raw))
    if sum_abs <= 0 or not np.isfinite(sum_abs):
        w = np.ones(K) / K
    else:
        w = w_raw / sum_abs

    return pd.Series(w, index=rr.columns)


def apply_position_buffer(
    target_pos: pd.Series,
    buffer_width: float = 0.10,
) -> pd.Series:
    """
    Apply a simple Carver-style buffer to target positions.

    - target_pos: unbuffered desired position (e.g. in [-2, 2])
    - buffer_width: minimum absolute change required to adjust the position

    Logic:
    - Start from 0 position
    - For each date t:
        If |target_t - current_buffered| < buffer_width -> keep current_buffered
        Else -> jump to target_t
    """
    buffered = []
    current = 0.0

    for x in target_pos.values:
        if np.isnan(x):
            buffered.append(current)
            continue

        if abs(x - current) < buffer_width:
            # stay where we are
            buffered.append(current)
        else:
            # move fully to new target
            current = x
            buffered.append(current)

    return pd.Series(buffered, index=target_pos.index, name="buffered_position")


# 5) Multi-speed EWMAC backtest with forecast-weight optimisation
def run_multi_ewmac_backtest_with_optimised_weights(
    daily: pd.DataFrame,
    ewmac_params: Optional[List[Tuple[int, int]]] = None,
    atr_lookbacks: Optional[List[int]] = None,
    vol_lookback: int = 35,
    forecast_cap: float = 20.0,
    freq: int = 365,
    min_history: int = 250,
) -> tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    """
    Multi-speed EWMAC backtest with *expanding* forecast scalars and weights.
    - ewmac_params: list of (Lfast, Lslow)
    - raw forecasts computed for all dates
    - forecast scalars (target |f|=10) estimated with expanding window using past data only
    - per-rule P&Ls used in an expanding window to optimise forecast weights over time
    - combined forecast built using time-varying weights
    - volatility targeting applied at instrument level

    Returns:
        backtest_df, last_weights_series, last_scalings_dict
    """
    if ewmac_params is None:
        ewmac_params = [(8, 32), (16, 64), (32, 128)]

    if atr_lookbacks is None:
        atr_lookbacks = [20, 50]  # you can tweak later

    price = daily["close"]
    ret = price.pct_change().fillna(0.0)
    high = daily["high"]
    low = daily["low"]

    # --- 1) Build RAW forecasts for each rule (vectorised) ---
    raw_forecasts = {}

    # EWMAC rules
    for (Lfast, Lslow) in ewmac_params:
        name = f"ewmac_{Lfast}_{Lslow}"
        f_raw = ewmac_forecast(price, Lfast=Lfast, Lslow=Lslow, vol_lookback=vol_lookback)
        f_raw = f_raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw_forecasts[name] = f_raw

    # ATR volatility breakout rules
    for L in atr_lookbacks:
        name = f"atrbreak_{L}"
        f_raw = atr_breakout_forecast(price, high, low, atr_lookback=L, k=1.0)
        f_raw = f_raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw_forecasts[name] = f_raw

    raw_f_df = pd.DataFrame(raw_forecasts)

    # --- 2) Expanding forecast scalars: target mean |f| = 10, using PAST data ONLY ---
    # expanding mean of |raw forecast| for each rule
    abs_exp_mean = raw_f_df.abs().expanding(min_periods=min_history).mean()
    scalar_df = 10.0 / abs_exp_mean

    # scaled forecasts: raw * scalar_t
    f_scaled_df = raw_f_df * scalar_df

    # Before we have enough history, set forecasts to 0 (no trading)
    f_scaled_df = f_scaled_df.where(np.isfinite(f_scaled_df), 0.0)

    if len(f_scaled_df) >= min_history:
        f_scaled_df.iloc[: min_history - 1, :] = 0.0

    # For reporting: last scalar per rule
    scalings: Dict[str, float] = {}
    for col in raw_f_df.columns:
        if scalar_df[col].notna().any():
            last_scalar = scalar_df[col].dropna().iloc[-1]
            scalings[col] = float(last_scalar) if np.isfinite(last_scalar) else np.nan
        else:
            scalings[col] = np.nan

    # --- 3) Per-rule positions and returns (for forecast weight optimisation) ---
    # Use scaled forecasts to define per-rule positions
    pos_df = f_scaled_df / forecast_cap
    rule_returns = pos_df.shift(1).multiply(ret, axis=0)

    # --- 4) Expanding forecast-weight optimisation ---
    index = raw_f_df.index
    rule_cols = list(raw_f_df.columns)
    K = len(rule_cols)
    weights_list: List[pd.Series] = []
    last_valid_w: Optional[pd.Series] = None

    for i, dt in enumerate(index):
        # Use rule returns up to *but not including* current index (past only)
        sub_rr = rule_returns.iloc[:i]

        if sub_rr.shape[0] < min_history:
            # Not enough data yet: equal weights until we have history
            if last_valid_w is None:
                w = pd.Series(np.ones(K) / K, index=rule_cols)
            else:
                w = last_valid_w
        else:
            w = optimise_forecast_weights(sub_rr, freq=freq)
            last_valid_w = w

        weights_list.append(w)

    weights_df = pd.DataFrame(weights_list, index=index)
    weights_df = weights_df.ffill().fillna(1.0 / K)

    # --- 5) Combined forecast using time-varying weights ---
    combined_f = (f_scaled_df * weights_df).sum(axis=1)

    # --- 6) Volatility targeting on the combined forecast ---
    inst_vol_daily = ret.rolling(vol_lookback).std()
    inst_vol_ann = inst_vol_daily * np.sqrt(freq)

    target_vol = 0.15  # 15% annual target
    risk_scalar = target_vol / inst_vol_ann
    risk_scalar = risk_scalar.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Unbuffered target position: forecast meaning (~10 = strong) × risk scaler
    target_position = (combined_f / 10.0) * risk_scalar
    target_position = target_position.clip(-2.0, 2.0)

    # --- 7) Apply position buffering ---
    buffered_position = apply_position_buffer(target_position, buffer_width=0.25)

    # --- 8) Turnover, costs, gross & net returns, equity ---
    # Gross strategy returns (before costs)
    strategy_ret_gross = buffered_position.shift(1).fillna(0.0) * ret

    # Turnover: absolute change in position day to day
    turnover = buffered_position.diff().abs().fillna(0.0)

    # --- A) Taker fees (per change in position) ---
    # 0.05% to open + 0.05% to close ≈ 0.10% per round-trip
    taker_fee_rate = 0.001  # 0.10% per unit of turnover
    taker_cost = taker_fee_rate * turnover

    # --- B) Slippage cost (very small, BTC is liquid) ---
    # Assume 0.01% slippage per unit of turnover
    slippage_rate = 0.0001  # 0.01%
    slippage_cost = slippage_rate * turnover

    # --- C) Funding cost ---
    # Baseline interest component: ~0.03% per day = 0.0003
    # (≈ 0.01% every 8 hours × 3) on Binance/Bybit
    funding_rate_daily = 0.0003

    # Pay funding when long, receive when short (signed position)
    funding_cost = buffered_position.shift(1).fillna(0.0) * funding_rate_daily

    # Total cost per day (note: funding_cost will be negative when short)
    cost = taker_cost + slippage_cost + funding_cost

    # Net returns after all costs
    strategy_ret_net = strategy_ret_gross - cost

    # Equity curves
    equity_gross = (1.0 + strategy_ret_gross).cumprod()
    equity_net = (1.0 + strategy_ret_net).cumprod()

    out = pd.concat(
        [
            price.rename("price"),
            ret.rename("return"),
            f_scaled_df,  # scaled rule forecasts
            combined_f.rename("combined_forecast"),
            target_position.rename("target_position"),
            buffered_position.rename("position"),
            turnover.rename("turnover"),
            cost.rename("cost"),
            strategy_ret_gross.rename("strategy_return_gross"),
            strategy_ret_net.rename("strategy_return_net"),
            equity_gross.rename("equity_gross"),
            equity_net.rename("equity_net"),
        ],
        axis=1,
    )

    # Return the LAST set of weights as a summary
    last_weights = weights_df.iloc[-1]
    return out, last_weights, scalings


def evaluate_single_ewmac_rules(
    daily: pd.DataFrame,
    ewmac_params: List[Tuple[int, int]],
    vol_lookback: int = 35,
    forecast_cap: float = 20.0,
    target_abs: float = 10.0,
) -> pd.DataFrame:
    """
    Evaluate each EWMAC rule individually using scaled forecasts without vol targeting.
    """
    price = daily["close"]
    ret = price.pct_change().fillna(0.0)

    rows = []

    for (Lfast, Lslow) in ewmac_params:
        name = f"ewmac_{Lfast}_{Lslow}"

        f_raw = ewmac_forecast(price, Lfast=Lfast, Lslow=Lslow, vol_lookback=vol_lookback)
        f_raw = f_raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        f_scaled = scale_forecast_to_target_abs(f_raw, target_abs=target_abs)
        f_scaled = f_scaled.clip(-forecast_cap, forecast_cap)

        position = f_scaled / target_abs
        strat_ret = position.shift(1).fillna(0.0) * ret
        stats = performance_stats(strat_ret, freq=365)

        rows.append(
            {
                "rule": name,
                "Lfast": Lfast,
                "Lslow": Lslow,
                **stats,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(
            columns=[
                "rule",
                "Lfast",
                "Lslow",
                "ann_return",
                "ann_vol",
                "sharpe",
                "max_drawdown",
            ]
        ).set_index("rule")
    return result.set_index("rule")


if __name__ == "__main__":
    csv_path = "btcusdt_1h_latest.csv"

    daily = load_btc_daily(csv_path)

    # Expanded family of trend speeds for BTC (including crypto-style EMAs)
    ewmac_speeds = [
        (4, 16),
        (5, 20),
        (7, 21),
        (8, 32),
        (10, 30),
        (16, 64),
        (32, 128),
        (64, 256),
    ]

    bt, w, scalings = run_multi_ewmac_backtest_with_optimised_weights(
        daily,
        ewmac_params=ewmac_speeds,
        vol_lookback=35,
        forecast_cap=20.0,
        freq=365,
    )

    # Performance stats: gross vs net of costs
    stats_gross = performance_stats(bt["strategy_return_gross"], freq=365)
    stats_net = performance_stats(bt["strategy_return_net"], freq=365)

    # Turnover & cost summaries
    total_turnover = bt["turnover"].sum()
    avg_daily_turnover = bt["turnover"].mean()
    total_cost = bt["cost"].sum()
    avg_daily_cost = bt["cost"].mean()

    print("Optimised forecast weights:")
    print(w)

    print("\nForecast scalars (target |forecast| = 10):")
    for k, v in scalings.items():
        print(f"{k}: scalar = {v:.3f}" if np.isfinite(v) else f"{k}: scalar = {v}")

    print("\nLast rows of equity (gross & net):")
    print(bt[["equity_gross", "equity_net"]].tail())

    print("\nPerformance stats (GROSS, before costs):")
    for k, v in stats_gross.items():
        print(f"{k}: {v:.4f}" if isinstance(v, (int, float, np.floating)) and not np.isnan(v) else f"{k}: {v}")

    print("\nPerformance stats (NET, after costs):")
    for k, v in stats_net.items():
        print(f"{k}: {v:.4f}" if isinstance(v, (int, float, np.floating)) and not np.isnan(v) else f"{k}: {v}")

    print("\nTurnover & cost summary:")
    print(f"Total turnover (abs position change): {total_turnover:.4f}")
    print(f"Average daily turnover: {avg_daily_turnover:.6f}")
    print(f"Total cost (fraction of equity): {total_cost:.4f}")
    print(f"Average daily cost: {avg_daily_cost:.6f}")

    single_rule_stats = evaluate_single_ewmac_rules(
        daily,
        ewmac_params=ewmac_speeds,
        vol_lookback=35,
        forecast_cap=20.0,
        target_abs=10.0,
    )
    print("\nPer-rule EWMAC stats (no vol targeting, scaled forecasts only):")
    print(single_rule_stats)

    # --- Plot cumulative net equity with Sharpe in the title ---
    sharpe_net = stats_net.get("sharpe", np.nan)

    # Figure 1: Net equity curve only
    plt.figure(figsize=(10, 5))
    bt["equity_net"].plot()
    plt.title(f"BTC Net Equity Curve (Sharpe={sharpe_net:.2f})")
    plt.xlabel("Date")
    plt.ylabel("Equity (net of costs)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Figure 2: Gross vs Net equity comparison
    plt.figure(figsize=(10, 5))
    bt[["equity_gross", "equity_net"]].plot()
    plt.title(f"BTC Equity (Gross vs Net, Sharpe_net={sharpe_net:.2f})")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
