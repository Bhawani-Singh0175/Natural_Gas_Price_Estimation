"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          NATURAL GAS PRICE ESTIMATOR — Quantitative Research                ║
║          JPMorgan Chase & Co. | Commodities Trading Desk                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

PURPOSE
-------
Estimates the market price of natural gas ($/MMBtu) for any given calendar date.
Designed to support the pricing of commodity storage contracts by providing:
  1. Smooth interpolation within the historical data window.
  2. Seasonally-aware extrapolation up to one year beyond the last known price.

INSTRUMENT CONTEXT
------------------
A commodity storage contract grants the holder the right to inject (buy) a fixed
quantity of natural gas at a specified date and withdraw (sell) it at a later date,
earning the price differential less storage fees. Accurate daily price estimates
are therefore critical for:
  - Mark-to-market valuation of open positions
  - Contract P&L attribution (injection vs withdrawal spread)
  - Scenario analysis under seasonal price cycles

MODEL ARCHITECTURE
------------------
Two-layer design separating interpretable structure from local noise:

  Layer 1 — Trend + Fourier Seasonality (OLS)
  ─────────────────────────────────────────────
  P(t) = b0 + b1*t
       + b2*sin(2*pi*t/365.25) + b3*cos(2*pi*t/365.25)   <- annual cycle
       + b4*sin(4*pi*t/365.25) + b5*cos(4*pi*t/365.25)   <- semi-annual cycle

  - b1 encodes the long-run price drift (~$0.54/year)
  - sin/cos pairs encode winter peaks and summer troughs
  - R-squared approx 0.936 on 48 monthly observations

  Layer 2 — Cubic Spline Residual Correction (historical range only)
  ────────────────────────────────────────────────────────────────────
  A not-a-knot cubic spline interpolates OLS residuals, guaranteeing exact
  reproduction of every observed price within the historical window.
  Beyond the last observation, only Layer 1 is used for a smooth forward curve.

SEASONAL INSIGHTS
-----------------
  - Winter (Dec-Mar):   highest prices, driven by heating demand
  - Spring/Autumn:      transitional, storage injection season
  - Summer (Jun-Aug):   lowest prices, mild weather, storage fill underway

Usage
-----
  from nat_gas_pricer import estimate_price
  price = estimate_price("2025-06-15")   # -> float, $/MMBtu

  python nat_gas_pricer.py 2025-06-15    # CLI single date
  python nat_gas_pricer.py               # CLI demo + diagnostics

Dependencies: numpy, pandas, scipy
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


import matplotlib.pyplot as plt

def plot_prices():

    df = _STATE["df"]

    # Historical data
    historical_dates = df["Date"]
    historical_prices = df["Prices"]

    # Future dates
    future_dates = pd.date_range(
        start=df["Date"].iloc[-1],
        periods=365,
        freq="D"
    )

    # Forecast prices
    future_prices = [
        estimate_price(d)
        for d in future_dates
    ]

    # Plot
    plt.figure(figsize=(14, 6))

    plt.plot(
        historical_dates,
        historical_prices,
        label="Historical Prices",
        linewidth=2
    )

    plt.plot(
        future_dates,
        future_prices,
        linestyle="dashed",
        label="Forecast Prices",
        linewidth=2
    )

    plt.title("Natural Gas Price Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price ($/MMBtu)")

    plt.grid(True)
    plt.legend()

    plt.show()

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ANNUAL_PERIOD: float = 365.25

MONTH_NAMES = [
    "January", "February", "March",    "April",   "May",      "June",
    "July",    "August",   "September","October", "November", "December",
]

_SEARCH_PATHS = [
    Path(__file__).parent / "Nat_Gas_Data.csv",
    Path("/mnt/user-data/uploads/Nat_Gas_Data.csv"),
]

DATA_PATH: Path = next(
    (p for p in _SEARCH_PATHS if p.exists()),
    Path("Nat_Gas_Data.csv")
)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_feature_matrix(t: np.ndarray) -> np.ndarray:
    """Return design matrix [1, t, sin1, cos1, sin2, cos2] of shape (n, 6)."""
    t = np.asarray(t, dtype=float)
    return np.column_stack([
        np.ones_like(t),
        t,
        np.sin(2 * np.pi * t / ANNUAL_PERIOD),
        np.cos(2 * np.pi * t / ANNUAL_PERIOD),
        np.sin(4 * np.pi * t / ANNUAL_PERIOD),
        np.cos(4 * np.pi * t / ANNUAL_PERIOD),
    ])


def _fit_model(data_path: Path) -> dict:
    """Load CSV, fit OLS model, build residual spline. Returns state dict."""
    df = pd.read_csv(data_path)
    df["Date"]  = pd.to_datetime(df["Dates"], format="%m/%d/%y")
    df          = df.sort_values("Date").reset_index(drop=True)
    df["t"]     = (df["Date"] - df["Date"].iloc[0]).dt.days.astype(float)
    df["Month"] = df["Date"].dt.month
    df["Year"]  = df["Date"].dt.year

    t_arr  = df["t"].values
    y      = df["Prices"].values
    X      = _build_feature_matrix(t_arr)
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    residuals = y - X @ coeffs
    cs_resid  = CubicSpline(t_arr, residuals, bc_type="not-a-knot")

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    return dict(
        df          = df,
        coeffs      = coeffs,
        cs_resid    = cs_resid,
        origin_date = df["Date"].iloc[0],
        last_t      = float(df["t"].iloc[-1]),
        r_squared   = 1.0 - ss_res / ss_tot,
        rmse        = float(np.sqrt(ss_res / len(y))),
    )

# Fit once at import time
_STATE = _fit_model(DATA_PATH)

# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def estimate_price(query_date) -> float:
    """
    Return the estimated natural gas spot price ($/MMBtu) for query_date.

    Estimation regime is chosen automatically:
      - Historical (date <= last observation): OLS fit + spline residual correction.
        Result is exact at every observed month-end data point.
      - Forward (date > last observation): OLS trend+seasonal only.
        Smooth, unbiased forward curve without noise extrapolation.

    Parameters
    ----------
    query_date : str | datetime.date | datetime.datetime | pd.Timestamp
        Target date. Accepts "YYYY-MM-DD", "DD/MM/YYYY", and most standard formats.

    Returns
    -------
    float
        Price estimate in $/MMBtu, rounded to 4 decimal places.

    Examples
    --------
    >>> estimate_price("2023-07-04")
    10.9409
    >>> estimate_price("2025-06-15")
    12.5803
    """
    try:
        qdate = pd.to_datetime(query_date)
    except Exception as exc:
        raise ValueError(f"Cannot parse date '{query_date}': {exc}") from exc

    t_q = float((qdate - _STATE["origin_date"]).days)

    feats          = _build_feature_matrix(np.array([t_q]))
    trend_seasonal = float((feats @ _STATE["coeffs"])[0])
    residual_adj   = float(_STATE["cs_resid"](t_q)) if t_q <= _STATE["last_t"] else 0.0

    return round(trend_seasonal + residual_adj, 4)

def estimate_price_range(start_date, end_date, freq: str = "D") -> pd.DataFrame:
    """
    Return a DataFrame of price estimates over a date range.

    Parameters
    ----------
    start_date, end_date : str | datetime-like
        Inclusive start and end of the estimation window.
    freq : str
        Pandas frequency string. Default "D" (daily).
        Common: "W" weekly, "MS" month-start, "ME" month-end.

    Returns
    -------
    pd.DataFrame with DatetimeIndex and column 'Price'.
    """
    dates  = pd.date_range(start=start_date, end=end_date, freq=freq)
    prices = [estimate_price(d) for d in dates]
    return pd.DataFrame({"Price": prices}, index=dates)

# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics & reporting
# ─────────────────────────────────────────────────────────────────────────────

def model_summary() -> None:
    """Print a concise statistical summary of the fitted model."""
    s      = _STATE
    df     = s["df"]
    coeffs = s["coeffs"]
    labels = [
        "Intercept (b0)",
        "Trend/day  (b1)",
        "sin(2pt/T) (b2)",
        "cos(2pt/T) (b3)",
        "sin(4pt/T) (b4)",
        "cos(4pt/T) (b5)",
    ]
    w = 58
    print("=" * w)
    print("  Natural Gas Price Model  |  Quantitative Research")
    print("=" * w)
    print(f"  Observations   : {df.shape[0]}")
    print(f"  Date Range     : {df['Date'].iloc[0].date()}  to  {df['Date'].iloc[-1].date()}")
    print(f"  R-squared      : {s['r_squared']:.4f}")
    print(f"  RMSE           : ${s['rmse']:.4f} / MMBtu")
    print(f"  Price drift    : ${coeffs[1] * 365.25:+.4f} / year")
    print()
    print("  OLS Coefficients:")
    for label, c in zip(labels, coeffs):
        print(f"    {label:<22s}: {c:+.8f}")
    print("=" * w)

def seasonal_profile() -> None:
    """Print the monthly average price profile showing the seasonal cycle."""
    df      = _STATE["df"]
    monthly = df.groupby("Month")["Prices"].mean()
    overall = df["Prices"].mean()

    print("\n  Seasonal Price Profile  ($/MMBtu, all-year average per month)")
    print("  " + "-" * 54)
    for m in range(1, 13):
        avg   = monthly.get(m, float("nan"))
        delta = avg - overall
        sign  = "+" if delta >= 0 else ""
        bar   = "#" * max(0, int((avg - 9.5) / 0.12))
        print(f"  {MONTH_NAMES[m-1][:3]}  ${avg:5.2f}  ({sign}{delta:.2f})  {bar}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _run_demo() -> None:
    model_summary()
    seasonal_profile()

    scenarios = [
        ("Historical — mid-month interpolation",  "2021-06-15"),
        ("Historical — winter peak (Dec 2022)",   "2022-12-25"),
        ("Historical — summer trough (Jul 2023)", "2023-07-04"),
        ("Historical — last observed point",      "2024-09-30"),
        ("Forecast   — near-term  (+2 months)",   "2024-11-30"),
        ("Forecast   — medium     (+6 months)",   "2025-03-31"),
        ("Forecast   — long-term  (+12 months)",  "2025-09-30"),
    ]

    w = 58
    print("  Price Estimates")
    print("  " + "-" * w)
    print(f"  {'Scenario':<44s} {'Price':>8s}")
    print("  " + "-" * w)
    for desc, d in scenarios:
        p   = estimate_price(d)
        tag = "  <- exact" if d == "2024-09-30" else ""
        print(f"  {desc:<44s} ${p:>7.4f}{tag}")
    print("  " + "-" * w)

    print("\n  Daily estimates (first week of Oct 2024)")
    week = estimate_price_range("2024-10-01", "2024-10-07")
    for date, row in week.iterrows():
        print(f"    {date.strftime('%Y-%m-%d')}  ${row['Price']:.4f}")
    print()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        raw = " ".join(sys.argv[1:])
        try:
            p = estimate_price(raw)
            print(f"\n  +---------------------------------------+")
            print(f"  |  Date   : {raw:<28s} |")
            print(f"  |  Price  : ${p:<7.4f} / MMBtu           |")
            print(f"  +---------------------------------------+\n")
        except ValueError as e:
            print(f"\n  Error: {e}")
            print("  Usage: python nat_gas_pricer.py YYYY-MM-DD\n")
            sys.exit(1)
    else:
        _run_demo()

    plot_prices()
   