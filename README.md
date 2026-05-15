# Natural Gas Price Estimation & Forecasting

## Overview

This project is a quantitative research and time-series forecasting model developed for natural gas price estimation. The model analyzes historical monthly natural gas prices, identifies seasonal trends, and estimates gas prices for any given date using interpolation and extrapolation techniques.

The project simulates a real-world commodity trading desk workflow where accurate price estimation is essential for pricing and evaluating natural gas storage contracts.

---

# Features

* Historical natural gas price analysis
* Seasonal trend detection
* Daily price interpolation
* 1-year future price forecasting
* Fourier-based seasonality modeling
* Cubic spline residual correction
* Statistical diagnostics (R², RMSE)
* Forecast visualization using Matplotlib
* Command-line interface support

---

# Technologies Used

* Python
* NumPy
* Pandas
* SciPy
* Matplotlib

---

# Model Architecture

The model uses a two-layer quantitative forecasting approach:

## 1. Trend + Fourier Seasonality (OLS Regression)

The model captures:

* Long-term price drift
* Annual seasonal cycles
* Semi-annual seasonal cycles

Mathematical form:

P(t) = b0 + b1*t
+ b2*sin(2*pi*t/365.25) + b3*cos(2*pi*t/365.25)
+ b4*sin(4*pi*t/365.25) + b5*cos(4*pi*t/365.25)

---

## 2. Cubic Spline Residual Correction

A cubic spline interpolation is applied to residuals within the historical range to ensure smooth and accurate interpolation between observed monthly data points.

---

# Seasonal Insights

The analysis identifies clear seasonal behavior in natural gas markets:

* Winter (Dec–Mar): Higher prices due to heating demand
* Summer (Jun–Aug): Lower prices and storage filling season
* Spring/Autumn: Transitional market periods

---

# Project Structure

```text
Natural_Gas_Price_Estimation/
│
├── nat_gas_pricer.py
├── Nat_Gas.csv
├── README.md
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/Bhawani-Singh0175/Natural_Gas_Price_Estimation.git
```

Move into the project directory:

```bash
cd Natural_Gas_Price_Estimation
```

Install dependencies:

```bash
pip install numpy pandas scipy matplotlib
```

---

# Usage

## Run Full Model Diagnostics

```bash
python nat_gas_pricer.py
```

This displays:

* Statistical summary
* Seasonal profile
* Historical interpolation examples
* Future forecast estimates
* Forecast visualization graph

---

## Estimate Price for Specific Date

```bash
python nat_gas_pricer.py 2025-06-15
```

Example output:

```text
Price : $12.5803 / MMBtu
```

---

# Example Python Usage

```python
from nat_gas_pricer import estimate_price

price = estimate_price("2025-06-15")

print(price)
```

---

# Example Forecast Output

* Historical interpolation
* Near-term forecast (+2 months)
* Medium-term forecast (+6 months)
* Long-term forecast (+12 months)

The model also generates daily price estimates for arbitrary date ranges.

---

# Visualization

The project includes graphical visualization for:

* Historical prices
* Seasonal cycles
* Forward price forecast

This helps identify market trends and cyclical behavior in commodity pricing.

---

# Applications

This model can be used for:

* Commodity storage contract pricing
* Energy market analysis
* Seasonal price forecasting
* Quantitative research workflows
* Educational time-series analysis projects

---

# Future Improvements

Potential future enhancements include:

* ARIMA/SARIMA forecasting
* Machine learning-based prediction
* Real-time API integration
* Interactive dashboards
* Volatility modeling
* Multi-factor energy market analysis

---



