# Perpetual Futures Funding Rate Arbitrage Strategy

This project explores and implements a quantitative trading strategy focused on arbitraging funding rate differentials between perpetual futures contracts on different cryptocurrency exchanges. It includes an exploratory data analysis (EDA) component to understand funding rate dynamics and a backtesting framework to evaluate the performance of a Z-score based arbitrage strategy.

## Introduction

Perpetual futures contracts, unlike traditional futures, do not have an expiry date. To keep their price tethered to the underlying spot market, they employ a mechanism called the "funding rate." This periodic payment is exchanged between long and short position holders.

- **Positive Funding Rate:** Longs pay shorts when the perpetual contract trades at a premium to the spot price.
- **Negative Funding Rate:** Shorts pay longs when the perpetual contract trades at a discount to the spot price.

Funding rates can vary significantly across different exchanges and assets, creating potential arbitrage opportunities. This project aims to identify and capitalize on these discrepancies.

## Project Overview

This repository addresses a quantitative research challenge involving funding rate data from Hyperliquid and OKX exchanges. It consists of two main parts:

1. **Exploratory Data Analysis (EDA):** An in-depth analysis of the provided funding rate dataset to understand its characteristics, identify patterns, and visualize key metrics.
2. **Trading Strategy and Backtest:** Development and backtesting of a trading strategy designed to profit from funding rate differences.

## Dataset Description

The primary dataset used is `fundings_test_case.csv`, which contains historical funding rate information. Key columns include:

- **`ticker`**: Identifier of the perpetual contract (e.g., `BTC-USDT-SWAP@OKEX`).
- **`funding_timestamp`**: The exact moment when the funding rate payment/accrual occurs.
- **`timestamp`**: The moment when the funding rate was last changed before the `funding_timestamp`. **Note:** Only the last `funding_rate` value before `funding_timestamp` is used for calculation.
- **`funding_rate`**: The fee paid or accrued by perpetual futures position holders.

## Strategy Overview

The implemented strategy in `backtest.py` is a Z-score based mean-reversion strategy applied to the funding rate difference between two exchanges (Hyperliquid and OKX).

- **Signal Generation:** It calculates a rolling Z-score of the `rate_difference` (Hyperliquid - OKX funding rate).
- **Entry Logic:** Trades are entered when the absolute Z-score exceeds a configurable `z_score_entry_threshold`.
- **Exit Logic:** Positions are closed when the absolute Z-score falls below a configurable `z_score_exit_threshold`.
- **Notional Sizing:** Position size is dynamically adjusted based on the current equity and the strength of the Z-score signal, within defined `base_notional_pct_of_equity` and `max_notional_pct_of_equity` limits.
- **Fees:** Transaction fees (`fee_rate`) and margin requirements (`margin_rate`) are accounted for in the backtest.
- **Asset-Specific Parameters:** The strategy allows for tuning parameters (entry/exit thresholds, notional multipliers) for individual assets.

## Project Structure

```
.
├── backtest_analysis.ipynb          # Jupyter Notebook for backtest analysis
├── backtest.py                      # Core backtesting logic and strategy implementation
├── exploratory_data_analysis.ipynb  # Jupyter Notebook for EDA
├── fundings_test_case.csv           # The dataset used for analysis and backtesting
├── poetry.lock                      # Poetry lock file for dependency management
├── pyproject.toml                   # Poetry project configuration
└── eda_plots/                       # Directory containing plots generated during EDA
```

## Prerequisites

- Python 3.12+
- Poetry for dependency management

## Usage

After setting up the environment:

### 1. Exploratory Data Analysis (EDA)

To run the EDA using the Jupyter Notebook:

```bash
jupyter notebook exploratory_data_analysis.ipynb
```

### 2. Running the Backtest

To run the backtesting strategy:

```bash
python backtest.py
```

This will execute the backtest, print a summary to the console (and `backtest_output.txt`), and save the equity curve plot to `backtest_pnl_curve.png`. You can modify the `BacktestConfig` in `backtest.py` to experiment with different parameters and asset-specific tunings, as shown in `backtest_analysis.ipynb`.

## Results

- **EDA Plots:** Visualizations from the exploratory data analysis are saved in the `eda_plots/` directory.
- **Backtest PnL Curve:** The `backtest_pnl_curve.png` file shows the simulated equity growth over time.
