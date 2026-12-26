# Stock Trading Strategy Optimizer 📈

**Stock Trading Strategy Optimizer** investigates when to sell a single share within a fixed time horizon by comparing six selling strategies through stochastic modeling, optimal stopping theory, and historical backtesting.

## Project Goals

### 1. Stochastic Modeling and Strategy Optimization

- Simulate stock prices using geometric Brownian motion (GBM) and log-price mean reversion.
- Compare immediate, deadline, and random-day selling with classical and optimized secretary strategies and Bellman optimal stopping.
- Use dynamic programming and constant relative risk aversion (CRRA) utility to account for risk, transaction fees, and holding costs.

### 2. Simulation and Historical Backtesting

- Evaluate 110,000 held-out price trajectories across varying volatility levels, price models, and risk-aversion parameters.
- Conduct walk-forward backtests on 8,040 adjusted daily price observations from AAPL, MSFT, NVDA, and SPY (2018–2025), covering 248 evaluation windows.
- Compare net returns, downside risk, sale timing, and regret relative to a hindsight benchmark.

## Results

Bellman optimal stopping reduced the magnitude of fifth-percentile historical losses by **26.1%** compared with deadline selling (-8.91% vs. -12.07%), although its mean historical return was lower (2.51% vs. 3.48%).

Under simulated mean reversion, its certainty-equivalent return was 1.91%, compared with 1.56% for the classical secretary strategy.

## Project Structure

- `data/` — historical data source documentation.
- `notebooks/` — mathematical analysis, simulations, and backtesting.
- `src/` — stock price models, stopping policies, and strategy evaluation.
- `results/` — simulation and backtesting results.
- `tests/` — strategy and model validation.
- `app.py` — original research dashboard using locally stored historical price data.
- `app_demo.py` — publicly deployed dashboard using synthetic price data or user-uploaded CSVs.
- `requirements.txt` — Python dependencies.

## Project Analysis

1. [Classical Secretary Problem](notebooks/01_secretary_problem.ipynb)
2. [Stock Price Simulation](notebooks/02_stock_simulation.ipynb)
3. [Baseline Strategies](notebooks/03_baseline_strategies.ipynb)
4. [Optimized Secretary Strategy](notebooks/04_optimized_secretary.ipynb)
5. [Bellman Optimal Stopping](notebooks/05_mdp_optimal_stopping.ipynb)
6. [Monte Carlo Strategy Comparison](notebooks/06_strategy_comparison.ipynb)
7. [Historical Backtesting](notebooks/07_historical_backtesting.ipynb)

The notebooks can be viewed directly on GitHub or run in Jupyter in the order listed above.

## Data Availability

Historical backtesting uses adjusted daily closing prices obtained from Yahoo Finance through `yfinance`. The original price CSVs are not included in this repository to avoid redistributing third-party market data.

The historical data sources are documented in [data/source.txt](data/source.txt). Reproducing the historical backtesting notebook and running the original dashboard requires obtaining the corresponding datasets and placing them in the `data/` directory.

The simulation notebooks and public dashboard do not require these historical datasets.

## Interactive Dashboard

The Streamlit dashboard allows users to:

- Adjust market parameters, including volatility, drift, trading horizon, and risk aversion.
- Compare strategy returns, downside risk, and regret.
- Visualize individual selling decisions and Bellman stopping regions.
- Explore walk-forward backtests using synthetic or uploaded price data in the public version.

### Live Dashboard

[**Launch the Stock Trading Strategy Optimizer**](https://mahnoor-stock-trading-optimizer.streamlit.app/)

The deployed version (`app_demo.py`) uses the same strategy implementations and evaluation framework as the original dashboard (`app.py`).

For backtesting, the public version uses a reproducible synthetic price series by default and supports uploading authorized CSV files containing date and closing price columns. These synthetic results are illustrative and distinct from the historical findings reported in the research notebooks.

### Run Locally

From the project root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

#### Original Research Dashboard (`app.py`)

Obtain the historical price datasets listed in [data/source.txt](data/source.txt) and place the corresponding CSV files in the `data/` directory, using the filenames expected by the original code.

```bash
python -m streamlit run app.py
```

Both dashboards can be accessed at [http://localhost:8501](http://localhost:8501) when launched locally.

#### Jupyter Notebooks

```bash
python -m pip install notebook
python -m notebook
```

Notebooks 01–06 can be run without external historical datasets. Notebook 07 (`07_historical_backtesting.ipynb`) requires the historical price CSVs in the `data/` directory.

## Technologies

Python, NumPy, pandas, Matplotlib, Plotly, Streamlit, yfinance, Jupyter Notebook, pytest

---

This project is an educational simulation; historical and simulated results do not establish future profitability.
