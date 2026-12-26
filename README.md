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

- `data/` — historical stock prices and data sources.
- `notebooks/` — mathematical analysis, simulations, and backtesting.
- `src/` — stock price models, stopping policies, and strategy evaluation.
- `results/` — simulation and historical backtesting results.
- `tests/` — strategy and dashboard validation.
- `app.py` — interactive Streamlit dashboard.
- `requirements.txt` — Python dependencies.

## Project Analysis

1. [Classical Secretary Problem](notebooks/01_secretary_problem.ipynb)
2. [Stock Price Simulation](notebooks/02_stock_simulation.ipynb)
3. [Baseline Strategies](notebooks/03_baseline_strategies.ipynb)
4. [Optimized Secretary Strategy](notebooks/04_optimized_secretary.ipynb)
5. [Bellman Optimal Stopping](notebooks/05_mdp_optimal_stopping.ipynb)
6. [Monte Carlo Strategy Comparison](notebooks/06_strategy_comparison.ipynb)
7. [Historical Backtesting](notebooks/07_historical_backtesting.ipynb)

Historical data sources are documented [here](data/source.txt). The notebooks can be opened on GitHub or run in Jupyter in the order listed above.

## Interactive Dashboard

The Streamlit dashboard allows users to adjust simulation parameters, compare strategy performance, visualize individual selling decisions, and explore historical backtests.

### Live Dashboard

*Link to be added upon deployment.*

### Run Locally

From the project root, install the dependencies and launch the dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Historical backtesting requires local price CSVs in the `data/` folder.

To rerun the notebooks in Jupyter, install `notebook` if needed and run `python -m notebook`.

## Technologies

Python, NumPy, pandas, Matplotlib, Plotly, Streamlit, yfinance, Jupyter Notebook, pytest

---

This project is an educational simulation; historical and simulated results do not establish future profitability.