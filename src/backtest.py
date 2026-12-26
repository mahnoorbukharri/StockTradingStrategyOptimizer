"""Walk-forward historical evaluation using only prior information at each start."""
import numpy as np
import pandas as pd
from .model import Market, generate_paths
from .policy import solve_policy, choose_tuned_cutoff
from .experiment import apply_strategies, evaluate, summarize

def clean_prices(frame):
    columns = {str(c).strip().lower().replace("_", " "): c for c in frame.columns}
    date_col = columns.get("date") or columns.get("datetime")
    price_col = columns.get("adj close") or columns.get("close") or columns.get("price")
    if date_col is None or price_col is None:
        raise ValueError("CSV needs Date and Close (or Adj Close / Price) columns.")
    date = pd.to_datetime(frame[date_col], errors="coerce", utc=True).dt.tz_convert(None)
    price = pd.to_numeric(frame[price_col], errors="coerce")
    data = pd.DataFrame({"Date": date, "Close":price}).dropna().sort_values("Date")
    if data.Date.duplicated().any():
        raise ValueError("Duplicate dates found.")
    if not np.isfinite(data.Close).all() or (data.Close<=0).any():
        raise ValueError("Closing prices must be finite and positive.")
    return data.reset_index(drop=True)

def fetch_prices(ticker, start, end):
    import yfinance as yf
    frame = yf.download(ticker, start=str(start), end=str(end), auto_adjust=True, progress=False)
    if frame.empty:
        raise ValueError("No prices returned. Check ticker, dates or network, or upload a CSV.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    return clean_prices(frame.reset_index())

def estimate_market(prior, horizon, initial):
    returns = np.diff(np.log(prior))
    sigma = returns.std(ddof=1)*np.sqrt(252)
    mu = returns.mean()*252 + .5*sigma*sigma
    # Transparent caps reduce extremes from noisy short lookback estimates.
    return Market(horizon=horizon, initial=float(initial), drift=float(np.clip(mu, -2, 2)),
                  volatility=float(np.clip(sigma, 0, 2)), kind="GBM")

def walk_forward(frame, objective, horizon=30, lookback=126, train_n=2000, seed=42):
    """Evaluate non-overlapping forward-return windows; share only adjacent endpoints."""
    frame = clean_prices(frame)
    if lookback < 20 or horizon < 1 or len(frame) < lookback+horizon+1:
        raise ValueError(f"Need at least {lookback+horizon+1} rows and lookback >=20.")
    prices = frame.Close.to_numpy()
    records, calib = [], []
    rng = np.random.default_rng(seed)
    for wid, start in enumerate(range(lookback, len(prices)-horizon, horizon)):
        prior = prices[start-lookback:start+1]
        m = estimate_market(prior, horizon, prices[start])
        train = generate_paths(m, train_n, rng.integers(0, 2**32))
        k, _ = choose_tuned_cutoff(train, objective)
        policy = solve_policy(m, objective, grid_size=401, quadrature=24)
        # Future prices are used only by sequential strategy evaluation and the oracle.
        path = (prices[start:start+horizon+1]/prices[start])[None,:]
        days = apply_strategies(path, objective, policy, k, rng)
        out = evaluate(path, days, objective, prices[start])
        out["path"] = wid
        out["start_date"] = frame.Date.iloc[start]
        out["sell_date"] = [frame.Date.iloc[start+t] for t in out.sell_day]
        out["end_date"] = frame.Date.iloc[start+horizon]
        records.append(out)
        calib.append({"window":wid, "start_date":frame.Date.iloc[start], "end_date":frame.Date.iloc[start+horizon],
                      "drift_pct":100*m.drift, "volatility_pct":100*m.volatility, "tuned_k":k})
    results = pd.concat(records, ignore_index=True)
    return results, summarize(results, objective), pd.DataFrame(calib)
