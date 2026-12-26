import numpy as np
import pandas as pd
import pytest
from src.model import Market, Objective, generate_paths
from src.policy import (classical_cutoff, secretary_probability, secretary_stop,
    choose_tuned_cutoff, solve_policy)
from src.experiment import run_experiment, evaluate, DP, ORACLE, paired_difference, validate_secretary
from src.backtest import clean_prices, walk_forward

def test_classical_rule():
    assert classical_cutoff(100)==37
    assert abs(secretary_probability(100,37)-.37104)<.0001
    assert classical_cutoff(1)==0
    paths=np.array([[1.,3,2,4,5],[5,2,1,3,4],[1,3,4,2,5]])
    assert secretary_stop(paths,2).tolist()==[3,4,2]
    assert secretary_stop(paths,0).tolist()==[0,0,0]

def test_secretary_formula_matches_monte_carlo():
    result=validate_secretary(30,trials=15000)
    assert (result.theoretical-result.simulated).abs().max()<.025

def test_gbm_moments_and_seed():
    m=Market(horizon=30,drift=.08,volatility=.25)
    p=generate_paths(m,40000,12)
    assert np.array_equal(p[:3],generate_paths(m,40000,12)[:3])
    assert np.all(p>0) and np.all(p[:,0]==1)
    x=np.log(p[:,-1]); t=m.horizon/252
    assert abs(x.mean()-(m.drift-m.volatility**2/2)*t)<.002
    assert abs(x.std()-m.volatility*np.sqrt(t))<.002
    assert abs(p[:,-1].mean()-np.exp(m.drift*t))<.002

def test_mean_reversion_moments():
    m=Market(horizon=45,kind="Mean reversion",volatility=.30,anchor_ratio=1.1)
    x=np.log(generate_paths(m,25000,4)[:,-1])
    mu,sd=m.moments()
    assert abs(x.mean()-mu[-1])<.002
    assert abs(x.std()-sd[-1])<.002

@pytest.mark.parametrize("gamma",[0.,1.,2.,5.])
def test_utility_inverse(gamma):
    o=Objective(gamma=gamma)
    w=np.array([.9,1.,1.1])
    np.testing.assert_allclose(o.certainty_equivalent(o.utility(w)),w)
    assert np.all(np.diff(o.utility(w))>0)

def test_bellman_deterministic_extremes():
    o=Objective(gamma=0,fee_bps=0,carry_bps=0)
    for drift,expected in [(.3,15),(-.3,0)]:
        m=Market(horizon=15,drift=drift,volatility=0)
        p=generate_paths(m,10,1)
        policy=solve_policy(m,o)
        np.testing.assert_array_equal(policy.stop(p),np.full(len(p),expected))

def test_terminal_and_no_lookahead():
    m=Market(kind="Mean reversion",horizon=12)
    o=Objective(gamma=2)
    policy=solve_policy(m,o)
    assert policy.exercise_region[-1].all()
    path=generate_paths(m,1,3)
    t=policy.stop(path)[0]
    altered=path.copy()
    altered[:,t+1:]*=1.5
    assert policy.stop(altered)[0]==t
    d=secretary_stop(path,4)[0]
    altered=path.copy(); altered[:,d+1:]*=.1
    assert secretary_stop(altered,4)[0]==d

def test_experiment_oracle_and_repeatability():
    m=Market(kind="Mean reversion",horizon=20)
    o=Objective(gamma=2)
    e=run_experiment(m,o,n=1000,seed=42,train_n=800)
    e2=run_experiment(m,o,n=1000,seed=42,train_n=800)
    pd.testing.assert_frame_equal(e.summary,e2.summary)
    assert (e.outcomes.net_regret_pct>=-1e-10).all()
    assert e.outcomes[e.outcomes.strategy==ORACLE].net_regret_pct.abs().max()<1e-10
    assert e.outcomes.sell_day.between(0,m.horizon).all()
    assert len(e.outcomes)==7000
    mean,low,high=paired_difference(e.outcomes)
    assert low<=mean<=high

def test_policy_grid_convergence():
    m=Market(horizon=30,kind="Mean reversion")
    o=Objective(gamma=2)
    p=generate_paths(m,5000,2)
    vals=[]
    for size in [401,801,1601]:
        pol=solve_policy(m,o,grid_size=size)
        vals.append(np.interp(0,pol.grid,pol.value[0]))
    assert abs(vals[1]-vals[2])<.0003

def test_backtest_and_no_future_calibration():
    rng=np.random.default_rng(7)
    close=100*np.exp(np.cumsum(rng.normal(.0002,.01,120)))
    data=pd.DataFrame({"Date":pd.bdate_range("2020-01-01",periods=120),"Close":close})
    o=Objective()
    r,s,c=walk_forward(data,o,horizon=15,lookback=30,train_n=200)
    assert (c.start_date.iloc[1:].to_numpy()>=c.end_date.iloc[:-1].to_numpy()).all()
    assert len(r)==7*len(c)
    assert (r.sell_date.between(r.start_date,r.end_date)).all()
    modified=data.copy()
    modified.loc[31:,"Close"]*=2
    _,_,c2=walk_forward(modified,o,horizon=15,lookback=30,train_n=200)
    pd.testing.assert_series_equal(c.iloc[0],c2.iloc[0])
    assert list(s.strategy)[-1]==ORACLE

def test_csv_validation():
    with pytest.raises(ValueError): clean_prices(pd.DataFrame({"x":[1],"y":[2]}))
    with pytest.raises(ValueError): clean_prices(pd.DataFrame({"Date":["2020-01-01"],"Close":[0]}))
