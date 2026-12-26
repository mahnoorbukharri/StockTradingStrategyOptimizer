import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import Market, Objective
from src.experiment import (run_experiment, paired_difference, STRATEGIES, DP,
                            SECRETARY, TUNED, ORACLE, IMMEDIATE, DEADLINE, RANDOM)
from src.backtest import clean_prices, walk_forward

st.set_page_config(page_title="Stock Trading Strategy Optimizer", page_icon="📈", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #0B0D16; color: #fff;}
[data-testid="stSidebar"] {background: #111420; border-right: 1px solid #2D3044;}
[data-testid="stMetric"] {background: #171A29; border: 1px solid #33364E; padding: 16px; border-radius: 12px;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {color: #FFFFFF !important;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {color: #D0D1E2 !important;}
[data-testid="stMarkdownContainer"] h1 {letter-spacing: -1.3px;}
.block-container {max-width: 1480px; padding-top: 2rem;}
</style>
""", unsafe_allow_html=True)
COLORS = {IMMEDIATE:"#8290B2", DEADLINE:"#709CCB", RANDOM:"#8993A9",
          SECRETARY:"#E0AB68", TUNED:"#C7A2DE", DP:"#A99AF5", ORACLE:"#DCE2F4"}

def chart(fig, height=340):
    fig.update_layout(template="plotly_dark", height=height, font=dict(color="#FFFFFF", family="Arial"),
                      margin=dict(l=10,r=15,t=18,b=15), plot_bgcolor="#10131F", paper_bgcolor="#10131F",
                      legend=dict(orientation="h",yanchor="top",y=-.18),
                      xaxis=dict(gridcolor="#30354A",title_font_color="#FFFFFF",tickfont_color="#FFFFFF"),
                      yaxis=dict(gridcolor="#30354A",title_font_color="#FFFFFF",tickfont_color="#FFFFFF"))
    st.plotly_chart(fig, width="stretch")

def table(summary, simulation=True):
    columns = {"strategy":"Strategy","mean_net_return_pct":"Mean return (%)",
               "ce_return_pct":"Risk-adjusted CE (%)","mean_regret_pct":"Regret (pp)",
               "peak_hit_pct":"Peak hit (%)","loss_pct":"Loss rate (%)",
               "p05_return_pct":"5th pct. return (%)","mean_sell_day":"Mean sale session"}
    if simulation:
        columns["ci_low"]="95% MC CI low"
        columns["ci_high"]="95% MC CI high"
    st.dataframe(summary[list(columns)].rename(columns=columns).round(3), hide_index=True, width="stretch")

@st.cache_data(show_spinner=False, max_entries=6, ttl=900)
def simulate(market, objective, n, seed):
    return run_experiment(market, objective, n, seed)

def make_demo_prices():
    """Create a reproducible synthetic price series, independent of market data."""
    rng = np.random.default_rng(42)
    days = 504
    daily_returns = rng.normal((0.08 - 0.5 * 0.24**2) / 252, 0.24 / np.sqrt(252), days - 1)
    prices = 100 * np.exp(np.r_[0.0, np.cumsum(daily_returns)])
    return pd.DataFrame({"Date": pd.bdate_range("2000-01-03", periods=days), "Close": prices})

@st.cache_data(show_spinner=False, max_entries=8, ttl=900)
def demo_backtest(frame, objective, horizon, lookback, seed):
    return walk_forward(frame, objective, horizon, lookback, seed=seed)

st.sidebar.title("Experiment settings")
with st.sidebar.form("settings"):
    model = st.selectbox("Price model", ["GBM","Mean reversion"], index=1)
    initial = st.number_input("Initial stock price ($)", min_value=1.0,max_value=10000.0,value=100.0)
    horizon = st.select_slider("Trading horizon (sessions)", [10,15,30,45,60,90],value=30)
    drift = st.slider("GBM annual drift (%)", -30,40,8,1,help="Used only by GBM.")
    vol = st.slider("Annual volatility (%)", 5,80,30,5)
    risk = st.select_slider("Risk aversion (γ)", [0.0,1.0,2.0,3.0,5.0],value=2.0,
                            help="0 = maximize mean net proceeds; 1 = log utility; higher values penalize downside more.")
    n = st.select_slider("Held-out simulations",[1000,5000,10000,25000],value=10000)
    seed = st.number_input("Random seed", min_value=0,max_value=999999,value=42)
    with st.expander("Costs and mean reversion"):
        fee = st.number_input("Sale fee (basis points)",0.0,100.0,5.0)
        carry = st.number_input("Daily holding cost (basis points)",0.0,20.0,1.0)
        reversion = st.slider("Reversion speed per year",1,30,8)
        anchor = st.slider("Mean-reversion anchor (% of initial price)",80,120,102)
    st.form_submit_button("Run simulation",type="primary",width="stretch")
st.sidebar.caption("One share. One sale by the deadline. Decisions cannot access future prices.")

m = Market(horizon=horizon,initial=initial,drift=drift/100,volatility=vol/100,
           kind=model,reversion=float(reversion),anchor_ratio=anchor/100)
o = Objective(gamma=risk,fee_bps=fee,carry_bps=carry)
with st.spinner("Running Monte Carlo experiment…"):
    e=simulate(m,o,n,int(seed))

st.title("Stock Trading Strategy Optimizer")
st.caption(f"{model}  ·  {horizon} sessions  ·  {vol}% annual volatility  ·  {n:,} held-out trajectories  ·  γ={risk:g}")
overview, decision, historical = st.tabs(["Simulation overview","Strategy decision","Historical backtest"])

with overview:
    tradable=e.summary[e.summary.strategy!=ORACLE]
    best_mean=tradable.loc[tradable.mean_net_return_pct.idxmax()]
    best_ce=tradable.loc[tradable.ce_return_pct.idxmax()]
    low_regret=tradable.loc[tradable.mean_regret_pct.idxmin()]
    c1,c2,c3=st.columns(3)
    c1.metric("Highest mean return",f"{best_mean.mean_net_return_pct:+.2f}%",best_mean.strategy,delta_color="off")
    c2.metric("Highest risk-adjusted return",f"{best_ce.ce_return_pct:+.2f}%",best_ce.strategy,delta_color="off")
    c3.metric("Lowest mean regret",f"{low_regret.mean_regret_pct:.2f} pp",low_regret.strategy,delta_color="off")
    left,right=st.columns([1,1])
    with left:
        st.subheader("Simulated price paths")
        f=go.Figure()
        for i,path in enumerate(e.paths[:8]):
            f.add_scatter(x=np.arange(horizon+1),y=path*initial,mode="lines",name=f"Path {i+1}",
                          line=dict(color="#A99AF5" if i==0 else "#69789D",width=2 if i==0 else 1.25),opacity=1 if i==0 else .75)
        f.update_layout(showlegend=False,xaxis_title="Trading session",yaxis_title="Stock price ($)")
        chart(f)
    with right:
        st.subheader("Mean net return by strategy")
        f=px.bar(e.summary,x="mean_net_return_pct",y="strategy",color="strategy",
                 color_discrete_map=COLORS,orientation="h",text_auto=".2f",
                 labels={"mean_net_return_pct":"Mean net return (%)","strategy":""})
        f.update_layout(showlegend=False,yaxis=dict(autorange="reversed"))
        chart(f)
    st.subheader("Overall performance comparison")
    table(e.summary)
    st.caption("Regret is the percentage-point gap to maximum hindsight net proceeds. Peak hit uses the gross price maximum. The hindsight oracle is not tradable.")
    delta,lo,hi=paired_difference(e.outcomes)
    utility_delta,_,_=paired_difference(e.outcomes,field="utility")
    st.write(f"**Bellman vs. classical secretary:** {delta:+.3f} pp mean net-return difference "
             f"(paired 95% Monte Carlo CI [{lo:+.3f}, {hi:+.3f}]); mean utility difference {utility_delta:+.5f}.")
    st.caption(f"Classical cutoff: {e.classical_k}/{horizon+1} observations. Optimized cutoff: {e.tuned_k}/{horizon+1}, selected on {e.train_n:,} separate training paths.")
    st.download_button("Download simulation results",e.summary.to_csv(index=False),"simulation_summary.csv","text/csv")

with decision:
    st.subheader("When and why did the algorithm sell?")
    col1,col2=st.columns(2)
    selected=col1.selectbox("Strategy",[SECRETARY,TUNED,DP,IMMEDIATE,DEADLINE,RANDOM])
    pindex=col2.slider("Test trajectory",0,min(n-1,199),0,help="Select one path to compare decisions.")
    p=e.paths[pindex]*initial
    rows=e.outcomes[e.outcomes.path==pindex].set_index("strategy")
    sale=rows.loc[selected]
    day=int(sale.sell_day)
    gross_peak=int(np.argmax(p))
    oracle_day=int(rows.loc[ORACLE,"sell_day"])
    k=e.classical_k if selected==SECRETARY else e.tuned_k if selected==TUNED else 0
    f=go.Figure()
    f.add_scatter(x=np.arange(horizon+1),y=p,mode="lines",name="Full price path (post-trade)",
                  line=dict(color="#8090AF",dash="dot",width=2))
    f.add_scatter(x=np.arange(day+1),y=p[:day+1],mode="lines",name="Observed before sale",
                  line=dict(color="#A99AF5",width=3))
    if k>0:
        f.add_vrect(x0=0,x1=k-.5,fillcolor="#E0AB68",opacity=.13,line_width=0,
                    annotation_text="Observe only",annotation_position="top left",annotation_font_color="#F5D2A1")
        f.add_hline(y=p[:k].max(),line_dash="dash",line_color="#E0AB68",
                    annotation_text=f"Threshold ${p[:k].max():.2f}",annotation_position="bottom right")
    f.add_scatter(x=[day],y=[p[day]],mode="markers+text",name="Selected selling point",
                  text=[f"SELL ${p[day]:.2f}"],textposition="bottom center",
                  marker=dict(size=13,color="#A99AF5",line=dict(color="white",width=1)))
    f.add_scatter(x=[gross_peak],y=[p[gross_peak]],mode="markers+text",name="Gross price peak",
                  text=[f"PEAK ${p[gross_peak]:.2f}"],textposition="top center",
                  marker=dict(size=10,symbol="diamond",color="#DCE2F4"))
    f.add_vline(x=day,line_dash="dash",line_color="#A99AF5")
    f.update_layout(xaxis_title="Trading session (0 = initial observation)",yaxis_title="Stock price ($)")
    chart(f,400)
    if selected in [SECRETARY,TUNED]:
        if k==0: reason="The cutoff is zero: sell at the initial observation."
        elif day==horizon and p[day]<=p[:k].max(): reason=f"No subsequent record exceeded ${p[:k].max():.2f}; the deadline forces a sale."
        else: reason=f"Reject the first {k} observations, then sell at the first price above the observed maximum of ${p[:k].max():.2f}."
    elif selected==DP:
        if day==horizon: reason="The deadline has arrived. Liquidation is mandatory."
        else:
            continuation=np.interp(np.log(e.paths[pindex,day]),e.policy.grid,e.policy.continuation[day])
            ce=initial*o.certainty_equivalent(continuation)
            reason=f"Sell because immediate net proceeds (${sale.net_proceeds:.2f}) are at least the certainty equivalent of waiting (${ce:.2f}), under the assumed model."
    elif selected==IMMEDIATE: reason="Sell immediately at the first observation."
    elif selected==DEADLINE: reason="Wait until the last permitted selling session."
    else: reason="The selling day was chosen randomly, before observing the path."
    st.info(f"**Session {day}:** {reason}")
    a,b,c=st.columns(3)
    a.metric("Sale price",f"${sale.sale_price:.2f}")
    b.metric("Net return",f"{sale.net_return_pct:+.2f}%")
    c.metric("Net hindsight regret",f"${sale.net_regret_pct*initial/100:.2f}")
    st.caption(f"The net-proceeds hindsight oracle sells at session {oracle_day}; the gross price peak may differ when carrying costs are present.")
    one=rows.reset_index()[["strategy","sell_day","sale_price","net_return_pct","net_regret_pct"]].copy()
    one["net_regret_dollars"]=one.pop("net_regret_pct")*initial/100
    st.dataframe(one.rename(columns={"strategy":"Strategy","sell_day":"Session","sale_price":"Sale price ($)",
                     "net_return_pct":"Net return (%)","net_regret_dollars":"Regret ($)"}).round(2),
                 hide_index=True,width="stretch")
    with st.expander("Bellman decision region"):
        g=e.policy.grid; means,sd=m.moments()
        idx=(g>=min(-.08,(means-3*sd).min()))&(g<=max(.08,(means+3*sd).max()))
        f=go.Figure(go.Heatmap(x=np.arange(horizon+1),y=initial*np.exp(g[idx]),z=e.policy.exercise_region[:,idx].T.astype(int),
                   colorscale=[[0,"#30374D"],[.499,"#30374D"],[.5,"#A99AF5"],[1,"#A99AF5"]],
                   zmin=0,zmax=1,colorbar=dict(tickvals=[0,1],ticktext=["Wait","Sell"]),
                   hovertemplate="Session %{x}<br>Price $%{y:.2f}<extra></extra>"))
        f.update_layout(xaxis_title="Trading session",yaxis_title="Price ($)")
        chart(f,360)
        st.caption("The policy is model-dependent. GBM can yield immediate-sale or deadline-sale regions rather than a changing price threshold.")

with historical:
    st.subheader("Walk-forward historical backtest")
    st.write("Estimate GBM parameters from earlier returns, freeze the policy for the following window, then repeat. Forward-return windows do not overlap.")
    dataset=st.radio("Price source",["Synthetic demo prices","Upload CSV"],horizontal=True)
    frame=None; label=dataset
    is_demo = dataset == "Synthetic demo prices"
    if is_demo:
        frame=make_demo_prices()
        st.info("Synthetic demonstration data: these prices are generated for illustration, not historical stock prices or a forecast.")
    else:
        st.caption("Upload price data you have permission to use. Uploaded files are processed for this session; do not upload confidential information.")
        file=st.file_uploader("CSV with Date and Close (or Adj Close) columns",type=["csv"])
        if file is not None:
            try:
                if file.size > 2_000_000:
                    raise ValueError("Please upload a CSV smaller than 2 MB.")
                frame=clean_prices(pd.read_csv(file))
                if len(frame)>2520:
                    frame=None
                    raise ValueError("The public demo supports up to 2,520 daily observations.")
                label=file.name
            except Exception as exc:
                st.error(str(exc))
    a,b=st.columns(2)
    bt_h=a.select_slider("Backtest horizon",options=[10,15,30,45,60],value=30)
    lookback=b.select_slider("Calibration lookback (daily returns)",options=[60,90,126,180,252],value=126)
    if frame is not None:
        try:
            frame=clean_prices(frame)
            st.caption(f"{label}: {len(frame):,} observations, {frame.Date.min():%Y-%m-%d} to {frame.Date.max():%Y-%m-%d}")
            windows=(len(frame)-1-lookback)//bt_h
            if windows>60:
                raise ValueError("Choose a longer backtest horizon or a shorter dataset (maximum 60 evaluation windows).")
            with st.spinner("Evaluating walk-forward windows…"):
                if is_demo:
                    out,summary,calibration=demo_backtest(frame,o,bt_h,lookback,int(seed))
                else:
                    # Do not put user-uploaded price data into a cross-session app cache.
                    out,summary,calibration=walk_forward(frame,o,bt_h,lookback,seed=int(seed))
            tradable=summary[summary.strategy!=ORACLE]
            winner=tradable.loc[tradable.mean_net_return_pct.idxmax()]
            best_risk=tradable.loc[tradable.ce_return_pct.idxmax()]
            a,b,c=st.columns(3)
            a.metric("Forward windows",len(calibration))
            b.metric("Best mean net return",f"{winner.mean_net_return_pct:+.2f}%",winner.strategy,delta_color="off")
            c.metric("Best risk-adjusted CE",f"{best_risk.ce_return_pct:+.2f}%",best_risk.strategy,delta_color="off")
            f=go.Figure()
            f.add_scatter(x=frame.Date,y=frame.Close,name="Synthetic close" if is_demo else "Closing price",mode="lines",line=dict(color="#8799C5"))
            sells=out[out.strategy==DP]
            f.add_scatter(x=sells.sell_date,y=sells.sale_price,name="Bellman sale",mode="markers",
                          marker=dict(color="#A99AF5",size=7))
            f.update_layout(xaxis_title="Date",yaxis_title="Synthetic price ($)" if is_demo else "Closing price ($)")
            chart(f,380)
            table(summary,simulation=False)
            st.caption("These results use a synthetic sample, not historical market performance." if is_demo else "These are descriptive results from the uploaded sample; no iid confidence intervals or tradable-alpha claims.")
            with st.expander("Inspect window calibration and trades"):
                st.dataframe(calibration.round(3),hide_index=True,width="stretch")
                st.dataframe(out.round(3),hide_index=True,width="stretch")
            st.download_button("Download historical outcomes",out.to_csv(index=False),"synthetic_outcomes.csv" if is_demo else "historical_outcomes.csv","text/csv")
        except Exception as exc: st.error(str(exc))

st.divider()
st.caption("Research assumptions: single irreversible sale, simplified observed-close execution, proportional fees and holding cost, model-based utility. No liquidity or market-impact modeling. Historical adjusted closes are a proxy; this is not a live trading system.")
