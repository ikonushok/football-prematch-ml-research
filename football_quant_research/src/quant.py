"""Read-only OOF adapters and fixed-stake research simulator."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
TARGETS = [s+"_"+t for t in ("goals","corners") for s in ("home","away")]
MARKETS = ["goals","corners",*TARGETS]
ID = "match_id"
TIME = "kickoff_utc"
KEY = [ID,"market","line"]
BOUNDS = pd.to_datetime(["2025-03-01","2025-06-01","2025-09-01","2025-12-01"], utc=True)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    path = Path(path)
    d = (pd.read_parquet(path) if path.suffix == ".parquet"
         else pd.read_csv(path, dtype={ID:"string"}))
    if d.index.name == ID:
        d = d.reset_index()
    require(d[ID].notna().all(), "Missing match_id")
    d[ID] = d[ID].astype(str)
    return d

def utc(series):
    result = pd.to_datetime(series, format="mixed", utc=True, errors="raise")
    require(result.notna().all(), "Missing time")
    return result

def load(spec, outcomes=None):
    if Path(spec).is_file():
        pred = read(spec)
        require(outcomes is not None, "Supply --outcomes for custom predictions")
        truth = read(outcomes)
        cols = [ID,*TARGETS] + (["prediction_utc"] if "prediction_utc" in pred else [])
        d = pred[cols].merge(truth[[ID,TIME,*TARGETS]], on=ID, how="left",
                             validate="1:1", suffixes=("","_90"))
        d["fold"] = "custom"
    else:
        exp, variant = spec.split(":",1)
        require(exp.isalnum() and variant, "Use experiment:variant")
        frames = []
        for i in range(3):
            fold = f"F{i+1}"
            raw = read(RESULTS / exp / (fold+".parquet"))
            mapping = {variant+"__"+t+"_90":t for t in TARGETS}
            f = raw[[ID,TIME,*[t+"_90" for t in TARGETS],*mapping]].rename(columns=mapping)
            f["fold"] = fold
            require(utc(f[TIME]).between(BOUNDS[i], BOUNDS[i+1], inclusive="left").all(), fold)
            frames.append(f)
        d = pd.concat(frames, ignore_index=True)
    require(len(d) and d[ID].is_unique, "Empty or duplicate predictions")
    d[TIME] = utc(d[TIME])
    require((d[TIME] < BOUNDS[-1]).all(), "December 2025 and later excluded")
    if "prediction_utc" in d:
        d["prediction_utc"] = utc(d.prediction_utc)
        require((d.prediction_utc < d[TIME]).all(), "Late prediction")
    for t in TARGETS:
        x = d[t] = pd.to_numeric(d[t]).astype(float)
        y = d[t+"_90"] = pd.to_numeric(d[t+"_90"]).astype(float)
        require((np.isfinite(x) & (x>=0)).all(), "Invalid forecast "+t)
        require((y.isna() | ((y>=0) & (y%1==0))).all(), "Invalid outcome "+t)
    return d.sort_values([TIME,ID]).reset_index(drop=True)

def quotes(d, q, minutes, age):
    require(minutes>=0 and age>=0, "Negative timing parameter")
    q = q[[*KEY,"quote_utc","over","under"]].copy()
    require(q.market.isin(MARKETS).all(), "Unknown market")
    for name in ["line","over","under"]:
        q[name] = pd.to_numeric(q[name]).astype(float)
    require(((q.line>0) & (q.line%1==0.5)).all(), "Positive half-lines only")
    for name in ["over","under"]:
        require((np.isfinite(q[name]) & (q[name]>1)).all(), "Bad price")
    q["quote_utc"] = utc(q.quote_utc)
    require(not q.duplicated(KEY+["quote_utc"]).any(), "Ambiguous snapshot")
    q = q.merge(d, on=ID, validate="m:1")
    q["decision_utc"] = q[TIME] - pd.Timedelta(minutes=minutes)
    lag = q.decision_utc - q.quote_utc
    q = q[(lag>pd.Timedelta(0)) & (lag<=pd.Timedelta(minutes=age))]
    if "prediction_utc" in q:
        q = q[q.prediction_utc < q.decision_utc]
    else:
        require(minutes==0, "Earlier decisions require prediction_utc")
    require(len(q)>0, "No matched, timely snapshots")
    return q.sort_values("quote_utc").drop_duplicates(KEY, keep="last").copy()

def probabilities(q):
    for market in q.market.unique():
        rows = q.market==market
        cols = [t for t in TARGETS if t==market or t.endswith("_"+market)]
        mu = q.loc[rows,cols].sum(axis=1)
        q.loc[rows,"p_over"] = poisson.sf(np.floor(q.loc[rows,"line"]),mu)

def thresholds(d,fee):
    require(np.isfinite(fee) and 0<=fee<1,"Invalid commission")
    frames = []
    for market,line in [("goals",2.5),("corners",9.5)]:
        q = d.assign(market=market,line=line)
        probabilities(q)
        q["p_under"] = 1-q.p_over
        for side in ["over","under"]:
            p = q["p_"+side]
            q["break_even_"+side] = 1+(1/p.where(p>0)-1)/(1-fee)
        frames.append(q[[ID,TIME,"fold","market","line","p_over","p_under",
                         "break_even_over","break_even_under"]])
    return pd.concat(frames,ignore_index=True)

def simulate(q, stake=1., edge=0., fee=0.):
    require(np.isfinite([stake,edge,fee]).all() and stake>0 and edge>=0 and 0<=fee<1,
            "Invalid stake, edge or commission")
    q = q.copy()
    probabilities(q)
    for side,p in [("over",q.p_over),("under",1-q.p_over)]:
        q["ev_"+side] = p*(1+(q[side]-1)*(1-fee))-1
    q["ev"] = q[["ev_over","ev_under"]].max(axis=1)
    q["side"] = np.where(q.ev_over>=q.ev_under,"over","under")
    q["selected"] = (q.ev>edge) & ~q.sort_values(
        ["ev","line"],ascending=[False,True]).duplicated([ID,"market"]).reindex(q.index)
    # Outcomes enter only after selection. Missing results never trigger a replacement.
    for market in q.market.unique():
        rows = q.market==market
        cols = [t+"_90" for t in TARGETS if t==market or t.endswith("_"+market)]
        q.loc[rows,"actual"] = q.loc[rows,cols].sum(axis=1,skipna=False)
    q["settled"] = q.selected & q.actual.notna()
    q["won"] = (q.actual>q.line)==(q.side=="over")
    price = np.where(q.side=="over",q.over,q.under)
    q["stake"] = stake*q.settled
    q["profit"] = np.where(q.settled,stake*np.where(q.won,(price-1)*(1-fee),-1),np.nan)
    q["won"] = q.won.astype("boolean").where(q.settled)
    q["market_p_over"] = q.under/(q.over+q.under)
    return q.sort_values([TIME,ID,"market","line"])

def summary(q):
    b = q[q.settled]
    known = q[q.actual.notna()]
    y = (known.actual>known.line).astype(float)
    result = dict(matches=q[ID].nunique(), lines=len(q), selected=int(q.selected.sum()),
                  unsettled=int(q.selected.sum()-len(b)), bets=len(b), turnover=b.stake.sum(),
                  profit=b.profit.sum(), roi=None, drawdown=None, hit_rate=None)
    for col in ["p_over","market_p_over"]:
        p = known[col].clip(1e-12,1-1e-12)
        result[col+"_brier"] = ((p-y)**2).mean()
        result[col+"_logloss"] = -(y*np.log(p)+(1-y)*np.log1p(-p)).mean()
    if len(b):
        curve = b.groupby(TIME).profit.sum().cumsum()
        result.update(roi=b.profit.sum()/b.stake.sum(), hit_rate=b.won.mean(),
                      drawdown=(curve.cummax().clip(lower=0)-curve).max())
        daily = b.groupby(b[TIME].dt.floor("D"))[["profit","stake"]].sum().to_numpy()
        if len(daily)>=2:
            rng = np.random.default_rng(42)
            samples = daily[rng.integers(len(daily),size=(2000,len(daily)))].sum(axis=1)
            result["roi_low"],result["roi_high"] = np.quantile(samples[:,0]/samples[:,1],[.025,.975])
    return result
