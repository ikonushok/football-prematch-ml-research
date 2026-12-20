"""Expanding counts at strict release boundaries for the final CPU pipeline."""
import numpy as np
import pandas as pd
from src.count_metrics import TARGETS
from src.poisson_gbdt import default_gbdt_feature_columns
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma


def expanding(keys, values, release, kickoff):
    n = len(values)
    totals = np.zeros((n, 9))
    valid = np.isfinite(values)
    events = np.column_stack([valid.any(axis=1), valid, np.where(valid, values, 0)])
    for rows in pd.Series(keys).groupby(keys, sort=False).indices.values():
        order = rows[np.argsort(release[rows], kind="stable")]
        pos = np.searchsorted(release[order], kickoff[rows], side="left")
        totals[rows] = np.vstack([np.zeros(9), events[order].cumsum(axis=0)])[pos]
    count = totals[:, 1:5]
    means = np.divide(totals[:, 5:], count, out=np.full_like(count, np.nan), where=count>0)
    return totals[:, 0].astype(int), count.astype(int), means


def build_base(d):
    t = d.kickoff_utc.to_numpy(dtype="datetime64[ns]")
    a = d.availability_time.to_numpy(dtype="datetime64[ns]")
    if np.isnat(a).any() or np.isnat(t).any() or (a <= t).any():
        raise ValueError("Invalid availability")
    y = d[list(TARGETS)].to_numpy(dtype=float)
    result = {}
    for label, keys in (("global", np.zeros(len(d))), ("league", d.league_id.to_numpy())):
        size, count, mu = expanding(keys,y,a,t)
        result[label+"_history_matches"] = size
        for i,k in enumerate(TARGETS):
            result[f"{label}_{k}_n"] = count[:,i]
            result[f"{label}_{k}_mean"] = mu[:,i]
            if label=="league":
                result[k+"_prior"] = np.where(count[:,i]>0,mu[:,i],result[f"global_{k}_mean"])
    teams = np.r_[d.home_team_id.to_numpy(), d.away_team_id.to_numpy()]
    values = np.vstack([y,y[:,[1,0,3,2]]])
    sizes, counts, means = expanding(teams,values,np.tile(a,2),np.tile(t,2))
    for side, rows in (("home",slice(0,len(d))),("away",slice(len(d),None))):
        result[side+"_history_matches"] = sizes[rows]
        _,vc,vm = expanding(teams[rows],values[rows],a,t)
        for i,k in enumerate(("goals_for","goals_against","corners_for","corners_against")):
            for prefix,c,m in (("",counts[rows],means[rows]),("venue_",vc,vm)):
                result[f"{side}_{prefix}{k}_n"] = c[:,i]
                result[f"{side}_{prefix}{k}_mean"] = m[:,i]
    raw = pd.DataFrame(result,index=pd.Index(d.match_id))[default_gbdt_feature_columns()]
    return raw.join(build_team_ewma(d,raw,half_lives=(90,))[90]).join(build_team_elo(d)["elo_margin"])
