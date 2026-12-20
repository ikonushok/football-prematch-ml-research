"""Stress new arrivals without changing the model's training history."""
import pandas as pd
from src.feature_state import FeatureState
from src.poisson_gbdt import default_gbdt_feature_columns
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma


def shifted(d,start,end,mode):
    x=d.loc[d.kickoff_utc<end].copy()
    pending=x.availability_time>=start
    if mode=="freeze":
        x.loc[pending,"availability_time"]+=end-start
    elif mode=="delay24":
        x.loc[pending,"availability_time"]+=pd.Timedelta(hours=21)
    else:
        raise ValueError(mode)
    return x


def rebuild_base(x,base,start):
    state=FeatureState()
    ordered=x.sort_values(["availability_time","match_id"])
    times=ordered.availability_time
    cursor=0
    rows=[]
    for t,batch in x[x.kickoff_utc>=start].groupby("kickoff_utc"):
        pos=times.searchsorted(t,side="left")
        if pos>cursor:
            state.update(ordered.iloc[cursor:pos],as_of=t)
            cursor=pos
        rows.append(state.snapshot_batch(batch))
    cols=default_gbdt_feature_columns()
    raw=base.loc[x.match_id,cols].copy()
    fresh=pd.concat(rows).set_index("match_id")
    raw.loc[fresh.index,cols]=fresh[cols]
    return raw.join(build_team_ewma(x,raw,half_lives=(90,))[90]).join(build_team_elo(x)["elo_margin"])
