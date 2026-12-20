"""Released match histories for two-team sequence models."""
from collections import defaultdict,deque
import numpy as np
import pandas as pd


def build_match_sequences(matches, *, length=10):
    if length<=0 or not matches.match_id.is_unique:raise ValueError('Invalid sequence configuration or IDs')
    k=pd.to_datetime(matches.kickoff_utc).to_numpy('datetime64[ns]')
    r=pd.to_datetime(matches.availability_time).to_numpy('datetime64[ns]')
    if np.isnat(k).any() or np.isnat(r).any() or (r<=k).any():raise ValueError('Invalid release times')
    teams=matches[['home_team_id','away_team_id']].to_numpy()
    if pd.isna(teams).any() or (teams[:,0]==teams[:,1]).any():raise ValueError('Invalid teams')
    y=matches[['home_goals_90','away_goals_90','home_corners_90','away_corners_90']].to_numpy(float)
    if np.isinf(y).any() or (y[np.isfinite(y)]<0).any():raise ValueError('Invalid counts')
    result=np.zeros((len(matches),2,length,9),dtype=np.float32)
    history=defaultdict(lambda:deque(maxlen=length));order=np.argsort(k,kind='stable');releases=np.argsort(r,kind='stable');cursor=0
    for row in order:
        while cursor<len(matches) and r[releases[cursor]]<k[row]:
            prev=releases[cursor];cursor+=1
            for side in (0,1):
                values=y[prev, [side,1-side,2+side,3-side]];mask=np.isfinite(values)
                if not mask.any():continue
                numeric=np.log1p(np.where(mask,values,0.))/np.array([2.,2.,3.,3.])
                vector=np.r_[numeric,mask.astype(float),float(side==0)].astype(np.float32)
                history[teams[prev,side]].append(vector)
        for side in (0,1):
            seq=history[teams[row,side]]
            if seq:result[row,side,-len(seq):]=np.stack(seq)
    return result
