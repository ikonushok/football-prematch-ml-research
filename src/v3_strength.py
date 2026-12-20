"""Fixed monthly graph updates and historical joint attack/defence scores."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import cg


def graph_history(d, values, fields, decay=None):
    """Solve regularized weighted least squares on strictly released edges."""
    teams, nodes=np.unique(d[['home_team_id','away_team_id']].values.ravel(),return_inverse=True)
    nodes=nodes.reshape(-1,2)
    x=sparse.csr_matrix((np.tile([1.,-1.],len(d)),(np.repeat(np.arange(len(d)),2),nodes.ravel())),
                        shape=(len(d),len(teams)))
    t=d.kickoff_utc.to_numpy('datetime64[M]')
    a=d.availability_time.to_numpy('datetime64[ns]')
    out=np.full((len(d),len(fields),2),np.nan)
    for month in np.unique(t):
        past=np.flatnonzero(a<month)
        if not len(past):
            continue
        rows=np.flatnonzero(t==month)
        age=(month.astype('datetime64[ns]')-a[past])/np.timedelta64(1,'D')
        w=np.exp2(-age/decay) if decay else np.ones(len(past))
        for k in range(len(fields)):
            y=values[past,k]
            ok=np.isfinite(y)
            if not ok.any():
                continue
            design=x[past[ok]]
            xt=design.T.multiply(w[ok]).tocsr()
            mat=xt@design+5*sparse.eye(len(teams))
            coef,info=cg(mat,xt@y[ok],rtol=1e-7,M=sparse.diags(1/mat.diagonal()))
            if info:
                raise RuntimeError('Massey convergence')
            coef[mat.diagonal()==5]=np.nan
            out[rows,k]=coef[nodes[rows]]
    return pd.DataFrame(out.reshape(len(d),-1),index=d.match_id,
                        columns=[f'{f}_{s}' for f in fields for s in ('h','a')])


def states(d, obs):
    """Update shared effects by bounded quasi-Poisson scores at release only."""
    # channels: goals, corners, xg, shots, sot, big chances
    base=np.array([[1.5,5,1.5,13,4.5,2],[1.2,4.4,1.2,11,3.8,1.6]])
    mix=np.array([[1,0,0,0,0,0],[0,1,0,0,0,0],[0,1,0,.05,0,0],
                  [0,1,0,.15,0,0],[1,0,.5,0,0,0],[1,0,.5,.1,0,0],
                  [0,.5,0,.1,.25,.5],[1,0,0,0,0,0],[0,1,0,0,0,0]])
    teams,ix=np.unique(d[['home_team_id','away_team_id']].values.ravel(),return_inverse=True)
    ix=ix.reshape(-1,2)
    state=np.zeros((len(teams),2,len(mix)))
    n=np.zeros(len(teams))
    a=d.availability_time.to_numpy('datetime64[ns]')
    t=d.kickoff_utc.to_numpy('datetime64[ns]')
    if (a<=t).any():
        raise ValueError('release')
    order=np.argsort(a,kind='stable')
    result=np.empty((len(d),2,2,len(mix)),np.float32)
    cursor=0
    for row in np.argsort(t,kind='stable'):
        while cursor<len(d) and a[order[cursor]]<t[row]:
            j=order[cursor]
            cursor+=1
            pair=ix[j]
            prev=result[j]
            mu=base[:,None,:]*np.exp(prev[:,0,:,None]+prev[::-1,1,:,None])
            score=np.nansum((obs[j,:,None,:]-mu)*mix,axis=2)
            step=.08*np.clip(score/np.sqrt((base@mix.T)), -3,3)
            step[:,-2:]*=np.sqrt(20/(10+n[pair,None]))/(1+abs(step[:,-2:]))
            state[pair,0]+=step
            state[pair[::-1],1]+=step
            state[pair]=np.clip(state[pair],-1,1)
            n[pair]+=1
        result[row]=state[ix[row]]
    return pd.DataFrame(result.reshape(len(d),-1),index=d.match_id,
        columns=[f'{name}_{s}_{k}' for s in 'ha' for k in ['attack','allow']
                 for name in ['g','c','c05','c15','gx','gxs','activity','ag','ac']])


def summaries(d,obs):
    """Reliability, league priors and team tempo, including missing stats."""
    n=len(d)
    ids=d.match_id
    time=d.kickoff_utc.to_numpy('datetime64[ns]').astype(float)/8.64e13
    release=d.availability_time.to_numpy('datetime64[ns]').astype(float)/8.64e13
    out=np.empty((n,2,6,9),np.float32)
    league=np.full((n,6),np.nan)
    for rows in d.groupby('league_id',dropna=False).indices.values():
        idx=rows[np.argsort(release[rows])]
        p=np.searchsorted(release[idx],time[rows])
        y=obs[idx].sum(1)/2
        league[rows]=np.vstack([np.zeros(6),np.nancumsum(y,0)])[p]/np.maximum(1,np.vstack([np.zeros(6),np.cumsum(np.isfinite(y),0)])[p])
    keys=d[['home_team_id','away_team_id']].to_numpy().ravel()
    for rows in pd.Series(keys).groupby(keys).indices.values():
        r,s=rows//2,rows%2
        order=np.argsort(release[r])
        idx,side=r[order],s[order]
        p=np.searchsorted(release[idx],time[r])
        y=obs[idx,side]
        valid=np.isfinite(y)
        w=np.exp2((release[idx,None]-release[idx[0]])/90)*valid
        def cum(x):
            return np.vstack([np.zeros(6),np.nancumsum(x,0)])[p]
        count=cum(valid)
        tot=cum(w)
        eff=tot**2/np.maximum(cum(w*w),1e-10)
        mean=cum(y*w)/np.maximum(tot,1e-10)
        last=np.vstack([np.full(6,np.nan),np.maximum.accumulate(np.where(valid,release[idx,None],-np.inf),axis=0)])[p]
        gap=np.where(np.isfinite(last),time[r,None]-last,np.nan)
        shrink=(mean*eff+10*league[r])/(eff+10)
        tempo=obs[idx].sum(1)
        other=obs[idx,1-side]
        opp=cum(other)/np.maximum(cum(np.isfinite(other)),1)
        rate=cum(tempo)/np.maximum(cum(np.isfinite(tempo)),1)
        out[r,s]=np.stack([count,gap,eff,mean,shrink,rate,opp,league[r],mean*opp],axis=2)
    return pd.DataFrame(out.reshape(n,-1),index=ids,
        columns=[f'{k}_{s}_{v}' for s in 'ha' for v in ['g','c','xg','shots','sot','bigc']
                 for k in ['n','gap','eff','mean','shrink','tempo','opp','league','style']])
