"""Frozen-parameter score-driven team attack and defence count process."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    from numba import njit
except ImportError:
    njit = None


def _states(home,away,kick,release,season,y,prior,order,release_order,step_a,step_d,half_life,season_reset):
    n=len(home);teams=max(int(home.max()),int(away.max()))+1
    attack=np.zeros(teams);defence=np.zeros(teams);last=np.full(teams,-1e30)
    last_season=np.full(teams,-1,np.int64);means=np.empty((n,2));cursor=0
    for pos in range(n):
        i=order[pos];t=kick[i]
        while cursor<n and release[release_order[cursor]]<t:
            j=release_order[cursor];cursor+=1
            for u in (home[j],away[j]):
                if last[u]>-1e20:
                    decay=2.0**(-(release[j]-last[u])/half_life)
                    attack[u]*=decay;defence[u]*=decay
                last[u]=release[j]
            for side in range(2):
                if np.isfinite(y[j,side]):
                    innovation=(y[j,side]-means[j,side])/np.sqrt(max(means[j,side],1e-9))
                    innovation=max(-3.,min(3.,innovation))
                    a=home[j] if side==0 else away[j]
                    o=away[j] if side==0 else home[j]
                    attack[a]=max(-1.5,min(1.5,attack[a]+step_a*innovation))
                    defence[o]=max(-1.5,min(1.5,defence[o]-step_d*innovation))
        for u in (home[i],away[i]):
            if last[u]>-1e20:
                decay=2.0**(-(t-last[u])/half_life)
                attack[u]*=decay;defence[u]*=decay
            last[u]=t
            if last_season[u]!=-1 and last_season[u]!=season[i]:
                attack[u]*=season_reset;defence[u]*=season_reset
            last_season[u]=season[i]
        means[i,0]=max(prior[i,0],.05)*np.exp(attack[home[i]]-defence[away[i]])
        means[i,1]=max(prior[i,1],.05)*np.exp(attack[away[i]]-defence[home[i]])
    return means


_states_fast=njit(cache=False)(_states) if njit is not None else _states


def prepare(matches, priors, family):
    if family not in ('goals','corners') or not matches.match_id.is_unique:raise ValueError('Invalid family or IDs')
    if not priors.index.equals(pd.Index(matches.match_id)):raise ValueError('Prior IDs out of order')
    kickoff=pd.to_datetime(matches.kickoff_utc).to_numpy('datetime64[ns]')
    available=pd.to_datetime(matches.availability_time).to_numpy('datetime64[ns]')
    if np.isnat(kickoff).any() or np.isnat(available).any() or (available<=kickoff).any():raise ValueError('Invalid time gate')
    teams=pd.Index(pd.unique(np.r_[matches.home_team_id.to_numpy(),matches.away_team_id.to_numpy()]))
    home=teams.get_indexer(matches.home_team_id);away=teams.get_indexer(matches.away_team_id)
    if (home<0).any() or (away<0).any() or (home==away).any():raise ValueError('Invalid teams')
    season=pd.factorize(pd.MultiIndex.from_frame(matches[['league_id','season_id']]),sort=False)[0]
    y=matches[[f'home_{family}_90',f'away_{family}_90']].to_numpy(float)
    if np.isinf(y).any() or (y[np.isfinite(y)]<0).any():raise ValueError('Invalid target')
    cols=[f'home_{family}_90_prior',f'away_{family}_90_prior'];p=priors[cols].to_numpy(float)
    fallback=np.array([1.4,1.1] if family=='goals' else [5.,4.]);p=np.where(np.isfinite(p)&(p>0),p,fallback)
    k=kickoff.astype('int64').astype(float)/86400e9;r=available.astype('int64').astype(float)/86400e9
    return (home.astype(np.int64),away.astype(np.int64),k,r,season.astype(np.int64),y,p,np.argsort(k,kind='stable'),np.argsort(r,kind='stable'))


def predict_prepared(prepared,params,season_reset=1.0,*,use_jit=True):
    step_a,step_d,half=params
    if not (0<=step_a<=.3 and 0<=step_d<=.3 and 30<=half<=1000 and 0<season_reset<=1):raise ValueError('Invalid GAS parameters')
    return (_states_fast if use_jit else _states)(*prepared,float(step_a),float(step_d),float(half),float(season_reset))


def fit_prepared(prepared,training_mask,season_reset=1.0):
    mask=np.asarray(training_mask,dtype=bool);y=prepared[5]
    if mask.shape!=(len(y),) or mask.sum()<100:raise ValueError('Insufficient fitting history')
    def objective(params):
        p=predict_prepared(prepared,params,season_reset)
        yy=y[mask];pp=p[mask];valid=np.isfinite(yy)
        return float(np.mean((pp-yy*np.log(pp))[valid]))
    fit=minimize(objective,[.08,.08,180.],method='Powell',bounds=[(0,.3),(0,.3),(30,1000)],
                 options={'maxiter':50,'maxfev':400,'xtol':.01,'ftol':1e-4})
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):raise RuntimeError('GAS optimisation failed: '+str(fit.message))
    return fit.x.tolist(),{'objective':float(fit.fun),'evaluations':int(fit.nfev),'iterations':int(fit.nit),'success':bool(fit.success)}
