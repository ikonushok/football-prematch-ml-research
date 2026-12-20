"""Training-only empirical-Bayes penalty estimates for structural Poisson."""
import numpy as np
import pandas as pd


def estimate_block_ridges(matches, family, *, floor_variance=0.001, cap_variance=10.0):
    if family not in ('goals','corners'):
        raise ValueError('Unknown count family')
    yh=matches[f'home_{family}_90'].to_numpy(float)
    ya=matches[f'away_{family}_90'].to_numpy(float)
    y=np.r_[yh,ya]
    valid=np.isfinite(y)
    if not valid.any() or (y[valid]<0).any():raise ValueError('Invalid training targets')
    baseline=float(y[valid].mean())
    if baseline<=0:raise ValueError('Nonpositive training rate')
    home=matches.home_team_id.to_numpy();away=matches.away_team_id.to_numpy()
    league=matches.league_id.astype(str).to_numpy()
    season=(matches.league_id.astype(str)+'|'+matches.season_id.astype(str)).to_numpy()
    keys=(np.r_[home,away],np.r_[away,home],np.r_[league,league],np.r_[season,season])
    penalties=[];details=[]
    for key in keys:
        df=pd.DataFrame({'key':key[valid], 'y':y[valid]})
        groups=df.groupby('key',dropna=False).y.agg(['sum','count'])
        count=groups['count'].to_numpy(float);total=groups['sum'].to_numpy(float)
        rate=(total+baseline)/(count+1.)
        residual=np.log(rate/baseline)
        observed=np.average(residual**2,weights=count)
        sampling=np.average(1/(total+baseline),weights=count)
        variance=float(np.clip(observed-sampling,floor_variance,cap_variance))
        ridge=1/variance
        penalties.append(ridge);details.append({'groups':len(groups),'observed_log_variance':float(observed),'sampling_variance':float(sampling),'estimated_variance':variance,'ridge':ridge})
    return penalties,details
