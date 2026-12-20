"""V510: state-space goal intensities — independent vs bivariate EKF filtering.

Per-team latent (attack, defence) log-states with release-gated EKF updates;
parameters (process noise per day) are fitted by maximum filtered log-likelihood
on each fold's training period and frozen on the evaluation quarter. Corners
get their own EKF pass with the same protocol. No smoothing from the future:
predictions for a kickoff use only matches with availability_time < kickoff.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from src.state_space_count import filter_states
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control

ID='V510';OUT=results/ID
GRID_QA=(0.0005,0.001,0.002,0.004)
GRID_QD=(0.00025,0.0005,0.001,0.002)
OFFDIAG=0.5


def fit_params(home,away,kick,release,yh,ya,bivariate,train_mask):
    best=None
    for qa in GRID_QA:
        for qd in GRID_QD:
            m=filter_states(home[train_mask],away[train_mask],kick[train_mask],release[train_mask],
                            yh[train_mask],ya[train_mask],qa,qd,offdiag=OFFDIAG if bivariate else 0.0,
                            bivariate=bivariate)
            if best is None or m[2]>best[0]:
                best=(m[2],qa,qd)
    return best


def run():
    start=time.perf_counter()
    if OUT.exists():
        prev_p=OUT/'run_status.json'
        if prev_p.exists() and json.loads(prev_p.read_text()).get('status')!='failed':raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    kick=d.kickoff_utc.to_numpy('datetime64[ns]');rel=d.availability_time.to_numpy('datetime64[ns]')
    home=d.home_team_id.to_numpy();away=d.away_team_id.to_numpy()
    yg=(d[T[0]].to_numpy(float),d[T[1]].to_numpy(float))
    yc=(d[T[2]].to_numpy(float),d[T[3]].to_numpy(float))
    base_goals=(1.5,1.2);base_corners=(5.0,4.4)
    frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        train=d.availability_time.to_numpy('datetime64[ns]')<cutoff
        test=(d.kickoff_utc.to_numpy('datetime64[ns]')>=cutoff)&(d.kickoff_utc.to_numpy('datetime64[ns]')<cutoff+pd.DateOffset(months=3))
        output={};fold_info={}
        for mode,bivar in (('independent',False),('bivariate',True)):
            for label,(yh,ya),base in (('goals',yg,base_goals),('corners',yc,base_corners)):
                ll,qa,qd=fit_params(home,away,kick,rel,yh,ya,bivar,train)
                mask_eval=np.flatnonzero(test & d.is_core_match.to_numpy())
                mu=filter_states(home,away,kick,rel,yh,ya,qa,qd,offdiag=OFFDIAG if bivar else 0.0,
                                 bivariate=bivar,base_home=base[0],base_away=base[1])
                out=pd.DataFrame(index=d.match_id[mask_eval],columns=[T[0],T[1]] if label=='goals' else [T[2],T[3]],dtype=float)
                out[T[0] if label=='goals' else T[2]]=mu[0][mask_eval]
                out[T[1] if label=='goals' else T[3]]=mu[1][mask_eval]
                output[f'{mode}_{label}']=out
                fold_info[f'{mode}_{label}']={'loglik_train':float(ll),'q_a':qa,'q_d':qd,
                                              'mean_mu_home':float(np.mean(mu[0][mask_eval])),
                                              'mean_mu_away':float(np.mean(mu[1][mask_eval]))}
            print('F'+str(i),mode,'done',flush=True)
        # Assemble four-target predictions per mode.
        assembled={}
        for mode in ('independent','bivariate'):
            g=output[f'{mode}_goals'];c=output[f'{mode}_corners']
            if not g.index.equals(c.index):raise ValueError('Index mismatch between goal and corner predictions')
            assembled[mode]=pd.concat([g,c],axis=1)[list(T)]
        frames.append(frame(i,assembled));audit[str(i)]=fold_info
    for fr in frames:
        if np.allclose(fr.filter(like='bivariate__').values,fr.filter(like='independent__').values):
            raise ValueError('Bivariate and independent predictions coincide')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:
        r=csv.DictReader(f);rows=[row for row in r if row['experiment_id']!=ID];fields=r.fieldnames
    with log.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    register(ID,'State-space goal and corner intensities: independent vs bivariate EKF',time.perf_counter()-start,
        {'folds':audit,'config':'configs/v510.json','grid':{'q_a':list(GRID_QA),'q_d':list(GRID_QD),'offdiag':OFFDIAG},
         'limits':'EKF with block-diagonal cross-team covariance; parameters fitted by filtered log-likelihood on each fold train period; '
                  'no future smoothing; synthetic 3h availability; no independent holdout'},
        frames,['bivariate'],baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-STATE',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='state-space EKF intensities',model='EKF poisson',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
