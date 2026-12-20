"""V608+V609: pressure/territory proxies and a joint totals model on them.

V608 (diagnostic): availability-gated proxies of game openness from the
tbox, f3e, acrs, pas, poss channels (created sums, EWMA sums, attack x
defense clashes, style relatives). Admitted after V606 under the owner
availability decision of 2026-12-20; semantics unverified, neutral names.
Per-fold Pearson correlation of each proxy with total goals and total
corners on core evaluation matches.

V609 (predictive): Poisson GLM for total goals and total corners on the
V608 proxies, fitted per fold only on matches with availability strictly
before the fold start; totals split into sides by the frozen leader's
shares; compared with the leader on identical rows and masks (F1-F3).
Success criterion per roadmap: gain on sums without side losses above 5%.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd

from v3_oof import T,h,results
from run_v404_v407 import frame,prediction
from v3_registry import control,register
from src.stat_channel_history import build_channel_history,opponent_relative
from src.count_distributions import fit_count_glm

CHANNELS=['tbox','f3e','acrs','pas','poss']
STARTS=pd.date_range('2024-12-01',periods=4,freq='3MS')
CORE=lambda: h.index[h.is_core_match]
def ids_for(start):
    c=CORE();return c[(h.loc[c,'kickoff_utc']>=start)&(h.loc[c,'kickoff_utc']<start+pd.DateOffset(months=3))]

def proxy_frame():
    cache=results/'V608'/'proxy_features.parquet'
    if cache.exists():return pd.read_parquet(cache)
    f=build_channel_history(h.reset_index(),CHANNELS)
    f=f.join(opponent_relative(f,CHANNELS))
    out={}
    for ch in ('tbox','f3e','acrs'):
        hm,am=f[f'home_ch_{ch}_mean'],f[f'away_ch_{ch}_mean']
        he,ae=f[f'home_ch_{ch}_ewma'],f[f'away_ch_{ch}_ewma']
        out[f'open_{ch}']=hm+am
        out[f'openewma_{ch}']=he+ae
        out[f'clash_{ch}']=hm*am
        out[f'rel_{ch}']=f[f'rel_ch_{ch}_mean']
    out['open_pas']=f['home_ch_pas_mean']+f['away_ch_pas_mean']
    out['rel_pas']=f['rel_ch_pas_mean']
    out['open_poss']=f['home_ch_poss_mean']+f['away_ch_poss_mean']
    out['rel_poss']=f['rel_ch_poss_mean']
    p=pd.DataFrame(out,index=f.index)
    (results/'V608').mkdir(parents=True,exist_ok=True)
    p.to_parquet(cache)
    return p

PROXY_COLS=['open_tbox','openewma_tbox','clash_tbox','rel_tbox',
            'open_f3e','openewma_f3e','clash_f3e','rel_f3e',
            'open_acrs','openewma_acrs','clash_acrs','rel_acrs',
            'open_pas','rel_pas','open_poss','rel_poss']

def register_v608(prox,tick):
    rows=[]
    for i in (1,2,3):
        ids=ids_for(STARTS[i])
        tg=h.loc[ids,T[0]]+h.loc[ids,T[1]]
        tc=h.loc[ids,T[2]]+h.loc[ids,T[3]]
        for col in PROXY_COLS:
            x=prox.loc[ids,col].to_numpy(float)
            tgv=tg.to_numpy(float);tcv=tc.to_numpy(float)
            mg=np.isfinite(x)&np.isfinite(tgv);mc=np.isfinite(x)&np.isfinite(tcv)
            rows.append(dict(fold=i,proxy=col,
                             corr_total_goals=round(float(np.corrcoef(x[mg],tgv[mg])[0,1]),4) if mg.sum()>100 else None,
                             corr_total_corners=round(float(np.corrcoef(x[mc],tcv[mc])[0,1]),4) if mc.sum()>100 else None,
                             rows=int(mg.sum())))
    table=pd.DataFrame(rows)
    out=results/'V608'
    table.to_csv(out/'proxy_correlations.csv',index=False)
    signs=table.pivot(index='proxy',columns='fold',values='corr_total_goals')
    stable=bool(((signs>0).all(axis=1)|(signs<0).all(axis=1)).all())
    report={'experiment_id':'V608','status':'completed','config':'configs/v608.json',
            'scope':'diagnostic; availability-gated pressure proxies; owner decision 2026-12-20; '
                    'semantics unverified, neutral names; no model fitting',
            'table':'proxy_correlations.csv','sign_stable_across_folds':stable,
            'runtime_seconds':time.perf_counter()-tick}
    (out/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:r=csv.DictReader(f);existing=list(r);fields=r.fieldnames
    if not any(x['experiment_id']=='V608' for x in existing):
        row=dict.fromkeys(fields,'')
        row.update(experiment_id='V608',hypothesis_id='V6-PRESSURE',status='completed',
                   baseline_id=control(),validation_folds='diagnostic',
                   feature_set='pressure proxies from tbox,f3e,acrs,pas,poss',model='diagnostic',seed='42',
                   fit_policy='no model fitting',runtime_seconds=str(time.perf_counter()-tick),
                   artifact='experiments/results/V608/run_status.json',
                   notes=f'availability-gated proxies; sign-stable across folds: {stable}')
        with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)

def run():
    tick=time.perf_counter()
    if (results/'V609'/'run_status.json').exists():raise FileExistsError('V609')
    if control()!='V605.fixed_blend':raise ValueError('Frozen control changed: '+str(control()))
    prox=proxy_frame()
    if not (results/'V608'/'run_status.json').exists():register_v608(prox,tick)

    frames=[];audit={}
    for i in (1,2,3):
        ids=ids_for(STARTS[i])
        train=h.index[(h.availability_time<STARTS[i]).to_numpy()]
        train=train.intersection(prox.index)
        X=prox.loc[train,PROXY_COLS].to_numpy(float)
        yg=(h.loc[train,T[0]]+h.loc[train,T[1]]).to_numpy(float)
        yc=(h.loc[train,T[2]]+h.loc[train,T[3]]).to_numpy(float)
        col_mean=np.nan_to_num(np.nanmean(X,axis=0));col_std=np.nanstd(X,axis=0)
        col_std=np.where(np.isfinite(col_std)&(col_std>0),col_std,1)
        Xs=np.where(np.isfinite(X),X,col_mean);Xs=(Xs-col_mean)/col_std
        design=np.column_stack([np.ones(len(Xs)),Xs])
        mg=np.isfinite(yg);mc=np.isfinite(yc)
        beta_g=fit_count_glm(design[mg],yg[mg]);beta_c=fit_count_glm(design[mc],yc[mc])
        Xo=prox.loc[ids,PROXY_COLS].to_numpy(float)
        Xos=np.where(np.isfinite(Xo),Xo,col_mean);Xos=(Xos-col_mean)/col_std
        design_o=np.column_stack([np.ones(len(Xos)),Xos])
        mu_g=np.exp(np.clip(design_o@beta_g,-20,20));mu_c=np.exp(np.clip(design_o@beta_c,-20,20))
        leader=prediction(control(),i,ids)
        sg=leader[:,0]/np.maximum(leader[:,0]+leader[:,1],1e-9)
        sc=leader[:,2]/np.maximum(leader[:,2]+leader[:,3],1e-9)
        totals=np.stack([mu_g*sg,mu_g*(1-sg),mu_c*sc,mu_c*(1-sc)],axis=1)
        variants={'totals_only':pd.DataFrame(totals,index=ids,columns=T),
                  'totals_blend10':pd.DataFrame(.9*leader+.1*totals,index=ids,columns=T),
                  'totals_blend20':pd.DataFrame(.8*leader+.2*totals,index=ids,columns=T)}
        frames.append(frame(i,variants))
        audit[str(i)]={'train_rows':int(len(train)),
                       'beta_goals':[round(float(b),5) for b in beta_g],
                       'beta_corners':[round(float(b),5) for b in beta_c]}
    register('V609','Joint totals model on V608 pressure proxies split by leader shares',
             time.perf_counter()-tick,
             {'folds':audit,'config':'configs/v609.json','proxy_cols':PROXY_COLS,
              'scope':'totals GLM on availability-gated proxies; identical rows/masks vs leader; '
                      'success = gain on sums without side losses above 5%; no independent holdout'},
             frames,['totals_only','totals_blend10','totals_blend20'],baseline=control())
    saved=[pd.read_parquet(results/'V609'/f'F{i}.parquet') for i in (1,2,3)]
    tg=np.concatenate([f[T[0]].to_numpy()+f[T[1]].to_numpy() for f in saved])
    tc=np.concatenate([f[T[2]].to_numpy()+f[T[3]].to_numpy() for f in saved])
    ts=np.concatenate([f[T].to_numpy() for f in saved])
    sums={}
    for name in ('leader','totals_only','totals_blend10','totals_blend20'):
        g=np.concatenate([f[f'{name}__{T[0]}'].to_numpy()+f[f'{name}__{T[1]}'].to_numpy() for f in saved])
        c=np.concatenate([f[f'{name}__{T[2]}'].to_numpy()+f[f'{name}__{T[3]}'].to_numpy() for f in saved])
        sides=np.concatenate([f[[f'{name}__{t}' for t in T]].to_numpy() for f in saved])
        mg=np.isfinite(tg);mc=np.isfinite(tc);ms=np.isfinite(ts).all(axis=1)
        sums[name]={'mae_total_goals':round(float(np.abs(g[mg]-tg[mg]).mean()),6),
                    'mae_total_corners':round(float(np.abs(c[mc]-tc[mc]).mean()),6),
                    'mae_sides':round(float(np.abs(sides[ms]-ts[ms]).mean()),6)}
    report=json.loads((results/'V609'/'run_status.json').read_text())
    report['sums']=sums
    report['criterion_check']={
        'totals_gain_vs_leader':round(sums['leader']['mae_total_goals']-sums['totals_blend20']['mae_total_goals'],6),
        'side_loss_share_blend20':round(sums['totals_blend20']['mae_sides']/sums['leader']['mae_sides']-1,6)}
    (results/'V609'/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')
    print(json.dumps(sums,indent=2))

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        out=results/'V609';out.mkdir(parents=True,exist_ok=True);p=out/'run_status.json'
        if not (out/'F1.parquet').exists():
            p.write_text(json.dumps({'experiment_id':'V609','status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']=='V609' for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id='V609',hypothesis_id='V6-PRESSURE',status='failed',
                       baseline_id=control(),validation_folds='F1-F3',feature_set='V608 pressure proxies totals GLM',
                       model='poisson glm totals',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:
        subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
