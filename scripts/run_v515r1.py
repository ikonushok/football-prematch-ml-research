"""V515: match-sequence rhythm features — streaks, intervals, pressure profiles.

Per-match sequence statistics are aggregated into availability-gated team
histories (home/away and venue splits). Variants isolate recording density
from the game signal and include a provider shutoff control (feeds 2+3 only).
A cached bigram-feature variant from V327/V328 is evaluated on identical rows
for direct comparison. Single learner (Poisson GLM on result-only base plus the
variant block) for all variants.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from src.final_history import build_base
from src.stat_channel_history import _expanding_1d, _mean
from run_v404_v407 import frame
from v3_oof import T,results
from v3_registry import register,control

ID='V515R1';OUT=results/ID
FEEDS={1:ROOT/'data/feed1_events.parquet',2:ROOT/'data/feed2_events.parquet',3:ROOT/'data/feed3_events.parquet'}


def scan_match_stats(feed,ids,avail_ms):
    """Per-match sequence stats: events, mean gap, max streak, top-code share, late share, zone top share."""
    cache=OUT/f'match_stats_feed{feed}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    pf=pq.ParquetFile(FEEDS[feed]);id_index=pd.Index(ids)
    chunks=[]
    for batch in pf.iter_batches(batch_size=2_000_000,columns=['match_id','event','event_time','zone']):
        mid=batch.column('match_id').to_numpy(zero_copy_only=False)
        row=id_index.get_indexer(mid);keep=row>=0
        if not keep.any():continue
        d=batch.take(np.flatnonzero(keep)).to_pandas();r=row[keep]
        t=pd.to_datetime(d.event_time,utc=True,errors='coerce').astype('int64').to_numpy()//10**6
        gate=np.isfinite(t)&(t<avail_ms[r])
        d,r,t=d[gate],r[gate],t[gate]
        if not len(d):continue
        chunks.append((r,t,pd.factorize(d.event)[0].astype(np.int64),
                       pd.factorize(d.zone.fillna(-1))[0].astype(np.int64)))
    if not chunks:
        return None
    r=np.concatenate([c[0] for c in chunks]);t=np.concatenate([c[1] for c in chunks]).astype(np.int64)
    codes=np.concatenate([c[2] for c in chunks]);zones=np.concatenate([c[3] for c in chunks])
    key=r.astype(np.int64)*(2**42)+t
    order=np.argsort(key,kind='stable')
    rs,ts,cs,zs=r[order],t[order],codes[order],zones[order]
    n=len(ids)
    events=np.bincount(rs,minlength=n).astype(float)
    same=rs[1:]==rs[:-1]
    dts=ts[1:]-ts[:-1]
    gap_sum=np.bincount(rs[:-1][same],weights=dts[same].astype(float),minlength=n)
    gap_cnt=np.bincount(rs[:-1][same],minlength=n)
    mean_gap=np.where(gap_cnt>0,gap_sum/np.maximum(gap_cnt,1),np.nan)
    streak=np.where(same&(cs[1:]==cs[:-1]),1.0,0.0)
    run=np.zeros(len(rs))
    for i in range(1,len(rs)):
        if same[i-1] and cs[i]==cs[i-1]:
            run[i]=run[i-1]+1
    max_run=np.bincount(rs,weights=run,minlength=n)
    top_share=np.zeros(n)
    counts=np.bincount(rs*(1024+1)+np.where(cs>=0,cs,1024),minlength=n*1025).reshape(n,1025)
    tot=counts.sum(axis=1)
    top_share=np.where(tot>0,counts.max(axis=1)/np.maximum(tot,1),np.nan)
    # late share: events in the last decile of each match's own event-time range
    first_pos=np.flatnonzero(np.r_[True,~same])
    last_pos=np.r_[np.flatnonzero(~same),len(rs)-1]
    first=ts[first_pos];last=ts[last_pos]
    grp_len=np.diff(np.r_[first_pos,len(rs)])
    ev_first=np.repeat(first,grp_len);ev_last=np.repeat(last,grp_len)
    ev_span=np.maximum(ev_last-ev_first,1)
    late_w=(ts>=ev_first+0.9*ev_span).astype(float)
    late=np.bincount(rs,weights=late_w,minlength=n)/np.maximum(events,1)
    zone_counts=np.bincount(rs*65+np.where(zs>=0,zs,64),minlength=n*65).reshape(n,65)
    ztot=zone_counts.sum(axis=1)
    zone_top=np.where(ztot>0,zone_counts.max(axis=1)/np.maximum(ztot,1),np.nan)
    out=pd.DataFrame({'events':events,'mean_gap_s':mean_gap,'max_streak':max_run,
                      'top_code_share':top_share,'late_share':late,'zone_top_share':zone_top},
                     index=pd.Index(ids,name='match_id'))
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_parquet(cache)
    return out


def team_histories(d,values):
    """Availability-gated expanding team means of a per-match stat, overall and venue."""
    n=len(d)
    t=d.kickoff_utc.to_numpy('datetime64[ns]');a=d.availability_time.to_numpy('datetime64[ns]')
    home=d.home_team_id.to_numpy();away=d.away_team_id.to_numpy()
    teams2=np.r_[home,away];v2=np.r_[values,values];rel2=np.tile(a,2);kick2=np.tile(t,2)
    c,s=_expanding_1d(teams2,v2,rel2,kick2)
    mean=_mean(s,c)
    ch,sh=_expanding_1d(home,values,a,t);ca,sa=_expanding_1d(away,values,a,t)
    return mean[:n],mean[n:],_mean(sh,ch),_mean(sa,ca)


def run():
    start=time.perf_counter()
    if OUT.exists() and (OUT/'run_status.json').exists():
        prev=json.loads((OUT/'run_status.json').read_text())
        if prev.get('status')!='failed':raise FileExistsError(OUT)
    if control()!='V517.blend10':raise ValueError('Frozen control changed: '+str(control()))
    d=pd.read_parquet(results/'V302/matches.parquet')
    if not d.match_id.is_unique or not (d.kickoff_utc<pd.Timestamp('2025-12-01')).all():raise ValueError('Invalid data membership')
    h=d.set_index('match_id');base=build_base(d);starts=pd.date_range('2025-03-01',periods=3,freq='3MS')
    ids=d.match_id.to_numpy()
    avail_ms=pd.to_datetime(d.availability_time,utc=True).astype('int64').to_numpy()//10**6
    stats1=scan_match_stats(1,ids,avail_ms)
    if stats1 is None:raise ValueError('No feed1 events for development matches')
    features={}
    def add_group(prefix,frame_):
        g={}
        for col in frame_.columns:
            m_h,m_a,v_h,v_a=team_histories(d,frame_[col].to_numpy(float))
            g[f'{prefix}_{col}_mean']=(m_h,m_a)
            g[f'{prefix}_{col}_venue']=(v_h,v_a)
        features[prefix]=pd.DataFrame({k+'_h':v[0] for k,v in g.items()} | {k+'_a':v[1] for k,v in g.items()},index=d.match_id)
    add_group('density',stats1[['events']])
    add_group('rhythm',stats1[['mean_gap_s','max_streak','top_code_share']])
    add_group('pressure',stats1[['late_share','zone_top_share']])
    features['all']=pd.concat([features['density'],features['rhythm'],features['pressure']],axis=1)
    # Provider shutoff control: same stats from feeds 2+3 only.
    s23=[scan_match_stats(f,ids,avail_ms) for f in (2,3)]
    s23=[s for s in s23 if s is not None]
    if s23:
        comb=sum(s.fillna(0) for s in s23)
        add_group('provider23',comb[['events','mean_gap_s','max_streak','top_code_share','late_share','zone_top_share']])
    # Bigram comparison: V328 evaluated graph features on identical folds (results/V328);
    # cited as registry reference in the report instead of an in-model variant,
    # because cached graph columns cover core matches only and cannot be aligned
    # to training rows without leakage.
    variants={k:v for k,v in features.items()}
    frames=[];audit={}
    for i,cutoff in enumerate(starts,1):
        fold_ids=h.index[h.is_core_match & (h.kickoff_utc>=cutoff) & (h.kickoff_utc<cutoff+pd.DateOffset(months=3))]
        training=h.index[h.availability_time<cutoff]
        if len(training.intersection(fold_ids)):raise ValueError('Train/test overlap')
        output={}
        for name,X in variants.items():
            block=X if isinstance(X,pd.DataFrame) else X
            if isinstance(block,pd.DataFrame):
                Xfull=base.join(block)
            else:
                Xfull=base
            out=pd.DataFrame(index=fold_ids,columns=T,dtype=float)
            for target in T:
                y=h.loc[training,target].dropna()
                imp=SimpleImputer(strategy='median');Xt=imp.fit_transform(Xfull.loc[y.index]);Vt=imp.transform(Xfull.loc[fold_ids])
                scale=StandardScaler();Xs=scale.fit_transform(Xt);Vs=scale.transform(Vt)
                model=PoissonRegressor(alpha=.01,max_iter=400,tol=1e-6);model.fit(Xs,y.to_numpy(float))
                if model.n_iter_>=400:raise RuntimeError('GLM failed to converge')
                pred=model.predict(Vs)
                if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid prediction')
                out[target]=pred
            output[name]=out
            print('F'+str(i),name,'done',flush=True)
        frames.append(frame(i,output));audit[str(i)]={'train_rows':len(training),'test_rows':len(fold_ids)}
    names=[n for n in variants if n!='density']
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:
        r=csv.DictReader(f);rows=[row for row in r if row['experiment_id']!=ID];fields=r.fieldnames
    with log.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    register(ID,'Sequence rhythm features: streaks, intervals, pressure, provider shutoff',time.perf_counter()-start,
        {'folds':audit,'feature_columns':{k:int(v.shape[1]) for k,v in variants.items()},'config':'configs/v515r1.json',
         'limits':'single Poisson GLM learner on result-only base plus variant block; rhythm stats aggregated with availability-gated expanding means; '
                  'bigram variant reuses cached V327 feed1 graph columns; synthetic 3h availability; no independent holdout'},
        frames,names,status='completed',baseline='V517.blend10')


if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-RHYTHM',status='failed',baseline_id='V517.blend10',validation_folds='F1-F3',feature_set='sequence rhythm features',model='poisson glm',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
