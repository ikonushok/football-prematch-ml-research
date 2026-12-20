"""V604: one-shot independent evaluation of the frozen leader on December 2025.

Protocol: docs/v603_protocol.md (registered before this run). All fits use
availability < 2025-12-01; ensemble weights and correction coefficients come
from F3-period fitting; December labels are never used for fitting.
Leader: V605.fixed_blend = 0.8*V517.blend10 + 0.1*V408R1.activity
+ 0.1*V409R1.without_league. Controls: V517.blend10, R11C.corrected (anchor).
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch

from run_r11c import (TARGETS, blocks, build_base, design, frequencies, goal_blocks,
                      predict, ratings, read_config, root, event_matrix,
                      attach_fixed_result_availability, build_canonical_matches)
from src.count_metrics import count_metrics
from src.v3_strength import graph_history, states, summaries
from src.corner_strength import corner_residual_features
from src.structural_poisson import StructuralPoisson, predict_structural_counts
from src.hierarchical_penalties import estimate_block_ridges
from src.gas_count import prepare, predict_prepared, fit_prepared
from src.match_sequences import build_match_sequences
from src.sequence_count import fit_sequence, predict_sequence
from src.v3_blend import joint, correction
from src.research_diagnostics import paired_macro_bootstrap
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ID='V604';OUT=ROOT/'experiments/results'/ID;RES=ROOT/'experiments/results'
T=list(TARGETS);FAMILIES=['hist','poisson_glm','median']
CUTOFF=pd.Timestamp('2025-12-01');END=pd.Timestamp('2026-01-01')

def observations(d):
    return np.stack([d[[T[i],T[i+2],*[k+'_'+side for k in ['xg','shots','sot','bigc']]]].to_numpy(float)
                  for i,side in enumerate('ha')],axis=1)

def run():
    tick=time.perf_counter()
    if OUT.exists() and (OUT/'run_status.json').exists():raise FileExistsError(ID)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)

    print('[1/9] canonical table through December',flush=True)
    filt=[('kickoff_utc','<',END)]
    d=attach_fixed_result_availability(build_canonical_matches(*[
        pd.read_parquet(ROOT/'data'/f'{s}_matches.parquet',filters=filt) for s in ('open','core')]),
        delay_hours=3).reset_index(drop=True)
    if not d.match_id.is_unique:raise ValueError('Duplicate match_id')
    h=d.set_index('match_id')
    dec=pd.Index(h.index[h.is_core_match & (h.kickoff_utc>=CUTOFF) & (h.kickoff_utc<END)],name='match_id')
    if len(dec)!=2211:raise ValueError(f'December core count {len(dec)} != 2211')
    train_mask=(d.availability_time<CUTOFF).to_numpy()
    if set(d.match_id[train_mask])&set(dec):raise ValueError('Train/test overlap')
    d.to_parquet(OUT/'matches.parquet')

    print('[2/9] base features, blocks, ratings, events',flush=True)
    base=build_base(d)
    groups=blocks(d,base,read_config(root,'e016'),read_config(root,'e015')['variants']['step08_half180'])
    full=design(groups,'BPSDC').join(list(ratings(d)[0].values()))
    q,a=goal_blocks(d,groups['S'])
    matrix=event_matrix([ROOT/'data/feed1_events.parquet'],d)
    events=frequencies(matrix,d,train_mask)
    coverage=groups['P'].loc[dec].fillna(0).min(axis=1)>0

    print('[3/9] R11C components for December',flush=True)
    x=full.join(events)
    g=x.join(q).join(a)
    cfg=read_config(root,'final')
    for w in cfg['weights'].values():
        w.clear();w.update({k:.25 for k in ('hist','poisson_glm','catboost','median')})
    fitted=predict(root,h,CUTOFF,pd.Series(dec,name='match_id'),x,g,cfg,components=True)
    comp4=pd.concat([p.add_prefix(n+'__') for n,p in fitted.items()],axis=1)
    comp4['coverage']=coverage
    comp4.to_parquet(OUT/'components_full_F4.parquet')

    print('[4/9] history tables',flush=True)
    hist=OUT/'history';hist.mkdir(exist_ok=True)
    obs=observations(d)
    for decay in [None,90,180]:
        names=[f'm{decay}_{k}' for k in ['g','c','xg','shots','sot']]
        graph_history(d,obs[:,0,:5]-obs[:,1,:5],names,decay).to_parquet(hist/f'm{decay}.parquet')
        print('  graph',decay,flush=True)
    summaries(d,obs).to_parquet(hist/'summary.parquet')
    states(d,obs).to_parquet(hist/'states.parquet')
    corner_residual_features(d,base).to_parquet(hist/'corner.parquet')

    print('[5/9] correction models on December',flush=True)
    prior=pd.read_parquet(RES/'V303/full/F3.parquet')
    ix=prior.index[(h.loc[prior.index,'availability_time']<CUTOFF).to_numpy()]
    if not len(ix) or len(ix.intersection(dec)):raise ValueError('Invalid inner set')
    y=h.loc[ix,T].to_numpy(float)
    a3=np.stack([prior.loc[ix,[f+'__'+t for t in T]].to_numpy(float) for f in FAMILIES],axis=2)
    b4=np.stack([comp4.loc[dec,[f+'__'+t for t in T]].to_numpy(float) for f in FAMILIES],axis=2)
    from v3_oof import stack_arrays
    p=stack_arrays(a3,a3,y);qv=stack_arrays(a3,b4,y)
    summary=pd.read_parquet(hist/'summary.parquet');state=pd.read_parquet(hist/'states.parquet')
    mNone=pd.read_parquet(hist/'mNone.parquet')
    idx=ix.append(dec)
    def s(regex):return summary.loc[idx].filter(regex='^('+regex+')_')
    def u(regex):return state.loc[idx].filter(regex='^('+regex+')_')
    # V309.intensity: conditional weights by median intensity split
    z309=qv.copy()
    cover=prior.loc[ix,'coverage'].to_numpy();ct=comp4.loc[dec,'coverage'].to_numpy()
    for j in range(4):
        cut=np.median(a3[:,j].mean(1))
        train=a3[:,j].mean(1)>cut;valid=b4[:,j].mean(1)>cut
        for k in (False,True):
            m=train==k
            if m.sum()>100:
                from src.loss_blend import select_weights
                from src.v3_blend import errors
                wj=np.linalg.lstsq(np.c_[a3[m,j],np.ones(m.sum())],y[m,j],rcond=None)[0] if False else None
                from v3_oof import weights as _w
                z309[valid==k,j]=b4[valid==k,j]@_w(y[m,j],a3[m,j])
    # feature blocks for corrections
    shrink=s('shrink');opp=s('opp');n=s('n');league=s('league')
    defense=(opp.to_numpy()*n.to_numpy()+10*league.to_numpy())/(n.to_numpy()+10)
    opp_block=pd.concat([shrink,pd.DataFrame(defense,index=idx),
                         mNone.loc[idx].filter(regex='^mNone_(g|c)_')],axis=1)
    atk=u('activity').filter(like='attack');dfns=u('activity').filter(like='allow')
    joint_block=pd.concat([atk,dfns],axis=1)
    tempo_block=s('tempo|league')
    models={}
    for name,block in (('V317',opp_block),('V321',joint_block),('V322',tempo_block)):
        xa=block.loc[ix].to_numpy(float);xb=block.loc[dec].to_numpy(float)
        keep=np.isfinite(xa).any(0)
        models[name]=correction(y,p,qv,xa[:,keep],xb[:,keep]) if keep.any() else qv.copy()
    models['V309']=z309

    print('[6/9] V417S1 stack on December',flush=True)
    outer3=pd.read_parquet(RES/'V403/outer_F3.parquet')
    x3=np.stack([outer3[[m+'__'+t for t in T]].to_numpy(float) for m in ('V309','V317','V321','V322')],axis=2)
    y3=h.loc[outer3.index,T].to_numpy(float)
    z4=np.stack([np.column_stack([models[m][:,j] for j in range(4)]) for m in ('V309','V317','V321','V322')],axis=1)
    z4=np.stack([models[m] for m in ('V309','V317','V321','V322')],axis=2)
    v417,w417=joint(y3,x3,z4,finite_difference_step=1e-5)

    print('[7/9] V509 empirical Bayes on December',flush=True)
    train_df=d.loc[d.availability_time<CUTOFF].copy()
    test_df=d.loc[d.is_core_match & (d.kickoff_utc>=CUTOFF) & (d.kickoff_utc<END)].copy()
    fams={}
    for family in ('goals','corners'):
        penalties,_=estimate_block_ridges(train_df,family)
        fams[family]=StructuralPoisson(ridge=20,max_iter=400,block_ridges=penalties).fit(train_df,family=family)
        print('  EB',family,'fitted',flush=True)
    eb=predict_structural_counts([fams['goals'],fams['corners']],test_df).loc[dec,T].to_numpy(float)
    v509=.9*v417+.1*eb

    print('[8/9] V508 dynamics + V508W + V517 GRU on December',flush=True)
    current=d.copy()
    priors=base
    evalmask=(current.is_core_match & (current.kickoff_utc>=CUTOFF)).to_numpy()
    opt=np.zeros((len(dec),4))
    for start_idx,family in ((0,'goals'),(2,'corners')):
        prepared=prepare(current,priors,family)
        historical=current.loc[current.kickoff_utc<CUTOFF].copy().reset_index(drop=True)
        hp=prepare(historical,priors.loc[historical.match_id],family)
        hm=((historical.availability_time<CUTOFF)&(historical.kickoff_utc>=CUTOFF-pd.Timedelta(days=730))).to_numpy()
        fitted_params,_=fit_prepared(hp,hm,season_reset=1.0)
        opt[:,start_idx:start_idx+2]=predict_prepared(prepared,fitted_params,1.)[evalmask]
        print('  GAS',family,'fitted',flush=True)
    v508w=.99*v509+.01*opt
    sequences=build_match_sequences(current,length=10)
    train_np=(current.availability_time<CUTOFF).to_numpy()
    train_ids=pd.Index(current.match_id[train_np])
    imp=SimpleImputer(strategy='median');scale=StandardScaler()
    X=scale.fit_transform(imp.fit_transform(priors.loc[train_ids]))
    V=scale.transform(imp.transform(priors.loc[dec]))
    yg=h.loc[train_ids,T].to_numpy(float)
    gru_model,loss=fit_sequence(X,sequences[train_np],yg,use_sequence=True,epochs=5,seed=42)
    gru=predict_sequence(gru_model,V,sequences[evalmask],use_sequence=True)
    v517=.9*v508w+.1*gru

    print('[9/9] V408R1/V409R1 branch retrains for December',flush=True)
    cfg3=read_config(root,'final')
    for w in cfg3['weights'].values():
        w.clear();w.update({'hist':1/3,'poisson_glm':1/3,'median':1/3})
    activity_block=state.filter(regex='^activity_').add_prefix('v4_')
    opponent_block=pd.concat([summary.filter(regex='^(shrink|opp|league)_').add_prefix('v4_'),
                              state.filter(regex='^activity_').add_prefix('v4s_')],axis=1)
    without_league=opponent_block.drop(columns=opponent_block.filter(regex='^v4_league_').columns)
    branch_pred={}
    for bname,(exp,variant,extra) in {'activity':('V408R1','activity',activity_block),
                                      'without_league':('V409R1','without_league',without_league)}.items():
        common=full.join(events).join(extra)
        goals=common.join(q).join(a)
        bfitted=predict(root,h,CUTOFF,pd.Series(dec,name='match_id'),common,goals,cfg3,components=True)
        prev=pd.read_parquet(RES/exp/'components'/variant/'F3.parquet')
        inner=prev.index[(h.loc[prev.index,'availability_time']<CUTOFF).to_numpy()]
        yb=h.loc[inner,T].to_numpy(float)
        train3=np.stack([prev.loc[inner,[f+'__'+t for t in T]].to_numpy(float) for f in FAMILIES],axis=2)
        outer4=np.stack([bfitted[f].loc[dec,T].to_numpy(float) for f in FAMILIES],axis=2)
        branch_pred[bname]=stack_arrays(train3,outer4,yb)
        print('  branch',bname,'done',flush=True)
    leader=.8*v517+.1*branch_pred['activity']+.1*branch_pred['without_league']

    print('metrics and registration',flush=True)
    truth=h.loc[dec,T]
    all_models={'leader':leader,'v517':v517,'v508w':v508w,'v509':v509,'v417s1':v417,'r11c':qv,
                'gru':gru,'eb':eb,'v508opt':opt}
    frame=truth.copy();frame['kickoff_utc']=h.loc[dec,'kickoff_utc']
    for name,pred in all_models.items():
        pred=np.asarray(pred,float)
        if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('Invalid predictions: '+name)
        for j,t in enumerate(T):frame[f'{name}__{t}']=pred[:,j]
    metrics={n:count_metrics(truth,frame[[n+'__'+t for t in T]].set_axis(T,axis=1)) for n in all_models}
    boots={pair:[paired_macro_bootstrap([frame],base=b,candidate=c,block_days=bd) for bd in (7,14,28)]
           for pair,(b,c) in {'leader_vs_v517':('v517','leader'),'leader_vs_r11c':('r11c','leader'),
                              'leader_vs_v417s1':('v417s1','leader')}.items()}
    frame.to_parquet(OUT/'predictions_december.parquet')
    report={'experiment_id':ID,'status':'completed','protocol':'docs/v603_protocol.md',
            'period':'December 2025 core (one-shot, period now fully spent)',
            'cutoff':'availability < 2025-12-01','rows':int(len(dec)),
            'leader':'V605.fixed_blend','controls':['V517.blend10','R11C.corrected (anchor q)'],
            'gru_loss':[float(x) for x in loss] if isinstance(loss,(list,tuple)) else float(loss),
            'metrics':metrics,'bootstrap':boots,
            'runtime_seconds':time.perf_counter()-tick}
    (OUT/'run_status.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')
    log=ROOT/'experiments/experiment_log.csv'
    with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
    if not any(row['experiment_id']==ID for row in rows):
        row=dict.fromkeys(fields,'')
        row.update(experiment_id=ID,hypothesis_id='V6-INDEPENDENT',status='completed',baseline_id='V605.fixed_blend',
                   data_version='V604 matches through 2026-01-01',train_cutoff='availability < 2025-12-01',
                   validation_folds='December 2025 (one-shot)',feature_set='frozen V605.fixed_blend full pipeline',
                   model='v6 stack',seed='42',fit_policy='frozen',runtime_seconds=round(time.perf_counter()-tick,3),
                   artifact=str(OUT/'run_status.json'),
                   notes='Independent December one-shot per docs/v603_protocol.md; metrics in run_status.json (not F1-F3 semantics); December fully spent after this run')
        with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
    subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
    print('V604 completed',flush=True)

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(parents=True,exist_ok=True);p=OUT/'run_status.json'
        p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V6-INDEPENDENT',status='failed',baseline_id='V605.fixed_blend',validation_folds='December 2025 (one-shot)',feature_set='frozen V605.fixed_blend full pipeline',model='v6 stack',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
