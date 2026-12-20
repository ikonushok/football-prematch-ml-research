"""Reproduce the locked V321 F3 variant from raw files and frozen parameters."""
from v3_history import observations
from run_r11c import *
from src.v3_strength import states
import tempfile,resource
from run_v301 import digest

out=Path('experiments/results/V335')


def lock():
    from v3_features import anchor,inner,component,table,h,T,correction,reference
    ix=inner(3)
    idx=component(3).index
    y=h.loc[ix,T].values
    p,q=anchor(3,ix,idx,y)
    x=table('states').filter(regex='^activity_')
    config=dict(model='V321.joint',cutoff='2025-09-01',base='R11C.corrected',
                columns=x.filter(like='attack').columns.tolist()+x.filter(like='allow').columns.tolist())
    x=x[config['columns']]
    z=correction(y,p,q,x.loc[ix].to_numpy(float),x.loc[idx].to_numpy(float),export=config)
    np.testing.assert_allclose(z,reference(3,'V321.joint').loc[idx],rtol=0,atol=1e-8)
    (out/'lock.json').write_text(json.dumps(config,indent=2))


def replay(label):
    start=time.perf_counter()
    cfg=json.loads((out/'lock.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'configs').symlink_to(root/'configs')
        (folder/'data').mkdir()
        for f in ('open_matches','core_matches','feed1_events'):
            if label=='outage' and f=='feed1_events':
                continue
            path=Path('data')/(f+'.parquet')
            (folder/path).symlink_to(root/path)
        pred,ids=solve(folder,replay=True)
    filters=[('kickoff_utc','<',pd.Timestamp('2025-12-01'))]
    d=attach_fixed_result_availability(build_canonical_matches(*[
        pd.read_parquet('data/'+f+'_matches.parquet',filters=filters) for f in ('open','core')])).reset_index(drop=True)
    features=states(d,observations(d)).loc[ids,cfg['columns']].to_numpy(float)
    features=((features-cfg['mean'])/cfg['scale']).clip(-4,4)
    pred[OUTPUT[1:]]=pred[OUTPUT[1:]].values*np.exp((features@np.array(cfg['beta']).T).clip(-.25,.25))
    path=out/(label+'.parquet')
    write_predictions(pred,ids,path)
    sec=time.perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    ref=pd.read_parquet('experiments/results/V321/F3.parquet').loc[ids]
    p=pred.set_index('match_id').set_axis(TARGETS,axis=1)
    delta=float(np.max(abs(p.values-ref[['joint__'+t for t in TARGETS]].values)))
    if label!='outage':
        assert delta<1e-8
    stats=dict(seconds=sec,bytes=rss,rows=len(p),delta=delta,sha256=digest(path),
               metrics=count_metrics(ref[list(TARGETS)],p))
    print(label,sec,rss,delta,flush=True)
    (out/(label+'.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    if sys.argv[1]=='lock':
        lock()
    else:
        replay(sys.argv[1])
