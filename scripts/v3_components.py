"""Chronological component forecasts. V302 matrices only."""
from run_r11c import *
from run_v301 import digest
from src.event_inventory import code_totals

results=Path('experiments/results')
cache=results/'V302'
T=list(TARGETS)
starts=pd.date_range('2024-12-01',periods=4,freq='3MS')


def build(mode):
    tick=time.perf_counter()
    report=json.loads((cache/'run_status.json').read_text())
    out=results/('V304' if mode.startswith('delay') else 'V305' if mode in ('ratings','dynamic','context','statistics') else 'V303')/mode
    out.mkdir(parents=True,exist_ok=True)
    d=pd.read_parquet(cache/'matches.parquet')
    assert digest(cache/'matches.parquet')==report['matches']
    if mode=='delay24':
        d['availability_time']=d.kickoff_utc+pd.Timedelta(hours=24)
    h=d.set_index('match_id')
    base=build_base(d)
    groups=blocks(d,base,read_config(root,'e016'),read_config(root,'e015')['variants']['step08_half180'])
    name={'dynamic':'BPSC','context':'BPSD','statistics':'BDC','delayStats':'BPSDC24'}.get(mode,'BPSDC')
    full=design(groups,name)
    if mode!='ratings':
        full=full.join(list(ratings(d)[0].values()))
    stats=d.copy()
    if mode=='delayStats':
        stats.availability_time=stats.kickoff_utc+pd.Timedelta(hours=24)
    q,a=goal_blocks(stats,groups['S24' if mode=='delayStats' else 'S'])
    if mode=='delayEvents':
        d=d.copy()
        d.availability_time=d.kickoff_utc+pd.Timedelta(hours=24)
    assert digest(cache/'feed1.npz')==report['feeds']['1']['cache']
    m=sparse.load_npz(cache/'feed1.npz')
    cfg=read_config(root,'final')
    if mode=='full':
        for w in cfg['weights'].values():
            w.update({k:.25 for k in ('hist','poisson_glm','catboost','median')})
    for i,start in enumerate(starts):
        idx=h.index[h.is_core_match & (h.kickoff_utc>=start)&(h.kickoff_utc<start+pd.DateOffset(months=3))]
        ids=pd.Series(idx,name='match_id')
        x=full if mode in ('noFeed','plain') else full.join(frequencies(m,d,d.availability_time<start))
        g=x if mode in ('statistics','freq','plain') else x.join(q).join(a)
        if mode in ('freq','plain'):
            from src.loss_blend import forecast
            parts={'hist':forecast({'goals':g,'corners':x},h,start,idx,read_config(root,'e011_protocol')['model'],'poisson')}
        else:
            parts=predict(root,h,start,ids,x,g,cfg,components=True)
        frame=pd.concat([p.add_prefix(n+'__') for n,p in parts.items()],axis=1)
        frame['coverage']=groups['P'].loc[idx].fillna(0).min(axis=1)>0
        frame.to_parquet(out/f'F{i}.parquet')
        print(mode,i,len(frame),flush=True)
    (out/'runtime.json').write_text(json.dumps(time.perf_counter()-tick))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        build(mode)
