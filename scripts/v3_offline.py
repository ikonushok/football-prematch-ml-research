"""Fresh F3 standalone run with an isolated employer-style input directory."""
import resource,tempfile
from run_v303 import *
from src.final_solution import solve,write_predictions


def offline(name,label):
    tick=time.perf_counter()
    out=results/'V335'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'data').mkdir()
        (folder/'configs').mkdir()
        for f in Path('configs').glob('*.json'):
            (folder/f).write_bytes(f.read_bytes())
        for file in ['open_matches','core_matches']+(['feed1_events'] if name=='full' else []):
            path=Path('data')/(file+'.parquet')
            (folder/path).symlink_to(path.resolve())
        if name=='noFeed':
            sel=json.loads((results/'V303/run_status.json').read_text())['selection']['3'][name]
            cfg=read_config(root,'final')
            cfg['weights']=sel
            (folder/'configs/final.json').write_text(json.dumps(cfg))
        pred,ids=solve(folder,replay=True,reserve=name=='reserve')
        dest=out/(label+'.parquet')
        write_predictions(pred,ids,dest)
        seconds=time.perf_counter()-tick
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        report=dict(seconds=seconds,bytes=rss,rows=len(pred),sha256=digest(dest),mode=name)
        if name in ('full','noFeed'):
            ref=reference(3,'V303.noFeed' if name=='noFeed' else 'R11C.corrected')
            delta=abs(pred.set_index('match_id').loc[ref.index].values-ref.values).max()
            report['delta']=float(delta)
        truth=h.loc[ids,T]
        report['metrics']=count_metrics(truth,pred.set_index('match_id').set_axis(T,axis=1))
        (out/(label+'.json')).write_text(json.dumps(report,indent=2))
        print(label,seconds,rss,report.get('delta'),flush=True)


if __name__=='__main__':
    offline(*sys.argv[1:])
