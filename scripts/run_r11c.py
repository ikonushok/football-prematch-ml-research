"""Re-estimate R11B after timestamp correction using strictly gated events."""
import os,sys,time,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="4"
from src.final_solution import *
from src.target_ensemble import weights
from src.count_metrics import count_metrics
from src.research_diagnostics import paired_macro_bootstrap
from src.quarter_search import inner_ids

def folds(on_matrix=None):
    cfg=read_config(root,"final")
    filt=[("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
    opened,core=[pd.read_parquet(f"data/{s}_matches.parquet",filters=filt) for s in ("open","core")]
    d=attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3).reset_index(drop=True)
    h=d.set_index("match_id")
    base=build_base(d)
    matrix=event_matrix([Path("data/feed1_events.parquet")],d)
    if on_matrix is not None:
        on_matrix(matrix,d)
    groups=blocks(d,base,read_config(root,"e016"),read_config(root,"e015")["variants"]["step08_half180"])
    full=design(groups,"BPSDC").join(list(ratings(d)[0].values()))
    q,a=goal_blocks(d,groups["S"])
    previous=None
    for i,start in enumerate(pd.date_range("2024-12-01",periods=4,freq="3MS")):
        end=start+pd.DateOffset(months=3)
        ids=core.loc[(core.kickoff_utc>=start)&(core.kickoff_utc<end),"match_id"].reset_index(drop=True)
        train=d.availability_time<start
        features=frequencies(matrix,d,train)
        common=full.join(features)
        parts=predict(root,h,start,ids,common,common.join(q).join(a),cfg,components=True)
        if i:
            fid=f"F{i}"
            months=inner_ids(h,start)
            idx=months[0].append(months[1:])
            truth=h.loc[ids,list(TARGETS)]
            frame=h.loc[ids,[*TARGETS,"kickoff_utc"]].copy()
            selection={}
            for t in TARGETS:
                x=np.column_stack([p.loc[idx,t] for p in previous.values()])
                w=weights(h.loc[idx,t].to_numpy(float),x)
                selection[t]=dict(zip(parts,w.tolist()))
                frame["corrected__"+t]=np.column_stack([p[t] for p in parts.values()])@w
            yield fid, frame, selection, features.columns.tolist(), d, start
        previous=parts


def run():
    tick=time.perf_counter()
    out=Path("experiments/results/R11C")
    out.mkdir(exist_ok=True)
    def compare(matrix,d):
        nonlocal diff
        old=sparse.load_npz("experiments/results/E019/cache/feed1.npz")
        diff=old.sum(axis=1).A1-matrix.sum(axis=1).A1
        assert min(diff)>=0
        print("Filtered",diff.sum(),flush=True)
    diff=None
    frames=[];metrics={};selection={}
    for fid,frame,selected,_,_,_ in folds(compare):
        ids=frame.index
        truth=frame[list(TARGETS)]
        selection[fid]=selected
        oldframe=pd.read_parquet(f"experiments/results/R11/{fid}.parquet").loc[ids]
        pd.testing.assert_frame_equal(oldframe[list(TARGETS)],truth,check_dtype=False)
        for t in TARGETS:
            frame["leader__"+t]=oldframe["without_catboost__"+t]
        metrics[fid]={n:count_metrics(truth,frame[[n+"__"+t for t in TARGETS]].set_axis(TARGETS,axis=1)) for n in ("leader","corrected")}
        frame.to_parquet(out/f"{fid}.parquet")
        frames.append(frame)
    boot=[paired_macro_bootstrap(frames,base="leader",candidate="corrected",block_days=b) for b in (7,14,28)]
    report=dict(experiment_id="R11C",winner="corrected",status="completed",metrics=metrics,selection=selection,bootstrap={"corrected":boot},removed=int(diff.sum()),affected=int((diff>0).sum()),runtime_seconds=time.perf_counter()-tick)
    (out/"run_status.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    cfg=read_config(root,"final")
    cfg["weights"]=selection["F3"]
    cfg["model"]="R11C"
    Path("configs/final.json").write_text(json.dumps(cfg,indent=2)+"\n")
    print(boot[0])
if __name__=="__main__":run()
