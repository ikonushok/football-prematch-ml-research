"""Register corrected development estimate and close the reproducibility gates."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
results=Path("experiments/results")


def read(path):
    return json.loads(path.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def register(key,report,label,reference,folds):
    path=results/key/"run_status.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    log=Path("experiments/experiment_log.csv")
    with log.open(newline="") as f:
        reader=csv.DictReader(f)
        if any(r["experiment_id"]==key for r in reader):
            raise ValueError("Duplicate registration")
    row=dict(experiment_id=key,hypothesis_id="H22" if key=="R11C" else "validation",
             baseline_id=reference,validation_folds=folds,feature_set=label,status=report["status"],
             model="R11C",seed=42,fit_policy="frozen",data_version="core/open/feed1",
             train_cutoff="availability < cutoff",artifact=str(path),runtime_seconds=report.get("runtime_seconds",""))
    if key=="R11C":
        for k in reader.fieldnames[12:22]:
            metric=k.replace("mae_","MAE_").replace("poisson_dev_","deviance_")
            if "total" not in k:
                metric+="_90"
            row[k]=sum(m["corrected"][metric]["value"] for m in report["metrics"].values())/3
    with log.open("a",newline="") as f:
        csv.DictWriter(f,fieldnames=reader.fieldnames).writerow(row)
    subprocess.run([sys.executable,"scripts/update_metrics_summary.py"],check=True)


def corrected():
    import pandas as pd
    from src.count_metrics import TARGETS
    from src.research_diagnostics import paired_macro_bootstrap
    r=read(results/"R11C/run_status.json")
    frames=[]
    for fid in ("F1","F2","F3"):
        frame=pd.read_parquet(results/f"R11C/{fid}.parquet")
        ref=pd.read_parquet(results/f"R04/{fid}.parquet").loc[frame.index]
        pd.testing.assert_frame_equal(frame[[*TARGETS,"kickoff_utc"]],ref[[*TARGETS,"kickoff_utc"]],check_dtype=False)
        for t in TARGETS:
            frame["reference__"+t]=ref["full_plus_all__"+t]
        frames.append(frame)
    r["vs_old_gate"]=r["bootstrap"]
    r["bootstrap"]={"corrected":[paired_macro_bootstrap(frames,base="reference",candidate="corrected",block_days=b) for b in (7,14,28)]}
    print(r["bootstrap"]["corrected"][0])
    register("R11C",r,"R11B with corrected Feed1 timestamps","R04.full_plus_all","F1-F3")


def fingerprint():
    paths=[*Path("src").glob("*.py"),Path("requirements.txt"),Path("scripts/run_e030.py"),
           *[Path("configs",s+".json") for s in ("e030","final","e011_protocol","e015","e016")],
           *[Path("data",s+".parquet") for s in ("open_matches","core_matches","feed1_events")],
           results/"R11C/F3.parquet",results/"R11C/run_status.json",results/"E029C/run_status.json"]
    return {str(p):digest(p) for p in paths}


def check():
    assert read(results/"E029C/run_status.json")["passed"]
    folder=results/"E030"
    folder.mkdir(exist_ok=True)
    hashes=fingerprint()
    (folder/"fingerprint.json").write_text(json.dumps(hashes,indent=2)+"\n")
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_final_solution.py"],check=True)
    runs=[]
    for label in ("first","second"):
        subprocess.run([sys.executable,"scripts/run_e030.py",label],check=True)
        runs.append(read(folder/(label+".json")))
    assert runs[0]["sha256"]==runs[1]["sha256"] and hashes==fingerprint()
    report=dict(experiment_id="E030",status="completed",runs=runs,synthetic_contract="passed",
                runtime_seconds=sum(r["seconds"] for r in runs),fingerprint="fingerprint.json",
                scope="F3 replay, not employer spring",python=sys.version,parameters=read(Path("configs/final.json")))
    register("E030",report,"Offline F3 replay x2 and synthetic schema","R11C.corrected","F3 replay")


def review():
    assert read(results/"E030/run_status.json")["status"]=="completed"
    original=Path("notebooks/take_home.ipynb")
    old=read(results/"E000/run_status.json")
    assert old["status"]=="completed" and digest(original)==old["original_notebook_sha256"]
    assert any("final = fit(M)" in "".join(c["source"]) for c in read(original)["cells"])
    report=dict(experiment_id="E031",status="not_applicable_no_independent_holdout",
        reason="E000 ran the original fit(M) including Jan-Feb 2026. Independent status cannot be established. No H2 evaluation.",
        evidence=["experiments/results/E000/run_status.json","notebooks/take_home.ipynb","docs/research_report.md"],
        baseline_sha256=digest(original),h2_scored=False)
    register("E031",report,"H2 independence review","R11C.corrected","none")


if __name__=="__main__":
    {"corrected":corrected,"check":check,"review":review}[sys.argv[1]]()
