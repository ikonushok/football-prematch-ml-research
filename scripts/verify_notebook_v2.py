"""Exercise unchanged notebook cells on a disposable synthetic spring."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.final_solution import validate_output, TARGETS


def verify():
    notebook=root/"notebooks/final_solution_v2.ipynb"
    nb=json.loads(notebook.read_text())
    code="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for name in ("src","configs"):
            shutil.copytree(root/name,work/name,ignore=shutil.ignore_patterns("__pycache__"))
        folder=work/"data/spring"
        folder.mkdir(parents=True)
        for name in ("core_matches","open_matches","feed1_events"):
            path=root/"data"/(name+".parquet")
            (work/"data"/path.name).symlink_to(path)
        # Замороженные кэши метавесов v6 (src/v6_release.FROZEN_CACHES) нужны этапам 5/9 и 9/9.
        for rel in ("V303/full/F3.parquet","V403/outer_F3.parquet",
                    "V408R1/components/activity/F3.parquet",
                    "V409R1/components/without_league/F3.parquet"):
            dst=work/"experiments/results"/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.symlink_to(root/"experiments/results"/rel)
        i=np.arange(180,dtype="int64")
        x=pd.DataFrame(dict(match_id=i+900000000,league_id=90000001,season_id=90000001,
                            home_team_id=90000001+i%10,away_team_id=90000001+(i+3)%10,
                            kickoff_utc=pd.Timestamp("2026-03-01")+pd.to_timedelta(i//2,unit="D")))
        rng=np.random.default_rng(42)
        for t in TARGETS:
            x[t]=rng.poisson(2,len(i))
        for key in ("xg","shots","sot","poss","bigc"):
            for side in ("h","a"):
                x[key+"_"+side]=rng.integers(1,10,len(i))
        x.to_parquet(folder/"open_matches.parquet",index=False)
        x.iloc[::2].to_parquet(folder/"core_matches.parquet",index=False)
        pd.DataFrame(dict(match_id=x.match_id,event="event1",
                          event_time=x.kickoff_utc+pd.Timedelta(minutes=30))).to_parquet(folder/"feed1_events.parquet")
        (work/"notebooks").mkdir()
        runs=[]
        for cwd in (work,work/"notebooks"):
            tick=time.perf_counter()
            subprocess.run([sys.executable,"-c",code],cwd=cwd,check=True,timeout=21600)
            path=work/"predictions_spring.parquet"
            validate_output(pd.read_parquet(path),x.iloc[::2].match_id)
            runs.append(dict(seconds=time.perf_counter()-tick,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            path.unlink()
            print(runs[-1],flush=True)
        assert runs[0]["sha256"]==runs[1]["sha256"]
        result=dict(scope="Full training history and 90 synthetic core fixtures. Fresh Python processes, unchanged cells, no Jupyter server.",
                    runs=runs,notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest())
        (root/"experiments/results/E030/notebook_check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    verify()
