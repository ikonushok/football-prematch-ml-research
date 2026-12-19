"""Reproduce E013 from its fixed rich feature cache under the R01 protocol."""
import os
import sys
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0,str(root))
import numpy as np
import pandas as pd
from src.canonical_matches import build_canonical_matches
from src.availability import attach_fixed_result_availability
from src.poisson_gbdt import fit_poisson_gbdt_models, predict_poisson_gbdt_models
from src.count_metrics import TARGETS
from src.team_elo import build_team_elo
from src.team_ewma import build_team_ewma

out = Path("experiments/results/E012R01")
filters = [("kickoff_utc","<",pd.Timestamp("2025-12-01"))]
core, opened = [pd.read_parquet(f"data/{s}_matches.parquet",filters=filters) for s in ("core","open")]
d = attach_fixed_result_availability(build_canonical_matches(opened,core),delay_hours=3)
h = d.set_index("match_id")
x = pd.read_parquet("experiments/results/E021/cache/base.parquet")
assert x.index.is_unique and set(x.index)==set(h.index)
for block in (build_team_elo(d)["elo_margin"],build_team_ewma(d,x,half_lives=(90,))[90]):
    pd.testing.assert_frame_equal(x.loc[block.index,block.columns],block)
params = json.load(open("configs/e011_protocol.json"))["model"]
diff = {}
for fold in json.load(open("configs/e005.json"))["folds"]:
    fid = fold["id"]
    ids = h.index[h.availability_time < pd.Timestamp(fold["start"])]
    old = pd.read_parquet(f"experiments/results/E013/{fid}.parquet")
    assert not ids.intersection(old.index).size
    models, cols = fit_poisson_gbdt_models(x.loc[ids].reset_index(),h.loc[ids,list(TARGETS)],feature_columns=list(x.columns),**params)
    p = predict_poisson_gbdt_models(models,x.loc[old.index].reset_index(),feature_columns=cols)
    diff[fid] = max(float((p[t]-old[f"elo_margin__{t}"]).abs().max()) for t in TARGETS)
    print(fid,diff[fid],flush=True)
(out/"control_replay.json").write_text(json.dumps(diff,indent=2)+"\n")
