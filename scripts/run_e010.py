"""Recompute E010 development-key coverage, without labels or provider calls."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["match_id","kickoff_utc","league_id","league_name","league_country",
          "home_team_id","away_team_id","home_team_name","away_team_name"]
BIG5 = {"England":"Premier League","Spain":"LaLiga","France":"Ligue 1",
        "Italy":"Serie A","Germany":"Bundesliga"}


def profile(df):
    teams = pd.concat([df[["league_country",s+"_team_id",s+"_team_name"]].set_axis(
        ["country","id","name"],axis=1) for s in ("home","away")],ignore_index=True)
    teams["key"] = teams.name.fillna("").map(lambda v: "".join(
        c for c in unicodedata.normalize("NFKD",v.casefold()) if c.isalnum()))
    named = teams[teams.key.ne("") & teams.country.notna()]
    conflicts = named.groupby(["country","key"]).id.transform("nunique").gt(1)
    return dict(matches=len(df),teams=int(teams.id.nunique()),countries=int(df.league_country.nunique()),
                leagues=int(df.league_id.nunique()),missing_team_keys=len(teams)-len(named),
                ambiguous_team_rows=int(conflicts.sum()),
                ambiguous_names=int(named.loc[conflicts,["country","key"]].drop_duplicates().shape[0]),
                big5={k:int(((df.league_country==k)&(df.league_name==v)).sum()) for k,v in BIG5.items()})


def main():
    exp=ROOT/"experiments"
    folds=json.loads((ROOT/"configs/e005.json").read_text())["folds"]
    parts=[]
    report=dict(experiment_id="E010",status="blocked_source",baseline="R11B",
                audit="docs/external_sources_e010.md",external_coverage=None,folds={})
    for f in folds:
        d=pd.read_parquet(ROOT/"data/core_matches.parquet",columns=FIELDS,
            filters=[("kickoff_utc",">=",pd.Timestamp(f["start"])),("kickoff_utc","<",pd.Timestamp(f["end"]))])
        ref=pd.read_parquet(exp/"results/R11"/(f["id"]+".parquet"),columns=["kickoff_utc"])
        pd.testing.assert_series_equal(d.set_index("match_id").kickoff_utc.sort_index(),ref.kickoff_utc.sort_index())
        parts.append(d)
        report["folds"][f["id"]]=profile(d)
    df=pd.concat(parts,ignore_index=True)
    assert df.match_id.is_unique
    report["total"]=profile(df)
    report["keys_sha256"]=hashlib.sha256(pd.util.hash_pandas_object(df,index=False).values.tobytes()).hexdigest()
    path=exp/"results/E010/run_status.json"
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(report,indent=2)+"\n")
    log=exp/"experiment_log.csv"
    with log.open(newline="") as f:
        reader=csv.DictReader(f)
        rows=list(reader)
    row,=[r for r in rows if r["experiment_id"]=="E010"]
    assert row["status"]=="blocked_source" and not row["mae_home_goals"]
    row.update(baseline_id="R11B.without_catboost",validation_folds="F1-F3",model="source audit",
        train_cutoff="no fit",data_version=report["keys_sha256"],artifact="experiments/results/E010/run_status.json",
        notes="No verified pre-kickoff snapshot and linkage. See docs/external_sources_e010.md")
    lines=log.read_bytes().splitlines(keepends=True)
    import io
    buf=io.StringIO()
    csv.DictWriter(buf,fieldnames=reader.fieldnames).writerow(row)
    tmp=log.with_suffix(".tmp")
    tmp.write_bytes(b"".join(buf.getvalue().encode() if l.startswith(b"E010,") else l for l in lines))
    tmp.replace(log)
    subprocess.run([sys.executable,ROOT/"scripts/update_metrics_summary.py"],check=True)
    print(report["total"])


if __name__=="__main__":
    main()
