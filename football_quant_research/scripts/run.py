"""Offline quant research CLI. Run with python -m scripts.run from this folder."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from src.quant import RESULTS, TARGETS, TIME, ID, KEY, load, read, require, quotes, simulate, summary, thresholds

def catalog():
    for path in sorted(RESULTS.glob("*/F1.parquet")):
        files = [path.with_name(f"F{i}.parquet") for i in range(1,4)]
        if all(f.exists() for f in files):
            names = set.intersection(*(set(pq.read_schema(f).names) for f in files))
            suffix = "__home_goals_90"
            variants = sorted(n[:-len(suffix)] for n in names if n.endswith(suffix)
                              and all(n[:-len(suffix)]+"__"+t+"_90" in names for t in TARGETS))
            if variants:
                print(path.parent.name, *variants)

def demo():
    d = pd.DataFrame({ID:["a","b","c"],TIME:pd.date_range("2025-03-01",periods=3,tz="UTC"),
                      "fold":"demo","home_goals":[2.,2.,.5],"away_goals":[2.,2.,.5],
                      "home_goals_90":[2,0,0],"away_goals_90":[1,1,1]})
    q = pd.DataFrame({ID:d[ID],"quote_utc":d[TIME]-pd.Timedelta(minutes=2),
                      "market":"goals","line":2.5,"over":2.,"under":2.})
    return d,q

def run(a):
    if a.list:
        return catalog()
    require(a.out is not None, "Specify a new --out directory")
    sources = [Path(__file__),Path(__file__).parents[1]/"src/quant.py"]
    if a.demo:
        require(not (a.models or a.prices or a.outcomes or a.template), "Demo is isolated")
        d,prices = demo()
        models = {"synthetic":d}
    else:
        require(a.models and (a.prices or a.template or a.thresholds), "Choose models and --prices, --thresholds or --template")
        models = {s:load(s,a.outcomes) for s in a.models}
        d = next(iter(models.values()))
        for s,m in models.items():
            cols = [ID,TIME,*[t+"_90" for t in TARGETS]]
            require(m[cols].equals(d[cols]), "Mismatched matches or outcomes: "+s)
            if Path(s).is_file():
                sources.append(Path(s))
            else:
                sources.extend(RESULTS/s.split(":")[0]/f"F{i}.parquet" for i in range(1,4))
        if a.thresholds:
            result = pd.concat([thresholds(m,a.fee).assign(model=s) for s,m in models.items()])
            a.out.mkdir(parents=True,exist_ok=False)
            result.to_csv(a.out/"thresholds.csv",index=False)
            print(len(result),"model thresholds, no historical profit")
            return
        if a.template:
            a.out.mkdir(parents=True,exist_ok=False)
            pd.concat([d[[ID,TIME]].assign(market=t,line=k,quote_utc="",over="",under="")
                       for t,k in [("goals",2.5),("corners",9.5)]]).to_csv(a.out/"prices.csv",index=False)
            print(len(d),"matches. Empty prices only.")
            return
        prices = read(a.prices)
        sources.append(a.prices)
        if a.outcomes:
            sources.append(a.outcomes)
    tables, rows = [], []
    for model,frame in models.items():
        snapshots = quotes(frame,prices,a.minutes,a.age)
        ledger = simulate(snapshots,a.stake,a.edge,a.fee)
        common = [*KEY,"quote_utc"]
        if tables:
            require(ledger[common].reset_index(drop=True).equals(tables[0][common].reset_index(drop=True)),
                    "Different eligible quotes across models")
        ledger.insert(0,"model",model)
        tables.append(ledger)
        for group,part in [("all",ledger),*ledger.groupby("fold"),*ledger.groupby("market")]:
            rows.append(dict(model=model,group=group,input_matches=len(frame),**summary(part)))
    report = pd.DataFrame(rows)
    manifest = dict(mode="synthetic" if a.demo else "historical_simulation",
                    parameters=vars(a),quote_rows=len(prices),
                    sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    a.out.mkdir(parents=True,exist_ok=False)
    report.to_csv(a.out/"summary.csv",index=False)
    pd.concat(tables).to_csv(a.out/"ledger.csv",index=False)
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str))
    print(manifest["mode"])
    print(report[["model","group","matches","bets","unsettled","turnover","profit","roi","drawdown"]].to_string(index=False))

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="*",help="EXPERIMENT:variant or file.csv/parquet")
    mode = p.add_mutually_exclusive_group()
    for flag in ["list","demo","template","thresholds"]:
        mode.add_argument("--"+flag,action="store_true")
    mode.add_argument("--prices",type=Path)
    p.add_argument("--outcomes",type=Path)
    p.add_argument("--out",type=Path)
    for name,value in dict(stake=1.,edge=0.,fee=0.,minutes=0,age=60).items():
        p.add_argument("--"+name,type=type(value),default=value)
    try:
        run(p.parse_args())
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))
