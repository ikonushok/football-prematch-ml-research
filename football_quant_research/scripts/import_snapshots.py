"""Offline The Odds API historical soccer totals adapter."""
import argparse
import json
import re
import unicodedata
from pathlib import Path
import pandas as pd
from src.quant import ROOT, RESULTS, TIME, ID, KEY, require, utc, read

def norm(name):
    value = unicodedata.normalize("NFKD", name.casefold())
    return re.sub(r"[\W_]+", " ", "".join(c for c in value if not unicodedata.combining(c))).strip()

def fixtures():
    games = pd.concat([read(RESULTS/"R11C"/f"F{i}.parquet")[[ID,TIME]] for i in (1,2,3)])
    core = pd.read_parquet(ROOT/"data/core_matches.parquet",
                           columns=[ID,"home_team_name","away_team_name","league_name","league_country"])
    core[ID] = core[ID].astype(str)
    games = games.merge(core,on=ID,validate="1:1",how="left")
    games[TIME] = utc(games[TIME])
    return games

def convert(games, sources, book, aliases):
    lookup = {}
    for row in games.itertuples():
        key = (row.kickoff_utc,norm(row.home_team_name),norm(row.away_team_name))
        lookup.setdefault(key,[]).append(row.match_id)
    rows, audit = [], []
    for source in sources:
        snap = json.loads(source.read_text())
        stamp = pd.Timestamp(snap["timestamp"])
        require(stamp.tzinfo is not None, "Missing snapshot timezone")
        for event in snap["data"] if isinstance(snap["data"],list) else [snap["data"]]:
            sport = event["sport_key"]
            require(sport.startswith("soccer_"), "Expected soccer")
            start = pd.Timestamp(event["commence_time"])
            require(start.tzinfo is not None, "Missing kickoff timezone")
            names = [event[k+"_team"] for k in ("home","away")]
            teams = aliases.get(sport,{})
            ids = lookup.get((start,*[norm(teams.get(n,n)) for n in names]),[])
            status = "late" if stamp>=start else "unmatched" if not ids else "ambiguous" if len(ids)>1 else "no_price"
            before = len(rows)
            if status=="no_price":
                for b in event["bookmakers"]:
                    if b["key"]!=book:
                        continue
                    for m in b["markets"]:
                        if m["key"]!="totals":
                            continue
                        for obj in (b,m):
                            if obj.get("last_update"):
                                require(pd.Timestamp(obj["last_update"])<=stamp,"Future update")
                        pairs = {}
                        for o in m["outcomes"]:
                            line = float(o["point"])
                            if line%1!=.5 or line<0:
                                continue
                            side = o["name"].lower()
                            pair = pairs.setdefault(line,{})
                            require(side in ("over","under") and side not in pair,"Invalid pair")
                            pair[side] = float(o["price"])
                        for line,pair in pairs.items():
                            if len(pair)==2:
                                require(all(1<v<float("inf") for v in pair.values()),"Expected decimal odds")
                                rows.append(dict(match_id=ids[0],quote_utc=stamp,market="goals",line=line,**pair))
                if len(rows)>before:
                    status="matched"
            audit.append(dict(source=source.name,event=event["id"],sport=sport,home=names[0],away=names[1],
                              kickoff_utc=start,status=status,match_id=ids[0] if len(ids)==1 else None))
    prices = pd.DataFrame(rows,columns=[*KEY,"quote_utc","over","under"]).drop_duplicates()
    require(not prices.duplicated(KEY+["quote_utc"]).any(),"Conflicting snapshots")
    return prices,pd.DataFrame(audit)

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--book",required=True)
    p.add_argument("--aliases",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    require(not a.out.resolve().is_relative_to(ROOT),"Keep prices outside the project")
    mapping = json.loads(a.aliases.read_text()) if a.aliases else {}
    prices,audit = convert(fixtures(),sorted(a.folder.glob("*.json")),a.book,mapping)
    require(len(audit)>0,"No events")
    a.out.mkdir(parents=True,exist_ok=False)
    audit.to_csv(a.out/"matching.csv",index=False)
    prices.to_csv(a.out/"prices.csv",index=False)
    print(audit.status.value_counts(),len(prices),"prices")
