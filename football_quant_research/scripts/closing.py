"""Exploratory closing-price comparison only. No simulated quote timestamps."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from scripts.import_snapshots import fixtures, norm
from src.quant import ID,TIME,ROOT,RESULTS,load,require,simulate,summary

MODELS = ['E011:E001','E011:E003','E011:E009','E013:elo_margin','R04:full_plus_all','R11C:corrected']
EDGES = [0,.03,.05]
LEAGUES = {'SP1':('Spain','LaLiga'),'SP2':('Spain','LaLiga 2'),'I1':('Italy','Serie A'),
           'D1':('Germany','Bundesliga'),'F1':('France','Ligue 1')}
ALIASES = dict(line.split('=') for line in """Alaves=Deportivo Alaves
Ath Bilbao=Athletic Club
Ath Madrid=Atletico Madrid
Barcelona=FC Barcelona
Betis=Real Betis
Celta=Celta Vigo
Espanol=Espanyol
Girona=Girona FC
Las Palmas=UD Las Palmas
Sociedad=Real Sociedad
Valladolid=Real Valladolid
Vallecano=Rayo Vallecano
Albacete=Albacete Balompie
Burgos=Burgos Club de Futbol
Cartagena=FC Cartagena
Castellon=CD Castellon
Eldense=CD Eldense
Ferrol=Racing de Ferrol
La Coruna=Deportivo de A Coruna
Levante=Levante UD
Malaga=Malaga CF
Oviedo=Real Oviedo
Santander=Real Racing Club
Sp Gijon=Sporting Gijon
Tenerife=CD Tenerife
Zaragoza=Real Zaragoza
Milan=AC Milan
Napoli=SSC Napoli
Roma=AS Roma
Verona=Hellas Verona
Augsburg=FC Augsburg
Bayern Munich=FC Bayern Munchen
Bochum=VfL Bochum 1848
Dortmund=Borussia Dortmund
Ein Frankfurt=Eintracht Frankfurt
Freiburg=SC Freiburg
Heidenheim=1. FC Heidenheim
Hoffenheim=TSG Hoffenheim
Leverkusen=Bayer 04 Leverkusen
M'gladbach=Borussia M'gladbach
Mainz=1. FSV Mainz 05
St Pauli=FC St. Pauli
Stuttgart=VfB Stuttgart
Union Berlin=1. FC Union Berlin
Werder Bremen=SV Werder Bremen
Wolfsburg=VfL Wolfsburg
Brest=Stade Brestois
Lens=RC Lens
Lyon=Olympique Lyonnais
Marseille=Olympique de Marseille
Monaco=AS Monaco
Paris SG=Paris Saint-Germain
Reims=Stade de Reims
Rennes=Stade Rennais
St Etienne=Saint-Etienne
Strasbourg=RC Strasbourg""".splitlines())

def read_market(file):
    d=pd.read_csv(file,encoding='utf-8-sig',usecols=['Div','Date','Time','HomeTeam','AwayTeam',
        'B365C>2.5','B365C<2.5','FTHG','FTAG']).dropna(subset=['Div']).copy()
    require(d.Div.isin(LEAGUES).all(),'Unsupported league')
    day=pd.to_datetime(d.Date,dayfirst=True)
    d=d[(day>='2025-03-01') & (day<'2025-12-01')].copy()
    local=pd.to_datetime(d.Date+' '+d.Time,dayfirst=True)
    d[TIME]=local.dt.tz_localize('Europe/London').dt.tz_convert('UTC').astype('datetime64[ns, UTC]')
    for side in ['HomeTeam','AwayTeam']:
        d[side]=d[side].map(lambda x:norm(ALIASES.get(x,x)))
    return d.rename(columns={'B365C>2.5':'over','B365C<2.5':'under'})

def match(games,market):
    keys=['Div',TIME,'HomeTeam','AwayTeam']
    lookup={v:k for k,v in LEAGUES.items()}
    d=games.copy()
    d['Div']=[lookup.get(pair) for pair in zip(d.league_country,d.league_name)]
    d=d[d.Div.notna()].copy()
    d[TIME]=d[TIME].astype('datetime64[ns, UTC]')
    d['HomeTeam']=d.home_team_name.map(norm)
    d['AwayTeam']=d.away_team_name.map(norm)
    joined=d.merge(market,on=keys,how='outer',indicator=True,validate='1:1')
    valid=joined._merge.eq('both')
    for col in ['over','under']:
        x=pd.to_numeric(joined[col],errors='coerce')
        joined[col]=x
        valid &= np.isfinite(x) & (x>1)
    joined['eligible']=valid
    return joined

def main(files,out):
    require(not out.resolve().is_relative_to(ROOT),'Output must be external')
    parts=[]
    for f in files:
        if f.suffix=='.zip':
            with zipfile.ZipFile(f) as z:
                for code in LEAGUES:
                    if code+'.csv' in z.namelist():
                        with z.open(code+'.csv') as stream:
                            parts.append(read_market(stream))
        else:
            parts.append(read_market(f))
    audit=match(fixtures(),pd.concat(parts,ignore_index=True))
    prices=audit[audit.eligible][[ID,'Div','over','under','FTHG','FTAG']].assign(market='goals',line=2.5)
    require(len(prices)>0,'No matches')
    rows,ledgers=[],[]
    reference=None
    for name in MODELS:
        q=load(name).merge(prices,on=ID,validate='1:1')
        require(len(q)==len(prices),'Unequal coverage')
        truth=q[[ID,TIME,'fold','home_goals_90','away_goals_90']]
        if reference is None:
            reference=truth
        require(reference.equals(truth),'Different OOF labels or times')
        for col,target in [('FTHG','home_goals_90'),('FTAG','away_goals_90')]:
            require(not (q[target].notna() & q[col].ne(q[target])).any(),'Score mismatch '+col)
        for edge in EDGES:
            ledger=simulate(q,edge=edge).assign(model=name,edge=edge,mode='closing_proxy')
            ledgers.append(ledger)
            groups=[('all',ledger),*ledger.groupby('fold'),*[("league_"+code,part) for code,part in ledger.groupby('Div')]]
            groups.extend((div+'_'+fold,g) for (div,fold),g in ledger.groupby(['Div','fold']))
            for group,g in groups:
                rows.append(dict(model=name,edge=edge,group=group,mode='closing_proxy',**summary(g)))
    report=pd.DataFrame(rows)
    sources=[*files,Path(__file__),Path('src/quant.py'),Path('scripts/import_snapshots.py'),ROOT/'data/core_matches.parquet']
    sources.extend(RESULTS/name.split(':')[0]/f'F{i}.parquet' for name in MODELS for i in [1,2,3])
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in set(sources)}
    out.mkdir(parents=True,exist_ok=False)
    audit.to_csv(out/'matching.csv',index=False)
    report.to_csv(out/'summary.csv',index=False)
    pd.concat(ledgers).to_csv(out/'ledger.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(mode='closing_proxy',models=MODELS,
        edges=EDGES,sha256=hashes,stake=1,fee=0,source='B365C total 2.5'),indent=2))
    print(report[report.group=='all'][['model','edge','matches','bets','profit','roi','roi_low','roi_high']].round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    main(args.files,args.out)
