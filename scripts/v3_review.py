"""Descriptive comparison of finalist errors, not an additional tuning pass."""
from v3_oof import *


def review():
    out=results/'V333'
    tags={'original':'R11C.corrected','cat':'V303A.weighted','noFeed':'V303.noFeed','winner':control()}
    for label,lo,hi in [('calibration',307,310),('ratings',311,317),('process',318,324),('events',325,331),('algorithms',332,332),('ensemble',333,333)]:
        choices=[]
        for k in range(lo,hi+1):
            record=json.loads((results/f'V{k}/run_status.json').read_text())
            n=record['winner']
            tag=f'V{k}.{n}'
            score=paired_macro_bootstrap([joined(i,{'candidate':reference(i,tag)}) for i in [1,2,3]],base='leader',candidate='candidate')['score']
            choices.append((score,tag))
        tags[label]=min(choices)[1]
    tags['tempo']='V322.tempoLeague'
    tags['alternative']='R04.full_plus_all'
    tags['first_pool']='V303G.equal'
    tags={n:t for j,(n,t) in enumerate(tags.items()) if t not in list(tags.values())[:j]}
    winners={}
    detail=[]
    pairs=[]
    for i in [1,2,3]:
        ix=component(i).index
        y=h.loc[ix,T]
        arr={n:reference(i,t).loc[ix] for n,t in tags.items()}
        for name,p in arr.items():
            for m,stat in count_metrics(y,p).items():
                detail.append(dict(name=name,fold=i,metric=m,error=stat['value']))
            for group in ('league_id','season_id','coverage'):
                categories=component(i).coverage if group=='coverage' else h.loc[ix,group]
                dif=pd.DataFrame(abs(six(p.values)-six(y.values)),index=ix)
                dif.groupby(categories).agg(['mean','count','std']).to_csv(out/f'{i}_{name}_{group}.csv')
        for l,r in combinations(tags,2):
            a=six(arr[l].values)-six(y.values)
            b=six(arr[r].values)-six(y.values)
            for j in range(6):
                u,v=a[:,j],b[:,j]
                ok=np.isfinite(u)
                pairs.append(dict(fold=i,left=l,right=r,target=j,n=int(ok.sum()),same=float(np.mean(u[ok]==v[ok])),
                                  signed=pd.Series(u).corr(pd.Series(v)),absolute=pd.Series(abs(u)).corr(pd.Series(abs(v))),
                                  mean_disagreement=float(np.nanmean(abs(u-v)))))
    pd.DataFrame(pairs).to_csv(out/'correlations.csv',index=False)
    table=pd.DataFrame(detail)
    table.to_csv(out/'metrics.csv',index=False)
    for m,rows in table.groupby('metric'):
        e=rows.groupby('name').error.mean()
        winners[m]=list(e.index[e==e.min()])
    group={}
    for n,t in tags.items():
        frames=[joined(i,{'candidate':reference(i,t)}) for i in [1,2,3]]
        gap=100*(paired_macro_bootstrap(frames,base='leader',candidate='candidate')['score']-1)
        group[n]=dict(model=t,gap=gap,metrics=[m for m,x in winners.items() if n in x])
    print(group)
    (out/'shortlist.json').write_text(json.dumps(group,indent=2))


if __name__=='__main__':
    review()
