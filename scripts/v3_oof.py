"""Nested OOF evaluation utilities. Never learn from current quarter labels."""
from run_v303 import *
from src.v3_blend import six,errors,joint,correction,align_components
from itertools import combinations
from functools import lru_cache


@lru_cache(None)
def component(i):
    return load('full',i)


def inner(i):
    ix=component(i-1).index
    return ix[h.loc[ix,'availability_time']<starts[i]]


def raw(i,cols):
    return np.stack([get(component(i),k).values for k in cols],axis=2)


def library(i):
    no=load('noFeed',i)
    if i:
        return {k:reference(i,tag) for k,tag in {'R04':'R04.full_plus_all','R11C':'R11C.corrected','cat':'V303A.weighted','noFeed':'V303.noFeed'}.items()}
    return {'noFeed':sum(get(no,n) for n in families)/3,'R04':get(load('plain',i),'hist'),
            'R11C':pd.DataFrame(raw(i,families).mean(2),index=component(i).index,columns=T),
            'cat':pd.DataFrame(raw(i,families+['catboost']).mean(2),index=component(i).index,columns=T)}


def frame(p,ix):
    return pd.DataFrame(p,index=ix,columns=T)


def stack_arrays(a,b,y):
    return np.column_stack([b[:,j]@weights(y[:,j],a[:,j]) for j in range(4)])


def compare(key,label,method):
    tick=time.perf_counter()
    base=control()
    out=results/key
    out.mkdir(exist_ok=True)
    records={}
    frames=[]
    for i in [1,2,3]:
        ix=inner(i)
        test=component(i).index
        y=h.loc[ix,T].values
        pred,audit=method(i,ix,test,y)
        records[i]=audit
        frames.append(joined(i,{n:frame(v,test) for n,v in pred.items()},base))
    register(key,label,time.perf_counter()-tick,{'audit':records},frames,list(pred),baseline=base)


def initial(i,ix,test,y):
    train=library(i-1)
    valid=library(i)
    a,b=align_components(train,valid,ix,test)
    return dict(equal=b.mean(2),weighted=stack_arrays(a,b,y)),dict(names=list(train))


def inspect_group(models,keys):
    timings=time.perf_counter()
    base=control()
    output={n:{} for n in keys}
    hist=pd.read_parquet(results/'V311/history/summary.parquet',columns=['n_h_g','n_a_g'])
    for i in [1,2,3]:
        ix=component(i).index
        truth=h.loc[ix,T]
        f=h.loc[ix,T+['kickoff_utc']].copy()
        preds={n:reference(i,tag).loc[ix] for n,tag in models.items()}
        for n,p in preds.items():
            f=f.join(p.add_prefix(n+'__'))
        coverage=component(i).coverage
        group=h.loc[ix,['league_id','season_id']].copy()
        group['coverage']=coverage
        group['history']=hist.loc[ix].min(axis=1)
        for k in keys:
            output[k][i]={}
        if 'E' in keys:
            output['E'][i]={n:count_metrics(truth,p) for n,p in preds.items()}
        if 'F' in keys:
            for n,p in preds.items():
                delta=six(p.values)-six(truth.values)
                for col in ('league_id','season_id','coverage'):
                    agg=pd.DataFrame(np.abs(delta),index=ix).groupby(group[col]).agg(['count','mean','std'])
                    agg.to_csv(results/keys['F']/f'{i}_{n}_{col}.csv')
            output['F'][i]=dict(slices=['league_id','season_id','coverage'],units='absolute errors, 4 sides + totals')
        for l,r in combinations(models,2):
            pair=l+'_'+r
            ea=six(preds[l].values)-six(truth.values)
            eb=six(preds[r].values)-six(truth.values)
            if 'C' in keys:
                output['C'][i][pair]=[dict(n=int(np.isfinite(u).sum()),signed=float(pd.Series(u).corr(pd.Series(v))),
                    absolute=float(pd.Series(abs(u)).corr(pd.Series(abs(v)))),equal=float(np.mean(u[np.isfinite(u)]==v[np.isfinite(u)]))) for u,v in zip(ea.T,eb.T)]
            if 'D' in keys:
                a=library(i-1)
                ids=inner(i)
                bound=np.quantile(abs(six(a[l].loc[ids].values)-six(a[r].loc[ids].values)),.9,axis=0)
                gap=abs(six(preds[l].values)-six(preds[r].values))
                rows=[]
                for j,limit in enumerate(bound):
                    for mask in [gap[:,j]>limit,gap[:,j]<=limit]:
                        if not mask.any():continue
                        rows.append(dict(target=j,threshold=limit,above=bool((gap[mask,j]>limit).all()),n=int(mask.sum()),
                            mae=[float(np.nanmean(abs(v[mask,j]))) for v in (ea,eb)],coverage=coverage[mask].mean(),
                            history=group.history[mask].median(),leagues=group.league_id[mask].value_counts().head(5).to_dict()))
                output['D'][i][pair]=rows
        if 'B' in keys:
            output['B'][i]={n:count_metrics(truth,p) for n,p in preds.items()}
            if i==1:frames=[]
            frames.append(f)
    if 'B' in keys:
        output['B']['pairs']={l+'_'+r:[paired_macro_bootstrap(frames,base=l,candidate=r,block_days=b) for b in (7,14,28)] for l,r in combinations(models,2)}
    if 'E' in keys:
        tab=output['E']
        tab['ranking']={}
        for m in tab[1][next(iter(models))]:
            avg={n:float(np.mean([tab[i][n][m]['value'] for i in [1,2,3]])) for n in models}
            tab['ranking'][m]=dict(errors=avg,winners=[n for n in models if avg[n]==min(avg.values())])
    for k,key in keys.items():
        register(key,'Architecture comparison '+k,(time.perf_counter()-timings)/len(keys),dict(models=models,detail=output[k]))


def shortlist(key,models):
    tick=time.perf_counter()
    detail={}
    for name,tag in models.items():
        frames=[joined(i,{'candidate':reference(i,tag)}) for i in range(1,4)]
        gap=100*(paired_macro_bootstrap(frames,base='leader',candidate='candidate')['score']-1)
        detail[name]=dict(tag=tag,gap=gap,category='leader' if tag==control() else 'close' if gap<=.1 else 'alternative' if gap<=.5 else 'review',
                          seconds=json.loads((results/tag.split('.')[0]/'run_status.json').read_text())['runtime_seconds'])
    strengths=json.loads((results/'V303E/run_status.json').read_text())['detail']['ranking']
    for name,row in detail.items():
        row['specialties']=[m for m,x in strengths.items() if name in x['winners']]
        row['feed1']=name not in ('noFeed','R04')
        row['decision']='retain' if row['gap']<=.5 or row['specialties'] else 'archive'
    register(key,'Research shortlist',time.perf_counter()-tick,dict(group=detail))


if __name__=='__main__':
    models=dict(noFeed='V303.noFeed',R04='R04.full_plus_all',R11C='R11C.corrected',cat='V303A.weighted')
    keys={k:'V303'+k for k in 'BCDEF'}
    for key in keys.values():(results/key).mkdir(exist_ok=True)
    inspect_group(models,keys)
    compare('V303G','Fixed component pools with OOF stacking',initial)
    models['pool']='V303G.'+json.loads((results/'V303G/run_status.json').read_text())['winner']
    shortlist('V303H',models)
