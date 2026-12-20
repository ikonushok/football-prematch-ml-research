"""Close the v3 audit using observed runs and record missing evidence explicitly."""
from v3_oof import *
from run_v301 import digest
import csv


def final_comparison():
    out=results/'V333'
    tags={k:r['model'] for k,r in json.loads((out/'shortlist.json').read_text()).items()}
    frames=[]
    deltas=[]
    for i in [1,2,3]:
        ix=component(i).index
        y=six(h.loc[ix,T].values)
        p={n:six(reference(i,t).loc[ix].values) for n,t in tags.items()}
        current=joined(i,{'candidate':reference(i)},'R11C.corrected')
        frames.append(current)
        train=inner(i)
        for l,r in combinations(tags,2):
            if i==1:
                # Earlier forecasts for v3 competitors do not exist before F1.
                # Use a common external-to-F1 threshold for all pairs.
                a=library(0)
                gap=abs(six(a['R11C'].loc[train].values)-six(a['R04'].loc[train].values))
            else:
                gap=abs(six(reference(i-1,tags[l]).loc[train].values)-six(reference(i-1,tags[r]).loc[train].values))
            for j,limit in enumerate(np.quantile(gap,.9,axis=0)):
                mask=abs(p[l][:,j]-p[r][:,j])>limit
                for flag in [True,False]:
                    ok=(mask==flag)&np.isfinite(y[:,j])
                    row=dict(fold=i,left=l,right=r,target=j,threshold=limit,above=flag,n=int(ok.sum()))
                    if ok.any():
                        row.update(left_mae=np.mean(abs(p[l][ok,j]-y[ok,j])),right_mae=np.mean(abs(p[r][ok,j]-y[ok,j])),
                            coverage=component(i).coverage.values[ok].mean(),league=h.loc[ix[ok],'league_id'].mode().iloc[0])
                    deltas.append(row)
    pd.DataFrame(deltas).to_csv(out/'disagreements.csv',index=False)
    direct=[paired_macro_bootstrap(frames,base='leader',candidate='candidate',block_days=b) for b in (7,14,28)]
    metrics=[]
    for i,f in enumerate(frames,1):
        for m in ['leader','candidate']:
            p=get(f,m)
            y=f[T]
            for metric,loss in count_metrics(y,p).items():
                metrics.append(dict(fold=i,model=m,metric=metric,value=loss['value'],n=loss['n']))
    tab=pd.DataFrame(metrics).pivot(index=['fold','metric','n'],columns='model',values='value')
    tab['gain_pct']=100*(1-tab.candidate/tab.leader)
    tab.to_csv(out/'direct.csv')
    print(tab.groupby('metric').gain_pct.mean())
    (out/'direct.json').write_text(json.dumps(direct,indent=2))


def close():
    out=results/'V335'
    runs={n:json.loads((out/(n+'.json')).read_text()) for n in
          ('full1','full2','simple1','simple2','leader1','leader2','missing','reserve','outage')}
    for k in ('full','simple','leader'):
        a,b=runs[k+'1'],runs[k+'2']
        assert a['sha256']==b['sha256'] and max(a['delta'],b['delta'])<1e-8
    for name,row in runs.items():
        assert row['rows']==11194 and row['seconds']<21600 and row['bytes']<64e9
        row['gain_vs_leader']=100*(1-np.mean([v['value']/runs['leader1']['metrics'][m]['value'] for m,v in row['metrics'].items()]))
        print(name,row['seconds'],row['bytes'],row['gain_vs_leader'])
    register('V335','F3 locked pair replay, reserve and file loss',sum(r['seconds'] for r in runs.values()),
             dict(runs=runs,reserve='E013',scoring='development only',threads=4))
    files=[*Path('scripts').glob('*v3*.py'),*Path('src').glob('v3*.py'),out/'lock.json',
           results/'V321/run_status.json',results/'V302/run_status.json',Path('configs/v3_protocol.json')]
    register('V336','No independent holdout; no external evaluation',None,
        dict(selection=control(),reference='R11C.corrected',evidence='experiments/results/E031/run_status.json',
             reason='December exposed; January-February independence unverified; spring excluded',
             evaluated=False,lock={str(p):digest(p) for p in files}),status='not_applicable_no_independent_holdout')


if __name__=='__main__':
    if sys.argv[1]=='compare':
        final_comparison()
    else:
        close()
