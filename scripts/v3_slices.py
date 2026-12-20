"""Descriptive post-selection diagnostics. No decisions fitted here."""
from v3_oof import *
from sklearn.metrics import r2_score


def analyze(k):
    path=results/f'V{k}'
    record=json.loads((path/'run_status.json').read_text())
    rows=[]
    for i in [1,2,3]:
        f=pd.read_parquet(path/f'F{i}.parquet')
        ix=f.index
        y=six(f[T].values)
        seg={'all':np.ones(len(ix),bool)}
        if k in (307,308):
            for j,limit in enumerate(np.nanquantile(h.loc[inner(i),T].values,.9,axis=0)):
                seg[f'zero{j}']=y[:,j]==0
                seg[f'tail{j}']=y[:,j]>=limit
        if k in (315,317,325,326):
            hist=pd.read_parquet(results/'V311/history/summary.parquet').loc[ix]
            seg['short']=hist[['n_h_g','n_a_g']].min(axis=1).values<10
            seg['full']=component(i).coverage.loc[ix].values
            seg['partial']=~seg['full']
            seen=h[h.availability_time<starts[i]]
            seg['transfer']=np.logical_or.reduce([~pd.MultiIndex.from_frame(h.loc[ix,[side+'_team_id','league_id']]).isin(
                pd.MultiIndex.from_frame(pd.concat([seen[[s+'_team_id','league_id']].set_axis(['team','league'],axis=1) for s in ('home','away')]))) for side in ('home','away')])
        if k==331:
            seg['common']=np.logical_and.reduce([pd.read_parquet(results/'V327'/f'feed{j}_F{i}.parquet').loc[ix].filter(like='coverage').min(axis=1).values>0 for j in [1,2,3]])
        for name in ['leader',*record['bootstrap']]:
            p=six(get(f,name).values)
            for label,mask in seg.items():
                for j in range(6):
                    ok=mask & np.isfinite(y[:,j])
                    diff=p[ok,j]-y[ok,j]
                    rows.append(dict(fold=i,model=name,slice=label,target=j,n=len(diff),
                        mae=np.mean(abs(diff)) if len(diff) else None,bias=diff.mean() if len(diff) else None,
                        r2=r2_score(y[ok,j],p[ok,j]) if len(diff)>1 else None))
    pd.DataFrame(rows).to_csv(path/'segments.csv',index=False)


if __name__=='__main__':
    for k in (307,308,315,317,322,324,325,326,331):
        analyze(k)
