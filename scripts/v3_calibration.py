"""V306–V310 fixed prior-quarter adaptive mixtures."""
from v3_oof import *


def diagnostic():
    tick=time.perf_counter()
    out=results/'V306'
    out.mkdir(exist_ok=True)
    data=[]
    for i in [1,2,3]:
        ix=inner(i)
        b=component(i)
        y=six(h.loc[b.index,T].values)
        cuts=np.quantile(six(library(i-1)['R11C'].loc[ix].values),[.2,.4,.6,.8],axis=0)
        for tag in [control(),'R11C.corrected','V303A.without_median']:
            p=six(reference(i,tag).loc[b.index].values)
            for j in range(6):
                a=pd.DataFrame(dict(y=y[:,j],pred=p[:,j],bias=p[:,j]-y[:,j],fold=i,
                    league=h.loc[b.index,'league_id'],coverage=b.coverage,
                    bucket=np.searchsorted(cuts[:,j],p[:,j])))
                for group in ['fold','league','coverage','bucket']:
                    tab=a.groupby(group).agg(n=('bias','count'),bias=('bias','mean'),actual=('y','mean'),prediction=('pred','mean'))
                    tab.index.name='group'
                    data.append(tab.reset_index().assign(model=tag,target=j,segment=group,quarter=i))
    pd.concat(data).to_csv(out/'bias.csv',index=False)
    register('V306','Conditional bias and median removal',time.perf_counter()-tick,dict(table='bias.csv'))


def method(key,i,ix,test,y):
    prior=component(i-1)
    a=raw(i-1,families)[prior.index.get_indexer(ix)]
    b=raw(i,families)
    p=stack_arrays(a,a,y)
    q=stack_arrays(a,b,y)
    info={}
    if key=='V307':
        z,info['weights']=joint(y,a,b)
        pred=dict(mean=b[:,:,:2].mean(2),fixed=b.mean(2),target=q,joint=z)
        # Keep zeros and upper-tail checks descriptive.
        info['thresholds']=np.nanquantile(y,.9,axis=0).tolist()
    if key=='V308':
        scale=np.nanmean(y,0)/np.nanmean(np.where(np.isfinite(y),p,np.nan),0)
        info['scale']=scale.tolist()
        pred=dict(scale=q*scale,log=correction(y,p,q,np.log(p),np.log(q),2.))
    if key=='V309':
        cover=prior.loc[ix,'coverage'].values
        ct=component(i).coverage.values
        pred={}
        for name in ['intensity','coverage']:
            z=q.copy()
            for j in range(4):
                cut=np.median(a[:,j].mean(1))
                train=a[:,j].mean(1)>cut if name=='intensity' else cover
                valid=b[:,j].mean(1)>cut if name=='intensity' else ct
                for k in (False,True):
                    m=train==k
                    if m.sum()>100:
                        z[valid==k,j]=b[valid==k,j]@weights(y[m,j],a[m,j])
            pred[name]=z
    if key=='V310':
        a=raw(i-1,families+['catboost'])[prior.index.get_indexer(ix)]
        b=raw(i,families+['catboost'])
        candidates=[(0,1),(0,1,2),(0,1,2,3)]
        z=q.copy()
        for j in range(4):
            keep=np.isfinite(y[:,j])
            target=y[keep,j]
            pool=[]
            for cols in candidates:
                x=a[keep,j][:,cols]
                w=weights(target,x)
                v=x@w
                pool.append((np.mean(abs(target-v))+.5*np.mean(v-target*np.log(v)),cols,w))
            _,cols,w=min(pool,key=lambda t:t[0])
            z[:,j]=b[:,j][:,cols]@w
            info[T[j]]=list(cols)
        pred=dict(specialist=z,shared=stack_arrays(a,b,y))
    return pred,info


if __name__=='__main__':
    from functools import partial
    diagnostic()
    for k,label in enumerate(['Ten losses','Mean calibration','Conditional mixture','Target-specific components'],307):
        key='V'+str(k)
        compare(key,label,partial(method,key))
