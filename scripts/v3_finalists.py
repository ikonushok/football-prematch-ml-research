"""Family controls and nested fixed-library ensembles."""
from v3_features import *
from sklearn.preprocessing import StandardScaler


def learners(i,ix,test,y):
    # Train bounded Poisson multiplicative residual models on earlier OOF only.
    a,b=anchor(i,ix,test,y)
    x=pd.concat([table('m90'),table('mNone'),table('states'),table('summary')],axis=1)
    imp=SimpleImputer().fit(x.loc[ix])
    scale=StandardScaler().fit(imp.transform(x.loc[ix]))
    tr=scale.transform(imp.transform(x.loc[ix])).clip(-5,5)
    te=scale.transform(imp.transform(x.loc[test])).clip(-5,5)
    pred={}
    for name in ['poisson_glm','hist','catboost']:
        z=b.copy()
        for j in range(4):
            ok=np.isfinite(y[:,j])
            target=y[ok,j]/a[ok,j].clip(.25)
            model=fit_family(name,tr[ok],target)
            z[:,j]*=predict_family(model,te).clip(.75,1.25)
        pred[name]=z
    return pred,dict(features=x.columns.tolist())


def final_mix(i,ix,test,y):
    # Defined before evaluating the library. One stack per architecture with a
    # strictly earlier calibration window for second-level weights.
    a=raw(i-1,families+['catboost'])[component(i-1).index.get_indexer(ix)]
    b=raw(i,families+['catboost'])
    split=starts[i]-pd.DateOffset(months=1)
    past=(h.loc[ix,'availability_time']<split).values
    valid=(h.loc[ix,'kickoff_utc']>=split).values
    nf=np.stack([get(load('noFeed',i-1),k).loc[ix].values for k in families],axis=2)
    nf_test=np.stack([get(load('noFeed',i),k).loc[test].values for k in families],axis=2)
    def pair(x,z):
        return stack_arrays(x[past],x[valid],y[past]),stack_arrays(x,z,y)
    pairs={'R11C':pair(a[:,:,:3],b[:,:,:3]),'cat':pair(a,b),'noFeed':pair(nf,nf_test),
           'R04':(get(load('plain',i-1),'hist').loc[ix[valid]].values,get(load('plain',i),'hist').loc[test].values)}
    x=table('m90')
    train,outer=pairs['R11C']
    pairs['ratings']=(correction(y[past],stack_arrays(a[past,:,:3],a[past,:,:3],y[past]),train,
                       x.loc[ix[past]],x.loc[ix[valid]]),
                      correction(y,stack_arrays(a[:,:,:3],a[:,:,:3],y),outer,x.loc[ix],x.loc[test]))
    xx,zz=[np.stack(vals,axis=2) for vals in zip(*pairs.values())]
    yy=y[valid]
    norm=errors(yy,xx.mean(2))
    winner=min(range(len(pairs)),key=lambda j:(errors(yy,xx[:,:,j])/norm).mean())
    pred=dict(single=zz[:,:,winner],equal=zz.mean(2),weighted=stack_arrays(xx,zz,yy))
    info=dict(names=list(pairs),best=list(pairs)[winner])
    pred['joint'],info['weights']=joint(yy,xx,zz)
    for j,key in enumerate(pairs):
        pred['drop_'+key],info['drop_'+key]=joint(yy,np.delete(xx,j,2),np.delete(zz,j,2))
    for j,key in enumerate(pairs):
        frame(zz[:,:,j],test).to_parquet(results/'V333'/f'{key}_{i}.parquet')
    return pred,info


if __name__=='__main__':
    compare('V332','Poisson GLM, HistGBDT and CatBoost OOF corrections',learners)
    compare('V333','Nested architecture pool and drop-one tests',final_mix)
