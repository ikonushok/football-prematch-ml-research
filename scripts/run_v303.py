"""Re-estimate the corrected candidate ladder with previous-quarter OOF."""
from v3_components import *
from v3_registry import register,control
from src.loss_blend import mix,select_weights

h=pd.read_parquet(cache/'matches.parquet').set_index('match_id')
families=['hist','poisson_glm','median']


def load(name,i):
    group='V304' if name.startswith('delay') else 'V305' if name in ('ratings','dynamic','context','statistics') else 'V303'
    return pd.read_parquet(results/group/name/f'F{i}.parquet')


def get(frame,key):
    return frame[[key+'__'+t for t in T]].set_axis(T,axis=1)


def reference(i,tag=None):
    k,n=(tag or control()).split('.')
    return get(pd.read_parquet(results/k/f'F{i}.parquet'),n)


def joined(i,variants,tag=None):
    p=reference(i,tag)
    frame=h.loc[p.index,T+['kickoff_utc']].join(p.add_prefix('leader__'))
    for n,v in variants.items():
        assert v.index.is_unique and set(v.index)==set(p.index)
        frame=frame.join(v.add_prefix(n+'__'))
    return frame


def blend(a,b,cols,truth):
    out=b.index
    result=pd.DataFrame(index=out)
    selection={}
    for t in T:
        x=np.column_stack([a[n+'__'+t] for n in cols])
        w=weights(truth[t].to_numpy(float),x)
        result[t]=np.column_stack([b[n+'__'+t] for n in cols])@w
        selection[t]=dict(zip(cols,w.tolist()))
    return result,selection


def run(key,modes):
    tick=time.perf_counter()
    base=control()
    frames=[]
    selection={}
    for i in [1,2,3]:
        variants={}
        selection[i]={}
        for mode in modes:
            a,b=load(mode,i-1),load(mode,i)
            delay=24 if mode=='delay24' else 3
            a=a.loc[h.loc[a.index,'kickoff_utc']+pd.Timedelta(hours=delay)<starts[i]]
            y=h.loc[a.index,T]
            if mode in ('plain','freq'):
                variants[mode]=get(b,'hist')
                continue
            if mode=='full' and key=='V303':
                variants['quality']=get(b,'hist')
                w,_=select_weights(y,get(a,'hist'),get(a,'median'),read_config(root,'r08')['weights'])
                variants['mix']=mix(variants['quality'],get(b,'median'),w)
                selection[i]['mix']=w
                p,_=blend(a,b,families,y)
                np.testing.assert_allclose(p,reference(i,'R11C.corrected').loc[p.index],atol=1e-8,rtol=0)
                continue
            if key=='V303A':
                cols=['hist','poisson_glm','catboost','median']
                for drop in [None,*cols]:
                    name='weighted' if not drop else 'without_'+drop
                    variants[name],selection[i][name]=blend(a,b,[c for c in cols if c!=drop],y)
            else:
                variants[mode],selection[i][mode]=blend(a,b,families,y)
        frames.append(joined(i,variants,base))
    sec=sum(json.loads((results/('V303' if key.startswith('V303') else key)/m/'runtime.json').read_text()) for m in modes if not (key=='V303' and m=='full'))
    extra={'selection':selection,'modes':modes}
    if key=='V303':
        extra['mapping']='mapping.json'
        sec+=json.loads((results/key/'mapping.json').read_text())['seconds']
    if key=='V304':
        for i,f in enumerate(frames,1):
            f[[f'R11C__{t}' for t in T]]=reference(i,'R11C.corrected').loc[f.index].values
        extra['vs_R11C']={n:paired_macro_bootstrap(frames,base='R11C',candidate=n) for n in variants}
        extra['diagnostics']={n: [paired_macro_bootstrap(frames,base='leader',candidate=n,block_days=b) for b in (7,14,28)] for n in variants}
        for i,f in enumerate(frames,1):
            f.to_parquet(results/key/f'F{i}.parquet')
        register(key,'Delay sensitivity only',sec+time.perf_counter()-tick,extra)
    else:
        register(key,', '.join(modes),sec+time.perf_counter()-tick,extra,frames,list(variants),baseline=base)


if __name__=='__main__':
    for key in sys.argv[1:]:
        run(key,{'V303':['noFeed','plain','freq','full'],'V303A':['full'],
                 'V304':['delay24','delayEvents','delayStats'],
                 'V305':['statistics','ratings','dynamic','context']}[key])
