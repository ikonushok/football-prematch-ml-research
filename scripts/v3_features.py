"""Frozen quarter OOF score corrections, with shared R11C anchor and rolling control."""
from v3_oof import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,PoissonRegressor

history=results/'V311/history'


@lru_cache(None)
def table(name):
    x=pd.read_parquet(history/(name+'.parquet'))
    return x.loc[h.index[h.is_core_match & (h.kickoff_utc>=starts[0])]]


def dataset(k,i,ix,test,y):
    idx=ix.append(test)
    summary=table('summary').loc[idx]
    state=table('states').loc[idx]
    def s(regex):return summary.filter(regex='^('+regex+')_')
    def u(regex):return state.filter(regex='^('+regex+')_')
    def m(regex,period='None'):return table('m'+period).loc[idx].filter(regex='^m'+period+'_('+regex+')_')
    def both(*xs):return pd.concat(xs,axis=1)
    if k==311:return dict(coverage=s('n'),xg=both(s('n'),m('xg')))
    if k==312:return {name:both(s('n'),m(r)) for name,r in [('shots','shots'),('sot','sot'),('both','shots|sot')]}
    if k==313:return dict(history=s('mean'),residual=table('corner').loc[idx],massey=m('c'))
    if k==314:return {'decay'+p:m('.*',p) for p in ['None','90','180']}
    if k==315:
        ratings=m('c|xg|shots|sot')
        z=(ratings-ratings.loc[ix].mean())/ratings.loc[ix].std()
        shared=pd.DataFrame({side:z.filter(regex='_'+side+'$').mean(axis=1) for side in 'ha'})
        return dict(independent=ratings,shared=shared,combined=both(ratings,shared))
    if k==316:return dict(fixed=u('g|c'),adaptive=u('ag|ac'))
    if k==317:
        # Pool attack and concessions toward competition levels.
        shrink=s('shrink')
        opp=s('opp').values
        n=s('n').values
        defense=(opp*n+10*s('league').values)/(n+10)
        pair=both(shrink,pd.DataFrame(defense,index=idx))
        return dict(league=s('league'),partial=pair,opponent=both(pair,m('g|c')))
    if k==318:return dict(independent=u('c'),weight05=u('c05'),weight15=u('c15'),shots=both(u('c'),s('mean').filter(like='shots')))
    if k==319:return dict(goals=u('g'),with_xg=u('gx'),with_shots=u('gxs'),separate=both(u('g'),s('mean').filter(regex='shots|xg')))
    if k==320:return dict(raw=s('mean'),activity=both(s('mean'),u('activity').filter(like='attack')))
    if k==321:
        atk=u('activity').filter(like='attack')
        defense=u('activity').filter(like='allow')
        return dict(defense=defense,joint=both(atk,defense),venue=both(atk,defense,pd.DataFrame(atk.values*defense.values[:,::-1],index=idx)))
    if k==322:return dict(tempo=s('tempo'),tempoLeague=s('tempo|league'))
    if k==323:
        cross=pd.DataFrame(s('mean').values*np.roll(s('opp').values,6,axis=1),index=idx)
        return dict(additive=s('mean|opp'),interaction=both(s('mean|opp'),cross))
    if k==326:return dict(count=s('n'),reliability=s('n|gap|eff'),shrinkage=s('n|gap|eff|shrink'))
    e=[pd.read_parquet(results/'V327'/f'feed{j}_F{i}.parquet').loc[idx] for j in (1,2,3)]
    def total(v):return v.filter(regex='_(coverage|event)')
    common=total(e[0])
    if k==327:return dict(total=common,side=e[0].filter(regex='coverage|own|opp|unknown'))
    if k==328:return dict(simple=common,recent=e[0].filter(regex='recent'),graph=e[0].filter(regex='graph'))
    if k==329:
        phases=pd.read_parquet(results/'V327/phases.parquet').loc[idx]
        return dict(total=phases.filter(regex='phase4$'),phases=phases.filter(regex='[0-3]$'),relative=phases.filter(like='relative'))
    if k==330:
        profile=both(common,s('mean|tempo'))
        z=SimpleImputer().fit_transform(profile.loc[ix])
        imp=SimpleImputer().fit(profile.loc[ix])
        z=StandardScaler().fit(z).transform(imp.transform(profile))
        return dict(profile=profile,**{'clusters'+str(n):pd.DataFrame(KMeans(n_clusters=n,random_state=42,n_init=3).fit(z[:len(ix)]).transform(z),index=idx) for n in (4,8)})
    if k==331:
        blocks=[total(v).add_prefix(str(j)) for j,v in enumerate(e)]
        return dict(first=blocks[0],second=blocks[1],third=blocks[2],allfeeds=both(*blocks))
    raise ValueError(k)


def anchor(i,ix,test,y):
    a=raw(i-1,families)[component(i-1).index.get_indexer(ix)]
    b=raw(i,families)
    return stack_arrays(a,a,y),stack_arrays(a,b,y)


def method(k,i,ix,test,y):
    p,q=anchor(i,ix,test,y)
    np.testing.assert_allclose(q,reference(i,'R11C.corrected').loc[test],atol=1e-8,rtol=0)
    info={}
    if k==324:
        pred={}
        for kind in ['share','diff']:
            z=q.copy()
            for j in [0,2]:
                sl=slice(j,j+2)
                yy=y[:,sl]
                x=table('summary').filter(regex='^tempo_')
                imp=SimpleImputer().fit(x.loc[ix])
                a=imp.transform(x.loc[ix])
                b=imp.transform(x.loc[test])
                ok=np.isfinite(yy.sum(1))
                total=np.maximum(.05,Ridge(100).fit(a[ok],yy.sum(1)[ok]).predict(b))
                delta=q[:,j]-q[:,j+1]
                if kind=='share':
                    delta*=total/q[:,sl].sum(1)
                delta=np.clip(delta,-total,total)
                z[:,sl]=np.column_stack([total+delta,total-delta])/2
            # Chronological inner split for a fixed reconciliation weight.
            split=starts[i]-pd.DateOffset(months=1)
            past=(h.loc[ix,'availability_time']<split).values
            valid=(h.loc[ix,'kickoff_utc']>=split).values
            aa=raw(i-1,families)[component(i-1).index.get_indexer(ix)]
            original=stack_arrays(aa[past],aa[valid],y[past])
            reconciled=original.copy()
            for j in [0,2]:
                sl=slice(j,j+2)
                yy=y[:,sl].sum(1)
                ok=past & np.isfinite(yy)
                imp=SimpleImputer().fit(x.loc[ix[ok]])
                model=Ridge(100).fit(imp.transform(x.loc[ix[ok]]),yy[ok])
                total=np.maximum(.05,model.predict(imp.transform(x.loc[ix[valid]])))
                diff=original[:,j]-original[:,j+1]
                if kind=='share':
                    diff*=total/original[:,sl].sum(1)
                diff=np.clip(diff,-total,total)
                reconciled[:,sl]=np.column_stack([total+diff,total-diff])/2
            norm=errors(y[valid],original)
            w=min([0,.1,.25,.5,1.],key=lambda v:(errors(y[valid],original+v*(reconciled-original))/norm).mean())
            info[kind]=w
            pred[kind]=q+w*(z-q)
        return pred,info
    if k==325:
        cover=component(i).coverage.values[:,None]
        alt=load('statistics',i)
        prev=load('statistics',i-1).loc[ix]
        simple=blend(prev,alt,families,h.loc[ix,T])[0].loc[test].values
        return dict(mixture=np.where(cover,q,(q+simple)/2),switch=np.where(cover,q,simple)),info
    blocks=dataset(k,i,ix,test,y)
    pred={}
    for name,x in blocks.items():
        assert x.index.equals(ix.append(test))
        a=x.loc[ix].to_numpy(float)
        b=x.loc[test].to_numpy(float)
        keep=np.isfinite(a).any(0)
        z=correction(y,p,q,a[:,keep],b[:,keep]) if keep.any() else q.copy()
        if k==318:z[:,:2]=q[:,:2]
        if k==319:z[:,2:]=q[:,2:]
        pred[name]=z
        info[name]=dict(columns=int(keep.sum()))
    if k==331:
        active=[n for n in ['first','second','third'] if info[n]['columns']>2]
        pred['late']=np.mean([pred[n] for n in active],axis=0)
        for n in ['first','second','third']:
            others=[pred[a] for a in active if a!=n]
            pred['lost_'+n]=np.mean(others,axis=0) if others else q
    return pred,info


if __name__=='__main__':
    from functools import partial
    labels={int(l[3:6]):l.split('|')[2].strip() for l in Path('docs/roadmap_v3.md').read_text().split('# Roadmap v3 — действующий план')[-1].splitlines() if l.startswith('| V3') and l[6]==' '}
    for k in range(int(sys.argv[1]),int(sys.argv[2])+1):
        compare('V'+str(k),labels[k],partial(method,k))
