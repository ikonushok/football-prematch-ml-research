from v3_components import *
from src.v3_strength import graph_history,states,summaries
from src.corner_strength import corner_residual_features

def observations(d):
    return np.stack([d[[T[i],T[i+2],*[k+'_'+side for k in ['xg','shots','sot','bigc']]]].to_numpy(float)
                  for i,side in enumerate('ha')],axis=1)


if __name__=='__main__':
    d=pd.read_parquet(cache/'matches.parquet')
    assert digest(cache/'matches.parquet')==json.loads((cache/'run_status.json').read_text())['matches']
    out=results/'V311'/'history'
    out.mkdir(parents=True,exist_ok=True)
    obs=observations(d)
    for decay in [None,90,180]:
        names=[f'm{decay}_{k}' for k in ['g','c','xg','shots','sot']]
        graph_history(d,obs[:,0,:5]-obs[:,1,:5],names,decay).to_parquet(out/f'm{decay}.parquet')
        print('graph',decay,flush=True)
    summaries(d,obs).to_parquet(out/'summary.parquet')
    states(d,obs).to_parquet(out/'states.parquet')
    b=build_base(d)
    corner_residual_features(d,b).to_parquet(out/'corner.parquet')
    b.to_parquet(out/'base.parquet')
