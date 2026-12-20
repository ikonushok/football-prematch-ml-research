"""Outer-train vocabularies, released profiles and match-level pace."""
from v3_components import *
from src.v3_strength import graph_history
from src.event_spatiotemporal import lagged_numeric


def phases(d):
    t=d.kickoff_utc.to_numpy('datetime64[ns]')
    ids=pd.Index(d.match_id)
    values=np.zeros((len(d),4))
    for batch in pq.ParquetFile('data/feed1_events.parquet').iter_batches(batch_size=800000,columns=['match_id','event_time']):
        r=ids.get_indexer(batch.column(0).to_numpy(zero_copy_only=False))
        dt=(batch.column(1).to_numpy(zero_copy_only=False).astype('datetime64[ns]')-t[r])/np.timedelta64(1,'m')
        valid=(r>=0)&(dt>=0)&(dt<180)
        bins=np.searchsorted([30,60,90],dt[valid],side='right')
        values+=np.bincount(r[valid]*4+bins,minlength=values.size).reshape(values.shape)
    ok=(values[:,0]>0)&(values[:,2]>0)
    print('Time proxy',ok.sum(),len(d),flush=True)
    values[~ok]=np.nan
    values=np.column_stack([values,values.sum(1)])
    names=['phase'+str(i) for i in range(5)]
    team=lagged_numeric(d,values,names)
    league=d.assign(home_team_id='H'+d.league_id.astype(str),away_team_id='A'+d.league_id.astype(str))
    norm=lagged_numeric(league,values,names)
    return team.join((team-norm).add_suffix('_relative'))


def recent(d,arr):
    n=len(d)
    ids=d[['home_team_id','away_team_id']].values.ravel()
    t=d.kickoff_utc.to_numpy('datetime64[ns]').astype(float)/8.64e13
    a=d.availability_time.to_numpy('datetime64[ns]').astype(float)/8.64e13
    out=np.full((n,2,arr.shape[1]),np.nan,np.float32)
    for ix in pd.Series(ids).groupby(ids).indices.values():
        rows=ix//2
        past=rows[np.isfinite(arr[rows,0])]
        past=past[np.argsort(a[past])]
        if not len(past):continue
        pos=np.searchsorted(a[past],t[rows])
        w=np.exp2((a[past]-a[past[0]])/90)
        out[rows,ix%2]=np.vstack([np.full(arr.shape[1],np.nan),
               (w[:,None]*arr[past]).cumsum(0)/w.cumsum()[:,None]])[pos]
    return pd.DataFrame(out.reshape(n,-1),index=d.match_id).add_prefix('recent')


if __name__=='__main__':
    d=pd.read_parquet(cache/'matches.parquet')
    out=results/'V327'
    out.mkdir(exist_ok=True)
    meta=json.loads((cache/'run_status.json').read_text())
    assert digest(cache/'matches.parquet')==meta['matches']
    phases(d).to_parquet(out/'phases.parquet')
    for feed in [1,2,3]:
        path=cache/f'feed{feed}.npz'
        assert digest(path)==meta['feeds'][str(feed)]['cache']
        m=sparse.load_npz(path)
        covered=m.sum(axis=1).A1>0
        for i,start in enumerate(starts[1:],1):
            counts=support(m,np.flatnonzero(d.availability_time<start))
            order=np.argsort(-counts,kind='stable')
            codes=order[counts[order]>0][:20]
            window=d.is_core_match & (d.kickoff_utc>=start-pd.DateOffset(months=3)) & (d.kickoff_utc<start+pd.DateOffset(months=3))
            ids=d.match_id[window]
            frame=lagged_numeric(d,covered[:,None],['coverage']).loc[ids]
            if len(codes):
                frame=frame.join(lagged_profiles(d,m,codes).loc[ids])
                if feed==1:
                    frame=frame.join(lagged_profiles(d,m,codes,side_aware=True).loc[ids])
                    v=m[:,(3*codes[:,None]+np.arange(3)).ravel()].toarray().reshape(len(d),-1,3).astype(float)
                    v[~covered]=np.nan
                    frame=frame.join(lagged_numeric(d,v[:,:,2],[f'unknown{c}' for c in codes]).loc[ids])
                    frame=frame.join(recent(d,v.sum(2)).loc[ids])
                    frame=frame.join(graph_history(d,v[:,:3,0]-v[:,:3,1],['graph'+str(c) for c in codes[:3]]).loc[ids])
            frame.to_parquet(out/f'feed{feed}_F{i}.parquet')
            print(feed,i,len(codes),len(frame),flush=True)
