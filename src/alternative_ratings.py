"""Chronological venue, attack/defence and monthly graph ratings."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import cg


def graph(teams, goals):
    if not len(teams):
        return {}
    keys, ids = np.unique(teams.ravel(), return_inverse=True)
    h, a = ids.reshape(-1,2).T
    n = len(keys)
    diff = goals[:,0]-goals[:,1]
    points = .5 + .5*np.sign(diff)
    edges = sparse.csr_matrix((np.r_[points,1-points], (np.r_[a,h],np.r_[h,a])),shape=(n,n))
    degrees = np.asarray(edges.sum(axis=1)).ravel()
    transition = edges.T @ sparse.diags(1/np.maximum(degrees,.5))
    rank = np.ones(n)
    for _ in range(120):
        new = .15 + .85*(transition @ rank + rank[degrees==0].sum()/n)
        if np.max(abs(rank-new)) < 1e-8:
            rank = new
            break
        rank = new
    adjacency = edges + edges.T
    matrix = sparse.diags(5+np.asarray(adjacency.sum(axis=1)).ravel())-adjacency
    rhs = np.bincount(h,diff,n)-np.bincount(a,diff,n)
    strength, info = cg(matrix, rhs, rtol=1e-8)
    if info: raise RuntimeError("Massey did not converge")
    return dict(zip(keys,zip(rank,strength)))


def ratings(d):
    t=d.kickoff_utc.to_numpy(dtype="datetime64[ns]")
    release=d.availability_time.to_numpy(dtype="datetime64[ns]")
    if np.isnat(t).any() or np.isnat(release).any() or (release<=t).any() or not d.match_id.is_unique:
        raise ValueError("Invalid chronological inputs")
    teams=d[["home_team_id","away_team_id"]].to_numpy()
    goals=d[["home_goals_90","away_goals_90"]].to_numpy(float)
    leagues=d.league_id.to_numpy()
    valid=np.isfinite(goals).all(axis=1)
    months=t.astype("datetime64[M]").astype("datetime64[ns]")
    order=np.argsort(release,kind="stable")
    cursor=0
    state={}
    out=np.empty((len(t),16))
    changes=np.zeros(len(t),bool)
    current=None
    for i in np.argsort(t,kind="stable"):
        if current!=months[i]:
            current=months[i]
            keep=(release<current)&valid
            g=graph(teams[keep],goals[keep])
        while cursor<len(t) and release[order[cursor]]<t[i]:
            j=order[cursor]
            cursor+=1
            if not valid[j]: continue
            h,a=(state[k] for k in teams[j])
            error=goals[j,0]-goals[j,1]-out[j,2]
            delta=.035*3*np.sign(error)*np.log10(1+abs(error))
            h[0]+=delta; h[1]+=.7*delta
            a[1]-=delta; a[0]-=.7*delta
            for team,opp,res in ((h,a,goals[j,0]-out[j,7]),(a,h,goals[j,1]-out[j,8])):
                team[2]+=.08*res
                opp[3]-=.08*res
                team[4]+=1
                team[5]=leagues[j]
        home,away=teams[i]
        h,a=(state.setdefault(k,[0.,0.,0.,0.,0,None]) for k in (home,away))
        pi=lambda x: np.sign(x)*(10**(abs(x)/3)-1)
        mean=lambda x,m: 5/(1+(5/m-1)*np.exp(-x))
        ph,mh=g.get(home,(1.,0.)); pa,ma=g.get(away,(1.,0.))
        change=any(s[4] and pd.notna(s[5]) and pd.notna(leagues[i]) and s[5]!=leagues[i] for s in (h,a))
        out[i]=[h[0],a[1],pi(h[0])-pi(a[1]),h[2],h[3],a[2],a[3],
                mean(h[2]-a[3],1.4),mean(a[2]-h[3],1.1),ph,pa,ph-pa,mh,ma,mh-ma,
                min(h[4],a[4])]
        changes[i]=change
    ids=pd.Index(d.match_id,name="match_id")
    groups={name:pd.DataFrame(out[:,lo:hi],index=ids,columns=[f"{name}_{j}" for j in range(hi-lo)])
            for name,lo,hi in (("pi",0,3),("berrar",3,9),("pagerank",9,12),("massey",12,15))}
    return groups,pd.DataFrame({"history_n":out[:,15],"league_change":changes},index=ids)
