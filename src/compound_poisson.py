"""Compound Poisson geometric count regression with frozen fitted parameters."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def side_features(base, side):
    if side not in ('home','away'):raise ValueError('Unknown side')
    other='away' if side=='home' else 'home'
    data={'own_corners':base[f'{side}_ewma_corners_for_90d'],
          'opp_concede_corners':base[f'{other}_ewma_corners_against_90d'],
          'own_goals':base[f'{side}_ewma_goals_for_90d'],
          'opp_concede_goals':base[f'{other}_ewma_goals_against_90d'],
          'side_prior':base[f'{side}_corners_90_prior'],
          'own_history':base[f'{side}_history_matches'],
          'opp_history':base[f'{other}_history_matches'],
          'home':np.full(len(base),1. if side=='home' else 0.)}
    return pd.DataFrame(data,index=base.index)


def objective_gradient(theta,X,y,ridge):
    beta=theta[:-1];q=expit(theta[-1]);raw=X@beta;eta=np.clip(raw,-10,10);mu=np.exp(eta);lam=mu*(1-q)
    logp=-lam.copy();g_eta=-lam.copy();g_z=lam*q
    for count in np.unique(y):
        if count==0:continue
        mask=y==count;k=np.arange(1,count+1,dtype=float)
        logcomb=gammaln(count)-gammaln(k)-gammaln(count-k+1)
        terms=np.log(lam[mask,None])*k-gammaln(k+1)+logcomb+k*np.log1p(-q)+(count-k)*np.log(q)
        normal=logsumexp(terms,axis=1);expected=np.sum(np.exp(terms-normal[:,None])*k,axis=1)
        logp[mask]+=normal;g_eta[mask]+=expected
        g_z[mask]+=-2*expected*q+(count-expected)*(1-q)
    grad_beta=-(X.T@(g_eta*((raw>-10)&(raw<10))))/len(y)
    grad_beta[1:]+=ridge*beta[1:]
    loss=-float(logp.mean())+.5*ridge*float(beta[1:]@beta[1:])
    return loss,np.r_[grad_beta,-g_z.mean()]


class CompoundCount:
    def __init__(self, *, cluster=True, ridge=.001, max_iter=300):
        self.cluster=cluster;self.ridge=ridge;self.max_iter=max_iter
    def fit(self,X,y):
        y=np.asarray(y,dtype=float);valid=np.isfinite(y)
        if not valid.any() or (y[valid]<0).any() or (y[valid]!=np.floor(y[valid])).any():raise ValueError('Invalid target')
        self.imputer=SimpleImputer(strategy='median');self.scaler=StandardScaler()
        xx=self.imputer.fit_transform(X.loc[valid]);xx=self.scaler.fit_transform(xx);xx=np.column_stack([np.ones(len(xx)),xx]);yy=y[valid].astype(int)
        initial=np.zeros(xx.shape[1]+1);initial[0]=np.log(max(yy.mean(),.01));initial[-1]=-2.2 if self.cluster else -18.
        bounds=[(-5.,5.)]*xx.shape[1]+([(-8.,3.)] if self.cluster else [(-18.,-18.)])
        fit=minimize(objective_gradient,initial,args=(xx,yy,self.ridge),method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':self.max_iter,'ftol':1e-10})
        if not fit.success or not np.isfinite(fit.x).all():raise RuntimeError('Compound count fitting failed: '+str(fit.message))
        self.theta=fit.x;self.diagnostics={'q':float(expit(fit.x[-1])),'objective':float(fit.fun),'iterations':int(fit.nit),'n':len(yy),'converged':bool(fit.success)}
        return self
    def predict(self,X):
        xx=self.scaler.transform(self.imputer.transform(X));xx=np.column_stack([np.ones(len(xx)),xx]);pred=np.exp(np.clip(xx@self.theta[:-1],-10,10))
        if not np.isfinite(pred).all():raise ValueError('Invalid prediction')
        return pred
