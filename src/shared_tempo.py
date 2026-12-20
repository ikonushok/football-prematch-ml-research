"""Joint Poisson total intensities with a shared low-rank match-tempo factor."""
import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor


def objective_gradient(theta,X,y,*,shared_loading=False,ridge=.01):
    p=X.shape[1];beta=theta[:p];bg,bc=theta[p:p+2]
    alpha=1. if shared_loading else theta[p+2]
    factor=X@beta;raw_g=bg+factor;raw_c=bc+alpha*factor
    eta_g=np.clip(raw_g,-12,12);eta_c=np.clip(raw_c,-12,12)
    grad=np.zeros_like(theta);loss=0.
    for j,(eta,raw,loading) in enumerate(((eta_g,raw_g,1.),(eta_c,raw_c,alpha))):
        valid=np.isfinite(y[:,j]);n=valid.sum()
        if not n:raise ValueError('No valid totals')
        mu=np.exp(eta[valid]);yy=y[valid,j];loss+=.5*float(np.mean(mu-yy*eta[valid]))
        g=np.zeros(len(y));g[valid]=.5*(mu-yy)/n*((raw[valid]>-12)&(raw[valid]<12))
        grad[:p]+=loading*(X.T@g);grad[p+j]=g.sum()
        if j==1 and not shared_loading:grad[p+2]=g@factor
    loss+=.5*ridge*float(beta@beta);grad[:p]+=ridge*beta
    if not shared_loading:
        loss+=.0005*(alpha-1.)**2;grad[p+2]+=.001*(alpha-1.)
    return loss,grad


class SharedTempo:
    def __init__(self, *, shared_loading=False,ridge=.01,max_iter=400):
        self.shared_loading=shared_loading;self.ridge=ridge;self.max_iter=max_iter
    def fit(self,X,y):
        y=np.asarray(y,dtype=float)
        if y.ndim!=2 or y.shape[1]!=2 or np.isinf(y).any() or (y[np.isfinite(y)]<0).any():raise ValueError('Invalid total counts')
        self.imputer=SimpleImputer(strategy='median');self.scaler=StandardScaler()
        x=self.scaler.fit_transform(self.imputer.fit_transform(X));p=x.shape[1]
        if any(not np.isfinite(y[:,j]).any() for j in (0,1)):raise ValueError('Missing targets')
        first=PoissonRegressor(alpha=self.ridge,max_iter=300,tol=1e-6).fit(x[np.isfinite(y[:,0])],y[np.isfinite(y[:,0]),0])
        init=np.r_[first.coef_,first.intercept_,np.log(max(np.nanmean(y[:,1]),.01))]
        if not self.shared_loading:init=np.r_[init,1.]
        bounds=[(-5.,5.)]*p+[(-5.,5.),(-5.,5.)]+([] if self.shared_loading else [(-4.,4.)])
        result=minimize(
            lambda th:objective_gradient(th,x,y,shared_loading=self.shared_loading,ridge=self.ridge),init,
            method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':self.max_iter,'ftol':1e-10})
        if not result.success or not np.isfinite(result.x).all():raise RuntimeError('Shared tempo fitting failed: '+str(result.message))
        self.theta=result.x;self.diagnostics={'iterations':int(result.nit),'objective':float(result.fun),'loading':1. if self.shared_loading else float(result.x[-1]),'converged':bool(result.success)}
        return self
    def predict(self,X):
        x=self.scaler.transform(self.imputer.transform(X));p=x.shape[1];z=x@self.theta[:p];alpha=1. if self.shared_loading else self.theta[p+2]
        return np.column_stack([np.exp(np.clip(self.theta[p]+z,-12,12)),np.exp(np.clip(self.theta[p+1]+alpha*z,-12,12))])
