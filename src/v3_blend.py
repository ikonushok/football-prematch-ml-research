"""Small OOF-only convex ensembles and count calibration."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy


def six(x):
    return np.column_stack((x,x[:,:2].sum(1),x[:,2:].sum(1)))


def errors(y,p):
    return np.r_[np.nanmean(abs(six(y)-six(p)),axis=0),
                 2*np.nanmean(p-y+xlogy(y,y/np.maximum(p,1e-9)),axis=0)]


def joint(y,x,z,finite_difference_step=None,analytic_jac=False):
    # rows x targets x components
    n=x.shape[2]
    uniform=np.full((4,n),1/n)
    norm=np.maximum(errors(y,x.mean(2)),1e-8)
    def objective(flat):
        w=flat.reshape(4,n)
        p=np.einsum('ijk,jk->ij',x,w)
        return (errors(y,p)/norm).mean()+.001*((w-uniform)**2).sum()
    def gradient(flat):
        w=flat.reshape(4,n)
        p=np.einsum('ijk,jk->ij',x,w)
        targets=six(y)
        predicted=six(p)
        grad=np.zeros_like(p)
        for j in range(6):
            valid=np.isfinite(targets[:,j]) & np.isfinite(predicted[:,j])
            if not valid.any():
                raise ValueError('No valid rows for MAE')
            value=np.zeros(len(y))
            value[valid]=np.sign(predicted[valid,j]-targets[valid,j])/(valid.sum()*norm[j]*10)
            if j<4:
                grad[:,j]+=value
            else:
                first=0 if j==4 else 2
                grad[:,first:first+2]+=value[:,None]
        for j in range(4):
            valid=np.isfinite(y[:,j]) & np.isfinite(p[:,j])
            if not valid.any() or (p[valid,j]<=0).any():
                raise ValueError('Invalid values for deviance gradient')
            grad[valid,j]+=2*(1-y[valid,j]/p[valid,j])/(valid.sum()*norm[6+j]*10)
        return (np.einsum('ij,ijk->jk',grad,x)+.002*(w-uniform)).ravel()
    options={'maxiter':150,'ftol':1e-8}
    if finite_difference_step is not None:
        if finite_difference_step <= 0:
            raise ValueError('finite_difference_step must be positive')
        options['eps'] = float(finite_difference_step)
    fit=minimize(objective,uniform.ravel(),method='SLSQP',jac=gradient if analytic_jac else None,bounds=[(0,1)]*(4*n),
                 constraints={'type':'eq','fun':lambda w:w.reshape(4,n).sum(1)-1},
                 options=options)
    if not fit.success:
        raise ValueError(fit.message)
    w=fit.x.reshape(4,n)
    return np.einsum('ijk,jk->ij',z,w),w.tolist()


def correction(y,p,q,x,z,ridge=1.,export=None):
    """Fit bounded log-rate corrections; preprocessing uses inner forecasts only."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
    a=pipe.fit_transform(x).clip(-4,4)
    b=pipe.transform(z).clip(-4,4)
    pred=q.copy()
    coefs=[]
    for t in range(4):
        ok=np.isfinite(y[:,t])
        u=a[ok]
        score=(y[ok,t]-p[ok,t])/p[ok,t].clip(.25)
        beta=np.linalg.solve(u.T@u/len(u)+ridge*np.eye(u.shape[1]),u.T@score/len(u))
        coefs.append(beta.tolist())
        pred[:,t]*=np.exp(np.clip(b@beta,-.25,.25))
    if export is not None:
        export.update(beta=coefs,mean=pipe[-1].mean_.tolist(),scale=pipe[-1].scale_.tolist())
    return pred


def align_components(train, valid, ix, test):
    if set(train)!=set(valid):
        raise ValueError('Different component names')
    return (np.stack([train[n].loc[ix].values for n in train],axis=2),
            np.stack([valid[n].loc[test].values for n in train],axis=2))
