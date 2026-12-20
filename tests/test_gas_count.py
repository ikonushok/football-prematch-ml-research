import unittest
import numpy as np
import pandas as pd
from src.gas_count import prepare,predict_prepared,fit_prepared

class GASTest(unittest.TestCase):
    def fixture(self):
        n=200
        k=pd.Timestamp('2024-01-01')+pd.to_timedelta(np.arange(n)//2,unit='D')
        d=pd.DataFrame({'match_id':np.arange(n),'kickoff_utc':k,'availability_time':k+pd.Timedelta(hours=3),'home_team_id':np.arange(n)%4,'away_team_id':(np.arange(n)+1)%4,'league_id':1,'season_id':1,'home_goals_90':np.arange(n)%4,'away_goals_90':np.arange(n)%3})
        p=pd.DataFrame({'home_goals_90_prior':np.ones(n)*1.5,'away_goals_90_prior':np.ones(n)},index=d.match_id)
        return d,p
    def test_future_and_same_kickoff_invariance_and_jit(self):
        d,p=self.fixture();x=prepare(d,p,'goals');params=(.08,.08,180.)
        base=predict_prepared(x,params);np.testing.assert_allclose(base,predict_prepared(x,params,use_jit=False),rtol=0,atol=1e-12)
        d.loc[0,'home_goals_90']=30;change=predict_prepared(prepare(d,p,'goals'),params)
        np.testing.assert_array_equal(base[:2],change[:2]);self.assertTrue(np.any(base[2:]!=change[2:]))
    def test_fitting_and_mask(self):
        d,p=self.fixture();x=prepare(d,p,'goals');params,info=fit_prepared(x,np.ones(len(d),bool))
        self.assertTrue(info['success']);self.assertTrue(np.isfinite(params).all())

    def test_synthetic_recovery_improves_likelihood(self):
        rng=np.random.default_rng(42);n=1600
        kickoff=pd.Timestamp('2020-01-01')+pd.to_timedelta(np.arange(n)*4,unit='h')
        home=rng.integers(0,12,n);away=(home+rng.integers(1,12,n))%12
        d=pd.DataFrame({'match_id':np.arange(n),'kickoff_utc':kickoff,'availability_time':kickoff+pd.Timedelta(hours=3),
                        'home_team_id':home,'away_team_id':away,'league_id':1,'season_id':1,
                        'home_goals_90':np.full(n,np.nan),'away_goals_90':np.full(n,np.nan)})
        p=pd.DataFrame({'home_goals_90_prior':np.full(n,1.5),'away_goals_90_prior':np.full(n,1.1)},index=d.match_id)
        prepared=prepare(d,p,'goals')
        for i in range(n):
            expected=predict_prepared(prepared,(.16,.08,180.))[i]
            prepared[5][i]=rng.poisson(expected)
        fitted,info=fit_prepared(prepared,np.ones(n,bool))
        def loss(params):
            pred=predict_prepared(prepared,params)
            return np.mean(pred-prepared[5]*np.log(pred))
        self.assertLess(loss(fitted),loss((0.,0.,180.))-.001)
        self.assertGreater(fitted[0]+fitted[1],.02)

if __name__=='__main__':unittest.main()
