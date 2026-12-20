import unittest
import numpy as np
import pandas as pd
from src.match_sequences import build_match_sequences

class MatchSequenceTest(unittest.TestCase):
    def test_strict_release_equal_kickoff_and_future(self):
        t=pd.to_datetime(['2024-01-01 09:00','2024-01-01 12:00','2024-01-01 12:00','2024-01-02 12:00'])
        d=pd.DataFrame({'match_id':range(4),'kickoff_utc':t,'availability_time':t+pd.Timedelta(hours=3),'home_team_id':[1,1,1,1],'away_team_id':[2,2,3,2],
                        'home_goals_90':[1,2,3,4],'away_goals_90':[0,1,0,1],'home_corners_90':[2,3,4,5],'away_corners_90':[2,4,5,6]})
        a=build_match_sequences(d,length=3)
        self.assertTrue((a[:3]==0).all());self.assertGreater(float(a[3].sum()),0)
        d.loc[3,'home_goals_90']=999;b=build_match_sequences(d,length=3)
        np.testing.assert_array_equal(a[:4],b[:4])
    def test_invalid_times(self):
        d=pd.DataFrame({'match_id':[1],'kickoff_utc':[pd.Timestamp('2024-01-01')],'availability_time':[pd.Timestamp('2024-01-01')],
                        'home_team_id':[1],'away_team_id':[2],'home_goals_90':[0],'away_goals_90':[0],'home_corners_90':[0],'away_corners_90':[0]})
        with self.assertRaises(ValueError):build_match_sequences(d)

if __name__=='__main__':unittest.main()

class SequenceModelTest(unittest.TestCase):
    def test_padding_and_prediction(self):
        from src.sequence_count import fit_sequence,predict_sequence,reverse_histories
        rng=np.random.default_rng(42);n=64;x=rng.normal(size=(n,4)).astype('float32');seq=np.zeros((n,2,4,9),dtype='float32')
        seq[:,:,2:,0]=rng.uniform(0,1,(n,2,2));seq[:,:,2:,4]=1
        y=rng.poisson(2,size=(n,4)).astype('float32');y[0,2]=np.nan
        reversed_seq=reverse_histories(seq)
        np.testing.assert_array_equal(reversed_seq[:,:,:2],seq[:,:,:2])
        np.testing.assert_array_equal(reverse_histories(reversed_seq),seq)
        model,loss=fit_sequence(x,seq,y,use_sequence=True,epochs=1,batch_size=32)
        pred=predict_sequence(model,x,seq,use_sequence=True)
        self.assertEqual(pred.shape,(n,4));self.assertTrue(np.isfinite(pred).all());self.assertEqual(len(loss),1)
