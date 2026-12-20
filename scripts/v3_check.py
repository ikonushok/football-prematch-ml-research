"""Recalculate development scores from persisted predictions and launch controls."""
from v3_oof import *
import csv


def check():
    leader='R11C.corrected'
    rows=list(csv.DictReader(open('experiments/experiment_log.csv')))
    for row in rows:
        k=row['experiment_id']
        if not row['mae_home_goals'] or not k.startswith('V3') or row['validation_folds']!='F1-F3':
            continue
        r=json.load(open(row['artifact']))
        assert row['baseline_id']==leader,(k,row['baseline_id'],leader)
        scores=[]
        n=r['winner']
        for i in [1,2,3]:
            f=pd.read_parquet(results/k/f'F{i}.parquet')
            actual=reference(i,leader)
            pd.testing.assert_frame_equal(actual,get(f,'leader'),check_exact=True)
            truth=h.loc[actual.index,T]
            pd.testing.assert_frame_equal(truth,f[T],check_exact=True)
            ref=count_metrics(truth,actual)
            metrics=count_metrics(truth,get(f,n))
            assert metrics==r['metrics'][str(i)][n]
            scores.append(np.mean([metrics[m]['value']/ref[m]['value'] for m in ref]))
        score=r['bootstrap'][n][0]['score']
        np.testing.assert_allclose(scores,r['bootstrap'][n][0]['fold_scores'],atol=1e-12,rtol=0)
        if score<1:
            leader=k+'.'+n
        print(k,n,round(100*(1-score),5),leader)
    assert leader==control()
    print('Leader vs R11C',paired_macro_bootstrap([joined(i,{'candidate':reference(i)},'R11C.corrected') for i in range(1,4)],base='leader',candidate='candidate'))


if __name__=='__main__':
    check()
