"""Independent per-match presence count for V301 (no feature cache)."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def main():
    root = Path(__file__).resolve().parents[1]
    data = root/'data'
    folder = root/'experiments/results/V301'
    if len(sys.argv)>1:
        folder = Path(sys.argv[1])
    report=json.loads((folder/'run_status.json').read_text())
    matches = pd.read_parquet(data/'open_matches.parquet', columns=['match_id','kickoff_utc'],
                              filters=[('kickoff_utc','<',pd.Timestamp('2025-12-01'))])
    ids = pd.Index(matches.match_id)
    release = (matches.kickoff_utc + pd.Timedelta(hours=3)).to_numpy('datetime64[ns]')
    present = np.zeros((len(ids),1024),dtype=bool)
    for batch in pq.ParquetFile(data/'feed1_events.parquet').iter_batches(
            batch_size=500000,columns=['match_id','event_time','event']):
        rows = ids.get_indexer(batch.column(0).to_numpy(zero_copy_only=False))
        times = batch.column(1).to_numpy(zero_copy_only=False).astype('datetime64[ns]')
        labels = batch.column(2).dictionary_encode()
        mapping = [int(s[5:]) if s and re.fullmatch(r'event[0-9]+',s) else 1024
                   for s in labels.dictionary.to_pylist()]
        codes = np.array(mapping+[1024])[labels.indices.fill_null(len(mapping)).to_numpy(zero_copy_only=False)]
        valid = (rows>=0) & (times<release[rows]) & (codes<1024)
        present[rows[valid], codes[valid]]=True
    result={}
    for i,month in enumerate(('03','06','09'),1):
        train=release<np.datetime64(f'2025-{month}-01')
        counts=present[train].sum(axis=0)
        top=np.argsort(-counts,kind='stable')[:20]
        result[f'F{i}']=dict(train_n=int(train.sum()), codes=top.tolist(), counts=counts[top].tolist())
    (folder/'vocabulary.json').write_text(json.dumps(result,indent=2)+'\n')
    for fid, item in result.items():
        fold=report['folds'][fid]
        assert fold['train_n']==item['train_n']
        for side in ('home','away'):
            assert [c for c in fold['features'] if c.startswith(side+'_event')]==[
                f'{side}_event{k}' for k in item['codes']]
    print('All three vocabularies match')

if __name__=='__main__':
    main()
