"""Audit UTC gates against independent whole-match code counts."""
from run_r11c import *
from src.event_inventory import code_totals
from run_v301 import digest
import re

out=Path('experiments/results/V302')
out.mkdir(exist_ok=True)
tick=time.perf_counter()
filt=[('kickoff_utc','<',pd.Timestamp('2025-12-01'))]
d=attach_fixed_result_availability(build_canonical_matches(*[
    pd.read_parquet(f'data/{s}_matches.parquet',filters=filt) for s in ('open','core')])).reset_index(drop=True)
ids=pd.Index(d.match_id)
release=d.availability_time.to_numpy('datetime64[ns]')
d.to_parquet(out/'matches.parquet')
report={}
for i in (1,2,3):
    path=Path(f'data/feed{i}_events.parquet')
    pf=pq.ParquetFile(path)
    print(i,pf.schema_arrow.field('event_time'),flush=True)
    total=excluded=nulls=equal=0
    matrix=sparse.csr_matrix((len(d),3072),dtype=np.int32)
    for b in pf.iter_batches(batch_size=650000,columns=['match_id','event_time','event','side']):
        rows=ids.get_indexer(b.column(0).to_numpy(zero_copy_only=False))
        ts=b.column(1).to_numpy(zero_copy_only=False)
        valid=rows>=0
        bound=release[rows]
        gate=valid & (ts<bound)
        for unit in ['ms','us','ns']:
            dtype=f'datetime64[{unit}]'
            assert np.array_equal(gate,valid & (ts.astype(dtype)<bound.astype(dtype)))
        total+=int(valid.sum())
        excluded+=int((valid & ~gate).sum())
        nulls+=int((valid & np.isnat(ts)).sum())
        equal+=int((valid & (ts==bound)).sum())
        def decode(col,fun):
            enc=b.column(col).dictionary_encode()
            return np.array([fun(s) for s in enc.dictionary.to_pylist()]+[fun('')])[enc.indices.fill_null(len(enc.dictionary)).to_numpy(zero_copy_only=False)]
        codes=decode(2,lambda s:int(s[5:]) if re.fullmatch('event[0-9]+',s) else -1)
        sides=decode(3,lambda s: {'home':0,'away':1}.get(s,2))
        keep=gate & (codes>=0)&(codes<1024)
        matrix+=sparse.csr_matrix((np.ones(keep.sum(),np.int32),(rows[keep],3*codes[keep]+sides[keep])),shape=matrix.shape)
    ref=event_matrix([path],d)
    assert (code_totals(matrix)!=code_totals(ref)).nnz==0
    dest=out/f'feed{i}.npz'
    sparse.save_npz(dest,matrix)
    report[str(i)]=dict(source=digest(path),cache=digest(dest),unit=str(pf.schema_arrow.field('event_time')),total=total,excluded=excluded,nulls=nulls,equal=equal,retained=int(matrix.sum()))
    print(report[str(i)],flush=True)
    (out/'progress.json').write_text(json.dumps(report,indent=2))
(out/'run_status.json').write_text(json.dumps(dict(experiment_id='V302',status='completed',publication='HOLD',feeds=report,matches=digest(out/'matches.parquet'),runtime_seconds=time.perf_counter()-tick),indent=2))
