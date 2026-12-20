"""Compare mean calibration and removal of the median component."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_THREADS'):
    os.environ[key]='4'
import csv,json,sys,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
from run_v404_v407 import frame,matrix,prediction
from v3_oof import T,h,results
from src.v3_blend import joint
from v3_registry import register,control

ID='V519';OUT=results/ID

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError(OUT)
    if control()!='V417S1.eps1e5':raise ValueError('Frozen control changed')
    frames=[];audit={}
    for i in (1,2,3):
        inner=pd.read_parquet(results/'V403'/f'inner_F{i}.parquet')
        outer=pd.read_parquet(results/'V403'/f'outer_F{i}.parquet')
        timestamps=h.loc[inner.index,'kickoff_utc'];split=timestamps.min()+pd.Timedelta(days=15)
        train=(h.loc[inner.index,'availability_time']<split).to_numpy()
        calibrate=(timestamps>=split).to_numpy()
        if train.sum()<100 or calibrate.sum()<100:raise ValueError('Insufficient chronological inner samples')
        if h.loc[inner.index[train],'availability_time'].max() >= timestamps[calibrate].min():raise ValueError('Temporal overlap')
        y=h.loc[inner.index,T].to_numpy(float);arr=matrix(inner)
        cross,w=joint(y[train],arr[train],arr[calibrate],finite_difference_step=1e-5)
        yy=y[calibrate];scales=[]
        for k in range(4):
            good=np.isfinite(yy[:,k]) & np.isfinite(cross[:,k]);scales.append(float(yy[good,k].mean()/cross[good,k].mean()))
        scales=np.asarray(scales)
        if not np.isfinite(scales).all() or (scales<=0).any():raise ValueError('Invalid calibration')
        leader=prediction('V417S1.eps1e5',i,outer.index)
        mean_only=prediction('V303A.without_median',i,outer.index)
        variants={'calibrated':pd.DataFrame(leader*scales,index=outer.index,columns=T),
                  'mean_only':pd.DataFrame(mean_only,index=outer.index,columns=T),
                  'half_mean':pd.DataFrame(.5*(leader+mean_only),index=outer.index,columns=T)}
        frames.append(frame(i,variants));audit[str(i)]={'train_rows':int(train.sum()),'calibration_rows':int(calibrate.sum()),'split':str(split),'scale':scales.tolist(),'weights':w}
    register(ID,'Mean calibration and median removal, chronological inner split',time.perf_counter()-start,{'folds':audit,'config':'configs/v519.json','scope':'mean calibration after selected leader, no independent holdout'},frames,list(variants),baseline='V417S1.eps1e5')

if __name__=='__main__':
    try:run()
    except BaseException as exc:
        OUT.mkdir(exist_ok=True);p=OUT/'run_status.json';p.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
        log=ROOT/'experiments/experiment_log.csv'
        with log.open(newline='') as f:r=csv.DictReader(f);rows=list(r);fields=r.fieldnames
        if not any(row['experiment_id']==ID for row in rows):
            row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V5-CALIBRATION',status='failed',baseline_id='V417S1.eps1e5',validation_folds='F1-F3',feature_set='mean calibration and median removal',model='diagnostic',seed='42',artifact=str(p),notes=repr(exc))
            with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
