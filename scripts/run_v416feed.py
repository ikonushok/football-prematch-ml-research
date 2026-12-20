"""Rerun full development pipeline with event feature block removed."""
import csv,json,subprocess,sys
from pathlib import Path
from run_v415r1 import run, ROOT

ID='V416F1'
OUT=ROOT/'experiments/results'/ID

if __name__ == '__main__':
    try:
        run(experiment_id=ID, delay_hours=3, drop_feed=True)
    except Exception as exc:
        if OUT.exists():
            artifact=OUT/'run_status.json';artifact.write_text(json.dumps({'experiment_id':ID,'status':'failed','error':repr(exc)},indent=2)+'\n')
            log=ROOT/'experiments/experiment_log.csv'
            with log.open(newline='') as f:
                reader=csv.DictReader(f);rows=list(reader);fields=reader.fieldnames
            if not any(row['experiment_id']==ID for row in rows):
                row=dict.fromkeys(fields,'');row.update(experiment_id=ID,hypothesis_id='V4-AUDIT',status='failed',baseline_id='V417S1.eps1e5',validation_folds='F1-F3',feature_set='full retraining without event feature block',model='diagnostic',seed='42',artifact=str(artifact.relative_to(ROOT)),notes=repr(exc))
                with log.open('a',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
        raise
    finally:
        subprocess.run([sys.executable,str(ROOT/'scripts/update_metrics_summary.py')],check=True)
