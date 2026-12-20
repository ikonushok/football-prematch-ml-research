"""Independently replay the previously measured simpler V321 reserve."""
import json
import sys
import time
from pathlib import Path
import run_v335 as reserve
from run_v402 import ROOT,add_diagnostic


def run(key):
    if key not in ('V417RES1','V417RES2','V417OUT1'):
        raise ValueError(key)
    out=ROOT/'experiments/results'/key
    out.mkdir(parents=True,exist_ok=False)
    reserve.out=out
    started=time.perf_counter()
    reserve.lock()
    label = 'outage' if key == 'V417OUT1' else 'replay'
    reserve.replay(label)
    stats=json.loads((out/(label+'.json')).read_text())
    report={'experiment_id':key,'status':'completed','baseline_id':'V321.joint','runtime_seconds':time.perf_counter()-started,
            'stats':stats,'scope':'V321 F3 raw replay with real missing feed file' if key == 'V417OUT1' else 'V321 F3 raw replay; lock parameters reconstructed from saved development artifacts; not a full F1-F3 offline release'}
    path=out/'run_status.json';path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    add_diagnostic(key,'V321.joint','simplified model V321 replay',report['runtime_seconds'],str(path.relative_to(ROOT)),report['scope'])

if __name__=='__main__':
    run(sys.argv[1])
