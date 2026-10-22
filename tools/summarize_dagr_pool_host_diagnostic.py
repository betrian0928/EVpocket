"""Strict arithmetic/coverage audit of the four-arm pool diagnostic, not acceptance."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from summarize_dagr_gpu_study import exact_heads

def analyze(path):
    raw=path.read_bytes();d=json.loads(raw)
    assert d['benchmarkKind']=='pool_host_handoff_diagnostic' and d['completed'] and not d.get('failure')
    assert d['performanceEvidence'] is False and d['windowEndUs']-d['windowStartUs']==50000
    assert d['usageDelta']==[0,0,0,24,0,24,0]
    names=d['poolProfileNames'];rows=d['samples']
    assert len(names)==26 and len(rows)==40 and Counter(r['mode'] for r in rows)=={0:10,1:10,2:10,3:10}
    for i,r in enumerate(rows):
        assert r['mode']==[0,1,2,3,3,2,1,0][i%8]
        assert r['callerEndNs']-r['callerStartNs']==r['callerWallNs'] and r['callerWallNs']>=0
        if i:assert r['callerStartNs']>=rows[i-1]['callerEndNs']
        exact_heads(r['heads'])
        v=r['poolProfile'];assert len(v)==26 and v[0]==1 and all(isinstance(x,int) and x>=0 for x in v)
        assert v[6]==sum(v[9:22]), 'Preparation phase closure'
        assert v[5]==v[6]+v[22]+v[23]+v[24], 'Engine phase closure'
        assert v[1]==v[2]+v[3]+v[4]+v[5]+v[25], 'JNI phase closure'
    arms={}
    for mode,label in enumerate(d['modeNames']):
        selected=[r for r in rows if r['mode']==mode]
        arms[label]={name:dict(meanNs=statistics.mean(r['poolProfile'][i] for r in selected),
                              p50Ns=statistics.median(r['poolProfile'][i] for r in selected))
                     for i,name in enumerate(names) if name.endswith('Ns')}
    return dict(source=dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest()),session=d['session'],
                diagnosticReceiptConsistent=True,productionPerformanceAccepted=False,
                sampleCount=40,exactHeads=True,nonOverlappingPhaseClosure=True,arms=arms,
                interpretation='Profiler ON in every arm. Ten samples per arm; parent and child timings overlap. Copy and validation work are removed as intended, while later preparation time varies. Scheduling/frequency/cache explanations need independent trace evidence; these means alone do not establish cause or production speedup.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('inputs',nargs='+',type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();result=[analyze(p) for p in args.inputs]
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([dict(session=r['session'],diagnosticReceiptConsistent=True,sampleCount=r['sampleCount']) for r in result]))
