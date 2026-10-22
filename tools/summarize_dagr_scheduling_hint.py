"""Strict audit of bounded periodic Android hint experiments, descriptive only."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
from summarize_dagr_gpu_study import exact_heads
from summarize_dagr_host_kernel_candidates import require, integer, boolean, unique_object, reject_constant


def audit(d):
    require(d.get('schemaVersion') in (1,2) and d.get('benchmarkKind') == 'scheduling_hint_diagnostic','Wrong diagnostic schema')
    foreground=d['schemaVersion']==2
    if foreground or 'foregroundHarness' in d:
        require(d.get('foregroundHarness') is foreground,'Foreground schema flag mismatch')
    require(d.get('completed') is True and d.get('phase') == 'complete' and 'failure' not in d,'Incomplete diagnostic')
    require(d.get('productionPerformanceAccepted') is False,'Diagnostic must not claim acceptance')
    require(d.get('session') in ('20260907_175621','20260907_175739'),'Unknown session')
    require(d.get('nodes') == (125874 if d['session'].endswith('175621') else 89858),'Fixed window nodes changed')
    require(d.get('staticChannels') is True and d.get('poolCandidates') is False and d.get('layer2Mode') == 0,'Model modes changed')
    require((d.get('periodNs'),d.get('targetNs'),d.get('warmCountPerBlock'),d.get('measuredCountPerBlock')) == (200000000,100000000,8,24),'Experiment cadence changed')
    order={'abba':[False,True,True,False],'baab':[True,False,False,True]}.get(d.get('orderName'))
    require(order is not None and d.get('modeOrder') == order,'Unknown block order')
    blocks=d.get('blocks'); require(isinstance(blocks,list) and len(blocks)==4,'Incomplete blocks')
    require(isinstance(d.get('fixture'),dict) and isinstance(d.get('savedRoi'),str) and d['savedRoi'],'Missing original input identity')
    output=[]; arms={False:[],True:[]}
    for bi,b in enumerate(blocks):
        require(b.get('index')==bi and b.get('enabled') is order[bi] and b.get('completed') is True,'Block state mismatch')
        require(b.get('sessionCreated') is order[bi] and b.get('sessionClosed') is True,'Session lifecycle mismatch')
        require(b.get('reportedWorkCount') == (32 if order[bi] else 0),'Hint reporting count mismatch')
        for side in ('Before','After'):
            integer(b.get('processImportance'+side),'process importance')
            boolean(b.get('powerIsInteractive'+side),'screen state')
        if foreground:
            for side in ('Before','After'):
                require(b.get('activityResumed'+side) is True and b['processImportance'+side]==100 and b['powerIsInteractive'+side] is True,'Foreground state changed')
        samples=b.get('samples'); heads=b.get('headComparisons')
        require(isinstance(samples,list) and len(samples)==32 and isinstance(heads,list) and len(heads)==32,'Incomplete samples or heads')
        measured=[]; last_end=None
        for i,(s,h) in enumerate(zip(samples,heads)):
            require(s.get('index')==i and s.get('warmup') is (i<8),'Warmup/index mismatch')
            exact_heads(h)
            c=s.get('clocks');require(isinstance(c,list) and len(c)==10,'Missing raw clocks')
            for v in c: integer(v,'clock')
            require(0<=c[0]<3 and 0<=c[5]<3 and c[9]==d['threadId'],'Thermal/thread identity mismatch')
            require(0<c[1]<=c[4]<=c[6]<=c[7]<=c[8] and c[2]<=c[3],'Invalid clock ordering')
            require(last_end is None or c[1]>=last_end,'Overlapping cycles');last_end=c[8]
            require(s['callerWallNs']==c[4]-c[1] and s['callerThreadCpuNs']==c[3]-c[2],'Raw duration mismatch')
            require(s['cycleNs']==c[8]-c[1] and s['hintOverheadNs']==c[7]-c[6],'Cadence/overhead mismatch')
            require(s['cycleNs']>=d['periodNs'],'Period pacing missing')
            require(0<=s['callerThreadCpuNs']<=s['callerWallNs']+100000 and s['observerNs']==0,'CPU/observer boundary changed')
            require(0<=s['gpuNs']<=s['callerWallNs'] and 0<s['pipelineWallNs']<=s['callerWallNs'],'Pipeline/GPU boundary invalid')
            require(isinstance(s.get('stages'),list) and s['stages'],'Missing stages')
            require(sum(integer(t['gpuNs'],'stage gpu') for t in s['stages'])==s['gpuNs'],'GPU parent sum mismatch')
            if i>=8: measured.append(s)
        metrics=('callerWallNs','callerThreadCpuNs','gpuNs','hintOverheadNs','cycleNs')
        means={k:fmean(s[k] for s in measured)/1e6 for k in metrics}
        rows=dict(index=bi,enabled=order[bi],samples=24,meanMs=means,processImportance=[b['processImportanceBefore'],b['processImportanceAfter']],interactive=[b['powerIsInteractiveBefore'],b['powerIsInteractiveAfter']],maxThermal=max(max(s['clocks'][0],s['clocks'][5]) for s in samples))
        output.append(rows);arms[order[bi]].append(means)
    deltas={k:fmean(b[k] for b in arms[True])-fmean(a[k] for a in arms[False]) for k in output[0]['meanMs']}
    return dict(session=d['session'],order=d['orderName'],foregroundHarness=foreground,diagnosticReceiptConsistent=True,productionPerformanceAccepted=False,
        blocks=output,descriptiveBminusAMeanMs=deltas,scope='Equal-weight block means only. No IID resampling or acceptance rule. Periodic fixed-input work is not live inference throughput; block carryover and temperature/order drift require independent reverse-order checks.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    rows=[]
    for path in a.inputs:
        raw=path.read_bytes();d=json.loads(raw,object_pairs_hook=unique_object,parse_constant=reject_constant)
        result=audit(d);result['source']={'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()};rows.append(result)
    a.output.write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps([{'session':r['session'],'order':r['order'],'validated':True,'deltasMs':r['descriptiveBminusAMeanMs']} for r in rows]))
if __name__=='__main__':main()
