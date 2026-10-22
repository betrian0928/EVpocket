"""Audit the foreground host attribution experiment, including trace and raw device receipts.

This is diagnostic evidence, never candidate performance acceptance.
"""
from collections import defaultdict
from pathlib import Path
import argparse,csv,hashlib,json,re,statistics
from summarize_dagr_gpu_study import exact_heads

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('folder',type=Path)
args=parser.parse_args();folder=args.folder
def read_csv(name):
    return list(csv.DictReader((folder/name).open(newline='')))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def key(arm):
    m=re.fullmatch(r'DAGR_measured_(\d{8}_\d{6})_(\d)_(\d+)',arm);assert m,arm
    session,mode,index=m.groups();mode=int(mode);index=int(index)
    assert mode==[0,1,2,3,3,2,1,0][index%8]
    return session,mode,index

native_names=('shape','acquire','finite','domain','transpose','sample','pack','release')
expected_phases={'DAGR_block1_prepare_'+n for n in native_names+('jni',)}|{
    'DAGR_pool_eventCopy','DAGR_pool_eventValidation','DAGR_pool_tapPrepare',
    'DAGR_pool_arithmeticClassify','DAGR_pool_positionValidation'}
phases=defaultdict(list)
for row in read_csv('phase-cpu-frequency.csv'):phases[int(row['id'])].append(row)
assert len(phases)==80*len(expected_phases),len(phases)
samples=[];by_run=defaultdict(dict)
for pid,parts in phases.items():
    first=parts[0];session,mode,index=key(first['arm']);name=first['name']
    assert name in expected_phases and name not in by_run[(session,mode,index)]
    assert len({p['cpu'] for p in parts})==len(parts)
    assert all(p['name']==name and p['arm']==first['arm'] and p['dur']==first['dur'] for p in parts)
    wall=int(first['dur']);running=sum(int(p['total_running_on_cpu_ns']) for p in parts)
    covered=sum(int(p['running_with_frequency_ns']) for p in parts)
    assert 0<covered==running<=wall
    weighted=sum(int(p['running_with_frequency_ns'])*float(p['weighted_frequency_khz']) for p in parts)/covered
    row=dict(session=session,mode=mode,index=index,phase=name,wallNs=wall,runningNs=running,
             offCpuNs=wall-running,runningWeightedFrequencyKhz=weighted,
             cores=[int(p['cpu']) for p in parts])
    samples.append(row);by_run[(session,mode,index)][name]=row
assert len(by_run)==80
for phases_in_run in by_run.values():
    assert set(phases_in_run)==expected_phases
    assert sum(phases_in_run['DAGR_block1_prepare_'+n]['wallNs'] for n in native_names)<=phases_in_run['DAGR_block1_prepare_jni']['wallNs']

gpu=read_csv('gpu-frequency-overlap.csv');assert len(gpu)==80
gpu_by_run={key(r['name']):r for r in gpu};assert set(gpu_by_run)==set(by_run)
sources=[];clock_constraints=[];trace_boundary_costs=[]
for session in ['20260907_175621','20260907_175739']:
    path=folder/f'dagr-pool-host-breakdown-{session}-foreground.json';d=json.loads(path.read_text())
    assert d['completed'] is True and not d.get('failure') and d['schemaVersion']==2
    assert d['performanceEvidence'] is False and d['foregroundHarness'] is True and d['block1PreparationTrace'] is True
    assert d['modeNames']==['reference','borrow','validated','borrow_validated_vector']
    assert d['usageDelta']==[0,0,0,24,0,24,0,12,0,0,0,0,0]
    before,after=d['foregroundBefore'],d['foregroundAfter']
    for state in [before,after]:
        assert state['processImportance']==100 and state['activityResumed'] is True and state['interactive'] is True
    assert 0<before['lifecycleEpoch']==after['lifecycleEpoch']
    assert len(d['samples'])==40
    for index,s in enumerate(d['samples']):
        expected=(session,[0,1,2,3,3,2,1,0][index%8],index);assert s['mode']==expected[1]
        assert before['hostNs']<=s['callerStartNs']<=s['callerEndNs']<=after['hostNs']
        assert s['callerEndNs']-s['callerStartNs']==s['callerWallNs']
        if index:assert s['callerStartNs']>=d['samples'][index-1]['callerEndNs']
        exact_heads(s['heads'])
        trace_gpu=gpu_by_run[expected]
        assert int(trace_gpu['covered_ns'])==int(trace_gpu['dur'])
        # Trace markers enclose the caller clocks and can themselves be preempted.
        # Require one common clock-epoch offset that encloses every run; do not
        # assume an arbitrary maximum tracing overhead or subtract it from wall.
        boundary=int(trace_gpu['dur'])-s['callerWallNs'];assert boundary>=0
        trace_boundary_costs.append(boundary)
        clock_constraints.append((int(trace_gpu['ts'])-s['callerStartNs'],
                                  int(trace_gpu['ts'])+int(trace_gpu['dur'])-s['callerEndNs']))
    sources.append(dict(path=str(path),sha256=sha(path),runId=d['runId']))
offset_low=max(c[0] for c in clock_constraints);offset_high=min(c[1] for c in clock_constraints)
assert offset_low<=offset_high, ('No common clock offset encloses all runs',offset_low,offset_high)

grouped=defaultdict(list)
for s in samples:grouped[(s['session'],s['mode'],s['phase'])].append(s)
summary=[]
for (session,mode,phase),group in sorted(grouped.items()):
    assert len(group)==10
    summary.append(dict(session=session,mode=mode,phase=phase,samples=10,
        meanWallMs=statistics.fmean(r['wallNs'] for r in group)/1e6,
        meanRunningMs=statistics.fmean(r['runningNs'] for r in group)/1e6,
        meanOffCpuMs=statistics.fmean(r['offCpuNs'] for r in group)/1e6,
        runningWeightedFrequencyMhz=sum(r['runningNs']*r['runningWeightedFrequencyKhz'] for r in group)/sum(r['runningNs'] for r in group)/1000))
gpu_summary=[]
for session in ['20260907_175621','20260907_175739']:
    for mode in range(4):
        group=[r for k,r in gpu_by_run.items() if k[:2]==(session,mode)];assert len(group)==10
        gpu_summary.append(dict(session=session,mode=mode,samples=10,
            wallWeightedGpuMhz=sum(int(r['dur'])*float(r['weighted_khz']) for r in group)/sum(int(r['dur']) for r in group)/1000,
            minimumMhz=min(float(r['min_khz']) for r in group)/1000,maximumMhz=max(float(r['max_khz']) for r in group)/1000))
out=dict(diagnosticOnly=True,productionPerformanceAccepted=False,phaseCoverage=len(phases),runCoverage=80,
         cpuFrequencyCoverageOfPhaseRunningTime=1.0,gpuFrequencyCoverageOfRunWall=1.0,sources=sources,
         traceSha256=sha(folder/'foreground-host.pftrace'),summary=summary,gpuRunWallSummary=gpu_summary,samples=samples,
         commonClockOffsetIntervalNs=[offset_low,offset_high],traceBoundaryCostMaxNs=max(trace_boundary_costs),
         scope='All 80 recorded measured runs and 1120 phase slices covered. CPU frequencies overlap scheduled running intervals. GPU frequency is weighted over whole run wall, not GPU busy duration, and does not prove a causal slowdown. Parent JNI and its child phases are not additive. Diagnostic trace/profiling enabled; no speed acceptance.')
(folder/'host-attribution-summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({k:out[k] for k in ['phaseCoverage','runCoverage','cpuFrequencyCoverageOfPhaseRunningTime','gpuFrequencyCoverageOfRunWall']}))
for row in summary:
    if row['mode']==0 and row['phase'].startswith('DAGR_block1'):print(json.dumps(row))
print(json.dumps(gpu_summary))
