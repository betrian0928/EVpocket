"""Audit and summarize scheduling overlaps exported by pool-scheduling-phase.sql."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

folder=Path('docs/experiments/assets/2026-09-08-pool-scheduling-trace')
rows=list(csv.DictReader((folder/'phase-cpu-frequency.csv').open(newline='')))
phases=defaultdict(list)
for row in rows: phases[int(row['id'])].append(row)
assert len(phases)==400, f'Expected 80 measured runs x 5 phases, got {len(phases)}'
samples=[]
for phase_id,parts in phases.items():
    first=parts[0];match=re.fullmatch(r'DAGR_measured_(\d{8}_\d{6})_(\d)_(\d+)',first['arm']);assert match
    session,mode,index=match.groups();mode=int(mode);index=int(index)
    assert mode==[0,1,2,3,3,2,1,0][index%8]
    assert len({p['cpu'] for p in parts})==len(parts)
    wall=int(first['dur']);running=sum(int(p['total_running_on_cpu_ns']) for p in parts)
    covered=sum(int(p['running_with_frequency_ns']) for p in parts)
    assert 0<covered==running<=wall
    weighted=sum(int(p['running_with_frequency_ns'])*float(p['weighted_frequency_khz']) for p in parts)/covered
    samples.append(dict(session=session,mode=mode,index=index,phase=first['name'],wallNs=wall,
        runningNs=running,offCpuNs=wall-running,frequencyCoveredRunningNs=covered,
        runningWeightedFrequencyKhz=weighted,cores=[int(p['cpu']) for p in parts]))
groups=defaultdict(list)
for sample in samples: groups[(sample['session'],sample['mode'],sample['phase'])].append(sample)
summary=[]
for (session,mode,phase),group in sorted(groups.items()):
    assert len(group)==10
    summary.append(dict(session=session,mode=mode,phase=phase,samples=10,
        meanWallMs=statistics.mean(r['wallNs'] for r in group)/1e6,
        meanRunningMs=statistics.mean(r['runningNs'] for r in group)/1e6,
        meanOffCpuMs=statistics.mean(r['offCpuNs'] for r in group)/1e6,
        runningWeightedFrequencyMhz=sum(r['runningNs']*r['runningWeightedFrequencyKhz'] for r in group)/sum(r['runningNs'] for r in group)/1000))
result=dict(diagnosticOnly=True,productionPerformanceAccepted=False,phaseCoverage=400,runCoverage=80,
    frequencyCoverageOfPhaseRunningTime=1.0,
    source=dict(trace=str(folder/'pool-scheduling.pftrace'),traceSha256=hashlib.sha256((folder/'pool-scheduling.pftrace').read_bytes()).hexdigest(),
        query='.dagr-runs/pool-scheduling-phase.sql',processorReceipt='.dagr-runs/perfetto-tools/download-receipt.json'),
    scope='Four arms under ATrace and detailed profiler, not a production speed comparison. Scheduling intervals intersect exact same-thread phase slices; cpufreq intervals cover all phase running time. Frequency and core changes explain observed timing variability, but do not prove why the governor chose those values or the causal effect of handoff changes.',
    summary=summary,samples=samples)
(folder/'scheduling-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(dict(phaseCoverage=400,runCoverage=80,traceSha256=result['source']['traceSha256'])))
