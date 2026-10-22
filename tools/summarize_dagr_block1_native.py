"""Audit synthetic ARM64 core samples; does not accept an APP candidate."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
raw=(a.folder/'native.stdout').read_bytes();rows=[json.loads(s) for s in raw.decode().splitlines()]
assert rows[0]==dict(kind='conformance',cases=42,sampledValues=12042816,passed=True)
assert len(rows)==102 and rows[-1]['kind']=='complete' and rows[-1]['passed'] is True
results=[]
for n in (125874,89858):
    samples=[r for r in rows[1:-1] if r['nodes']==n]
    assert len(samples)==50
    previous=0
    for i,r in enumerate(samples):
        assert r['index']==i and r['aa'] is (i>=40)
        assert r['arm']==('B' if i<40 and i%4 in (1,2) else 'A')
        assert previous<=r['startNs']<=r['endNs'] and 0<=r['cpuBeginNs']<=r['cpuEndNs']
        previous=r['endNs']
        r['wallMs']=(r['endNs']-r['startNs'])/1e6
        r['cpuMs']=(r['cpuEndNs']-r['cpuBeginNs'])/1e6
        assert r['cpuMs']<=r['wallMs']+.1
    pairs=[]
    for i in range(0,40,2):
        arms={r['arm']:r for r in samples[i:i+2]}
        pairs.append({m:arms['B'][m]-arms['A'][m] for m in ('wallMs','cpuMs')})
    results.append(dict(nodes=n,pairCount=20,controlPairs=5,
        means={arm:{m:fmean(r[m] for r in samples[:40] if r['arm']==arm) for m in ('wallMs','cpuMs')} for arm in ('A','B')},
        pairedBminusAMeanMs={m:fmean(r[m] for r in pairs) for m in ('wallMs','cpuMs')},
        aaSecondMinusFirstMeanMs={m:fmean(samples[i+1][m]-samples[i][m] for i in range(40,50,2)) for m in ('wallMs','cpuMs')}))
out=dict(validated=True,productionPerformanceAccepted=False,sourceSha256=hashlib.sha256(raw).hexdigest(),
    scope='Synthetic standalone native core, with per-sample reporting between calls. No JNI, validation, transpose, GPU or full pipeline. Thermal snapshots only, no continuous observation. Used solely to decide whether to test the APP candidate.',results=results)
(a.folder/'summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(results))
