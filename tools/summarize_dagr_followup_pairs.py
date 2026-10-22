"""Summarize repeated phone A/B experiments; no cross-scene or live-latency inference."""
import argparse
import json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('input')
parser.add_argument('--output',required=True)
args=parser.parse_args()
source=Path(args.input)
q=json.loads(source.read_text(encoding='utf-8-sig'))
rows=q['pairedSamples']
builder='builderNs' in rows[0]['samples'][0]
names=sorted({p.get('candidate','roi_lookup') for p in rows})

def distribution(values):
    v=np.asarray(values,dtype=float)
    return {'median':float(np.median(v)), 'p90':float(np.percentile(v,90)),
            'min':float(v.min()), 'max':float(v.max())}

def compare(pairs,key):
    a=np.array([next(s[key] for s in p['samples'] if not s['enabled'])/1e6 for p in pairs])
    b=np.array([next(s[key] for s in p['samples'] if s['enabled'])/1e6 for p in pairs])
    delta=b-a
    boot=np.median(np.random.default_rng(907).choice(delta,size=(10000,len(delta)),replace=True),axis=1)
    return {'a_ms':distribution(a), 'b_ms':distribution(b), 'b_minus_a_ms':distribution(delta),
            'median_reduction_percent':float(100*(1-np.median(b)/np.median(a))) if np.median(a) else None,
            'paired_median_bootstrap95_ms':np.percentile(boot,[2.5,97.5]).tolist(),
            'b_faster_pairs':int(np.sum(delta<0))}

result={'source':str(source),'scope':'Same fixed recorded input on one phone; repeated-run variation only, not end-to-end latency, accuracy or sustained power',
        'bootstrap_seed':907,'bootstrap_resamples':10000,'candidates':[]}
for name in names:
    selected=[p for p in rows if p.get('candidate','roi_lookup')==name]
    pairs=[p for p in selected if not p['controlAA']]
    controls=[p for p in selected if p['controlAA']]
    assert len(pairs)==40 and len(controls)==15, 'Require a complete experiment'
    for p in pairs:
        assert sorted(s['enabled'] for s in p['samples'])==[False,True]
    metric='builderNs' if builder else 'wallNs'
    record={'candidate':name, 'ab_pairs':len(pairs),'aa_pairs':len(controls),
            'ab_order_pairs':sum(not p['samples'][0]['enabled'] for p in pairs),
            metric:compare(pairs,metric),
            'aa_second_minus_first_ms':distribution([(p['samples'][1][metric]-p['samples'][0][metric])/1e6 for p in controls])}
    if builder:
        assert q['complete'] and q['allWindowHashesEqual'] and q['allCountersEqual']
        record['thermal_levels']=sorted({s[t] for p in selected for s in p['samples'] for t in ('thermalBefore','thermalAfter')})
        record['all_window_hashes_equal']=True
        record['all_counters_equal']=True
        record['decoded_events']=q['decodedEvents']
        record['roi_lookup_bytes']=sorted({s['roiLookupBytes'] for p in selected for s in p['samples'] if s['enabled']})
        record['elapsedNs']=compare(pairs,'elapsedNs')
    else:
        record['gpuNs']=compare(pairs,'gpuNs')
        record['thermal_levels']=sorted({s['thermal'] for p in selected for s in p['samples']})
        stages={s['stage'] for p in pairs for a in p['samples'] for s in a['stages']}
        record['stages']={}
        for stage in sorted(stages):
            stage_pairs=[{'samples':[dict(next(t for t in s['stages'] if t['stage']==stage),enabled=s['enabled']) for s in p['samples']]} for p in pairs]
            record['stages'][stage]={key:compare(stage_pairs,key) for key in
                ('wallNs','gpuNs','engineWallNs','prepareNs','dispatchWallNs','readbackNs')}
        record['legs']=[dict({k:leg[k] for k in ('enabled','leg','cpuMs','gcCount','thermalBefore','thermalAfter')},
            wall_median_ms=float(np.median([s['wallNs'] for s in leg['samples']])/1e6))
            for leg in q['legs'] if leg['candidate']==name]
        comps=[c for c in q['comparisons'] if c['arm']==name]
        record['max_feature_abs_difference']=max(c['values']['maxAbs'] for c in comps)
        record['max_position_abs_difference']=max(c['positions']['maxAbs'] for c in comps)
    result['candidates'].append(record)
target=Path(args.output)
target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(result,indent=2),encoding='utf-8')
for r in result['candidates']:
    metric='builderNs' if builder else 'wallNs'
    print(json.dumps({k:v for k,v in r.items() if k not in ('stages','legs','elapsedNs')},ensure_ascii=False))
