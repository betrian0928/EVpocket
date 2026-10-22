"""Fail-closed audit of three-mode scheduling blocks; no IID window inference."""
import argparse,json,statistics
from pathlib import Path

ORDERS=[[0,1,2],[1,2,0],[2,0,1],[2,1,0],[1,0,2],[0,2,1]]
NAMES=['baseline','serial_prepare','overlap_prepare']
HEAD='f34caee87e937f2b0413e79f6d59675cea187fb9985417c9918e8d71185bf875'

def stats(v):
    x=sorted(v);i=(len(x)-1)*.9;j=int(i)
    return dict(n=len(x),median=statistics.median(x),p90=x[j]+(x[min(j+1,len(x)-1)]-x[j])*(i-j),minimum=x[0],maximum=x[-1])

def summarize(r):
    assert r['schemaVersion']==1 and r['completed'] and not r['debuggable']
    assert not r['productionPerformanceAccepted'] and r['headSha256']==HEAD and r['nodes']==70773
    assert r['minimumPeriodNs']==50_000_000 and sorted(r['order'])==[0,1,2] and len(r['blocks'])==3
    blocks=[];last=0
    for index,b in enumerate(r['blocks']):
        mode=b['mode'];assert mode==r['order'][index] and b['index']==index and b['completed']
        assert b['headSha256']==HEAD and b['allHeadsBitExact']
        for key in ['foregroundBefore','foregroundAfter']:
            s=b[key];assert s['importance']==100 and s['resumed'] and s['interactive'] and s['thermal']<3
            assert s['tid']==r['tid'] and s['nice']==-8
        assert b['foregroundBefore']['epoch']==b['foregroundAfter']['epoch']
        assert len(b['samples'])==r['warmupsPerBlock']+r['samplesPerBlock']
        prev=b['usageBefore']
        for i,s in enumerate(b['samples']):
            assert s['index']==i and s['warmup']==(i<r['warmupsPerBlock'])
            assert s['startNs']>last and s['endNs']>s['startNs'];last=s['endNs']
            assert s['callerWallNs']==s['endNs']-s['startNs']
            assert 0<s['threadCpuNs']<=s['callerWallNs']+1_000_000
            assert 0<s['pipelineWallNs']<=s['callerWallNs'] and s['gpuNs']>0
            assert s['cycleNs']>=max(s['callerWallNs'],50_000_000)
            assert 0<=s['thermalBefore']<3 and 0<=s['thermalAfter']<3
            assert s['gpuNs']==sum(t['gpuNs'] for t in s['stages'])
            assert len(s['usage'])==10
            assert [s['usage'][k]-prev[k] for k in range(5)]==([1,1,1,0,0] if mode else [0]*5)
            if mode:assert s['usage'][7]==70773 and s['usage'][9]==mode and s['usage'][5]>0 and s['usage'][6]>=0
            prev=s['usage']
        rows=[s for s in b['samples'] if not s['warmup']]
        out=dict(mode=NAMES[mode],thermalStatuses=sorted({s[k] for s in rows for k in ['thermalBefore','thermalAfter']}))
        for key in ['callerWallNs','threadCpuNs','gpuNs']:
            out[key.replace('Ns','Ms')]=stats([s[key]/1e6 for s in rows])
        for stage in ['block1_native_prepare','block1','pool1_image']:
            out[stage]=stats([sum(t['wallNs'] for t in s['stages'] if t['name']==stage)/1e6 for s in rows])
        out['fractionAtOrBelow50ms']=sum(s['callerWallNs']<=50_000_000 for s in rows)/len(rows)
        if mode:
            out['aheadCpuPrepareWallMs']=stats([s['usage'][5]/1e6 for s in rows])
            out['compareAndCopyWallMs']=stats([s['usage'][6]/1e6 for s in rows])
        blocks.append(out)
    return dict(label=r['label'],validated=True,blocks=blocks,productionPerformanceAccepted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reports',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();assert not a.output.exists()
    raw=[json.loads(p.read_text()) for p in a.reports];reports=[summarize(r) for r in raw]
    keys=['positionsSha256','polaritySha256','rgbFeatureSha256','traceEnabled','minimumPeriodNs']
    assert all(all(r[k]==raw[0][k] for k in keys) for r in raw)
    comparisons=[]
    for x in reports:
        b={y['mode']:y for y in x['blocks']}
        comparisons.append(dict(label=x['label'],overlapMinusBaselineMs=b['overlap_prepare']['callerWallMs']['median']-b['baseline']['callerWallMs']['median'],
            overlapMinusSerialMs=b['overlap_prepare']['callerWallMs']['median']-b['serial_prepare']['callerWallMs']['median']))
    result=dict(reports=reports,comparisons=comparisons,allSixOrders=sorted(r['order'] for r in raw)==sorted(ORDERS),
        productionPerformanceAccepted=False,scope='Separate autocorrelated blocks; negative median difference is faster. No per-window IID CI; trace and probe-free results cannot be pooled.')
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(dict(reports=len(reports),allSixOrders=result['allSixOrders'])))

if __name__=='__main__':main()
