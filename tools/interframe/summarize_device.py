"""Summarize complete measured cycles; FIFO estimates are explicitly not live replay."""
import argparse
import json
from pathlib import Path
from statistics import median


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path)
    a=p.parse_args();d=json.loads((a.directory/'dagr-interframe-timing.json').read_text())
    receipt=json.loads((a.directory/'receipt.json').read_text())
    assert d['completed'] and d['allHeadsBitExact'] and receipt['allRequestedCompleted'] and receipt['originalUnchanged']
    modes=sorted(set(x['mode'] for x in d['legs']))
    assert modes in ([0,1,2],[0,1,2,3]) and len(d['legs'])==4*len(modes)
    summaries=[]
    for period in (10000,5000):
        for mode in modes:
            legs=[x for x in d['legs'] if x['periodUs']==period and x['mode']==mode]
            assert len(legs)==2
            rows=[s for l in legs for s in l['samples']]
            assert all(len(l['samples'])==50000//period for l in legs)
            fifo=[]
            for leg in legs:
                completed=0
                lags=[]
                for s in leg['samples']:
                    cutoff=s['offsetUs']*1000
                    completed=max(cutoff,completed)+s['updateWallNs']
                    lags.append((completed-cutoff)/1e6)
                fifo.append(dict(finalCompletionMs=completed/1e6,finalCutoffLagMs=lags[-1]))
            summaries.append(dict(periodMs=period/1000,mode=mode,fastProfile=legs[0].get('fastProfile',False),
                completeCycles=len(legs),updates=len(rows),cycleWallMs=[l['cycleWallNs']/1e6 for l in legs],
                updateMedianMs=median(s['updateWallNs']/1e6 for s in rows),
                updateRangeMs=[min(s['updateWallNs']/1e6 for s in rows),max(s['updateWallNs']/1e6 for s in rows)],
                finalGpuMs=[l['samples'][-1]['gpuNs']/1e6 for l in legs],
                fifoCachedReadyAtZeroEstimate=fifo,
                thermalStatuses=sorted(set(s['thermal'] for s in rows))))
    result=dict(runId=d['runId'],summaries=summaries,
        scope='One real DSEC input, frozen RGB maps, preallocated slots. Sequential offline cycles, not a rate-paced/live experiment. Two legs per condition do not establish stable latency or thermal behavior.',
        fifoScope='Posthoc single-worker estimate from measured update durations. Assumes RGB ready at time zero, ignores capture, RGB compute, enqueue and inter-update bookkeeping. Not an observed live latency.',
        modes={'0':'full prefix with selected operator profile','1':'block1 GPU prefix cache','2':'block1 GPU plus host prefix preparation','3':'block1 GPU and host plus pool image prefix'},
        originalUnchanged=receipt['originalUnchanged'])
    output=a.directory/'summary.json'
    assert not output.exists()
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
