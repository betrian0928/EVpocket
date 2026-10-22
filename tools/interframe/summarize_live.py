"""Actual publication metrics for the known-clock mobile replay, never FIFO estimates."""
import argparse
import json
import math
import statistics
from pathlib import Path


def distribution(values):
    values=sorted(values)
    if not values:return None
    return dict(n=len(values),min=min(values),median=statistics.median(values),
                p95=values[math.ceil(len(values)*.95)-1],max=max(values))


def summarize(c):
    base=c['inputStartHostNs']; origin=c['eventOriginUs']; duration=c['inputCycles']*50_000_000
    def host(us):return base+(us-origin)*1000
    rgbs=sorted(c['rgbPublications'],key=lambda r:r['publishedNs'])
    events=sorted(c['publishedEvents'],key=lambda r:r['publishedNs'])
    for e in events:
        assert e['cutoffLagNs']==e['publishedNs']-host(e['cutoffUs'])
        assert e['publishedBeforeEpochEnd']==(e['publishedNs']<host(e['windowStartUs'])+50_000_000)
        assert e['rgbTimestampNs']<=host(e['windowStartUs'])
    assert c['fullPrefixBoxParity'] and c['fullPrefixCases']>0
    def period(start,end):
        published=[e for e in events if start<=e['publishedNs']-base<end]
        rgb=[r for r in rgbs if start<=r['publishedNs']-base<end]
        fresh=[]
        for e in published:
            available=[r for r in rgbs if r['publishedNs']<=e['publishedNs']]
            # Timestamp comparison is temporal evidence only, not detection improvement.
            if available and host(e['cutoffUs'])>max(r['rgbTimestampNs'] for r in available):fresh.append(e)
        return dict(durationMs=(end-start)/1e6,eventPublications=len(published),rgbPublications=len(rgb),
                    eventHz=len(published)/((end-start)/1e9),
                    beforeOwnEpochEnd=sum(e['publishedBeforeEpochEnd'] for e in published),
                    cutoffNewerThanLatestPublishedRgb=len(fresh),
                    cutoffLagMs=distribution([e['cutoffLagNs']/1e6 for e in published]),
                    rgbFeatureAgeAtEventCutoffMs=distribution([(host(e['cutoffUs'])-e['rgbTimestampNs'])/1e6 for e in published]),
                    rgbCaptureToPublicationMs=distribution([(r['publishedNs']-r['rgbTimestampNs'])/1e6 for r in rgb]))
    return dict(roiWidth=c['roiWidth'],inputCycles=c['inputCycles'],initializationMs=c['initializationNs']/1e6,
                entireInputInterval=period(0,duration),
                afterFirstSecond=period(1_000_000_000,duration) if duration>1_000_000_000 else None,
                drainPublications=sum(e['publishedNs']>=base+duration for e in events),
                eventCallMs=distribution([(e['completedNs']-e['startNs'])/1e6 for e in c['eventCalls']]),
                eventGpuMs=distribution([e['gpuNs']/1e6 for e in c['eventCalls']]),
                thermalStatuses=sorted(set(e['thermal'] for e in c['eventCalls'])),
                oracleCoverage=c['oracleCoverage'],oracleCases=c['fullPrefixCases'],stats=c['stats'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run_directory',type=Path);args=parser.parse_args()
    root=args.run_directory
    raw=json.loads((root/'dagr-interframe-live.json').read_text(encoding='utf-8'))
    receipt=json.loads((root/'receipt.json').read_text(encoding='utf-8'))
    assert raw['completed'] and receipt['allRequestedCompleted'] and receipt['originalUnchanged']
    assert raw['runId']==root.name
    result=dict(runId=raw['runId'],scope=raw['scope'],readyRgbEvents=raw.get('readyRgbEvents',False),
                poolPrepareAheadMode=raw.get('poolPrepareAheadMode',0),validatedTransfer=raw.get('validatedTransfer',False),
                caveat='Recorded replay with a known injected clock; temporal freshness does not establish accuracy or physical capture latency.',
                conditions=[summarize(c) for c in raw['conditions']])
    (root/'live-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
