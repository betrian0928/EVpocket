"""Summarize observed cached-RGB FIFO episodes, never simulated live latency."""
import json
import statistics
import sys
from pathlib import Path


def main():
    folder = Path(sys.argv[1])
    raw = json.loads((folder / 'dagr-interframe-timing.json').read_text())
    receipt = json.loads((folder / 'receipt.json').read_text())
    assert raw['runId'] == folder.name
    assert raw['completed'] and raw['paced'] and raw['allHeadsBitExact']
    assert receipt['allRequestedCompleted'] and receipt['originalUnchanged']
    rows = []
    for period in sorted({leg['periodUs'] for leg in raw['legs']}):
        for mode in sorted({leg['mode'] for leg in raw['legs']}):
            legs = [leg for leg in raw['legs'] if leg['periodUs'] == period and leg['mode'] == mode]
            samples = [s for leg in legs for s in leg['samples']]
            for leg in legs:
                assert leg['paced']
                for s in leg['samples']:
                    assert s['cutoffLagNs'] == s['completedFromCycleNs'] - s['offsetUs'] * 1000
                    assert s['cutoffLagNs'] >= s['updateWallNs']
            rows.append(dict(periodMs=period / 1000, mode=mode, episodes=len(legs),
                serviceMedianMs=statistics.median(s['updateWallNs'] / 1e6 for s in samples),
                gpuMedianMs=statistics.median(s['gpuNs'] / 1e6 for s in samples),
                observedLagMedianMs=statistics.median(s['cutoffLagNs'] / 1e6 for s in samples),
                finalCompletionMs=[leg['samples'][-1]['completedFromCycleNs'] / 1e6 for leg in legs],
                before50Ms=sum(s['completedFromCycleNs'] < 50_000_000 for s in samples),
                outputs=len(samples), thermalLevels=sorted({s['thermal'] for s in samples})))
    result = dict(runId=raw['runId'], scope=raw['scope'],
        limitation='Two episodes per mode/period; one fixed full-ROI fixture. FIFO includes between-call instrumentation; excludes CNN, live capture and display. Partial incrementality only.',
        rows=rows)
    (folder / 'paced-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
