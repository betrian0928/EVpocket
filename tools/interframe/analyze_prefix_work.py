"""Count real fixture prefix work. This does not estimate phone milliseconds."""
from pathlib import Path
import json
import hashlib
import numpy as np

root = Path(__file__).resolve().parents[2]
fixture = root / '.dagr-runs/integration-assets/golden_event_dsec0'
pos = np.fromfile(fixture / 'event_pos.bin', dtype='<f4').reshape(-1,3)
# Preserve the existing normalized input values; do not stretch each short prefix to 50 ms.
times = (pos[:,2] * np.float32(1_000_000) + np.float32(1e-3)).astype(np.int64)
assert np.all(np.diff(times) >= 0)
origin = int(times[-1]) - 50_000
pixel = (pos[:,:2] * np.array([320,215],dtype=np.float32) + np.float32(1e-3)).astype(np.int32)
keys = pixel[:,1] * 320 + pixel[:,0]
cycles = []
for step in (5_000,10_000):
    rows = []; previous = 0
    for offset in range(step,50_001,step):
        n = int(np.searchsorted(times,origin+offset,side='right'))
        counts = np.bincount(keys[:n],minlength=320*215)
        overflow = bool(np.any(counts > 128))
        rows.append(dict(offsetUs=offset,nodes=n,appendedNodes=n-previous,
                         maxEventsPerPixel=int(counts.max()),queueOverflow=overflow,
                         conservativeBlockRows=n if overflow else n-previous))
        previous = n
    cycles.append(dict(periodUs=step,rows=rows,fullPrefixRows=sum(r['nodes'] for r in rows),
                       guardedAppendRows=sum(r['conservativeBlockRows'] for r in rows),
                       blockRowsRatio=sum(r['nodes'] for r in rows)/sum(r['conservativeBlockRows'] for r in rows)))
result=dict(nodes=len(pos),eventPosSha256=hashlib.sha256((fixture/'event_pos.bin').read_bytes()).hexdigest(),
            eventOriginUs=origin,cycles=cycles,
            scope='Node counts only, assuming stable slot capacity and fixed RGB. Includes all prefix events; excludes graph/host/transfer/pooled/deep/head costs. Not a speedup prediction.')
dest=root/'.dagr-runs/interframe-0909/prefix-work.json'
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
