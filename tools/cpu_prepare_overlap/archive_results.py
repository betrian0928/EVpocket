"""Archive this completed study without APK payloads; never overwrite an archive."""
from pathlib import Path
import hashlib
import json
import shutil

root = Path(__file__).resolve().parents[2]
study = root / '.dagr-runs/pool-ahead-study'
dest = root / 'docs/experiments/assets/2026-09-09-cpu-pool-prepare-overlap'
assert not dest.exists(), 'Preserve the existing evidence archive'
fixed = json.loads((study / 'six-rounds.json').read_text())
combo = json.loads((study / 'combo-four-rounds.json').read_text())
raw = json.loads((study / 'raw-both-summary.json').read_text())
restore = json.loads((study / 'restored-baseline/receipt.json').read_text())
assert fixed['allSixOrders'] and combo['allFourOrders'] and restore['restored']
assert all(r['validated'] for d in (fixed, combo) for r in d['reports'])
assert raw['evidenceConsistent'] and len(raw['receipts']) == 2
assert all(r['recordedRegressionAccepted'] for r in raw['receipts'])
correctness = [json.loads((study / p / 'device-result.json').read_text())
               for p in ('correctness-v1', 'combo-correctness')]
assert all(r['completed'] and r['allHeadsAndGraphsExact'] and all(x['passed'] for x in r['cases']) for r in correctness)
selected = []
folders = [*(f'round{i}' for i in range(6)), *(f'combo-round{i}' for i in range(4)),
           'correctness-v1', 'combo-correctness', 'raw-175621', 'raw-175739',
           'raw-175739-retry', 'restored-baseline', 'builds']
for folder in folders:
    for path in (study / folder).rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.txt', '.log'):
            selected.append((path, Path('evidence') / path.relative_to(study)))
for path in study.glob('*.json'):
    selected.append((path, Path('evidence') / path.name))
for path in (root / 'tools/cpu_prepare_overlap').rglob('*'):
    if path.is_file() and '__pycache__' not in path.parts:
        selected.append((path, Path('implementation/cpu_prepare_overlap') / path.relative_to(root / 'tools/cpu_prepare_overlap')))
for name in ('build_dagr_pool_ahead.ps1', 'run_dagr_pool_ahead.py', 'run_dagr_pool_combo.py',
             'run_dagr_ahead_raw.py', 'summarize_dagr_ahead_replay.py', 'restore_dagr_research_baseline.py'):
    selected.append((root / 'tools' / name, Path('implementation') / name))
dest.mkdir(parents=True)
manifest = []
for source, relative in selected:
    target = dest / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    manifest.append(dict(path=relative.as_posix(), sha256=digest, bytes=target.stat().st_size))
summary = dict(schemaVersion=1, productionPerformanceAccepted=False, deviceRestored=True,
    fixedRecordedCalls=884, fixedMeasuredCalls=680,
    candidateCorrectnessComparisons=sum(len(r['cases']) for r in correctness),
    rawDecodedEvents=sum(r['decodedEvents'] for r in raw['receipts']),
    rawCompleteGrids=sum(r['complete50msGridDenominator'] for r in raw['receipts']),
    rawComparedWindows=sum(r['timing']['comparedWindows'] for r in raw['receipts']),
    rawHeadTensorBitExactChecks=sum(r['headTensorBitExactChecks'] for r in raw['receipts']),
    fixedCombinedMinusBaselineMs=[x['combinedMinusBaselineMs'] for x in combo['comparisons']],
    limitations=['RAW order effects prevent live performance acceptance.',
                 'No performance coverage below 10k events.',
                 'Exact observed stage values and edges; position tolerance is 1e-4.',
                 'Candidate defaults off in an isolated overlay; original device APK pair restored.',
                 'APK payloads and original RAW recordings are not included.'])
(dest / 'study-summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
path = dest / 'study-summary.json'
manifest.append(dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size))
(dest / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(path=str(dest), files=len(manifest), bytes=sum(x['bytes'] for x in manifest), summary=summary)))
