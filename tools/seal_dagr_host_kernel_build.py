"""Preserve an offline-validated, default-off candidate build without touching a device."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
source = root / '.dagr-runs/cpu-gpu-0906'
mirror = Path('D:/BuildTemp/dagr0906')
target = root / 'docs/experiments/assets/2026-09-07-host-kernel-candidates'
target.mkdir(parents=True, exist_ok=True)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
source_files = {p.relative_to(source).as_posix(): p for p in (source/'app/src').rglob('*') if p.is_file()}
mirror_files = {p.relative_to(mirror).as_posix(): p for p in (mirror/'app/src').rglob('*') if p.is_file()}
assert source_files.keys() == mirror_files.keys(), 'Source/mirror file list mismatch'
manifest = []
for name, path in sorted(source_files.items()):
    sha = digest(path)
    assert sha == digest(mirror_files[name]), name
    manifest.append(dict(path=name, sha256=sha))
(target/'source-sha256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

host = source/'.native-checks/block1-fused/validation.json'
pool = source/'.native-checks/fused-pool-prepare-host-validation.json'
block_report, pool_report = read(host), read(pool)
assert block_report['completed'] and len(block_report['runs']) == 2
assert all(r['compileExit'] == r['testExit'] == 0 for r in block_report['runs'])
for path, sha in block_report['sources'].items():
    assert digest(source/path) == sha, path
assert len(pool_report['hostRuns']) == 2
for run in pool_report['hostRuns']:
    assert run['compileExitCode'] == run['executionExitCode'] == 0
for path, sha in pool_report['sourceSha256'].items():
    assert digest(source/path) == sha, path
for path, name in [(host, 'block1-host-validation.json'), (pool, 'pool-host-validation.json')]:
    shutil.copyfile(path, target/name)
for run in pool_report['hostRuns']:
    path = source/run['resultPath']
    shutil.copyfile(path, target/path.name)

unit = dict(tests=0, failures=0, errors=0, skipped=0)
for path in (mirror/'app/build/test-results/testDebugUnitTest').glob('TEST-*.xml'):
    suite = ET.parse(path).getroot()
    for key in unit:
        unit[key] += int(suite.get(key, 0))
assert unit['tests'] >= 392 and unit['failures'] == unit['errors'] == 0
for name in ['sept07-host-kernel-candidate-ready-build.log', 'sept07-host-kernel-ready-checks.log']:
    path = root/'.dagr-runs'/name
    assert 'BUILD SUCCESSFUL' in path.read_text(encoding='utf-8-sig'), name
    shutil.copyfile(path, target/name)
artifacts = {}
for kind, rel, filename in [
    ('app', 'app/build/outputs/apk/debug/app-debug.apk', 'handyevent-sept07-host-kernel-candidates.apk'),
    ('test', 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk', 'handyevent-sept07-host-kernel-candidates-androidTest.apk')]:
    original = mirror/rel
    dest = root/'.dagr-runs/outputs'/filename
    shutil.copyfile(original, dest)
    assert digest(dest) == digest(original)
    artifacts[kind] = dict(path=str(dest.relative_to(root)), sha256=digest(dest))
receipt = dict(createdAt=dt.datetime.now().astimezone().isoformat(), sourceRoot=str(source),
    sourceHead=subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
    uncommittedChanges=True, checkedSourceFiles=len(manifest),
    manifest=str((target/'source-sha256.json').relative_to(root)), manifestSha256=digest(target/'source-sha256.json'),
    artifacts=artifacts, unit=unit, releaseKotlinCompile='passed', releaseNativeCompile='passed',
    block1HostConformance='passed baseline and AVX2, each 8008320 original-CHW sample bit comparisons',
    poolHostConformance='passed original prepare/guard and fused differential tests',
    candidateDefaults=dict(fusedBlock1Prepare=False, fusedPoolTapPrepare=False, detailedKernelProfiling=False),
    installed=False, deviceTests='pending: user requested offline work while gaming',
    performanceAcceptance='pending; no mobile speedup or sustained thermal claim',
    measurement='serialized_dispatch_envelope: diagnostic gates/timestamps and system competition included',
    existingAcceptedPaths='ROI lookup and deep epilogue 128 retained',
    scope='Reversible CPU candidates and default-off GPU diagnostics; no shader/model/calibration changes',
    mirrorNote='Mirror git HEAD is historical; full app/src hashes identify this exact source overlay')
dest = root/'docs/design/2026-09-07/host-kernel-candidates-build.json'
dest.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(dict(receipt=str(dest.relative_to(root)), unit=unit, artifacts=artifacts), ensure_ascii=True))
