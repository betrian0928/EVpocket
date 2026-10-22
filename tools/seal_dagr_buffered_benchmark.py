"""Seal the measurement-only v2 test package, preserving the original device evidence."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
source = root/'.dagr-runs/cpu-gpu-0906'
mirror = Path('D:/BuildTemp/dagr0906')
target = root/'docs/experiments/assets/2026-09-08-buffered-benchmark-build'
target.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
app = mirror/'app/build/outputs/apk/debug/app-debug.apk'
test = mirror/'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
assert sha(app) == '287372408d465b8fbd21d8e3d6ecece9cead18546ba7e5fc3171a3ff3ffd1e02'
paths = lambda p: {f.relative_to(p).as_posix(): f for f in (p/'app/src').rglob('*') if f.is_file()}
original, copied = paths(source), paths(mirror)
assert original.keys() == copied.keys()
manifest = []
for name in sorted(original):
    digest = sha(original[name])
    assert digest == sha(copied[name]), name
    manifest.append(dict(path=name, sha256=digest))
(target/'source-sha256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
log = root/'.dagr-runs/sept08-buffered-benchmark-build.log'
assert 'BUILD SUCCESSFUL' in log.read_text(encoding='utf-8-sig')
shutil.copyfile(log, target/'build.log')
test_copy = root/'.dagr-runs/outputs/handyevent-sept08-buffered-benchmark-androidTest.apk'
shutil.copyfile(test, test_copy)
assert sha(test) == sha(test_copy)
receipt = dict(createdAt=dt.datetime.now().astimezone().isoformat(),
    change='Only DagrHostPrepareOptimizationDeviceTest.kt; unchanged application binary',
    measurementProtocol='buffered_batch_v2', sourceRoot=str(source),
    sourceManifest=str((target/'source-sha256.json').relative_to(root)), sourceManifestSha256=sha(target/'source-sha256.json'),
    sourceFileCount=len(manifest), appSha256=sha(app), testSha256=sha(test),
    testArtifact=str(test_copy.relative_to(root)), build='passed',
    defaultCandidatesEnabled=False, gpuDiagnosticsDefault=False,
    previousBuildReceipt='docs/design/2026-09-07/host-kernel-candidates-build.json',
    previousDeviceEvidence='docs/experiments/assets/2026-09-08-host-kernel-device',
    validation='Device v2 results recorded separately; no performance acceptance inferred from build')
out = root/'docs/design/2026-09-08/buffered-benchmark-build.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt))
