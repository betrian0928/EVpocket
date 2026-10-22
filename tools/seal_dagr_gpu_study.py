"""Seal an exact app/src mirror and APK pair for a named, reversible GPU study."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--label', required=True)
parser.add_argument('--build-log', required=True, type=Path)
args = parser.parse_args()
assert re.fullmatch(r'[a-z0-9-]+', args.label)
root = Path(__file__).resolve().parents[1]
source = root/'.dagr-runs/cpu-gpu-0906'
mirror = Path('D:/BuildTemp/dagr0906')
target = root/'docs/experiments/assets/2026-09-08-gpu-builds'/args.label
assert not target.exists(), 'Preserve prior seals; choose a new label'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
paths = lambda p: {f.relative_to(p).as_posix(): f for f in (p/'app/src').rglob('*') if f.is_file()}
original, copied = paths(source), paths(mirror)
assert original.keys() == copied.keys(), (original.keys()-copied.keys(), copied.keys()-original.keys())
manifest = []
for name in sorted(original):
    digest = sha(original[name])
    assert digest == sha(copied[name]), name
    manifest.append(dict(path=name, sha256=digest))
log = (root/args.build_log).resolve()
assert log.is_relative_to(root) and 'BUILD SUCCESSFUL' in log.read_text(encoding='utf-8-sig')
target.mkdir(parents=True)
(target/'source-sha256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
shutil.copyfile(log, target/'build.log')
artifacts = {}
for kind, path, suffix in [('app', 'app/build/outputs/apk/debug/app-debug.apk', ''),
                          ('test', 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk', '-androidTest')]:
    src = mirror/path
    out = root/'.dagr-runs/outputs'/f'handyevent-{args.label}{suffix}.apk'
    assert not out.exists(), 'Preserve existing artifacts'
    shutil.copyfile(src, out)
    assert sha(src) == sha(out)
    artifacts[kind] = dict(path=str(out.relative_to(root)), sha256=sha(out), bytes=out.stat().st_size)
receipt = dict(createdAt=dt.datetime.now().astimezone().isoformat(), label=args.label,
    sourceHead=subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
    sourceRoot=str(source), sourceFileCount=len(manifest), uncommittedChanges=True,
    sourceManifest=str((target/'source-sha256.json').relative_to(root)), sourceManifestSha256=sha(target/'source-sha256.json'),
    artifacts=artifacts, build='passed', validation='Device validation and acceptance stored separately; no speedup inferred from compilation')
(target/'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt))
