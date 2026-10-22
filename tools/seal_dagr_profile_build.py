"""Seal the diagnostic build without overwriting the previously accepted optimization APK."""
import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil
import subprocess
import xml.etree.ElementTree as ET

root = pathlib.Path(__file__).resolve().parents[1]
source = root/'.dagr-runs/cpu-gpu-0906'
mirror = pathlib.Path('D:/BuildTemp/dagr0906')
parser = argparse.ArgumentParser()
parser.add_argument('--device', required=True)
parser.add_argument('--evidence', required=True)
args = parser.parse_args()
evidence = (root/args.evidence).resolve()
assert evidence.is_relative_to(root)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
status = read(evidence/'result.json')
assert status['passed'] and status['skipped'] == 0
metadata = read(evidence/'metadata.json')
target = root/'docs/experiments/assets/2026-09-07-latency-profile-build'
target.mkdir(parents=True, exist_ok=True)
source_files = {p.relative_to(source).as_posix():p for p in (source/'app/src').rglob('*') if p.is_file()}
mirror_files = {p.relative_to(mirror).as_posix():p for p in (mirror/'app/src').rglob('*') if p.is_file()}
assert source_files.keys() == mirror_files.keys()
manifest = []
for name, path in sorted(source_files.items()):
    sha = digest(path)
    assert sha == digest(mirror_files[name]), name
    manifest.append(dict(path=name,sha256=sha))
(target/'source-sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
artifacts = {}
for kind, rel, filename, key in [
    ('app','app/build/outputs/apk/debug/app-debug.apk','handyevent-sept07-latency-profile.apk','appSha256'),
    ('test','app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk','handyevent-sept07-latency-profile-androidTest.apk','testSha256')]:
    original = mirror/rel
    assert digest(original) == metadata[key]
    dest = root/'.dagr-runs/outputs'/filename
    shutil.copyfile(original,dest)
    assert digest(dest) == metadata[key]
    artifacts[kind] = dict(path=str(dest.relative_to(root)),sha256=metadata[key])
adb = pathlib.Path.home()/'AppData/Local/Android/Sdk/platform-tools/adb.exe'
def phone(*args): return subprocess.check_output([str(adb),'-s',args_device,*args],timeout=30).decode('utf-8').strip()
args_device = args.device
installed_path = next(x[8:] for x in phone('shell','pm','path','com.example.handyevent').splitlines() if x.startswith('package:'))
installed = phone('shell','sha256sum',installed_path).split()[0]
assert installed == artifacts['app']['sha256']
unit = dict(tests=0,failures=0,errors=0,skipped=0)
for path in (mirror/'app/build/test-results/testDebugUnitTest').glob('TEST-*.xml'):
    suite = ET.parse(path).getroot()
    for key in unit: unit[key] += int(suite.get(key,0))
assert unit['tests'] >= 392 and unit['failures'] == unit['errors'] == 0
log = root/'.dagr-runs/sept07-profile-unit-release.log'
assert 'BUILD SUCCESSFUL' in log.read_text(encoding='utf-8-sig')
shutil.copyfile(log,target/'unit-release-compile.log')
receipt = dict(createdAt=dt.datetime.now().astimezone().isoformat(),sourceRoot=str(source),
    sourceHead=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
    uncommittedChanges=True,checkedSourceFiles=len(manifest),
    manifest=str((target/'source-sha256.json').relative_to(root)),manifestSha256=digest(target/'source-sha256.json'),
    historicalMirrorMetadataNote='Runner sourceCommit is historical mirror HEAD; this complete app/src manifest identifies the current exact sources.',
    artifacts=artifacts,installedIdentityMatches=True,installedAppSha256=installed,
    unit=unit,releaseKotlinCompile='passed',deviceCorrectnessEvidence=str(evidence.relative_to(root)),
    scope='Default-off diagnostic probes only; accepted ROI lookup and epilogue128 preserved. No new performance optimization.',
    detailedProfilingDefault=False,productionDiagnosticPreferenceReleaseGuard=True,
    physicalSustainedAcceptance='separate evidence; not inferred from fixed-window tests')
dest = root/'docs/design/2026-09-07/latency-profile-build.json'
dest.write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(receipt=str(dest.relative_to(root)),unit=unit,artifacts=artifacts),ensure_ascii=True))
