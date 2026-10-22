"""Seal this follow-up build only after its final device regression result exists."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device',required=True)
parser.add_argument('--evidence',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
source=root/'.dagr-runs/cpu-gpu-0906'
mirror=Path('D:/BuildTemp/dagr0906')
evidence=(root/args.evidence).resolve()
assert evidence.is_relative_to(root)
target=root/'docs/experiments/assets/2026-09-07-followup'
target.mkdir(parents=True,exist_ok=True)
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
metadata=read(evidence/'metadata.json')
status=read(evidence/'result.json')
assert status['passed'] and status['skipped']==0
files={p.relative_to(source).as_posix():p for p in (source/'app/src').rglob('*') if p.is_file()}
other={p.relative_to(mirror).as_posix():p for p in (mirror/'app/src').rglob('*') if p.is_file()}
assert files.keys()==other.keys()
manifest=[]
for name,path in sorted(files.items()):
    sha=digest(path)
    assert sha==digest(other[name]),name
    manifest.append({'path':name,'sha256':sha})
manifest_path=target/'final-source-sha256.json'
manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
artifacts={}
out=root/'.dagr-runs/outputs'
out.mkdir(exist_ok=True)
for name,rel,filename,key in (
    ('app','app/build/outputs/apk/debug/app-debug.apk','handyevent-sept07-roi-gpu.apk','appSha256'),
    ('test','app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk','handyevent-sept07-roi-gpu-androidTest.apk','testSha256')):
    path=mirror/rel
    assert digest(path)==metadata[key]
    dest=out/filename
    shutil.copyfile(path,dest)
    assert digest(dest)==metadata[key]
    artifacts[name]={'path':str(dest.relative_to(root)),'sha256':metadata[key]}
adb=Path.home()/'AppData/Local/Android/Sdk/platform-tools/adb.exe'
def phone(*arguments):
    return subprocess.check_output([str(adb),'-s',args.device,*arguments],timeout=30).decode('utf-8').strip()
phone_path=next(line[8:] for line in phone('shell','pm','path','com.example.handyevent').splitlines() if line.startswith('package:'))
installed=phone('shell','sha256sum',phone_path).split()[0]
assert installed==artifacts['app']['sha256']
unit={key:0 for key in ('tests','failures','errors','skipped')}
for path in (mirror/'app/build/test-results/testDebugUnitTest').glob('TEST-*.xml'):
    suite=ET.parse(path).getroot()
    for key in unit: unit[key]+=int(suite.get(key,0))
assert unit['failures']==unit['errors']==0 and unit['tests']>=389
log=root/'.dagr-runs/sept07-followup-final-unit.log'
assert 'BUILD SUCCESSFUL' in log.read_text(encoding='utf-8-sig')
shutil.copyfile(log,target/'final-unit-release-compile.log')
receipt={'createdAt':datetime.datetime.now().astimezone().isoformat(),
    'sourceRoot':str(source),'sourceHead':subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
    'uncommittedChanges':True,'checkedSourceFiles':len(files),'mirrorExtraFiles':[],
    'sourceManifest':str(manifest_path.relative_to(root)),'sourceManifestSha256':digest(manifest_path),
    'historicalMetadataNote':'Runner sourceCommit/overlay base refer to the historical build mirror. Current exact source identity is the full app/src manifest in this receipt.',
    'artifacts':artifacts,'installedAppSha256':installed,'installedIdentityMatches':True,
    'unit':unit,'releaseKotlinCompile':'passed','finalDeviceEvidence':str(evidence.relative_to(root)),
    'production':{'nativeBlockInput':True,'nativeBlockBridge':True,'roiLookup':True,'deepPackedEpilogueLanes':128,
        'poolOutputRegions':False,'residentPoolOutputRegions':False,'nativeWindowBuilder':False,'skipOverflowMapping':False,'qnnPostRunPowerSaver':False},
    'accuracyClaim':False,'continuousRealtimeClaim':False,'thermalSolvedClaim':False}
path=root/'docs/design/2026-09-07/roi-gpu-build.json'
path.write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(receipt,indent=2,ensure_ascii=False))
