"""Install one explicitly selected runtime-mode APK pair and collect one block.

No application data clearing, AOT policy, power setting or backend change. A later
caller-owned step must restore the saved application after the full experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--adb',required=True)
p.add_argument('--serial',required=True)
p.add_argument('--build',required=True,type=Path)
p.add_argument('--label',required=True)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--samples',type=int,default=40)
p.add_argument('--warmups',type=int,default=20)
a=p.parse_args()
assert re.fullmatch('[a-z0-9_-]+',a.label)
assert not a.output.exists(), 'Preserve previous round'
a.output.mkdir(parents=True)
identity=json.loads((a.build/'receipt.json').read_text(encoding='utf-8-sig'))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def command(args,name,timeout=20):
    completed=subprocess.run([a.adb,'-s',a.serial,*args],capture_output=True,timeout=timeout)
    text=completed.stdout.decode('utf-8','replace')+completed.stderr.decode('utf-8','replace')
    (a.output/(name+'.txt')).write_text(text,encoding='utf-8')
    if completed.returncode: raise RuntimeError(f'{name} exit {completed.returncode}: {text[-1200:]}')
    return text
for kind in ('app','test'):
    path=a.build/(kind+'.apk')
    assert digest(path)==identity['artifacts'][kind]['sha256']
host={'label':a.label,'build':identity,'startUnixNs':time.time_ns(),'completed':False}
try:
    command(['shell','dumpsys','thermalservice'],'thermal-before')
    command(['shell','am','force-stop','com.example.handyevent'],'stop-before')
    for kind in ('app','test'):
        text=command(['install','-r','-t',str(a.build/(kind+'.apk'))],'install-'+kind,120)
        assert 'Success' in text
        package='com.example.handyevent'+('.test' if kind=='test' else '')
        path=command(['shell','pm','path',package],'path-'+kind).split('package:')[1].strip()
        installed=command(['shell','sha256sum',path],'sha-'+kind).split()[0]
        assert installed==identity['artifacts'][kind]['sha256']
    args=['shell','am','instrument','-w','-r','-e','class',
          'com.example.handyevent.DagrRuntimeModeDeviceTest#foregroundFixedWindow',
          '-e','dagrRuntimeLabel',a.label,'-e','dagrRuntimeExpectedDebuggable',identity['debuggableRequested'],
          '-e','dagrRuntimeSamples',str(a.samples),'-e','dagrRuntimeWarmups',str(a.warmups),
          'com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner']
    output=command(args,'instrumentation',240)
    base='/sdcard/Android/data/com.example.handyevent/files/dagr-runtime-'+a.label
    for suffix,name in [('.json','device-result.json'),('-heads.bin','heads.bin')]:
        command(['pull',base+suffix,str(a.output/name)],'pull-'+name,30)
    report=json.loads((a.output/'device-result.json').read_text(encoding='utf-8'))
    assert 'OK (1 test)' in output and report['completed'] and len(report['samples'])==a.samples
    assert report['debuggable']==(identity['debuggableRequested']=='true')
    assert report['headSha256']==digest(a.output/'heads.bin')
    host.update(completed=True,outputSha256=report['headSha256'])
finally:
    host['endUnixNs']=time.time_ns()
    (a.output/'receipt.json').write_text(json.dumps(host,indent=2),encoding='utf-8')
    command(['shell','am','force-stop','com.example.handyevent'],'stop-after')
    command(['shell','dumpsys','thermalservice'],'thermal-after')
print(json.dumps({'round':a.label,'completed':host['completed'],'output':str(a.output)}))
