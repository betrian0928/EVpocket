"""Collect a sealed, opt-in block1 GPU preparation instrumentation experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--adb',required=True)
p.add_argument('--serial',required=True)
p.add_argument('--build',default='sept08-gpu-block1-prepare-v3')
p.add_argument('--output',required=True,type=Path)
p.add_argument('--method',choices=['tapPreparationRetainsCoordinatesAndRejectsUnsafeArithmetic','foregroundExactInputsAndPairedTotalWall'],required=True)
p.add_argument('--first',choices=['baseline','candidate'],default='baseline')
p.add_argument('--warmups',type=int,default=8)
p.add_argument('--samples',type=int,default=20)
p.add_argument('--skip-install',action='store_true')
a=p.parse_args()
assert not a.output.exists()
a.output.mkdir(parents=True)
source=root/'docs/experiments/assets/2026-09-08-gpu-builds'/a.build/'receipt.json'
build=json.loads(source.read_text(encoding='utf-8'))
receipt={'startedUnixNs':time.time_ns(),'method':a.method,'firstArm':a.first,'build':build,'passed':False}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def command(args,name,timeout=20,required=True):
    r=subprocess.run([a.adb,'-s',a.serial,*args],capture_output=True,timeout=timeout)
    text=r.stdout.decode('utf-8','replace')+r.stderr.decode('utf-8','replace')
    (a.output/(name+'.txt')).write_text(text,encoding='utf-8')
    if required and r.returncode:raise RuntimeError(name+': '+text[-1800:])
    return text
try:
    command(['shell','am','force-stop','com.example.handyevent'],'stop-before')
    for kind in ['app','test']:
        artifact=build['artifacts'][kind];apk=root/artifact['path']
        assert sha(apk)==artifact['sha256']
        if not a.skip_install:
            assert 'Success' in command(['install','-r','-t',str(apk)],'install-'+kind,120)
        package='com.example.handyevent'+('.test' if kind=='test' else '')
        path=command(['shell','pm','path',package],'path-'+kind).split('package:')[1].strip()
        assert command(['shell','sha256sum',path],'sha-'+kind).split()[0]==artifact['sha256']
    command(['shell','dumpsys','thermalservice'],'thermal-before')
    text=command(['shell','am','instrument','-w','-r','-e','class','com.example.handyevent.DagrBlock1GpuPrepareDeviceTest#'+a.method,
        '-e','dagrGpuPrepareFirst',a.first,'-e','dagrGpuPrepareWarmups',str(a.warmups),'-e','dagrGpuPrepareSamples',str(a.samples),
        'com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner'],'instrumentation',300)
    if a.method.startswith('foreground'):
        raw=command(['exec-out','run-as','com.example.handyevent','cat','files/dagr_block1_gpu_prepare/foreground-result.json'],'device-result',required=False)
        try:
            result=json.loads(raw)
            (a.output/'device-result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            receipt['deviceStatus']=result['status']
            if result['status']=='completed':
                assert result['thermalGatePassed'] and result['allPairedHeadsBitExact']
                assert result['sampleCount']==a.samples and result['firstArm']==a.first
        except json.JSONDecodeError:receipt['deviceStatus']='missing_result'
    receipt['passed']='OK (1 test)' in text and 'FAILURES!!!' not in text
    if a.method.startswith('foreground'):
        receipt['passed']=receipt['passed'] and receipt.get('deviceStatus')=='completed'
finally:
    receipt['finishedUnixNs']=time.time_ns()
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    command(['shell','am','force-stop','com.example.handyevent'],'stop-after',required=False)
    command(['shell','dumpsys','thermalservice'],'thermal-after',required=False)
print(json.dumps({'output':str(a.output),'passed':receipt['passed'],'deviceStatus':receipt.get('deviceStatus')}))
raise SystemExit(0 if receipt['passed'] else 2)
