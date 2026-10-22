"""One bounded device test. Force-stops own APP; restore saved baseline after final run."""
import argparse,hashlib,json,re,subprocess,time
from pathlib import Path
from cpu_prepare_overlap.analyze_combo import ORDERS,summarize

p=argparse.ArgumentParser(description=__doc__)
for name in ('adb','serial','label'):p.add_argument('--'+name,required=True)
for name in ('build','output'):p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--correctness',action='store_true');p.add_argument('--round',type=int,choices=range(4),default=0)
p.add_argument('--reuse-installed',action='store_true');p.add_argument('--trace',action='store_true')
p.add_argument('--warmups',type=int,default=6);p.add_argument('--samples',type=int,default=20)
a=p.parse_args();assert re.fullmatch('[a-z0-9_-]+',a.label);assert not a.output.exists()
assert 1<=a.warmups<=50 and 1<=a.samples<=100
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
build=json.loads((a.build/'receipt.json').read_text(encoding='utf-8-sig'))
audit=json.loads((a.build/'audit.json').read_text());assert not audit['debuggable'] and audit['sourceAndApkHashesVerified']
for kind in ('app','test'):assert digest(a.build/(kind+'.apk'))==build['artifacts'][kind]['sha256']
a.output.mkdir(parents=True)
host=dict(completed=False,build=build,label=a.label,correctness=a.correctness,round=a.round,startUnixNs=time.time_ns())
def command(args,name,timeout=20,required=True):
    r=subprocess.run([a.adb,'-s',a.serial,*args],capture_output=True,timeout=timeout)
    text=(r.stdout+r.stderr).decode('utf-8','replace');(a.output/(name+'.txt')).write_text(text,encoding='utf-8')
    if required and r.returncode:raise RuntimeError(name+': '+text[-1500:])
    return text
connected=False
try:
    assert command(['get-state'],'device-state').strip()=='device';connected=True
    thermal=command(['shell','dumpsys','thermalservice'],'thermal-before')
    status=re.search(r'Thermal Status:\s*(\d+)',thermal);assert status and int(status[1])<3
    command(['shell','am','force-stop','com.example.handyevent'],'stop-before')
    for kind in ('app','test'):
        if not a.reuse_installed:assert 'Success' in command(['install','-r','-t',str(a.build/(kind+'.apk'))],'install-'+kind,120)
        package='com.example.handyevent'+('.test' if kind=='test' else '')
        path=command(['shell','pm','path',package],'path-'+kind).split('package:')[1].strip()
        assert command(['shell','sha256sum',path],'sha-'+kind).split()[0]==build['artifacts'][kind]['sha256']
    method='correctnessAndInvalidation' if a.correctness else 'foregroundScheduleBlocks'
    opts=dict(dagrComboLabel=a.label,dagrComboOrder=','.join(map(str,ORDERS[a.round])),dagrComboWarmups=str(a.warmups),
              dagrComboSamples=str(a.samples),dagrComboTrace=str(a.trace).lower())
    args=['shell','am','instrument','-w','-r','-e','class','com.example.handyevent.DagrPoolPrepareComboDeviceTest#'+method]
    for k,v in opts.items():args+=['-e',k,v]
    args+=['com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner']
    failure=None
    try:text=command(args,'instrumentation',300)
    except Exception as e:failure=e;text=''
    label='correctness' if a.correctness else a.label
    remote='/sdcard/Android/data/com.example.handyevent/files/dagr-combo-'+label
    command(['pull',remote+'.json',str(a.output/'device-result.json')],'pull-report',30,False)
    if failure:raise failure
    r=json.loads((a.output/'device-result.json').read_text());assert 'OK (1 test)' in text and r['completed']
    if a.correctness:assert r['allHeadsAndGraphsExact'] and len(r['cases'])==27 and all(x['passed'] for x in r['cases'])
    else:
        assert r['order']==ORDERS[a.round] and r['samplesPerBlock']==a.samples and r['warmupsPerBlock']==a.warmups
        assert r['label']==a.label and r['traceEnabled']==a.trace
        summary=summarize(r);(a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        command(['pull',remote+'-heads.bin',str(a.output/'heads.bin')],'pull-heads',30)
        assert digest(a.output/'heads.bin')==r['headSha256']
    host['completed']=True
except BaseException as e:host['failure']=repr(e);raise
finally:
    if connected:
        try:
            command(['shell','am','force-stop','com.example.handyevent'],'stop-after')
            command(['shell','dumpsys','thermalservice'],'thermal-after')
        except Exception as e:host['cleanupFailure']=repr(e)
    host['endUnixNs']=time.time_ns();(a.output/'receipt.json').write_text(json.dumps(host,indent=2))
print(json.dumps(dict(completed=host['completed'],output=str(a.output))))
