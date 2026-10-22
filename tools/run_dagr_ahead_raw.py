"""Full original RAW replay for the combined candidate; no clearing app data."""
import argparse,hashlib,json,re,subprocess,time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
for k in ('adb','serial'):p.add_argument('--'+k,required=True)
for k in ('build','output'):p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--session',choices=['20260907_175621','20260907_175739'],required=True)
p.add_argument('--reuse-installed',action='store_true');a=p.parse_args()
assert not a.output.exists()
build=json.loads((a.build/'receipt.json').read_text(encoding='utf-8-sig'))
assert json.loads((a.build/'audit.json').read_text())['sourceAndApkHashesVerified']
for k in ('app','test'):assert hashlib.sha256((a.build/(k+'.apk')).read_bytes()).hexdigest()==build['artifacts'][k]['sha256']
a.output.mkdir(parents=True);host=dict(completed=False,build=build,session=a.session,startUnixNs=time.time_ns())
def cmd(args,name,timeout=20,required=True):
    r=subprocess.run([a.adb,'-s',a.serial,*args],capture_output=True,timeout=timeout)
    text=(r.stdout+r.stderr).decode('utf-8','replace');(a.output/(name+'.txt')).write_text(text,encoding='utf-8')
    if required and r.returncode:raise RuntimeError(name+': '+text[-1500:])
    return text
connected=False
try:
    assert cmd(['get-state'],'device-state').strip()=='device';connected=True
    thermal=cmd(['shell','dumpsys','thermalservice'],'thermal-before')
    status=re.search(r'Thermal Status:\s*(\d+)',thermal);assert status and int(status[1])<3
    cmd(['shell','am','force-stop','com.example.handyevent'],'stop-before')
    for k in ('app','test'):
        if not a.reuse_installed:assert 'Success' in cmd(['install','-r','-t',str(a.build/(k+'.apk'))],'install-'+k,120)
        package='com.example.handyevent'+('.test' if k=='test' else '')
        path=cmd(['shell','pm','path',package],'path-'+k).split('package:')[1].strip()
        assert cmd(['shell','sha256sum',path],'sha-'+k).split()[0]==build['artifacts'][k]['sha256']
    print('Full original RAW replay started: '+a.session,flush=True)
    text=cmd(['shell','am','instrument','-w','-r','-e','class','com.example.handyevent.DagrAheadRawDeviceTest#fullRawCandidateAheadReplay',
        '-e','dagrAheadReplayRecordings',a.session,'-e','dagrAheadReplayCandidate','pool_ahead_combined',
        'com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner'],'instrumentation',900,False)
    remote='/sdcard/Android/data/com.example.handyevent/files/dagr-ahead-replay-'+a.session+'-pool_ahead_combined.json'
    cmd(['pull',remote,str(a.output/'device-result.json')],'pull-report',40,False)
    report=json.loads((a.output/'device-result.json').read_text())
    assert 'OK (1 test)' in text and report['completed'] and report['recordedRegressionAccepted'],report.get('stopLatch')
    host['completed']=True;host['comparedWindows']=report['comparedWindows']
except BaseException as e:host['failure']=repr(e);raise
finally:
    if connected:
        try:
            cmd(['shell','am','force-stop','com.example.handyevent'],'stop-after')
            cmd(['shell','dumpsys','thermalservice'],'thermal-after')
        except Exception as e:host['cleanupFailure']=repr(e)
    host['endUnixNs']=time.time_ns();(a.output/'receipt.json').write_text(json.dumps(host,indent=2))
print(json.dumps(dict(completed=host['completed'],comparedWindows=host['comparedWindows'],output=str(a.output))))
