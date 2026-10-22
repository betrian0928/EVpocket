"""Exclusive interframe test runner. Never stop, replace, or tune the original app."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tarfile
import time

PACKAGE='com.example.handyevent.interframe'
ORIGINAL='com.example.handyevent'
SERIAL=__import__('os').environ.get('ANDROID_SERIAL', '')
ADB=Path.home()/'AppData/Local/Android/Sdk/platform-tools/adb.exe'
ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['preflight','install','correctness','timing','live','ahead-correctness'])
    p.add_argument('--build',type=Path,default=Path('E:/BuildTemp/handyevent-interframe-0909-01a07ea2'))
    p.add_argument('--run-id',default=time.strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--live-cycles',type=int,default=12)
    p.add_argument('--live-oracle-limit',type=int,default=0)
    p.add_argument('--live-ready-rgb-events',action='store_true')
    p.add_argument('--live-pool-ahead',type=int,choices=[0,1,2],default=0)
    p.add_argument('--live-validated-transfer',action='store_true')
    p.add_argument('--gnn-paced',action='store_true')
    a=p.parse_args()
    assert 12<=a.live_cycles<=1200 and 0<=a.live_oracle_limit<=64
    assert a.live_cycles<=12 or a.live_oracle_limit>0
    assert a.run_id.replace('-','').isalnum()
    output=ROOT/'.dagr-runs/interframe-0909/device'/a.run_id
    output.mkdir(parents=True,exist_ok=False)
    def adb(*args,check=True,data=None,timeout=60):
        r=subprocess.run([str(ADB),'-s',SERIAL,*args],input=data,capture_output=True,timeout=timeout)
        if check and r.returncode: raise RuntimeError(f'adb {args}: {r.stderr.decode(errors="replace")} {r.stdout.decode(errors="replace")}')
        return r.stdout
    def text(*args,**kwargs): return adb(*args,**kwargs).decode('utf-8',errors='replace').strip()
    def original_identity():
        remote=text('shell','pm','path',ORIGINAL)
        path=remote.splitlines()[0].removeprefix('package:')
        assert path.startswith('/data/app/') and path.endswith('/base.apk') and ' ' not in path
        return dict(path=path,sha256=text('shell','sha256sum',path).split()[0])
    def preflight():
        assert text('get-state')=='device'
        original_pid=text('shell','pidof',ORIGINAL,check=False)
        activity=text('shell','dumpsys','activity')
        parsed='ACTIVITY MANAGER' in activity and not activity.startswith('Unknown command:')
        instrumentation=[line.strip() for line in activity.splitlines()
                         if re.search(r'ActiveInstrumentation\s*\{|Active instrumentation:',line)]
        busy=not parsed or bool(original_pid) or bool(instrumentation)
        report=dict(originalPid=original_pid,otherInstrumentation=instrumentation,activityDumpParsed=parsed,
                    mayRun=not busy,original=original_identity(),serial=SERIAL)
        (output/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report
    report=preflight()
    if a.action=='preflight': print(json.dumps(report));return
    if not report['mayRun']: raise RuntimeError('Original app or instrumentation active; no device mutation performed')
    identity=report['original']
    artifacts={}
    for kind,folder in [('app','debug'),('test','androidTest/debug')]:
        base=a.build/'app/build/outputs/apk'/folder
        meta=json.loads((base/'output-metadata.json').read_text())
        assert meta['applicationId']==(PACKAGE if kind=='app' else PACKAGE+'.test')
        apk=base/meta['elements'][0]['outputFile']
        artifacts[kind]=dict(path=str(apk),sha256=hashlib.sha256(apk.read_bytes()).hexdigest())
    (output/'build.json').write_text(json.dumps(artifacts,indent=2),encoding='utf-8')
    if a.action=='install':
        for kind in ('app','test'):
            (output/f'install-{kind}.txt').write_bytes(adb('install','-r','-t',artifacts[kind]['path'],timeout=180))
        seed={}
        for bundle in ('golden_event_dsec0','golden_rgb_dsec0'):
            source=ROOT/'.dagr-runs/integration-assets'/bundle
            for file in sorted(source.iterdir()):
                if file.is_file():seed[f'{bundle}/{file.name}']=file
        seed['dagr_rgb.onnx']=ROOT/'.dagr-runs/integration-assets/dagr_rgb.onnx'
        expected={name:hashlib.sha256(file.read_bytes()).hexdigest() for name,file in seed.items()}
        assert expected['dagr_rgb.onnx']=='e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9'
        adb('shell','run-as',PACKAGE,'mkdir','-p','files/dagr-rgb')
        def seed_hashes():
            # Fixed command, inside ONLY our package; no untrusted shell interpolation.
            result=text('shell',f"run-as {PACKAGE} sh -c 'cd files/dagr-rgb && sha256sum golden_event_dsec0/* golden_rgb_dsec0/* dagr_rgb.onnx'",check=False)
            hashes={}
            for line in result.splitlines():
                parts=line.split(maxsplit=1)
                if len(parts)==2 and re.fullmatch('[0-9a-f]{64}',parts[0]):hashes[parts[1].strip()]=parts[0]
            return hashes
        existing=seed_hashes()
        missing=[name for name,digest in expected.items() if existing.get(name)!=digest]
        if missing:
            archive=a.build/f'interframe-fixtures-{a.run_id}.tar'
            with tarfile.open(archive,mode='w') as tar:
                for name in missing:tar.add(seed[name],arcname=name,recursive=False)
            remote=f'/data/local/tmp/handyevent-interframe-{a.run_id}.tar'
            adb('push',str(archive),remote,timeout=180)
            adb('shell','chmod','644',remote)
            adb('shell','run-as',PACKAGE,'tar','-xf',remote,'-C','files/dagr-rgb',timeout=180)
            adb('shell','rm',remote)
        verified=seed_hashes()
        assert all(verified.get(name)==digest for name,digest in expected.items()),'Fixture/model identity mismatch'
        (output/'seed.json').write_text(json.dumps(expected,indent=2),encoding='utf-8')
        installed=dict(installed=True,originalUnchanged=original_identity()==identity,build=artifacts,
                       seededFiles=len(missing),verifiedFiles=len(expected))
        assert installed['originalUnchanged']
        (output/'receipt.json').write_text(json.dumps(installed,indent=2),encoding='utf-8')
        print(json.dumps(installed));return
    # Refuse to measure an older installed build under a newer host artifact identity.
    for kind,pkg in [('app',PACKAGE),('test',PACKAGE+'.test')]:
        path=text('shell','pm','path',pkg).splitlines()[0].removeprefix('package:')
        assert text('shell','sha256sum',path).split()[0]==artifacts[kind]['sha256']
    methods=[('realPrefixesMatchAllStagesAndPublishMultipleDetections','dagr-interframe-correctness.json'),
             ('overflowAndOldInputMutationInvalidateReuse','dagr-interframe-invalidation.json'),
             ('rgbAndPositionChangesAndCapacityGrowthMatchFullReference','dagr-interframe-mutations.json')]
    if a.action=='timing': methods=[('fullCycleTimingWithoutObservers','dagr-interframe-timing.json')]
    if a.action=='ahead-correctness': methods=[('poolAheadAndPrefixCachesMatchFullReference','dagr-interframe-ahead-correctness.json')]
    if a.action=='live':
        methods=[('pacedRecordedRgbAndEventsRecordActualPublication','dagr-interframe-live.json')]
        assert text('shell','run-as',PACKAGE,'sha256sum','files/dagr-rgb/dagr_rgb.onnx').split()[0]=='e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9'
    test_class='DagrInterframeLiveDeviceTest' if a.action=='live' else 'DagrInterframeDeviceTest'
    completed=[]
    try:
        for method,result_name in methods:
            if text('shell','pidof',ORIGINAL,check=False): raise RuntimeError('Original app became active; stop before next test')
            extra=['-e','interframeCycles',str(a.live_cycles),'-e','interframeOracleLimit',str(a.live_oracle_limit),
                   '-e','interframeReadyRgbEvents',str(a.live_ready_rgb_events).lower(),
                   '-e','interframePoolAhead',str(a.live_pool_ahead),
                   '-e','interframeValidatedTransfer',str(a.live_validated_transfer).lower(),
                   '-e','interframePaced',str(a.gnn_paced).lower()] if a.action in ('live','timing') else []
            log=adb('shell','am','instrument','-w','-r','-e','class',
                f'com.example.handyevent.{test_class}#{method}',
                '-e','interframeRunId',a.run_id,*extra,PACKAGE+'.test/androidx.test.runner.AndroidJUnitRunner',timeout=300)
            (output/f'{method}.log').write_bytes(log)
            # Preserve current partial evidence even when a timing/thermal assertion fails.
            result=None
            try:
                payload=adb('exec-out','run-as',PACKAGE,'cat','files/'+result_name)
                parsed=json.loads(payload)
                if parsed.get('runId')==a.run_id:
                    result=parsed;(output/result_name).write_bytes(payload)
            except (RuntimeError,json.JSONDecodeError):pass
            if b'OK (1 test)' not in log: raise RuntimeError(f'Test failed: {method}; inspect saved log/partial evidence')
            assert result is not None,'Test result missing or stale'
            completed.append(method)
    finally:
        # Stop only our separate package, never the app owned by the CPU experiment.
        adb('shell','am','force-stop',PACKAGE)
        unchanged=original_identity()==identity
        receipt=dict(completed=completed,allRequestedCompleted=len(completed)==len(methods),
                     originalUnchanged=unchanged,build=artifacts)
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    assert unchanged
    print(json.dumps(receipt))


if __name__=='__main__':main()
