"""Run one sealed execution-state round on an explicitly selected device.

No data clearing, governor/priority/thermal changes or unrelated device actions.
Force-stops this app in finally. Across four rounds use --reuse-installed after
the first, then tools/restore_dagr_research_baseline.py to restore the saved APKs.
This script is not run as part of local preparation or analysis.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from execution_state_benchmark.analyze_hint_wall import ORDERS, summarize

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb',required=True)
    p.add_argument('--serial',required=True)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--round',type=int,choices=range(4),required=True)
    p.add_argument('--samples',type=int,default=24)
    p.add_argument('--warmups',type=int,default=8)
    p.add_argument('--probes',choices=['true','false'],default='true')
    p.add_argument('--trace-markers',action='store_true',help='Enable app slices for a separately captured Perfetto diagnostic; not a probe-free speed run')
    p.add_argument('--period-ms',type=int,choices=[0,50],default=50)
    p.add_argument('--diagnostics',action='store_true')
    p.add_argument('--reuse-installed',action='store_true')
    a=p.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',a.label)
    assert re.fullmatch('[a-zA-Z0-9.:_-]+',a.serial)
    assert 1<=a.samples<=100 and 1<=a.warmups<=100
    assert not a.output.exists(), 'Preserve previous round'
    identity=json.loads((a.build/'receipt.json').read_text(encoding='utf-8-sig'))
    assert identity['debuggableRequested']=='false'
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for kind in ('app','test'):
        assert digest(a.build/(kind+'.apk'))==identity['artifacts'][kind]['sha256']
    a.output.mkdir(parents=True)
    host=dict(label=a.label,round=a.round,build=identity,startUnixNs=time.time_ns(),completed=False,
              baselineRestored=False,scope='One scheduling diagnostic, app force-stopped afterwards. Restore saved baseline after final round.')
    def command(args,name,timeout=20,required=True):
        result=subprocess.run([a.adb,'-s',a.serial,*args],capture_output=True,timeout=timeout)
        text=result.stdout.decode('utf-8','replace')+result.stderr.decode('utf-8','replace')
        (a.output/(name+'.txt')).write_text(text,encoding='utf-8')
        if required and result.returncode: raise RuntimeError(f'{name}: {text[-1200:]}')
        return text
    connected=False
    try:
        assert command(['get-state'],'device-state').strip()=='device'
        connected=True
        thermal=command(['shell','dumpsys','thermalservice'],'thermal-before')
        status=re.search(r'Thermal Status:\s*(\d+)',thermal)
        assert status is not None and int(status[1])<3, 'Wait for thermal status below 3 before installing/running'
        command(['shell','am','force-stop','com.example.handyevent'],'stop-before')
        for kind in ('app','test'):
            if not a.reuse_installed:
                assert 'Success' in command(['install','-r','-t',str(a.build/(kind+'.apk'))],'install-'+kind,120)
            package='com.example.handyevent'+('.test' if kind=='test' else '')
            path=command(['shell','pm','path',package],'path-'+kind).split('package:')[1].strip()
            assert command(['shell','sha256sum',path],'sha-'+kind).split()[0]==identity['artifacts'][kind]['sha256']
        options=dict(dagrHintLabel=a.label,dagrHintOrder=','.join(map(str,ORDERS[a.round])),
                     dagrHintDiagnostics=str(a.diagnostics).lower(),dagrHintSamples=str(a.samples),dagrHintWarmups=str(a.warmups),
                     dagrHintProbes=a.probes,dagrHintTrace=str(a.trace_markers).lower(),dagrHintPeriodMs=str(a.period_ms))
        args=['shell','am','instrument','-w','-r','-e','class',
              'com.example.handyevent.DagrHintWallDeviceTest#foregroundHintBlocks']
        for key,value in options.items(): args+=['-e',key,value]
        args+=['com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner']
        instrumentation_error=None
        try: text=command(args,'instrumentation',240)
        except Exception as error:
            instrumentation_error=error; text=''
        base='/sdcard/Android/data/com.example.handyevent/files/dagr-hint-'+a.label
        # Preserve partial reports even when the test or host instrumentation failed.
        command(['pull',base+'.json',str(a.output/'device-result.json')],'pull-report',30,False)
        if instrumentation_error is not None: raise instrumentation_error
        report=json.loads((a.output/'device-result.json').read_text(encoding='utf-8'))
        assert 'OK (1 test)' in text
        assert report['label']==a.label and report['order']==ORDERS[a.round]
        assert report['samplesPerBlock']==a.samples and report['warmupsPerBlock']==a.warmups
        assert report['probesEnabled']==(a.probes=='true') and report['traceEnabled']==a.trace_markers
        assert report['minimumPeriodNs']==a.period_ms*1_000_000
        assert report['diagnosticsEnabled']==a.diagnostics
        summary=summarize(report)
        command(['pull',base+'-heads.bin',str(a.output/'heads.bin')],'pull-heads',30)
        assert digest(a.output/'heads.bin')==report['headSha256']
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        host.update(completed=True,headSha256=report['headSha256'])
    except BaseException as error:
        host['failure']=repr(error); raise
    finally:
        if connected:
            try:
                command(['shell','am','force-stop','com.example.handyevent'],'stop-after')
                command(['shell','dumpsys','thermalservice'],'thermal-after')
            except Exception as error: host['cleanupFailure']=repr(error)
        host['endUnixNs']=time.time_ns()
        (a.output/'receipt.json').write_text(json.dumps(host,indent=2),encoding='utf-8')
    print(json.dumps(dict(completed=host['completed'],output=str(a.output))))

if __name__=='__main__': main()
