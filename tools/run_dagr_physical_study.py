"""Record a bounded physical-source study using the saved ROI and sealed APKs.

The existing instrumentation test restores saved ROI/preferences in finally.
This runner never overrides thermal status or silently accepts skipped tests.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--build-receipt', required=True, type=Path)
    parser.add_argument('--duration', type=int, default=300)
    parser.add_argument('--install-test-only', action='store_true')
    args = parser.parse_args()
    assert re.fullmatch('[a-z0-9-]+', args.label) and 30 <= args.duration <= 900
    adb = str(Path.home()/'AppData/Local/Android/Sdk/platform-tools/adb.exe')
    prefix = [adb, '-s', args.device]
    stamp = datetime.datetime.now().astimezone()
    folder = Path('docs/experiments/assets')/(stamp.strftime('%Y-%m-%d-%H%M%S-')+args.label)
    folder.mkdir(parents=True, exist_ok=False)

    def run(*items, timeout=30):
        p = subprocess.run([*prefix, *items], capture_output=True, timeout=timeout)
        if p.returncode:
            raise RuntimeError((items[:2], p.returncode, p.stdout.decode(errors='replace'), p.stderr.decode(errors='replace')))
        return p.stdout

    receipt = json.loads(args.build_receipt.read_text(encoding='utf-8-sig'))
    for artifact in receipt['artifacts'].values():
        assert hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest() == artifact['sha256']
    installed = run('shell', 'pm', 'path', 'com.example.handyevent').decode().strip().removeprefix('package:')
    assert re.fullmatch(r'/data/app/[A-Za-z0-9_./~+=-]+/base\.apk', installed)
    actual = run('shell', 'sha256sum', installed).decode().split()[0]
    assert actual == receipt['artifacts']['app']['sha256'], 'Installed main APP differs from sealed build'
    metadata = dict(startedAt=stamp.isoformat(), device=args.device, durationSeconds=args.duration,
        buildReceipt=str(args.build_receipt.resolve()), build=receipt, installedAppSha256=actual,
        detailedProfile=True, savedRoiRequired=True,
        scope='Physical saved-ROI diagnostic; no thermal override; mixed scene is not a same-input speed comparison.')
    (folder/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Evidence: '+str(folder.resolve()), flush=True)
    if args.install_test_only:
        (folder/'install-test.txt').write_bytes(run('install','-r','-t',str(Path(receipt['artifacts']['test']['path']).resolve()),timeout=240))
    (folder/'thermal-before.txt').write_bytes(run('shell','dumpsys','thermalservice'))
    roi_before = run('shell','run-as','com.example.handyevent','cat','shared_prefs/handyevent_common_roi.xml')
    (folder/'saved-roi-before.xml').write_bytes(roi_before)
    classes='com.example.handyevent.DagrLiveDeviceTest#mainModeRunsFullDagrOnPhysicalSourcesAndRoiClearStopsFusion'
    command=[*prefix,'shell','am','instrument','-w','-r','-e','class',classes,
        '-e','dagrPhysicalDurationSeconds',str(args.duration),'-e','dagrDetailedProfile','true',
        '-e','dagrPhysicalUseSavedRoi','true','com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner']
    with (folder/'continuous-logcat.txt').open('wb') as log, (folder/'instrumentation.log').open('wb') as output:
        logger=subprocess.Popen([*prefix,'logcat','-v','threadtime','-T','1','DagrLive:I','UsbReader:I','CameraThermal:I','System.out:I','TestRunner:I','AndroidRuntime:E','*:S'],stdout=log,stderr=subprocess.STDOUT)
        process=None
        try:
            process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT)
            begin=time.monotonic()
            while process.poll() is None:
                try: process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    print(json.dumps(dict(running=True, elapsedSeconds=round(time.monotonic()-begin), instrumentClientPid=process.pid)),flush=True)
                    if time.monotonic()-begin > args.duration+240:
                        raise TimeoutError('Physical study exceeded bounded startup/run/cleanup duration; inspect app before retry')
            code=process.returncode
        finally:
            logger.terminate()
            try: logger.wait(timeout=10)
            except subprocess.TimeoutExpired: logger.kill(); logger.wait()
    text=(folder/'instrumentation.log').read_text(encoding='utf-8',errors='replace')
    passed=code==0 and re.search(r'OK \([1-9]\d* tests?\)',text) is not None and 'INSTRUMENTATION_CODE: -1' in text and not re.search(r'FAILURES!!!|INSTRUMENTATION_FAILED|INSTRUMENTATION_STATUS_CODE: -[34]\b',text)
    (folder/'thermal-after.txt').write_bytes(run('shell','dumpsys','thermalservice'))
    roi_after=run('shell','run-as','com.example.handyevent','cat','shared_prefs/handyevent_common_roi.xml')
    (folder/'saved-roi-after.xml').write_bytes(roi_after)
    pulls={}
    for name in ('dagr-sustained.json','dagr-roi-clear-physical-tail.json'):
        try:
            data=run('exec-out','run-as','com.example.handyevent','cat','files/'+name)
            json.loads(data)
            (folder/name).write_bytes(data)
            pulls[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        except Exception as error: pulls[name]=dict(error=str(error))
    result=dict(passed=passed,instrumentExit=code,endedAt=datetime.datetime.now().astimezone().isoformat(),
        roiPreferencesBytesRestored=roi_before==roi_after,pulls=pulls,
        scope='Test success is not a realtime or detection-accuracy verdict; inspect sustained data and complete logs.')
    (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return 0 if passed and roi_before==roi_after else 2


if __name__=='__main__':
    raise SystemExit(main())
