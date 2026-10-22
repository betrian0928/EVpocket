"""Capture continuous device logs around the existing acceptance runner.

The host poll is diagnostic overhead. No thermal override or workload mutation.
"""
import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADB = pathlib.Path('adb')

def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', required=True)
    parser.add_argument('--seconds', type=int, default=600)
    parser.add_argument('--label', default='sept07-detailed-live')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 900 or not all(c.isalnum() or c == '-' for c in args.label):
        raise ValueError('Invalid duration or label')
    folder = ROOT / 'docs/experiments/assets/2026-09-07-latency-profile' / (dt.datetime.now().strftime('%H%M%S') + '-' + args.label)
    folder.mkdir(parents=True, exist_ok=False)
    adb = [str(ADB), '-s', args.device]
    meta = dict(startedAt=dt.datetime.now().astimezone().isoformat(), device=args.device,
                seconds=args.seconds, label=args.label, thermalPollSeconds=30,
                continuousLogcat=True, clock='logcat epoch; profile JSON host monotonic')
    (folder/'capture-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('Continuous evidence:', folder, flush=True)
    flags = subprocess.CREATE_NO_WINDOW
    with (folder/'continuous-logcat.txt').open('wb') as log, (folder/'logcat-stderr.txt').open('wb') as err, (folder/'runner-output.txt').open('wb') as out, (folder/'thermal-polls.jsonl').open('w', encoding='utf-8') as thermal:
        cat = subprocess.Popen(adb + ['logcat','-v','epoch','-T','1','DagrLive:I','UsbReader:D','EventStreamRepo:D','HandyEvent:I','AndroidRuntime:E','TestRunner:I','System.out:I','*:S'], stdout=log, stderr=err, creationflags=flags)
        proc = None
        try:
            pwsh = 'pwsh'
            proc = subprocess.Popen([str(pwsh),'-NoProfile','-File', str(ROOT/'tools/run_dagr_0906_acceptance.ps1'),
                '-DeviceSerial',args.device,'-Classes','com.example.handyevent.DagrLiveDeviceTest#mainModeRunsFullDagrOnPhysicalSourcesAndRoiClearStopsFusion',
                '-Label',args.label,'-PhysicalDurationSeconds',str(args.seconds),'-DetailedProfile'], stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
            start = time.monotonic(); next_poll = start
            while proc.poll() is None:
                now = time.monotonic()
                if now >= next_poll:
                    read = subprocess.run(adb+['shell','dumpsys','thermalservice'], capture_output=True, timeout=20, creationflags=flags)
                    content = read.stdout.decode('utf-8', errors='replace')
                    thermal.write(json.dumps(dict(hostElapsedSeconds=now-start, hostUtc=dt.datetime.now(dt.timezone.utc).isoformat(), exitCode=read.returncode, text=content))+'\n')
                    thermal.flush()
                    status = next((line.strip() for line in content.splitlines() if 'Thermal Status:' in line), 'thermal read unavailable')
                    print(f'{now-start:.0f}s {status}; logcat_alive={cat.poll() is None}', flush=True)
                    next_poll = now+30
                if now-start > args.seconds+240:
                    raise TimeoutError('Acceptance runner exceeded capture deadline')
                time.sleep(1)
            meta['runnerExit'] = proc.returncode
            meta['logcatEndedEarly'] = cat.poll() is not None
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate(); proc.wait(timeout=20)
            if cat.poll() is None:
                cat.terminate(); cat.wait(timeout=20)
            meta['endedAt'] = dt.datetime.now().astimezone().isoformat()
            (folder/'capture-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print((folder/'runner-output.txt').read_text(encoding='utf-8-sig', errors='replace')[-7000:], flush=True)
    print('Capture:', folder, flush=True)
    if meta.get('runnerExit') != 0 or meta.get('logcatEndedEarly'):
        raise RuntimeError('Acceptance or continuous log capture failed; evidence preserved')

if __name__ == '__main__':
    main()
