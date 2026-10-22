"""Run isolated strict HTP cases and preserve failures without changing the app APK.

Requires the Gate0 androidTest APK already installed. Each case starts a new
instrumentation process; no CPU fallback is permitted by the device test.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adb', required=True)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--no-profile', action='store_true', help='Avoid a second cold compile; strict still required')
    parser.add_argument('--context-cache', action='store_true', help='Enable identity-bound HTP context cache for cooldown reruns')
    parser.add_argument('--skip-stage', action='store_true', help='Reuse device inputs after checking every file SHA256')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = [args.adb, '-s', args.serial]

    def adb(*parts, timeout=60, check=True):
        result = subprocess.run(prefix + list(parts), capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(result.stderr.decode('utf-8', 'replace'))
        return result

    def read_text(*parts, **kwargs):
        return adb(*parts, **kwargs).stdout.decode('utf-8', 'replace')

    installed = read_text('shell', 'pm', 'path', 'com.example.handyevent').strip()
    app_path = installed.split('package:', 1)[1].splitlines()[0]
    test_path = read_text('shell', 'pm', 'path', 'com.example.handyevent.test').strip().split('package:', 1)[1].splitlines()[0]
    identity = dict(startedAt=dt.datetime.now().astimezone().isoformat(),
                    appSha256=read_text('shell', 'sha256sum', app_path).split()[0],
                    testApkSha256=read_text('shell', 'sha256sum', test_path).split()[0],
                    fingerprint=read_text('shell', 'getprop', 'ro.build.fingerprint').strip(),
                    commandCases=args.cases, warmups=5, samples=args.samples,
                    strict=True, executionPrecision='HTP fp16; ONNX float32 IO',
                    scriptSha256=sha256(__file__), installedAppUnchanged=True)
    (args.output / 'run-identity.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
    summaries = []
    for case_id in args.cases:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', case_id):
            raise ValueError(f'Unsafe case id: {case_id}')
        source = args.models / case_id
        manifest = source / 'manifest.json'
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        target = args.output / case_id
        target.mkdir(exist_ok=False)
        (target / 'manifest.json').write_bytes(manifest.read_bytes())
        hashes = {p.relative_to(source).as_posix(): sha256(p) for p in source.rglob('*') if p.is_file()}
        (target / 'input-sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
        remote = '/data/local/tmp/dagr_npu_gate0'
        adb('shell', 'mkdir', '-p', remote)
        start = time.monotonic()
        if args.skip_stage:
            for name, expected_hash in hashes.items():
                actual_hash = read_text('shell', 'run-as', 'com.example.handyevent', 'sha256sum',
                                       f'files/npu_event_gate0/{case_id}/{name}').split()[0]
                if expected_hash != actual_hash:
                    raise RuntimeError(f'Device fixture SHA mismatch: {case_id}/{name}')
        else:
            adb('push', str(source), remote + '/', timeout=240)
            adb('shell', 'run-as', 'com.example.handyevent', 'mkdir', '-p', 'files/npu_event_gate0')
            adb('shell', 'run-as', 'com.example.handyevent', 'cp', '-R', remote + '/' + case_id,
                'files/npu_event_gate0/', timeout=120)
        staging_seconds = time.monotonic() - start
        (target / 'thermal-before.txt').write_text(read_text('shell', 'dumpsys', 'thermalservice'), encoding='utf-8')
        device_start = read_text('shell', 'date', '+%m-%d_%H:%M:%S.000').strip().replace('_', ' ')
        command = ['shell', 'am', 'instrument', '-w', '-r', '-e', 'class',
                   'com.example.handyevent.DagrEventNpuGate0DeviceTest', '-e', 'dagrNpuCase', case_id,
                   '-e', 'dagrNpuSamples', str(args.samples),
                   '-e', 'dagrNpuProfile', 'false' if args.no_profile else 'true',
                   '-e', 'dagrNpuContextCache', 'true' if args.context_cache else 'false',
                   'com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner']
        adb('shell', 'run-as', 'com.example.handyevent', 'rm', '-f',
            f'files/npu_event_gate0/results/{case_id}.json')
        status = dict(case=case_id, stagingSeconds=staging_seconds, completed=False)
        try:
            result = adb(*command, timeout=args.timeout, check=False)
            output = result.stdout.decode('utf-8', 'replace') + result.stderr.decode('utf-8', 'replace')
            status.update(adbExitCode=result.returncode, instrumentationPassed=(
                result.returncode == 0 and bool(re.search(r'OK \(1 test\)', output))
                and 'INSTRUMENTATION_CODE: -1' in output))
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b'').decode('utf-8', 'replace')
            status.update(timeoutSeconds=args.timeout, instrumentationPassed=False)
            adb('shell', 'am', 'force-stop', 'com.example.handyevent', check=False)
        (target / 'instrumentation.log').write_text(output, encoding='utf-8')
        (target / 'logcat.txt').write_text(read_text('logcat', '-d', '-v', 'threadtime', '-T', device_start,
                                                    timeout=60, check=False), encoding='utf-8')
        (target / 'thermal-after.txt').write_text(read_text('shell', 'dumpsys', 'thermalservice'), encoding='utf-8')
        result_text = read_text('exec-out', 'run-as', 'com.example.handyevent', 'cat',
                               f'files/npu_event_gate0/results/{case_id}.json', check=False)
        try:
            device = json.loads(result_text)
            (target / 'device-result.json').write_text(json.dumps(device, indent=2), encoding='utf-8')
            status['deviceResult'] = device
            status['completed'] = device.get('status') in ('completed', 'completed_with_profile_error', 'failed')
            for key in ('ortProfilePath', 'qnnProfilePath'):
                path = device.get('profile', {}).get(key)
                if path and '/files/npu_event_gate0/results/' in path:
                    content = adb('exec-out', 'run-as', 'com.example.handyevent', 'cat', path, check=False)
                    if content.returncode == 0:
                        filename = 'ort-profile.json' if key == 'ortProfilePath' else 'qnn-profile.csv'
                        (target / filename).write_bytes(content.stdout)
        except json.JSONDecodeError:
            status['missingDeviceResult'] = result_text
        (target / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        summaries.append(status)
        (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
        device = status.get('deviceResult', {})
        print(json.dumps(dict(case=case_id, completed=status['completed'],
                              instrumentationPassed=status.get('instrumentationPassed'),
                              status=device.get('status'), timing=device.get('timingSummary'),
                              failure=device.get('failure'))), flush=True)
    final_hash = read_text('shell', 'sha256sum', app_path).split()[0]
    identity['installedAppUnchanged'] = final_hash == identity['appSha256']
    identity['endedAt'] = dt.datetime.now().astimezone().isoformat()
    (args.output / 'run-identity.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
    if not identity['installedAppUnchanged']:
        raise RuntimeError('Installed application changed during the benchmark')


if __name__ == '__main__':
    main()
