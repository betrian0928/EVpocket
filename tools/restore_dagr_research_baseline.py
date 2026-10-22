"""Restore the exact application and test APKs present before this research study."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--adb', required=True)
p.add_argument('--serial', required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
artifacts = [
    ('com.example.handyevent', root / '.dagr-runs/outputs/handyevent-sept08-block1-pixel-cache.apk',
     '4de68d3081b3e9dae5cbe13453c9c2f6b9b147982d3745316227258ed5b55994'),
    ('com.example.handyevent.test', root / '.dagr-runs/npu-event-followup/build-tail-v2/app-debug-androidTest-tail-hybrid.apk',
     'c86eb5a028f36d93252a11a37f9f0df4a37fc13e1ce74018fa111fd0999d2cd3'),
]
assert not a.output.exists(), 'Preserve previous cleanup receipts'
for _, path, expected in artifacts:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
a.output.mkdir(parents=True)
receipt = dict(startedUnixNs=time.time_ns(), restored=False, packages=[])

def command(args, name, timeout=20):
    r = subprocess.run([a.adb, '-s', a.serial, *args], capture_output=True, timeout=timeout)
    text = (r.stdout + r.stderr).decode('utf-8', 'replace')
    (a.output / (name + '.txt')).write_text(text, encoding='utf-8')
    assert r.returncode == 0, (name, text[-1600:])
    return text

try:
    command(['shell', 'am', 'force-stop', 'com.example.handyevent'], 'stop-before')
    for index, (package, path, expected) in enumerate(artifacts):
        assert 'Success' in command(['install', '-r', '-t', str(path)], f'install-{index}', 120)
        device_path = command(['shell', 'pm', 'path', package], f'path-{index}').split('package:')[1].strip()
        actual = command(['shell', 'sha256sum', device_path], f'sha-{index}').split()[0]
        assert actual == expected
        receipt['packages'].append(dict(package=package, source=str(path), sha256=actual))
    command(['shell', 'am', 'force-stop', 'com.example.handyevent'], 'stop-after')
    command(['shell', 'dumpsys', 'thermalservice'], 'thermal-after')
    receipt['restored'] = True
finally:
    receipt['finishedUnixNs'] = time.time_ns()
    (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt))
