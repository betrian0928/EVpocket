"""Copy named app-private JSON evidence through ADB without shell redirection or encoding changes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('files',nargs='+')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
output=(root/args.output).resolve()
assert output.is_relative_to(root), 'Evidence output must stay within this workspace'
adb=Path.home()/'AppData/Local/Android/Sdk/platform-tools/adb.exe'
output.mkdir(parents=True,exist_ok=True)
for name in args.files:
    assert re.fullmatch(r'[A-Za-z0-9_-]+\.json',name), 'Expected a plain JSON filename'
    data=subprocess.check_output([str(adb),'-s',args.device,'exec-out','run-as',
        'com.example.handyevent','cat','files/'+name],timeout=60)
    json.loads(data)
    (output/name).write_bytes(data)
    print(json.dumps({'file':str((output/name).relative_to(root)), 'bytes':len(data),
        'sha256':hashlib.sha256(data).hexdigest()}))
