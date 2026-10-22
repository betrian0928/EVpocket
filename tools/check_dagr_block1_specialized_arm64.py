"""Build and run the opt-in frozen-layout core independently on the authorized phone."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',required=True)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--benchmark',action='store_true')
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
src=root/'.dagr-runs/cpu-gpu-0906'
sdk=Path(__import__('os').environ['ANDROID_HOME'])
ndk=sdk/'ndk/28.2.13676358/toolchains/llvm/prebuilt/windows-x86_64'
adb=[str(sdk/'platform-tools/adb.exe'),'-s',a.device]
compiler=ndk/'bin/clang++.exe'
cpp=src/'tools/dagr_image_sampling/check_block1_specialized.cpp'
header=src/'app/src/main/cpp/dagr_block1_prepare_specialized.h'
core=header.with_name('dagr_image_sampling_core.h')
exe=root/'.dagr-runs/check-block1-specialized-arm64'
a.output.mkdir(parents=True,exist_ok=False)
receipt=dict(completed=False,scope='Independent native correctness and optional synthetic microbenchmark. Not full APP performance acceptance.',device=a.device,benchmark=a.benchmark)
def run(cmd,name):
    result=subprocess.run(cmd,capture_output=True,timeout=180)
    (a.output/(name+'.stdout')).write_bytes(result.stdout)
    (a.output/(name+'.stderr')).write_bytes(result.stderr)
    if result.returncode: raise RuntimeError(f'{name} failed ({result.returncode}): {result.stderr.decode(errors="replace")}')
    return result.stdout
try:
    command=[str(compiler),'--target=aarch64-linux-android26','-std=c++20','-O3','-ffp-contract=off','-fno-fast-math',
             '-Wall','-Wextra','-Werror','-static-libstdc++','-I',str(header.parent),str(cpp),'-o',str(exe)]
    receipt['compileCommand']=command
    run(command,'compile')
    run(adb+['shell','dumpsys','thermalservice'],'thermal-before')
    run(adb+['push',str(exe),'/data/local/tmp/check-block1-specialized-arm64'],'push')
    run(adb+['shell','chmod','700','/data/local/tmp/check-block1-specialized-arm64'],'chmod')
    result=run(adb+['shell','/data/local/tmp/check-block1-specialized-arm64']+(['benchmark'] if a.benchmark else []),'native')
    rows=[json.loads(line) for line in result.decode().splitlines()]
    if not rows or rows[0].get('kind')!='conformance' or rows[0].get('passed') is not True: raise ValueError('Missing conformance result')
    if a.benchmark and (rows[-1].get('kind')!='complete' or rows[-1].get('passed') is not True): raise ValueError('Incomplete benchmark')
    run(adb+['shell','dumpsys','thermalservice'],'thermal-after')
    receipt['files']=[dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for f in [compiler,cpp,header,core,exe] if f.is_relative_to(root)]
    receipt['compilerSha256']=hashlib.sha256(compiler.read_bytes()).hexdigest()
    receipt['nativeOutputSha256']=hashlib.sha256(result).hexdigest()
    receipt['completed']=True
    print(json.dumps(dict(output=str(a.output),conformance=rows[0],rows=len(rows))),flush=True)
finally:
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
