"""Compile and execute the actual C++ sampler contract on Windows, never on the phone."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '.dagr-runs/cpu-gpu-0906'
TOOLCHAIN = ROOT / '.dagr-runs/host-cxx'
ZIG = TOOLCHAIN / 'zig-x86_64-windows-0.14.1/zig.exe'
OUTPUT = SOURCE / '.native-checks/block1-fused'
OUTPUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(TOOLCHAIN / 'cache'),
           ZIG_LOCAL_CACHE_DIR=str(TOOLCHAIN / 'local-cache'))
cpp = SOURCE / 'tools/dagr_image_sampling/check_block1_fused.cpp'
header = SOURCE / 'app/src/main/cpp/dagr_image_sampling_core.h'
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
report = {'scope': 'Windows host C++ numerical conformance only; no mobile performance claim',
          'compiler': str(ZIG), 'compilerSha256': digest(ZIG),
          'sources': {str(p.relative_to(SOURCE)): digest(p) for p in (cpp, header)},
          'runs': [], 'completed': False}
manifest = OUTPUT / 'validation.json'
try:
    for name, flags in [('baseline', []), ('avx2', ['-mavx2'])]:
        exe = OUTPUT / f'check_block1_fused_{name}.exe'
        command = [str(ZIG), 'c++', '-target', 'x86_64-windows-gnu', '-std=c++20', '-O3',
                   '-ffp-contract=off', '-fno-fast-math', '-Wall', '-Wextra', '-Werror',
                   *flags, '-I', str(header.parent), str(cpp), '-o', str(exe)]
        run = {'name': name, 'compileCommand': command}
        report['runs'].append(run)
        build = subprocess.run(command, env=env, text=True, capture_output=True)
        run.update(compileExit=build.returncode, compileOutput=build.stdout + build.stderr)
        if build.returncode:
            raise RuntimeError(f'{name} compile failed: {run["compileOutput"]}')
        test = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
        run.update(testExit=test.returncode, stdout=test.stdout, stderr=test.stderr, exeSha256=digest(exe))
        print(name, test.stdout.strip(), flush=True)
        if test.returncode:
            raise RuntimeError(f'{name} conformance failed: {test.stderr}')
    report['completed'] = True
finally:
    manifest.write_text(json.dumps(report, indent=2), encoding='utf-8')
