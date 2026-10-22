"""Record the built sources and APKs; validate the actual packaged SPIR-V."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--validator', required=True, type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = (build / 'resident-build.log').read_bytes()
    if b'BUILD SUCCESSFUL' not in log:
        raise RuntimeError('Build log does not confirm success')
    (output / 'build.log').write_bytes(log)
    artifacts = {}
    for kind, folder in (('app', 'debug'), ('test', 'androidTest/debug')):
        directory = build / 'app/build/outputs/apk' / folder
        meta = json.loads((directory / 'output-metadata.json').read_text())
        expected = 'io.github.betrian0928.evpocket' + ('.test' if kind == 'test' else '')
        if meta['applicationId'] != expected or len(meta['elements']) != 1:
            raise RuntimeError('Unexpected package or artifact split')
        apk = directory / meta['elements'][0]['outputFile']
        artifacts[kind] = {'path': str(apk), 'sha256': digest(apk), 'bytes': apk.stat().st_size,
                           'applicationId': expected}
    shader_dir = output / 'packaged-shaders'
    shader_dir.mkdir()
    shaders = []
    with zipfile.ZipFile(artifacts['app']['path']) as archive:
        for name in archive.namelist():
            if name.startswith('assets/shaders/dagr_resident_') and name.endswith('.comp.spv'):
                target = shader_dir / Path(name).name
                target.write_bytes(archive.read(name))
                result = subprocess.run([str(args.validator), '--target-env', 'vulkan1.0', str(target)],
                                        capture_output=True, timeout=60)
                shaders.append({'asset': name, 'sha256': digest(target), 'valid': result.returncode == 0})
                if result.returncode:
                    raise RuntimeError(result.stderr.decode(errors='replace'))
    if len(shaders) != 5:
        raise RuntimeError('Expected all five resident shaders in the actual APK')
    source_files = {}
    with zipfile.ZipFile(output / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(build.rglob('*')):
            relative = path.relative_to(build)
            if any(part in {'build', '.cxx', '.gradle', 'tmp', 'resident-original', 'interframe-original',
                            'shader-check'} for part in relative.parts):
                continue
            if not path.is_file() or path.suffix in {'.apk', '.log', '.tar'}:
                continue
            if relative.parts[0] not in {'app', 'gradle'} and len(relative.parts) != 1:
                continue
            source_files[relative.as_posix()] = digest(path)
            archive.write(path, relative.as_posix())
    report = {'status': 'built_not_device_validated', 'artifacts': artifacts,
              'packagedShaders': shaders, 'files': source_files, 'sourceArchiveSha256': digest(output / 'source.zip'),
              'deviceInferenceExecuted': False, 'deviceBenchmarkExecuted': False,
              'performanceClaim': None}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'sources': len(source_files), 'packagedShadersValidated': len(shaders),
                      'artifacts': artifacts}))


if __name__ == '__main__':
    main()
