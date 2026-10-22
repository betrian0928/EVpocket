"""Freeze a separate interframe app; never edit the CPU optimization checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root / '.dagr-runs/cpu-gpu-0906'
    dest = Path(args.destination).resolve()
    if dest.exists():
        raise SystemExit(f'Refusing to overwrite isolated build: {dest}')
    dest.mkdir(parents=True)
    records = []
    def copy(path):
        relative = path.relative_to(source)
        data = path.read_bytes()
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append(dict(path=relative.as_posix(), sha256=hashlib.sha256(data).hexdigest()))
    for name in ('build.gradle.kts', 'settings.gradle.kts', 'gradle.properties', 'gradlew', 'gradlew.bat'):
        copy(source / name)
    for path in (source / 'gradle').rglob('*'):
        if path.is_file(): copy(path)
    for path in (source / 'app').rglob('*'):
        relative = path.relative_to(source / 'app')
        if any(p in {'build', '.cxx', '.gradle', 'assets', 'jniLibs'} for p in relative.parts): continue
        if path.is_file(): copy(path)
    # Model and golden assets are read-only shared sources, not copied onto C:.
    gradle = dest / 'app/build.gradle.kts'
    text = gradle.read_text(encoding='utf-8')
    text = text.replace('applicationId = "com.example.handyevent"',
                        'applicationId = "com.example.handyevent.interframe"')
    def quoted(path): return json.dumps(path.as_posix(), ensure_ascii=False)
    text += '\nandroid {\n'
    for kind in ('main', 'androidTest'):
        assets = source / f'app/src/{kind}/assets'
        if assets.exists(): text += f'    sourceSets.getByName("{kind}").assets.srcDir({quoted(assets)})\n'
    libs = source / 'app/src/main/jniLibs'
    if libs.exists(): text += f'    sourceSets.getByName("main").jniLibs.srcDir({quoted(libs)})\n'
    text += '}\n'
    gradle.write_text(text, encoding='utf-8')
    shutil.copy2(Path('D:/BuildTemp/dagr0906/local.properties'), dest / 'local.properties')
    changed = [r['path'] for r in records
               if hashlib.sha256((source / r['path']).read_bytes()).hexdigest() != r['sha256']]
    if changed: raise RuntimeError(f'Source changed during snapshot: {changed}')
    manifest = dict(source=str(source), destination=str(dest), files=records,
                    package='com.example.handyevent.interframe', sourceChangedDuringCopy=False,
                    assetsSharedReadOnly=True, productionSourcesModified=False)
    (dest / 'interframe-source-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    evidence = root / '.dagr-runs/interframe-0909'
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / 'snapshot.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(destination=str(dest), files=len(records), package=manifest['package'])))


if __name__ == '__main__': main()
