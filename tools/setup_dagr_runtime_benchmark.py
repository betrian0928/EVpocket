"""Create a frozen separate build mirror for debuggable-mode experiments.

The source mirror is read-only. No install, source deletion or live backend change.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,default=Path('D:/BuildTemp/dagr0906'))
p.add_argument('--destination',type=Path,default=Path('D:/BuildTemp/dagr-runtime-0908'))
a=p.parse_args()
source=a.source.resolve(); destination=a.destination.resolve()
assert source.is_dir() and not destination.exists(), 'Require a fresh isolated mirror'
assert destination.parent == Path('D:/BuildTemp').resolve()
destination.mkdir()
for name in ['build.gradle.kts','settings.gradle.kts','gradle.properties','local.properties']:
    shutil.copy2(source/name,destination/name)
shutil.copytree(source/'gradle',destination/'gradle')
(destination/'app').mkdir()
for name in ['build.gradle.kts','proguard-rules.pro']:
    shutil.copy2(source/'app'/name,destination/'app'/name)
shutil.copytree(source/'app/src',destination/'app/src')
gradle=destination/'app/build.gradle.kts'
text=gradle.read_text(encoding='utf-8')
marker='        debug {\n            isMinifyEnabled = false'
assert text.count(marker)==1
text=text.replace(marker,marker+'\n            isDebuggable = providers.gradleProperty("dagrRuntimeDebuggable").orNull != "false"')
gradle.write_text(text,encoding='utf-8')
test=root/'tools/runtime_benchmark/DagrRuntimeModeDeviceTest.kt'
shutil.copy2(test,destination/'app/src/androidTest/java/com/example/handyevent'/test.name)
manifest=[]
for path in sorted(destination.rglob('*')):
    if path.is_file():
        manifest.append({'path':path.relative_to(destination).as_posix(),
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
evidence=root/'docs/experiments/assets/2026-09-08-runtime-mode-study'
evidence.mkdir(parents=True,exist_ok=True)
(evidence/'frozen-source.json').write_text(json.dumps({'source':str(source),'buildRoot':str(destination),
    'scope':'Debug build debuggable flag only in Gradle; native NDK_DEBUG and D8 output may follow this flag. Both native configurations retain O3. No R8 optimization changed.',
    'files':manifest},indent=2),encoding='utf-8')
print(json.dumps({'buildRoot':str(destination),'files':len(manifest)}))
