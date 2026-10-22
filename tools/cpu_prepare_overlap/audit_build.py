"""Audit the exact changed source set and unchanged model/shader assets."""
import argparse,ast,hashlib,json,struct,zipfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[2];out=a.build/'audit.json';assert not out.exists()
sha=lambda x:hashlib.sha256(x).hexdigest()
decoder=root/'docs/experiments/assets/2026-09-08-runtime-mode-study/artifact-audit.py'
scope={'struct':struct,'sha':sha};parsed=ast.parse(decoder.read_text())
exec(compile(ast.Module(body=[x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name in ('u32','axml')],type_ignores=[]),str(decoder),'exec'),scope)
receipt=json.loads((a.build/'receipt.json').read_text(encoding='utf-8-sig'))
base=Path('D:/BuildTemp/dagr-runtime-0908/app/src/main');current=Path(receipt['buildRoot'])/'app/src/main'
changed=[];files=[]
for original in base.rglob('*'):
    if not original.is_file():continue
    rel=original.relative_to(base);same=sha(original.read_bytes())==sha((current/rel).read_bytes())
    files.append(dict(path=rel.as_posix(),same=same))
    if not same:changed.append(rel.as_posix())
expected=['cpp/dagr_engine.cpp','java/com/example/handyevent/DagrEventPipeline.kt','java/com/example/handyevent/DagrGraphNative.kt']
assert sorted(changed)==sorted(expected)
added={f.relative_to(current).as_posix() for f in current.rglob('*') if f.is_file()}-{f.relative_to(base).as_posix() for f in base.rglob('*') if f.is_file()}
assert added=={'cpp/dagr_pool_prepare_ahead.h'}
for name,digest in receipt['sources'].items():assert sha((Path(__file__).parent/'source'/name).read_bytes())==digest
assets={};assetChanges={}
for kind in ('app','test'):
    apk=a.build/(kind+'.apk');assert sha(apk.read_bytes())==receipt['artifacts'][kind]['sha256']
    with zipfile.ZipFile(apk) as z,zipfile.ZipFile(root/'.dagr-runs/runtime-mode-study/builds/nondebuggable-v2'/(kind+'.apk')) as old:
        attrs=next(x['attributes'] for x in scope['axml'](z.read('AndroidManifest.xml')) if x['tag']=='application')
        assert attrs.get('debuggable',False) is False
        names={x for x in z.namelist() if x.startswith('assets/')};assert names=={x for x in old.namelist() if x.startswith('assets/')}
        different=sorted(x for x in names if z.read(x)!=old.read(x))
        # DEX method additions regenerate ART's baseline profile. This file is
        # compiler metadata, not a model tensor, input fixture or shader.
        assert different==(['assets/dexopt/baseline.prof'] if kind=='app' else [])
        assets[kind]=len(names)-len(different);assetChanges[kind]=different
result=dict(changedMainSources=changed,addedMainSources=sorted(added),identicalAssets=assets,
    changedAssets=assetChanges,mainSourceCount=len(files),debuggable=False,sourceAndApkHashesVerified=True,productionPerformanceAccepted=False)
out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
