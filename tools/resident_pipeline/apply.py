"""Apply only the resident variant to a frozen exact-v4 copy, repeatably."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one insertion point: {old[:80]!r}")
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    args = parser.parse_args()
    dest = args.build.resolve()
    manifest = dest / 'state-lifecycle-snapshot.json'
    if not manifest.is_file():
        raise RuntimeError('Expected isolated exact-v4 snapshot')
    (dest / 'resident-source.json').unlink(missing_ok=True)
    backup = dest / 'resident-original'
    backup.mkdir(exist_ok=True)

    def edit(relative, transform):
        target = dest / relative
        original = backup / relative
        if not original.exists():
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, original)
        if relative == 'app/src/main/cpp/dagr_engine.cpp' and hashlib.sha256(original.read_bytes()).hexdigest() != '5db4539a5c5d3801d935d017866117218af20919188a334a4540b7243b20350c':
            raise RuntimeError('Engine baseline differs from tested exact v4')
        target.write_text(transform(original.read_text(encoding='utf-8')), encoding='utf-8')

    def engine(s):
        s = replace_once(s, '#include "dagr_spatial_store.h"',
                        '#include "dagr_spatial_store.h"\n#include "ResidentRgbSampling.h"')
        s = replace_once(s, '    explicit DagrEngine(AAssetManager* assets) {',
                        '    explicit DagrEngine(AAssetManager* assets) {\n        residentAssets_=assets;')
        s = replace_once(s, '            vkDeviceWaitIdle(device_);',
                        '            vkDeviceWaitIdle(device_);\n            releaseResidentFeatures();\n            destroyResidentGeometry();')
        s = replace_once(s, '    bool ownedGraphQueue_=false;',
                        '#include "ResidentGeometry.cpp.inc"\n#include "ResidentFeatures.cpp.inc"\n#include "ResidentNetwork.cpp.inc"\n\n    bool ownedGraphQueue_=false;')
        s = replace_once(s, '        g_engine = new DagrEngine(assets);',
                        '        g_residentAssetsOwner=env->NewGlobalRef(assetManager);\n'
                        '        if(!g_residentAssetsOwner)throw std::runtime_error("resident assets owner allocation");\n'
                        '        g_engine = new DagrEngine(assets);')
        s = replace_once(s, 'Java_com_example_handyevent_DagrGraphNative_destroy(JNIEnv*, jobject)',
                        'Java_com_example_handyevent_DagrGraphNative_destroy(JNIEnv* env, jobject)')
        # Both create/reset and destroy must release the prior Java asset owner.
        s = s.replace('        g_engine = nullptr;\n        AAssetManager* assets',
                      '        g_engine = nullptr;\n        if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}\n        AAssetManager* assets', 1)
        s = replace_once(s, '    g_engine = nullptr;\n    g_lastError.clear();',
                        '    g_engine = nullptr;\n    if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}\n    g_lastError.clear();')
        s = replace_once(s, 'DagrEngine* g_engine = nullptr;',
                        'DagrEngine* g_engine = nullptr;\njobject g_residentAssetsOwner = nullptr;')
        create_at = s.index('Java_com_example_handyevent_DagrGraphNative_create(')
        destroy_at = s.index('Java_com_example_handyevent_DagrGraphNative_destroy(')
        create = s[create_at:destroy_at]
        create = replace_once(create, '    } catch (const std::exception& e) {\n        g_lastError = e.what();',
                              '    } catch (const std::exception& e) {\n'
                              '        if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}\n'
                              '        g_lastError = e.what();')
        s = s[:create_at] + create + s[destroy_at:]
        return s + '\n' + (HERE / 'ResidentNetworkJni.cpp.inc').read_text(encoding='utf-8')

    def kotlin(s):
        s = replace_once(s, '    var ownedSpatialOptimize=false',
                        '    var ownedSpatialOptimize=false\n    var residentPipelineMode=0\n    var residentPipelineStats=LongArray(0);private set')
        s = replace_once(s, '        check(!closed && !running);running=true\n        val begin=System.nanoTime()',
                        '        check(!closed && !running);require(residentPipelineMode in 0..1);running=true\n'
                        '        residentPipelineStats=LongArray(16).also{it[0]=1}\n        val begin=System.nanoTime()')
        s = replace_once(s, '            ownedSpatialStats=DagrGraphNative.runSpatialNetwork(',
                        '            ownedSpatialStats=if(residentPipelineMode==1) DagrGraphNative.runResidentSpatialNetwork(handle,slots.getValue("block1").id,names.map{slots.getValue(it).id}.toIntArray(),\n'
                        '                ints,floats,bias,out[0],out[1],out[2],out[3],out[4],out[5],residentPipelineStats)\n'
                        '            else DagrGraphNative.runSpatialNetwork(')
        return s

    def native(s):
        anchor = '    external fun runSpatialNetwork('
        insert = '''    external fun runResidentSpatialNetwork(handle:Long,blockSlot:Int,slots:IntArray,poolInts:IntArray,
        poolFloats:FloatArray,biases:FloatArray,c1:FloatArray,r1:FloatArray,o1:FloatArray,
        c2:FloatArray,r2:FloatArray,o2:FloatArray,ledger:LongArray):LongArray
'''
        return replace_once(s, anchor, insert + anchor)

    for name in ('ResidentGeometry.cpp.inc', 'ResidentFeatures.cpp.inc', 'ResidentNetwork.cpp.inc',
                 'ResidentRgbSampling.h', 'ResidentRgbSampling.cpp'):
        shutil.copy2(HERE / name, dest / 'app/src/main/cpp' / name)
    for shader in HERE.glob('dagr_resident_*.comp'):
        shutil.copy2(shader, dest / 'app/src/main/shaders' / shader.name)
    edit('app/src/main/cpp/dagr_engine.cpp', engine)
    edit('app/src/main/cpp/Android.mk', lambda s: replace_once(s, ' dagr_spatial_store.cpp',
                                                            ' dagr_spatial_store.cpp ResidentRgbSampling.cpp'))
    edit('app/src/main/java/com/example/handyevent/DagrEventPipeline.kt', kotlin)
    edit('app/src/main/java/com/example/handyevent/DagrGraphNative.kt', native)
    edit('app/build.gradle.kts', lambda s: replace_once(s, 'applicationId = "com.example.handyevent.interframe"',
                                                       'applicationId = "io.github.betrian0928.evpocket"'))
    test = HERE / 'DagrResidentPipelineDeviceTest.kt'
    if test.is_file():
        shutil.copy2(test, dest / 'app/src/androidTest/java/com/example/handyevent' / test.name)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir() if p.is_file()}
    (dest / 'resident-source.json').write_text(json.dumps({'build': str(dest), 'files': files}, indent=2), encoding='utf-8')
    print(json.dumps({'build': str(dest), 'applied': True}))


if __name__ == '__main__':
    main()
