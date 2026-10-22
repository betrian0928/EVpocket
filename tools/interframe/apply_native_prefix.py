"""Guarded native prefix preparation, in the isolated interframe checkout only."""
from pathlib import Path
import argparse
import shutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination).resolve()
    assert (d/'interframe-host-prefix-applied.txt').exists()
    flag=d/'interframe-native-prefix-applied.txt';assert not flag.exists()
    base=d/'app/src/main'
    native=base/'cpp/dagr_image_sampling.cpp'
    kotlin=base/'java/com/example/handyevent/DagrImageNative.kt'
    pipeline=base/'java/com/example/handyevent/DagrEventPipeline.kt'
    for f in [native,kotlin,pipeline]:
        shutil.copy2(f,d/'interframe-original'/('before-native-prefix-'+f.name))
    s=native.read_text(encoding='utf-8')
    start=s.index('extern "C" JNIEXPORT void JNICALL\nJava_com_example_handyevent_DagrImageNative_prepareBlock1DirectNative(')
    end=s.index('\n// Default-off prefix for a GPU sampler.',start)
    method=s[start:end]
    method=method.replace('JNIEXPORT void','JNIEXPORT jint',1).replace('prepareBlock1DirectNative(','prepareBlock1PrefixDirectNative(',1)
    method=method.replace('jobject packedBuffer, jobject positionBuffer, jboolean fusedPrepare, jboolean specializedPrepare, jboolean pixelCache) {',
        '''jobject packedBuffer, jobject positionBuffer,
        jfloatArray oldFeature, jfloatArray oldPos, jfloatArray oldPolarity) {
    const jboolean fusedPrepare=JNI_FALSE, specializedPrepare=JNI_FALSE, pixelCache=JNI_FALSE;
    // The caller owns the SAME direct buffers as the previous successful prepare.
    // Cache snapshots are immutable; graph/activation reuse has another native guard.''')
    method=method.replace('return;','return 0;')
    anchor='    phase.next("DAGR_block1_prepare_transpose");'
    assert method.count(anchor)==1
    method=method.replace(anchor,'''    jsize saved=0;
    if (oldFeature && oldPos && oldPolarity && env->GetArrayLength(oldFeature)==16*108*160 &&
            env->GetArrayLength(oldPos)%3==0) {
        const jsize oldN=env->GetArrayLength(oldPos)/3;
        if (oldN>0 && oldN<=n && env->GetArrayLength(oldPolarity)==oldN) {
            FloatArrayElements of(env,oldFeature,JNI_ABORT),op(env,oldPos,JNI_ABORT),ov(env,oldPolarity,JNI_ABORT);
            if (!of.data() || !op.data() || !ov.data()) return 0;
            if (std::memcmp(of.data(),f.data(),16*108*160*sizeof(float))==0 &&
                std::memcmp(op.data(),p.data(),static_cast<size_t>(oldN)*3*sizeof(float))==0 &&
                std::memcmp(ov.data(),pol.data(),static_cast<size_t>(oldN)*sizeof(float))==0) saved=oldN;
        }
    }
'''+anchor)
    old='dagr_image::sampleInto(geometry,g_channelLast.data(),p.data(),n,nullptr,0,packed,19,1);'
    assert method.count(old)==1
    method=method.replace(old,'dagr_image::sampleInto(geometry,g_channelLast.data(),p.data()+3*saved,n-saved,nullptr,0,packed+19*saved,19,1);')
    # Keep complete current-input validation, only skip the final packing loop.
    anchor='    phase.next("DAGR_block1_prepare_pack");\n    for(jsize i=0;i<n;++i)'
    assert method.count(anchor)==1
    method=method.replace(anchor,'    phase.next("DAGR_block1_prepare_pack");\n    for(jsize i=saved;i<n;++i)')
    tail='    phase.next("DAGR_block1_prepare_release");\n}'
    assert method.count(tail)==1
    method=method.replace(tail,'    phase.next("DAGR_block1_prepare_release");\n    return saved;\n}')
    native.write_text(s[:end]+'\n'+method+s[end:],encoding='utf-8')
    s=kotlin.read_text(encoding='utf-8')
    anchor='    external fun block1SpecializedCount(): Long'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''    /** Internal cache contract: direct outputs must still contain the previous successful
     * prepare, and snapshots must be owned immutable copies. All current inputs are validated. */
    external fun prepareBlock1PrefixDirectNative(feature: FloatArray, nodePos: FloatArray, polarity: FloatArray,
        packed: java.nio.ByteBuffer, positions: java.nio.ByteBuffer,
        oldFeature: FloatArray, oldPos: FloatArray, oldPolarity: FloatArray): Int
'''+anchor)
    kotlin.write_text(s,encoding='utf-8')
    s=pipeline.read_text(encoding='utf-8')
    anchor='    private var prefixHostNodes = 0\n'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'''    private var prefixDirectPacked: java.nio.ByteBuffer? = null
    private var prefixDirectPositions: java.nio.ByteBuffer? = null
    private var prefixDirectFeature = FloatArray(0)
    private var prefixDirectPos = FloatArray(0)
    private var prefixDirectPol = FloatArray(0)
''')
    anchor='                if (!gpuPrepared) DagrImageNative.prepareBlock1Direct(feature.values, pos, polarity, directBlockInput!!, directBlockPositions!!, fusedPrepare, specializedPrepare, pixelCache)'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''                val samePrefixBuffers=prefixDirectPacked === directBlockInput && prefixDirectPositions === directBlockPositions
                // A failed preparation may partially write the direct outputs. Invalidate
                // before entering native code, and only commit cache ownership on success.
                prefixDirectPacked=null;prefixDirectPositions=null
                var saved=0
                if (!gpuPrepared) {
                    if (interframeHostPrefixReuse && interframePrefixReuse &&
                            !fusedPrepare && !specializedPrepare && !pixelCache &&
                            samePrefixBuffers) {
                        saved=DagrImageNative.prepareBlock1PrefixDirectNative(feature.values,pos,polarity,
                            directBlockInput!!,directBlockPositions!!,prefixDirectFeature,prefixDirectPos,prefixDirectPol)
                    } else DagrImageNative.prepareBlock1Direct(feature.values,pos,polarity,
                        directBlockInput!!,directBlockPositions!!,fusedPrepare,specializedPrepare,pixelCache)
                }
                interframePreparedNodes=n-saved
                if (interframeHostPrefixReuse && !gpuPrepared && !fusedPrepare && !specializedPrepare && !pixelCache) {
                    prefixDirectFeature=feature.values.copyOf();prefixDirectPos=pos.copyOf();prefixDirectPol=polarity.copyOf()
                    prefixDirectPacked=directBlockInput;prefixDirectPositions=directBlockPositions
                } else { prefixDirectPacked=null;prefixDirectPositions=null }
''')
    pipeline.write_text(s,encoding='utf-8')
    flag.write_text('Native suffix packing; exact immutable prefix/feature guard and same-buffer requirement.\n')
    print('Applied native prefix preparation in isolated checkout')


if __name__=='__main__':main()
