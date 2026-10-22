"""Reuse unchanged pool1 sampled inputs; pooling topology/reduction remains complete."""
from pathlib import Path
import argparse
import shutil


def once(s,a,b):
    assert s.count(a)==1,(a[:90],s.count(a))
    return s.replace(a,b,1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination).resolve()
    assert (d/'interframe-native-prefix-applied.txt').exists()
    flag=d/'interframe-pool-image-prefix-applied.txt';assert not flag.exists()
    base=d/'app/src/main'
    files=[base/'cpp/dagr_engine.cpp',base/'shaders/dagr_image_sample_taps.comp',
        base/'java/com/example/handyevent/DagrGraphNative.kt',base/'java/com/example/handyevent/DagrEventPipeline.kt']
    for f in files: shutil.copy2(f,d/'interframe-original'/('before-pool-image-prefix-'+f.name))
    s=files[0].read_text(encoding='utf-8')
    s=once(s,'uint32_t nodeCount, eventChannels, imageChannels, plane, groupsPerRow;',
        'uint32_t nodeCount, eventChannels, imageChannels, plane, groupsPerRow, baseNode = 0;')
    s=once(s,'sizeof(PoolImagePush) == 20','sizeof(PoolImagePush) == 24')
    s=once(s,'    std::vector<float> channelLastScratch;  // CPU fallback, reused by this slot only.',
        '''    std::vector<float> channelLastScratch;  // CPU fallback, reused by this slot only.
    // Independent snapshots prove input equivalence; they do not rely on node count,
    // Java array identity, or a promise that the producer remained unchanged.
    std::vector<float> prefixEvents, prefixPositions, prefixFeature;
    uint32_t prefixNodes = 0;''')
    start=s.index('    uint32_t runPool(')
    end=s.index('    bool preparePoolImage(',start)
    method=s[start:end]
    method=once(method,'        poolTiming_ = StageTiming{};', '''        const uint32_t previousPoolImageNodes = poolImage_.prefixNodes;
        poolImage_.prefixNodes = 0; // Any failure or non-image writer invalidates reuse.
        poolTiming_ = StageTiming{};''')
    method=once(method,'imageInput->residentBlock1, *imageEvents, checkedEventContents);',
        '''imageInput->residentBlock1, *imageEvents, checkedEventContents, previousPoolImageNodes);
            samplePush.baseNode = static_cast<uint32_t>(poolImagePrefixStats_[0]);
            sampleGrid = grid2d(std::max(1u, (nodeCount - samplePush.baseNode) * channels), 64u);
            samplePush.groupsPerRow = sampleGrid.perRow;''')
    anchor='''        poolTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());'''
    method=once(method,anchor,'''        if (poolImagePrefixEnabled_ && imageInput != nullptr && imageInput->residentBlock1) {
            const auto* ev = static_cast<const float*>(imageEvents->mapped);
            const auto* pos = static_cast<const float*>(nodePos_.mapped);
            const auto* feature = static_cast<const float*>(poolImage_.feature.mapped);
            poolImage_.prefixEvents.assign(ev, ev + size_t(nodeCount) * poolImage_.eventChannels);
            poolImage_.prefixPositions.assign(pos, pos + size_t(nodeCount) * 3);
            poolImage_.prefixFeature.assign(feature, feature + poolImageFeatureElements());
            poolImage_.prefixNodes = nodeCount; // Commit only after all outputs succeeded.
        }
'''+anchor)
    s=s[:start]+method+s[end:]
    start=s.index('    bool preparePoolImage(');end=s.index('\n    void createInstance()',start)
    method=s[start:end]
    method=once(method,'const MappedBuffer& events, bool checkedEventContents) {',
        'const MappedBuffer& events, bool checkedEventContents, uint32_t previousNodes) {')
    anchor='        PoolDiagnosticTrace tapsTrace(detail ? "DAGR_pool_tapPrepare" : nullptr);'
    method=once(method,anchor,'''        uint32_t saved=0;
        if (poolImagePrefixEnabled_ && prefixEnabled_ && residentBlock1 && previousNodes>0 && previousNodes<=nodeCount &&
            poolImage_.prefixEvents.size()==size_t(previousNodes)*poolImage_.eventChannels &&
            poolImage_.prefixPositions.size()==size_t(previousNodes)*3 &&
            poolImage_.prefixFeature.size()==poolImageFeatureElements() &&
            std::memcmp(poolImage_.prefixEvents.data(),events.mapped,poolImage_.prefixEvents.size()*sizeof(float))==0 &&
            std::memcmp(poolImage_.prefixPositions.data(),positions,poolImage_.prefixPositions.size()*sizeof(float))==0 &&
            std::memcmp(poolImage_.prefixFeature.data(),poolImage_.feature.mapped,poolImage_.prefixFeature.size()*sizeof(float))==0) saved=previousNodes;
        poolImagePrefixStats_={int64_t(saved),int64_t(nodeCount-saved)};
        const uint32_t preparedNodes=nodeCount-saved;
'''+anchor)
    # All four tap preparation choices keep their original arithmetic on the suffix.
    method=method.replace('poolImage_.geometry, positions, 3ull * nodeCount,',
        'poolImage_.geometry, positions + 3ull * saved, 3ull * preparedNodes,')
    method=method.replace('static_cast<int32_t>(nodeCount), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped), maxPoolNodes_',
        'static_cast<int32_t>(preparedNodes), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved, maxPoolNodes_ - saved')
    method=method.replace('static_cast<int32_t>(nodeCount),\n                static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped), maxPoolNodes_',
        'static_cast<int32_t>(preparedNodes),\n                static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved, maxPoolNodes_ - saved')
    method=method.replace('static_cast<int32_t>(nodeCount), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped),\n                maxPoolNodes_, poolTapCache_',
        'static_cast<int32_t>(preparedNodes), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved,\n                maxPoolNodes_ - saved, poolTapCache_')
    # A fused classifier only inspected new records. Reclassify full retained taps so
    # an old fallback/subnormal reason cannot disappear merely because rows were cached.
    method=once(method,'if (!fusedPoolTapPrepare_) {\n        OptionalPoolPhase classify',
        'if (!fusedPoolTapPrepare_ || saved > 0) {\n        OptionalPoolPhase classify')
    method=once(method,'static_cast<uint64_t>(nodeCount) * sizeof(dagr_image_gpu::TapRecord)',
        'static_cast<uint64_t>(preparedNodes) * sizeof(dagr_image_gpu::TapRecord)')
    method=once(method,'poolImage_.feature.mapped), positions, static_cast<int32_t>(nodeCount),',
        'poolImage_.feature.mapped), positions + 3ull * saved, static_cast<int32_t>(preparedNodes),')
    method=once(method,'static_cast<const float*>(events.mapped), static_cast<int32_t>(poolImage_.eventChannels),',
        'static_cast<const float*>(events.mapped) + size_t(saved) * poolImage_.eventChannels, static_cast<int32_t>(poolImage_.eventChannels),')
    method=once(method,'static_cast<float*>(poolInput_.mapped), poolImage_.channelLastScratch);',
        'static_cast<float*>(poolInput_.mapped) + size_t(saved) * poolImageChannels(), poolImage_.channelLastScratch);')
    method=once(method,'        const auto sampleStart = std::chrono::steady_clock::now();',
        '''        const auto sampleStart = std::chrono::steady_clock::now();
        // A prior GPU sampler may have written the retained prefix. Preserve it before
        // CPU suffix writes and the whole-buffer flush on non-coherent mapped memory.
        if (saved > 0) invalidate(poolInput_);''')
    method=once(method,'static_cast<uint64_t>(nodeCount) * poolImageChannels()) * sizeof(float)',
        'static_cast<uint64_t>(preparedNodes) * poolImageChannels()) * sizeof(float)')
    s=s[:start]+method+s[end:]
    anchor='    void setBlock1Prefix(bool enabled) {'
    s=once(s,anchor,'''    void setPoolImagePrefix(bool enabled) { poolImagePrefixEnabled_=enabled; poolImagePrefixStats_={0,0}; }
    void copyPoolImagePrefixStats(int64_t* out) const { std::copy(poolImagePrefixStats_.begin(),poolImagePrefixStats_.end(),out); }
'''+anchor)
    s=once(s,'    bool prefixEnabled_ = false;',
        '    bool poolImagePrefixEnabled_ = false;\n    std::array<int64_t,2> poolImagePrefixStats_{};\n    bool prefixEnabled_ = false;')
    s+='''
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolImagePrefix(JNIEnv* env, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try { if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setPoolImagePrefix(enabled==JNI_TRUE);
    } catch (const std::exception& e) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what()); }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolImagePrefixStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    int64_t values[2]={0,0}; if(g_engine) g_engine->copyPoolImagePrefixStats(values);
    jlong data[2]={values[0],values[1]};
    jlongArray out=env->NewLongArray(2);if(out)env->SetLongArrayRegion(out,0,2,data);return out;
}
'''
    files[0].write_text(s,encoding='utf-8')
    s=files[1].read_text(encoding='utf-8')
    s=once(s,'    uint groupsPerRow;','    uint groupsPerRow;\n    uint baseNode;')
    s=once(s,'    uint stride = pc.eventChannels + pc.imageChannels;',
        '    uint stride = pc.eventChannels + pc.imageChannels;\n    index += pc.baseNode * stride;')
    files[1].write_text(s,encoding='utf-8')
    s=files[2].read_text(encoding='utf-8')
    anchor='    external fun setBlock1Prefix(enabled: Boolean)'
    s=once(s,anchor,anchor+'\n    external fun setPoolImagePrefix(enabled: Boolean)\n    external fun poolImagePrefixStats(): LongArray')
    files[2].write_text(s,encoding='utf-8')
    s=files[3].read_text(encoding='utf-8')
    s=once(s,'    var interframePrefixReuse: Boolean = false',
        '    var interframePoolImagePrefixReuse: Boolean = false\n    var interframePrefixReuse: Boolean = false')
    anchor='        currentBlock1GpuPreparation = block1GpuPrepareMode'
    s=once(s,anchor,anchor+'\n        DagrGraphNative.setPoolImagePrefix(interframePoolImagePrefixReuse)')
    files[3].write_text(s,encoding='utf-8')
    flag.write_text('Exact pool1 image suffix preparation; complete pooling topology and reductions preserved.\n')
    print('Applied isolated pool image prefix candidate')


if __name__=='__main__':main()
