"""Apply the first exact append-only GPU candidate to the isolated snapshot only."""
import argparse
from pathlib import Path
import shutil


def change(text, old, new, count=1):
    found = text.count(old)
    if found != count: raise RuntimeError(f'Expected {count} occurrences, got {found}: {old[:100]}')
    return text.replace(old, new)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--destination', required=True)
    dest = Path(p.parse_args().destination).resolve()
    if not (dest / 'interframe-source-manifest.json').is_file(): raise RuntimeError('Not our isolated snapshot')
    if (dest / 'interframe-prefix-applied.txt').exists(): raise RuntimeError('Candidate already applied')
    backup = dest / 'interframe-original'
    paths = [dest / 'app/src/main/cpp/dagr_engine.cpp',
             *dest.glob('app/src/main/shaders/dagr_graph*.comp'),
             *dest.glob('app/src/main/shaders/dagr_spline_lut_fused*.comp'),
             dest / 'app/src/main/java/com/example/handyevent/DagrGraphNative.kt',
             dest / 'app/src/main/java/com/example/handyevent/DagrEventPipeline.kt']
    for path in paths:
        saved = backup / path.relative_to(dest)
        if saved.exists(): shutil.copy2(saved, path)
        else:
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
    native = dest / 'app/src/main/cpp/dagr_engine.cpp'
    s = native.read_text(encoding='utf-8')
    s = change(s, '    uint32_t minIndex;\n    uint32_t edgeStride;\n',
               '    uint32_t minIndex;\n    uint32_t edgeStride;\n    uint32_t baseNode = 0;\n')
    s = change(s, 'static_assert(sizeof(GraphPush) == 9 * sizeof(uint32_t));',
               'static_assert(sizeof(GraphPush) == 10 * sizeof(uint32_t));')
    # Append a scalar to the fused push layout; all matching shaders are updated below.
    begin = s.index('struct SplineLutFusedPush {'); end = s.index('};', begin)
    s = s[:end] + '    uint32_t baseNode = 0;\n' + s[end:]
    s = s.replace('sizeof(SplineLutFusedPush) == 13 * sizeof(uint32_t)',
                  'sizeof(SplineLutFusedPush) == 14 * sizeof(uint32_t)')
    s = change(s, '    void prepareGraphInputs(const int32_t* posInt, uint32_t nodeCount, uint32_t radiusInt,\n                            const char* caller) {',
               '    uint32_t prepareGraphInputs(const int32_t* posInt, uint32_t nodeCount, uint32_t radiusInt,\n                            const char* caller, uint32_t preserveNodes = 0) {')
    s = change(s, '                ++count;\n            }\n        }\n\n        // Upstream pre-fills',
               '                ++count;\n            } else {\n                // A final bounded queue can evict predecessors of OLD destinations.\n                preserveNodes = 0;\n            }\n        }\n\n        // Upstream pre-fills')
    s = change(s, '            std::fill(edges, edges + used, -1);\n            std::fill(edges + edgeStride_, edges + edgeStride_ + used, -1);',
               '            const size_t saved = static_cast<size_t>(preserveNodes) * maxNeighbors_;\n            std::fill(edges + saved, edges + used, -1);\n            std::fill(edges + edgeStride_ + saved, edges + edgeStride_ + used, -1);')
    s = change(s, '        flush(posInt_);\n    }\n\n    void buildGraph',
               '        flush(posInt_);\n        return preserveNodes;\n    }\n\n    void buildGraph')
    # Cache belongs to the layer slot, including the graph configuration used to build it.
    s = change(s, '        uint32_t graphNodeCount = 0;\n',
               '        uint32_t graphNodeCount = 0;\n        uint32_t prefixCachedNodes = 0;\n        std::array<uint32_t, 5> prefixKey{};\n')
    s = change(s, '        swap(poolConfigured_, t.poolConfigured); swap(graphNodeCount_, t.graphNodeCount);',
               '        swap(poolConfigured_, t.poolConfigured); swap(graphNodeCount_, t.graphNodeCount);\n        swap(prefixCachedNodes_, t.prefixCachedNodes); swap(prefixKey_, t.prefixKey);')
    s = change(s, '    bool graphBuilt_ = false;',
               '    bool graphBuilt_ = false;\n    uint32_t prefixCachedNodes_ = 0;\n    std::array<uint32_t, 5> prefixKey_{};\n    bool prefixEnabled_ = false;\n    std::array<int64_t, 3> prefixStats_{};')
    # Existing invalidation sites are also cache invalidation boundaries. The graph
    # preparation site deliberately invalidates after preserveNodes has been decided.
    s = s.replace('        graphBuilt_ = false;', '        prefixCachedNodes_ = 0;\n        graphBuilt_ = false;')
    s = s.replace('        weightsUploaded_ = true;', '        prefixCachedNodes_ = 0;\n        weightsUploaded_ = true;')
    s = s.replace('        lutUploaded_ = false;', '        prefixCachedNodes_ = 0;\n        lutUploaded_ = false;')
    s = s.replace('        blockReady_ = false;', '        prefixCachedNodes_ = 0;\n        blockReady_ = false;')
    s = change(s, '        prepareGraphInputs(posInt, nodeCount, radiusInt, "runBlock1");', '''        uint32_t wkey, hkey;
        std::memcpy(&wkey, &width, sizeof(wkey)); std::memcpy(&hkey, &height, sizeof(hkey));
        const std::array<uint32_t, 5> key{radiusInt, deltaTus, radius, wkey, hkey};
        uint32_t saved = 0;
        if (prefixEnabled_ && fused && !layerOnline_ && !nodeIn_.deviceLocal && imageInput == nullptr &&
                prefixCachedNodes_ > 0 && prefixCachedNodes_ <= nodeCount && prefixKey_ == key &&
                graphBuilt_ && graphNodeCount_ == prefixCachedNodes_ &&
                std::memcmp(posInt_.mapped, posInt, size_t(prefixCachedNodes_) * 3 * sizeof(int32_t)) == 0 &&
                std::memcmp(nodePos_.mapped, nodePos, size_t(prefixCachedNodes_) * 3 * sizeof(float)) == 0 &&
                std::memcmp(nodeIn_.mapped, nodeIn, size_t(prefixCachedNodes_) * inChannels_ * sizeof(float)) == 0) {
            saved = prefixCachedNodes_;
        }
        const uint32_t requestedSaved = saved;
        saved = prepareGraphInputs(posInt, nodeCount, radiusInt, "runBlock1", saved);
        prefixStats_ = {int64_t(saved), int64_t(nodeCount - saved), int64_t(requestedSaved > saved)};
        const uint32_t dispatchNodes = std::max(1u, nodeCount - saved);''')
    start = s.index('    void runBlock1(const int32_t*')
    stop = s.index('    void copyBlock1ImageUsage', start)
    part = s[start:stop]
    part = change(part, '                                  edgeStride_};', '                                  edgeStride_, saved};')
    part = change(part, 'dispatchBlock1(graphPush, 1u + (nodeCount - 1u) / 64u,',
                  'dispatchBlock1(graphPush, 1u + (dispatchNodes - 1u) / 64u,')
    # Set valid only after the full block has completed and its output has passed checks.
    pos = part.rfind('\n    }')
    part = part[:pos] + '\n        prefixCachedNodes_ = nodeCount; prefixKey_ = key;\n' + part[pos:]
    s = s[:start] + part + s[stop:]
    # The enabled flag is set after selecting the block1 slot, never on another stage.
    s = change(s, '    void setBlock1StaticChannels(bool enabled) {', '''    void setBlock1Prefix(bool enabled) {
        prefixEnabled_ = enabled;
        if (!enabled) prefixCachedNodes_ = 0;
    }
    void copyBlock1PrefixStats(int64_t* out) const {
        std::copy(prefixStats_.begin(), prefixStats_.end(), out);
    }

    void setBlock1StaticChannels(bool enabled) {''')
    start = s.index('    void dispatchBlock1('); stop = s.index('        requireVk(vkResetCommandBuffer', start)
    part = s[start:stop]
    part = part.replace('epiloguePush.epsBits, 1u, epiloguePush.origChannels};',
                        'epiloguePush.epsBits, 1u, epiloguePush.origChannels, graphPush.baseNode};')
    part = part.replace('epiloguePush.epsBits, 2u, epiloguePush.origChannels};',
                        'epiloguePush.epsBits, 2u, epiloguePush.origChannels, graphPush.baseNode};')
    part = part.replace('packedGrid(conv1Push.nodeCount,', 'packedGrid(std::max(1u, conv1Push.nodeCount - graphPush.baseNode),')
    part = part.replace('packedGrid(conv2Push.nodeCount,', 'packedGrid(std::max(1u, conv2Push.nodeCount - graphPush.baseNode),')
    s = s[:start] + part + s[stop:]
    s += '''
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_setBlock1Prefix(JNIEnv* env, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try { if (!g_engine) throw std::runtime_error("prefix before create");
        g_engine->setBlock1Prefix(enabled == JNI_TRUE);
    } catch (const std::exception& e) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what()); }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_block1PrefixStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_engine) return nullptr;
    int64_t values[3]{}; g_engine->copyBlock1PrefixStats(values);
    jlongArray out = env->NewLongArray(3);
    if (out) { jlong converted[3]{values[0],values[1],values[2]}; env->SetLongArrayRegion(out,0,3,converted); }
    return out;
}
'''
    native.write_text(s, encoding='utf-8')
    shaders = dest / 'app/src/main/shaders'
    for shader in shaders.glob('dagr_graph*.comp'):
        t = shader.read_text(encoding='utf-8')
        marker = '} pc;'
        if 'uint edgeStride;' not in t: continue
        t = change(t, marker, '    uint baseNode;\n' + marker)
        t = change(t, 'uint e = gl_GlobalInvocationID.x;', 'uint e = pc.baseNode + gl_GlobalInvocationID.x;')
        shader.write_text(t, encoding='utf-8')
    for shader in shaders.glob('dagr_spline_lut_fused*.comp'):
        t = shader.read_text(encoding='utf-8')
        t = change(t, '} pc;', '    uint baseNode;\n} pc;')
        t = change(t, 'uint dst = (gl_WorkGroupID.y', 'uint dst = pc.baseNode + (gl_WorkGroupID.y')
        shader.write_text(t, encoding='utf-8')
    kotlin = dest / 'app/src/main/java/com/example/handyevent'
    f = kotlin / 'DagrGraphNative.kt'; s = f.read_text(encoding='utf-8')
    idx = s.index('{', s.index('object DagrGraphNative')) + 1
    s = s[:idx] + '\n    external fun setBlock1Prefix(enabled: Boolean)\n    external fun block1PrefixStats(): LongArray\n' + s[idx:]
    f.write_text(s, encoding='utf-8')
    f = kotlin / 'DagrEventPipeline.kt'; s = f.read_text(encoding='utf-8')
    s = change(s, '    private fun runBlock1(', '    var interframePrefixReuse: Boolean = false\n\n    private fun runBlock1(')
    s = change(s, '            val out = if (bridge',
               '            DagrGraphNative.setBlock1Prefix(interframePrefixReuse)\n            val out = if (bridge')
    f.write_text(s, encoding='utf-8')
    (dest / 'interframe-prefix-applied.txt').write_text('Candidate only. Requires device prefix equivalence and timing.\n')
    print('Applied guarded block1 prefix reuse to isolated snapshot')


if __name__ == '__main__': main()
