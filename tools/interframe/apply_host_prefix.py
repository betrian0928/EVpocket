"""Second candidate: retain exact old packed inputs, prepare only appended events."""
from pathlib import Path
import argparse
import shutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    dest=Path(p.parse_args().destination).resolve()
    assert (dest/'interframe-prefix-applied.txt').is_file()
    assert not (dest/'interframe-host-prefix-applied.txt').exists()
    native=dest/'app/src/main/cpp/dagr_engine.cpp'
    s=native.read_text(encoding='utf-8')
    for signature in (
        'Java_com_example_handyevent_DagrGraphNative_setBlock1Prefix(JNIEnv* env, jobject, jboolean enabled) {',
        'Java_com_example_handyevent_DagrGraphNative_block1PrefixStats(JNIEnv* env, jobject) {'):
        if signature+'\n    std::lock_guard<std::mutex>' not in s:
            assert s.count(signature)==1
            s=s.replace(signature,signature+'\n    std::lock_guard<std::mutex> lock(g_mutex);')
    native.write_text(s,encoding='utf-8')
    path=dest/'app/src/main/java/com/example/handyevent/DagrEventPipeline.kt'
    shutil.copy2(path,dest/'interframe-original/DagrEventPipeline-before-host-prefix.kt')
    s=path.read_text(encoding='utf-8')
    anchor='    var interframePrefixReuse: Boolean = false\n'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'''
    var interframeHostPrefixReuse: Boolean = false
    var interframePreparedNodes: Int = 0; private set
    private var prefixHostPos = FloatArray(0)
    private var prefixHostFeature = FloatArray(0)
    private var prefixHostPacked = FloatArray(0)
    private var prefixHostIntegers = IntArray(0)
    private var prefixHostNodes = 0
''')
    start=s.index('        } else {\n            input = phase("block1_pack_alloc")',s.index('private fun runBlock1'))
    end=s.index('\n        return phase("block1",',start)
    original=s[start:end]
    assert original.endswith('\n        }')
    replacement='''        } else {
            input = phase("block1_pack_alloc") { scratchFloats("pack", Math.multiplyExact(n, 19), 150_000 * 19) }
            posInt = scratchPositions(pos.size)
            var saved = 0
            if (interframeHostPrefixReuse && interframePrefixReuse && prefixHostNodes in 1..n &&
                    java.util.Arrays.equals(prefixHostFeature, feature.values)) {
                var equal = true
                for (i in 0 until prefixHostNodes) {
                    if (prefixHostPacked[19*i].toRawBits() != polarity[i].toRawBits() ||
                        (0..2).any { c -> prefixHostPos[3*i+c].toRawBits() != pos[3*i+c].toRawBits() }) {
                        equal = false; break
                    }
                }
                if (equal) saved = prefixHostNodes
            }
            if (saved > 0) {
                if (input !== prefixHostPacked) prefixHostPacked.copyInto(input,0,0,saved*19)
                if (posInt !== prefixHostIntegers) prefixHostIntegers.copyInto(posInt,0,0,saved*3)
            }
            interframePreparedNodes = n-saved
            phase("image_sample0") {
                if (saved == 0) {
                    if (cacheGrid) DagrImageNative.sampleAlignedIntoGridCached(feature.values,feature.channels,
                        feature.height,feature.width,pos,config.height,config.width,input,19,1)
                    else sampleInto(feature,pos,null,0,input,19,1)
                } else if (saved < n) {
                    val newPos=pos.copyOfRange(saved*3,n*3)
                    val packed=FloatArray((n-saved)*19)
                    sampleInto(feature,newPos,null,0,packed,19,1)
                    packed.copyInto(input,saved*19)
                }
            }
            phase("block1_pack") {
                for (i in saved until n) {
                    input[19*i]=polarity[i];input[19*i+17]=pos[3*i];input[19*i+18]=pos[3*i+1]
                    posInt[3*i]=(pos[3*i]*config.width+1e-3f).toInt()
                    posInt[3*i+1]=(pos[3*i+1]*config.height+1e-3f).toInt()
                    posInt[3*i+2]=(pos[3*i+2]*config.timeWindowUs+1e-3f).toInt()
                    require(posInt[3*i] in 0 until config.width && posInt[3*i+1] in 0 until config.height)
                }
            }
            if (interframeHostPrefixReuse) {
                prefixHostPos=pos.copyOf();prefixHostFeature=feature.values.copyOf()
                prefixHostPacked=input;prefixHostIntegers=posInt;prefixHostNodes=n
            } else prefixHostNodes=0
        }'''
    s=s[:start]+replacement+s[end:]
    path.write_text(s,encoding='utf-8')
    (dest/'interframe-host-prefix-applied.txt').write_text('Host prefix packing candidate; full native content guard remains enabled.\n')
    print('Applied isolated host prefix candidate and JNI mutex guards')


if __name__=='__main__':main()
