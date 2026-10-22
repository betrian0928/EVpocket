"""Connect event prefixes and cached RGB to the existing bounded live workers.

Only the isolated experimental APK enables this. Thermal policy and CPU affinity
remain unchanged. Host-arrival pairing remains explicitly approximate.
"""
from pathlib import Path
import argparse
import shutil


def once(s,a,b):
    assert s.count(a)==1,(a[:100],s.count(a))
    return s.replace(a,b,1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination)
    assert (d/'interframe-pool-image-prefix-applied.txt').exists()
    flag=d/'interframe-live-prefix-applied.txt';assert not flag.exists()
    base=d/'app/src/main/java/com/example/handyevent'
    changes={}
    f=base/'DagrLiveInput.kt';s=f.read_text(encoding='utf-8')
    anchor='    private val roiLookup: Boolean = false,\n) {'
    s=once(s,anchor,'    private val roiLookup: Boolean = false,\n    private val prefixPeriodUs: Long = WINDOW_US,\n) {')
    s=once(s,'    private var overflow = false\n    private val pos',
        '    private var overflow = false\n    private var nextPrefixUs = prefixPeriodUs\n    private val pos')
    s=once(s,'        require(capacity > 0 && capacity <= 150_000)',
        '''        require(capacity > 0 && capacity <= 150_000)
        require(prefixPeriodUs in 1L..WINDOW_US && WINDOW_US % prefixPeriodUs == 0L)
        require(!native || prefixPeriodUs == WINDOW_US) { "Interframe builder currently uses the Kotlin path" }''')
    s=once(s,'        start = -1L; count = 0; overflow = false',
        '        start = -1L; count = 0; overflow = false; nextPrefixUs = prefixPeriodUs')
    s=once(s,'private fun emitWindow(begin: Long, nodes: Int, receivedNs: Long, emit: (DagrLiveWindow) -> Unit) {',
        'private fun emitWindow(begin: Long, nodes: Int, receivedNs: Long, emit: (DagrLiveWindow) -> Unit, cutoffUs: Long = WINDOW_US) {')
    s=once(s,'val window = DagrLiveWindow(generation, begin, begin + WINDOW_US,',
        'val window = DagrLiveWindow(generation, begin, begin + cutoffUs,')
    anchor='''            var begin = start
            if (t - begin >= WINDOW_US) {'''
    s=once(s,anchor,'''            var begin = start
            // Close each prefix BEFORE adding its boundary event. Old event coordinates
            // retain the same fixed 1e6 time scale and epoch origin across all outputs.
            while (nextPrefixUs < WINDOW_US && t - begin >= nextPrefixUs) {
                if (!overflow) emitWindow(begin,count,receivedNs,emit,nextPrefixUs)
                nextPrefixUs += prefixPeriodUs
            }
            if (t - begin >= WINDOW_US) {''')
    s=once(s,'                start = begin; count = 0; overflow = false',
        '                start = begin; count = 0; overflow = false; nextPrefixUs = prefixPeriodUs')
    changes[f]=s
    f=base/'DagrLiveSession.kt';s=f.read_text(encoding='utf-8')
    anchor='internal class DagrLiveSession(\n    private val factory: () -> DagrLiveInference,'
    # Append the optional argument at the end, preserving all positional constructor calls.
    s=once(s,'    private val profileCpuTimeNs: () -> Long = { android.os.Debug.threadCpuTimeNanos() },',
        '''    private val profileCpuTimeNs: () -> Long = { android.os.Debug.threadCpuTimeNanos() },
    private val interframePeriodUs: Long = DagrLiveWindowBuilder.WINDOW_US,''')
    s=once(s,'private val builder = DagrLiveWindowBuilder(native = nativeInput, skipOverflowMapping = overflowMappingEnabled,',
        'private val builder = DagrLiveWindowBuilder(prefixPeriodUs = interframePeriodUs, native = nativeInput, skipOverflowMapping = overflowMappingEnabled,')
    s=once(s,'    private val images = ArrayDeque<Image>()',
        '''    private val images = ArrayDeque<Image>()
    private var pairedPrefixEpoch: Pair<Long,Long>? = null
    private var pairedPrefixImage: Image? = null // At most one frozen frame per event epoch.''')
    anchor='''                                    val target = window.receivedNs - 50_000_000L
                                    val image = images.minByOrNull { abs(it.pairingTime - target) }'''
    s=once(s,anchor,'''                                    val durationNs=(window.endUs-window.startUs)*1000L
                                    val target = window.receivedNs - durationNs
                                    val epoch=window.generation to window.startUs
                                    val image = if(interframePeriodUs < DagrLiveWindowBuilder.WINDOW_US) {
                                        if(pairedPrefixEpoch != epoch) {
                                            pairedPrefixEpoch=epoch
                                            // Causal under the declared approximate host mapping:
                                            // never choose a later frame for an earlier prefix.
                                            pairedPrefixImage=images.filter { it.pairingTime<=target }.maxByOrNull { it.pairingTime }
                                        }
                                        pairedPrefixImage
                                    } else images.minByOrNull { abs(it.pairingTime - target) }''')
    s=once(s,'        images.clear(); imageBytes = 0; metadata = null',
        '        images.clear(); imageBytes = 0; metadata = null; pairedPrefixEpoch=null; pairedPrefixImage=null')
    # Include the held frame in the existing memory cap when it has left the deque.
    s=once(s,'            while (images.size > 8 || imageBytes > MAX_IMAGE_BYTES) {',
        '''            fun retainedPrefixBytes(): Long = pairedPrefixImage?.let { held ->
                if(images.any { it === held })0L else held.frame.width.toLong()*held.frame.height*3
            } ?: 0L
            while (images.isNotEmpty() && (images.size > 8 || imageBytes + retainedPrefixBytes() > MAX_IMAGE_BYTES)) {''')
    changes[f]=s
    f=base/'DagrLiveProcessor.kt';s=f.read_text(encoding='utf-8')
    s=once(s,'val imageDoneNs: Long, val qnnPostRunMode: String? = null)',
        'val imageDoneNs: Long, val qnnPostRunMode: String? = null, val rgbCacheHit: Boolean = false)')
    s=once(s,'internal class DagrLiveProcessor(context: Context) : DagrLiveStagedInference {',
        'internal class DagrLiveProcessor(context: Context, private val interframe: Boolean = false) : DagrLiveStagedInference {')
    s=once(s,'    private var sequence = 0L',
        '''    // Each field is confined to its existing worker. RGB results own their arrays,
    // so a subsequent RGB inference cannot mutate an in-flight event stage's maps.
    private var cachedRgbStage: DagrLiveRgbStage? = null
    private var previousEventWork: DagrLiveWork? = null
    private var sequence = 0L''')
    anchor='''        val frame = work.frame
        val input = DagrImagePreprocessor.prepare(frame, work.roi.imageRoi(frame))'''
    s=once(s,anchor,'''        val frame = work.frame
        val cached=cachedRgbStage
        if(interframe && cached != null && cached.work.frame === frame && cached.work.roi==work.roi) {
            return DagrLiveRgbStage(work,cached.input,cached.image,begin,begin,begin,cached.qnnPostRunMode,true)
        }
        val input = DagrImagePreprocessor.prepare(frame, work.roi.imageRoi(frame))''')
    anchor='return DagrLiveRgbStage(work, input, imageOutput, begin, preprocessed, System.nanoTime(), postRunMode)'
    s=once(s,anchor,anchor+'.also { if(interframe)cachedRgbStage=it }')
    anchor='''        val eventOutput = event.run(work.window.positions, work.window.polarity, imageOutput,
            block1StaticChannelsMode = block1StaticChannelsEnabled, layer2ShaderMode = layer2ShaderMode)'''
    s=once(s,anchor,'''        val previous=previousEventWork
        val sameEpoch=interframe && previous != null && previous.window.generation==work.window.generation &&
            previous.window.startUs==work.window.startUs && previous.frame === work.frame && previous.roi==work.roi &&
            previous.window.endUs<work.window.endUs
        previousEventWork=null
        event.interframePrefixReuse=sameEpoch
        event.interframeHostPrefixReuse=interframe
        event.interframePoolImagePrefixReuse=interframe
        val eventOutput = event.run(work.window.positions, work.window.polarity, imageOutput,
            block1StaticChannelsMode = block1StaticChannelsEnabled, layer2ShaderMode = layer2ShaderMode)
        if(interframe)previousEventWork=work''')
    s=once(s,'AlgorithmFrame("dagr_s_50_fused_coarse_roi", work.window.generation,',
        'AlgorithmFrame(if(interframe)"dagr_interframe_fused_coarse_roi" else "dagr_s_50_fused_coarse_roi", work.window.generation,')
    s=once(s,'.put("rgbBackend", rgb.requestedBackend.name)',
        '''.put("rgbBackend", rgb.requestedBackend.name)
            .put("interframe",interframe).put("rgbCacheHit",stage.rgbCacheHit)
            .put("eventPrefixUs",work.window.endUs-work.window.startUs)
            .put("sameEventEpoch",sameEpoch)''')
    s=once(s,'work.window.receivedNs-50_000_000L-it',
        'work.window.receivedNs-(work.window.endUs-work.window.startUs)*1000L-it')
    changes[f]=s
    f=base/'DagrLiveRuntime.kt';s=f.read_text(encoding='utf-8')
    s=once(s,'DagrLiveSession({ DagrLiveProcessor(context.applicationContext) },',
        'DagrLiveSession({ DagrLiveProcessor(context.applicationContext, interframe=true) },')
    s=once(s,'        detailedProfiling = DagrDiagnostics.enabled(context))',
        '        detailedProfiling = DagrDiagnostics.enabled(context), interframePeriodUs=10_000L)')
    changes[f]=s
    for f,s in changes.items():
        shutil.copy2(f,d/'interframe-original'/('before-live-prefix-'+f.name));f.write_text(s,encoding='utf-8')
    flag.write_text('Experimental APK live runtime: 10 ms event prefixes, frozen RGB per epoch, cache reuse, existing bounded workers and thermal policy.\n')
    print('Applied live prefix integration in isolated experimental app')


if __name__=='__main__':main()
