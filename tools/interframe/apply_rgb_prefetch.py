"""Start CNN on RGB arrival and publish RGB detections without waiting for events."""
from pathlib import Path
import argparse
import shutil


def once(s,a,b):
    assert s.count(a)==1,(a[:100],s.count(a))
    return s.replace(a,b,1)


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination)
    assert (d/'interframe-live-prefix-applied.txt').exists()
    flag=d/'interframe-rgb-prefetch-applied.txt';assert not flag.exists()
    base=d/'app/src/main/java/com/example/handyevent';changes={}
    f=base/'DagrLiveProcessor.kt';s=f.read_text(encoding='utf-8')
    s=once(s,'val rgbCacheHit: Boolean = false)',
        'val rgbCacheHit: Boolean = false, val rgbReadyNs: Long = imageDoneNs)')
    anchor='/** The RGB stage owns the ORT session, the event stage the Vulkan pipeline; both are created'
    s=once(s,anchor,'''/** RGB-only output owns its feature arrays and never fabricates an event timestamp. */
internal class DagrLiveRgbFrameStage(val frame: OwnedRgbFrame, val roi: DagrLiveRoi,
    val input: DagrImageInput, val image: DagrRgbResult, val observation: RgbDetectionObservation,
    val readyNs: Long, val qnnPostRunMode: String? = null)
internal interface DagrLiveRgbPrefetchInference : DagrLiveStagedInference {
    fun prepareRgbFrame(frame: OwnedRgbFrame, roi: DagrLiveRoi): DagrLiveRgbFrameStage
}

'''+anchor)
    s=once(s,'private val interframe: Boolean = false) : DagrLiveStagedInference {',
        'private val interframe: Boolean = false) : DagrLiveRgbPrefetchInference {')
    anchor='    override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {'
    s=once(s,anchor,'''    override fun prepareRgbFrame(frame: OwnedRgbFrame, roi: DagrLiveRoi): DagrLiveRgbFrameStage {
        val begin=System.nanoTime()
        val input=DagrImagePreprocessor.prepare(frame,roi.imageRoi(frame))
        val preprocessed=System.nanoTime()
        val postMode=if(rgb.requestedBackend==DagrRgbBackend.QNN)DagrThermalPolicy.qnnPostRunMode() else null
        val image=rgb.run(input.bgrChw,postRunPerformanceMode=postMode)
        val inferred=System.nanoTime()
        val boxes=DagrHeadPostprocessor.decode(image.heads,320,215,confidenceThreshold=.3f).mapNotNull { d ->
            input.transform.clipToSourceRoi(input.transform.modelToSource(AlgorithmBox(d.x1,d.y1,d.x2,d.y2)))?.let { b ->
                AlgorithmDetection(d.classId,when(d.classId){0->"car";1->"pedestrian";else->error("Unknown DAGr class")},d.score,b)
            }
        }
        val ready=System.nanoTime()
        val observation=RgbDetectionObservation(frame.streamGeneration,frame.timestampNs,frame.timestampSource,
            SensorGeometry(frame.sourceWidth,frame.sourceHeight),boxes,ready-begin,frame.previewTransform)
        Log.i("DagrLive","DAGR_INTERFRAME_RGB_JSON "+JSONObject().put("rgbTimestampNs",frame.timestampNs)
            .put("rgbGeneration",frame.streamGeneration).put("beginNs",begin).put("readyNs",ready)
            .put("preprocessNs",preprocessed-begin).put("rgbWallNs",inferred-preprocessed)
            .put("inferenceNs",image.inferenceNs).put("postprocessNs",ready-inferred)
            .put("rgbBackend",rgb.requestedBackend.name).put("detections",boxes.size))
        return DagrLiveRgbFrameStage(frame,roi,input,image,observation,ready,postMode)
    }

'''+anchor)
    s=once(s,'.put("interframe",interframe).put("rgbCacheHit",stage.rgbCacheHit)',
        '''.put("interframe",interframe).put("rgbCacheHit",stage.rgbCacheHit)
            .put("rgbReadyNs",stage.rgbReadyNs)
            .put("rgbInferenceExecutedNs",if(stage.rgbCacheHit)0L else imageOutput.inferenceNs)''')
    changes[f]=s
    f=base/'DagrLiveSession.kt';s=f.read_text(encoding='utf-8')
    s=once(s,'    private val interframePeriodUs: Long = DagrLiveWindowBuilder.WINDOW_US,',
        '    private val interframePeriodUs: Long = DagrLiveWindowBuilder.WINDOW_US,\n    private val prefetchRgb: Boolean = false,')
    s=once(s,'    val rgbBytesBuffered: Long = 0,',
        '''    val rgbBytesBuffered: Long = 0,
    val rgbFramesComputed: Long = 0, val rgbFramesReplaced: Long = 0, val rgbOnlyPublished: Long = 0,''')
    s=once(s,'        "rgbFramesBuffered" to rgbFramesBuffered, "rgbBytesBuffered" to rgbBytesBuffered,',
        '''        "rgbFramesBuffered" to rgbFramesBuffered, "rgbBytesBuffered" to rgbBytesBuffered,
        "rgbFramesComputed" to rgbFramesComputed, "rgbFramesReplaced" to rgbFramesReplaced,
        "rgbOnlyPublished" to rgbOnlyPublished,''')
    s=once(s,'rgbStagesPrepared, rgbBackpressure, overflowMappingEnabled, images.size, imageBytes)',
        'rgbStagesPrepared, rgbBackpressure, overflowMappingEnabled, images.size, imageBytes,\n        rgbFramesComputed,rgbFramesReplaced,rgbOnlyPublished)')
    anchor='            images.addLast(Image(frame, now, captureHostNs(frame,now))); imageBytes += frame.width.toLong() * frame.height * 3'
    s=once(s,anchor,anchor+'''
            if(prefetchRgb) {
                if(pendingRgbFrame!=null)rgbFramesReplaced++
                val image=images.last()
                pendingRgbFrame=RgbFrameRequest(revision,frame,roi!!,now,image.capture)
                scheduleRgbLocked()
            }''')
    anchor='    private fun scheduleRgbLocked() {'
    fragment=(Path(__file__).parent/'RgbPrefetchMembers.kt.inc').read_text(encoding='utf-8')
    s=once(s,anchor,fragment+'\n'+anchor+'\n        if(prefetchRgb) {scheduleInterframeRgbLocked();return}')
    s=once(s,'        revision++; ring.dropQueued(); pending = null; staged = null; result = null; error = null',
        '        revision++; ring.dropQueued(); pending = null; staged = null; result = null; error = null\n        clearRgbPrefetchLocked()')
    anchor='        val r = result?.takeIf { now - completedNs in 0..DISPLAY_AGE_NS }'
    s=once(s,anchor,anchor+'''
        val rgbFresh=rgbOnlyResult?.takeIf { now-rgbOnlyCompletedNs in 0..DISPLAY_AGE_NS }
        if(r==null && rgbFresh!=null) return@synchronized IndependentCameraView(AlgorithmPhase.RUNNING,
            "DAGr RGB ${rgbFresh.detections.size}框 · 等待事件更新",rgbFresh,null)''')
    s=once(s,'            r.rgb, r.event)',
        '            if(rgbFresh!=null && rgbFresh.timestampNs>r.rgb.timestampNs)rgbFresh else r.rgb, r.event)')
    changes[f]=s
    f=base/'DagrLiveRuntime.kt';s=f.read_text(encoding='utf-8')
    s=once(s,'interframePeriodUs=10_000L)', 'interframePeriodUs=10_000L,prefetchRgb=true)')
    changes[f]=s
    for f,s in changes.items():
        shutil.copy2(f,d/'interframe-original'/('before-rgb-prefetch-'+f.name));f.write_text(s,encoding='utf-8')
    flag.write_text('Independent RGB prefetch/output; bounded 20 Hz RGB and event-prefix jobs on existing workers.\n')
    print('Applied isolated independent RGB arrival scheduling')


if __name__=='__main__':main()
