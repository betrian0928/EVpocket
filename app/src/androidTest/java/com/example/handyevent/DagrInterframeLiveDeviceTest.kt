package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import android.os.PowerManager
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.LockSupport
import kotlin.math.roundToInt
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Actual mobile CNN/GNN, paced recorded-input replay. Neither a new accuracy benchmark
 * nor physical USB/camera capture. Preserve every event inside the declared ROI. */
@RunWith(AndroidJUnit4::class)
class DagrInterframeLiveDeviceTest {
    private val context get()=InstrumentationRegistry.getInstrumentation().targetContext
    private fun thermal()=context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun save(r:JSONObject) {
        r.put("runId",InstrumentationRegistry.getArguments().getString("interframeRunId","unspecified"))
        File(context.filesDir,"dagr-interframe-live.json").writeText(r.toString(2))
    }
    private fun awaitTime(t:Long) {
        while(true) {
            val remaining=t-System.nanoTime();if(remaining<=0)return
            LockSupport.parkNanos(minOf(remaining,1_000_000L))
        }
    }

    @Test fun pacedRecordedRgbAndEventsRecordActualPublication() {
        val args=InstrumentationRegistry.getArguments()
        val cycles=args.getString("interframeCycles","12")!!.toInt().also { require(it in 12..1200) }
        val oracleLimit=args.getString("interframeOracleLimit","0")!!.toInt().also { require(it in 0..64) }
        val readyRgbEvents=args.getString("interframeReadyRgbEvents","false").toBoolean()
        val poolAhead=args.getString("interframePoolAhead","0")!!.toInt().also { require(it in 0..2) }
        val validatedTransfer=args.getString("interframeValidatedTransfer","false").toBoolean()
        val incrementalMode=args.getString("interframePrototypeMode","0")!!.toInt().also {require(it in 0..3)}
        require(incrementalMode!=3 || (validatedTransfer && poolAhead==0))
        val deferredWindows=args.getString("interframeDeferredWindows","false").toBoolean()
        val threadAttribution=args.getString("interframeThreadAttribution","false").toBoolean()
        val retainNativeCapacity=args.getString("interframeRetainNativeCapacity","false").toBoolean()
        val splitInputEpochs=args.getString("interframeSplitInputEpochs","false").toBoolean()
        val hostTransferMode=args.getString("interframeHostTransferMode","0")!!.toInt().also {require(it in 0..3)}
        val nativeTailMode=args.getString("interframeNativeTailMode","0")!!.toInt().also {require(it in 0..2)}
        require(!retainNativeCapacity || incrementalMode>=1)
        require(cycles<=12 || oracleLimit>0) { "Long replay must bound retained oracle feature maps" }
        val root=File(context.filesDir,"dagr-rgb")
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val image=g.floats("image")
        val pixels=320*215;assertEquals(pixels*3,image.size)
        val rgb=ByteArray(pixels*3) { i ->
            (image[(2-i%3)*pixels+i/3]*255f).roundToInt().coerceIn(0,255).toByte()
        }
        val times=IntArray(pol.size) { DagrInterframeSession.eventUs(pos[it*3+2]).toInt() }
        val first=times.first();for(i in times.indices)times[i]-=first
        val packed=IntArray(pol.size) { i ->
            val x=(pos[3*i]*320f+1e-3f).toInt();val y=(pos[3*i+1]*215f+1e-3f).toInt()
            (x shl 11) or (y shl 1) or if(pol[i]>0)1 else 0
        }
        val summaries=JSONArray()
        val baseReport=JSONObject().put("scope","paced recorded image and event replay; real CNN/GNN; known injected host clock; not physical camera/USB or detection accuracy")
            .put("thermalPolicy","existing production policy using actual Android thermal status")
            .put("roiLookup",true).put("inputCycles",cycles).put("oracleLimit",oracleLimit)
            .put("readyRgbEvents",readyRgbEvents)
            .put("poolPrepareAheadMode",poolAhead).put("validatedTransfer",validatedTransfer)
            .put("interframePrototypeMode",incrementalMode)
            .put("threadAttribution",threadAttribution)
            .put("retainNativeCapacity",retainNativeCapacity)
            .put("splitInputEpochs",splitInputEpochs)
            .put("hostTransferMode",hostTransferMode)
            .put("nativeTailMode",nativeTailMode)
            .put("deferredWindows",deferredWindows)
            .put("completed",false).put("conditions",summaries)
        save(baseReport)
        // A narrow common ROI provides a declared lower-load condition; no in-ROI event
        // thinning or degree cap. The full ROI retains all source events.
        for(roiWidth in listOf(40,320)) {
            check(thermal()<PowerManager.THERMAL_STATUS_SEVERE) { "Thermal severe; stop and preserve partial evidence" }
            // The mobile adapter admits the physical 1280x720 event geometry. Embed
            // the recorded 320x215 coordinates at its origin, without resampling events.
            val eventSource=EventSourceState(1,true,SensorGeometry(1280,720))
            val rgbSource=RgbSourceState(2,true,RgbTimestampSource.REALTIME)
            val region=AlgorithmBox(0f,0f,roiWidth.toFloat(),215f)
            val roi=DagrLiveRoi(CommonViewRoi(2,1,SensorGeometry(320,215),SensorGeometry(1280,720),region,region),0)
            val output=CopyOnWriteArrayList<Pair<DagrLiveResult,Long>>()
            val rgbOutput=CopyOnWriteArrayList<Pair<RgbDetectionObservation,Long>>()
            val offers=ArrayList<JSONObject>()
            val calls=CopyOnWriteArrayList<JSONObject>()
            val actualCases=CopyOnWriteArrayList<Pair<DagrLiveRgbStage,DagrLiveResult>>()
            var lastOracleEpoch=Long.MIN_VALUE
            val clockOrigin=AtomicLong(0L)
            val eventOriginUs=1_000_000L
            val init=System.nanoTime()
            val processor=DagrLiveProcessor(context,interframe=true,poolPrepareAheadMode=poolAhead,validatedTransfer=validatedTransfer,interframePrototypeMode=incrementalMode,threadAttribution=threadAttribution,retainNativeCapacity=retainNativeCapacity,splitInputEpochs=splitInputEpochs,hostTransferMode=hostTransferMode,nativeTailMode=nativeTailMode)
            // Warm model creation, RGB session and event slots explicitly outside the
            // measured live interval; retain and report the complete initialization cost.
            val warmFrame=OwnedRgbFrame.takeOwnership(rgb.copyOf(),320,215,320,215,0,0,0,init,RgbTimestampSource.REALTIME,2)
            try {
                DagrThermalPolicy.status=thermal()
                val warmImage=processor.prepareRgbFrame(warmFrame,roi)
                val warmWork=DagrLiveWork(DagrLiveWindow(1,0,50_000,pos,pol,init),warmFrame,roi,init,init)
                processor.processEvents(DagrLiveRgbStage(warmWork,warmImage.input,warmImage.image,init,init,System.nanoTime(),
                    warmImage.qnnPostRunMode,true,warmImage.readyNs))
            } catch(t:Throwable) {processor.close();throw t}
            val initializationNs=System.nanoTime()-init
            val wrapper=object:DagrLiveRgbPrefetchInference {
                override fun prepareRgbFrame(frame:OwnedRgbFrame,roi:DagrLiveRoi):DagrLiveRgbFrameStage {
                    DagrThermalPolicy.status=thermal()
                    return processor.prepareRgbFrame(frame,roi)
                }
                override fun prepareRgb(work:DagrLiveWork)=processor.prepareRgb(work)
                override fun processEvents(stage:DagrLiveRgbStage):DagrLiveResult {
                    val before=if(poolAhead>0)DagrGraphNative.poolPrepareAheadStats() else null
                    val start=System.nanoTime();val r=processor.processEvents(stage);val end=System.nanoTime()
                    val ahead=if(poolAhead>0)DagrGraphNative.poolPrepareAheadStats() else null
                    if(ahead!=null)assertArrayEquals("Pool preparation must really execute and be consumed",
                        longArrayOf(1,1,1,0,0),LongArray(5){ahead[it]-before!![it]})
                    val epoch=(stage.work.window.startUs-eventOriginUs)/50_000
                    val stride=if(oracleLimit==0)1 else (cycles+oracleLimit-1)/oracleLimit
                    if(oracleLimit==0 || (actualCases.size<oracleLimit && epoch%stride==0L && epoch!=lastOracleEpoch)) {
                        actualCases.add(stage to r);lastOracleEpoch=epoch
                    }
                    calls.add(JSONObject().put("startNs",start).put("completedNs",end)
                        .put("windowStartUs",stage.work.window.startUs).put("cutoffUs",stage.work.window.endUs)
                        .put("rgbTimestampNs",stage.work.frame.timestampNs).put("rgbReadyNs",stage.rgbReadyNs)
                        .put("nodes",r.eventNodes).put("gpuNs",r.gpuNs).put("thermal",thermal())
                        .put("nativeInputCacheStats",if(incrementalMode>0)JSONArray(DagrImageNative.block1NativeInputCacheStats().toList()) else JSONObject.NULL)
                        .put("poolMaxStats",if(incrementalMode>=2)JSONArray(DagrGraphNative.poolMaxStats().toList()) else JSONObject.NULL)
                        .put("threadAttribution",processor.lastThreadAttribution ?: JSONObject.NULL)
                        .put("nativeTailStats",processor.nativeTailStats)
                        .put("poolAheadStats",ahead?.let { JSONArray(it.toList()) }))
                    return r
                }
                override fun close()=processor.close()
            }
            val session=DagrLiveSession({wrapper},{eventSource},{rgbSource},prefetchRgb=true,interframePeriodUs=10_000,roiLookup=true,readyRgbEvents=readyRgbEvents,deferredWindows=deferredWindows,
                captureHostNs={f,_->f.timestampNs},eventStartHostNs={w->clockOrigin.get()+(w.startUs-eventOriginUs)*1000L},
                cooldownNs={cost->DagrThermalPolicy.restNs(cost,thermal())},
                onEventPublished={r,t->output.add(r to t)},onRgbPublished={r,t->rgbOutput.add(r to t)})
            var condition:JSONObject?=null
            try {
                session.setRoi(roi)
                val base=System.nanoTime()+30_000_000L;clockOrigin.set(base)
                for(cycle in 0 until cycles) {
                    var previous=0
                    for(tick in 0..10) {
                        val dt=tick*5000
                        val scheduled=base+cycle*50_000_000L+dt*1000L
                        awaitTime(scheduled)
                        if(tick==0) {
                            val frame=OwnedRgbFrame.takeOwnership(rgb.copyOf(),320,215,320,215,0,0,0,
                                base+cycle*50_000_000L,RgbTimestampSource.REALTIME,2)
                            assertTrue("RGB admission cycle=$cycle status=${session.snapshot()}",session.offerRgb(frame))
                        }
                        // The next batch includes all remaining events up to its cutoff;
                        // the end-of-cycle tail is sent before advancing the replay epoch.
                        val cutoff=if(tick==10)49999 else dt
                        var n=previous;while(n<times.size && times[n]<=cutoff)n++
                        if(n>previous) {
                            val t=IntArray(n-previous){i->(eventOriginUs+cycle*50_000+times[previous+i]).toInt()}
                            val x=packed.copyOfRange(previous,n)
                            val offered=System.nanoTime()
                            assertTrue(session.offerEvents(x,t,x.size,eventSource))
                            offers.add(JSONObject().put("scheduledNs",scheduled).put("offeredNs",offered)
                                .put("cycle",cycle).put("tick",tick).put("events",x.size))
                            previous=n
                        }
                    }
                    assertEquals("No source events omitted",times.size,previous)
                }
                // Supply an OUT-OF-ROI watermark after the final epoch so its final
                // prefix can close; it contributes no model event and is counted separately.
                awaitTime(base+cycles*50_000_000L)
                assertTrue(session.offerEvents(intArrayOf(400 shl 11),intArrayOf((eventOriginUs+cycles*50000).toInt()),1,eventSource))
                val drainUntil=System.nanoTime()+1_000_000_000L
                while(System.nanoTime()<drainUntil)LockSupport.parkNanos(1_000_000L)
                val rows=JSONArray(output.map { (r,published)->
                    val start=base+(r.event.windowStartTimestampUs-eventOriginUs)*1000L
                    val cutoff=base+(r.event.windowEndTimestampUs-eventOriginUs)*1000L
                    JSONObject().put("windowStartUs",r.event.windowStartTimestampUs).put("cutoffUs",r.event.windowEndTimestampUs)
                        .put("rgbTimestampNs",r.rgb.timestampNs).put("publishedNs",published).put("nodes",r.eventNodes)
                        .put("cutoffLagNs",published-cutoff).put("publishedBeforeEpochEnd",published<start+50_000_000L)
                })
                condition=JSONObject().put("roiWidth",roiWidth).put("initializationNs",initializationNs)
                    .put("inputStartHostNs",base).put("eventOriginUs",eventOriginUs)
                    .put("sourceEventsPerCycle",times.size).put("inputCycles",cycles).put("publishedEvents",rows)
                    .put("rgbPublications",JSONArray(rgbOutput.map { (r,t)->JSONObject().put("rgbTimestampNs",r.timestampNs).put("publishedNs",t) }))
                    .put("eventCalls",JSONArray(calls)).put("offers",JSONArray(offers)).put("stats",JSONObject(session.inputStats().toJson()))
                    .put("deferredSnapshotStats",JSONObject(session.deferredWindowStats()))
                summaries.put(condition);save(baseReport)
                assertTrue("Actual independent RGB must publish",rgbOutput.isNotEmpty())
                assertTrue("Actual event GNN must publish",output.isNotEmpty())
                assertTrue("No future RGB for an event epoch",output.all { (r,_)->r.rgb.timestampNs<=base+(r.event.windowStartTimestampUs-eventOriginUs)*1000L })
            } finally {session.close();assertTrue(session.awaitClosed(30,TimeUnit.SECONDS))}
            // Full-mode oracle runs AFTER the paced session and its worker/engine close.
            // It cannot influence the measured frame/event scheduling or publication times.
            DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
                residentStages=true,reuseHostScratch=true,residentDescriptors=true,batchHeads=true,
                poolImageSampling=true,nativeBlockBridge=true,nativeBlockInput=true,deepPackedEpilogueLanes=128).use { full ->
                for((stage,actual) in actualCases) {
                    val w=stage.work
                    val ref=full.run(w.window.positions,w.window.polarity,stage.image,
                        block1StaticChannelsMode=true,layer2ShaderMode=6)
                    val decoded=DagrHeadPostprocessor.decode(ref.heads.zip(stage.image.heads).map { (a,b)->DagrHeadPostprocessor.fuseAligned(a,b) },
                        320,215,confidenceThreshold=.3f)
                    fun detection(d:DagrDetection,b:AlgorithmBox)=AlgorithmDetection(d.classId,
                        when(d.classId){0->"car";1->"pedestrian";else->error("Unknown DAGr class")},d.score,b)
                    val expectedRgb=decoded.mapNotNull { d -> stage.input.transform.clipToSourceRoi(
                        stage.input.transform.modelToSource(AlgorithmBox(d.x1,d.y1,d.x2,d.y2)))?.let { detection(d,it) } }
                    val expectedEvent=decoded.mapNotNull { d -> w.roi.modelToEvent(AlgorithmBox(d.x1,d.y1,d.x2,d.y2))?.let { detection(d,it) } }
                    assertEquals("RGB boxes for actual prefix ${w.window.startUs}/${w.window.endUs}",expectedRgb,actual.rgb.detections)
                    assertEquals("Event boxes for actual prefix ${w.window.startUs}/${w.window.endUs}",expectedEvent,actual.event.detections)
                }
            }
            assertTrue("Retain actual inputs for full-prefix oracle",actualCases.isNotEmpty())
            condition!!.put("fullPrefixBoxParity",true).put("fullPrefixCases",actualCases.size)
                .put("oracleCoverage",if(oracleLimit==0)"every executed prefix" else "bounded sample by event epoch")
            save(baseReport)
        }
        save(baseReport.put("completed",true))
    }
}
