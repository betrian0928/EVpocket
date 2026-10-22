package com.example.handyevent

import android.os.PowerManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Offline replay with cached REAL RGB maps; no claim of a live or closed-loop deadline. */
@RunWith(AndroidJUnit4::class)
class DagrInterframeDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir,"dagr-rgb")
    private var fastProfile = false
    private var poolPrefixProfile = false
    private var poolAheadProfile = 0
    private var validatedTransferProfile = false
    private var hostScratchProfile = true
    private fun pipeline() = DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),
        reuseBuffers=true,residentStages=true,reuseHostScratch=hostScratchProfile,residentDescriptors=true,
        batchHeads=true,poolImageSampling=fastProfile,nativeBlockBridge=fastProfile,
        nativeBlockInput=fastProfile,deepPackedEpilogueLanes=if(fastProfile)128 else 0).also {
            it.interframePoolImagePrefixReuse=poolPrefixProfile
            it.interframeLayerPruning=InstrumentationRegistry.getArguments().getString("interframeLayerPruning","false").toBoolean()
            it.interframeOnlineRows=InstrumentationRegistry.getArguments().getString("interframeOnlineRows","false").toBoolean()
            it.interframePoolMaxIncremental=InstrumentationRegistry.getArguments().getString("interframePoolMax","false").toBoolean()
            it.interframeNativeInputCache=InstrumentationRegistry.getArguments().getString("interframeNativeInputCache","false").toBoolean()
            it.interframeNativeEquality=InstrumentationRegistry.getArguments().getString("interframeNativeEquality","false").toBoolean()
        }
    private fun run(p:DagrEventPipeline,pos:FloatArray,pol:FloatArray,rgb:DagrRgbResult,
        observer:((DagrEventStageOutput)->Unit)?=null) = p.run(pos,pol,rgb,
        block1StaticChannelsMode=fastProfile,layer2ShaderMode=if(fastProfile)6 else 0,
        poolPrepareAheadMode=poolAheadProfile,vectorizedBlockValidationMode=validatedTransferProfile,
        validatedPoolHandoffMode=validatedTransferProfile,residentPoolEventsMode=validatedTransferProfile,
        nativeEventValidationMode=validatedTransferProfile,observer=observer)
    private fun rgb(): DagrRgbResult {
        val g=DagrGolden("golden_rgb_dsec0",File(root,"golden_rgb_dsec0"))
        val maps=(0..4).map { k -> val s=g.shape("feature_$k")
            DagrFeatureMap(s[1],s[2],s[3],g.floats("feature_$k")) }
        val heads=(0..1).map { k -> val s=g.shape("cls_$k")
            DagrHeadScale(s[2],s[3],if(k==0)22 else 43,2,
                g.floats("cls_$k"),g.floats("reg_$k"),g.floats("obj_$k")) }
        return DagrRgbResult(maps,heads,0,0,0,0)
    }
    private fun hash(values: List<FloatArray>, edges: IntArray? = null): String {
        val h=MessageDigest.getInstance("SHA-256")
        for (v in values) {
            val b=ByteBuffer.allocate(v.size*4).order(ByteOrder.LITTLE_ENDIAN)
            for(x in v)b.putInt(x.toRawBits())
            h.update(b.array())
        }
        if(edges!=null) {
            val b=ByteBuffer.allocate(edges.size*4).order(ByteOrder.LITTLE_ENDIAN)
            for(x in edges)b.putInt(x);h.update(b.array())
        }
        return h.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }
    private fun heads(r:DagrEventResult)=hash(r.heads.flatMap { listOf(it.cls,it.reg,it.obj) })
    private fun stageHash(stage:DagrEventStageOutput): String {
        val edges: IntArray?
        val counts: IntArray?
        if(stage.stage=="block1") {
            edges=IntArray(stage.nodeCount*16*2);counts=IntArray(stage.nodeCount)
            check(DagrGraphNative.copyGraphRaw(stage.nodeCount,edges,counts))
        } else {edges=stage.edges;counts=stage.clusterCounts}
        return "${stage.nodeCount}/${stage.channels}/${stage.edgeCount}/"+
            hash(listOf(stage.values,stage.positions),edges)+"/"+hash(emptyList(),counts)
    }
    private fun thermal()=context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun save(name:String,r:JSONObject) {
        r.put("runId",InstrumentationRegistry.getArguments().getString("interframeRunId","unspecified"))
        File(context.filesDir,name).writeText(r.toString(2));println("DAGR_INTERFRAME_JSON $r")
    }

    @Test fun packedRgbCachePrecisionAndServiceCost() {
        fastProfile=true
        hostScratchProfile=false
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val source=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val sizes=(1..5).map { step -> pol.indices.count { DagrInterframeSession.eventUs(pos[3*it+2])<=origin+step*10_000L } }
        val refs=HashMap<Int,DagrEventResult>()
        val referenceBoxes=HashMap<Int,List<DagrDetection>>()
        val legs=JSONArray()
        val originalBytes=source.features.sumOf { it.values.size.toLong()*4 }
        val useNative=InstrumentationRegistry.getArguments().getString("precisionNative","false").toBoolean()
        if(useNative) for(precision in listOf("fp16","int8")) {
            val kotlin=DagrPackedRgbCache(source,precision).materialize()
            val native=DagrPackedRgbCache(source,precision,true).materialize()
            for((a,b) in kotlin.features.zip(native.features))
                assertEquals("native conversion $precision",hash(listOf(a.values)),hash(listOf(b.values)))
        }
        fun boxes(result:DagrEventResult,image:DagrRgbResult)=DagrHeadPostprocessor.decode(
            result.heads.zip(image.heads).map { (a,b)->DagrHeadPostprocessor.fuseAligned(a,b) },320,215,confidenceThreshold=.3f)
        fun iou(a:DagrDetection,b:DagrDetection):Float {
            val intersection=maxOf(0f,minOf(a.x2,b.x2)-maxOf(a.x1,b.x1))*maxOf(0f,minOf(a.y2,b.y2)-maxOf(a.y1,b.y1))
            val union=(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-intersection
            return if(union>0f)intersection/union else 0f
        }
        pipeline().use { p ->
            p.interframeHostPrefixReuse=true;p.interframePoolImagePrefixReuse=true
            for((leg,precision) in listOf("fp32","fp16","int8","int8","fp16","fp32").withIndex()) {
                val packStart=System.nanoTime()
                val packed=if(precision=="fp32")null else DagrPackedRgbCache(source,precision,useNative)
                val packNs=System.nanoTime()-packStart
                val image=packed?.materialize() ?: source
                p.interframePrefixReuse=false;run(p,pos,pol,image)
                val rows=JSONArray()
                for((j,n) in sizes.withIndex()) {
                    check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                    p.interframePrefixReuse=j>0
                    val begin=System.nanoTime()
                    val materialized=packed?.materialize() ?: source
                    val ready=System.nanoTime()
                    val result=run(p,pos.copyOf(n*3),pol.copyOf(n),materialized)
                    val actual=boxes(result,materialized)
                    val end=System.nanoTime()
                    if(leg==0) { refs[j]=result;referenceBoxes[j]=actual }
                    val ref=refs.getValue(j)
                    var maxDiff=0f;var maxReference=0f
                    for((a,b) in result.heads.zip(ref.heads)) {
                        for((av,bv) in listOf(a.cls to b.cls,a.reg to b.reg,a.obj to b.obj)) {
                            assertEquals(av.size,bv.size)
                            for(i in av.indices) {
                                check(av[i].isFinite())
                                maxDiff=maxOf(maxDiff,kotlin.math.abs(av[i]-bv[i]))
                                maxReference=maxOf(maxReference,kotlin.math.abs(bv[i]))
                            }
                        }
                    }
                    val expected=referenceBoxes.getValue(j)
                    val remaining=actual.toMutableList();var matched=0;var minIou=1f;var maxScoreDiff=0f
                    for(b in expected) {
                        val a=remaining.filter { it.classId==b.classId }.maxByOrNull { iou(it,b) }
                        if(a!=null && iou(a,b)>=.9f && kotlin.math.abs(a.score-b.score)<=.02f) {
                            matched++;minIou=minOf(minIou,iou(a,b));maxScoreDiff=maxOf(maxScoreDiff,kotlin.math.abs(a.score-b.score));remaining.remove(a)
                        }
                    }
                    if(precision=="fp32")assertEquals(heads(ref),heads(result))
                    rows.put(JSONObject().put("nodes",n).put("offsetUs",(j+1)*10_000)
                        .put("materializeNs",ready-begin).put("serviceNs",end-begin).put("eventNs",result.wallNs)
                        .put("gpuNs",result.gpuNs).put("headMaxAbsError",maxDiff)
                        .put("headNormalizedMaxError",maxDiff/maxOf(1f,maxReference))
                        .put("referenceBoxes",expected.size).put("actualBoxes",actual.size).put("matched",matched)
                        .put("minMatchedIou",if(matched>0)minIou else JSONObject.NULL)
                        .put("maxMatchedScoreDiff",maxScoreDiff)
                        .put("detectionSmokeAccepted",matched==expected.size && actual.size==expected.size)
                        .put("thermal",thermal()))
                }
                legs.put(JSONObject().put("leg",leg).put("precision",precision).put("packNs",packNs)
                    .put("nativeConversion",useNative)
                    .put("featurePayloadBytes",packed?.featurePayloadBytes ?: originalBytes).put("samples",rows))
                save("dagr-interframe-precision-cache.json",JSONObject().put("completed",false).put("legs",legs))
            }
        }
        save("dagr-interframe-precision-cache.json",JSONObject().put("completed",true).put("legs",legs)
            .put("originalFeatureBytes",originalBytes)
            .put("scope","One real fixed RGB/event fixture, two legs per precision, five prefixes; cache storage only; GNN remains FP32. Service includes materialization, prefix copies, GNN, fusion/decode; excludes CNN, capture, queueing and display. Payload counts exclude objects, FP32 heads, temporaries, original fixture and oracle retained for testing. INT8 calibrated on this same image: smoke evidence only, not held-out accuracy."))
    }
    /** Observed reference changes are a locality diagnostic, not measured sparse execution. */
    @Test fun finePrefixesMeasureLocalityAndFreshDetections() {
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        data class Snapshot(val x:FloatArray,val pos:FloatArray,val keys:IntArray,val channels:Int)
        val rows=JSONArray();val propagation=JSONArray();val checks=JSONArray()
        val result=JSONObject().put("schemaVersion",1).put("complete",false)
            .put("eventOriginUs",origin).put("inputNodes",pol.size)
            .put("inputSha256",hash(listOf(pos,pol))).put("rows",rows)
            .put("propagation",propagation).put("candidateChecks",checks)
            .put("scope","One real golden window, fixed cached RGB. Full reference state differences; no labels for new-target onset. Observer timings are not production latency. Single-event probes are independent of 1 ms sweep.")
        fun boxes(ds:List<DagrDetection>):JSONArray = JSONArray().also { a ->
            ds.forEach { d -> a.put(JSONObject().put("classId",d.classId).put("score",d.score.toDouble())
                .put("xyxy",JSONArray(listOf(d.x1,d.y1,d.x2,d.y2))).put("anchor",d.anchorIndex)) }
        }
        fun detections(r:DagrEventResult)=DagrHeadPostprocessor.decode(
            r.heads.zip(rgb.heads).map { (a,b)->DagrHeadPostprocessor.fuseAligned(a,b) },320,215,confidenceThreshold=.3f)
        result.put("rgbOnlyDetections",boxes(DagrHeadPostprocessor.decode(rgb.heads,320,215,confidenceThreshold=.3f)))
        val sizes=(0..50).map { ms -> pol.indices.count { DagrInterframeSession.eventUs(pos[3*it+2])<=origin+ms*1000L } }
        val base=sizes[40]
        val sequences=listOf("1ms" to sizes,"singleEvent" to listOf(base,base+1,base+2,base+3,base+4),
            "smallBatch" to listOf(base,base+8,base+64,base+256))
        val expected=HashMap<Int,String>();val expectedStages=HashMap<String,String>()
        try {
            fastProfile=false
            pipeline().use { p ->
                run(p,pos,pol,rgb) // allocate; no state from future is reused by the reference
                for((sequence,ns) in sequences) {
                    val previous=HashMap<String,Snapshot>();var oldN=0
                    for((step,n) in ns.withIndex()) {
                        require(n in 0..pol.size)
                        val poolKeys=HashMap<Int,IntArray>()
                        val r=run(p,pos.copyOf(n*3),pol.copyOf(n),rgb,observer={ s ->
                            expectedStages["$n/${s.stage}"]=stageHash(s)
                            val keys=when {
                                s.stage=="block1" -> IntArray(s.nodeCount){it}
                                s.stage.startsWith("pool") -> s.stage.removePrefix("pool").toInt().let { k ->
                                    DagrGraphNative.poolVoxelKeys(s.clusterCounts!!.sum(),s.nodeCount).also { poolKeys[k]=it }
                                }
                                s.stage.startsWith("layer") -> poolKeys.getValue(s.stage.removePrefix("layer").toInt()-1)
                                else -> poolKeys.getValue(if(s.stage.last()=='1')3 else 4)
                            }
                            assertEquals(s.nodeCount,keys.size)
                            assertEquals(keys.size,keys.toSet().size)
                            val old=previous[s.stage]
                            if(old!=null)assertEquals(old.channels,s.channels)
                            val oldByKey=old?.keys?.withIndex()?.associate { it.value to it.index } ?: emptyMap()
                            var matched=0;var sameValues=0;var sameXy=0;var sameBoth=0;var changedValues=0L
                            for(i in keys.indices) {
                                val before=oldByKey[keys[i]]
                                if(before==null) { changedValues+=s.channels;continue }
                                matched++;var xSame=true
                                for(c in 0 until s.channels) if(old!!.x[before*s.channels+c].toRawBits()!=s.values[i*s.channels+c].toRawBits()) {
                                    xSame=false;changedValues++
                                }
                                val xySame=(0..1).all { c -> old!!.pos[before*3+c].toRawBits()==s.positions[i*3+c].toRawBits() }
                                if(xSame)sameValues++;if(xySame)sameXy++;if(xSame&&xySame)sameBoth++
                            }
                            propagation.put(JSONObject().put("sequence",sequence).put("step",step).put("inputNodes",n)
                                .put("appendedEvents",n-oldN).put("stage",s.stage).put("nodes",s.nodeCount)
                                .put("channels",s.channels).put("matchedStableKeys",matched)
                                .put("newKeys",s.nodeCount-matched).put("removedKeys",(old?.keys?.size?:0)-matched)
                                .put("unchangedValueRows",sameValues).put("unchangedXyRows",sameXy)
                                .put("unchangedValueAndXyRows",sameBoth).put("changedFeatureElements",changedValues)
                                .put("featureElements",s.values.size))
                            previous[s.stage]=Snapshot(s.values.copyOf(),s.positions.copyOf(),keys.copyOf(),s.channels)
                        })
                        val digest=heads(r)
                        expected[n]?.let { assertEquals("Reference repeat n=$n",it,digest) };expected[n]=digest
                        rows.put(JSONObject().put("sequence",sequence).put("step",step).put("nodes",n)
                            .put("offsetUs",if(sequence=="1ms")step*1000L else DagrInterframeSession.eventUs(pos[n*3-1])-origin)
                            .put("detections",boxes(detections(r))).put("headSha256",digest)
                            .put("observedWallNs",r.wallNs).put("observerNs",r.observerNs).put("thermal",thermal()))
                        oldN=n
                    }
                }
            }
            fastProfile=true;poolPrefixProfile=true
            var prunedTotal=0;var savedOnlineRows=0L;var savedPoolMax=0L;var savedNativeInput=0L
            val rowDispatches=JSONArray();result.put("onlineRowDispatches",rowDispatches)
            for(mode in 0..5) pipeline().use { p ->
                val prune=mode==1 || mode==5
                p.interframeHostPrefixReuse=true
                p.interframeLayerPruning=prune
                p.interframeOnlineRows=mode==2
                p.interframePoolMaxIncremental=mode==3
                p.interframeNativeInputCache=mode==4
                p.interframeNativeEquality=mode==5
                run(p,pos,pol,rgb)
                for((sequence,ns) in sequences) for((step,n) in ns.withIndex()) {
                    p.interframePrefixReuse=step>0
                    val r=run(p,pos.copyOf(n*3),pol.copyOf(n),rgb,observer={ s ->
                        assertEquals("Fine candidate $sequence n=$n ${s.stage} prune=$prune",
                            expectedStages.getValue("$n/${s.stage}"),stageHash(s))
                        if(mode==2 && s.stage.startsWith("layer")) {
                            val rs=DagrGraphNative.onlineRowStats()
                            assertEquals(s.nodeCount.toLong(),rs[0])
                            assertEquals(rs[1],rs[3]);assertEquals(rs[2],rs[4])
                            savedOnlineRows+=rs[0]*2-rs[3]-rs[4]
                            rowDispatches.put(JSONObject().put("sequence",sequence).put("step",step)
                                .put("stage",s.stage).put("inputNodes",n).put("stats",JSONArray(rs.toList())))
                        }
                    })
                    assertEquals("Current partial candidate $sequence n=$n",expected.getValue(n),heads(r))
                    prunedTotal+=p.interframePrunedLayers
                    val pm=if(mode==3 && n>0)DagrGraphNative.poolMaxStats() else longArrayOf(0,0,0,0,0)
                    val nc=if(mode==4 && n>0)DagrImageNative.block1NativeInputCacheStats() else LongArray(7)
                    if(mode==4 && n>0) {
                        assertEquals(n.toLong(),nc[0]);assertEquals(n.toLong(),nc[1]+nc[2]);savedNativeInput+=nc[1]
                    }
                    if(mode==3 && n>0) {
                        assertEquals(1L,pm[0]);assertEquals(n.toLong(),pm[1]+pm[2]);savedPoolMax+=pm[1]
                    }
                    val stats=if(n>0)DagrGraphNative.block1PrefixStats() else longArrayOf(0,0,0)
                    checks.put(JSONObject().put("sequence",sequence).put("step",step).put("nodes",n)
                        .put("savedBlock1Nodes",stats[0]).put("computedBlock1Nodes",stats[1]).put("headExact",true)
                        .put("layerPruning",prune).put("onlineRows",mode==2).put("prunedLayers",p.interframePrunedLayers)
                        .put("prunedRows",p.interframePrunedRows).put("poolMax",mode==3).put("poolMaxStats",JSONArray(pm.toList()))
                        .put("nativeInputCache",mode==4).put("nativeInputCacheStats",JSONArray(nc.toList()))
                        .put("nativeEquality",mode==5).put("nativeEqualityCalls",p.interframeNativeEqualityCalls))
                }
            }
            assertTrue("Pruning candidate must actually skip deep GPU layers",prunedTotal>0)
            assertTrue("Row candidate must actually omit GPU workgroups",savedOnlineRows>0)
            assertTrue("Pool MAX candidate must omit old feature reductions",savedPoolMax>0)
            assertTrue("Native input candidate must reuse checked old inputs",savedNativeInput>0)
            result.put("complete",true)
        } finally { save("dagr-interframe-fine-prefix.json",result) }
    }
    /** Same prefix inputs, balanced rotating order; no stage observer. */
    @Test fun incrementalModesMeasureWholeServiceCost() {
        fastProfile=true;poolPrefixProfile=true;hostScratchProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val msSizes=(0..50).map { ms -> pol.indices.count { DagrInterframeSession.eventUs(pos[3*it+2])<=origin+ms*1000L } }
        val sequences=listOf("singleEvent" to (0..32).map { msSizes[40]+it }, "1ms" to msSizes)
        val legs=JSONArray();val expected=HashMap<String,String>()
        val orders=listOf(listOf(6,7),listOf(7,6),listOf(7,6),listOf(6,7))
        val result=JSONObject().put("schemaVersion",4).put("completed",false).put("legs",legs)
            .put("orders",JSONArray(orders.map { JSONArray(it) }))
            .put("scope","One real window, cached RGB, no observers. Mode6 native input cache plus whole-layer pruning and suffix MAX; mode7 identical with native raw-bit equality for pruning. Four balanced rounds. Offline service cost, no arrival pacing, CNN, USB or display. Single-event sequence starts from a prepared 40ms prefix; initialization recorded separately. Native row dispatch excluded.")
        try {
            for((sequence,ns) in sequences) pipeline().use { p ->
                p.interframeHostPrefixReuse=true
                p.interframeLayerPruning=false;p.interframeOnlineRows=false;p.interframePoolMaxIncremental=false;p.interframeNativeInputCache=false
                p.interframeNativeEquality=false
                repeat(6) { p.interframePrefixReuse=false;run(p,pos,pol,rgb) }
                for((round,order) in orders.withIndex()) for(mode in order) {
                    check(thermal()<PowerManager.THERMAL_STATUS_SEVERE) { "Severe thermal; preserve partial results" }
                    p.interframeLayerPruning=true;p.interframeOnlineRows=false
                    p.interframePoolMaxIncremental=true
                    p.interframeNativeInputCache=mode>=5
                    p.interframeNativeEquality=mode==7
                    p.interframePrefixReuse=false
                    val initStart=System.nanoTime()
                    val initResult=run(p,pos.copyOf(ns[0]*3),pol.copyOf(ns[0]),rgb)
                    val initialNs=System.nanoTime()-initStart
                    val initialKey="$sequence/0"
                    val initialHash=heads(initResult)
                    expected[initialKey]?.let { assertEquals(initialKey,it,initialHash) };expected[initialKey]=initialHash
                    val samples=JSONArray();val outputs=ArrayList<DagrEventResult>()
                    val leg=JSONObject().put("sequence",sequence).put("round",round).put("mode",mode)
                        .put("initialNodes",ns[0]).put("initialNs",initialNs).put("samples",samples)
                    legs.put(leg)
                    for(step in 1 until ns.size) {
                        val n=ns[step];p.interframePrefixReuse=true
                        val start=System.nanoTime()
                        val event=run(p,pos.copyOf(n*3),pol.copyOf(n),rgb)
                        val boxes=DagrHeadPostprocessor.decode(event.heads.zip(rgb.heads).map { (a,b)->
                            DagrHeadPostprocessor.fuseAligned(a,b) },320,215,confidenceThreshold=.3f)
                        val end=System.nanoTime()
                        outputs.add(event)
                        samples.put(JSONObject().put("step",step).put("nodes",n).put("newEvents",n-ns[step-1])
                            .put("serviceNs",end-start).put("eventNs",event.wallNs).put("gpuNs",event.gpuNs)
                            .put("prunedLayers",p.interframePrunedLayers).put("detections",boxes.size)
                            .put("lastLayerRowStats",if(mode==2)JSONArray(DagrGraphNative.onlineRowStats().toList()) else JSONObject.NULL)
                            .put("poolMaxStats",JSONArray(DagrGraphNative.poolMaxStats().toList()))
                            .put("nativeEqualityCalls",p.interframeNativeEqualityCalls)
                            .put("nativeInputCacheStats",if(mode>=5)JSONArray(DagrImageNative.block1NativeInputCacheStats().toList()) else JSONObject.NULL)
                            .put("thermal",thermal()).put("stages",JSONArray(event.timings.map { t->JSONObject()
                                .put("name",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs) })))
                    }
                    for((i,o) in outputs.withIndex()) {
                        val key="$sequence/${i+1}";val digest=heads(o)
                        expected[key]?.let { assertEquals("Cost result $key mode=$mode",it,digest) };expected[key]=digest
                    }
                    leg.put("headsExact",true)
                }
            }
            result.put("completed",true)
        } finally { save("dagr-interframe-incremental-cost.json",result) }
    }
    @Test fun nativeEqualityPreservesRawFloatBits() {
        val cases=ArrayList<Pair<FloatArray,FloatArray>>()
        val special=intArrayOf(0,Int.MIN_VALUE,1,-1,0x7f800000,0xff800000.toInt(),0x7fc00001,0x7fc00002,0x7f800001)
        for(a in special)for(b in special)cases.add(floatArrayOf(Float.fromBits(a)) to floatArrayOf(Float.fromBits(b)))
        cases.add(FloatArray(0) to FloatArray(0));cases.add(FloatArray(0) to floatArrayOf(0f))
        val random=java.util.Random(991)
        val large=FloatArray(300_000){Float.fromBits(random.nextInt())}
        cases.add(large to large);cases.add(large to large.copyOf())
        cases.add(large to large.copyOf().also {it[it.lastIndex]=Float.fromBits(it.last().toRawBits() xor 1)})
        for((a,b) in cases) {
            val expected=a.size==b.size && a.indices.all {a[it].toRawBits()==b[it].toRawBits()}
            assertEquals(expected,DagrImageNative.rawFloatArraysEqual(a,b))
        }
        save("dagr-native-equality.json",JSONObject().put("completed",true).put("cases",cases.size).put("rawBitsExact",true))
    }

    /** Native cache must prove equality itself and invalidate partially written output. */
    @Test fun nativeInputCacheRejectsMutationsAndRecovers() {
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val feature=rgb().features[0].values
        fun buffer(bytes:Int)=ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
        var packed=buffer(2000*19*4);var integers=buffer(2000*3*4)
        val fullPacked=buffer(2000*19*4);val fullIntegers=buffer(2000*3*4)
        val rows=JSONArray()
        fun checkCase(name:String,n:Int,saved:Int,f:FloatArray=feature,p:FloatArray=pos.copyOf(n*3),v:FloatArray=pol.copyOf(n),reuse:Boolean=true) {
            DagrImageNative.prepareBlock1Direct(f,p,v,fullPacked,fullIntegers,false,false,false)
            val actual=DagrImageNative.prepareBlock1CachedDirectNative(f,p,v,packed,integers,reuse)
            assertEquals("$name saved",saved,actual)
            for(i in 0 until n*19)assertEquals("$name packed $i",fullPacked.getInt(4*i),packed.getInt(4*i))
            for(i in 0 until n*3)assertEquals("$name integer $i",fullIntegers.getInt(4*i),integers.getInt(4*i))
            val stats=DagrImageNative.block1NativeInputCacheStats()
            assertEquals(n.toLong(),stats[0]);assertEquals(saved.toLong(),stats[1]);assertEquals((n-saved).toLong(),stats[2])
            rows.put(JSONObject().put("case",name).put("stats",JSONArray(stats.toList())).put("bitsExact",true))
        }
        fun reject(name:String,f:FloatArray=feature,p:FloatArray=pos.copyOf(1300*3),v:FloatArray=pol.copyOf(1300)) {
            var rejected=false
            try {DagrImageNative.prepareBlock1CachedDirectNative(f,p,v,packed,integers,true)}
            catch(t:IllegalArgumentException) {rejected=true}
            assertTrue("$name must reject",rejected)
            rows.put(JSONObject().put("case",name).put("rejected",true))
            checkCase("recover_$name",1300,0)
        }
        DagrImageNative.clearBlock1NativeInputCache()
        try {
            checkCase("first",600,0)
            checkCase("unchanged",600,600)
            assertEquals("No repeated transpose",0L,DagrImageNative.block1NativeInputCacheStats()[5])
            checkCase("append",1300,600)
            checkCase("old_polarity",1300,0,v=pol.copyOf(1300).also {it[0]=-it[0]})
            checkCase("restore_polarity",1300,0)
            checkCase("old_position",1300,0,p=pos.copyOf(3900).also {it[0]=.125f})
            checkCase("restore_position",1300,0)
            reject("nan_feature",f=feature.copyOf().also {it[0]=Float.NaN})
            reject("nan_position",p=pos.copyOf(3900).also {it[0]=Float.NaN})
            reject("invalid_polarity",v=pol.copyOf(1300).also {it[0]=0f})
            reject("rounded_position",p=pos.copyOf(3900).also {it[3*1299]=.9999999f})
            reject("shape_mismatch",p=pos.copyOf(3899))
            packed=buffer(2000*19*4);integers=buffer(2000*3*4)
            checkCase("buffer_replacement",1300,0)
            checkCase("explicit_reset",1300,0,reuse=false)
            checkCase("shrink",300,0)
            checkCase("regrow",1300,300)
            DagrImageNative.clearBlock1NativeInputCache()
            checkCase("clear_and_recover",1300,0)
            // Allocation reuse must not survive as an input-equality witness.
            for(epoch in 0 until 4) {
                val before=DagrImageNative.block1NativeInputCacheCapacity()
                assertTrue(before.take(4).all {it>0L})
                DagrImageNative.invalidateBlock1NativeInputCacheRetainingCapacity()
                val after=DagrImageNative.block1NativeInputCacheCapacity()
                assertEquals(before.take(4),after.take(4))
                assertEquals(listOf(0L,0L,0L),after.drop(4)) // valid, nodes, JNI owners
                assertTrue(DagrImageNative.block1NativeInputCacheStats().all {it==0L})
                rows.put(JSONObject().put("case","retain_epoch_$epoch")
                    .put("before",JSONArray(before.toList())).put("after",JSONArray(after.toList())))
                val n=if(epoch%2==0)2000 else 100
                val changedFeature=feature.copyOf().also {it[0]+=epoch+1f}
                checkCase("retained_new_epoch_$epoch",n,0,f=changedFeature)
                assertEquals(1L,DagrImageNative.block1NativeInputCacheStats()[5])
                checkCase("retained_same_epoch_$epoch",n,n,f=changedFeature)
            }
            DagrImageNative.invalidateBlock1NativeInputCacheRetainingCapacity()
            reject("retained_nan_feature",f=feature.copyOf().also {it[0]=Float.NaN})
            DagrImageNative.clearBlock1NativeInputCache()
            assertTrue("Close releases retained capacity and owners",
                DagrImageNative.block1NativeInputCacheCapacity().all {it==0L})
        } finally {DagrImageNative.clearBlock1NativeInputCache()}
        save("dagr-native-input-cache-contract.json",JSONObject().put("completed",true).put("rows",rows))
    }
    /** Real event coordinates and timestamps, all prefixes checked before any GNN. */
    @Test fun deferredWindowReplayPreservesAllPrefixInputs() {
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity")
        val first=DagrInterframeSession.eventUs(pos[2])
        val times=IntArray(pol.size){(DagrInterframeSession.eventUs(pos[3*it+2])-first).toInt()}
        val packed=IntArray(pol.size) {i->
            val x=(pos[3*i]*320f+1e-3f).toInt();val y=(pos[3*i+1]*215f+1e-3f).toInt()
            (x shl 11) or (y shl 1) or if(pol[i]>0)1 else 0
        }
        val conditions=JSONArray()
        for(width in listOf(40,320)) {
            val box=AlgorithmBox(0f,0f,width.toFloat(),215f)
            val roi=DagrLiveRoi(CommonViewRoi(2,1,SensorGeometry(320,215),SensorGeometry(1280,720),box,box),0)
            val reference=DagrLiveWindowBuilder(prefixPeriodUs=10_000,roiLookup=true).also{it.reset(1)}
            val candidate=DagrLiveWindowBuilder(prefixPeriodUs=10_000,roiLookup=true,deferredWindows=true).also{it.reset(1)}
            val a=ArrayList<DagrLiveWindow>();val b=ArrayList<DagrLiveWindow>()
            for(epoch in 0..2) {
                val t=IntArray(times.size){1_000_000+epoch*50_000+times[it]}
                reference.offer(packed,t,t.size,roi,100,a::add);candidate.offer(packed,t,t.size,roi,100,b::add)
            }
            reference.offer(intArrayOf(400 shl 11),intArrayOf(1_150_000),1,roi,100,a::add)
            candidate.offer(intArrayOf(400 shl 11),intArrayOf(1_150_000),1,roi,100,b::add)
            assertEquals(15,a.size);assertEquals(a.size,b.size)
            assertEquals(0L,candidate.deferredStats().getValue("materializedWindows"))
            val checks=JSONArray()
            for(i in a.indices) {
                assertEquals(a[i].generation,b[i].generation);assertEquals(a[i].startUs,b[i].startUs);assertEquals(a[i].endUs,b[i].endUs)
                assertEquals(hash(listOf(a[i].positions,a[i].polarity)),hash(listOf(b[i].positions,b[i].polarity)))
                checks.put(JSONObject().put("startUs",b[i].startUs).put("cutoffUs",b[i].endUs)
                    .put("nodes",b[i].polarity.size).put("inputSha256",hash(listOf(b[i].positions,b[i].polarity))))
            }
            assertEquals(reference.stats().copy(offerNs=0,copyNs=0,emitNs=0),candidate.stats().copy(offerNs=0,copyNs=0,emitNs=0))
            conditions.put(JSONObject().put("roiWidth",width).put("checks",checks).put("deferredSnapshotStats",JSONObject(candidate.deferredStats())))
        }
        save("dagr-deferred-window-inputs.json",JSONObject().put("completed",true).put("conditions",conditions))
    }

    /** Instrumented CPU/wall attribution, not an unobserved throughput benchmark. */
    @Test fun firstPrefixAndAppendAttributeCurrentThreadWork() {
        fastProfile=true;poolPrefixProfile=true;hostScratchProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val firstSizes=listOf(1,2,5,10,20,40,50).map {ms->
            ms to pol.indices.count{DagrInterframeSession.eventUs(pos[3*it+2])<=origin+ms*1000L}
        }
        val base=firstSizes.first {it.first==40}.second
        val appendSizes=(0..8).map {base+it}
        val expected=HashMap<Int,String>()
        var transfer=false;var vectorGuard=false
        fun infer(p:DagrEventPipeline,n:Int,profile:Boolean)=p.run(pos.copyOf(n*3),pol.copyOf(n),rgb,
            block1StaticChannelsMode=true,layer2ShaderMode=6,detailedProfilingMode=profile,
            vectorizedBlockValidationMode=transfer,validatedPoolHandoffMode=transfer,
            residentPoolEventsMode=transfer,nativeEventValidationMode=transfer,
            poolArithmeticVectorizedMode=vectorGuard)
        pipeline().use {p->
            run(p,pos,pol,rgb)
            for(n in (firstSizes.map{it.second}+appendSizes).distinct())expected[n]=heads(infer(p,n,false))
        }
        val rows=JSONArray();val report=JSONObject().put("completed",false).put("rows",rows)
            .put("contextOrder",JSONArray(listOf("tid","cpu","nice","allowedCpuMask","threadCpuNs","monotonicNs")))
            .put("scope","Instrumented thread attribution with stage clocks and native pool diagnostics. Cached RGB, no CNN, USB, display or arrival pacing. First prefix resets event state but retains warmed model buffers. No physical target onset labels. Endpoint CPUs cannot show all migrations within a stage.")
        try {
            for(mode in 0..3) pipeline().use {p->
                transfer=mode>=2;vectorGuard=mode>=3
                p.interframeHostPrefixReuse=true
                p.interframeNativeInputCache=mode>=1;p.interframeLayerPruning=mode>=1
                p.interframePoolMaxIncremental=mode>=1;p.interframeNativeEquality=mode>=1
                repeat(4) {p.interframePrefixReuse=false;infer(p,pol.size,false)}
                p.interframeThreadDiagnostics=true
                fun measure(kind:String,round:Int,step:Int,n:Int,reuse:Boolean) {
                    check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                    p.interframePrefixReuse=reuse
                    val before=DagrImageNative.currentThreadExecution()
                    val event=infer(p,n,true)
                    val boxes=DagrHeadPostprocessor.decode(event.heads.zip(rgb.heads).map{(a,b)->DagrHeadPostprocessor.fuseAligned(a,b)},320,215,confidenceThreshold=.3f)
                    val after=DagrImageNative.currentThreadExecution()
                    assertEquals(before[0],after[0]);assertTrue(after[4]>=before[4]);assertTrue(after[5]>=before[5])
                    assertEquals(expected.getValue(n),heads(event))
                    val traces=p.interframeThreadPhases.map {t->
                        assertEquals(before[0],t.before[0]);assertEquals(before[0],t.after[0])
                        JSONObject().put("stage",t.stage).put("before",JSONArray(t.before.toList())).put("after",JSONArray(t.after.toList()))
                    }
                    rows.put(JSONObject().put("mode",mode).put("kind",kind).put("round",round).put("step",step).put("nodes",n)
                        .put("before",JSONArray(before.toList())).put("after",JSONArray(after.toList())).put("thermal",thermal())
                        .put("headsExact",true).put("detections",boxes.size).put("gpuNs",event.gpuNs)
                        .put("stages",JSONArray(event.timings.map {t->JSONObject().put("stage",t.stage).put("wallNs",t.wallNs)
                            .put("threadCpuNs",t.threadCpuNs).put("engineWallNs",t.engineWallNs).put("prepareNs",t.prepareNs)
                            .put("dispatchWallNs",t.dispatchWallNs).put("gpuNs",t.gpuNs).put("readbackNs",t.readbackNs)
                            .put("poolProfile",t.poolProfile?.let{JSONArray(it.toList())})}))
                        .put("threadPhases",JSONArray(traces)))
                }
                repeat(3) {round->
                    for((ms,n) in if(round%2==0)firstSizes else firstSizes.reversed())measure("firstPrefix",round,ms,n,false)
                    for((step,n) in appendSizes.withIndex())measure("singleEvent",round,step,n,step>0)
                }
            }
            report.put("completed",true)
        } finally {save("dagr-thread-execution.json",report)}
    }
    @Test fun validatedIncrementalCombinationMeasuresServiceCost() {
        fastProfile=true;poolPrefixProfile=true;hostScratchProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val nsMs=(0..50).map {ms->pol.indices.count{DagrInterframeSession.eventUs(pos[3*it+2])<=origin+ms*1000L}}
        val sequences=listOf("singleEvent" to (0..32).map{nsMs[40]+it},"1ms" to nsMs,
            "firstPrefix1ms" to List(17){nsMs[1]})
        val orders=listOf(listOf(7,8),listOf(8,7),listOf(8,7),listOf(7,8))
        val expected=HashMap<Int,String>()
        fun infer(p:DagrEventPipeline,n:Int,transfer:Boolean)=p.run(pos.copyOf(n*3),pol.copyOf(n),rgb,
            block1StaticChannelsMode=true,layer2ShaderMode=6,
            vectorizedBlockValidationMode=transfer,validatedPoolHandoffMode=transfer,
            residentPoolEventsMode=transfer,nativeEventValidationMode=transfer,poolArithmeticVectorizedMode=transfer)
        pipeline().use {p->
            repeat(4){run(p,pos,pol,rgb)}
            for(n in sequences.flatMap{it.second}.distinct())expected[n]=heads(infer(p,n,false))
        }
        val legs=JSONArray();val report=JSONObject().put("completed",false).put("legs",legs)
            .put("orders",JSONArray(orders.map{JSONArray(it)}))
            .put("scope","Cached real RGB; no CNN, USB, arrival pacing or physical onset labels. No observers or extra thread/pool diagnostics. Both modes use native input cache, MAX suffix, whole-layer pruning and native equality. Mode8 additionally uses existing vectorized block validation, checked resident handoff, resident pool events, native event validation and vectorized arithmetic guard. firstPrefix1ms resets prefix state every call while model capacity is warm. All heads checked against non-incremental reference outside measured calls.")
        try {
            for((sequence,ns) in sequences) pipeline().use {p->
                p.interframeHostPrefixReuse=true;p.interframeNativeInputCache=true
                p.interframeLayerPruning=true;p.interframePoolMaxIncremental=true;p.interframeNativeEquality=true
                for((round,order) in orders.withIndex()) for(mode in order) {
                    repeat(2){p.interframePrefixReuse=false;infer(p,pol.size,mode==8)}
                    p.interframePrefixReuse=false
                    val initStart=System.nanoTime();val init=infer(p,ns[0],mode==8);val initNs=System.nanoTime()-initStart
                    assertEquals(expected.getValue(ns[0]),heads(init))
                    val samples=JSONArray();val outputs=ArrayList<Pair<Int,DagrEventResult>>()
                    val leg=JSONObject().put("sequence",sequence).put("round",round).put("mode",mode)
                        .put("initialNs",initNs).put("samples",samples)
                    legs.put(leg)
                    for(step in 1 until ns.size) {
                        check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                        p.interframePrefixReuse=sequence!="firstPrefix1ms"
                        val n=ns[step];val start=System.nanoTime();val event=infer(p,n,mode==8)
                        val boxes=DagrHeadPostprocessor.decode(event.heads.zip(rgb.heads).map{(a,b)->DagrHeadPostprocessor.fuseAligned(a,b)},320,215,confidenceThreshold=.3f)
                        val elapsed=System.nanoTime()-start
                        outputs.add(n to event)
                        samples.put(JSONObject().put("step",step).put("nodes",n).put("serviceNs",elapsed)
                            .put("gpuNs",event.gpuNs).put("detections",boxes.size).put("thermal",thermal())
                            .put("prunedLayers",p.interframePrunedLayers)
                            .put("stages",JSONArray(event.timings.map{t->JSONObject().put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs)})))
                    }
                    for((n,event) in outputs)assertEquals(expected.getValue(n),heads(event))
                    leg.put("headsExact",true)
                }
            }
            report.put("completed",true)
        } finally {save("dagr-validated-incremental-cost.json",report)}
    }

    @Test fun splitInputEpochPreservesFullNetwork() {
        fastProfile=true;poolPrefixProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        val changed=image.copy(features=image.features.map { f -> f.copy(values=f.values.map {it*.5f}.toFloatArray()) })
        data class Input(val n:Int,val rgb:DagrRgbResult,val mutate:Boolean=false)
        val cases=listOf(Input(600,image),Input(1300,changed),Input(1500,changed),
            Input(1500,image),Input(1500,image,true),Input(100,image),Input(1300,changed))
        fun positions(c:Input)=pos.copyOf(c.n*3).also {if(c.mutate)it[0]=.125f}
        val expected=ArrayList<String>();val stages=HashMap<String,String>()
        pipeline().use {p -> cases.forEachIndexed {i,c ->
            expected.add(heads(p.run(positions(c),pol.copyOf(c.n),c.rgb,
                block1StaticChannelsMode=true,layer2ShaderMode=6,
                observer={s->stages["$i/${s.stage}"]=stageHash(s)})))
        }}
        val rows=JSONArray()
        pipeline().use {p ->
            p.interframeNativeInputCache=true;p.interframeHostPrefixReuse=true
            // Warm output capacity only. The first case still resets native validity.
            // Buffer-growth invalidation is covered by the existing mutation contract.
            p.run(pos.copyOf(1500*3),pol.copyOf(1500),image,block1StaticChannelsMode=true,layer2ShaderMode=6)
            cases.forEachIndexed {i,c ->
                // Simulate network invalidation at EVERY call, while native input reuse
                // is independently permitted. Native snapshots must reject mutations.
                p.interframePrefixReuse=false;p.interframeInputPrefixReuse=i>0
                val result=p.run(positions(c),pol.copyOf(c.n),c.rgb,
                    block1StaticChannelsMode=true,layer2ShaderMode=6,
                    observer={s->assertEquals("$i/${s.stage}",stages["$i/${s.stage}"],stageHash(s))})
                assertEquals("head $i",expected[i],heads(result))
                val stats=DagrImageNative.block1NativeGeometryStats()
                val reused=listOf(0L,600L,1300L,1500L,0L,0L,100L)[i]
                assertEquals("geometry $i",reused,stats[1])
                if(i==1 || i==3 || i==6)assertEquals("RGB refresh samples all rows",c.n.toLong(),stats[3])
                rows.put(JSONObject().put("case",i).put("geometry",JSONArray(stats.toList())))
            }
        }
        save("dagr-split-input-network.json",JSONObject().put("completed",true).put("headsBitExact",true).put("rows",rows))
    }

    @Test fun splitInputPreparationPairedCost() {
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val feature=rgb().features[0].values
        val changed=feature.map {it*.5f}.toFloatArray()
        fun buffer(bytes:Int)=ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
        val packed=buffer(50000*19*4);val integers=buffer(50000*3*4)
        val fullPacked=buffer(50000*19*4);val fullIntegers=buffer(50000*3*4)
        val rows=JSONArray()
        try {for(n in listOf(10000,50000)) {
            val p=pos.copyOf(n*3);val v=pol.copyOf(n)
            DagrImageNative.prepareBlock1Direct(changed,p,v,fullPacked,fullIntegers,false,false,false)
            for(pair in -5 until 20)for(reuse in if(pair%2==0)listOf(false,true) else listOf(true,false)) {
                DagrImageNative.clearBlock1NativeInputCache()
                DagrImageNative.prepareBlock1CachedDirectNative(feature,p,v,packed,integers,false)
                // Baseline drops validity but retains allocations; only reuse differs.
                if(!reuse)DagrImageNative.invalidateBlock1NativeInputCacheRetainingCapacity()
                val cpu=android.os.Debug.threadCpuTimeNanos();val begin=System.nanoTime()
                DagrImageNative.prepareBlock1CachedDirectNative(changed,p,v,packed,integers,reuse)
                val wall=System.nanoTime()-begin;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu
                for(i in 0 until n*19)assertEquals(fullPacked.getInt(4*i),packed.getInt(4*i))
                for(i in 0 until n*3)assertEquals(fullIntegers.getInt(4*i),integers.getInt(4*i))
                val stats=DagrImageNative.block1NativeGeometryStats()
                assertEquals(if(reuse)n.toLong() else 0L,stats[1])
                assertEquals(n.toLong(),stats[3])
                if(pair>=0)rows.put(JSONObject().put("nodes",n).put("pair",pair).put("reuse",reuse)
                    .put("wallNs",wall).put("cpuNs",cpuNs).put("geometry",JSONArray(stats.toList())))
            }
        }} finally {DagrImageNative.clearBlock1NativeInputCache()}
        save("dagr-split-input-cost.json",JSONObject().put("completed",true).put("rows",rows)
            .put("scope","JNI RGB-refresh preparation only; paired warm inputs; excludes network and live concurrency"))
    }
    @Test fun hostTransferModesPreserveReferenceAndMeasureCost() {
        fastProfile=true;poolPrefixProfile=true;hostScratchProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        fun count(ms:Int)=pol.indices.count {DagrInterframeSession.eventUs(pos[3*it+2])<=origin+ms*1000L}
        val ns=listOf("full" to List(13){pol.size},"first1ms" to List(13){count(1)},
            "singleEvent" to (0..16).map{count(40)+it},"1ms" to (0..12).map{count(it)})
        val inputs=ns.flatMap{it.second}.distinct().associateWith{n->pos.copyOf(n*3) to pol.copyOf(n)}
        fun infer(p:DagrEventPipeline,n:Int,mode:Int,observer:((DagrEventStageOutput)->Unit)?=null):DagrEventResult {
            p.interframeTopologyWitness=mode and 2 != 0
            val (x,v)=inputs.getValue(n)
            return p.run(x,v,image,block1StaticChannelsMode=true,layer2ShaderMode=6,
                vectorizedBlockValidationMode=true,validatedPoolHandoffMode=true,
                residentPoolEventsMode=true,nativeEventValidationMode=true,poolArithmeticVectorizedMode=true,
                poolOutputRegionMode=mode and 1 != 0,observer=observer)
        }
        val expected=HashMap<Int,String>();val expectedStages=HashMap<String,String>()
        pipeline().use {p->for(n in inputs.keys)expected[n]=heads(infer(p,n,0))
            infer(p,pol.size,0){s->expectedStages[s.stage]=stageHash(s)} }
        // Observer path validates every stage and keeps witnesses disabled.
        pipeline().use {p->
            infer(p,pol.size,3){s->assertEquals(s.stage,expectedStages[s.stage],stageHash(s))}
            assertEquals(0L,p.interframeSkippedPositionElements);assertEquals(0L,p.interframeSkippedEdgeElements)
        }
        val rows=JSONArray();val report=JSONObject().put("completed",false).put("rows",rows)
            .put("scope","Same APK; cached RGB; no CNN or arrival pacing. Outer thread CPU and wall include event branch plus fusion/decode. Prebuilt event arrays; exact head checks after each leg; topology witnesses never persist across pooled graphs/runs.")
        try {
            for((sequence,sizes) in ns)pipeline().use {p->
                p.interframeNativeInputCache=true;p.interframeHostPrefixReuse=true
                p.interframeLayerPruning=true;p.interframePoolMaxIncremental=true;p.interframeNativeEquality=true
                p.interframeRetainNativeCapacity=true
                for((round,order) in listOf(listOf(0,1,2,3),listOf(3,2,1,0)).withIndex())for(mode in order) {
                    repeat(2){p.interframePrefixReuse=false;infer(p,pol.size,mode)}
                    p.interframePrefixReuse=false;infer(p,sizes.first(),mode)
                    val outputs=ArrayList<Pair<Int,DagrEventResult>>()
                    for(step in 1 until sizes.size) {
                        check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                        val n=sizes[step];p.interframePrefixReuse=sequence=="singleEvent" || sequence=="1ms"
                        val cpu=android.os.Debug.threadCpuTimeNanos();val start=System.nanoTime()
                        val event=infer(p,n,mode)
                        DagrHeadPostprocessor.decode(event.heads.zip(image.heads).map{(a,b)->DagrHeadPostprocessor.fuseAligned(a,b)},320,215,confidenceThreshold=.3f)
                        val elapsed=System.nanoTime()-start;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu
                        outputs.add(n to event)
                        rows.put(JSONObject().put("sequence",sequence).put("round",round).put("mode",mode)
                            .put("step",step).put("nodes",n).put("serviceNs",elapsed).put("cpuNs",cpuNs)
                            .put("gpuNs",event.gpuNs).put("thermal",thermal())
                            .put("skippedPositions",p.interframeSkippedPositionElements).put("skippedEdges",p.interframeSkippedEdgeElements)
                            .put("stages",JSONArray(event.timings.map{t->JSONObject().put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs)})))
                    }
                    for((n,event) in outputs)assertEquals("$sequence/$mode/$n",expected.getValue(n),heads(event))
                    if(mode and 2 != 0)assertTrue("witness path exercised",p.interframeSkippedEdgeElements>0)
                }
            }
            report.put("completed",true)
        } finally {save("dagr-host-transfer-cost.json",report)}
    }
    @Test fun nativeTailMatchesChangingInputsAndMeasuresService() {
        fastProfile=true;poolPrefixProfile=true;hostScratchProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        data class Case(val name:String,val x:FloatArray,val v:FloatArray,val rgb:DagrRgbResult)
        fun testCase(name:String,n:Int,r:DagrRgbResult=image)=Case(name,pos.copyOf(n*3),pol.copyOf(n),r)
        val cases=ArrayList<Case>()
        for(n in listOf(0,1,31,209,1300,7000,pol.size,pol.size,7000,7000))cases.add(testCase("prefix_$n",n))
        cases.add(testCase("old_position",1300).let{it.copy(x=it.x.copyOf().also{x->x[0]=.125f})})
        cases.add(testCase("old_polarity",1300).let{it.copy(v=it.v.copyOf().also{x->x[0]=-x[0]})})
        for(k in 0..4)cases.add(testCase("rgb_$k",7000,image.copy(features=image.features.mapIndexed{j,f->
            if(j!=k)f else f.copy(values=f.values.map{it*.5f}.toFloatArray())})))
        for(k in 1..2)cases.add(testCase("subnormal_$k",1300,image.copy(features=image.features.mapIndexed{j,f->
            if(j!=k)f else f.copy(values=f.values.copyOf().also{it[0]=Float.fromBits(1)})})))
        fun infer(p:DagrEventPipeline,c:Case)=p.run(c.x,c.v,c.rgb,block1StaticChannelsMode=true,layer2ShaderMode=6,
            vectorizedBlockValidationMode=true,validatedPoolHandoffMode=true,residentPoolEventsMode=true,
            nativeEventValidationMode=true,poolArithmeticVectorizedMode=true,poolOutputRegionMode=p.interframeTopologyWitness)
        val expected=ArrayList<String>()
        pipeline().use{p->cases.forEach{expected.add(heads(infer(p,it)))}}
        val checks=JSONArray();var nativeCalls=0
        pipeline().use{p->
            infer(p,testCase("warm",pol.size));p.interframeNativeTail=true;p.interframeLayerPruning=true
            p.interframeVerifiedPrefixWork=true;p.interframeTopologyWitness=true
            val saved=ArrayList<Pair<DagrEventResult,String>>()
            cases.forEachIndexed{i,c->
                p.interframePrefixReuse=i>0
                val out=infer(p,c);assertEquals(c.name,expected[i],heads(out))
                nativeCalls+=p.interframeNativeTailCalls;saved.add(out to expected[i])
                checks.put(JSONObject().put("case",c.name).put("nodes",c.v.size)
                    .put("nativeCalls",p.interframeNativeTailCalls).put("capacityFallbacks",p.interframeNativeTailFallbacks))
            }
            for((out,hash) in saved)assertEquals("returned arrays retain ownership",hash,heads(out))
        }
        assertTrue("native tail actually ran",nativeCalls>0)
        val rows=JSONArray();val report=JSONObject().put("completed",false).put("checks",checks).put("rows",rows)
            .put("modes","0=baseline,1=native,2=native+activePoolOutput,3=native+activePoolOutput+verifiedPrefixWork; topology witness coupled to activePoolOutput but unused by native tail")
            .put("scope","Real cached RGB; no CNN/USB/arrival pacing. Full model heads compared exactly; native intermediate outputs not exposed to observers. Native tail preserves whole-layer exact dependency pruning. Same APK ABBA legs; arrays prepared before timing.")
        val origin=DagrInterframeSession.eventUs(pos.last())-50000L
        fun count(ms:Int)=pol.indices.count{DagrInterframeSession.eventUs(pos[it*3+2])<=origin+ms*1000L}
        val sequences=listOf("full" to List(13){pol.size},"first1ms" to List(13){count(1)},
            "singleEvent" to (0..16).map{count(40)+it})
        val data=sequences.flatMap{it.second}.distinct().associateWith{testCase("cost_$it",it)}
        val oracle=HashMap<Int,String>()
        pipeline().use{p->for((n,c) in data)oracle[n]=heads(infer(p,c))}
        try {
            for((sequence,ns) in sequences)pipeline().use{p->
                p.interframeHostPrefixReuse=true;p.interframeNativeInputCache=true;p.interframeRetainNativeCapacity=true
                p.interframeLayerPruning=true;p.interframePoolMaxIncremental=true;p.interframeNativeEquality=true
                for((round,order) in listOf(listOf(0,1,2,3),listOf(3,2,1,0)).withIndex())for(mode in order) {
                    p.interframeNativeTail=mode>0
                    p.interframeTopologyWitness=mode>=2
                    p.interframeVerifiedPrefixWork=mode>=3
                    repeat(2){p.interframePrefixReuse=false;infer(p,data.getValue(pol.size))}
                    p.interframePrefixReuse=false;infer(p,data.getValue(ns.first()))
                    val outputs=ArrayList<Pair<Int,DagrEventResult>>()
                    for(step in 1 until ns.size) {
                        check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                        p.interframePrefixReuse=sequence=="singleEvent"
                        val n=ns[step];val c=data.getValue(n)
                        val cpu=android.os.Debug.threadCpuTimeNanos();val start=System.nanoTime()
                        val event=infer(p,c)
                        DagrHeadPostprocessor.decode(event.heads.zip(image.heads).map{(a,b)->DagrHeadPostprocessor.fuseAligned(a,b)},320,215,confidenceThreshold=.3f)
                        val wall=System.nanoTime()-start;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu
                        outputs.add(n to event)
                        rows.put(JSONObject().put("sequence",sequence).put("round",round).put("mode",mode)
                            .put("step",step).put("nodes",n).put("serviceNs",wall).put("cpuNs",cpuNs)
                            .put("gpuNs",event.gpuNs).put("thermal",thermal())
                            .put("nativeCalls",p.interframeNativeTailCalls).put("capacityFallbacks",p.interframeNativeTailFallbacks)
                            .put("nativePrunedLayers",p.interframeNativeTailPrunedLayers)
                            .put("stages",JSONArray(event.timings.map{t->JSONObject().put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs)})))
                    }
                    for((n,event) in outputs)assertEquals("$sequence/$mode/$n",oracle[n],heads(event))
                }
            }
            report.put("completed",true)
        } finally {save("dagr-native-tail-cost.json",report)}
    }
    @Test fun spatialStoreOwnsLifetimeAndMeasuresDeltaCost() {
        data class R(val x:Float,val y:Float,val p:Float,val t:Long,val id:Long)
        val h=DagrSpatialNative.create(32);val model=ArrayList<R>();var next=1L
        fun snapshot():Triple<FloatArray,FloatArray,LongArray> {
            val n=DagrSpatialNative.stats(h)[0].toInt();val p=FloatArray(n*3);val v=FloatArray(n);val ids=LongArray(n)
            DagrSpatialNative.snapshot(h,p,v,ids);return Triple(p,v,ids)
        }
        fun checkSnapshot(start:Long) {
            val (p,v,ids)=snapshot();assertEquals(model.size,v.size)
            model.forEachIndexed{i,r->assertEquals(r.x.toRawBits(),p[3*i].toRawBits());assertEquals(r.y.toRawBits(),p[3*i+1].toRawBits())
                assertEquals(((r.t-start)/1_000_000f).toRawBits(),p[3*i+2].toRawBits());assertEquals(r.p.toRawBits(),v[i].toRawBits());assertEquals(r.id,ids[i])}
            DagrSpatialNative.audit(h)
        }
        fun advance(start:Long,end:Long,times:LongArray) {
            val old=model.size;val expired=model.count{it.t<start}
            val xy=FloatArray(times.size*3){i->when(i%3){0->if(i%2==0)16/320f else 319/320f;1->16/215f;else->1f}}
            val keep=xy.copyOf();DagrSpatialNative.advance(h,start,end,xy,times)
            model.removeAll{it.t<start};times.forEachIndexed{i,t->model.add(R(keep[3*i],keep[3*i+1],keep[3*i+2],t,next++))}
            xy.fill(Float.NaN) // the native state owns committed data
            val s=DagrSpatialNative.stats(h);assertEquals((old-expired).toLong(),s[1]);assertEquals(times.size.toLong(),s[2])
            assertEquals(expired.toLong(),s[3]);assertEquals(times.size.toLong(),s[6]);assertTrue(s[8]<=4*(times.size+expired))
            val keys=DagrSpatialNative.dirty(h);assertEquals(keys.distinct().size,keys.size);assertTrue(keys.all{it in 0..1023})
            checkSnapshot(start);DagrSpatialNative.acknowledge(h,s[4]);assertEquals(0,DagrSpatialNative.dirty(h).size)
        }
        var contractChecks=0
        try {
            advance(0,32,LongArray(32){it.toLong()});contractChecks++
            advance(10,40,LongArray(8){32L+it});contractChecks++
            val before=snapshot();val geometry=DagrSpatialNative.stats(h)[5]
            DagrSpatialNative.rgb(h,1);assertEquals(geometry,DagrSpatialNative.stats(h)[5]);assertArrayEquals(before.third,snapshot().third);contractChecks++
            val frozen=DagrSpatialNative.stats(h)
            for(bad in listOf(floatArrayOf(.5f,.5f,1f,.5f,Float.NaN,1f),floatArrayOf(.5f,.5f,1f,.5f,.5f,0f))) {
                assertThrows(IllegalArgumentException::class.java){DagrSpatialNative.advance(h,11,42,bad,longArrayOf(40,41))}
                assertArrayEquals(frozen,DagrSpatialNative.stats(h));contractChecks++
            }
            assertThrows(IllegalArgumentException::class.java){DagrSpatialNative.advance(h,10,41,floatArrayOf(.5f,.5f,1f),longArrayOf(39))};contractChecks++
            assertThrows(IllegalArgumentException::class.java){DagrSpatialNative.acknowledge(h,0)};contractChecks++
            for(i in 0 until 80)advance(30L+i,41L+i,longArrayOf(40L+i,40L+i))
            contractChecks+=80
            advance(200,210,longArrayOf());contractChecks++
            assertEquals(0,DagrSpatialNative.stats(h)[0]);assertTrue(next>150)
        }finally{DagrSpatialNative.close(h)}
        assertThrows(IllegalArgumentException::class.java){DagrSpatialNative.stats(h)}
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"));val pos=g.floats("event_pos")
        val rows=JSONArray();val report=JSONObject().put("completed",false).put("contractChecks",contractChecks+1).put("rows",rows)
            .put("scope","JNI append/expiry membership only, excludes graph propagation, neural inference, GPU, RGB, snapshot and JSON. Not CPU inference <2ms acceptance.")
        try {
            for(n in listOf(10000,50000,70000)) {
                val state=DagrSpatialNative.create(150000)
                try {
                    val xy=FloatArray(n*3){i->if(i%3<2)pos[i/3*3+i%3] else 1f}
                    DagrSpatialNative.advance(state,0,50000,xy,LongArray(n){it.toLong()*50000/n})
                    DagrSpatialNative.acknowledge(state,DagrSpatialNative.stats(state)[4])
                    for(step in 0 until 264) {
                        check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                        val delta=floatArrayOf(pos[step*3],pos[step*3+1],1f);val time=longArrayOf(50000L+step)
                        val cpu=android.os.Debug.threadCpuTimeNanos();val start=System.nanoTime()
                        DagrSpatialNative.advance(state,step+1L,50001L+step,delta,time)
                        val wall=System.nanoTime()-start;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu
                        val s=DagrSpatialNative.stats(state);assertEquals(1,s[6]);assertEquals(0,s[10]);assertTrue(s[8]<=4*(1+s[3]))
                        if(step>=64)rows.put(JSONObject().put("initialNodes",n).put("step",step).put("cpuNs",cpuNs).put("wallNs",wall)
                            .put("liveNodes",s[0]).put("retained",s[1]).put("added",s[2]).put("expired",s[3]).put("validated",s[6])
                            .put("expiryReads",s[7]).put("bucketTouches",s[8]).put("dirtyBuckets",s[9]).put("thermal",thermal()))
                        DagrSpatialNative.acknowledge(state,s[4])
                    }
                    DagrSpatialNative.audit(state)
                }finally{DagrSpatialNative.close(state)}
            }
            report.put("completed",true)
        }finally{save("dagr-spatial-store-cost.json",report)}
    }

    @Test fun spatialSlidingWindowsMatchSameHistoryHeads() {
        fastProfile=true;poolPrefixProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"));val p=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        val origin=DagrInterframeSession.eventUs(p.last())-50000L
        val within=LongArray(pol.size){DagrInterframeSession.eventUs(p[3*it+2])-origin}
        require(within.all{it in 0..50000})
        data class W(val begin:Long,val end:Long,val positions:FloatArray,val polarity:FloatArray,val ids:LongArray)
        val windows=ArrayList<W>();val h=DagrSpatialNative.create(150000);val checks=JSONArray()
        var consumed=0;val allTimes=LongArray(pol.size*3){i->(i/pol.size)*50001L+within[i%pol.size]}
        val ends=listOf(1000L,2000L,10000L,50001L,51001L,52001L,60001L,100001L,101001L)
        try {
            for(end in ends) {
                val begin=maxOf(0,end-50000);var until=consumed
                while(until<allTimes.size && allTimes[until]<end)until++
                val xy=FloatArray((until-consumed)*3){i->val node=(consumed+i/3)%pol.size;when(i%3){0->p[node*3];1->p[node*3+1];else->pol[node]}}
                DagrSpatialNative.advance(h,begin,end,xy,allTimes.copyOfRange(consumed,until));consumed=until
                val active=(0 until until).filter{allTimes[it]>=begin};val n=active.size
                val expectedPos=FloatArray(n*3){i->val index=active[i/3];if(i%3<2)p[(index%pol.size)*3+i%3] else (allTimes[index]-begin)/1_000_000f}
                val expectedPol=FloatArray(n){pol[active[it]%pol.size]};val pos=FloatArray(n*3);val v=FloatArray(n);val ids=LongArray(n)
                DagrSpatialNative.snapshot(h,pos,v,ids)
                assertArrayEquals(expectedPos.map{it.toRawBits()}.toIntArray(),pos.map{it.toRawBits()}.toIntArray())
                assertArrayEquals(expectedPol,v,0f);assertArrayEquals(active.map{it+1L}.toLongArray(),ids)
                windows.add(W(begin,end,pos,v,ids));DagrSpatialNative.audit(h)
                checks.put(JSONObject().put("beginUs",begin).put("endUs",end).put("nodes",n).put("retained",DagrSpatialNative.stats(h)[1]))
                DagrSpatialNative.acknowledge(h,DagrSpatialNative.stats(h)[4])
            }
        }finally{DagrSpatialNative.close(h)}
        val expected=ArrayList<String>()
        pipeline().use{pipe->for(w in windows) {
            val active=allTimes.indices.filter{allTimes[it]>=w.begin && allTimes[it]<w.end}
            val pos=FloatArray(active.size*3){i->val j=active[i/3];if(i%3<2)p[j%pol.size*3+i%3] else (allTimes[j]-w.begin)/1_000_000f}
            val v=FloatArray(active.size){pol[active[it]%pol.size]}
            pipe.interframePrefixReuse=false;expected.add(heads(run(pipe,pos,v,image)))
        }}
        pipeline().use{pipe->windows.forEachIndexed{i,w->pipe.interframePrefixReuse=false;assertEquals("same-history window $i",expected[i],heads(run(pipe,w.positions,w.polarity,image)))}}
        save("dagr-spatial-sliding-heads.json",JSONObject().put("completed",true).put("checks",checks)
            .put("scope","Spatial-store snapshots vs independent full history filter, exact dense heads. Snapshot remains O(N); this is correctness of membership, not incremental neural execution."))
    }
    @Test fun ownedBlockConsumesPrivateInputAndMatchesReference() {
        fastProfile=true;poolPrefixProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"));val original=g.floats("event_pos");val pol=g.floats("event_polarity")
        val image=rgb();val changed=image.copy(features=image.features.mapIndexed{k,f->if(k==0)f.copy(values=f.values.map{it*.5f}.toFloatArray()) else f})
        data class C(val n:Int,val start:Int=0,val refresh:Boolean=false)
        val cases=listOf(C(209),C(1300),C(55631),C(55632),C(55633),C(55634,refresh=true),C(55635,refresh=true),C(55636,10,true))
        fun positions(c:C)=FloatArray((c.n-c.start)*3){i->val j=c.start+i/3;if(i%3<2)original[j*3+i%3] else (j-c.start)/1_000_000f}
        fun polarity(c:C)=pol.copyOfRange(c.start,c.n)
        val expected=ArrayList<IntArray>()
        pipeline().use{p->cases.forEach{c->run(p,positions(c),polarity(c),if(c.refresh)changed else image){stage->
            if(stage.stage=="block1")expected.add(stage.values.map{it.toRawBits()}.toIntArray())}}}
        val checks=JSONArray();var reused=0
        pipeline().use{p->
            run(p,original,pol,image) // configure/warm dedicated block slot 0
            val state=DagrSpatialNative.create(150000);var consumed=0;var epoch=1L
            try {
                DagrSpatialNative.feature0(state,epoch,image.features[0].values)
                cases.forEachIndexed { index,c ->
                    if(c.refresh && epoch==1L) {epoch++;DagrSpatialNative.feature0(state,epoch,changed.features[0].values)}
                    val xy=FloatArray((c.n-consumed)*3){i->val j=consumed+i/3;if(i%3<2)original[j*3+i%3] else pol[j]}
                    DagrSpatialNative.advance(state,c.start.toLong(),c.n.toLong(),xy,LongArray(c.n-consumed){consumed+it.toLong()});consumed=c.n
                    val out=FloatArray((c.n-c.start)*16);val stats=DagrGraphNative.runSpatialBlock1(state,0,out)
                    assertArrayEquals("owned block case $index",expected[index],out.map{it.toRawBits()}.toIntArray())
                    if(stats[1]>0)reused++
                    if(index==3 || index==4 || index==6){assertEquals(1L,stats[6]);assertTrue(stats[1]>0)}
                    if(index==5 || index==7)assertEquals(0L,stats[1])
                    checks.put(JSONObject().put("case",index).put("nodes",c.n-c.start).put("stats",JSONArray(stats.toList())))
                }
                assertTrue(reused>=3)
                // Any legacy engine call invalidates the owned witness; do not trust
                // a caller's assertion that old mapped inputs were left untouched.
                DagrGraphNative.selectSlot(0)
                val out=FloatArray((cases.last().n-cases.last().start)*16)
                assertEquals(0L,DagrGraphNative.runSpatialBlock1(state,0,out)[1])
                assertArrayEquals(expected.last(),out.map{it.toRawBits()}.toIntArray())
            }finally{DagrSpatialNative.close(state)}
        }
        // Force the newest-128 pixel queue to evict an old predecessor.
        val over=listOf(128,129,130);val overExpected=ArrayList<IntArray>()
        fun overPos(n:Int)=FloatArray(n*3){i->when(i%3){0->.5f;1->.5f;else->(i/3)/1_000_000f}}
        pipeline().use{p->over.forEach{n->run(p,overPos(n),FloatArray(n){1f},image){s->if(s.stage=="block1")overExpected.add(s.values.map{it.toRawBits()}.toIntArray())}}}
        pipeline().use{p->run(p,original,pol,image);val state=DagrSpatialNative.create(150000);var consumed=0
            try {DagrSpatialNative.feature0(state,1,image.features[0].values)
                over.forEachIndexed { i,n->
                    DagrSpatialNative.advance(state,0,n.toLong(),FloatArray((n-consumed)*3){if(it%3<2).5f else 1f},LongArray(n-consumed){consumed+it.toLong()});consumed=n
                    val out=FloatArray(n*16);val stats=DagrGraphNative.runSpatialBlock1(state,0,out)
                    assertArrayEquals("pixel queue eviction $n",overExpected[i],out.map{it.toRawBits()}.toIntArray())
                    if(i>0){assertEquals(1L,stats[7]);assertEquals(0L,stats[2]);assertEquals(1L,stats[6])}
                    checks.put(JSONObject().put("queueEvictionNodes",n).put("stats",JSONArray(stats.toList())))
                }
            }finally{DagrSpatialNative.close(state)}
        }
        save("dagr-owned-block.json",JSONObject().put("completed",true).put("checks",checks)
            .put("scope","Owned event input directly feeds unchanged Vulkan Block1 shaders; exact first-block outputs. Expiry and RGB refresh rebuild required inputs. Full neural pipeline integration remains pending."))
    }
    @Test fun ownedNetworkRealPrefixesAndSlidingHistory() {
        fastProfile=true;poolPrefixProfile=true;validatedTransferProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"));val p=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        val origin=DagrInterframeSession.eventUs(p.last())-50000L
        val within=LongArray(pol.size){DagrInterframeSession.eventUs(p[3*it+2])-origin}
        val allTimes=LongArray(pol.size*3){i->(i/pol.size)*50001L+within[i%pol.size]}
        val ends=listOf(1000L,2000L,10000L,50001L,51001L,52001L,60001L,100001L,101001L)
        val expected=ArrayList<String>();val counts=ArrayList<Int>()
        pipeline().use{pipe->for(end in ends){
            val begin=maxOf(0,end-50000);val active=allTimes.indices.filter{allTimes[it]>=begin && allTimes[it]<end}
            val pos=FloatArray(active.size*3){i->val j=active[i/3];if(i%3<2)p[j%pol.size*3+i%3] else (allTimes[j]-begin)/1_000_000f}
            val v=FloatArray(active.size){pol[active[it]%pol.size]};counts.add(active.size)
            expected.add(heads(run(pipe,pos,v,image)))
        }}
        val checks=JSONArray();val report=JSONObject().put("completed",false).put("checks",checks)
            .put("scope","Owned full network vs independent same-history dense reference. Recorded 1ms/2ms/10ms prefixes and 50ms sliding history over a repeated fixture. No snapshots in owned inference. Stage CPU includes full graph/pools/heads, excludes RGB CNN and postprocess. Not a paced first-detection benchmark.")
        try{pipeline().use{pipe->
          for((round,order) in listOf(listOf(1,2),listOf(2,1)).withIndex())for(mode in order){
            run(pipe,p,pol,image);pipe.ownedSpatialOptimize=mode==2;val h=DagrSpatialNative.create(150000);var consumed=0
            try{val f=image.features;DagrSpatialNative.features(h,1,f[0].values,f[1].values,f[2].values,f[3].values,f[4].values)
                for((i,end) in ends.withIndex()){
                    check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                    val begin=maxOf(0,end-50000);var until=consumed
                    while(until<allTimes.size && allTimes[until]<end)until++
                    val xy=FloatArray((until-consumed)*3){k->val j=(consumed+k/3)%pol.size;if(k%3<2)p[j*3+k%3] else pol[j]}
                    val times=allTimes.copyOfRange(consumed,until)
                    val cpu=android.os.Debug.threadCpuTimeNanos();val wall=System.nanoTime()
                    DagrSpatialNative.advance(h,begin,end,xy,times);val event=pipe.runOwnedSpatial(h)
                    val wallNs=System.nanoTime()-wall;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu
                    val stats=DagrSpatialNative.stats(h)
                    assertEquals("owned same history $i",expected[i],heads(event));assertEquals(counts[i].toLong(),stats[0]);assertEquals(0L,stats[10])
                    if(mode==2)assertEquals("only newly admitted rows resampled",(until-consumed).toLong(),pipe.ownedSpatialStats[16])
                    checks.put(JSONObject().put("round",round).put("mode",mode).put("beginUs",begin).put("endUs",end).put("nodes",stats[0]).put("retained",stats[1]).put("expired",stats[3])
                        .put("cpuNs",cpuNs).put("wallNs",wallNs).put("gpuNs",event.gpuNs).put("thermal",thermal()).put("ownedStats",JSONArray(pipe.ownedSpatialStats.toList())))
                    consumed=until
                }
            }finally{DagrSpatialNative.close(h)}
          }
        };report.put("completed",true)}finally{save("dagr-owned-real-history.json",report)}
    }

    @Test fun ownedNetworkMatchesHeadsAndMeasuresSingleAppend() {
        fastProfile=true;poolPrefixProfile=true;validatedTransferProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"));val source=g.floats("event_pos");val pol=g.floats("event_polarity");val image=rgb()
        val alternate=image.copy(features=image.features.mapIndexed{k,f->if(k==1)f.copy(values=f.values.map{it*.5f}.toFloatArray()) else f})
        fun pos(n:Int,start:Int=0)=FloatArray((n-start)*3){i->val j=start+i/3;if(i%3<2)source[j*3+i%3] else (j-start)/1_000_000f}
        fun xy(from:Int,to:Int)=FloatArray((to-from)*3){i->val j=from+i/3;if(i%3<2)source[j*3+i%3] else pol[j]}
        fun features(h:Long,epoch:Long,rgb:DagrRgbResult) {val f=rgb.features;DagrSpatialNative.features(h,epoch,f[0].values,f[1].values,f[2].values,f[3].values,f[4].values)}
        fun infer(p:DagrEventPipeline,n:Int,start:Int=0,rgb:DagrRgbResult=image)=p.run(pos(n,start),pol.copyOfRange(start,n),rgb,
            block1StaticChannelsMode=true,layer2ShaderMode=6,vectorizedBlockValidationMode=true,
            validatedPoolHandoffMode=true,residentPoolEventsMode=true,nativeEventValidationMode=true,
            poolArithmeticVectorizedMode=true,poolOutputRegionMode=true)
        data class C(val n:Int,val start:Int=0,val changed:Boolean=false)
        val cases=listOf(C(209),C(1300),C(55631),C(55632),C(55633),C(55634,changed=true),C(55635,changed=true),C(55636,10,true))
        val expected=ArrayList<String>();pipeline().use{p->cases.forEach{expected.add(heads(infer(p,it.n,it.start,if(it.changed)alternate else image)))}}
        val checks=JSONArray();pipeline().use{p->
            infer(p,pol.size);p.ownedSpatialOptimize=true;val h=DagrSpatialNative.create(150000);var consumed=0;var epoch=1L
            try {
                features(h,epoch,image)
                cases.forEachIndexed{i,c->
                    if(c.changed && epoch==1L){epoch++;features(h,epoch,alternate)}
                    DagrSpatialNative.advance(h,c.start.toLong(),c.n.toLong(),xy(consumed,c.n),LongArray(c.n-consumed){consumed+it.toLong()});consumed=c.n
                    val actual=p.runOwnedSpatial(h);assertEquals("owned dense head case $i",expected[i],heads(actual))
                    assertEquals(0L,DagrSpatialNative.stats(h)[10]) // no whole-event snapshot in this path
                    if(i==3 || i==4 || i==6){assertEquals(1L,p.ownedSpatialStats[14]);assertEquals(1L,p.ownedSpatialStats[16]);assertTrue(p.ownedSpatialStats[4]>0)}
                    checks.put(JSONObject().put("case",i).put("nodes",c.n-c.start).put("stats",JSONArray(p.ownedSpatialStats.toList())))
                }
            }finally{DagrSpatialNative.close(h)}
        }
        val rows=JSONArray();val report=JSONObject().put("completed",false).put("checks",checks).put("rows",rows)
            .put("scope","Full event network + RGB head fusion + decode; real cached features and XY/polarity, deterministic 1us event timestamps for single-append stress. No CNN/capture/arrival pacing. Whole-event snapshots forbidden in owned path. Baseline is prior CPU candidate. Same APK forward/reverse legs, prebuilt input arrays.")
        val base=55631;val steps=16;val oracle=HashMap<Int,String>()
        pipeline().use{p->for(n in base..base+steps)oracle[n]=heads(infer(p,n))}
        val positions=(base..base+steps).associateWith{pos(it)};val polarity=(base..base+steps).associateWith{pol.copyOf(it)}
        try {
            pipeline().use{p->
                p.interframeHostPrefixReuse=true;p.interframeNativeInputCache=true;p.interframeRetainNativeCapacity=true
                p.interframeLayerPruning=true;p.interframePoolMaxIncremental=true;p.interframeNativeEquality=true
                p.interframeNativeTail=true;p.interframeVerifiedPrefixWork=true;p.interframeTopologyWitness=true
                for((round,order) in listOf(listOf(0,1,2),listOf(2,1,0)).withIndex())for(mode in order) {
                    p.interframePrefixReuse=false;repeat(2){infer(p,pol.size)}
                    p.ownedSpatialOptimize=mode==2
                    val h=if(mode>0)DagrSpatialNative.create(150000) else 0L
                    try {
                        if(mode>0){features(h,1,image);DagrSpatialNative.advance(h,0,base.toLong(),xy(0,base),LongArray(base){it.toLong()});p.runOwnedSpatial(h)}
                        else infer(p,base)
                        val outputs=ArrayList<Pair<Int,DagrEventResult>>()
                        for(step in 1..steps) {
                            check(thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                            val n=base+step;val delta=xy(n-1,n);val time=longArrayOf(n-1L);p.interframePrefixReuse=true
                            val cpu=android.os.Debug.threadCpuTimeNanos();val begin=System.nanoTime()
                            val event=if(mode>0){DagrSpatialNative.advance(h,0,n.toLong(),delta,time);p.runOwnedSpatial(h)}
                            else p.run(positions.getValue(n),polarity.getValue(n),image,block1StaticChannelsMode=true,layer2ShaderMode=6,
                                vectorizedBlockValidationMode=true,validatedPoolHandoffMode=true,residentPoolEventsMode=true,nativeEventValidationMode=true,
                                poolArithmeticVectorizedMode=true,poolOutputRegionMode=true)
                            DagrHeadPostprocessor.decode(event.heads.zip(image.heads).map{(a,b)->DagrHeadPostprocessor.fuseAligned(a,b)},320,215,confidenceThreshold=.3f)
                            val wall=System.nanoTime()-begin;val cpuNs=android.os.Debug.threadCpuTimeNanos()-cpu;outputs.add(n to event)
                            rows.put(JSONObject().put("sequence","singleEvent").put("round",round).put("mode",mode).put("step",step).put("nodes",n)
                                .put("cpuNs",cpuNs).put("serviceNs",wall).put("gpuNs",event.gpuNs).put("thermal",thermal())
                                .put("ownedStats",if(mode>0)JSONArray(p.ownedSpatialStats.toList()) else JSONObject.NULL))
                        }
                        for((n,event) in outputs)assertEquals("owned cost $mode/$n",oracle[n],heads(event))
                    }finally{if(h!=0L)DagrSpatialNative.close(h)}
                }
            }
            report.put("completed",true)
        }finally{save("dagr-owned-network.json",report)}
    }
    @Test fun realPrefixesMatchAllStagesAndPublishMultipleDetections() {
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val offsets=listOf(0L,5_000L,10_000L,20_000L,30_000L,40_000L,50_000L)
        val sizes=offsets.map { dt -> pol.indices.count { DagrInterframeSession.eventUs(pos[3*it+2])<=origin+dt } }
        val ref=HashMap<String,String>();val rows=JSONArray()
        val previousStages=HashMap<String,Triple<FloatArray,FloatArray,IntArray>>()
        val currentPoolKeys=HashMap<Int,IntArray>()
        val propagation=JSONArray()
        val goldenErrors=JSONArray()
        pipeline().use { p ->
            // Preallocate the same slot capacity for both paths. This is deliberately
            // outside steady-state timing; cold initialization is a separate measurement.
            val full=run(p,pos,pol,rgb)
            for((k,h) in full.heads.withIndex()) for((name,actual) in listOf("cls" to h.cls,"reg" to h.reg,"obj" to h.obj)) {
                val expected=g.floats("event_${name}_$k")
                val (error,index)=DagrGolden.maxAbsDiff(actual,expected)
                val scale=maxOf(1e-12f,DagrGolden.maxAbs(expected))
                assertTrue("independent golden $name/$k error=$error at=$index",error.isFinite() && error/scale<1e-4f)
                goldenErrors.put(JSONObject().put("tensor","event_${name}_$k").put("maxAbs",error.toDouble())
                    .put("normalizedMax",(error/scale).toDouble()))
            }
            for ((j,n) in sizes.withIndex()) {
                val r=run(p,pos.copyOf(n*3),pol.copyOf(n),rgb,observer={ stage ->
                    ref["$j/${stage.stage}"]=stageHash(stage)
                    val old=previousStages[stage.stage]
                    val nodes=stage.positions.size/3
                    val channels=if(nodes==0)0 else stage.values.size/nodes
                    val common=if(old==null)0 else minOf(nodes,old.second.size/3)
                    val keys=when {
                        stage.stage=="block1" -> IntArray(nodes){it}
                        stage.stage.startsWith("pool") -> stage.stage.removePrefix("pool").toInt().let { k ->
                            DagrGraphNative.poolVoxelKeys(stage.clusterCounts!!.sum(),nodes).also { currentPoolKeys[k]=it }
                        }
                        stage.stage.startsWith("layer") -> currentPoolKeys.getValue(stage.stage.removePrefix("layer").toInt()-1)
                        else -> currentPoolKeys.getValue(if(stage.stage.last()=='1')3 else 4)
                    }
                    assertEquals("Stable keys for ${stage.stage}",nodes,keys.size)
                    var same=0;var sameXy=0
                    for(i in 0 until common) {
                        if((0 until channels).all { c -> old!!.first[i*channels+c].toRawBits()==stage.values[i*channels+c].toRawBits() })same++
                        if((0..1).all { c -> old!!.second[i*3+c].toRawBits()==stage.positions[i*3+c].toRawBits() })sameXy++
                    }
                    val oldByKey=old?.third?.withIndex()?.associate { it.value to it.index } ?: emptyMap()
                    var matched=0;var sameKeyValue=0;var sameKeyXy=0
                    for(i in keys.indices) {
                        val previous=oldByKey[keys[i]] ?: continue
                        matched++
                        if((0 until channels).all { c -> old!!.first[previous*channels+c].toRawBits()==stage.values[i*channels+c].toRawBits() })sameKeyValue++
                        if((0..1).all { c -> old!!.second[previous*3+c].toRawBits()==stage.positions[i*3+c].toRawBits() })sameKeyXy++
                    }
                    propagation.put(JSONObject().put("offsetUs",offsets[j]).put("stage",stage.stage)
                        .put("nodes",nodes).put("commonCanonicalRows",common).put("unchangedValueRows",same)
                        .put("unchangedXyRows",sameXy).put("matchedStableKeys",matched)
                        .put("unchangedStableValueRows",sameKeyValue).put("unchangedStableXyRows",sameKeyXy))
                    previousStages[stage.stage]=Triple(stage.values.copyOf(),stage.positions.copyOf(),keys.copyOf())
                })
                ref["$j/heads"]=heads(r)
            }
        }
        var reused=0L
        var poolReused=0L
        for(profile in 0..2) {
        val fast=profile>0;fastProfile=fast;poolPrefixProfile=profile==2
        for(host in listOf(false,true)) pipeline().use { p ->
            p.interframeHostPrefixReuse=host
            run(p,pos,pol,rgb)
            val session=DagrInterframeSession(p,fastOperators=fast);session.begin(1,origin,System.nanoTime(),rgb)
            var previous=0
            for ((j,n) in sizes.withIndex()) {
                session.append(1,pos.copyOfRange(previous*3,n*3),pol.copyOfRange(previous,n))
                val r=session.advance(1,origin+offsets[j],observer={ stage ->
                    assertEquals("prefix $j ${stage.stage}",ref["$j/${stage.stage}"],
                        stageHash(stage)) })
                assertEquals("heads $j",ref["$j/heads"],heads(r.event))
                reused+=r.prefixStats[0]
                val poolStats=DagrGraphNative.poolImagePrefixStats();poolReused+=poolStats[0]
                rows.put(JSONObject().put("offsetUs",offsets[j]).put("nodes",n)
                    .put("hostPrefixReuse",host).put("fastProfile",fast).put("preparedNodes",if(n==0)0 else p.interframePreparedNodes)
                    .put("poolPrefixProfile",poolPrefixProfile).put("savedPoolImageNodes",poolStats[0])
                    .put("savedBlock1Nodes",r.prefixStats[0]).put("computedBlock1Nodes",r.prefixStats[1])
                    .put("queueOverflowFallback",r.prefixStats[2]).put("headSha256",heads(r.event))
                    .put("detections",r.detections.size).put("eventWallNs",r.event.wallNs)
                    .put("updateWallNs",r.completedHostNs-r.startedHostNs).put("thermal",thermal()))
                previous=n
            }
        }
        }
        assertTrue("Candidate must actually reuse rows",reused>0)
        assertTrue("Pool image candidate must actually reuse rows",poolReused>0)
        save("dagr-interframe-correctness.json",JSONObject().put("schemaVersion",1)
            .put("rows",rows).put("allStagesBitExact",true).put("rgbComputationsDuringReplay",0)
            .put("fullReferencePropagation",propagation)
            .put("independentGoldenErrors",goldenErrors)
            .put("scope","cached RGB offline prefix replay; correctness timings include stage hashing; not live latency"))
    }

    @Test fun fullCycleTimingWithoutObservers() {
        fastProfile=true
        val args=InstrumentationRegistry.getArguments()
        val paced=args.getString("interframePaced","false").toBoolean()
        // Match the current live processor's host scratch setting for GNN-only latency.
        hostScratchProfile=!paced
        poolAheadProfile=args.getString("interframePoolAhead","0")!!.toInt()
        validatedTransferProfile=args.getString("interframeValidatedTransfer","false").toBoolean()
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        val origin=DagrInterframeSession.eventUs(pos.last())-50_000L
        val all=JSONArray()
        val referenceHashes=HashMap<String,String>()
        // ABBA over complete cycles, with all outputs checked outside the measured update.
        for(period in listOf(10_000L,5_000L)) {
            val offsets=generateSequence(period){it+period}.takeWhile { it<=50_000L }.toList()
            val sizes=offsets.map { d -> pol.indices.count { DagrInterframeSession.eventUs(pos[3*it+2])<=origin+d } }
            pipeline().use { p ->
                val init=System.nanoTime();run(p,pos,pol,rgb)
                val initialFullNs=System.nanoTime()-init
                for((leg,mode) in listOf(0,1,2,3,3,2,1,0).withIndex()) {
                    val incremental=mode>0
                    p.interframeHostPrefixReuse=mode>=2
                    p.interframePoolImagePrefixReuse=mode==3
                    check(thermal()<PowerManager.THERMAL_STATUS_SEVERE) { "Thermal severe; preserve completed rows and stop" }
                    val outputs=ArrayList<DagrEventResult>();val samples=JSONArray()
                    val cycleStart=System.nanoTime()
                    for((j,n) in sizes.withIndex()) {
                        if(paced) {
                            val release=cycleStart+offsets[j]*1000L
                            while(true) {
                                val remaining=release-System.nanoTime();if(remaining<=0)break
                                java.util.concurrent.locks.LockSupport.parkNanos(minOf(remaining,1_000_000L))
                            }
                        }
                        p.interframePrefixReuse=incremental && j>0
                        val updateStart=System.nanoTime()
                        val event=run(p,pos.copyOf(n*3),pol.copyOf(n),rgb)
                        val detections=DagrHeadPostprocessor.decode(event.heads.zip(rgb.heads).map { (a,b)->
                            DagrHeadPostprocessor.fuseAligned(a,b) },320,215,confidenceThreshold=.3f)
                        val updateEnd=System.nanoTime()
                        val stats=DagrGraphNative.block1PrefixStats()
                        val poolStats=DagrGraphNative.poolImagePrefixStats()
                        outputs.add(event)
                        samples.put(JSONObject().put("offsetUs",offsets[j]).put("nodes",n)
                            .put("updateWallNs",updateEnd-updateStart).put("eventWallNs",event.wallNs)
                            .put("completedFromCycleNs",updateEnd-cycleStart)
                            .put("cutoffLagNs",if(paced)updateEnd-cycleStart-offsets[j]*1000L else JSONObject.NULL)
                            .put("gpuNs",event.gpuNs).put("savedBlock1Nodes",stats[0])
                            .put("preparedNodes",p.interframePreparedNodes)
                            .put("computedBlock1Nodes",stats[1]).put("overflowFallback",stats[2])
                            .put("savedPoolImageNodes",poolStats[0]).put("computedPoolImageNodes",poolStats[1])
                            .put("detections",detections.size).put("thermal",thermal())
                            .put("stages",JSONArray(event.timings.map { t -> JSONObject()
                                .put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs) })))
                    }
                    val cycleNs=System.nanoTime()-cycleStart
                    for((j,o) in outputs.withIndex()) {
                        val key="$period/$j";val h=heads(o)
                        if(leg==0)referenceHashes[key]=h else assertEquals(key,referenceHashes[key],h)
                    }
                    all.put(JSONObject().put("periodUs",period).put("leg",leg).put("incremental",incremental)
                        .put("mode",mode).put("fastProfile",fastProfile)
                        .put("paced",paced).put("poolPrepareAheadMode",poolAheadProfile).put("validatedTransfer",validatedTransferProfile)
                        .put("reuseHostScratch",hostScratchProfile)
                        .put("samples",samples).put("cycleWallNs",cycleNs).put("initialFullNs",initialFullNs))
                    save("dagr-interframe-timing.json",JSONObject().put("legs",all).put("completed",false)
                        .put("scope","offline cached RGB; sequential complete cycles; excludes RGB compute and live I/O; no stage observer"))
                }
            }
        }
        save("dagr-interframe-timing.json",JSONObject().put("legs",all).put("completed",true)
            .put("allHeadsBitExact",true).put("paced",paced)
            .put("scope","cached RGB GNN episodes; optional paced prefix arrivals with FIFO backlog; excludes RGB compute, live I/O and display; no stage observer"))
    }

    @Test fun overflowAndOldInputMutationInvalidateReuse() {
        val rgb=rgb()
        val pos=FloatArray(130*3) { i -> when(i%3) {0->.5f;1->.5f;else->.95f+(i/3)*.000001f} }
        val pol=FloatArray(130){1f}
        val changed=pol.copyOf().also { it[0]=-1f }
        val scenarios=listOf(pos.copyOf(128*3) to pol.copyOf(128), pos to pol,
            pos to changed, pos to changed)
        val expected=ArrayList<String>()
        pipeline().use { p -> for((x,v) in scenarios) expected.add(heads(run(p,x,v,rgb))) }
        val rows=JSONArray()
        for(profile in 0..2) {
        val fast=profile>0;fastProfile=fast;poolPrefixProfile=profile==2
        for(host in listOf(false,true)) pipeline().use { p ->
            p.interframeHostPrefixReuse=host
            run(p,pos,pol,rgb)
            for((i,pair) in scenarios.withIndex()) {
                p.interframePrefixReuse=i>0
                val r=run(p,pair.first,pair.second,rgb)
                assertEquals("scenario $i",expected[i],heads(r))
                val stats=DagrGraphNative.block1PrefixStats()
                if(i==1) assertEquals("overflow recomputes old rows",0L,stats[0])
                if(i==2) assertEquals("old polarity mutation",0L,stats[0])
                rows.put(JSONObject().put("case",i).put("hostPrefixReuse",host).put("fastProfile",fast)
                    .put("poolPrefixProfile",poolPrefixProfile).put("saved",stats[0]).put("overflow",stats[2]))
            }
        }
        }
        save("dagr-interframe-invalidation.json",JSONObject().put("rows",rows).put("headsBitExact",true))
    }

    @Test fun poolAheadAndPrefixCachesMatchFullReference() {
        fastProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        fun image(k:Int,tiny:Boolean=false)=rgb.copy(features=rgb.features.mapIndexed { j,f ->
            if(j!=k)f else f.copy(values=f.values.copyOf().also { v ->
                if(tiny)v[0]=Float.fromBits(1) else for(i in v.indices)v[i]*=.5f
            }) })
        data class Case(val name:String,val pos:FloatArray,val pol:FloatArray,val rgb:DagrRgbResult)
        fun case(name:String,n:Int,r:DagrRgbResult=rgb)=Case(name,pos.copyOf(n*3),pol.copyOf(n),r)
        val tiny=image(1,true)
        val cases=listOf(case("first",31),case("append",4000),case("append_large",20000),
            case("full",pol.size),case("same",pol.size),case("shrink",257),
            case("feature0",257,image(0)),case("feature1",257,image(1)),
            case("old_position",257).let { it.copy(pos=it.pos.copyOf().also { x->x[0]=.125f }) },
            case("cpu_fallback",257,tiny),case("cpu_fallback_append",513,tiny),case("restore",513))
        fun infer(p:DagrEventPipeline,c:Case,mode:Int,transfer:Boolean,observer:((DagrEventStageOutput)->Unit)?=null)=
            p.run(c.pos,c.pol,c.rgb,block1StaticChannelsMode=true,layer2ShaderMode=6,poolPrepareAheadMode=mode,
                vectorizedBlockValidationMode=transfer,validatedPoolHandoffMode=transfer,
                residentPoolEventsMode=transfer,nativeEventValidationMode=transfer,observer=observer)
        val headsExpected=ArrayList<String>();val stages=HashMap<String,String>()
        pipeline().use { p -> cases.forEachIndexed { i,c ->
            headsExpected.add(heads(infer(p,c,0,false) { s -> stages["$i/${s.stage}"]=stageHash(s) }))
        } }
        val rows=JSONArray();poolPrefixProfile=true
        for((mode,transfer) in listOf(1 to false,2 to false,2 to true))pipeline().use { p ->
            p.interframeHostPrefixReuse=true
            for((i,c) in cases.withIndex()) {
                p.interframePrefixReuse=i>0
                val before=DagrGraphNative.poolPrepareAheadStats()
                val result=infer(p,c,mode,transfer) { s ->
                    assertEquals("$mode/$transfer/${c.name}/${s.stage}",stages["$i/${s.stage}"],stageHash(s))
                }
                assertEquals(c.name,headsExpected[i],heads(result))
                val after=DagrGraphNative.poolPrepareAheadStats();val delta=LongArray(5){after[it]-before[it]}
                assertArrayEquals(c.name,longArrayOf(1,1,1,0,0),delta)
                val pool=DagrGraphNative.poolImagePrefixStats()
                if(c.name=="same")assertEquals(pol.size.toLong(),pool[0])
                if(c.name.startsWith("cpu_fallback"))assertTrue(result.poolImageStats!!.fallbackReasonMask!=0L)
                rows.put(JSONObject().put("case",c.name).put("mode",mode).put("validatedTransfer",transfer)
                    .put("usage",JSONArray(delta.toList())).put("poolSaved",pool[0]).put("heads",heads(result)))
            }
            val last=cases.last()
            val bad=last.copy(pos=last.pos.copyOf().also { it[0]=Float.NaN })
            assertTrue(runCatching { infer(p,bad,mode,transfer) }.isFailure)
            assertEquals("Recover after invalid input",headsExpected.last(),heads(infer(p,last,mode,transfer)))
        }
        save("dagr-interframe-ahead-correctness.json",JSONObject().put("completed",true).put("cases",rows)
            .put("allStagesBitExact",true).put("invalidInputRecovery",true))
    }

    @Test fun rgbAndPositionChangesAndCapacityGrowthMatchFullReference() {
        fastProfile=true
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos");val pol=g.floats("event_polarity");val rgb=rgb()
        fun image(k:Int,subnormal:Boolean=false)=rgb.copy(features=rgb.features.mapIndexed { j,f ->
            if(j!=k)f else f.copy(values=f.values.copyOf().also { v ->
                if(subnormal)v[0]=Float.fromBits(1) else for(i in v.indices)v[i]*=.5f
            }) })
        data class Case(val name:String,val pos:FloatArray,val pol:FloatArray,val rgb:DagrRgbResult)
        fun case(name:String,n:Int,r:DagrRgbResult=rgb)=Case(name,pos.copyOf(n*3),pol.copyOf(n),r)
        val image1=image(1);val image0=image(0);val tiny=image(1,true)
        val cases=listOf(case("first",600),case("grow",1300),case("grow_again",2600),
            case("unchanged",2600),case("feature1_change",2600,image1),case("feature0_change",2600,image0),
            case("old_position_change",2600).let { it.copy(pos=it.pos.copyOf().also { x -> x[0]=.125f }) },
            case("grow_to_6000",6000),case("cpu_fallback",6000,tiny),case("cpu_fallback_append",6500,tiny),
            case("cpu_fallback_unchanged",6500,tiny),case("restore_gpu",6500),
            case("feature2_change",6500,image(2)),case("feature3_change",6500,image(3)),
            case("feature4_change",6500,image(4)),case("shrink",300),case("regrow",6500))
        val expected=ArrayList<String>();val stages=HashMap<String,String>()
        pipeline().use { p -> cases.forEachIndexed { i,c ->
            expected.add(heads(run(p,c.pos,c.pol,c.rgb,observer={ s -> stages["$i/${s.stage}"]=stageHash(s) })))
        } }
        val rows=JSONArray();poolPrefixProfile=true
        pipeline().use { p ->
            p.interframeHostPrefixReuse=true
            cases.forEachIndexed { i,c ->
                p.interframePrefixReuse=i>0
                val r=run(p,c.pos,c.pol,c.rgb,observer={ s ->
                    assertEquals("${c.name}/${s.stage}",stages["$i/${s.stage}"],stageHash(s)) })
                assertEquals(c.name,expected[i],heads(r))
                val pool=DagrGraphNative.poolImagePrefixStats();val block=DagrGraphNative.block1PrefixStats()
                val pm=DagrGraphNative.poolMaxStats()
                val nc=DagrImageNative.block1NativeInputCacheStats()
                if(p.interframeNativeInputCache) {
                    assertEquals(c.pol.size.toLong(),nc[0]);assertEquals(nc[0],nc[1]+nc[2])
                    if(c.name=="unchanged") {assertEquals(2600L,nc[1]);assertEquals(0L,nc[3]);assertEquals(0L,nc[5])}
                    if(c.name in listOf("feature0_change","old_position_change","shrink"))
                        assertEquals("Native input invalidation ${c.name}",0L,nc[1])
                }
                if(p.interframePoolMaxIncremental) {
                    if(c.name=="unchanged") { assertEquals(1L,pm[0]);assertEquals(2600L,pm[1]);assertEquals(0L,pm[2]) }
                    if(c.name.startsWith("cpu_fallback"))assertEquals(0L,pm[0])
                    if(c.name in listOf("feature1_change","feature0_change","old_position_change","restore_gpu","shrink"))
                        assertEquals("Pool MAX invalidation ${c.name}",0L,pm[1])
                }
                if(c.name=="unchanged") {assertEquals(2600L,block[0]);assertEquals(2600L,pool[0])}
                if(c.name in listOf("feature1_change","feature0_change","old_position_change","restore_gpu"))
                    assertEquals("Pool invalidation ${c.name}",0L,pool[0])
                if(c.name.startsWith("cpu_fallback")) assertTrue("Expected CPU arithmetic fallback",r.poolImageStats!!.fallbackReasonMask!=0L)
                rows.put(JSONObject().put("case",c.name).put("blockSaved",block[0]).put("poolSaved",pool[0])
                    .put("hostPrepared",p.interframePreparedNodes).put("fallbackMask",r.poolImageStats?.fallbackReasonMask)
                    .put("layerPruning",p.interframeLayerPruning).put("prunedLayers",p.interframePrunedLayers)
                    .put("onlineRows",p.interframeOnlineRows).put("lastLayerRowStats",if(p.interframeOnlineRows)JSONArray(DagrGraphNative.onlineRowStats().toList()) else JSONObject.NULL)
                    .put("poolMax",p.interframePoolMaxIncremental).put("poolMaxStats",JSONArray(pm.toList()))
                    .put("nativeInputCache",p.interframeNativeInputCache).put("nativeInputCacheStats",JSONArray(nc.toList()))
                    .put("nativeEquality",p.interframeNativeEquality).put("nativeEqualityCalls",p.interframeNativeEqualityCalls))
                if(c.name=="unchanged" && p.interframeNativeEquality)assertTrue(p.interframeNativeEqualityCalls>0)
                if(c.name=="unchanged" && p.interframeLayerPruning)assertEquals("All identical deep layers must prune",4,p.interframePrunedLayers)
                if(c.name=="unchanged" && p.interframeOnlineRows) {
                    val rs=DagrGraphNative.onlineRowStats()
                    assertEquals(0L,rs[3]);assertEquals(0L,rs[4]);assertEquals(0L,rs[7])
                }
            }
            // Valid normalized input that rounds outside the model must throw after
            // preparation starts; the next ordinary call must recover without stale data.
            val bad=cases.last().pos.copyOf().also { it[0]=.9999999f }
            var rejected=false
            try { run(p,bad,cases.last().pol,rgb) } catch(t:IllegalArgumentException) { rejected=true }
            assertTrue("Rounded-outside input must be rejected",rejected)
            assertEquals("Recovery after partial prepare",expected.last(),heads(run(p,cases.last().pos,cases.last().pol,rgb)))
        }
        save("dagr-interframe-mutations.json",JSONObject().put("rows",rows).put("allStagesBitExact",true)
            .put("partialPrepareRecovery",true))
    }
}
