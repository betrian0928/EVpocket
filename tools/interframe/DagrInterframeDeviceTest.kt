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
            case("cpu_fallback_unchanged",6500,tiny),case("restore_gpu",6500))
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
                if(c.name=="unchanged") {assertEquals(2600L,block[0]);assertEquals(2600L,pool[0])}
                if(c.name in listOf("feature1_change","feature0_change","old_position_change","restore_gpu"))
                    assertEquals("Pool invalidation ${c.name}",0L,pool[0])
                if(c.name.startsWith("cpu_fallback")) assertTrue("Expected CPU arithmetic fallback",r.poolImageStats!!.fallbackReasonMask!=0L)
                rows.put(JSONObject().put("case",c.name).put("blockSaved",block[0]).put("poolSaved",pool[0])
                    .put("hostPrepared",p.interframePreparedNodes).put("fallbackMask",r.poolImageStats?.fallbackReasonMask))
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
