package com.example.handyevent

import android.app.ActivityManager
import android.content.pm.ApplicationInfo
import android.os.*
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
class DagrPoolPrepareComboDeviceTest {
    private val instrumentation get()=InstrumentationRegistry.getInstrumentation()
    private val context get()=instrumentation.targetContext
    private val power get()=context.getSystemService(PowerManager::class.java)
    private val expected="f34caee87e937f2b0413e79f6d59675cea187fb9985417c9918e8d71185bf875"
    private fun bytes(values:List<FloatArray>)=ByteBuffer.allocate(values.sumOf { it.size }*4)
        .order(ByteOrder.LITTLE_ENDIAN).also { b -> values.forEach { v -> v.forEach { b.putFloat(it) } } }.array()
    private fun heads(r:DagrEventResult)=bytes(r.heads.flatMap { listOf(it.cls,it.reg,it.obj) })
    private fun sha(b:ByteArray)=MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it.toInt() and 255) }
    private data class Input(val pos:FloatArray,val pol:FloatArray,val rgb:DagrRgbResult)
    private fun input():Input {
        val root=File(context.filesDir,"dagr-rgb")
        val e=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val r=DagrGolden("golden_rgb_dsec0",File(root,"golden_rgb_dsec0"))
        val maps=(0..4).map { i -> val s=r.shape("feature_$i"); DagrFeatureMap(s[1],s[2],s[3],r.floats("feature_$i")) }
        return Input(e.floats("event_pos"),e.floats("event_polarity"),DagrRgbResult(maps,emptyList(),0L,0L,0L,0L))
    }
    private fun pipeline()=DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
        residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
        nativeBlockInput=true,nativeBlockBridge=true,deepPackedEpilogueLanes=128)
    private fun state():JSONObject {
        val info=ActivityManager.RunningAppProcessInfo();ActivityManager.getMyMemoryState(info)
        return JSONObject().put("importance",info.importance).put("resumed",DagrBenchmarkActivity.resumed)
            .put("epoch",DagrBenchmarkActivity.lifecycleEpoch).put("interactive",power.isInteractive)
            .put("thermal",power.currentThermalStatus).put("tid",Process.myTid()).put("nice",Process.getThreadPriority(Process.myTid()))
    }
    private fun checkState(s:JSONObject) { check(s.getInt("importance")==100 && s.getBoolean("resumed") &&
        s.getBoolean("interactive") && s.getInt("thermal")<3) }
    private fun infer(p:DagrEventPipeline,x:Input,mode:Int,observer:((DagrEventStageOutput)->Unit)?=null)=
        p.run(x.pos,x.pol,x.rgb,block1StaticChannelsMode=true,layer2ShaderMode=6,
            deepPackedEpilogueMode=128,poolPrepareAheadMode=if(mode>=2) 2 else 0,
            vectorizedBlockValidationMode=(mode and 1)!=0,validatedPoolHandoffMode=(mode and 1)!=0,
            residentPoolEventsMode=(mode and 1)!=0,nativeEventValidationMode=(mode and 1)!=0,
            observer=observer)
    private fun reuseUsage()=LongArray(13).also { check(DagrGraphNative.readFollowThroughUsage(it)) }
    private fun output(label:String)=File(requireNotNull(context.getExternalFilesDir(null)),"dagr-combo-$label.json")

    @Test fun correctnessAndInvalidation() {
        val report=JSONObject().put("schemaVersion",2).put("completed",false).put("cases",JSONArray())
        val file=output("correctness")
        try {
            ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
                instrumentation.waitForIdleSync();val initial=state();checkState(initial)
                val full=input()
                pipeline().use { p ->
                    data class Capture(val result:DagrEventResult,val stages:List<DagrEventStageOutput>,val raw:IntArray,val counts:IntArray,val usage:LongArray)
                    fun capture(n:Int,mode:Int,mutation:String="none"):Capture {
                        checkState(state())
                        val maps=full.rgb.features.map { it.copy(values=it.values.copyOf()) }
                        val x=Input(full.pos.copyOf(n*3),full.pol.copyOf(n),full.rgb.copy(features=maps))
                        if(mutation=="subnormal") maps[1].values[0]=Float.fromBits(1)
                        val stages=mutableListOf<DagrEventStageOutput>();val raw=IntArray(n*16*2);val counts=IntArray(n)
                        val before=DagrGraphNative.poolPrepareAheadStats()
                        val result=infer(p,x,mode) { s ->
                            stages.add(s.copy(values=s.values.copyOf(),positions=s.positions.copyOf(),edges=s.edges?.copyOf(),clusterCounts=s.clusterCounts?.copyOf()))
                            if(s.stage=="block1") {
                                check(DagrGraphNative.copyGraphRaw(n,raw,counts))
                                if(mutation=="feature_changed") maps[1].values[0]=java.lang.Math.nextUp(maps[1].values[0])
                                if(mutation=="position_changed") x.pos[2]=java.lang.Math.nextUp(x.pos[2])
                            }
                        }
                        val after=DagrGraphNative.poolPrepareAheadStats()
                        return Capture(result,stages,raw,counts,LongArray(5) { after[it]-before[it] })
                    }
                    fun compare(n:Int,mutation:String) {
                        val baseline=capture(n,0,mutation)
                        for(mode in 1..3) {
                            val candidate=capture(n,mode,mutation)
                            check(heads(baseline.result).contentEquals(heads(candidate.result))) { "head bits: n=$n mode=$mode $mutation" }
                            check(baseline.raw.contentEquals(candidate.raw) && baseline.counts.contentEquals(candidate.counts))
                            check(baseline.stages.size==candidate.stages.size)
                            for((a,b) in baseline.stages.zip(candidate.stages)) {
                                check(a.stage==b.stage && a.nodeCount==b.nodeCount && a.edgeCount==b.edgeCount)
                                check(bytes(listOf(a.values)).contentEquals(bytes(listOf(b.values)))) { "stage bits: ${a.stage}" }
                                check(a.edges.contentEquals(b.edges) && a.clusterCounts.contentEquals(b.clusterCounts))
                                check(a.positions.size==b.positions.size)
                                check(a.positions.indices.all { abs(a.positions[it]-b.positions[it])<=1e-4f })
                            }
                            val mismatch=mutation.endsWith("_changed")
                            val hasAhead=mode>=2
                            check(candidate.usage.contentEquals(if(hasAhead) longArrayOf(1,1,if(mismatch) 0 else 1,if(mismatch) 1 else 0,0) else LongArray(5))) { "usage ${candidate.usage.contentToString()}" }
                            report.getJSONArray("cases").put(JSONObject().put("nodes",n).put("mode",mode).put("mutation",mutation)
                                .put("headSha256",sha(heads(candidate.result))).put("usage",JSONArray(candidate.usage)).put("passed",true))
                            file.writeText(report.toString(2))
                        }
                    }
                    for(n in listOf(1,31,257,70773,31)) compare(n,"none")
                    for(m in listOf("subnormal","feature_changed","position_changed")) compare(257,m)
                    // Failure then a valid call must not consume stale preparation.
                    for(mode in 0..3) {
                        val bad=full.pos.copyOf(3).also { it[0]=Float.NaN }
                        check(runCatching { infer(p,Input(bad,full.pol.copyOf(1),full.rgb),mode) }.isFailure)
                    }
                    compare(31,"none")
                }
                val last=state();checkState(last);check(initial.getLong("epoch")==last.getLong("epoch"))
                report.put("foregroundBefore",initial).put("foregroundAfter",last)
            }
            report.put("completed",true).put("allHeadsAndGraphsExact",true).put("positionTolerance",1e-4)
        } catch(t:Throwable) { report.put("failure",t.stackTraceToString());throw t }
        finally { file.writeText(report.toString(2)) }
    }

    @Test fun foregroundScheduleBlocks() {
        val args=InstrumentationRegistry.getArguments();val label=args.getString("dagrComboLabel") ?: "run"
        require(Regex("[a-z0-9_-]+").matches(label))
        val order=(args.getString("dagrComboOrder") ?: "0,1,3,2").split(',').map { it.toInt() }
        require(order.size==4 && order.sorted()==listOf(0,1,2,3))
        val warm=(args.getString("dagrComboWarmups") ?: "6").toInt();val count=(args.getString("dagrComboSamples") ?: "20").toInt()
        require(warm in 1..50 && count in 1..100)
        val trace=(args.getString("dagrComboTrace") ?: "false").toBooleanStrict()
        val blocks=JSONArray();val file=output(label)
        val report=JSONObject().put("schemaVersion",2).put("completed",false).put("label",label).put("blocks",blocks)
            .put("productionPerformanceAccepted",false).put("order",JSONArray(order)).put("warmupsPerBlock",warm).put("samplesPerBlock",count)
            .put("debuggable",context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
            .put("traceEnabled",trace).put("pid",Process.myPid()).put("tid",Process.myTid())
            .put("minimumPeriodNs",50_000_000L).put("modeNames",JSONArray(listOf("baseline","checked_cpu_handoff","overlap_prepare","combined")))
            .put("scope","Same full 70773-node event task and saved RGB maps. Original affinity, no ADPF or system policy changes. Four-way comparison: CPU flags use NEON block finite scan, checked resident pool handoff, resident events and native event validation. Overlap uses the exact preparation tested in schema 1. Checks and algorithms preserved. Head checks/JSON outside timed run.")
        try {
            check(!report.getBoolean("debuggable") && !Debug.isDebuggerConnected())
            val x=input();check(x.pol.size==70773)
            report.put("nodes",x.pol.size).put("positionsSha256",sha(bytes(listOf(x.pos))))
                .put("polaritySha256",sha(bytes(listOf(x.pol)))).put("rgbFeatureSha256",JSONArray(x.rgb.features.map { sha(bytes(listOf(it.values))) }))
            ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
                instrumentation.waitForIdleSync();checkState(state())
                pipeline().use { p ->
                    val reference=heads(infer(p,x,0));check(sha(reference)==expected)
                    repeat(20) { checkState(state());infer(p,x,0) }
                    for((index,mode) in order.withIndex()) {
                        val block=JSONObject().put("index",index).put("mode",mode).put("completed",false).put("samples",JSONArray())
                        blocks.put(block);file.writeText(report.toString(2))
                        val first=state();checkState(first);block.put("foregroundBefore",first)
                        val results=arrayOfNulls<DagrEventResult>(warm+count)
                        val times=Array(warm+count) { LongArray(7) };val usage=Array(warm+count) { LongArray(10) }
                        val reuseBefore=reuseUsage();block.put("reuseBefore",JSONArray(reuseBefore))
                        val usageBefore=DagrGraphNative.poolPrepareAheadStats();block.put("usageBefore",JSONArray(usageBefore))
                        for(i in results.indices) {
                            val c=times[i];c[0]=power.currentThermalStatus.toLong();check(c[0]<3)
                            if(trace) Trace.beginSection("DAGR_combo_${mode}_${index}_$i")
                            try {
                                val cpu=Debug.threadCpuTimeNanos();c[1]=SystemClock.uptimeNanos()
                                results[i]=infer(p,x,mode)
                                c[2]=SystemClock.uptimeNanos();c[3]=Debug.threadCpuTimeNanos()-cpu
                            } finally { if(trace) Trace.endSection() }
                            usage[i]=DagrGraphNative.poolPrepareAheadStats()
                            c[4]=power.currentThermalStatus.toLong();check(c[4]<3)
                            val remaining=50_000_000L-(SystemClock.uptimeNanos()-c[1])
                            if(remaining>0) Thread.sleep(remaining/1_000_000L,(remaining%1_000_000L).toInt())
                            c[5]=SystemClock.uptimeNanos()
                        }
                        val last=state();checkState(last);check(first.getLong("epoch")==last.getLong("epoch"))
                        block.put("foregroundAfter",last)
                        val reuseAfter=reuseUsage();block.put("reuseAfter",JSONArray(reuseAfter))
                        for(k in listOf(3,5)) check(reuseAfter[k]-reuseBefore[k]==if((mode and 1)!=0) (warm+count).toLong() else 0L)
                        for(i in results.indices) {
                            val r=requireNotNull(results[i]);val c=times[i]
                            check(heads(r).contentEquals(reference) && r.observerNs==0L)
                            if(i>0) check(r.heads.first().cls !== requireNotNull(results[i-1]).heads.first().cls)
                            val before=if(i==0) usageBefore else usage[i-1]
                            check((0..4).all { usage[i][it]-before[it]==if(mode>=2 && it<=2) 1L else 0L })
                            if(mode>=2) check(usage[i][7]==70773L && usage[i][9]==2L)
                            block.getJSONArray("samples").put(JSONObject().put("index",i).put("warmup",i<warm).put("startNs",c[1]).put("endNs",c[2])
                                .put("callerWallNs",c[2]-c[1]).put("threadCpuNs",c[3]).put("gpuNs",r.gpuNs).put("pipelineWallNs",r.wallNs)
                                .put("thermalBefore",c[0]).put("thermalAfter",c[4]).put("cycleNs",c[5]-c[1]).put("usage",JSONArray(usage[i]))
                                .put("stages",JSONArray(r.timings.map { t -> JSONObject().put("name",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs)
                                    .put("prepareNs",t.prepareNs).put("readbackNs",t.readbackNs) })))
                        }
                        block.put("completed",true).put("allHeadsBitExact",true).put("headSha256",expected)
                        file.writeText(report.toString(2))
                    }
                    File(file.parentFile,"dagr-combo-$label-heads.bin").writeBytes(reference)
                }
            }
            report.put("completed",true).put("headSha256",expected)
        } catch(t:Throwable) { report.put("failure",t.stackTraceToString());throw t }
        finally { file.writeText(report.toString(2)) }
    }
}
