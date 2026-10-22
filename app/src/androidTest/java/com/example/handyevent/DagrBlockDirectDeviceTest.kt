package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.File
import androidx.test.platform.app.InstrumentationRegistry

@RunWith(AndroidJUnit4::class)
class DagrBlockDirectDeviceTest {
    private fun buffer(bytes:Int)=ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
    @Test fun nativePackingMatchesReferenceBitsAndPreservesCapacityTails() {
        val maxN=150000
        val packed=buffer((maxN*19+31)*4); val integers=buffer((maxN*3+31)*4)
        val out=packed.asFloatBuffer(); val pInt=integers.asIntBuffer()
        val feature=FloatArray(16*108*160) { (it%211-105)/23f }
        for(n in listOf(150000,0,1,399,9999,89858)) {
            feature.indices.forEach { feature[it]*=-.75f }
            val pos=FloatArray(n*3) { i -> when(i%3) {
                0 -> if(i%2==0) (i/3%320)/320f else (i/3%31999)/32000f
                1 -> if(i%2==0) (i/3%215)/215f else (i/3%21499)/21500f
                else -> (i/3%50000)/1e6f
            } }
            val pol=FloatArray(n) { if(it%2==0) 1f else -1f }
            val ref=FloatArray(n*19); val expectedInt=IntArray(n*3)
            DagrImageNative.sampleAlignedInto(feature,16,108,160,pos,215,320,null,0,ref,19,1)
            for(i in 0 until n) {
                ref[19*i]=pol[i]; ref[19*i+17]=pos[3*i]; ref[19*i+18]=pos[3*i+1]
                expectedInt[3*i]=(pos[3*i]*320+1e-3f).toInt()
                expectedInt[3*i+1]=(pos[3*i+1]*215+1e-3f).toInt()
                expectedInt[3*i+2]=(pos[3*i+2]*1000000+1e-3f).toInt()
            }
            for(fused in listOf(false,true)) {
                for(i in 0 until out.capacity()) out.put(i,Float.fromBits(0x7fc11223))
                for(i in 0 until pInt.capacity()) pInt.put(i,-12345)
                DagrImageNative.prepareBlock1Direct(feature,pos,pol,packed,integers,fused)
                for(i in ref.indices) assertEquals("n=$n fused=$fused packed $i",ref[i].toRawBits(),out.get(i).toRawBits())
                for(i in expectedInt.indices) assertEquals("n=$n fused=$fused position $i",expectedInt[i],pInt.get(i))
                for(i in ref.size until out.capacity()) assertEquals(0x7fc11223,out.get(i).toRawBits())
                for(i in expectedInt.size until pInt.capacity()) assertEquals(-12345,pInt.get(i))
            }
        }
    }

    @Test fun fusedPreparationRetainsValidationAndRoundedBoundaryWrites() {
        val base=FloatArray(16*108*160) { (it%17-8)/16f }
        val positions=floatArrayOf(-0f,Float.MIN_VALUE,0f, .5f,.25f,1f, 319/320f,214/215f,.05f)
        val polarity=floatArrayOf(-1f,1f,-1f)
        data class Output(val error:String?, val packed:IntArray, val positions:IntArray)
        fun invoke(f:FloatArray,p:FloatArray,pol:FloatArray,fused:Boolean):Output {
            val packed=buffer((p.size/3*19+7)*4); val ints=buffer((p.size+7)*4)
            val a=packed.asIntBuffer(); val b=ints.asIntBuffer()
            for(i in 0 until a.capacity()) a.put(i,0x7fc11223)
            for(i in 0 until b.capacity()) b.put(i,-12345)
            val error=try { DagrImageNative.prepareBlock1Direct(f,p,pol,packed,ints,fused); null }
                catch(e:IllegalArgumentException) { e.message }
            return Output(error,IntArray(a.capacity()) { a.get(it) },IntArray(b.capacity()) { b.get(it) })
        }
        fun compare(f:FloatArray,p:FloatArray,pol:FloatArray,invalid:Boolean,untouched:Boolean=false) {
            val beforeF=f.map { it.toRawBits() }; val beforeP=p.map { it.toRawBits() }; val beforePol=pol.map { it.toRawBits() }
            val reference=invoke(f,p,pol,false); val candidate=invoke(f,p,pol,true)
            assertEquals(invalid,reference.error!=null)
            assertEquals(reference.error,candidate.error)
            assertArrayEquals(reference.packed,candidate.packed)
            assertArrayEquals(reference.positions,candidate.positions)
            if(untouched) {
                assertTrue(candidate.packed.all { it==0x7fc11223 })
                assertTrue(candidate.positions.all { it == -12345 })
            }
            assertEquals(beforeF,f.map { it.toRawBits() }); assertEquals(beforeP,p.map { it.toRawBits() }); assertEquals(beforePol,pol.map { it.toRawBits() })
        }
        compare(base,positions,polarity,false)
        // Finite subnormals, signed zero and extreme magnitudes must not be filtered or clamped.
        val extreme=floatArrayOf(-0f,0f,Float.MIN_VALUE,-Float.MIN_VALUE,Float.MAX_VALUE,-Float.MAX_VALUE)
        compare(FloatArray(base.size) { extreme[it%extreme.size] },positions,polarity,false)
        for(value in listOf(Float.NaN,Float.POSITIVE_INFINITY,Float.NEGATIVE_INFINITY)) {
            for(index in listOf(0,base.lastIndex)) {
                val f=base.copyOf().also { it[index]=value }
                compare(f,positions,polarity,true,true)
                compare(f,FloatArray(0),FloatArray(0),true,true)
            }
            for(index in positions.indices) compare(base,positions.copyOf().also { it[index]=value },polarity,true,true)
            compare(base,positions,polarity.copyOf().also { it[it.lastIndex]=value },true,true)
        }
        compare(base,positions.copyOf().also { it[it.lastIndex]=-Float.MIN_VALUE },polarity,true,true)
        compare(base,positions,polarity.copyOf().also { it[it.lastIndex]=0f },true,true)
        // Values below 1 can still round to width/height. Match the original failure's
        // complete sampled image plus packed prefix, including untouched metadata after it.
        for(node in 0..2) for(axis in 0..1) {
            compare(base,positions.copyOf().also { it[node*3+axis]=Float.fromBits(0x3f7fffff) },polarity,true)
        }
    }
    @Test fun invalidAndAliasedDirectOutputsAreRejected() {
        val f=FloatArray(16*108*160){.25f}; val p=floatArrayOf(.5f,.5f,.001f); val pol=floatArrayOf(1f)
        fun rejects(block:()->Unit) { try { block(); fail("Expected rejection") } catch(_:IllegalArgumentException) {} }
        rejects { DagrImageNative.prepareBlock1Direct(f,p,pol,buffer(75),buffer(12)) }
        rejects { DagrImageNative.prepareBlock1Direct(f,p,pol,ByteBuffer.allocate(76),buffer(12)) }
        rejects { DagrImageNative.prepareBlock1Direct(f,p,pol,buffer(76).asReadOnlyBuffer().order(ByteOrder.nativeOrder()),buffer(12)) }
        val shared=buffer(128); val slice=shared.duplicate().apply { position(4) }.slice().order(ByteOrder.nativeOrder())
        rejects { DagrImageNative.prepareBlock1Direct(f,p,pol,shared,slice) }
        rejects { DagrImageNative.prepareBlock1Direct(f,floatArrayOf(1f,.5f,0f),pol,buffer(76),buffer(12)) }
        f[0]=Float.NaN
        rejects { DagrImageNative.prepareBlock1Direct(f,p,pol,buffer(76),buffer(12)) }
    }

    @Test fun fullPipelineSurvivesGrowthEmptyWindowsFallbackAndSingleUseHandoff() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val root=File(context.filesDir,"dagr-rgb")
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val fullPos=g.floats("event_pos"); val fullPol=g.floats("event_polarity")
        DagrQnnEnvironment.prepare(context)
        val rgb=DagrRgbRunner(File(root,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(g.floats("image")) }
        fun bits(a:FloatArray,b:FloatArray) { assertEquals(a.size,b.size); a.indices.forEach { i-> if(a[i].toRawBits()!=b[i].toRawBits()) fail("Different feature bits at $i") } }
        val pipeline=DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true)
        pipeline.use {
            for(n in listOf(1000,0,1,20000,fullPol.size,1000,fullPol.size)) {
                val pos=fullPos.copyOf(n*3); val pol=fullPol.copyOf(n)
                val ref=linkedMapOf<String,DagrEventStageOutput>()
                val a=pipeline.run(pos,pol,rgb) { s->ref[s.stage]=s.copy(values=s.values.copyOf(),positions=s.positions.copyOf(),edges=s.edges?.copyOf(),clusterCounts=s.clusterCounts?.copyOf()) }
                val b=pipeline.run(pos,pol,rgb,nativeBlockInputMode=true,nativeBlockBridgeMode=true,residentPoolOutputRegionMode=true) { s->
                    val r=ref.getValue(s.stage); bits(r.values,s.values)
                    assertArrayEquals(r.positions,s.positions,1e-6f); assertArrayEquals(r.edges,s.edges); assertArrayEquals(r.clusterCounts,s.clusterCounts)
                    if(s.stage=="block1") {
                        assertFalse(DagrGraphNative.copyResidentBlock1(n+1,FloatArray((n+1)*16)))
                        val observed=FloatArray(n*16)
                        assertTrue(DagrGraphNative.copyResidentBlock1(n,observed)); bits(s.values,observed)
                    }
                    if(s.stage=="pool1") assertFalse("Handoff must be consumed",DagrGraphNative.copyResidentBlock1(n,FloatArray(n*16)))
                }
                a.heads.zip(b.heads).forEach { (x,y)->bits(x.cls,y.cls);bits(x.reg,y.reg);bits(x.obj,y.obj) }
                assertTrue(pipeline.directBlockBytes<=150000L*22*4)
            }
            val altered=rgb.features.mapIndexed { i,f -> if(i==1) f.copy(values=f.values.copyOf().also { it[0]=Float.MIN_VALUE }) else f }
            val fallback=rgb.copy(features=altered)
            val pos=fullPos.copyOf(3000); val pol=fullPol.copyOf(1000)
            val a=pipeline.run(pos,pol,fallback)
            val b=pipeline.run(pos,pol,fallback,nativeBlockInputMode=true,nativeBlockBridgeMode=true,residentPoolOutputRegionMode=true)
            assertEquals(false,b.poolImageStats!!.gpuUsed)
            a.heads.zip(b.heads).forEach { (x,y)->bits(x.cls,y.cls);bits(x.reg,y.reg);bits(x.obj,y.obj) }
        }
        assertEquals(0L,pipeline.directBlockBytes)
    }
}
