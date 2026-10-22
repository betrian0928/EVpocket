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
class DagrBlockPixelCacheDeviceTest {
    private fun prepare(feature:FloatArray,pos:FloatArray,pol:FloatArray,packed:ByteBuffer,ints:ByteBuffer,
                        specialized:Boolean=true) = DagrImageNative.prepareBlock1Direct(
        feature,pos,pol,packed,ints,pixelCache=specialized)

    private fun buffer(bytes:Int)=ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())
    @Test fun nativePackingMatchesReferenceBitsAndPreservesCapacityTails() {
        val maxN=150000
        val packed=buffer((maxN*19+31)*4); val integers=buffer((maxN*3+31)*4)
        val out=packed.asFloatBuffer(); val pInt=integers.asIntBuffer()
        val feature=FloatArray(16*108*160) { (it%211-105)/23f }
        for(n in listOf(150000,0,1,399,8191,8192,8193,16000,89858)) {
            feature.indices.forEach { feature[it]*=-.75f }
            val pos=FloatArray(n*3) { i -> when(i%3) {
                0 -> if(i/3%5!=4) (i/3%31)/320f else (i/3%31999)/32000f
                1 -> if(i/3%5!=4) (i/3%19)/215f else (i/3%21499)/21500f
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
            for(specialized in listOf(false,true)) {
                for(i in 0 until out.capacity()) out.put(i,Float.fromBits(0x7fc11223))
                for(i in 0 until pInt.capacity()) pInt.put(i,-12345)
                val before=DagrImageNative.block1PixelCacheStats()
                prepare(feature,pos,pol,packed,integers,specialized)
                val after=DagrImageNative.block1PixelCacheStats();val delta=LongArray(4) { after[it]-before[it] }
                assertEquals(if(specialized && n>=8192)1L else 0L,delta[0])
                assertEquals(if(specialized && n>=8192)n.toLong() else 0L,delta.drop(1).sum())
                if(specialized && n>=8192)assertTrue(delta[1]>0 && delta[2]>0 && delta[3]>0)
                for(i in ref.indices) assertEquals("n=$n specialized=$specialized packed $i",ref[i].toRawBits(),out.get(i).toRawBits())
                for(i in expectedInt.indices) assertEquals("n=$n specialized=$specialized position $i",expectedInt[i],pInt.get(i))
                for(i in ref.size until out.capacity()) assertEquals(0x7fc11223,out.get(i).toRawBits())
                for(i in expectedInt.size until pInt.capacity()) assertEquals(-12345,pInt.get(i))
            }
        }
    }

    @Test fun specializedPreparationRetainsValidationAndRoundedBoundaryWrites() {
        val base=FloatArray(16*108*160) { (it%17-8)/16f }
        val positions=floatArrayOf(-0f,Float.MIN_VALUE,0f, .5f,.25f,1f, 319/320f,214/215f,.05f)
        val polarity=floatArrayOf(-1f,1f,-1f)
        data class Output(val error:String?, val packed:IntArray, val positions:IntArray)
        fun invoke(f:FloatArray,p:FloatArray,pol:FloatArray,specialized:Boolean):Output {
            val packed=buffer((p.size/3*19+7)*4); val ints=buffer((p.size+7)*4)
            val a=packed.asIntBuffer(); val b=ints.asIntBuffer()
            for(i in 0 until a.capacity()) a.put(i,0x7fc11223)
            for(i in 0 until b.capacity()) b.put(i,-12345)
            val error=try { prepare(f,p,pol,packed,ints,specialized); null }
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
        val many=FloatArray(8192*3) { i -> when(i%3) { 0 -> .5f;1 -> .25f;else -> .01f } }
        val manyPol=FloatArray(8192) { 1f }
        compare(base,many,manyPol,false)
        for(node in listOf(0,8191)) for(axis in 0..1)
            compare(base,many.copyOf().also { it[node*3+axis]=Float.fromBits(0x3f7fffff) },manyPol,true)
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
        rejects { prepare(f,p,pol,buffer(75),buffer(12)) }
        rejects { prepare(f,p,pol,ByteBuffer.allocate(76),buffer(12)) }
        rejects { prepare(f,p,pol,buffer(76).asReadOnlyBuffer().order(ByteOrder.nativeOrder()),buffer(12)) }
        val shared=buffer(128); val slice=shared.duplicate().apply { position(4) }.slice().order(ByteOrder.nativeOrder())
        rejects { prepare(f,p,pol,shared,slice) }
        rejects { prepare(f,floatArrayOf(1f,.5f,0f),pol,buffer(76),buffer(12)) }
        f[0]=Float.NaN
        rejects { prepare(f,p,pol,buffer(76),buffer(12)) }
    }

}
