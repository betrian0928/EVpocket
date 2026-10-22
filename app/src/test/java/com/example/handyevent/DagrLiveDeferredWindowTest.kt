package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class DagrLiveDeferredWindowTest {
    private fun roi(generation:Long=1)=DagrLiveRoi(CommonViewRoi(2,generation,
        SensorGeometry(320,215),SensorGeometry(320,215),AlgorithmBox(0f,0f,320f,215f),AlgorithmBox(0f,0f,320f,215f)),0)
    private fun packed(i:Int)=((i%319) shl 11) or (((i*7)%214) shl 1) or (i and 1)
    private fun equal(a:DagrLiveWindow,b:DagrLiveWindow) {
        assertEquals(a.generation,b.generation);assertEquals(a.startUs,b.startUs);assertEquals(a.endUs,b.endUs)
        assertEquals(a.receivedNs,b.receivedNs)
        assertArrayEquals(a.positions.map(Float::toRawBits).toIntArray(),b.positions.map(Float::toRawBits).toIntArray())
        assertArrayEquals(a.polarity.map(Float::toRawBits).toIntArray(),b.polarity.map(Float::toRawBits).toIntArray())
    }

    @Test fun lazyPrefixesOwnTheirDataAcrossAppendResetWrapAndInputMutation() {
        for(capacity in listOf(20,5000)) {
            val full=DagrLiveWindowBuilder(capacity,prefixPeriodUs=10_000,roiLookup=true)
            val lazy=DagrLiveWindowBuilder(capacity,prefixPeriodUs=10_000,roiLookup=true,deferredWindows=true)
            val expected=ArrayList<DagrLiveWindow>();val actual=ArrayList<DagrLiveWindow>()
            fun offer(x:IntArray,t:IntArray,generation:Long) {
                full.offer(x,t,x.size,roi(generation),77,expected::add)
                lazy.offer(x,t,x.size,roi(generation),77,actual::add)
                x.fill(0);t.fill(0) // No input-array borrowing survives offer().
            }
            for(gen in 1L..2L) {
                full.reset(gen);lazy.reset(gen)
                val origin=if(gen==1L)0xffff_ffffL-25_000 else 0L
                repeat(12) { batch ->
                    if(batch==5) {full.discardPartial();lazy.discardPartial()}
                    val t=IntArray(12){(origin+batch*12_000+it*1000).toInt()}
                    if(batch==8)t[4]-=2000 // Timestamp reset must detach the old chunk chain.
                    offer(IntArray(12){packed(batch*12+it)},t,gen)
                }
                offer(intArrayOf(400 shl 11),intArrayOf((origin+200_000).toInt()),gen)
            }
            assertEquals(expected.size,actual.size);assertTrue(actual.isNotEmpty())
            assertTrue(actual.none {it.materialized})
            assertEquals(0L,lazy.deferredStats().getValue("materializedWindows"))
            expected.zip(actual).forEach { (a,b)->equal(a,b) }
            assertEquals(actual.size.toLong(),lazy.deferredStats().getValue("materializedWindows"))
            assertEquals(expected.sumOf {it.polarity.size.toLong()},lazy.deferredStats().getValue("materializedNodes"))
            assertEquals(full.stats().copy(offerNs=0,copyNs=0,emitNs=0),lazy.stats().copy(offerNs=0,copyNs=0,emitNs=0))
        }
    }

    @Test fun droppedPrefixesNeverMaterializeAndConsumerMutationCannotChangeAnotherPrefix() {
        val full=DagrLiveWindowBuilder(5000,prefixPeriodUs=10_000)
        val lazy=DagrLiveWindowBuilder(5000,prefixPeriodUs=10_000,deferredWindows=true)
        full.reset(1);lazy.reset(1)
        val a=ArrayList<DagrLiveWindow>();val b=ArrayList<DagrLiveWindow>()
        val x=IntArray(501){packed(it)};val t=IntArray(501){it*100}
        full.offer(x,t,x.size,roi(),5,a::add);lazy.offer(x,t,x.size,roi(),5,b::add)
        assertEquals(5,b.size)
        equal(a.first(),b.first())
        b.first().positions.fill(-99f);b.first().polarity.fill(0f)
        equal(a.last(),b.last())
        assertEquals(2L,lazy.deferredStats().getValue("materializedWindows"))
        assertTrue(b.subList(1,4).none {it.materialized})
        assertEquals(500L,lazy.deferredStats().getValue("sealedNodes"))
    }

    @Test fun concurrentFirstAccessPublishesOneCompleteArrayPair() {
        val builder=DagrLiveWindowBuilder(2000,prefixPeriodUs=10_000,deferredWindows=true).also {it.reset(1)}
        val out=ArrayList<DagrLiveWindow>()
        builder.offer(IntArray(201){packed(it)},IntArray(201){it*100},201,roi(),9,out::add)
        val window=out.last();assertFalse(window.materialized)
        val pool=Executors.newFixedThreadPool(8);val start=CountDownLatch(1)
        try {
            val jobs=(0 until 16).map {pool.submit<Pair<FloatArray,FloatArray>> {start.await();window.positions to window.polarity}}
            start.countDown()
            val values=jobs.map {it.get(5,TimeUnit.SECONDS)}
            for(v in values) {assertSame(values.first().first,v.first);assertSame(values.first().second,v.second)}
            assertEquals(200,values.first().second.size)
            assertEquals(1L,builder.deferredStats().getValue("materializedWindows"))
        } finally {pool.shutdownNow();assertTrue(pool.awaitTermination(5,TimeUnit.SECONDS))}
    }
}
