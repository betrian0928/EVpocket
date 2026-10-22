package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

class DagrLiveInterframeTest {
    private val eventSource=EventSourceState(1,true,SensorGeometry(1280,720))
    private val rgbSource=RgbSourceState(2,true,RgbTimestampSource.REALTIME)
    private fun roi()=DagrLiveRoi(CommonViewRoi(2,1,SensorGeometry(2,2),eventSource.geometry!!,
        AlgorithmBox(0f,0f,2f,2f),AlgorithmBox(0f,0f,1280f,720f)),0)

    @Test fun prefixesRetainAllPriorEventsAndOriginalCoordinateBits() {
        val xyp=IntArray(6) { ((20+it) shl 11) or (30 shl 1) or (it%2) }
        val timestamps=IntArray(6){100+it*10000}
        val full=ArrayList<DagrLiveWindow>();val prefixes=ArrayList<DagrLiveWindow>()
        DagrLiveWindowBuilder().also {it.reset(1)}.offer(xyp,timestamps,6,roi(),1,full::add)
        DagrLiveWindowBuilder(prefixPeriodUs=10000).also {it.reset(1)}.offer(xyp,timestamps,6,roi(),1,prefixes::add)
        assertEquals(listOf(10100L,20100L,30100L,40100L,50100L),prefixes.map { it.endUs })
        for((i,p) in prefixes.withIndex()) {
            assertEquals(100L,p.startUs);assertEquals(i+1,p.polarity.size)
            assertArrayEquals(full.single().positions.copyOf((i+1)*3),p.positions,0f)
            assertArrayEquals(full.single().polarity.copyOf(i+1),p.polarity,0f)
            assertTrue(p.positions.indices.filter { it%3==2 }.all { p.positions[it]<(p.endUs-p.startUs)/1e6f })
        }
    }

    @Test fun overflowRejectsSubsequentPrefixesAndNextEpochRecovers() {
        val out=ArrayList<DagrLiveWindow>()
        val b=DagrLiveWindowBuilder(capacity=2,prefixPeriodUs=10000).also {it.reset(1)}
        b.offer(IntArray(6){1},intArrayOf(0,9999,10000,10001,50000,60000),6,roi(),1,out::add)
        assertEquals(listOf(10000L,60000L),out.map {it.endUs})
        assertEquals(1L,b.rejectedWindows)
        assertEquals(2,out[0].polarity.size);assertEquals(1,out[1].polarity.size)
        b.discardPartial()
        b.offer(intArrayOf(1,1),intArrayOf(80000,90000),2,roi(),2,out::add)
        assertEquals(80000L,out.last().startUs);assertEquals(1,out.last().polarity.size)
    }

    @Test fun livePrefixesFreezeOneRgbFrameDespiteLaterDeliveryDelay() {
        val clock=AtomicLong(1_000_000_000L)
        val processed=LinkedBlockingQueue<DagrLiveWork>()
        val inputDone=LinkedBlockingQueue<String>()
        val session=DagrLiveSession({object:DagrLiveInference {
            override fun process(work:DagrLiveWork):DagrLiveResult {
                processed.add(work)
                return DagrLiveResult(RgbDetectionObservation(2,work.frame.timestampNs,RgbTimestampSource.REALTIME,
                    SensorGeometry(2,2),emptyList(),1),AlgorithmFrame("interframe_schedule_test",1,
                    work.window.startUs,work.window.endUs,eventSource.geometry!!,emptyList(),1),1,1,work.window.polarity.size)
            }
            override fun close() {}
        }},{eventSource},{rgbSource},nanoTime=clock::get,captureHostNs={f,_->f.timestampNs},
            logger=inputDone::add,statsLogIntervalNs=0,interframePeriodUs=10000)
        fun frame(t:Long)=OwnedRgbFrame.takeOwnership(ByteArray(12),2,2,2,2,0,0,0,t,RgbTimestampSource.REALTIME,2)
        fun offer(host:Long,vararg ts:Int) {
            clock.set(host);assertTrue(session.offerEvents(IntArray(ts.size){1},ts,ts.size,eventSource))
            assertNotNull(inputDone.poll(5,TimeUnit.SECONDS))
        }
        fun next()=checkNotNull(processed.poll(5,TimeUnit.SECONDS))
        try {
            session.setRoi(roi());val a=frame(clock.get());assertTrue(session.offerRgb(a))
            offer(1_000_000_000L,0)
            assertTrue(processed.isEmpty())
            offer(1_010_000_000L,10000)
            val first=next();assertSame(a,first.frame);assertEquals(10000L,first.window.endUs)
            clock.set(1_015_000_000L);val b=frame(clock.get());assertTrue(session.offerRgb(b))
            // Extra USB delivery delay shifts the later arrival estimate past frame B.
            // The established event epoch must still use frame A and retain old events.
            offer(1_040_000_000L,20000)
            val second=next();assertSame(a,second.frame);assertEquals(20000L,second.window.endUs)
            assertArrayEquals(first.window.positions,second.window.positions.copyOf(first.window.positions.size),0f)
            offer(1_050_000_000L,50000)
            while(processed.poll()!=null) { }
            offer(1_060_000_000L,60000)
            val limit=System.nanoTime()+5_000_000_000L
            var newEpoch:DagrLiveWork?=null
            while(System.nanoTime()<limit && newEpoch==null) {
                val w=processed.poll(100,TimeUnit.MILLISECONDS)
                if(w?.window?.startUs==50000L)newEpoch=w
            }
            assertNotNull(newEpoch);assertSame(b,newEpoch!!.frame);assertEquals(60000L,newEpoch!!.window.endUs)
        } finally {session.close();assertTrue(session.awaitClosed(5,TimeUnit.SECONDS))}
    }
}
