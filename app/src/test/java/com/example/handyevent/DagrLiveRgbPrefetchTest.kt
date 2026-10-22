package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class DagrLiveRgbPrefetchTest {
    private class Fixture(private val blockEvent:Boolean=false,private val blockRgb:Boolean=false,
        private val knownEventClock:Boolean=false,private val readyRgbEvents:Boolean=false,
        private val blockSecondRgb:Boolean=false):AutoCloseable {
        val clock=AtomicLong(1_000_000_000L)
        val timer=DagrLiveCooldownTest.Timer(clock)
        val allowed=AtomicBoolean(true)
        val events=EventSourceState(1,true,SensorGeometry(1280,720))
        val images=RgbSourceState(2,true,RgbTimestampSource.REALTIME)
        val prepared=java.util.concurrent.CopyOnWriteArrayList<OwnedRgbFrame>()
        val eventStages=LinkedBlockingQueue<DagrLiveRgbStage>()
        val eventRelease=CountDownLatch(if(blockEvent)1 else 0)
        val rgbStarted=CountDownLatch(1)
        val rgbRelease=CountDownLatch(if(blockRgb)1 else 0)
        val secondRgbStarted=CountDownLatch(1)
        val secondRgbRelease=CountDownLatch(if(blockSecondRgb)1 else 0)
        val inputDone=LinkedBlockingQueue<String>()
        val rgbPublished=LinkedBlockingQueue<Long>()
        val eventPublished=LinkedBlockingQueue<Long>()
        val session=DagrLiveSession({object:DagrLiveRgbPrefetchInference {
            override fun prepareRgbFrame(frame:OwnedRgbFrame,roi:DagrLiveRoi):DagrLiveRgbFrameStage {
                prepared.add(frame)
                if(prepared.size==1) {rgbStarted.countDown();check(rgbRelease.await(5,TimeUnit.SECONDS))}
                if(prepared.size==2) {secondRgbStarted.countDown();check(secondRgbRelease.await(5,TimeUnit.SECONDS))}
                val input=DagrImageInput(FloatArray(0),DagrImageTransform.fromFrame(frame,DagrImageRoi(0,0,2,2),320,215),
                    frame.timestampNs,frame.timestampSource,0)
                val observation=RgbDetectionObservation(2,frame.timestampNs,frame.timestampSource,SensorGeometry(2,2),emptyList(),1)
                return DagrLiveRgbFrameStage(frame,roi,input,DagrRgbResult(emptyList(),emptyList(),0,0,0,0),observation,clock.get())
            }
            override fun prepareRgb(work:DagrLiveWork):DagrLiveRgbStage = error("Prefetch mode must reuse a prepared frame")
            override fun processEvents(stage:DagrLiveRgbStage):DagrLiveResult {
                eventStages.add(stage);check(eventRelease.await(5,TimeUnit.SECONDS))
                val w=stage.work
                return DagrLiveResult(RgbDetectionObservation(2,w.frame.timestampNs,w.frame.timestampSource,SensorGeometry(2,2),emptyList(),1),
                    AlgorithmFrame("prefetch_fake_event",1,w.window.startUs,w.window.endUs,events.geometry!!,emptyList(),1),1,1,w.window.polarity.size)
            }
            override fun close() {}
        }},{events},{images},canProcess=allowed::get,nanoTime=clock::get,captureHostNs={f,_->f.timestampNs},
            rgbWorker=timer,logger=inputDone::add,statsLogIntervalNs=0,interframePeriodUs=10000,prefetchRgb=true,
            eventStartHostNs={w->if(knownEventClock)1_000_000_000L+w.startUs*1000L else null},
            onRgbPublished={_,t->rgbPublished.add(t)},onEventPublished={_,t->eventPublished.add(t)},readyRgbEvents=readyRgbEvents)
        init {session.setRoi(DagrLiveRoi(CommonViewRoi(2,1,SensorGeometry(2,2),events.geometry!!,
            AlgorithmBox(0f,0f,2f,2f),AlgorithmBox(0f,0f,1280f,720f)),0))}
        fun image(t:Long):OwnedRgbFrame {
            clock.set(t)
            return OwnedRgbFrame.takeOwnership(ByteArray(12),2,2,2,2,0,0,0,t,RgbTimestampSource.REALTIME,2)
                .also {assertTrue(session.offerRgb(it))}
        }
        fun batch(host:Long,vararg t:Int) {
            clock.set(host);assertTrue(session.offerEvents(IntArray(t.size){1},t,t.size,events))
            assertNotNull(inputDone.poll(5,TimeUnit.SECONDS))
        }
        fun nextWake():DagrLiveCooldownTest.Timer.Wake {
            val end=System.nanoTime()+5_000_000_000L
            while(System.nanoTime()<end) {
                val w=timer.wakes.poll(100,TimeUnit.MILLISECONDS) ?: continue
                if(!w.isCancelled)return w
            }
            error("No active prefetch wake")
        }
        fun fire()=timer.fire(nextWake())
        fun completed(n:Long) {
            val end=System.nanoTime()+5_000_000_000L
            while(session.inputStats().windowsProcessed<n && System.nanoTime()<end)Thread.sleep(2)
            assertEquals(n,session.inputStats().windowsProcessed)
        }
        override fun close() {eventRelease.countDown();rgbRelease.countDown();secondRgbRelease.countDown();session.close();assertTrue(session.awaitClosed(5,TimeUnit.SECONDS));timer.shutdownNow()}
    }

    @Test fun rgbPublishesWithoutAnyEventsAndFasterCameraFramesCoalesce() {
        Fixture().use { f ->
            val a=f.image(1_000_000_000L);f.fire()
            assertEquals(listOf(a),f.prepared.toList())
            assertEquals(a.timestampNs,f.session.snapshot().rgb!!.timestampNs)
            assertNull("RGB detection must not fabricate an event frame",f.session.snapshot().event)
            assertEquals(0L,f.session.inputStats().windowsProcessed)
            assertEquals(1_000_000_000L,f.rgbPublished.poll(5,TimeUnit.SECONDS))
            f.image(1_010_000_000L);val old=f.nextWake()
            val c=f.image(1_020_000_000L)
            assertTrue(old.isCancelled)
            val wake=f.nextWake();assertEquals(1_050_000_000L,wake.due)
            f.clock.set(wake.due);f.timer.fire(wake)
            assertEquals(listOf(a,c),f.prepared.toList())
            assertEquals(c.timestampNs,f.session.snapshot().rgb!!.timestampNs)
            assertEquals(2L,f.session.inputStats().rgbFramesComputed)
            assertEquals(1L,f.session.inputStats().rgbFramesReplaced)
        }
    }

    @Test fun readyEventPrefixPreemptsWaitingRgbTimerAndDoesNotRunCnnAgain() {
        Fixture().use { f ->
            val a=f.image(1_000_000_000L);f.fire();f.batch(1_000_000_000L,0)
            f.image(1_005_000_000L);val waitingRgb=f.nextWake()
            assertEquals(1_050_000_000L,waitingRgb.due)
            f.batch(1_010_000_000L,10000)
            assertTrue("Ready GNN work must cancel the later camera timer",waitingRgb.isCancelled)
            val immediate=f.nextWake();assertEquals(1_010_000_000L,immediate.due);f.timer.fire(immediate)
            val first=f.eventStages.poll(5,TimeUnit.SECONDS)!!;assertSame(a,first.work.frame);assertTrue(first.rgbCacheHit)
            f.completed(1)
            f.batch(1_020_000_000L,20000);f.fire();f.completed(2)
            assertEquals(1,f.prepared.size)
            val second=f.eventStages.poll(5,TimeUnit.SECONDS)!!
            assertSame(first.image,second.image)
            assertEquals(2,second.work.window.polarity.size)
            assertEquals(20000L,second.work.window.endUs)
        }
    }

    @Test fun newRgbCanFinishDuringOldGnnAndOldResultCannotReplaceNewRgb() {
        Fixture(blockEvent=true).use { f ->
            val a=f.image(1_000_000_000L);f.fire();f.batch(1_000_000_000L,0)
            f.batch(1_010_000_000L,10000);f.fire()
            assertSame(a,f.eventStages.poll(5,TimeUnit.SECONDS)!!.work.frame)
            val b=f.image(1_050_000_000L);f.fire()
            assertEquals(2,f.prepared.size)
            assertEquals(b.timestampNs,f.session.snapshot().rgb!!.timestampNs)
            f.eventRelease.countDown();f.completed(1)
            val view=f.session.snapshot()
            assertEquals("A late event output must not regress the RGB overlay",b.timestampNs,view.rgb!!.timestampNs)
            assertEquals(10000L,view.event!!.windowEndTimestampUs)
            // Late delivery of the next prefix still belongs to the frozen A epoch.
            f.batch(1_060_000_000L,20000);f.fire();f.completed(2)
            assertSame(a,f.eventStages.poll(5,TimeUnit.SECONDS)!!.work.frame)
            assertEquals(2,f.prepared.size)
        }
    }

    @Test fun pauseDuringRgbInferenceSuppressesOldOutputAndResumesWithNewFrame() {
        Fixture(blockRgb=true).use { f ->
            f.image(1_000_000_000L);val wake=f.nextWake()
            val running=java.util.concurrent.CompletableFuture.runAsync { f.timer.fire(wake) }
            try {
                assertTrue(f.rgbStarted.await(5,TimeUnit.SECONDS))
                f.allowed.set(false);assertTrue(f.session.snapshot().message.contains("暂停"))
                f.allowed.set(true);f.session.snapshot()
                val b=f.image(1_050_000_000L)
                f.rgbRelease.countDown();running.get(5,TimeUnit.SECONDS)
                assertEquals("Old revision must not publish after resume",0L,f.session.inputStats().rgbOnlyPublished)
                f.fire()
                assertEquals(b.timestampNs,f.session.snapshot().rgb!!.timestampNs)
                assertEquals(1L,f.session.inputStats().rgbOnlyPublished)
                assertNull(f.session.snapshot().event)
            } finally {f.rgbRelease.countDown();running.get(5,TimeUnit.SECONDS)}
        }
    }

    @Test fun knownEventClockExcludesFutureRgbDespiteDelayedEventDelivery() {
        Fixture(knownEventClock=true).use { f ->
            val a=f.image(1_000_000_000L);f.fire();f.batch(1_000_000_000L,0)
            f.image(1_005_000_000L)
            // Arrival-minus-duration would place the start at 1.010 s and select B.
            // The supplied replay clock establishes the real start at 1.000 s.
            f.batch(1_020_000_000L,10000);f.fire();f.completed(1)
            assertSame(a,f.eventStages.poll(5,TimeUnit.SECONDS)!!.work.frame)
            assertEquals(1_020_000_000L,f.eventPublished.poll(5,TimeUnit.SECONDS))
            assertEquals(1,f.prepared.size)
        }
    }

    @Test fun readyFeaturesRunEventsDuringNewCnnAndSwitchOnlyAfterReady() {
        Fixture(knownEventClock=true,readyRgbEvents=true,blockSecondRgb=true).use { f ->
            val a=f.image(1_000_000_000L);f.fire();f.batch(1_000_000_000L,0)
            val b=f.image(1_050_000_000L);val wake=f.nextWake()
            val running=java.util.concurrent.CompletableFuture.runAsync { f.timer.fire(wake) }
            try {
                assertTrue(f.secondRgbStarted.await(5,TimeUnit.SECONDS))
                f.batch(1_060_000_000L,50000,60000)
                var during=f.eventStages.poll(5,TimeUnit.SECONDS)!!
                if(during.work.window.startUs==0L)during=f.eventStages.poll(5,TimeUnit.SECONDS)!!
                assertEquals(50000L,during.work.window.startUs)
                assertEquals(60000L,during.work.window.endUs)
                assertSame("Do not wait for or use unfinished CNN B",a,during.work.frame)
                assertFalse(running.isDone)
                f.secondRgbRelease.countDown();running.get(5,TimeUnit.SECONDS)
                f.batch(1_070_000_000L,70000)
                val after=f.eventStages.poll(5,TimeUnit.SECONDS)!!
                assertEquals(70000L,after.work.window.endUs)
                assertSame("Newly ready causal frame must replace older features",b,after.work.frame)
                assertNotSame(during.image,after.image)
                assertEquals(2,f.prepared.size)
            } finally {f.secondRgbRelease.countDown();running.get(5,TimeUnit.SECONDS)}
        }
    }
}
