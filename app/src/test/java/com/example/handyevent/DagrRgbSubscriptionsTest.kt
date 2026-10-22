package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrRgbSubscriptionsTest {
    @Test fun closeWaitsForAnInFlightRegistrationAndRemovesItBeforeReturning() {
        val adding = java.util.concurrent.CountDownLatch(1)
        val release = java.util.concurrent.CountDownLatch(1)
        val closing = java.util.concurrent.CountDownLatch(1)
        val closed = java.util.concurrent.CountDownLatch(1)
        val registered = java.util.concurrent.atomic.AtomicBoolean(false)
        val executor = java.util.concurrent.Executors.newFixedThreadPool(2)
        val subscriptions = DagrRgbSubscriptions({}, { enabled ->
            registered.set(enabled)
            if (enabled) {
                adding.countDown()
                check(release.await(5, java.util.concurrent.TimeUnit.SECONDS))
            }
        })
        try {
            val update = executor.submit { subscriptions.update(DagrRgbDemand.COLOR) }
            assertTrue(adding.await(5, java.util.concurrent.TimeUnit.SECONDS))
            val stop = executor.submit { closing.countDown(); subscriptions.close(); closed.countDown() }
            assertTrue(closing.await(5, java.util.concurrent.TimeUnit.SECONDS))
            assertFalse("close cannot return while registration can still survive it", closed.await(0, java.util.concurrent.TimeUnit.SECONDS))
            release.countDown()
            update.get(5, java.util.concurrent.TimeUnit.SECONDS)
            stop.get(5, java.util.concurrent.TimeUnit.SECONDS)
            assertFalse(registered.get())
            subscriptions.update(DagrRgbDemand.COLOR)
            assertFalse(registered.get())
        } finally {
            release.countDown(); subscriptions.close(); executor.shutdownNow()
        }
    }

    @Test fun switchesOwnListenersWithoutDuplicatesOrAffectingOtherConsumers() {
        val live = mutableSetOf("other-color", "other-metadata")
        val calls = mutableListOf<String>()
        fun change(name: String, enabled: Boolean) {
            calls.add("$name:$enabled")
            if (enabled) assertTrue(live.add(name)) else assertTrue(live.remove(name))
            assertFalse("Never subscribe this runtime to both routes", "color" in live && "metadata" in live)
        }
        val subscriptions = DagrRgbSubscriptions({ change("metadata", it) }, { change("color", it) })
        subscriptions.update(DagrRgbDemand.NONE)
        subscriptions.update(DagrRgbDemand.METADATA)
        repeat(30) { subscriptions.update(DagrRgbDemand.METADATA) }
        assertEquals(listOf("metadata:true"), calls)
        subscriptions.update(DagrRgbDemand.COLOR)
        assertEquals(listOf("metadata:true", "metadata:false", "color:true"), calls)
        subscriptions.update(DagrRgbDemand.NONE)
        subscriptions.update(DagrRgbDemand.METADATA)
        subscriptions.close()
        val afterClose = calls.toList()
        subscriptions.close()
        subscriptions.update(DagrRgbDemand.COLOR)
        assertEquals(afterClose, calls)
        assertEquals(setOf("other-color", "other-metadata"), live)
    }
}
