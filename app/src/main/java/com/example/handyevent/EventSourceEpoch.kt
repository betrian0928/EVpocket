package com.example.handyevent

import java.util.concurrent.atomic.AtomicLong

/** Host-observed source lifetime, not a measurement of exposure or cross-camera synchronization. */
data class EventSourceState(
    val generation: Long = 0L,
    val active: Boolean = false,
    val geometry: SensorGeometry? = null,
)

/** Shared by the source-control and preview threads; decoder state stays on the preview thread. */
internal class EventSourceEpoch(private val geometry: SensorGeometry) {
    private val lock = Any()
    private var closed = false
    @Volatile private var current = EventSourceState(geometry = geometry)
    val state: EventSourceState get() = current

    init { require(geometry.width > 0 && geometry.height > 0) }

    /** Call before initialization commands. A stopped reader is terminal; reconnect gets a new owner. */
    fun beginInitialization(): EventSourceState? = synchronized(lock) {
        if (closed) null else invalidateLocked()
    }

    /** A late initializer cannot reactivate a source invalidated by stop or another initializer. */
    fun activate(generation: Long): EventSourceState? = synchronized(lock) {
        if (closed || generation <= 0 || current.generation != generation) null
        else current.copy(active = true).also { current = it }
    }

    fun close(): EventSourceState = synchronized(lock) {
        if (!closed) { closed = true; invalidateLocked() } else current
    }

    private fun invalidateLocked() = EventSourceState(nextGeneration.incrementAndGet(), false, geometry)
        .also { current = it }

    fun accepts(generation: Long): Boolean = state.let { it.active && it.generation == generation }

    private companion object { val nextGeneration = AtomicLong() }
}

/** USB-reader-thread-only request tickets. A failed requeue must retain its old ticket. */
internal class EventRequestEpochs(count: Int, private val source: EventSourceEpoch) {
    private val generations = LongArray(count)

    fun submit(index: Int, queue: () -> Boolean): Boolean {
        // Capture before queue: source invalidation during the call must not label old work new.
        val generation = source.state.let { if (it.active) it.generation else 0L }
        val queued = queue()
        if (queued) generations[index] = generation
        return queued
    }

    fun completedGeneration(index: Int): Long = generations[index]
}

/** Production preview decoder. Late blocks are rejected and each new source needs a fresh TH. */
internal class LiveEventDecoder(private val accepts: (Long) -> Boolean) {
    private var generation = 0L
    private var decoder = Evt3Decoder()

    fun decode(sourceGeneration: Long, bytes: ByteArray, offset: Int, length: Int,
               xyp: IntArray, timestamps: IntArray): Int {
        if (!accepts(sourceGeneration)) return 0
        if (sourceGeneration != generation) {
            decoder = Evt3Decoder()
            generation = sourceGeneration
        }
        val count = decoder.decode(bytes, offset, length, xyp, timestamps)
        return if (accepts(sourceGeneration)) count else 0
    }
}
