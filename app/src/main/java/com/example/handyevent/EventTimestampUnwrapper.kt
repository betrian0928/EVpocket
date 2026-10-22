package com.example.handyevent

/**
 * Extends Evt3Decoder's low 32 timestamp bits to Long within one explicit stream generation.
 * Handles both signed-Int crossing (~35 min) and uint32 wrap (~72 min); it does not infer
 * sensor resets. A source owner must reset/re-establish clock mapping on reconnect/re-init.
 * Consecutive observations must be ordered and less than 2^31 us apart. A backward/ambiguous
 * step is rejected without changing the previous accepted timestamp. Single consumer only.
 */
internal class EventTimestampUnwrapper {
    private var generation = 0L
    private var hasLast = false
    private var lastLow = 0L
    private var lastUnwrapped = 0L

    fun reset(streamGeneration: Long) {
        require(streamGeneration > 0L)
        generation = streamGeneration
        hasLast = false
        lastLow = 0L
        lastUnwrapped = 0L
    }

    fun unwrap(timestampBits: Int, streamGeneration: Long): Long? =
        unwrapOrInvalid(timestampBits, streamGeneration).takeIf { it != INVALID }

    /** Allocation-free form of [unwrap] for per-event loops: [INVALID] instead of null. */
    fun unwrapOrInvalid(timestampBits: Int, streamGeneration: Long): Long {
        if (generation == 0L || generation != streamGeneration) return INVALID
        val low = timestampBits.toLong() and MASK
        val next = if (!hasLast) low else {
            val delta = (low - lastLow) and MASK
            if (delta >= (1L shl 31)) return INVALID
            if (lastUnwrapped > Long.MAX_VALUE - delta) return INVALID  // Math.addExact would throw
            lastUnwrapped + delta
        }
        hasLast = true
        lastLow = low
        lastUnwrapped = next
        return next
    }

    companion object {
        private const val MASK = 0xffff_ffffL
        /** Never a valid unwrapped timestamp: accepted values are non-negative. */
        const val INVALID = Long.MIN_VALUE
    }
}
