package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Profile instrumentation must not change the sampler, pooling, or rejection path. */
@RunWith(AndroidJUnit4::class)
class DagrDetailedPoolProfileDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val capacity = 128
    private val nodes = 65
    private val channels = 7
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun profile() = LongArray(DagrGraphNative.POOL_PROFILE_COUNT).also {
        native(DagrGraphNative.readDetailedPoolProfile(it))
    }
    private fun bits(label: String, a: FloatArray, b: FloatArray) {
        assertEquals("$label shape", a.size, b.size)
        for (i in a.indices) assertEquals("$label at $i", a[i].toRawBits(), b[i].toRawBits())
    }
    private data class Out(val counts: IntArray, val x: FloatArray, val pos: FloatArray,
        val edges: IntArray, val attr: FloatArray, val summary: IntArray, val sampled: FloatArray)
    private fun output() = Out(IntArray(capacity), FloatArray(capacity * channels),
        FloatArray(capacity * 3), IntArray(capacity * 2), FloatArray(capacity * 3),
        IntArray(3), FloatArray(nodes * channels))
    private fun configure() {
        native(DagrGraphNative.configure(capacity, 16, 128, 215, 320, 3, 1, 5))
        native(DagrGraphNative.configurePool(capacity, capacity, channels, 128, capacity))
        native(DagrGraphNative.configurePoolImage(3, 4, 3, 5, 215, 320))
    }
    private fun run(feature: FloatArray, output: Out, regions: Boolean = false,
                    invalid: Boolean = false): Boolean {
        val events = FloatArray(nodes * 3) { (it % 17 - 8) / 8f }
        if (invalid) events[events.lastIndex] = Float.NaN
        val positions = FloatArray(nodes * 3) { if (it % 3 == 2) 0f else .25f }
        val config = intArrayOf(nodes, 1, 1, channels, 128, 1, 4, 16, 64, 0)
        val scales = floatArrayOf(1f, 1f, 1f, 1f, 1f / 320, 1f / 215, .1f)
        return if (regions) DagrGraphNative.runPoolWithImageOutputRegions(events, feature,
            positions, IntArray(nodes), intArrayOf(0, 0), config, scales, null,
            output.counts, output.x, output.pos, output.edges, output.attr, output.summary, output.sampled)
        else DagrGraphNative.runPoolWithImage(events, feature, positions, IntArray(nodes),
            intArrayOf(0, 0), config, scales, null, output.counts, output.x, output.pos,
            output.edges, output.attr, output.summary, output.sampled)
    }
    private fun checkPartition(v: LongArray) {
        assertEquals(26, v.size)
        assertEquals(1L, v[0])
        for (i in v.indices) assertTrue("${DagrGraphNative.POOL_PROFILE_NAMES[i]} is negative: ${v[i]}", v[i] >= 0)
        assertTrue(v[8] in 0L..1L)
        if (v[8] == 0L) assertEquals("Unavailable CPU is flagged explicitly", 0L, v[7])
        assertEquals("Prepare children are disjoint", v[6], (9..20).sumOf { v[it] } + v[21])
        assertEquals("Engine partition", v[5], v[6] + v[22] + v[23] + v[24])
        assertEquals("JNI includes actual destructor releases", v[1], v[2] + v[3] + v[4] + v[5] + v[25])
        assertTrue("Measured output acquisition", v[3] > 0)
        assertTrue("Measured output destruction", v[4] > 0)
        val coarse = LongArray(DagrGraphNative.TIMING_COUNT).also {
            native(DagrGraphNative.readTimings(DagrGraphNative.TIMING_POOL, it))
        }
        assertEquals(coarse[0], v[5]); assertEquals(coarse[1], v[6])
        assertEquals(coarse[2], v[22]); assertEquals(coarse[4], v[23])
        val image = DagrGraphNative.poolImageStats()
        assertEquals("Existing tap timer reused", image[0], v[17])
        assertEquals("Existing fallback timer reused", image[4], v[20])
    }

    @Test fun profilingPreservesBitsAndAccountsForParentsAndActualJniRelease() {
        assertEquals(DagrGraphNative.POOL_PROFILE_COUNT, DagrGraphNative.POOL_PROFILE_NAMES.size)
        native(DagrGraphNative.create(context.assets))
        val rows = JSONArray()
        try {
            configure()
            assertTrue("New engine defaults disabled", profile().all { it == 0L })
            for (fallback in listOf(false, true)) for (regions in listOf(false, true)) {
                val feature = FloatArray(4 * 3 * 5) { (it % 11 - 5) / 8f }
                if (fallback) feature[0] = Float.MIN_VALUE
                native(DagrGraphNative.setDetailedPoolProfiling(false))
                val a = output(); native(run(feature, a, regions))
                assertTrue("Disabled profile stays empty", profile().all { it == 0L })
                val expectedMask = DagrGraphNative.poolImageStats()[3]
                native(DagrGraphNative.setDetailedPoolProfiling(true))
                val b = output(); native(run(feature, b, regions))
                val v = profile(); checkPartition(v)
                assertArrayEquals("Reading the snapshot never changes it", v, profile())
                val padded = LongArray(DagrGraphNative.POOL_PROFILE_COUNT + 3) { -777L }
                native(DagrGraphNative.readDetailedPoolProfile(padded))
                assertArrayEquals(v, padded.copyOf(v.size))
                assertTrue("Getter preserves spare tail", padded.drop(v.size).all { it == -777L })
                assertEquals(expectedMask, DagrGraphNative.poolImageStats()[3])
                assertArrayEquals(a.summary, b.summary); assertArrayEquals(a.counts, b.counts)
                assertArrayEquals(a.edges, b.edges)
                bits("pool values", a.x, b.x); bits("pool position", a.pos, b.pos)
                bits("pool attrs", a.attr, b.attr); bits("sampled input", a.sampled, b.sampled)
                val row = JSONObject().put("fallback", fallback).put("outputRegions", regions)
                for (i in v.indices) row.put(DagrGraphNative.POOL_PROFILE_NAMES[i], v[i])
                rows.put(row)
            }
            native(DagrGraphNative.setDetailedPoolProfiling(false))
            assertTrue("Disabling clears the snapshot", profile().all { it == 0L })
        } finally { DagrGraphNative.destroy() }
        File(context.filesDir, "dagr-detailed-pool-profile-checks.json").writeText(
            JSONObject().put("scope", "Profile conformance, not timing improvement evidence")
                .put("rows", rows).toString(2))
    }

    @Test fun rejectedPoolCannotExposeAnOldSuccessfulProfileAndRecreateIsDisabled() {
        native(DagrGraphNative.create(context.assets))
        try {
            configure()
            native(DagrGraphNative.setDetailedPoolProfiling(true))
            val feature = FloatArray(4 * 3 * 5) { .25f }
            native(run(feature, output())); assertEquals(1L, profile()[0])
            val rejected = output()
            assertFalse(run(feature, rejected, invalid = true))
            assertEquals("Error snapshot cannot masquerade as success", 0L, profile()[0])
            assertTrue("Invalid event preserves output arrays", rejected.counts.all { it == 0 } &&
                rejected.summary.all { it == 0 } && rejected.edges.all { it == 0 } &&
                listOf(rejected.x, rejected.pos, rejected.attr, rejected.sampled).all { values ->
                    values.all { it.toRawBits() == 0 }
                })
            native(run(feature, output())); assertEquals(1L, profile()[0])
            assertFalse("Early JNI shape rejection", run(feature.copyOf(feature.size - 1), output()))
            val early = profile()
            assertEquals(0L, early[0]); assertEquals(0L, early[3]); assertEquals(0L, early[4]); assertEquals(0L, early[5])
            val short = LongArray(25) { -777L }
            assertFalse("Short output rejected", DagrGraphNative.readDetailedPoolProfile(short))
            assertTrue("Short getter does not write", short.all { it == -777L })
            native(run(feature, output())); checkPartition(profile())
        } finally { DagrGraphNative.destroy() }
        native(DagrGraphNative.create(context.assets))
        try { assertTrue(profile().all { it == 0L }) }
        finally { DagrGraphNative.destroy() }
    }
}
