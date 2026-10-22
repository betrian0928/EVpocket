package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SslaLiteContractValidationTest {
    @Test
    fun `packed coordinate limits accept their boundary geometry`() {
        val config = SslaLiteConfig(
            sensorWidth = 1 shl 21,
            sensorHeight = 1 shl 10,
            tileSize = Int.MAX_VALUE,
            topK = 1
        )

        assertEquals(1, config.tilesX)
        assertEquals(1, config.tilesY)
        assertEquals(1, config.tileCount)
    }

    @Test
    fun `geometry outside packed x or y representation is rejected`() {
        assertIllegalArgument {
            SslaLiteConfig(
                sensorWidth = (1 shl 21) + 1,
                sensorHeight = 1,
                tileSize = Int.MAX_VALUE,
                topK = 1
            )
        }
        assertIllegalArgument {
            SslaLiteConfig(
                sensorWidth = 1,
                sensorHeight = (1 shl 10) + 1,
                tileSize = Int.MAX_VALUE,
                topK = 1
            )
        }
    }

    @Test
    fun `zero and negative geometry or tile size is rejected before division`() {
        assertIllegalArgument { SslaLiteConfig(sensorWidth = 0, sensorHeight = 1, topK = 1) }
        assertIllegalArgument { SslaLiteConfig(sensorWidth = 1, sensorHeight = -1, topK = 1) }
        assertIllegalArgument {
            SslaLiteConfig(sensorWidth = 1, sensorHeight = 1, tileSize = 0, topK = 1)
        }
    }

    @Test
    fun `tile count multiplication overflow and nine K unsafe geometry are rejected`() {
        try {
            SslaLiteConfig(
                sensorWidth = 1 shl 21,
                sensorHeight = 1 shl 10,
                tileSize = 1,
                topK = 1
            )
            fail("Expected tile-count multiplication overflow")
        } catch (_: ArithmeticException) {
            // Math.multiplyExact is the intended fail-fast boundary.
        }

        assertIllegalArgument {
            SslaLiteConfig(
                sensorWidth = 1 shl 21,
                sensorHeight = 1 shl 10,
                tileSize = 2,
                topK = 1
            )
        }

        val safe = SslaLiteConfig(
            sensorWidth = 1 shl 21,
            sensorHeight = 1 shl 10,
            tileSize = 4,
            topK = 1
        )
        assertEquals(134_217_728, safe.tileCount)
        assertTrue(safe.tileCount <= Int.MAX_VALUE / SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED)
    }

    @Test
    fun `descriptor rejects duplicate and descending active tile indices`() {
        assertIllegalArgument { descriptor(intArrayOf(1, 1)) }
        assertIllegalArgument { descriptor(intArrayOf(2, 1)) }
    }

    @Test
    fun `CPU backend revalidates active tiles mutated after descriptor construction`() {
        val activeTiles = intArrayOf(1, 2)
        val descriptor = descriptor(activeTiles)
        activeTiles[1] = 1
        val backend = SslaLiteCpuReferenceBackend(
            config = SslaLiteConfig(
                sensorWidth = 48,
                sensorHeight = 48,
                tileSize = 16,
                topK = 1
            ),
            weightSeed = 42
        )

        assertIllegalArgument { backend.execute(descriptor) }
    }

    private fun descriptor(activeTiles: IntArray): SslaLiteDispatchDescriptor =
        SslaLiteDispatchDescriptor(
            sequence = 0,
            windowStartUs = 0,
            windowEndUs = 1_000,
            seedTileIndices = intArrayOf(1),
            activeTileIndices = activeTiles,
            features = FloatArray(activeTiles.size * SslaLiteDispatchDescriptor.FEATURE_COUNT),
            sourceEventCounts = LongArray(activeTiles.size) { 1L }
        )

    private fun assertIllegalArgument(block: () -> Unit) {
        try {
            block()
            fail("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
            // Expected.
        }
    }
}
