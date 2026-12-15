package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File

/** What the playback screen and the CLI read from a RAW's text header: sensor size and sample grid. */
class RawHeaderHintsTest {

    private fun rawWith(header: String): File = File.createTempFile("header-hints", ".raw").apply {
        deleteOnExit()
        writeBytes(header.toByteArray(Charsets.US_ASCII) + ByteArray(64))
    }

    @Test
    fun `a dataset header gives its geometry and its sample slot`() {
        val raw = rawWith(
            "% evt 3.0\n% format EVT3;height=260;width=346\n% geometry 346x260\n" +
                "% pedro_timeline slot_us=110000 guard_us=66560 end_us=start_us+span+1\n% end\n"
        )
        assertEquals(SensorGeometry(346, 260), EvLayersCli.geometryOf(raw, null))
        assertEquals(110_000L, EvLayersCli.sampleSlotUs(raw))
    }

    @Test
    fun `a phone recording keeps the camera's size and has no sample grid`() {
        val raw = rawWith("% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n")
        assertEquals(SensorGeometry(SensorDefaults.CAM_W, SensorDefaults.CAM_H), EvLayersCli.geometryOf(raw, null))
        assertNull(EvLayersCli.sampleSlotUs(raw))
    }

    @Test
    fun `an explicit geometry wins over the header`() {
        val raw = rawWith("% geometry 346x260\n% end\n")
        assertEquals(SensorGeometry(640, 480), EvLayersCli.geometryOf(raw, "640x480"))
    }
}
