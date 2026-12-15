package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Test

class PreviewGeometryUnmapTest {

    @Test
    fun `unmapPoint inverts mapPoint for every orthogonal rotation`() {
        val samples = listOf(0f to 0f, 1279f to 719f, 640f to 360f, 17f to 700f, 1200f to 3f)
        for (rotation in listOf(0, 90, 180, 270)) {
            val transform = PreviewGeometryMapper.centerCrop(
                sourceWidth = 1280, sourceHeight = 720,
                viewportWidth = 1080, viewportHeight = 1500,
                rotationDegrees = rotation
            )
            for ((x, y) in samples) {
                val view = transform.mapPoint(x, y)
                val back = transform.unmapPoint(view.x, view.y)
                assertEquals("rotation=$rotation x", x, back.x, 1e-2f)
                assertEquals("rotation=$rotation y", y, back.y, 1e-2f)
            }
            // And the other way round, including viewport points in a cropped margin.
            for ((vx, vy) in listOf(0f to 0f, 1079f to 1499f, 540f to 750f)) {
                val sensor = transform.unmapPoint(vx, vy)
                val again = transform.mapPoint(sensor.x, sensor.y)
                assertEquals("rotation=$rotation vx", vx, again.x, 1e-2f)
                assertEquals("rotation=$rotation vy", vy, again.y, 1e-2f)
            }
        }
    }
}
