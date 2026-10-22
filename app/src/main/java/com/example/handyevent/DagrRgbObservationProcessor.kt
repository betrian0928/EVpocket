package com.example.handyevent

import java.io.File
import java.security.MessageDigest

/** Image-only DAGr detector output in its own camera's source coordinates. */
internal class DagrRgbObservationProcessor(
    modelFile: File,
    private val roiForFrame: (OwnedRgbFrame) -> DagrImageRoi,
) : RgbObservationProcessor {
    private val runner: DagrRgbRunner

    init {
        // Class numbering below belongs to this export, not any same-shaped replacement model.
        val digest = MessageDigest.getInstance("SHA-256")
        modelFile.inputStream().use { input ->
            val bytes = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(bytes)
                if (n < 0) break
                digest.update(bytes, 0, n)
            }
        }
        val hash = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        require(hash == "e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9") {
            "DAGr RGB class vocabulary requires the validated DSEC export"
        }
        runner = DagrRgbRunner(modelFile)
    }

    override fun process(frame: OwnedRgbFrame): RgbDetectionObservation {
        val started = System.nanoTime()
        val input = DagrImagePreprocessor.prepare(frame, roiForFrame(frame))
        val output = runner.run(input.bgrChw)
        val detections = DagrHeadPostprocessor.decode(output.heads, DagrRgbRunner.MODEL_WIDTH,
            DagrRgbRunner.MODEL_HEIGHT, confidenceThreshold = 0.3f).mapNotNull { detection ->
            val sourceBox = input.transform.modelToSource(
                AlgorithmBox(detection.x1, detection.y1, detection.x2, detection.y2))
            input.transform.clipToSourceRoi(sourceBox)?.let {
                val label = when (detection.classId) { 0 -> "car"; 1 -> "pedestrian"; else -> error("Unknown DAGr class") }
                AlgorithmDetection(detection.classId, label, detection.score, it)
            }
        }
        return RgbDetectionObservation(frame.streamGeneration, frame.timestampNs, frame.timestampSource,
            SensorGeometry(frame.sourceWidth, frame.sourceHeight), detections, System.nanoTime() - started,
            frame.previewTransform)
    }

    override fun close() = runner.close()
}
