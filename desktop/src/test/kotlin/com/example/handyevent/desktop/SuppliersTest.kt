package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MiniJson
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.awt.EventQueue
import java.io.File
import java.nio.file.Files
import java.time.LocalDateTime

/**
 * The supplier contract: the manifest, the command line, the files a run gets, and runs end to end through the
 * session (a JVM stand-in for the Python process: [FakeSupplier], started the same way).
 */
class SuppliersTest {

    private fun <T> onUi(block: () -> T): T {
        var result: Result<T>? = null
        EventQueue.invokeAndWait { result = runCatching(block) }
        return result!!.getOrThrow()
    }

    private fun waitFor(what: String, timeoutMs: Long = 60_000L, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!onUi(condition)) {
            check(System.currentTimeMillis() < deadline) { "timed out waiting for $what" }
            Thread.sleep(10)
        }
    }

    // ── Manifest and command line ─────────────────────────────────────────

    @Test
    fun `the manifest in tools parses and every default is valid`() {
        val tools = File(System.getProperty("handyevent.tools") ?: "")
        assertTrue("tools dir: $tools", File(tools, SupplierManifest.FILE_NAME).isFile)
        val specs = SupplierManifest.load(tools)
        val mf = specs.single { it.id == "motion_field_fit" }
        assertEquals(SupplierManifest.Input.SEGMENT, mf.input)
        assertEquals(SupplierManifest.Output.FULL, mf.output)
        assertEquals(setOf("motion_field"), mf.replaces)
        assertEquals(40_000L, mf.windowUs)
        assertTrue(mf.command.contains("{in}") && mf.command.contains("-I"))
        assertEquals("true", mf.params.single { it.name == "polarity-aware" }.default)
        assertEquals("1.5", mf.params.single { it.name == "gain" }.default)
        assertTrue(File(tools, "motion_field_fit.py").isFile)
        // The EVIMO2 ego-field supplier is listed only where its scripts are (not yet in the public repository).
        specs.singleOrNull { it.id == "ego_field" }?.let { ego ->
            assertEquals(SupplierManifest.Output.ADDITIONS, ego.output)
            assertTrue(ego.appliesTo(File("scene14_dyn_test_05.raw")))
            assertFalse(ego.appliesTo(File("s4_events.raw")))
            assertTrue(File(tools, "ego_field_supplier.py").isFile)
        }
    }

    @Test
    fun `bad manifests are refused with a reason`() {
        fun refused(text: String, part: String) {
            try {
                SupplierManifest.parse(text)
                fail("accepted: $text")
            } catch (e: IllegalArgumentException) {
                assertTrue("${e.message}", e.message!!.contains(part))
            }
        }
        refused("""{"suppliers": [{"id": "Bad Id", "command": ["x"]}]}""", "Bad Id")
        refused("""{"suppliers": [{"id": "a", "command": []}]}""", "no command")
        refused("""{"suppliers": [{"id": "a", "command": ["x"], "output": "some"}]}""", "output")
        refused("""{"suppliers": [{"id": "a", "command": ["x"], "params": [{"name": "k", "type": "choice", "choices": ["a"], "default": "b"}]}]}""", "default")
        refused("""{"suppliers": [{"id": "a", "command": ["x"], "params": [{"name": "k", "type": "colour"}]}]}""", "type")
        refused("""{"version": 2, "suppliers": []}""", "version")
    }

    @Test
    fun `parameters become command-line words`() {
        val flag = SupplierManifest.Param("polarity-aware", "极性", SupplierManifest.Param.Type.FLAG, "true")
        assertEquals(listOf("--polarity-aware"), flag.args("true"))
        assertEquals(emptyList<String>(), flag.args("false"))
        val n = SupplierManifest.Param("gain", "增益", SupplierManifest.Param.Type.NUMBER, "1.5")
        assertEquals(listOf("--gain", "2"), n.args("2"))
        assertEquals(emptyList<String>(), n.args(""))
        assertNull(n.problem("1e3"))
        assertNotNull(n.problem("x"))
        val i = SupplierManifest.Param("tau", "阈值", SupplierManifest.Param.Type.INT, "3")
        assertNotNull(i.problem("2.5"))
        val c = SupplierManifest.Param("mode", "模式", SupplierManifest.Param.Type.CHOICE, "a", listOf("a", "b"))
        assertNotNull(c.problem("c"))
    }

    @Test
    fun `a job writes the input set without what it replaces, the segment, and expands its command`() {
        val dir = Files.createTempDirectory("supplier-job").toFile().also { it.deleteOnExit() }
        val raw = File(dir, "rec.raw").apply { writeText("x") }
        val tools = File(dir, "tools").apply { mkdirs() }
        val spec = SupplierManifest.parse(
            """{"suppliers": [{"id": "mf", "name": "MF", "command": ["{python}", "-I", "{tools}/fit.py", "{in}", "--raw", "{raw}", "--out", "{out}", "--w", "{window_us}"],
               "input": "segment", "output": "full", "replaces": ["motion_field"],
               "params": [{"name": "polarity-aware", "type": "flag", "default": true}, {"name": "tau", "type": "int", "default": 3}]}]}"""
        ).single()
        val current = LayerSet(baseEventTsUs = 1_000L)
            .withLayer(EventLayer(1, "背景（旧）", 0, kind = LayerKind.BACKGROUND))
            .withLayer(EventLayer(2, "手动", 0))
            .withRule(LayerRule.MotionField(1, 1, 40_000L, 0L, LongArray(1), LongArray(1), BooleanArray(1)))
            .withRule(LayerRule.BoxTime(2, 2, 0, 0, 4, 4, 0L, 10L))
        val segment = SupplierSegment(1_000L, 81_000L, 40_000L)
        val now = LocalDateTime.of(2026, 11, 16, 1, 2, 3)
        val job = SupplierJob.prepare(spec, raw, current, mapOf("tau" to "5"), segment, tools, "py", now)
        assertEquals(File(dir, "rec_suppliers/mf-20261116-010203"), job.runDir)
        assertEquals(
            listOf(
                "py", "-I", tools.absolutePath + "/fit.py", File(job.runDir, "in/rec").absolutePath, "--raw", raw.absolutePath,
                "--out", File(job.runDir, "out/rec").absolutePath, "--w", "40000", "--polarity-aware", "--tau", "5"
            ),
            job.command
        )
        // The old motion-field layer is not sent; the manual one is.
        val sent = LayerSet.fromJson(File(job.inPrefix.path + "_layers.json").readText())
        assertEquals(listOf(2), sent.layers.map { it.id })
        assertEquals(job.input, sent)
        val seg = MiniJson.obj(MiniJson.parse(File(job.inPrefix.path + "_segment.json").readText()))
        assertEquals("rec.raw", seg["raw"])
        assertEquals(1_000L, seg["start_us"])
        assertEquals(81_000L, seg["end_us"])
        assertEquals(40_000L, seg["window_us"])
        assertEquals(1_000L, seg["base_event_ts_us"])
        // A second run in the same second gets its own folder; bad values and placeholders are refused.
        assertEquals(File(dir, "rec_suppliers/mf-20261116-010203-2"), SupplierJob.prepare(spec, raw, current, emptyMap(), segment, tools, "py", now).runDir)
        try {
            SupplierJob.prepare(spec, raw, current, mapOf("tau" to "x"), segment, tools, "py", now)
            fail("accepted tau=x")
        } catch (_: IllegalArgumentException) {
        }
        try {
            SupplierJob.expand("{nope}", emptyMap())
            fail("accepted {nope}")
        } catch (_: IllegalArgumentException) {
        }
    }

    // ── Runs end to end ───────────────────────────────────────────────────

    /** The classpath a [FakeSupplier] process needs: these tests, the core and the Kotlin standard library. */
    private val fakeClasspath: String = listOf(FakeSupplier::class.java, LayerSet::class.java, Unit::class.java)
        .map { File(it.protectionDomain.codeSource.location.toURI()).absolutePath }
        .distinct()
        .joinToString(File.pathSeparator)

    private fun fakeSpec(mode: String, output: String = "full", replaces: String = "[\"motion_field\"]"): SupplierManifest.Spec =
        SupplierManifest.parse(
            """{"suppliers": [{"id": "fake_$mode", "name": "假供应商 $mode",
               "command": ["{java}", "-Dstdout.encoding=UTF-8", "-cp", ${MiniJson.quote(fakeClasspath)}, "com.example.handyevent.desktop.FakeSupplier", "{in}", "{out}", "{outdir}", "$mode"],
               "input": "segment", "output": "$output", "replaces": $replaces}]}"""
        ).single()

    private fun openScene(): Pair<SyntheticScene, RecordingSession> {
        val scene = SyntheticScene.create()
        val session = RecordingSession()
        onUi { session.open(scene.raw) }
        waitFor("the index and the first frame") { session.layerSet != null && session.lastStillFrameUs >= 0 }
        return scene to session
    }

    private fun run(session: RecordingSession, spec: SupplierManifest.Spec): SupplierRun {
        onUi { session.startSupplier(spec, emptyMap(), session.segmentWhole(40_000L)) }
        assertNotNull(onUi { session.notice }, onUi { session.supplierRun })
        waitFor("the supplier") { session.supplierRun?.status != SupplierRun.Status.RUNNING }
        return onUi { session.supplierRun }!!
    }

    private fun applyAndWait(session: RecordingSession, replace: Boolean) {
        val before = session.stillFrames
        onUi { session.applySupplierResult(replace) }
        waitFor("the refreshed frame") { session.stillFrames > before }
    }

    @Test
    fun `a full supplier's result replaces the set or merges into it, and undo restores`() {
        val (_, session) = openScene()
        try {
            // A manual layer first, and an old motion-field layer the supplier replaces.
            val base = onUi { session.layerSet }!!.baseEventTsUs
            val start = onUi { session.layerSet }!!
                .withLayer(EventLayer(1, "手动", LayerSet.paletteColor(1)))
                .withLayer(EventLayer(2, "背景（旧）", 0, kind = LayerKind.BACKGROUND))
                .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0L, 100_000L))
                .withRuleFirst(LayerRule.MotionField(2, 2, 40_000L, 0L, LongArray(7), LongArray(7), BooleanArray(7)))
            onUi { session.apply(start) }
            val r = run(session, fakeSpec("full"))
            assertEquals(r.message, SupplierRun.Status.DONE, r.status)
            assertEquals("结果：新增 2 层、2 条规则（${r.resultFile!!.name}）", r.message)
            assertTrue(r.log.any { it == "进度 1/2" })
            assertTrue(r.log.last().contains("done"))
            assertTrue(r.report!!.startsWith("fake report: 7 windows"))
            assertTrue(r.job.logFile.readText().contains("fake supplier: full"))
            // Replace: the manual layer stays, the old background is gone, the fake ones arrive.
            applyAndWait(session, replace = true)
            val replaced = onUi { session.layerSet }!!
            assertEquals(listOf("手动", "背景（假）", "噪声（假）"), replaced.layers.map { it.name })
            assertEquals(LayerKind.BACKGROUND, replaced.rules.first().let { rule -> replaced.layer(rule.layerId)!!.kind })
            assertEquals(base, replaced.baseEventTsUs)
            assertEquals("已替换当前图层", r.applied)
            // Undo, then merge: the old background is dropped first, then the additions get the ids after the rest.
            onUi { session.undo() }
            assertEquals(start, onUi { session.layerSet })
            applyAndWait(session, replace = false)
            val merged = onUi { session.layerSet }!!
            assertEquals(listOf("手动", "背景（假）", "噪声（假）"), merged.layers.map { it.name })
            assertEquals(listOf(1, 2, 3), merged.layers.map { it.id })
            assertTrue(merged.rules.first() is LayerRule.MotionField)
            assertTrue(merged.rules.last() is LayerRule.Noise)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `an additions supplier's own set is merged with fresh ids and rebased`() {
        val (_, session) = openScene()
        try {
            val r = run(session, fakeSpec("additions", output = "additions"))
            assertEquals(r.message, SupplierRun.Status.DONE, r.status)
            assertEquals("other_layers.json", r.resultFile!!.name)
            applyAndWait(session, replace = false)
            val set = onUi { session.layerSet }!!
            assertEquals(listOf("背景（另一个）", "物体（另一个）"), set.layers.map { it.name })
            val box = set.rules.filterIsInstance<LayerRule.BoxTime>().single()
            assertEquals(-set.baseEventTsUs, box.t0Us)        // written against base 0, re-expressed against the recording
            assertTrue(set.rules.first() is LayerRule.MotionField)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a failing supplier, a cancelled one, and a result with a second motion grid are reported, nothing applied`() {
        val (_, session) = openScene()
        try {
            val failed = run(session, fakeSpec("fail"))
            assertEquals(SupplierRun.Status.FAILED, failed.status)
            assertTrue(failed.message, failed.message.startsWith("退出码 3"))
            assertTrue(failed.log.contains("boom"))
            onUi { session.dismissSupplierRun() }
            assertNull(onUi { session.supplierRun })

            onUi { session.startSupplier(fakeSpec("sleep"), emptyMap(), session.segmentWhole(40_000L)) }
            waitFor("the sleeper to start") { session.supplierRun?.log?.contains("sleeping") == true }
            onUi { session.cancelSupplier() }
            waitFor("the cancel") { session.supplierRun?.status != SupplierRun.Status.RUNNING }
            assertEquals(SupplierRun.Status.CANCELLED, onUi { session.supplierRun }!!.status)

            // An existing 40 ms background that the supplier does not replace, and its result brings a 50 ms one.
            val before = onUi { session.layerSet }!!
                .withLayer(EventLayer(1, "背景", 0, kind = LayerKind.BACKGROUND))
                .withRuleFirst(LayerRule.MotionField(1, 1, 40_000L, 0L, LongArray(7), LongArray(7), BooleanArray(7)))
            onUi { session.apply(before) }
            val grid = run(session, fakeSpec("grid", replaces = "[]"))
            assertEquals(SupplierRun.Status.DONE, grid.status)
            onUi { session.applySupplierResult(replace = true) }
            assertTrue(onUi { session.notice }, onUi { session.notice }.startsWith("不能载入：运动场规则的时间窗网格不一致"))
            assertEquals(before, onUi { session.layerSet })
            assertNull(grid.applied)
        } finally {
            onUi { session.close() }
        }
    }
}
