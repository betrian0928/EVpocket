package com.example.handyevent.desktop

import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.PointerButtons
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerKeyboardModifiers
import androidx.compose.ui.unit.Density
import com.example.handyevent.EventLayer
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.EventQueue

/**
 * The timeline on a real session and the real window composed off screen (density 1, so dp = px): the event counts and
 * the census arrive on their own and follow rule edits but not visibility; the wheel zooms about the pointer, a
 * horizontal wheel pans, a click on the ruler seeks, a click on a lane picks its layer and a double click on a rule
 * shows that stretch, Ctrl+drag zooms to a range, and in edit mode the window's edges drag and Shift+drag draws one.
 */
@OptIn(ExperimentalComposeUiApi::class)
class TimelineFlowTest {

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

    /** A box layer over 100–150 ms in the blob, a second one over 200–240 ms. */
    private fun boxes(base: Long) = LayerSet(baseEventTsUs = base)
        .withLayer(EventLayer(1, "盒子", LayerSet.paletteColor(1), visible = true))
        .withRule(LayerRule.BoxTime(1, 1, 20, 10, 40, 30, 100_000L, 150_000L))
        .withLayer(EventLayer(2, "盒子 2", LayerSet.paletteColor(2), visible = true))
        .withRule(LayerRule.BoxTime(2, 2, 0, 0, 48, 64, 200_000L, 240_000L))

    private fun open(scene: SyntheticScene): RecordingSession {
        val session = RecordingSession()
        onUi { session.open(scene.raw) }
        waitFor("the index and the first frame") { session.layerSet != null && session.lastStillFrameUs >= 0 }
        return session
    }

    private fun waitForCensus(session: RecordingSession) = waitFor("the census") {
        val set = session.layerSet
        set != null && session.stats.census?.let { it.complete && it.countsFor(set) } == true
    }

    @Test
    fun `the event counts and the census come on their own and follow the rules, not the visibility`() {
        val s = SyntheticScene.create(seed = 31)
        val session = open(s)
        try {
            waitFor("the event counts") { session.stats.histogram != null }
            val idx = onUi { session.index!! }
            assertEquals(idx.eventCount, onUi { session.stats.histogram!!.total })
            waitForCensus(session)
            assertEquals(idx.eventCount, onUi { session.stats.census!!.counted })
            // A rule edit: a new census, with the new layer's events.
            onUi { session.apply(boxes(idx.firstEventUs)) }
            waitForCensus(session)
            val census = onUi { session.stats.census!! }
            assertTrue(census.total(1) > 0 && census.total(2) > 0)
            assertEquals(idx.eventCount, census.layerIds().sumOf { census.total(it) })
            // Hiding a layer keeps the census (ids do not depend on visibility).
            onUi { session.setLayerVisible(1, false) }
            Thread.sleep(RecordingStats.CENSUS_DEBOUNCE_MS + 200)
            assertSame(census, onUi { session.stats.census })
            // An MLPF rule without a cache: the census waits; asked for, it runs.
            onUi { session.addNoiseRule(baf = false, radius = 1, dtTicks = 8, minSupport = 1, thresholdLogit128 = 0, hidden = true) }
            waitFor("the census to wait for the cache") { session.stats.censusWaiting != null }
            assertNull(onUi { session.stats.census })
            onUi { session.stats.censusNow() }
            waitForCensus(session)
            assertNull(onUi { session.stats.censusWaiting })
            val noise = onUi { session.layerSet!!.layers.last { it.kind == LayerKind.NOISE }.id }
            assertTrue(onUi { session.stats.census!!.total(noise) } > 0)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `the statistics wait while the recording plays`() {
        val s = SyntheticScene.create(seed = 32)
        val session = open(s)
        try {
            waitForCensus(session)
            onUi {
                session.apply(boxes(session.index!!.firstEventUs))
                session.changeSpeed(0.25f)
                session.togglePlay()
            }
            assertTrue(onUi { session.stats.paused })
            Thread.sleep(RecordingStats.CENSUS_DEBOUNCE_MS + 400)
            // Still waiting at the start: nothing counted while playing.
            val running = onUi { session.stats.census }
            assertTrue(running == null || running.counted == 0L)
            onUi { if (session.isPlaying) session.togglePlay() }
            assertFalse(onUi { session.stats.paused })
            // Paused, the position is the frame on screen (the engine's), and a report still on its way does not move it back.
            val (pos, engine) = onUi { session.positionRelUs to session.enginePositionUs - session.index!!.firstEventUs }
            assertEquals(engine, pos)
            Thread.sleep(300)
            assertEquals(pos, onUi { session.positionRelUs })
            waitForCensus(session)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `an edit undone before its census starts leaves the census of the rules on show`() {
        val s = SyntheticScene.create(seed = 36)
        val session = open(s)
        try {
            val base = onUi { session.index!!.firstEventUs }
            onUi { session.apply(boxes(base)) }
            waitForCensus(session)
            val before = onUi { session.stats.census!! }
            // A cut, undone within the debounce: the census queued for the cut must not take over.
            onUi {
                session.apply(session.layerSet!!.withLayer(EventLayer(3, "剪", LayerSet.paletteColor(3), visible = false))
                    .withRule(LayerRule.BoxTime(3, 3, 0, 0, 96, 64, 0L, 300_000L)))
                session.undo()
            }
            Thread.sleep(RecordingStats.CENSUS_DEBOUNCE_MS + 500)
            waitFor("the census to settle") { !session.stats.censusRunning }
            onUi {
                val census = session.stats.census!!
                assertTrue(census.countsFor(session.layerSet!!))
                assertSame(before, census)
                assertEquals(listOf(0, 1, 2), census.layerIds())
            }
            // A real change of the rules gets its own census.
            onUi {
                session.apply(session.layerSet!!.withLayerVisible(1, false).withRule(LayerRule.BoxTime(9, 1, 0, 0, 10, 10, 0L, 50_000L)))
            }
            waitForCensus(session)
            // The visible layers' fraction over whole bins: all layers 1, none 0.
            onUi {
                val census = session.stats.census!!
                val columns = CensusColumns.of(census)
                val ids = census.layerIds()
                val a = census.startUs.toDouble()
                val b = (census.startUs + census.binCount * census.binUs).toDouble()
                assertEquals(1.0, columns.fraction(ids, a, b), 1e-9)
                assertEquals(0.0, columns.fraction(emptyList(), a, b), 1e-9)
                val one = census.total(1).toDouble() / census.counted
                assertEquals(one, columns.fraction(listOf(1), a, b), 1e-9)
                // Cut through a bin, the fraction is that of the whole bins it touches.
                val mid = a + 2.5 * census.binUs
                assertEquals(columns.fraction(listOf(1), a + 2 * census.binUs, a + 3 * census.binUs), columns.fraction(listOf(1), mid, mid + 1.0), 1e-9)
            }
        } finally {
            onUi { session.close() }
        }
    }

    /** The window composed off screen around [session], driven by pointer events at window coordinates. */
    private class Window(val session: RecordingSession) {
        val scene = ImageComposeScene(1400, 900, Density(1f)) { App(session, AppActions({}, {}, {})) }
        var now = 1_000L

        fun frame() {
            now += 16
            scene.render(now * 1_000_000L)
        }

        fun send(
            type: PointerEventType,
            at: Offset,
            scroll: Offset = Offset.Zero,
            primary: Boolean = false,
            ctrl: Boolean = false,
            shift: Boolean = false,
            alt: Boolean = false,
            dtMs: Long = 20
        ) {
            now += dtMs
            scene.sendPointerEvent(
                type, at, scrollDelta = scroll, timeMillis = now,
                buttons = PointerButtons(isPrimaryPressed = primary),
                keyboardModifiers = PointerKeyboardModifiers(isCtrlPressed = ctrl, isShiftPressed = shift, isAltPressed = alt)
            )
            frame()
        }

        fun click(at: Offset, dtMs: Long = 500) {
            send(PointerEventType.Move, at, dtMs = dtMs)
            send(PointerEventType.Press, at, primary = true)
            send(PointerEventType.Release, at)
        }

        fun drag(from: Offset, to: Offset, ctrl: Boolean = false, shift: Boolean = false, alt: Boolean = false) {
            send(PointerEventType.Move, from, dtMs = 500)
            send(PointerEventType.Press, from, primary = true, ctrl = ctrl, shift = shift, alt = alt)
            for (k in 1..4) send(PointerEventType.Move, from + (to - from) * (k / 4f), primary = true, ctrl = ctrl, shift = shift, alt = alt)
            send(PointerEventType.Release, to, ctrl = ctrl, shift = shift, alt = alt)
        }

        // The time area's bands (dp = px at density 1).
        val body get() = session.timeline.bodyBounds
        val width get() = body.width - 8f
        fun x(tUs: Double) = body.left + session.timeline.viewport.xOf(tUs, width)
        val rulerY get() = body.top + 14f + 11f
        fun laneY(row: Int) = body.top + 74f + 18f * row + 9f - session.timeline.laneScrollPx
    }

    private fun <T> withWindow(session: RecordingSession, block: (Window) -> T): T {
        val window = onUi { Window(session).also { repeat(3) { _ -> it.frame() } } }
        try {
            return block(window)
        } finally {
            onUi { window.scene.close() }
        }
    }

    @Test
    fun `the wheel zooms about the pointer, a sideways wheel pans and a click on the ruler seeks`() {
        val s = SyntheticScene.create(seed = 33)
        val session = open(s)
        try {
            waitForCensus(session)
            withWindow(session) { win ->
                val duration = onUi { session.durationUs }
                onUi {
                    assertTrue(session.timeline.viewport.isWhole)
                    assertTrue("laid out: ${win.body}", win.body.width > 800f && win.body.top > 400f)
                }
                val at = Offset(onUi { win.body.left + win.width * 0.6f }, onUi { win.rulerY })
                val before = onUi { session.timeline.viewport.timeAt(at.x - win.body.left, win.width) }
                onUi { win.send(PointerEventType.Scroll, at, scroll = Offset(0f, -1f)) }
                onUi {
                    val v = session.timeline.viewport
                    assertEquals(duration / TimelineViewport.WHEEL_ZOOM, v.spanUs, 1.0)
                    assertEquals(before, v.timeAt(at.x - win.body.left, win.width), 1.0)
                }
                // Wheel down zooms back out.
                onUi { win.send(PointerEventType.Scroll, at, scroll = Offset(0f, 1f)) }
                assertTrue(onUi { session.timeline.viewport.isWhole })
                onUi { repeat(3) { win.send(PointerEventType.Scroll, at, scroll = Offset(0f, -1f)) } }
                val zoomed = onUi { session.timeline.viewport }
                onUi { win.send(PointerEventType.Scroll, at, scroll = Offset(1f, 0f)) }
                onUi {
                    val v = session.timeline.viewport
                    assertEquals(zoomed.spanUs, v.spanUs, 1e-6)
                    assertEquals(zoomed.startUs + Tl_WHEEL_PAN * zoomed.spanUs, v.startUs, 1.0)
                }
                // A click on the ruler seeks to the time under it.
                val seekAt = Offset(onUi { win.body.left + win.width * 0.3f }, onUi { win.rulerY })
                val want = onUi { session.timeline.viewport.timeAt(seekAt.x - win.body.left, win.width) }
                onUi { win.click(seekAt) }
                val usPerPx = onUi { session.timeline.viewport.usPerPx(win.width) }
                assertEquals(want, onUi { session.positionRelUs }.toDouble(), usPerPx + 1.0)
                val target = onUi { session.index!!.firstEventUs + session.positionRelUs }
                waitFor("the frame at the click") { session.lastStillFrameUs == target }
            }
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `zooming away from the playhead while it plays stops following, and pausing keeps the view`() {
        val s = SyntheticScene.create(seed = 37)
        val session = open(s)
        try {
            waitForCensus(session)
            withWindow(session) { win ->
                onUi {
                    session.changeSpeed(0.25f)
                    session.togglePlay()
                    win.frame()
                }
                assertTrue(onUi { session.timeline.follow })
                // Three notches in at 90 % of the width: the playhead (in the first tenth) is left of the new view.
                val at = Offset(onUi { win.body.left + win.width * 0.9f }, onUi { win.rulerY })
                onUi { repeat(3) { win.send(PointerEventType.Scroll, at, scroll = Offset(0f, -1f)) } }
                val view = onUi { session.timeline.viewport }
                onUi {
                    assertFalse("zooming away turns following off", session.timeline.follow)
                    assertFalse(view.isWhole)
                }
                // More frames while playing, then the pause: the view stays where the user put it.
                onUi { repeat(5) { win.frame() } }
                assertEquals(view, onUi { session.timeline.viewport })
                onUi {
                    session.togglePlay()
                    repeat(3) { win.frame() }
                }
                assertEquals(view, onUi { session.timeline.viewport })
                // A step while paused that lands outside does bring it into view.
                onUi {
                    session.step(RecordingSession.STEP_US)
                    repeat(2) { win.frame() }
                    val v = session.timeline.viewport
                    assertTrue(session.positionRelUs >= v.startUs && session.positionRelUs <= v.endUs)
                }
            }
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a click on a lane picks its layer, a double click on its rule shows that stretch, Ctrl+drag zooms to a range`() {
        val s = SyntheticScene.create(seed = 34)
        val session = open(s)
        try {
            onUi { session.apply(boxes(session.index!!.firstEventUs)) }
            waitForCensus(session)
            withWindow(session) { win ->
                // Lanes: row 0 the base, row 1 "盒子" (100–150 ms), row 2 "盒子 2".
                val onBlock = Offset(onUi { win.x(125_000.0) }, onUi { win.laneY(1) })
                onUi { win.click(onBlock) }
                assertEquals(1, onUi { session.selectedLayerId })
                // A second click within the double-click time on the same spot: the rule's stretch, from its start.
                onUi {
                    win.send(PointerEventType.Press, onBlock, primary = true, dtMs = 120)
                    win.send(PointerEventType.Release, onBlock)
                }
                onUi {
                    assertEquals("still selected after the double click", 1, session.selectedLayerId)
                    val v = session.timeline.viewport
                    assertEquals(60_000.0, v.spanUs, 1.0)
                    assertEquals(95_000.0, v.startUs, 1.0)
                    assertEquals(100_000L, session.positionRelUs)
                }
                // Ctrl+drag over the ruler: the view becomes the dragged range.
                val v = onUi { session.timeline.viewport }
                val a = Offset(onUi { win.x(v.startUs + 0.2 * v.spanUs) }, onUi { win.rulerY })
                val b = Offset(onUi { win.x(v.startUs + 0.7 * v.spanUs) }, onUi { win.rulerY })
                onUi { win.drag(a, b, ctrl = true) }
                onUi {
                    val z = session.timeline.viewport
                    assertEquals(0.5 * v.spanUs, z.spanUs, v.usPerPx(win.width) * 2)
                    assertEquals(v.startUs + 0.2 * v.spanUs, z.startUs, v.usPerPx(win.width) * 2)
                }
                // A drag on a lane pans.
                val before = onUi { session.timeline.viewport }
                val from = Offset(onUi { win.body.left + win.width * 0.5f }, onUi { win.laneY(2) })
                onUi { win.drag(from, from + Offset(100f, 0f)) }
                onUi {
                    val after = session.timeline.viewport
                    assertEquals(before.spanUs, after.spanUs, 1e-6)
                    assertEquals(before.startUs - 100 * before.usPerPx(win.width), after.startUs, before.usPerPx(win.width))
                }
            }
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `in edit mode the window's edges drag and Shift+drag draws a window`() {
        val s = SyntheticScene.create(seed = 35)
        val session = open(s)
        try {
            onUi { session.apply(boxes(session.index!!.firstEventUs)) }
            waitForCensus(session)
            withWindow(session) { win ->
                onUi {
                    session.toggleEditMode()
                    session.setPendingWindowRange(50_000L, 150_000L)
                    win.frame()
                }
                assertEquals(50_000L to 150_000L, onUi { session.pendingT0 to session.pendingT1 })
                val usPerPx = onUi { session.timeline.viewport.usPerPx(win.width) }
                // The right edge, 40 px later: the frame follows it.
                val edge = Offset(onUi { win.x(150_000.0) }, onUi { win.laneY(2) })
                onUi { win.drag(edge, edge + Offset(40f, 0f)) }
                onUi {
                    assertEquals(50_000L, session.pendingT0)
                    assertEquals(150_000.0 + 40 * usPerPx, session.pendingT1.toDouble(), usPerPx + 1.0)
                    assertEquals(session.pendingT1, session.positionRelUs)
                }
                // A click near an edge that does not move is no drag.
                val t1 = onUi { session.pendingT1 }
                onUi { win.click(Offset(win.x(t1.toDouble()), win.laneY(1))) }
                assertEquals(t1, onUi { session.pendingT1 })
                // Shift+drag on a lane draws a new window, right to left too.
                val a = Offset(onUi { win.x(260_000.0) }, onUi { win.laneY(1) })
                val b = Offset(onUi { win.x(200_000.0) }, onUi { win.laneY(1) })
                onUi { win.drag(a, b, shift = true) }
                onUi {
                    assertEquals(200_000.0, session.pendingT0.toDouble(), usPerPx + 1.0)
                    assertEquals(260_000.0, session.pendingT1.toDouble(), usPerPx + 1.0)
                }
                assertNotNull(onUi { session.stats.census })
            }
        } finally {
            onUi { session.close() }
        }
    }

    private fun RecordingSession.rule(id: Int): LayerRule = layerSet!!.rules.first { it.id == id }

    @Test
    fun `a click picks a rule, its edges and its body drag as one undoable edit each, snapping to the playhead`() {
        val s = SyntheticScene.create(seed = 38)
        val session = open(s)
        try {
            onUi { session.apply(boxes(session.index!!.firstEventUs)) }
            waitForCensus(session)
            withWindow(session) { win ->
                val usPerPx = onUi { session.timeline.viewport.usPerPx(win.width) }
                onUi { win.click(Offset(win.x(125_000.0), win.laneY(1))) }
                onUi {
                    assertEquals(1, session.selectedRuleId)
                    assertEquals(1, session.selectedLayerId)
                }
                // The end, 30 px later: the frame follows it, the rule keeps its place in the order.
                val end = Offset(onUi { win.x(150_000.0) }, onUi { win.laneY(1) })
                onUi { win.drag(end, end + Offset(30f, 0f)) }
                val longer = onUi { session.rule(1) }
                assertEquals(100_000L, longer.t0Us)
                assertEquals(150_000.0 + 30 * usPerPx, longer.t1Us.toDouble(), usPerPx + 1.0)
                onUi {
                    assertNull(session.ruleEditBase)
                    assertEquals(longer.t1Us, session.positionRelUs)
                    assertEquals(listOf(1, 2), session.layerSet!!.rules.map { it.id })
                    assertTrue(session.notice, session.notice.startsWith("规则 #1"))
                }
                // A new census for the new span.
                waitForCensus(session)
                // One undo takes the whole drag (four steps) back; the rule stays picked.
                onUi { session.undo() }
                onUi {
                    assertEquals(150_000L, session.rule(1).t1Us)
                    assertEquals(1, session.selectedRuleId)
                }
                // The body moves the whole window.
                val body = Offset(onUi { win.x(125_000.0) }, onUi { win.laneY(1) })
                onUi { win.drag(body, body + Offset(20f, 0f)) }
                val moved = onUi { session.rule(1) }
                assertEquals(50_000L, moved.t1Us - moved.t0Us)
                assertEquals(100_000.0 + 20 * usPerPx, moved.t0Us.toDouble(), usPerPx + 1.0)
                // The start dragged to 3 px past the playhead lands on it exactly; with Alt it does not snap.
                onUi {
                    session.seekRel(80_000L)
                    repeat(2) { win.frame() }
                }
                val start = Offset(onUi { win.x(moved.t0Us.toDouble()) }, onUi { win.laneY(1) })
                onUi { win.drag(start, Offset(win.x(80_000.0) + 3f, start.y)) }
                assertEquals(80_000L, onUi { session.rule(1).t0Us })
                onUi {
                    session.seekRel(60_000L)
                    repeat(2) { win.frame() }
                }
                val start2 = Offset(onUi { win.x(80_000.0) }, onUi { win.laneY(1) })
                onUi { win.drag(start2, Offset(win.x(60_000.0) + 3f, start2.y), alt = true) }
                val free = onUi { session.rule(1).t0Us }
                assertTrue("not snapped: $free", free != 60_000L)
                assertEquals(60_000.0 + 3 * usPerPx, free.toDouble(), usPerPx + 1.0)
                // Ctrl+Z in the middle of a drag: the drag so far becomes an edit and is undone; the rest of it does nothing.
                waitForCensus(session)
                val before = onUi { session.layerSet!! }
                val from = Offset(onUi { win.x(free.toDouble()) + 2f }, onUi { win.laneY(1) })
                onUi {
                    win.send(PointerEventType.Move, from, dtMs = 500)
                    win.send(PointerEventType.Press, from, primary = true)
                    win.send(PointerEventType.Move, from + Offset(15f, 0f), primary = true)
                    win.send(PointerEventType.Move, from + Offset(30f, 0f), primary = true)
                }
                onUi {
                    assertNotNull("a drag goes on", session.ruleEditBase)
                    assertTrue(session.rule(1).t0Us > free)
                    // The census from before the drag stays on show while it goes on.
                    assertTrue(session.stats.census!!.countsFor(session.ruleEditBase!!))
                    session.undo()
                }
                onUi {
                    win.send(PointerEventType.Move, from + Offset(45f, 0f), primary = true)
                    win.send(PointerEventType.Release, from + Offset(45f, 0f))
                }
                onUi {
                    assertNull(session.ruleEditBase)
                    assertEquals(before, session.layerSet)
                }
            }
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `clicks go through rules lying on each other, and the picked rule starts, ends, stops and goes by command`() {
        val s = SyntheticScene.create(seed = 39)
        val session = open(s)
        try {
            val base = onUi { session.index!!.firstEventUs }
            // Layer 1 gets a second rule over 120–200 ms, on top of its 100–150 ms box.
            onUi { session.apply(boxes(base).withRule(LayerRule.BoxTime(3, 1, 0, 0, 96, 64, 120_000L, 200_000L))) }
            waitForCensus(session)
            withWindow(session) { win ->
                val at = Offset(onUi { win.x(130_000.0) }, onUi { win.laneY(1) })
                onUi { win.click(at) }
                assertEquals(3, onUi { session.selectedRuleId })
                onUi { win.click(at) }
                assertEquals(1, onUi { session.selectedRuleId })
                onUi { win.click(at) }
                assertEquals(3, onUi { session.selectedRuleId })
                // A click on the lane where no rule lies keeps the layer, unpicks the rule.
                onUi { win.click(Offset(win.x(250_000.0), win.laneY(1))) }
                onUi {
                    assertEquals(0, session.selectedRuleId)
                    assertEquals(1, session.selectedLayerId)
                    session.selectRule(3)
                }
            }
            // [ and ]: start and end at the frame on screen, as near as the rule allows.
            onUi {
                session.seekRel(60_000L)
                session.setRuleStartHere()
            }
            assertEquals(60_000L to 200_000L, onUi { session.rule(3).let { it.t0Us to it.t1Us } })
            onUi {
                session.seekRel(50_000L)
                session.setRuleEndHere()
            }
            assertEquals(60_000L to 70_000L, onUi { session.rule(3).let { it.t0Us to it.t1Us } })
            onUi {
                session.setRuleEndHere()
                assertTrue(session.notice, session.notice.contains("没有变"))
            }
            // Disabled: no longer counted, still listed.
            onUi { session.setRuleEnabled(3, false) }
            waitForCensus(session)
            onUi {
                assertFalse(session.rule(3).enabled)
                assertTrue(session.stats.census!!.rules.none { it.id == 3 })
            }
            // Deleted: the layer stays, nothing is picked; undo brings it back.
            onUi { session.deleteRule(3) }
            onUi {
                assertEquals(listOf(1, 2), session.layerSet!!.rules.map { it.id })
                assertNotNull(session.layerSet!!.layer(1))
                assertEquals(0, session.selectedRuleId)
                session.undo()
                assertEquals(listOf(1, 2, 3), session.layerSet!!.rules.map { it.id })
            }
            // Picking another layer unpicks a rule of this one.
            onUi {
                session.selectRule(3)
                assertEquals(1, session.selectedLayerId)
                session.selectLayer(2)
                assertEquals(0, session.selectedRuleId)
            }
        } finally {
            onUi { session.close() }
        }
    }

    private companion object {
        /** The pan of one sideways wheel notch (Timeline.kt's Tl.WHEEL_PAN). */
        const val Tl_WHEEL_PAN = 0.12
    }
}
