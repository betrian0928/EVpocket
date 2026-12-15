package com.example.handyevent.desktop

import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.EventQueue

/**
 * The edit mode end to end on a real session (UI thread = the AWT event thread, as in the window): click or drag in
 * the frame on screen, give the selection a window, commit it, and the B view of the next frame must equal the
 * accumulation computed from the event list without the committed rule's events.
 */
class EditFlowTest {

    private fun <T> onUi(block: () -> T): T {
        var result: Result<T>? = null
        EventQueue.invokeAndWait { result = runCatching(block) }
        return result!!.getOrThrow()
    }

    private fun waitFor(what: String, timeoutMs: Long = 30_000L, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!onUi(condition)) {
            check(System.currentTimeMillis() < deadline) { "timed out waiting for $what" }
            Thread.sleep(10)
        }
    }

    /** A session on [scene] paused at [atRelUs] with a still frame of [windowUs]. */
    private fun openAt(scene: SyntheticScene, atRelUs: Long, windowUs: Long = 10_000L): RecordingSession {
        val session = RecordingSession()
        onUi { session.open(scene.raw) }
        waitFor("the index and the first frame") { session.layerSet != null && session.lastStillFrameUs >= 0 }
        onUi {
            session.changeWindow(windowUs)
            session.seekRel(atRelUs)
        }
        val target = onUi { session.index!!.firstEventUs + session.positionRelUs }
        waitFor("the frame") { session.lastStillFrameUs == target }
        return session
    }

    /** The session's own still frame, drawn as the window draws it while paused. */
    private fun shown(session: RecordingSession): IntArray = onUi {
        val p = session.presenter!!
        IntArray(p.width * p.height).also { p.render(it, session.windowUs, 0L) }
    }

    private fun commitAndWait(session: RecordingSession, kind: LayerEdits.Commit) {
        val before = session.stillFrames
        onUi { session.commit(kind) }
        waitFor("the refreshed frame") { session.stillFrames > before }
    }

    @Test
    fun `a click takes the cluster with its shape and a cut removes exactly its events from the B view`() {
        val scene = SyntheticScene.create(noise = 2_000)
        val session = openAt(scene, atRelUs = 150_000L)
        try {
            onUi { session.toggleEditMode() }
            assertTrue(onUi { session.editMode })
            onUi { session.selectAt(30, 20) }
            val box = onUi { session.pendingBox }
            assertNotNull(onUi { session.pendingInfo }, box)
            box!!
            // The blob (x 20..39, y 10..29) with ClusterSelector's 3 px margin, maybe a few noise pixels it linked.
            assertTrue("box $box", box.x0 <= 17 && box.y0 <= 7 && box.x1 >= 43 && box.y1 >= 33)
            assertTrue("box $box", box.width <= 36 && box.height <= 36)
            assertNotNull(box.shape)
            val position = onUi { session.positionRelUs }
            assertEquals(LayerEdits.defaultWindowStart(position), onUi { session.pendingT0 })
            assertEquals(LayerEdits.defaultWindowStart(position) + LayerEdits.DEFAULT_WINDOW_US, onUi { session.pendingT1 })

            commitAndWait(session, LayerEdits.Commit.CUT)
            val set = onUi { session.layerSet }!!
            val layer = set.layers.single()
            assertFalse(layer.visible)
            assertEquals(layer.id, onUi { session.selectedLayerId })
            assertNull(onUi { session.pendingBox })
            assertTrue(onUi { session.dirty })
            val rule = set.rules.single() as LayerRule.Track
            assertEquals(box.shape, rule.keys.single().mask)

            // The next frame (B view) is the accumulation without the track's events.
            val base = set.baseEventTsUs
            val target = onUi { session.lastStillFrameUs }
            val expected = scene.expected(target, 10_000L, shown = { i ->
                !rule.matches(scene.x(i), scene.y(i), scene.p(i), scene.ts[i] - base)
            })
            assertArrayEquals(expected, shown(session))
            // And the blob's pixels are empty in it.
            for (y in 12 until 28) for (x in 22 until 38) assertEquals(DesktopPresenter.ACCUM_BG, expected[y * SyntheticScene.W + x])

            // Undo brings the set back and forgets the selection of the removed layer.
            val before = onUi { session.stillFrames }
            onUi { session.undo() }
            waitFor("the frame after undo") { session.stillFrames > before }
            assertEquals(LayerSet(baseEventTsUs = base), onUi { session.layerSet })
            assertEquals(0, onUi { session.selectedLayerId })
            assertArrayEquals(scene.expected(target, 10_000L), shown(session))
            // The commit put its one keyframe at the tap's time, the middle of the 10 ms window it was measured over.
            assertEquals(LayerEdits.keyTimeFor(position, 10_000L), rule.keys.single().tUs)

            // Redo brings the cut back, exactly; then nothing is left to redo.
            assertTrue(onUi { session.canRedo })
            val beforeRedo = onUi { session.stillFrames }
            onUi { session.redo() }
            waitFor("the frame after redo") { session.stillFrames > beforeRedo }
            assertEquals(set, onUi { session.layerSet })
            assertFalse(onUi { session.canRedo })
            assertTrue(onUi { session.canUndo })
            // A new edit after an undo forks the history: what was undone can no longer be redone.
            onUi { session.undo() }
            assertTrue(onUi { session.canRedo })
            onUi { session.setBaseVisible(false) }
            assertFalse(onUi { session.canRedo })
            onUi { session.redo() }                                 // nothing to redo: the set stays
            assertFalse(onUi { session.layerSet }!!.baseVisible)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a second tap on the object becomes a keyframe of the committed track`() {
        val scene = SyntheticScene.create(noise = 2_000)
        val session = openAt(scene, atRelUs = 150_000L)
        try {
            onUi { session.toggleEditMode() }
            onUi { session.selectAt(30, 20) }
            assertNull(onUi { session.keyTarget })            // nothing committed yet
            commitAndWait(session, LayerEdits.Commit.CUT)
            val first = onUi { session.layerSet }!!.rules.single() as LayerRule.Track

            // Step on and tap the object again: the committed layer is still selected, so its track is the target.
            onUi { session.seekRel(250_000L) }
            val target = onUi { session.index!!.firstEventUs + session.positionRelUs }
            waitFor("the frame") { session.lastStillFrameUs == target }
            onUi { session.selectAt(30, 20) }
            assertEquals(first.id, onUi { session.keyTarget }?.id)
            val position = onUi { session.positionRelUs }
            val before = onUi { session.stillFrames }
            onUi { session.addKey() }
            waitFor("the refreshed frame") { session.stillFrames > before }

            val track = onUi { session.layerSet }!!.rules.single() as LayerRule.Track
            assertEquals(2, track.keys.size)
            assertEquals(LayerEdits.keyTimeFor(position, 10_000L), track.keys[1].tUs)
            assertNotNull(track.keys[1].mask)
            assertEquals(first.t0Us, track.t0Us)                 // inside the old span: both ends stay
            assertEquals(first.t1Us, track.t1Us)
            assertEquals(track.id, onUi { session.selectedRuleId })
            assertNull(onUi { session.pendingBox })
            assertTrue(onUi { session.notice }, onUi { session.notice }.contains("共 2 帧"))

            // One undo takes the keyframe back off.
            val beforeUndo = onUi { session.stillFrames }
            onUi { session.undo() }
            waitFor("the frame after undo") { session.stillFrames > beforeUndo }
            assertEquals(first, onUi { session.layerSet }!!.rules.single())
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `follow fills the committed track with keyframes in one undoable edit`() {
        val scene = SyntheticScene.create(noise = 2_000)
        val session = openAt(scene, atRelUs = 100_000L)
        try {
            onUi { session.toggleEditMode() }
            onUi { session.selectAt(30, 20) }
            commitAndWait(session, LayerEdits.Commit.CUT)
            val first = onUi { session.layerSet }!!.rules.single() as LayerRule.Track
            val before = onUi { session.layerSet }
            onUi { session.followSelectedTrack() }
            waitFor("the follow") { !session.followRunning && session.layerSet !== before }
            val track = onUi { session.layerSet }!!.rules.single() as LayerRule.Track
            // The blob holds still, so every 40 ms step finds it again until the recording (300 ms) ends.
            assertTrue("keys ${track.keys.map { it.tUs }}", track.keys.size >= 4)
            assertEquals(first.keys.single(), track.keys.first())
            assertTrue(track.keys.zipWithNext().all { (a, b) -> b.tUs - a.tUs >= 20_000L })
            assertTrue(onUi { session.notice }, onUi { session.notice }.startsWith("跟踪 → 层 ${first.layerId}"))
            // A bad step: "－关键帧" drops the keyframe nearest to the frame on screen (here the tapped one) and keeps
            // the span; an undo puts it back.
            val beforeRemove = onUi { session.stillFrames }
            onUi { session.removeKey() }
            waitFor("the frame after removing a keyframe") { session.stillFrames > beforeRemove }
            val fewer = onUi { session.layerSet }!!.rules.single() as LayerRule.Track
            assertEquals(track.keys.size - 1, fewer.keys.size)
            assertEquals(track.keys.drop(1), fewer.keys)
            assertEquals(track.t0Us, fewer.t0Us)
            assertEquals(track.t1Us, fewer.t1Us)
            assertTrue(onUi { session.notice }, onUi { session.notice }.startsWith("删掉关键帧"))
            val beforeUndoRemove = onUi { session.stillFrames }
            onUi { session.undo() }
            waitFor("the frame after undoing it") { session.stillFrames > beforeUndoRemove }
            assertEquals(track, onUi { session.layerSet }!!.rules.single())
            // "." jumps to the next keyframe after the frame on screen, exactly at its time; "," back to the tapped one.
            val position = onUi { session.positionRelUs }
            val base = onUi { session.index!!.firstEventUs }
            val next = track.keys.first { it.tUs > position }.tUs
            onUi { session.seekToKey(1) }
            waitFor("the keyframe's frame") { session.lastStillFrameUs == base + next }
            assertEquals(next, onUi { session.positionRelUs })
            assertTrue(onUi { session.notice }, onUi { session.notice }.startsWith("关键帧 "))
            val prev = track.keys.last { it.tUs < next }.tUs
            onUi { session.seekToKey(-1) }
            waitFor("the previous keyframe's frame") { session.lastStillFrameUs == base + prev }
            assertEquals(prev, onUi { session.positionRelUs })
            // One undo takes the whole follow back.
            val beforeUndo = onUi { session.stillFrames }
            onUi { session.undo() }
            waitFor("the frame after undo") { session.stillFrames > beforeUndo }
            assertEquals(first, onUi { session.layerSet }!!.rules.single())
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a new commit is the target of the keyframe and follow commands, not a rule picked before it`() {
        val scene = SyntheticScene.create(noise = 2_000)
        val session = openAt(scene, atRelUs = 150_000L)
        try {
            onUi { session.toggleEditMode() }
            onUi { session.selectAt(30, 20) }
            commitAndWait(session, LayerEdits.Commit.LABEL)       // labelled: the blob stays tappable in the B view
            val first = onUi { session.layerSet }!!.rules.single()
            onUi { session.selectRule(first.id) }                 // picked, as a follow or the timeline leaves it
            onUi { session.selectAt(30, 20) }
            commitAndWait(session, LayerEdits.Commit.LABEL)
            val second = onUi { session.layerSet }!!.rules.last()
            assertTrue(first.id != second.id)
            assertEquals(second.id, onUi { session.selectedRuleId })
            assertEquals(second.id, onUi { session.keyTarget }?.id)
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a drag makes a box rule - window chips, start and end here - isolate shows the layer alone`() {
        val scene = SyntheticScene.create()
        val session = openAt(scene, atRelUs = 200_000L, windowUs = 20_000L)
        try {
            onUi { session.toggleEditMode() }
            onUi { session.selectBox(50, 30, 80, 60) }
            assertEquals(LayerEdits.Selection(50, 30, 80, 60), onUi { session.pendingBox })
            assertTrue(onUi { session.pendingInfo }.startsWith("框选 30×30 @ (50,30)"))
            val here = onUi { session.positionRelUs }
            assertEquals(200_000L, here)
            onUi { session.setPendingWindowLength(100_000L) }
            val t0 = onUi { session.pendingT0 }
            assertEquals(LayerEdits.defaultWindowStart(here), t0)
            assertEquals(t0 + 100_000L, onUi { session.pendingT1 })
            // [ moves the start to the frame on screen and keeps the later end.
            onUi { session.setPendingStartHere() }
            assertEquals(here, onUi { session.pendingT0 })
            assertEquals(t0 + 100_000L, onUi { session.pendingT1 })
            // ] ends the window at the frame; with the start on the frame itself the start moves 10 ms back (the phone's
            // 终点 button, LayerEdits.windowEndingAt).
            onUi { session.setPendingEndHere() }
            assertEquals(here - LayerEdits.MIN_WINDOW_US, onUi { session.pendingT0 })
            assertEquals(here, onUi { session.pendingT1 })
            // To the end keeps the start and runs past the last event.
            onUi { session.setPendingToEnd() }
            assertEquals(here - LayerEdits.MIN_WINDOW_US, onUi { session.pendingT0 })
            assertEquals(onUi { session.durationUs } + 1L, onUi { session.pendingT1 })
            onUi { session.setPendingEndHere() }
            val window = onUi { session.pendingT0 to session.pendingT1 }
            assertEquals(here - LayerEdits.MIN_WINDOW_US to here, window)

            commitAndWait(session, LayerEdits.Commit.ISOLATE)
            val set = onUi { session.layerSet }!!
            val rule = set.rules.single()
            assertEquals(LayerRule.BoxTime(1, 1, 50, 30, 80, 60, window.first, window.second), rule)
            assertFalse(set.baseVisible)
            assertTrue(set.layer(1)!!.visible)
            // B view with the layer isolated: only the box's events inside the window are left.
            val base = set.baseEventTsUs
            val target = onUi { session.lastStillFrameUs }
            assertArrayEquals(
                scene.expected(target, 20_000L, shown = { i -> rule.matches(scene.x(i), scene.y(i), scene.p(i), scene.ts[i] - base) }),
                shown(session)
            )
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a click made while the frame is being presented again waits for it and selects what a click on the finished frame does`() {
        // A refresh (after every edit) empties the engine's activity map and fills it as it presents; a click read
        // then saw part of the frame or none of it (2026-11-28, EVIMO2 taps from the command line).
        val scene = SyntheticScene.create(noise = 2_000)
        val session = openAt(scene, atRelUs = 150_000L)
        try {
            onUi { session.toggleEditMode() }
            onUi { session.selectAt(30, 20) }
            val reference = onUi { session.pendingInfo }
            assertNotNull(onUi { session.pendingBox })
            onUi { session.clearPending() }
            onUi {
                session.changeWindow(session.windowUs)       // presents the same frame again
                session.selectAt(30, 20)                     // in the same breath: the frame is not ready yet
            }
            waitFor("the click that waited for the frame") { !session.selectionDeferred && session.pendingBox != null }
            assertEquals(reference, onUi { session.pendingInfo })
            // A seek of the user's drops a click still waiting for the old frame.
            onUi { session.clearPending() }
            val waited = onUi {
                session.changeWindow(session.windowUs)
                session.selectAt(30, 20)
                val deferred = session.selectionDeferred
                session.seekRel(session.positionRelUs + 20_000L)
                deferred
            }
            assertFalse(onUi { session.selectionDeferred })
            val target = onUi { session.index!!.firstEventUs + session.positionRelUs }
            waitFor("the new frame") { session.lastStillFrameUs == target }
            // (Only when the click did wait: a refresh of this tiny scene can finish before the click is made.)
            if (waited) assertNull("the dropped click selected nothing", onUi { session.pendingBox })
        } finally {
            onUi { session.close() }
        }
    }

    @Test
    fun `a click on empty space selects nothing and says why - leaving edit mode drops the selection`() {
        val scene = SyntheticScene.create(noise = 0)
        val session = openAt(scene, atRelUs = 150_000L)
        try {
            onUi { session.selectAt(80, 50) }
            assertNull("outside edit mode a click does nothing", onUi { session.pendingBox })
            onUi { session.toggleEditMode() }
            onUi { session.selectAt(80, 50) }
            assertNull(onUi { session.pendingBox })
            assertEquals("此处 10 ms 内没有事件", onUi { session.pendingInfo })
            onUi { session.selectAt(25, 15) }
            assertNotNull(onUi { session.pendingBox })
            onUi { session.commit(LayerEdits.Commit.LABEL) }
            assertTrue(onUi { session.layerSet }!!.layer(1)!!.visible)
            onUi { session.selectBox(0, 0, 10, 10) }
            onUi { session.toggleEditMode() }
            assertNull(onUi { session.pendingBox })
            assertEquals(-1L, onUi { session.pendingT0 })
        } finally {
            onUi { session.close() }
        }
    }
}
