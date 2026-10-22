    private data class RgbFrameRequest(val revision: Long, val frame: OwnedRgbFrame,
        val roi: DagrLiveRoi, val receivedNs: Long, val captureNs: Long?)
    private data class RgbPrefetchJob(val request: RgbFrameRequest, val work: DagrLiveWork?,
        val ready: DagrLiveRgbFrameStage?)
    private var pendingRgbFrame: RgbFrameRequest? = null
    private val preparedRgbFrames=java.util.IdentityHashMap<OwnedRgbFrame,DagrLiveRgbFrameStage>()
    private var latestPreparedRgbFrame: OwnedRgbFrame? = null
    private var rgbOnlyResult: RgbDetectionObservation? = null
    private var rgbOnlyCompletedNs=0L
    private var nextRgbFrameNs=0L
    private var prefetchTimer: java.util.concurrent.ScheduledFuture<*>? = null
    private var prefetchTicket=0L
    private var prefetchRunning=false
    private var rgbFramesComputed=0L
    private var rgbFramesReplaced=0L
    private var rgbOnlyPublished=0L

    private fun clearRgbPrefetchLocked() {
        pendingRgbFrame=null;preparedRgbFrames.clear();latestPreparedRgbFrame=null
        rgbOnlyResult=null;rgbOnlyCompletedNs=0L;nextRgbFrameNs=0L
        if(!prefetchRunning) {
            prefetchTicket++;prefetchTimer?.cancel(false);prefetchTimer=null
            if(prefetchRgb)rgbScheduled=false
        }
    }

    private fun trimPreparedRgbLocked() {
        val keepFrame=pairedPrefixImage?.frame
        val pendingFrame=pending?.second?.frame
        val it=preparedRgbFrames.keys.iterator()
        while(it.hasNext()) {
            val f=it.next()
            if(f !== latestPreparedRgbFrame && f !== keepFrame && f !== pendingFrame)it.remove()
        }
    }

    private fun frameAdmissibleLocked(r:RgbFrameRequest):Boolean {
        refreshLocked()
        return !closed && !paused && error==null && r.revision==revision &&
            r.roi==roi && nanoTime()-r.receivedNs in 0L..500_000_000L
    }

    /** One replaceable RGB request, one event-prefix request, and the existing single
     * RGB worker. A waiting frame-rate timer never delays an already-ready event prefix. */
    private fun scheduleInterframeRgbLocked() {
        if(closed || paused || error!=null || prefetchRunning)return
        val work=pending?.second?.takeUnless { rgbStageSlotFullLocked() }
        val frame=pendingRgbFrame
        if(work==null && frame==null)return
        val ready=work?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
        val workAt=if(work==null)Long.MAX_VALUE else if(ready!=null)nextInferenceNs
            else maxOf(nextInferenceNs,nextRgbFrameNs)
        val frameAt=if(frame==null)Long.MAX_VALUE else maxOf(nextInferenceNs,nextRgbFrameNs)
        val delay=(minOf(workAt,frameAt)-nanoTime()).coerceAtLeast(0L)
        // A queued callback may have started waiting for this lock. Its ticket prevents
        // it from consuming a request after cancellation/replacement.
        prefetchTicket++;val ticket=prefetchTicket
        prefetchTimer?.cancel(false)
        rgbScheduled=true
        prefetchTimer=rgbWorker.schedule({
            val job=synchronized(lock) {
                if(ticket!=prefetchTicket)return@schedule
                prefetchTimer=null;refreshLocked()
                if(closed || paused || error!=null || nextInferenceNs>nanoTime()) {
                    rgbScheduled=false;scheduleRgbLocked();return@schedule
                }
                val candidate=pending?.takeUnless { rgbStageSlotFullLocked() }
                val cached=candidate?.second?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
                val canPrepare=nanoTime()>=nextRgbFrameNs
                val chosen=if(candidate!=null && (cached!=null || canPrepare)) {
                    pending=null
                    val w=candidate.second
                    RgbPrefetchJob(RgbFrameRequest(candidate.first,w.frame,w.roi,w.rgbReceivedNs,w.rgbCaptureHostNs),w,cached)
                } else if(canPrepare && pendingRgbFrame!=null) {
                    RgbPrefetchJob(pendingRgbFrame!!.also { pendingRgbFrame=null },null,null)
                } else null
                if(chosen==null) {
                    rgbScheduled=false;scheduleRgbLocked();return@schedule
                }
                prefetchRunning=true;chosen
            }
            try {
                val valid=synchronized(lock) { frameAdmissibleLocked(job.request) &&
                    (job.work==null || admissibleLocked(job.request.revision,job.work)) }
                if(valid) {
                    if(processor==null)processor=factory()
                    // Loading the model does not make an old request fresh again.
                    if(synchronized(lock) { frameAdmissibleLocked(job.request) &&
                            (job.work==null || admissibleLocked(job.request.revision,job.work)) }) {
                        val p=processor as? DagrLiveRgbPrefetchInference
                            ?: error("Independent RGB mode requires a prefetch-capable processor")
                        var computed=false
                        val readyFrame=job.ready ?: run {
                            val start=nanoTime()
                            synchronized(lock) { nextRgbFrameNs=start+50_000_000L }
                            val r=p.prepareRgbFrame(job.request.frame,job.request.roi)
                            computed=true
                            synchronized(lock) {
                                nextInferenceNs=maxOf(nextInferenceNs,nanoTime()+cooldownNs(nanoTime()-start).coerceIn(0L,1_000_000_000L))
                            }
                            r
                        }
                        check(readyFrame.frame === job.request.frame && readyFrame.roi==job.request.roi)
                        synchronized(lock) {
                            refreshLocked()
                            if(!closed && !paused && job.request.revision==revision) {
                                if(computed) {
                                    rgbFramesComputed++
                                    preparedRgbFrames[readyFrame.frame]=readyFrame
                                    if(latestPreparedRgbFrame?.timestampNs?.let { it<=readyFrame.frame.timestampNs } != false)
                                        latestPreparedRgbFrame=readyFrame.frame
                                    if(rgbOnlyResult?.timestampNs?.let { it<=readyFrame.observation.timestampNs } != false) {
                                        rgbOnlyResult=readyFrame.observation;rgbOnlyCompletedNs=nanoTime();rgbOnlyPublished++
                                    }
                                    if(pendingRgbFrame?.frame === readyFrame.frame)pendingRgbFrame=null
                                }
                                if(job.work!=null) {
                                    val now=nanoTime()
                                    val output=DagrLiveRgbStage(job.work,readyFrame.input,readyFrame.image,
                                        now,now,now,readyFrame.qnnPostRunMode,true,readyFrame.readyNs)
                                    rgbStagesPrepared++
                                    if(staged!=null) { droppedWindows++;windowsReplaced++;stagedReplaced++ }
                                    staged=job.request.revision to output
                                    scheduleEventLocked()
                                }
                                trimPreparedRgbLocked()
                            }
                        }
                    } else synchronized(lock) { if(job.work!=null) {droppedWindows++;windowsStale++} }
                } else synchronized(lock) { if(job.work!=null) {droppedWindows++;windowsStale++} }
            } catch(t:Throwable) {
                synchronized(lock) { if(!closed && job.request.revision==revision) {error="DAGr：${t.message}";result=null} }
            } finally {
                synchronized(lock) {prefetchRunning=false;rgbScheduled=false;scheduleRgbLocked()}
            }
        },delay,TimeUnit.NANOSECONDS)
    }
