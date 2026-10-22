// Trained MOS_S (SSLA) inference on the phone.
//
// This is the real network, not the MOS_S-lite approximation: 3x3 scatter/gather with a
// distinct projection per patch offset, a per-patch recurrent state advanced one event at a
// time, SparseMaxPool, inference-time TemporalDropout, and the folded YOLOX head.
//
// The per-event streaming here is not an approximation of the training-time formulation.
// PyTorch sorts each patch's events by time and runs a segmented scan; processing events in
// global time order and updating each of the 9 patches they touch produces the identical
// sequence per patch, and a from-scratch reference was verified against the trained model
// layer by layer (max abs difference 5e-7 across all 14 layers, event counts and site sets
// exactly equal). The device is therefore free to stream.

#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include "mos_vulkan.h"
#include <android/log.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <chrono>
#include <sched.h>
#include <unistd.h>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kMagic = 0x4D4F5357;  // 'MOSW'
constexpr uint32_t kSupportedVersion = 2;
constexpr int kTypeAttention = 0;
constexpr int kTypeMaxPool = 1;
constexpr int kTypeDropout = 2;
constexpr float kNormEpsilon = 1e-5f;

struct Layer {
    int type = 0;
    int kh = 0, kw = 0, sh = 0, sw = 0;
    int inSize = 0, hidden = 0;
    bool hasInputProj = false;
    int window = 0;  // TemporalDropout

    // Learned weights. scatter is (P, hidden, in) and gather (P, hidden, hidden); both are
    // applied as x * W^T, matching nn.functional.linear in the reference implementation.
    std::vector<float> scatter, gather, wq, wv, wg, wo, gamma, beta, inputProj;

    // Load-time fusion. q = Wq * (scatter_pos * f) is one (hidden x in) matrix per offset,
    // and the output path gather_pos * (Wo * o) is one (hidden x hidden) matrix, so the six
    // matrix-vector products per offset collapse to four and the three widest of them
    // shrink from hidden x hidden to hidden x in. Purely an association change: the parity
    // test still holds the result to the trained model.
    std::vector<float> fusedQ, fusedV, fusedG, fusedOut;

    // Recurrent state, one vector per patch. Reset at each window by default, which is what
    // the model was trained with: its scan primitive takes no initial state and starts from
    // zero every forward, so every training sample was one window seen from nothing. An
    // earlier comment here asserted the opposite; carrying state was measured and changes the
    // feature grid by as much as the signal itself.
    std::vector<float> state;
    std::vector<uint8_t> stateValid;
    int gridH = 0, gridW = 0;  // grid this layer operates on
};

struct Head {
    int width = 0, classes = 0, stride = 0;
    std::vector<float> clsConvW, clsConvB, regConvW, regConvB;
    std::vector<float> clsPredW, clsPredB, regPredW, regPredB, objPredW, objPredB;
};

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/**
 * y = W * x with W stored row-major as (rows, cols); x has cols entries.
 *
 * The accumulation is explicitly four-wide. A single scalar accumulator makes the inner
 * loop one long floating-point dependency chain, and without -ffast-math the compiler may
 * not reassociate it, so it emits scalar code and leaves most of the core idle. Fixing the
 * summation order here rather than enabling fast-math keeps the arithmetic deterministic:
 * the order is the same on every run and on every device, so the parity test still means
 * something.
 */
inline void matvec(const float* w, const float* x, float* y, int rows, int cols) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    const int wide = cols & ~3;
    for (int r = 0; r < rows; ++r) {
        const float* row = w + static_cast<size_t>(r) * cols;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int c = 0; c < wide; c += 4) {
            acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(x + c));
        }
        float total = vaddvq_f32(acc);
        for (int c = wide; c < cols; ++c) total += row[c] * x[c];
        y[r] = total;
    }
#else
    for (int r = 0; r < rows; ++r) {
        const float* row = w + static_cast<size_t>(r) * cols;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int c = 0;
        for (; c + 3 < cols; c += 4) {
            a0 += row[c] * x[c]; a1 += row[c + 1] * x[c + 1];
            a2 += row[c + 2] * x[c + 2]; a3 += row[c + 3] * x[c + 3];
        }
        float total = (a0 + a1) + (a2 + a3);
        for (; c < cols; ++c) total += row[c] * x[c];
        y[r] = total;
    }
#endif
}

/**
 * A fixed set of workers that outlive the window.
 *
 * Creating threads per window was measured to cost about a millisecond each on this device --
 * spreading the head over seven of them made it five times slower, because the work was
 * smaller than the cost of asking for it. Anything inside a window that wants parallelism has
 * to borrow threads that already exist.
 */
class WorkerPool {
public:
    explicit WorkerPool(int workers) : workers_(std::max(1, workers)) {
        for (int i = 1; i < workers_; ++i) {
            threads_.emplace_back([this, i] { loop(i); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (auto& thread : threads_) if (thread.joinable()) thread.join();
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    int size() const { return workers_; }

    /** Runs body(index) for index in [0, size()) and returns when all of them have finished. */
    void run(const std::function<void(int)>& body) {
        if (workers_ == 1) { body(0); return; }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            body_ = &body;
            remaining_ = workers_ - 1;
            ++generation_;
        }
        wake_.notify_all();
        body(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return remaining_ == 0; });
        body_ = nullptr;
    }

private:
    void loop(int index) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(int)>* body = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                if (stopping_) return;
                seen = generation_;
                body = body_;
            }
            if (body != nullptr) (*body)(index);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_ == 0) done_.notify_one();
            }
        }
    }

    const int workers_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(int)>* body_ = nullptr;
    uint64_t generation_ = 0;
    int remaining_ = 0;
    bool stopping_ = false;
};

class MosEngine {
public:
    MosEngine(const uint8_t* blob, size_t size, int sensorWidth, int sensorHeight) {
        parse(blob, size);
        fuseWeights();
        sensorWidth_ = sensorWidth > 0 ? sensorWidth : frameW_;
        sensorHeight_ = sensorHeight > 0 ? sensorHeight : frameH_;
        computeCrop();
        allocateState();
    }

    int frameHeight() const { return frameH_; }
    int frameWidth() const { return frameW_; }
    int gridHeight() const { return gridH_; }
    int gridWidth() const { return gridW_; }
    int channels() const { return lastHidden_; }
    int headStride() const { return head_.stride; }
    int threads() const { return threadCount_; }
    int cropX0() const { return cropX0_; }
    int cropY0() const { return cropY0_; }
    int cropWidth() const { return cropW_; }
    int cropHeight() const { return cropH_; }

    /**
     * Clears every recurrent state. Only for tests and stream restarts.
     *
     * The GPU keeps its own copy of the states, so clearing only the host's would leave the
     * two halves of the engine disagreeing about how much history they carry -- and silently,
     * because each layer still passes its own parity check.
     */
    void reset() {
        for (auto& layer : layers_) {
            std::fill(layer.state.begin(), layer.state.end(), 0.0f);
            std::fill(layer.stateValid.begin(), layer.stateValid.end(), 0u);
        }
        if (gpu_) gpu_->resetState();
    }

    /**
     * Runs one micro-batch of events and returns the dense feature grid the head consumes.
     * Events must be non-decreasing in time; x/y are already in model coordinates.
     */
    /**
     * The CPU reference for one window. Like the GPU path it starts from zero state by
     * default, because that is what the model was trained on: the scan primitive takes no
     * initial state. Leaving the two paths disagreeing about this would make them diverge on
     * the second call while still passing every single-window parity test.
     */
    void process(const int32_t* xs, const int32_t* ys, const int64_t* ts, const int32_t* ps,
                 int count, std::vector<float>& gridOut, std::vector<float>* headOut = nullptr,
                 bool resetState = true) {
        if (resetState) {
            for (Layer& layer : layers_) {
                if (layer.type != kTypeAttention) continue;
                std::fill(layer.stateValid.begin(), layer.stateValid.end(), 0u);
            }
        }
        buildInput(xs, ys, ts, ps, count);
        int gridH = frameH_, gridW = frameW_;
        for (auto& layer : layers_) {
            switch (layer.type) {
                case kTypeAttention: runAttention(layer, gridH, gridW); break;
                case kTypeMaxPool:   runMaxPool(layer, gridH, gridW);   break;
                case kTypeDropout:   runDropout(layer);                 break;
                default: throw std::runtime_error("unknown layer type");
            }
        }
        gridH_ = gridH; gridW_ = gridW;
        buildGrid(gridH, gridW, gridOut);
        if (headOut != nullptr) runHead(gridOut, *headOut);
    }

    const Head& head() const { return head_; }
    int headChannels() const { return 4 + 1 + head_.classes; }

    /**
     * YOLOX head over the dense grid: two folded 1x1 convolutions with SiLU, then the
     * cls/reg/obj predictions. Raw outputs -- tx, ty, log w, log h, objectness logit, class
     * logits -- in that order per cell, because the decode on top of them is deterministic
     * arithmetic better checked on its own than folded into a tolerance.
     */
    void runHead(const std::vector<float>& grid, std::vector<float>& headOut) {
        const int width = head_.width;
        const int classes = head_.classes;
        const int cells = gridH_ * gridW_;
        const int channels = 4 + 1 + classes;
        headOut.assign(static_cast<size_t>(cells) * channels, 0.0f);
        std::vector<float> clsFeat(width), regFeat(width), reg(4), obj(1), cls(classes);
        // A cell with no events carries an all-zero feature, and the head's output for that
        // input is a constant of the biases alone. Two thirds of the grid is empty on a
        // typical window, and at 19k multiply-accumulates a cell that is worth skipping.
        std::vector<float> emptyCell;
        for (int cell = 0; cell < cells; ++cell) {
            const float* input = &grid[static_cast<size_t>(cell) * width];
            bool silent = true;
            for (int i = 0; i < width; ++i) {
                if (input[i] != 0.0f) { silent = false; break; }
            }
            if (silent && !emptyCell.empty()) {
                std::memcpy(&headOut[static_cast<size_t>(cell) * channels], emptyCell.data(),
                            sizeof(float) * channels);
                continue;
            }
            matvec(head_.clsConvW.data(), input, clsFeat.data(), width, width);
            matvec(head_.regConvW.data(), input, regFeat.data(), width, width);
            for (int i = 0; i < width; ++i) {
                const float c = clsFeat[i] + head_.clsConvB[i];
                clsFeat[i] = c * sigmoidf(c);                 // SiLU
                const float r = regFeat[i] + head_.regConvB[i];
                regFeat[i] = r * sigmoidf(r);
            }
            matvec(head_.regPredW.data(), regFeat.data(), reg.data(), 4, width);
            matvec(head_.objPredW.data(), regFeat.data(), obj.data(), 1, width);
            matvec(head_.clsPredW.data(), clsFeat.data(), cls.data(), classes, width);
            float* out = &headOut[static_cast<size_t>(cell) * channels];
            for (int i = 0; i < 4; ++i) out[i] = reg[i] + head_.regPredB[i];
            out[4] = obj[0] + head_.objPredB[0];
            for (int i = 0; i < classes; ++i) out[5 + i] = cls[i] + head_.clsPredB[i];
            if (silent && emptyCell.empty()) {
                emptyCell.assign(out, out + channels);
            }
        }
    }

    /** One decoded candidate in model pixel coordinates. */
    struct Detection { float score, cx, cy, w, h; };

    /**
     * YOLOX decode plus non-maximum suppression, in model pixel space. Callers that ran at a
     * different sensor resolution map back through toSensorCoords.
     */
    std::vector<Detection> decodeHead(const std::vector<float>& headOut, float scoreThreshold,
                                      float iouThreshold, int maxDetections) const {
        const int channels = 4 + 1 + head_.classes;
        const float stride = static_cast<float>(head_.stride);
        std::vector<Detection> candidates;
        for (int cell = 0; cell < gridH_ * gridW_; ++cell) {
            const float* out = &headOut[static_cast<size_t>(cell) * channels];
            float best = out[5];
            for (int c = 1; c < head_.classes; ++c) best = std::max(best, out[5 + c]);
            const float score = sigmoidf(out[4]) * sigmoidf(best);
            if (score < scoreThreshold) continue;
            const float gx = static_cast<float>(cell % gridW_);
            const float gy = static_cast<float>(cell / gridW_);
            candidates.push_back(Detection{
                score,
                (out[0] + gx) * stride,
                (out[1] + gy) * stride,
                std::exp(std::min(std::max(out[2], -6.0f), 6.0f)) * stride,
                std::exp(std::min(std::max(out[3], -6.0f), 6.0f)) * stride});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Detection& a, const Detection& b) { return a.score > b.score; });
        std::vector<Detection> kept;
        for (const Detection& candidate : candidates) {
            bool overlaps = false;
            for (const Detection& other : kept) {
                const float ix = std::max(0.0f,
                    std::min(candidate.cx + candidate.w / 2, other.cx + other.w / 2) -
                    std::max(candidate.cx - candidate.w / 2, other.cx - other.w / 2));
                const float iy = std::max(0.0f,
                    std::min(candidate.cy + candidate.h / 2, other.cy + other.h / 2) -
                    std::max(candidate.cy - candidate.h / 2, other.cy - other.h / 2));
                const float inter = ix * iy;
                const float uni = candidate.w * candidate.h + other.w * other.h - inter;
                if (uni > 0.0f && inter / uni > iouThreshold) { overlaps = true; break; }
            }
            if (overlaps) continue;
            kept.push_back(candidate);
            if (maxDetections > 0 && static_cast<int>(kept.size()) >= maxDetections) break;
        }
        return kept;
    }

    /**
     * Full-window inference with the attention layers on the GPU and pooling, decimation and
     * the LayerNorm tail still on the host. Fills [phases] with nanoseconds spent in
     * grouping, GPU (upload + dispatch + fence + readback), the host tail, pooling and
     * decimation, and the whole call -- the split that says what to move next.
     */
    void processGpu(AAssetManager* assets, const int32_t* xs, const int32_t* ys,
                    const int64_t* ts, const int32_t* ps, int count,
                    std::vector<float>& gridOut, std::vector<float>* headOut,
                    int64_t* phases, bool resetState = true) {
        using clock = std::chrono::steady_clock;
        const auto started = clock::now();
        auto elapsed = [](clock::time_point from) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock::now() - from).count();
        };
        int64_t groupingNanos = 0, gpuNanos = 0, setupNanos = 0, reshapeNanos = 0;

        // Both of these sat outside every bucket, so the split never summed to the total and
        // the missing time looked like measurement noise rather than work.
        const auto setupMark = clock::now();
        ensureGpu(assets, static_cast<uint32_t>(count));
        buildInput(xs, ys, ts, ps, count);
        setupNanos = elapsed(setupMark);

        std::vector<uint32_t> activePatches, patchStart, entries, eventRanges;
        int gridH = frameH_, gridW = frameW_;
        uint32_t gpuSlot = 0;
        bool featuresOnDevice = false;
        bool groupingValid = false;
        int groupedKh = 0, groupedKw = 0;
        for (size_t index = 0; index < layers_.size(); ++index) {
            Layer& layer = layers_[index];
            if (layer.type == kTypeMaxPool) {
                const auto mark = clock::now();
                runMaxPool(layer, gridH, gridW);
                reshapeNanos += elapsed(mark);
                featuresOnDevice = false;
                groupingValid = false;   // the event list and the grid both changed
                continue;
            }
            if (layer.type == kTypeDropout) {
                const auto mark = clock::now();
                runDropout(layer);
                reshapeNanos += elapsed(mark);
                featuresOnDevice = false;
                groupingValid = false;
                continue;
            }
            const int n = static_cast<int>(sites_.size());
            const int h = layer.hidden;

            auto mark = clock::now();
            // Consecutive attention layers with the same kernel see the same event list on the
            // same grid -- nothing between them reshapes anything -- so their grouping is
            // identical. The network is four such pairs, so computing it per layer did three
            // of the eight for nothing, and grouping is the largest host cost in the window.
            if (!groupingValid || layer.kh != groupedKh || layer.kw != groupedKw) {
                buildGrouping(layer, gridH, gridW, activePatches, patchStart, entries,
                              eventRanges);
                groupedKh = layer.kh;
                groupedKw = layer.kw;
                groupingValid = true;
            }
            groupingNanos += elapsed(mark);

            // The host only needs this layer's output if something host-side comes next:
            // pooling and decimation reshape the event list, and the last layer feeds the
            // grid. Between the paired attention layers the result never leaves the device.
            bool hostNeedsOutput = true;
            for (size_t next = index + 1; next < layers_.size(); ++next) {
                if (layers_[next].type == kTypeAttention) { hostNeedsOutput = false; }
                break;
            }
            if (index + 1 == layers_.size()) hostNeedsOutput = true;

            mark = clock::now();
            std::vector<float> next(static_cast<size_t>(n) * h);
            gpu_->run(gpuSlot, feats_.data(), !featuresOnDevice, static_cast<uint32_t>(n),
                      patchStart.data(), static_cast<uint32_t>(activePatches.size()),
                      entries.data(), static_cast<uint32_t>(entries.size()),
                      activePatches.data(), eventRanges.data(), resetState,
                      hostNeedsOutput ? next.data() : nullptr);
            gpuNanos += elapsed(mark);
            ++gpuSlot;

            if (hostNeedsOutput) {
                feats_.swap(next);
                featuresOnDevice = false;
            } else {
                featuresOnDevice = true;
            }
            channels_ = h;
        }
        const auto mark = clock::now();
        gridH_ = gridH; gridW_ = gridW;
        buildGrid(gridH, gridW, gridOut);
        reshapeNanos += elapsed(mark);
        const auto headMark = clock::now();
        if (headOut != nullptr) {
            headOut->assign(
                static_cast<size_t>(gridH) * gridW * headChannels(), 0.0f);
            gpu_->runHead(gridOut.data(),
                          static_cast<uint32_t>(gridH) * static_cast<uint32_t>(gridW),
                          headOut->data());
        }
        const int64_t headNanos = elapsed(headMark);

        phases[0] = groupingNanos;
        phases[1] = gpuNanos;
        phases[2] = setupNanos;
        phases[3] = reshapeNanos;
        phases[4] = elapsed(started);
        phases[6] = headNanos;
    }

    /**
     * One window, end to end: events in, detections out in sensor pixels, ready for the
     * overlay. Boxes are mapped back through the centre crop so they land where the user is
     * actually looking rather than in the model's coordinate space.
     */
    int detect(AAssetManager* assets, const int32_t* xs, const int32_t* ys, const int64_t* ts,
               const int32_t* ps, int count, float scoreThreshold, int maxDetections,
               float* out, int outCapacity, int64_t* phases) {
        // phases carries five timings plus, at [5], the pre-threshold peak score scaled by 1e9.
        std::vector<float> grid, headOut;
        processGpu(assets, xs, ys, ts, ps, count, grid, &headOut, phases);
        // The peak before thresholding, not after: if nothing crosses, a zero here would
        // read as "the model is dead" when it may be responding perfectly well just below
        // the line. That distinction is the whole value of the number.
        phases[5] = static_cast<int64_t>(peakScore(headOut) * 1e9);
        const std::vector<Detection> kept =
            decodeHead(headOut, scoreThreshold, 0.65f, maxDetections);
        const int emitted = std::min(static_cast<int>(kept.size()), outCapacity / 5);
        for (int i = 0; i < emitted; ++i) {
            const Detection& d = kept[i];
            float cx = 0.0f, cy = 0.0f, x1 = 0.0f, y1 = 0.0f;
            toSensorCoords(d.cx, d.cy, cx, cy);
            toSensorCoords(d.cx + d.w, d.cy + d.h, x1, y1);
            out[i * 5 + 0] = d.score;
            out[i * 5 + 1] = cx;
            out[i * 5 + 2] = cy;
            out[i * 5 + 3] = x1 - cx;
            out[i * 5 + 4] = y1 - cy;
        }
        return emitted;
    }

    /** Highest objectness*class score anywhere on the grid; visible progress even when
     *  nothing crosses the display threshold. */
    float peakScore(const std::vector<float>& headOut) const {
        const int channels = 4 + 1 + head_.classes;
        float peak = 0.0f;
        for (int cell = 0; cell < gridH_ * gridW_; ++cell) {
            const float* row = &headOut[static_cast<size_t>(cell) * channels];
            float best = row[5];
            for (int c = 1; c < head_.classes; ++c) best = std::max(best, row[5 + c]);
            peak = std::max(peak, sigmoidf(row[4]) * sigmoidf(best));
        }
        return peak;
    }

    /**
     * Builds the patch -> event mapping a layer needs, walked in time order so each patch's
     * entry list is time ordered by construction -- the property the recurrence depends on.
     * Emits CSR: activePatches[a] owns entries [patchStart[a], patchStart[a + 1]).
     *
     * Counting sort rather than a container per patch: the first layer's grid is 90k cells
     * and allocating one vector each would dominate the pass.
     */
    void buildGrouping(const Layer& layer, int gridH, int gridW,
                       std::vector<uint32_t>& activePatches,
                       std::vector<uint32_t>& patchStart,
                       std::vector<uint32_t>& entries,
                       std::vector<uint32_t>& eventRanges) {
        const int n = static_cast<int>(sites_.size());
        const int padH = (layer.kh - 1) / 2, padW = (layer.kw - 1) / 2;
        timeOrder_.resize(n);
        std::iota(timeOrder_.begin(), timeOrder_.end(), 0);
        std::stable_sort(timeOrder_.begin(), timeOrder_.end(),
                         [&](int a, int b) { return times_[a] < times_[b]; });

        // Two parallel formulations were measured here and both lost to this serial one.
        //
        // Partitioning by patch row cost 18 ms -> 52 ms: every worker still walks the whole
        // event list to find its own patches, and the work per event is a single increment,
        // so scanning eight times costs eight times. Partitioning by event range with
        // per-worker counters cost 33 ms: the counters are per patch, and at the first two
        // layers the grid holds 89960 cells against 32000 events, so eight private copies is
        // 6.7 MB to clear and 1.7 M entries to merge before any events are touched.
        //
        // Which says where the cost actually is: the passes over the grid, not the passes
        // over the events. Making this faster means not visiting untouched cells at all,
        // which is a different change from parallelising the one that exists.
        const size_t patchCount = static_cast<size_t>(gridH) * gridW;
        groupCounts_.assign(patchCount, 0u);
        for (int idx : timeOrder_) {
            const int r = sites_[idx] / gridW, c = sites_[idx] % gridW;
            for (int dy = 0; dy < layer.kh; ++dy) {
                const int pr = r - padH + dy;
                if (pr < 0 || pr >= gridH) continue;
                for (int dx = 0; dx < layer.kw; ++dx) {
                    const int pc = c - padW + dx;
                    if (pc < 0 || pc >= gridW) continue;
                    ++groupCounts_[static_cast<size_t>(pr) * gridW + pc];
                }
            }
        }
        activePatches.clear();
        patchStart.clear();
        patchStart.push_back(0u);
        groupBase_.assign(patchCount, 0u);
        uint32_t running = 0;
        for (size_t patch = 0; patch < patchCount; ++patch) {
            if (groupCounts_[patch] == 0u) continue;
            groupBase_[patch] = running;
            running += groupCounts_[patch];
            activePatches.push_back(static_cast<uint32_t>(patch));
            patchStart.push_back(running);
        }
        entries.assign(running, 0u);
        groupCursor_.assign(patchCount, 0u);
        for (int idx : timeOrder_) {
            const int r = sites_[idx] / gridW, c = sites_[idx] % gridW;
            for (int dy = 0; dy < layer.kh; ++dy) {
                const int pr = r - padH + dy;
                if (pr < 0 || pr >= gridH) continue;
                for (int dx = 0; dx < layer.kw; ++dx) {
                    const int pc = c - padW + dx;
                    if (pc < 0 || pc >= gridW) continue;
                    const int pos = (layer.kh - 1 - dy) * layer.kw + (layer.kw - 1 - dx);
                    const size_t patch = static_cast<size_t>(pr) * gridW + pc;
                    entries[groupBase_[patch] + groupCursor_[patch]] =
                        static_cast<uint32_t>(idx) * 16u + static_cast<uint32_t>(pos);
                    ++groupCursor_[patch];
                }
            }
        }

        // The same relation read the other way: for each event, which entries are its own.
        // The reduce walks this instead of scanning a per-offset slot buffer, which is what
        // lets that buffer -- events x offsets x channels, tens of megabytes at the window
        // sizes the model wants -- stop existing.
        const size_t total = entries.size();
        eventRanges.assign(static_cast<size_t>(n) + 1 + total, 0u);
        for (size_t e = 0; e < total; ++e) ++eventRanges[(entries[e] >> 4u) + 1u];
        for (int e = 0; e < n; ++e) eventRanges[e + 1] += eventRanges[e];
        const size_t listBase = static_cast<size_t>(n) + 1;
        eventCursor_.assign(static_cast<size_t>(n), 0u);
        for (size_t e = 0; e < total; ++e) {
            const uint32_t owner = entries[e] >> 4u;
            eventRanges[listBase + eventRanges[owner] + eventCursor_[owner]] =
                static_cast<uint32_t>(e);
            ++eventCursor_[owner];
        }
    }

    /**
     * Runs the pipeline up to [layerIndex], then executes that MosAttention layer on both the
     * CPU reference and the GPU from the same zeroed state, and reports how far apart they
     * landed. This is the only way to tell a broken kernel from a misunderstood algorithm:
     * both sides consume identical grouping, so any difference is the kernel's.
     *
     * Fills stats with [maxAbsDiff x 1e9, gpuNanos, eventCount, activePatchCount, entryCount].
     */
    void compareLayerOnGpu(AAssetManager* assets, int layerIndex, const int32_t* xs,
                           const int32_t* ys, const int64_t* ts, const int32_t* ps,
                           int count, int64_t* stats) {
        if (layerIndex < 0 || layerIndex >= static_cast<int>(layers_.size()) ||
            layers_[layerIndex].type != kTypeAttention) {
            throw std::runtime_error("layer index is not a MosAttention layer");
        }
        buildInput(xs, ys, ts, ps, count);
        int gridH = frameH_, gridW = frameW_;
        for (int i = 0; i < layerIndex; ++i) {
            Layer& layer = layers_[i];
            if (layer.type == kTypeAttention) runAttention(layer, gridH, gridW);
            else if (layer.type == kTypeMaxPool) runMaxPool(layer, gridH, gridW);
            else runDropout(layer);
        }

        Layer& layer = layers_[layerIndex];
        const int n = static_cast<int>(sites_.size());
        const int h = layer.hidden, in = layer.inSize;
        const int P = layer.kh * layer.kw;


        // Grouping, walked in time order so each patch's entry list is time ordered by
        // construction -- the property the recurrence depends on.
        std::vector<uint32_t> activePatches, patchStart, entries, eventRanges;
        buildGrouping(layer, gridH, gridW, activePatches, patchStart, entries, eventRanges);

        MosVulkan gpu(assets);
        MosLayerSpec spec{static_cast<uint32_t>(h), static_cast<uint32_t>(in),
                          static_cast<uint32_t>(P),
                          static_cast<uint32_t>(gridH) * static_cast<uint32_t>(gridW),
                          static_cast<uint32_t>(n)};
        gpu.configure({spec}, static_cast<uint32_t>(n),
                      static_cast<uint32_t>(entries.size()));
        gpu.uploadWeights(0, layer.fusedQ.data(), layer.fusedV.data(), layer.fusedG.data(),
                          layer.fusedOut.data(), layer.gamma.data(), layer.beta.data(),
                          layer.hasInputProj ? layer.inputProj.data() : nullptr);
        gpu.resetState();
        std::vector<float> gpuOut(static_cast<size_t>(n) * h, 0.0f);
        const int64_t gpuNanos = gpu.run(
            0, feats_.data(), true, static_cast<uint32_t>(n), patchStart.data(),
            static_cast<uint32_t>(activePatches.size()), entries.data(),
            static_cast<uint32_t>(entries.size()), activePatches.data(), eventRanges.data(),
            true, gpuOut.data());

        // Same input twice: a difference here is a race inside the kernel, which is a very
        // different bug from disagreeing with the reference.
        gpu.resetState();
        std::vector<float> second(static_cast<size_t>(n) * h, 0.0f);
        gpu.run(0, feats_.data(), true, static_cast<uint32_t>(n), patchStart.data(),
                static_cast<uint32_t>(activePatches.size()), entries.data(),
                static_cast<uint32_t>(entries.size()), activePatches.data(),
                eventRanges.data(), true, second.data());
        double selfDiff = 0.0;
        for (size_t i = 0; i < gpuOut.size(); ++i) {
            selfDiff = std::max(selfDiff, std::abs(
                static_cast<double>(gpuOut[i]) - static_cast<double>(second[i])));
        }

        // CPU side, from the same zeroed state. Comparing the layer's whole output rather
        // than the raw scan covers the residual and LayerNorm the device now also runs.
        std::fill(layer.state.begin(), layer.state.end(), 0.0f);
        std::fill(layer.stateValid.begin(), layer.stateValid.end(), 0u);
        const int savedThreads = threadCount_;
        threadCount_ = 1;
        runAttention(layer, gridH, gridW);
        threadCount_ = savedThreads;

        double worst = 0.0;
        int worstEvent = -1, worstChannel = -1;
        for (int e = 0; e < n; ++e) {
            for (int i = 0; i < h; ++i) {
                const double diff = std::abs(
                    static_cast<double>(gpuOut[static_cast<size_t>(e) * h + i]) -
                    static_cast<double>(feats_[static_cast<size_t>(e) * h + i]));
                if (diff > worst) { worst = diff; worstEvent = e; worstChannel = i; }
            }
        }
        if (worstEvent >= 0 && worst > 1e-3) {
            __android_log_print(ANDROID_LOG_INFO, "MosGpuDbg",
                                "worst e=%d ch=%d gpu=%f cpu=%f", worstEvent, worstChannel,
                                gpuOut[static_cast<size_t>(worstEvent) * h + worstChannel],
                                feats_[static_cast<size_t>(worstEvent) * h + worstChannel]);
        }
        stats[0] = static_cast<int64_t>(worst * 1e9);
        stats[1] = gpuNanos;
        stats[2] = n;
        stats[3] = static_cast<int64_t>(activePatches.size());
        stats[4] = static_cast<int64_t>(entries.size());
        stats[5] = static_cast<int64_t>(selfDiff * 1e9);
        stats[6] = gpu.lastScanNanos();
        stats[7] = gpu.lastOutputNanos();
    }

private:
    // ---- pack parsing -----------------------------------------------------
    void parse(const uint8_t* blob, size_t size) {
        if (size < 40) throw std::runtime_error("pack too small");
        uint32_t header[10];
        std::memcpy(header, blob, 40);
        if (header[0] != kMagic) throw std::runtime_error("not a MOSW pack");
        if (header[1] != kSupportedVersion) {
            throw std::runtime_error("unsupported pack version " + std::to_string(header[1]));
        }
        frameH_ = static_cast<int>(header[2]);
        frameW_ = static_cast<int>(header[3]);
        const int layerCount = static_cast<int>(header[4]);
        head_.stride = static_cast<int>(header[5]);
        head_.classes = static_cast<int>(header[6]);
        head_.width = static_cast<int>(header[7]);
        // Pixels firing more than this in one window keep only their first N events; a
        // stuck pixel would otherwise dominate the recurrence of every patch it touches.
        hotPixelLimit_ = static_cast<int>(header[8]);
        if (frameH_ <= 0 || frameW_ <= 0 || layerCount <= 0 || head_.width <= 0) {
            throw std::runtime_error("pack header is not self-consistent");
        }

        const size_t tableBytes = static_cast<size_t>(layerCount) * 32;
        if (size < 40 + tableBytes) throw std::runtime_error("pack truncated in layer table");
        layers_.resize(layerCount);
        for (int i = 0; i < layerCount; ++i) {
            uint32_t row[8];
            std::memcpy(row, blob + 40 + static_cast<size_t>(i) * 32, 32);
            Layer& layer = layers_[i];
            layer.type = static_cast<int>(row[0]);
            layer.kh = static_cast<int>(row[1]);
            layer.kw = static_cast<int>(row[2]);
            layer.sh = static_cast<int>(row[3]);
            layer.sw = static_cast<int>(row[4]);
            layer.inSize = static_cast<int>(row[5]);
            layer.hidden = static_cast<int>(row[6]);
            layer.hasInputProj = row[7] != 0;
            if (layer.type == kTypeDropout) {
                layer.window = layer.kh;
                if (layer.window <= 0) throw std::runtime_error("dropout window must be positive");
            }
        }

        const size_t payloadOffset = 40 + tableBytes;
        if ((size - payloadOffset) % sizeof(float) != 0) {
            throw std::runtime_error("pack payload is not a whole number of floats");
        }
        const float* values = reinterpret_cast<const float*>(blob + payloadOffset);
        const size_t available = (size - payloadOffset) / sizeof(float);
        size_t cursor = 0;
        auto take = [&](size_t n) {
            if (cursor + n > available) throw std::runtime_error("pack payload truncated");
            std::vector<float> out(values + cursor, values + cursor + n);
            for (float v : out) {
                if (!std::isfinite(v)) throw std::runtime_error("pack contains NaN or infinity");
            }
            cursor += n;
            return out;
        };

        for (auto& layer : layers_) {
            if (layer.type != kTypeAttention) continue;
            const size_t P = static_cast<size_t>(layer.kh) * layer.kw;
            const size_t h = layer.hidden, in = layer.inSize;
            layer.scatter = take(P * h * in);
            layer.gather = take(P * h * h);
            layer.wq = take(h * h);
            layer.wv = take(h * h);
            layer.wg = take(h * h);
            layer.wo = take(h * h);
            layer.gamma = take(h);
            layer.beta = take(h);
            if (layer.hasInputProj) layer.inputProj = take(h * in);
            lastHidden_ = layer.hidden;
        }
        const size_t W = head_.width, C = head_.classes;
        head_.clsConvW = take(W * W); head_.clsConvB = take(W);
        head_.regConvW = take(W * W); head_.regConvB = take(W);
        head_.clsPredW = take(C * W); head_.clsPredB = take(C);
        head_.regPredW = take(4 * W); head_.regPredB = take(4);
        head_.objPredW = take(1 * W); head_.objPredB = take(1);
        if (cursor != available) {
            throw std::runtime_error("pack has " + std::to_string(available - cursor) +
                                     " trailing floats");
        }
    }

    /** left (rows x inner) times right (inner x cols), both row-major. */
    static std::vector<float> matmul(const std::vector<float>& left,
                                     const std::vector<float>& right,
                                     int rows, int inner, int cols) {
        std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < inner; ++k) {
                const float lv = left[static_cast<size_t>(r) * inner + k];
                if (lv == 0.0f) continue;
                const float* rrow = &right[static_cast<size_t>(k) * cols];
                float* orow = &out[static_cast<size_t>(r) * cols];
                for (int c = 0; c < cols; ++c) orow[c] += lv * rrow[c];
            }
        }
        return out;
    }

    void fuseWeights() {
        for (auto& layer : layers_) {
            if (layer.type != kTypeAttention) continue;
            const int h = layer.hidden, in = layer.inSize;
            const int P = layer.kh * layer.kw;
            layer.fusedQ.resize(static_cast<size_t>(P) * h * in);
            layer.fusedV.resize(static_cast<size_t>(P) * h * in);
            layer.fusedG.resize(static_cast<size_t>(P) * h * in);
            layer.fusedOut.resize(static_cast<size_t>(P) * h * h);
            for (int pos = 0; pos < P; ++pos) {
                std::vector<float> scatter(
                    layer.scatter.begin() + static_cast<size_t>(pos) * h * in,
                    layer.scatter.begin() + static_cast<size_t>(pos + 1) * h * in);
                std::vector<float> gather(
                    layer.gather.begin() + static_cast<size_t>(pos) * h * h,
                    layer.gather.begin() + static_cast<size_t>(pos + 1) * h * h);
                const auto q = matmul(layer.wq, scatter, h, h, in);
                const auto v = matmul(layer.wv, scatter, h, h, in);
                const auto g = matmul(layer.wg, scatter, h, h, in);
                const auto out = matmul(gather, layer.wo, h, h, h);
                std::copy(q.begin(), q.end(), layer.fusedQ.begin() + static_cast<size_t>(pos) * h * in);
                std::copy(v.begin(), v.end(), layer.fusedV.begin() + static_cast<size_t>(pos) * h * in);
                std::copy(g.begin(), g.end(), layer.fusedG.begin() + static_cast<size_t>(pos) * h * in);
                std::copy(out.begin(), out.end(), layer.fusedOut.begin() + static_cast<size_t>(pos) * h * h);
            }
        }
    }

    /** One Vulkan device serves every attention layer; per-layer setup would pay for the
     *  instance, device and pipelines eight times over and share nothing between them. */
    void ensureGpu(AAssetManager* assets, uint32_t maxEvents) {
        if (gpu_ && gpuMaxEvents_ >= maxEvents) return;
        gpu_ = std::make_unique<MosVulkan>(assets);
        std::vector<MosLayerSpec> specs;
        // Events shrink with depth, but not by a factor anything can promise. Pooling merges
        // events that share a cell and a timestamp; the decimation keeps ceil(L/4) per site.
        // Both are strong when sites hold many events and both vanish when they hold one, so
        // the per-stage factor runs from 0.44 on a dense window up towards 1.0 on a sparse
        // one (0.63 / 0.53 / 0.44 measured on 6000 events).
        //
        // Bounding every layer by the full window is therefore safe but pays seven times over
        // for the deepest layer, which is where the channels are. The bound is the measured
        // cumulative reduction, floored so it can never bite a small window: a 2000-event
        // window measured 1490 events still alive five layers down, 75% where the fraction
        // predicts 50%, because a small window is a sparse one and a sparse one barely
        // reduces. Below the floor the absolute numbers are small enough that the fraction
        // buys nothing worth the risk; above it, the reduction is real. run() throws rather
        // than overruns if a window beats even this, and the caller shrinks the window rather
        // than losing the stream.
        static constexpr double kStageBound[] = {1.0, 0.95, 0.50, 0.22};
        static constexpr double kBoundFloor = 12000.0;
        int stage = 0;
        for (const Layer& layer : layers_) {
            if (layer.type == kTypeDropout) { stage = std::min(stage + 1, 3); continue; }
            if (layer.type != kTypeAttention) continue;
            const double scaled = std::max(maxEvents * kStageBound[stage], kBoundFloor);
            specs.push_back(MosLayerSpec{
                static_cast<uint32_t>(layer.hidden), static_cast<uint32_t>(layer.inSize),
                static_cast<uint32_t>(layer.kh * layer.kw),
                static_cast<uint32_t>(layer.gridH) * static_cast<uint32_t>(layer.gridW),
                static_cast<uint32_t>(std::min(scaled, static_cast<double>(maxEvents)))});
        }
        // Nine offsets per event is the hard ceiling on entries; interior events hit it.
        gpu_->configure(specs, maxEvents, maxEvents * 9u);
        uint32_t slot = 0;
        for (const Layer& layer : layers_) {
            if (layer.type != kTypeAttention) continue;
            gpu_->uploadWeights(slot++, layer.fusedQ.data(), layer.fusedV.data(),
                                layer.fusedG.data(), layer.fusedOut.data(),
                                layer.gamma.data(), layer.beta.data(),
                                layer.hasInputProj ? layer.inputProj.data() : nullptr);
        }
        gpu_->resetState();

        // One blob in the order uploadHead documents. The head runs on the device not because
        // it is heavy but because it is fixed: 1452 cells at 19k multiply-accumulates cost the
        // same 14 ms whether the window held 500 events or 32000, which is a third of the
        // budget for a window that has to fit inside 40 ms.
        std::vector<float> headBlob;
        const auto append = [&headBlob](const std::vector<float>& block) {
            headBlob.insert(headBlob.end(), block.begin(), block.end());
        };
        append(head_.clsConvW); append(head_.clsConvB);
        append(head_.regConvW); append(head_.regConvB);
        append(head_.clsPredW); append(head_.clsPredB);
        append(head_.regPredW); append(head_.regPredB);
        append(head_.objPredW); append(head_.objPredB);
        gpu_->uploadHead(headBlob, static_cast<uint32_t>(head_.width),
                         static_cast<uint32_t>(head_.classes),
                         static_cast<uint32_t>(gridH_) * static_cast<uint32_t>(gridW_));
        gpuMaxEvents_ = maxEvents;
    }

    /**
     * The model's receptive fields are in pixels at the resolution it was trained on, so a
     * 1280x720 sensor cannot be fed straight in: the same person would span three and a half
     * times more pixels than the three pooling stages can reach. Events are mapped through
     * the largest centre crop that carries the model's aspect ratio, then scaled. On this
     * sensor that keeps the full height and drops the outer 25% of the width -- a real loss
     * of field of view, and the honest alternative to distorting the geometry the model
     * learned.
     */
    void computeCrop() {
        if (sensorWidth_ == frameW_ && sensorHeight_ == frameH_) {
            cropX0_ = cropY0_ = 0;
            cropW_ = frameW_;
            cropH_ = frameH_;
            return;
        }
        const double modelAspect = static_cast<double>(frameW_) / frameH_;
        const double sensorAspect = static_cast<double>(sensorWidth_) / sensorHeight_;
        if (sensorAspect > modelAspect) {
            cropH_ = sensorHeight_;
            cropW_ = static_cast<int>(std::lround(sensorHeight_ * modelAspect));
        } else {
            cropW_ = sensorWidth_;
            cropH_ = static_cast<int>(std::lround(sensorWidth_ / modelAspect));
        }
        cropW_ = std::min(cropW_, sensorWidth_);
        cropH_ = std::min(cropH_, sensorHeight_);
        cropX0_ = (sensorWidth_ - cropW_) / 2;
        cropY0_ = (sensorHeight_ - cropH_) / 2;
    }

    /** Model pixel back to sensor pixel, for drawing on the preview the user is watching. */
    void toSensorCoords(float mx, float my, float& sx, float& sy) const {
        sx = static_cast<float>(cropX0_) + mx * static_cast<float>(cropW_) / frameW_;
        sy = static_cast<float>(cropY0_) + my * static_cast<float>(cropH_) / frameH_;
    }

    /** Sensor pixel to model pixel. False when the event falls outside the crop. */
    bool toModelCoords(int32_t sx, int32_t sy, int& mx, int& my) const {
        if (cropW_ == frameW_ && cropH_ == frameH_ && cropX0_ == 0 && cropY0_ == 0) {
            mx = std::min(std::max(static_cast<int>(sx), 0), frameW_ - 1);
            my = std::min(std::max(static_cast<int>(sy), 0), frameH_ - 1);
            return true;
        }
        const int localX = static_cast<int>(sx) - cropX0_;
        const int localY = static_cast<int>(sy) - cropY0_;
        if (localX < 0 || localX >= cropW_ || localY < 0 || localY >= cropH_) return false;
        mx = std::min(localX * frameW_ / cropW_, frameW_ - 1);
        my = std::min(localY * frameH_ / cropH_, frameH_ - 1);
        return true;
    }

    void allocateState() {
        int h = frameH_, w = frameW_;
        for (auto& layer : layers_) {
            if (layer.type == kTypeMaxPool) {
                h = (h + layer.kh - 1) / layer.kh;
                w = (w + layer.kw - 1) / layer.kw;
                continue;
            }
            if (layer.type != kTypeAttention) continue;
            layer.gridH = h; layer.gridW = w;
            const size_t patches = static_cast<size_t>(h) * w;
            layer.state.assign(patches * layer.hidden, 0.0f);
            layer.stateValid.assign(patches, 0u);
        }
        gridH_ = h; gridW_ = w;
    }

    // ---- per-window pipeline ----------------------------------------------
    /** Groups by pixel and converts timestamps to the normalised per-pixel delay. */
    void buildInput(const int32_t* xs, const int32_t* ys, const int64_t* ts,
                    const int32_t* ps, int count) {
        std::vector<int32_t> rawSite(count);
        order_.clear();
        order_.reserve(count);
        for (int i = 0; i < count; ++i) {
            int mx = 0, my = 0;
            if (!toModelCoords(xs[i], ys[i], mx, my)) continue;   // outside the centre crop
            rawSite[i] = my * frameW_ + mx;
            order_.push_back(i);
        }
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) {
            if (rawSite[a] != rawSite[b]) return rawSite[a] < rawSite[b];
            return ts[a] < ts[b];
        });
        count = static_cast<int>(order_.size());

        sites_.clear(); times_.clear(); feats_.clear();
        sites_.reserve(count); times_.reserve(count);
        feats_.reserve(static_cast<size_t>(count) * 2);
        channels_ = 2;
        int32_t runSite = -1;
        int runLength = 0;
        for (int k = 0; k < count; ++k) {
            const int src = order_[k];
            if (rawSite[src] != runSite) { runSite = rawSite[src]; runLength = 0; }
            ++runLength;
            if (hotPixelLimit_ > 0 && runLength > hotPixelLimit_) continue;
            const int i = static_cast<int>(sites_.size());
            sites_.push_back(rawSite[src]);
            times_.push_back(ts[src]);
            feats_.resize(feats_.size() + 2);
            const bool first = (i == 0) || sites_[i] != sites_[i - 1];
            // 100 ms of silence normalises to 1; the first event of a pixel anchors at 1
            // rather than decaying from an arbitrary sensor epoch.
            float delay = 1.0f;
            if (!first) {
                const double dt = static_cast<double>(times_[i] - times_[i - 1]) / 1e5;
                delay = static_cast<float>(dt < 1.0 ? dt : 1.0);
            }
            feats_[static_cast<size_t>(i) * 2] = delay;
            feats_[static_cast<size_t>(i) * 2 + 1] = ps[src] > 0 ? 1.0f : -1.0f;
        }
    }

    void runAttention(Layer& layer, int gridH, int gridW) {
        const int n = static_cast<int>(sites_.size());
        const int h = layer.hidden, in = layer.inSize;
        const int padH = (layer.kh - 1) / 2, padW = (layer.kw - 1) / 2;

        accum_.assign(static_cast<size_t>(n) * h, 0.0f);
        timeOrder_.resize(n);
        std::iota(timeOrder_.begin(), timeOrder_.end(), 0);
        std::stable_sort(timeOrder_.begin(), timeOrder_.end(),
                         [&](int a, int b) { return times_[a] < times_[b]; });

        // Patch rows are dealt out round-robin, not in contiguous bands: events cluster on
        // whatever the scene contains, so contiguous bands leave most threads idle while one
        // does the person. Each row still has exactly one owner, so the per-patch event
        // order -- the only ordering the recurrence depends on -- is untouched.
        const int bands = std::max(1, std::min(threadCount_, gridH));
        if (bands <= 1) {
            runAttentionBand(layer, gridH, gridW, padH, padW, 0, 1, accum_.data());
        } else {
            scratch_.assign(static_cast<size_t>(bands - 1) * n * h, 0.0f);
            std::vector<std::thread> workers;
            workers.reserve(bands - 1);
            for (int b = 1; b < bands; ++b) {
                float* target = scratch_.data() + static_cast<size_t>(b - 1) * n * h;
                workers.emplace_back([&, b, bands, target] {
                    runAttentionBand(layer, gridH, gridW, padH, padW, b, bands, target);
                });
            }
            runAttentionBand(layer, gridH, gridW, padH, padW, 0, bands, accum_.data());
            for (auto& worker : workers) worker.join();
            for (int b = 1; b < bands; ++b) {
                const float* src = scratch_.data() + static_cast<size_t>(b - 1) * n * h;
                for (size_t i = 0; i < accum_.size(); ++i) accum_[i] += src[i];
            }
        }

        // residual + LayerNorm into the new feature buffer
        std::vector<float> next(static_cast<size_t>(n) * h);
        std::vector<float> residual(h);
        for (int i = 0; i < n; ++i) {
            const float* feature = &feats_[static_cast<size_t>(i) * channels_];
            if (layer.hasInputProj) {
                matvec(layer.inputProj.data(), feature, residual.data(), h, in);
            } else {
                for (int j = 0; j < h; ++j) residual[j] = feature[j];
            }
            float* dst = &next[static_cast<size_t>(i) * h];
            const float* src = &accum_[static_cast<size_t>(i) * h];
            float mean = 0.0f;
            for (int j = 0; j < h; ++j) { dst[j] = src[j] + residual[j]; mean += dst[j]; }
            mean /= static_cast<float>(h);
            float var = 0.0f;
            for (int j = 0; j < h; ++j) { const float d = dst[j] - mean; var += d * d; }
            var /= static_cast<float>(h);
            const float inv = 1.0f / std::sqrt(var + kNormEpsilon);
            for (int j = 0; j < h; ++j) {
                dst[j] = (dst[j] - mean) * inv * layer.gamma[j] + layer.beta[j];
            }
        }
        feats_.swap(next);
        channels_ = h;
    }

    /** Processes every event, but only the patch offsets on rows r with r % bands == band. */
    void runAttentionBand(Layer& layer, int gridH, int gridW, int padH, int padW,
                          int band, int bands, float* accum) {
        const int h = layer.hidden, in = layer.inSize;
        if (accum == nullptr) {
            accum_.assign(sites_.size() * h, 0.0f);
            accum = accum_.data();
        }
        std::vector<float> q(h), v(h), g(h), o(h), po(h);
        for (int idx : timeOrder_) {
            const float* feature = &feats_[static_cast<size_t>(idx) * channels_];
            const int r = sites_[idx] / gridW, c = sites_[idx] % gridW;
            float* out = accum + static_cast<size_t>(idx) * h;
            for (int dy = 0; dy < layer.kh; ++dy) {
                const int pr = r - padH + dy;
                if (pr < 0 || pr >= gridH || pr % bands != band) continue;
                for (int dx = 0; dx < layer.kw; ++dx) {
                    const int pc = c - padW + dx;
                    if (pc < 0 || pc >= gridW) continue;
                    // Mirrored: the patch centred one cell up holds the event one cell down.
                    const int pos = (layer.kh - 1 - dy) * layer.kw + (layer.kw - 1 - dx);
                    const size_t patch = static_cast<size_t>(pr) * gridW + pc;

                    const size_t projBase = static_cast<size_t>(pos) * h * in;
                    matvec(&layer.fusedQ[projBase], feature, q.data(), h, in);
                    matvec(&layer.fusedV[projBase], feature, v.data(), h, in);
                    matvec(&layer.fusedG[projBase], feature, g.data(), h, in);

                    float* state = &layer.state[patch * h];
                    if (layer.stateValid[patch]) {
                        for (int i = 0; i < h; ++i) state[i] = sigmoidf(g[i]) * state[i] + v[i];
                    } else {
                        for (int i = 0; i < h; ++i) state[i] = v[i];
                        layer.stateValid[patch] = 1u;
                    }
                    for (int i = 0; i < h; ++i) po[i] = q[i] * state[i];
                    matvec(&layer.fusedOut[static_cast<size_t>(pos) * h * h], po.data(),
                           o.data(), h, h);
                    for (int i = 0; i < h; ++i) out[i] += o[i];
                }
            }
        }
    }

    void runMaxPool(Layer& layer, int& gridH, int& gridW) {
        const int n = static_cast<int>(sites_.size());
        const int newW = (gridW + layer.kw - 1) / layer.kw;
        const int newH = (gridH + layer.kh - 1) / layer.kh;
        std::vector<int32_t> newSites(n);
        for (int i = 0; i < n; ++i) {
            newSites[i] = (sites_[i] / gridW / layer.kh) * newW + (sites_[i] % gridW / layer.kw);
        }
        order_.resize(n);
        std::iota(order_.begin(), order_.end(), 0);
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) {
            if (newSites[a] != newSites[b]) return newSites[a] < newSites[b];
            return times_[a] < times_[b];
        });

        std::vector<int32_t> outSites;
        std::vector<int64_t> outTimes;
        std::vector<float> outFeats;
        outSites.reserve(n); outTimes.reserve(n);
        outFeats.reserve(static_cast<size_t>(n) * channels_);
        for (int k = 0; k < n; ++k) {
            const int i = order_[k];
            const bool fresh = outSites.empty() || newSites[i] != outSites.back() ||
                               times_[i] != outTimes.back();
            const float* src = &feats_[static_cast<size_t>(i) * channels_];
            if (fresh) {
                outSites.push_back(newSites[i]);
                outTimes.push_back(times_[i]);
                outFeats.insert(outFeats.end(), src, src + channels_);
            } else {
                float* dst = &outFeats[outFeats.size() - channels_];
                for (int j = 0; j < channels_; ++j) dst[j] = std::max(dst[j], src[j]);
            }
        }
        sites_.swap(outSites);
        times_.swap(outTimes);
        feats_.swap(outFeats);
        gridH = newH; gridW = newW;
    }

    void runDropout(const Layer& layer) {
        const int n = static_cast<int>(sites_.size());
        const int window = layer.window;
        std::vector<int32_t> outSites;
        std::vector<int64_t> outTimes;
        std::vector<float> outFeats;
        int start = 0;
        while (start < n) {
            int end = start + 1;
            while (end < n && sites_[end] == sites_[start]) ++end;
            const int length = end - start;
            // Phase chosen so the site's most recent event always survives.
            const int offset = ((length % window) - 1 + window) % window;
            for (int k = offset; k < length; k += window) {
                const int i = start + k;
                outSites.push_back(sites_[i]);
                outTimes.push_back(times_[i]);
                const float* src = &feats_[static_cast<size_t>(i) * channels_];
                outFeats.insert(outFeats.end(), src, src + channels_);
            }
            start = end;
        }
        sites_.swap(outSites);
        times_.swap(outTimes);
        feats_.swap(outFeats);
    }

    /** The head reads a dense grid holding each cell's most recent event feature. */
    void buildGrid(int gridH, int gridW, std::vector<float>& gridOut) {
        gridOut.assign(static_cast<size_t>(gridH) * gridW * channels_, 0.0f);
        const int n = static_cast<int>(sites_.size());
        for (int i = 0; i < n; ++i) {
            const bool last = (i + 1 == n) || sites_[i + 1] != sites_[i];
            if (!last) continue;
            std::memcpy(&gridOut[static_cast<size_t>(sites_[i]) * channels_],
                        &feats_[static_cast<size_t>(i) * channels_],
                        sizeof(float) * channels_);
        }
    }

    int frameH_ = 0, frameW_ = 0;
    int sensorWidth_ = 0, sensorHeight_ = 0;
    int cropX0_ = 0, cropY0_ = 0, cropW_ = 0, cropH_ = 0;
    int gridH_ = 0, gridW_ = 0;
    int lastHidden_ = 0;
    int channels_ = 0;
    std::vector<Layer> layers_;
    Head head_;
    std::vector<int32_t> sites_;
    std::vector<int64_t> times_;
    std::vector<float> feats_;
    std::vector<float> accum_;
    std::vector<float> scratch_;
    int hotPixelLimit_ = 0;
    // hardware_concurrency() is allowed to return 0, and does under some Android runtimes;
    // taking min() first would then silently pin everything to a single thread.
    int threadCount_ = [] {
        const unsigned reported = std::thread::hardware_concurrency();
        const unsigned usable = reported == 0u ? 4u : reported;
        return static_cast<int>(std::min(8u, usable));
    }();
    std::vector<int> order_, timeOrder_;
    std::vector<uint32_t> groupCounts_, groupBase_, groupCursor_, eventCursor_;
    WorkerPool pool_{threadCount_};
    std::unique_ptr<MosVulkan> gpu_;
    uint32_t gpuMaxEvents_ = 0;
};

std::string describeThrowable(const std::exception& error) { return error.what(); }

void throwJava(JNIEnv* env, const char* cls, const std::string& message) {
    jclass clazz = env->FindClass(cls);
    if (clazz != nullptr) env->ThrowNew(clazz, message.c_str());
}

MosEngine* fromHandle(jlong handle) {
    if (handle == 0) throw std::runtime_error("MOS engine handle is closed");
    return reinterpret_cast<MosEngine*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_MosNative_create(
    JNIEnv* env, jobject, jbyteArray pack, jint sensorWidth, jint sensorHeight
) {
    try {
        const jsize size = env->GetArrayLength(pack);
        std::vector<uint8_t> blob(static_cast<size_t>(size));
        env->GetByteArrayRegion(pack, 0, size, reinterpret_cast<jbyte*>(blob.data()));
        auto engine = std::make_unique<MosEngine>(blob.data(), blob.size(),
                                                  sensorWidth, sensorHeight);
        return reinterpret_cast<jlong>(engine.release());
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_MosNative_destroy(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<MosEngine*>(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_MosNative_reset(JNIEnv* env, jobject, jlong handle) {
    try { fromHandle(handle)->reset(); }
    catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
    }
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_handyevent_MosNative_describe(JNIEnv* env, jobject, jlong handle) {
    try {
        MosEngine* engine = fromHandle(handle);
        jint values[11] = {engine->frameHeight(), engine->frameWidth(),
                           engine->gridHeight(), engine->gridWidth(),
                           engine->channels(), engine->headStride(),
                           engine->threads(), engine->cropX0(), engine->cropY0(),
                           engine->cropWidth(), engine->cropHeight()};
        jintArray out = env->NewIntArray(11);
        env->SetIntArrayRegion(out, 0, 11, values);
        return out;
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        return nullptr;
    }
}

/**
 * Keep the calling thread off the little cores.
 *
 * This phone has two cores of capacity 369 and six between 842 and 1024, and the scheduler
 * moves a busy thread between them freely. Measured across four consecutive runs of an
 * unchanged build, the grouping phase of a 32000-event window took 10.1, 26.5, 18.8 and
 * 15.4 ms -- a 2.6x spread, matching the 2.8x capacity ratio almost exactly, and larger than
 * any kernel change made so far. Windows arrive every 40 ms and the work between them is
 * serial, so this is latency the little cores cannot hide.
 *
 * Returns the number of cores the thread was confined to, or 0 if the affinity call failed.
 */
int pinToLargeCores() {
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    if (configured <= 0) return 0;
    const int cpuCount = static_cast<int>(std::min<long>(configured, CPU_SETSIZE));

    int capacities[CPU_SETSIZE] = {};
    int best = 0;
    for (int cpu = 0; cpu < cpuCount; ++cpu) {
        char path[128];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        FILE* file = std::fopen(path, "re");
        if (file == nullptr) continue;
        if (std::fscanf(file, "%d", &capacities[cpu]) != 1) capacities[cpu] = 0;
        std::fclose(file);
        best = std::max(best, capacities[cpu]);
    }
    if (best == 0) return 0;   // no capacity information: leave the scheduler alone

    // Everything within 80% of the largest core, which keeps the whole big cluster rather
    // than pinning to the single prime core -- one core would serialise against whatever
    // else the system puts there, and would heat one spot.
    cpu_set_t set;
    CPU_ZERO(&set);
    int chosen = 0;
    for (int cpu = 0; cpu < cpuCount; ++cpu) {
        if (capacities[cpu] * 5 >= best * 4) {
            CPU_SET(cpu, &set);
            ++chosen;
        }
    }
    if (chosen == 0) return 0;
    if (sched_setaffinity(0, sizeof(set), &set) != 0) return 0;
    return chosen;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_MosNative_pinToLargeCores(JNIEnv*, jobject) {
    return static_cast<jint>(pinToLargeCores());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handyevent_MosNative_describeFloat16(
    JNIEnv* env, jobject, jobject assetManager
) {
    try {
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        MosVulkan gpu(assets);
        return env->NewStringUTF(gpu.describeFloat16().c_str());
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
        return nullptr;
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_MosNative_probeGemm(
    JNIEnv* env, jobject, jobject assetManager, jint m, jint n, jint k, jint iterations,
    jint variant
) {
    try {
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        MosVulkan gpu(assets);
        return static_cast<jlong>(gpu.probeGemm(static_cast<uint32_t>(m),
                                                static_cast<uint32_t>(n),
                                                static_cast<uint32_t>(k), iterations, variant));
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
        return -1;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_MosNative_detect(
    JNIEnv* env, jobject, jlong handle, jobject assetManager, jintArray xs, jintArray ys,
    jlongArray ts, jintArray ps, jint count, jfloat scoreThreshold, jint maxDetections,
    jfloatArray detectionsOut, jlongArray phasesOut
) {
    try {
        MosEngine* engine = fromHandle(handle);
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        if (count <= 0) throw std::invalid_argument("count must be positive");
        if (env->GetArrayLength(phasesOut) < 8) {
            throw std::invalid_argument("phases array needs eight entries");
        }
        std::vector<jint> x(count), y(count), p(count);
        std::vector<jlong> t(count);
        env->GetIntArrayRegion(xs, 0, count, x.data());
        env->GetIntArrayRegion(ys, 0, count, y.data());
        env->GetLongArrayRegion(ts, 0, count, t.data());
        env->GetIntArrayRegion(ps, 0, count, p.data());

        const jsize capacity = env->GetArrayLength(detectionsOut);
        std::vector<float> out(static_cast<size_t>(capacity));
        int64_t phases[8]{};
        const int emitted = engine->detect(
            assets, x.data(), y.data(), reinterpret_cast<const int64_t*>(t.data()), p.data(),
            count, scoreThreshold, maxDetections, out.data(), static_cast<int>(capacity),
            phases);
        if (emitted > 0) {
            env->SetFloatArrayRegion(detectionsOut, 0, emitted * 5, out.data());
        }
        jlong stats[8];
        for (int i = 0; i < 8; ++i) stats[i] = static_cast<jlong>(phases[i]);
        env->SetLongArrayRegion(phasesOut, 0, 8, stats);
        return emitted;
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
        return -1;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_MosNative_processGpuKeepingState(
    JNIEnv* env, jobject, jlong handle, jobject assetManager, jintArray xs, jintArray ys,
    jlongArray ts, jintArray ps, jint count, jfloatArray gridOut, jfloatArray headOut,
    jlongArray phasesOut
) {
    try {
        MosEngine* engine = fromHandle(handle);
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        if (count <= 0) throw std::invalid_argument("count must be positive");
        std::vector<jint> x(count), y(count), p(count);
        std::vector<jlong> t(count);
        env->GetIntArrayRegion(xs, 0, count, x.data());
        env->GetIntArrayRegion(ys, 0, count, y.data());
        env->GetLongArrayRegion(ts, 0, count, t.data());
        env->GetIntArrayRegion(ps, 0, count, p.data());
        std::vector<float> grid, head;
        int64_t phases[8]{};
        // resetState = false: the window continues from whatever the previous one left. The
        // model was not trained this way -- its scan starts from zero every time -- so this
        // exists to measure what carrying state actually does, not to run that way blind.
        engine->processGpu(assets, x.data(), y.data(),
                           reinterpret_cast<const int64_t*>(t.data()), p.data(), count,
                           grid, headOut != nullptr ? &head : nullptr, phases, false);
        env->SetFloatArrayRegion(gridOut, 0, static_cast<jsize>(grid.size()), grid.data());
        if (headOut != nullptr) {
            env->SetFloatArrayRegion(headOut, 0, static_cast<jsize>(head.size()), head.data());
        }
        jlong out[8];
        for (int i = 0; i < 8; ++i) out[i] = static_cast<jlong>(phases[i]);
        env->SetLongArrayRegion(phasesOut, 0, 8, out);
        return static_cast<jint>(grid.size());
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
        return -1;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_MosNative_processGpu(
    JNIEnv* env, jobject, jlong handle, jobject assetManager, jintArray xs, jintArray ys,
    jlongArray ts, jintArray ps, jint count, jfloatArray gridOut, jfloatArray headOut,
    jlongArray phasesOut
) {
    try {
        MosEngine* engine = fromHandle(handle);
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        if (count <= 0) throw std::invalid_argument("count must be positive");
        if (env->GetArrayLength(phasesOut) < 5) {
            throw std::invalid_argument("phases array needs five entries");
        }
        std::vector<jint> x(count), y(count), p(count);
        std::vector<jlong> t(count);
        env->GetIntArrayRegion(xs, 0, count, x.data());
        env->GetIntArrayRegion(ys, 0, count, y.data());
        env->GetLongArrayRegion(ts, 0, count, t.data());
        env->GetIntArrayRegion(ps, 0, count, p.data());
        std::vector<float> grid, head;
        int64_t phases[8]{};
        engine->processGpu(assets, x.data(), y.data(),
                           reinterpret_cast<const int64_t*>(t.data()), p.data(), count,
                           grid, headOut != nullptr ? &head : nullptr, phases);
        const jsize capacity = env->GetArrayLength(gridOut);
        if (capacity < static_cast<jsize>(grid.size())) {
            throw std::runtime_error("grid output array is too small");
        }
        env->SetFloatArrayRegion(gridOut, 0, static_cast<jsize>(grid.size()), grid.data());
        if (headOut != nullptr) {
            if (env->GetArrayLength(headOut) < static_cast<jsize>(head.size())) {
                throw std::runtime_error("head output array is too small");
            }
            env->SetFloatArrayRegion(headOut, 0, static_cast<jsize>(head.size()), head.data());
        }
        jlong out[5];
        for (int i = 0; i < 5; ++i) out[i] = static_cast<jlong>(phases[i]);
        env->SetLongArrayRegion(phasesOut, 0, 5, out);
        return static_cast<jint>(grid.size());
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_MosNative_compareLayerOnGpu(
    JNIEnv* env, jobject, jlong handle, jobject assetManager, jint layerIndex,
    jintArray xs, jintArray ys, jlongArray ts, jintArray ps, jint count, jlongArray statsOut
) {
    try {
        MosEngine* engine = fromHandle(handle);
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("asset manager is null");
        if (count <= 0) throw std::invalid_argument("count must be positive");
        if (env->GetArrayLength(statsOut) < 8) {
            throw std::invalid_argument("stats array needs eight entries");
        }
        std::vector<jint> x(count), y(count), p(count);
        std::vector<jlong> t(count);
        env->GetIntArrayRegion(xs, 0, count, x.data());
        env->GetIntArrayRegion(ys, 0, count, y.data());
        env->GetLongArrayRegion(ts, 0, count, t.data());
        env->GetIntArrayRegion(ps, 0, count, p.data());
        int64_t stats[8]{};
        engine->compareLayerOnGpu(assets, layerIndex, x.data(), y.data(),
                                  reinterpret_cast<const int64_t*>(t.data()), p.data(),
                                  count, stats);
        jlong out[8];
        for (int i = 0; i < 8; ++i) out[i] = static_cast<jlong>(stats[i]);
        env->SetLongArrayRegion(statsOut, 0, 8, out);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        }
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_MosNative_process(
    JNIEnv* env, jobject, jlong handle, jintArray xs, jintArray ys, jlongArray ts,
    jintArray ps, jint count, jfloatArray gridOut, jfloatArray headOut
) {
    try {
        MosEngine* engine = fromHandle(handle);
        if (count < 0) throw std::invalid_argument("count must not be negative");
        std::vector<jint> x(count), y(count), p(count);
        std::vector<jlong> t(count);
        if (count > 0) {
            env->GetIntArrayRegion(xs, 0, count, x.data());
            env->GetIntArrayRegion(ys, 0, count, y.data());
            env->GetLongArrayRegion(ts, 0, count, t.data());
            env->GetIntArrayRegion(ps, 0, count, p.data());
        }
        std::vector<float> grid, head;
        engine->process(x.data(), y.data(), reinterpret_cast<const int64_t*>(t.data()),
                        p.data(), count, grid, headOut != nullptr ? &head : nullptr);
        const jsize capacity = env->GetArrayLength(gridOut);
        if (capacity < static_cast<jsize>(grid.size())) {
            throw std::runtime_error("grid output array is too small: need " +
                                     std::to_string(grid.size()));
        }
        env->SetFloatArrayRegion(gridOut, 0, static_cast<jsize>(grid.size()), grid.data());
        if (headOut != nullptr) {
            if (env->GetArrayLength(headOut) < static_cast<jsize>(head.size())) {
                throw std::runtime_error("head output array is too small");
            }
            env->SetFloatArrayRegion(headOut, 0, static_cast<jsize>(head.size()), head.data());
        }
        return static_cast<jint>(grid.size());
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", describeThrowable(error));
        return -1;
    }
}
