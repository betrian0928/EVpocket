#pragma once
// Vulkan runner for one MosAttention layer of the trained MOS_S.
//
// Only the per-patch scan runs here -- the part that carries the matrix products and the
// recurrence. The residual, the sum over a patch's offsets and LayerNorm stay on the host
// for now: they are elementwise adds, so moving them second costs little and keeps the
// first measurement of the expensive half honest.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct AAssetManager;

struct MosLayerSpec {
    uint32_t hidden = 0;
    uint32_t inputSize = 0;
    uint32_t offsets = 0;    // P = kh * kw
    uint32_t patchCount = 0; // states owned by this layer
    /**
     * Upper bound on the events this layer will see in one window.
     *
     * Sized per layer because the widest layers never see the most events: pooling and the
     * inference-time decimation shrink the stream by roughly half at each of three stages
     * while the channel count doubles, so a single events x channels bound would allocate
     * for a combination that cannot occur and cap the window an order of magnitude too low.
     */
    uint32_t maxEvents = 0;
};

class MosVulkan {
public:
    explicit MosVulkan(AAssetManager* assets);
    ~MosVulkan();
    MosVulkan(const MosVulkan&) = delete;
    MosVulkan& operator=(const MosVulkan&) = delete;

    /**
     * Sizes every buffer for all the layers this instance will run. One device, one weight
     * buffer and one state buffer serve the whole network: a Vulkan instance per layer would
     * pay setup cost fourteen times and share nothing.
     */
    void configure(const std::vector<MosLayerSpec>& specs, uint32_t maxEvents,
                   uint32_t maxEntries);

    /**
     * Uploads one layer's fused projections. Inputs are row-major (P, rows, cols) exactly as
     * the host engine holds them; they are transposed on the way in so that the lane owning
     * output row i reads addresses adjacent to its neighbours'.
     */
    void uploadWeights(uint32_t layer, const float* fusedQ, const float* fusedV,
                       const float* fusedG, const float* fusedOut,
                       const float* gamma, const float* beta, const float* inputProj);

    void resetState();

    /**
     * Runs one whole layer: scan, output and the LayerNorm tail.
     *
     * `features` is uploaded only when [uploadFeatures] is set; otherwise the layer consumes
     * what the previous one left on the device, which is the point of reducing there. When
     * [output] is non-null the reduced result is copied back, which the host needs before
     * pooling or decimation and not otherwise. Returns GPU nanoseconds, or -1.
     */
    int64_t run(uint32_t layer, const float* features, bool uploadFeatures,
                uint32_t eventCount,
                const uint32_t* patchStart, uint32_t activePatchCount,
                const uint32_t* entries, uint32_t entryCount,
                const uint32_t* activePatches, const uint32_t* eventRanges,
                bool resetState, float* output);

    /**
     * Uploads the folded head weights, laid out as the shader expects: clsConv (W x W), its
     * bias, regConv, its bias, then the cls, reg and obj prediction matrices and biases.
     */
    void uploadHead(const std::vector<float>& blocks, uint32_t width, uint32_t classes,
                    uint32_t maxCells);

    /** Runs the head over a dense grid of `cells` x width floats. Returns GPU nanoseconds. */
    int64_t runHead(const float* grid, uint32_t cells, float* headOut);

    /**
     * Times a tiled matrix product on this device. Diagnostic only: it exists to bound how
     * much a batched formulation of the projections could win before one is written.
     * Returns nanoseconds for the fastest of [iterations] runs.
     */
    int64_t probeGemm(uint32_t m, uint32_t n, uint32_t k, int iterations, int variant);

    /** Whether this device can do half-precision arithmetic in shaders, and store it. */
    std::string describeFloat16() const;

    const char* deviceName() const;

    /** Split of the last run: scan pass and output pass, nanoseconds, or -1. */
    int64_t lastScanNanos() const;
    int64_t lastOutputNanos() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
