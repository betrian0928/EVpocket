#include "dagr_spatial_store.h"
#include "ResidentRgbSampling.h"
// Vulkan runner for DAGr's event-graph branch: graph construction + one SplineConv block.
//
// Stage 1 of the DAGr phone port. The RGB half of DAGr stays on ONNX Runtime; this file
// owns only the part that cannot be exported (dynamic edge counts, gather-GEMV over a
// graph, spline basis evaluation).
//
// SELF-CONTAINED BY DESIGN. mos_vulkan.cpp warns at its own descriptor-set declaration
// against extending the shared 10-binding layout -- two shaders disagreeing about a
// binding number has already caused a bug there -- so this engine owns a private device,
// pipelines, descriptor sets and buffers, the way the head pipeline does. Nothing here
// touches MosVulkan.
//
// WHAT IS ON DEVICE AND WHAT IS NOT.
//   on  : graph construction (dagr_graph.comp), spline message + aggregate + root
//         (dagr_spline.comp)
//   host: the per-pixel event queue. Upstream builds it in Python before the search
//         (ev_graph.py::_insert_events_into_queue). We construct the identical final
//         newest-first queue by scanning the window once in reverse, avoiding the upstream
//         shift register's O(N * queueDepth) work without changing any slot.
//
// NUMERICS. Everything is fp32. The desktop golden this is checked against is fp32, and
// the codebase's fp16 path is opt-in per device; introducing fp16 here would confound "is
// the port correct" with "is fp16 enough", which is a separate question with its own
// tolerance.

#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/trace.h>
#include <jni.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <time.h>

#include "dagr_image_gpu_prepare.h"
#include "dagr_pool_prepare_ahead.h"
#include "dagr_pool_arithmetic_vectorized.h"
#include "dagr_finite_validation.h"
#include "dagr_pool_output_regions.h"

namespace {

constexpr char kGraphShaderAsset[] = "shaders/dagr_graph.comp.spv";
constexpr char kGraphSpiral4ShaderAsset[] = "shaders/dagr_graph_spiral4.comp.spv";
constexpr char kSplineShaderAsset[] = "shaders/dagr_spline.comp.spv";
constexpr char kSplineLutShaderAsset[] = "shaders/dagr_spline_lut.comp.spv";
// Same table, same arithmetic, 64/Cout destination nodes per workgroup instead of one: the
// unpacked kernel idles 48 of 64 lanes at Cout=16. Kept as a separate pipeline so the
// unpacked one stays the bit-exact oracle in the A/B.
constexpr char kSplineLutPackedShaderAsset[] = "shaders/dagr_spline_lut_packed.comp.spv";
constexpr char kBlockEpiloguePackedShaderAsset[] =
    "shaders/dagr_block_epilogue_packed.comp.spv";
// The packed table conv with the block's tail fused into the lane: conv1+BN1+ReLU and
// conv2+skip epilogue each become one dispatch, and the 7.3 MB intermediates disappear.
constexpr char kSplineLutFusedShaderAsset[] = "shaders/dagr_spline_lut_fused.comp.spv";
constexpr char kSplineLutFusedStaticConv1Asset[] = "shaders/dagr_spline_lut_fused_static_conv1.comp.spv";
constexpr char kSplineLutFusedStaticConv2Asset[] = "shaders/dagr_spline_lut_fused_static_conv2.comp.spv";
constexpr uint32_t kSplineFusedBindingCount = 11;

// Pooling (K5 in the porting spec). Eight small kernels, ten dispatches in one command
// buffer. Configured-capacity grids keep later stages independent of host readbacks;
// the three scan totals are checked together after the single fence.
constexpr char kPoolAssignShaderAsset[] = "shaders/dagr_pool_assign.comp.spv";
constexpr char kScanShaderAsset[] = "shaders/dagr_scan.comp.spv";
constexpr char kPoolInvShaderAsset[] = "shaders/dagr_pool_inv.comp.spv";
constexpr char kPoolMembersShaderAsset[] = "shaders/dagr_pool_members.comp.spv";
constexpr char kPoolReduceShaderAsset[] = "shaders/dagr_pool_reduce.comp.spv";
constexpr char kPoolEdgeFlagShaderAsset[] = "shaders/dagr_pool_edge_flag.comp.spv";
constexpr char kPoolRowCountShaderAsset[] = "shaders/dagr_pool_row_count.comp.spv";
constexpr char kPoolEmitShaderAsset[] = "shaders/dagr_pool_emit.comp.spv";
constexpr char kPoolImageShaderAsset[] = "shaders/dagr_image_sample_taps.comp.spv";

// Completing block 1. Its second convolution is 40.2% of the whole network's spline work
// against the first's 47.7% -- every later layer, all four poolings and the entire detection
// head together come to 12.1% -- and it runs on the SAME graph and the same 81 integer
// offsets, so it reuses the layer-1 kernel with a second 81 x 16 x 16 table.
constexpr char kBnReluShaderAsset[] = "shaders/dagr_bn_relu.comp.spv";
constexpr char kBlockEpilogueShaderAsset[] = "shaders/dagr_block_epilogue.comp.spv";

constexpr uint32_t kGraphBindingCount = 7;   // + per-pixel queue counts
constexpr uint32_t kSplineBindingCount = 7;
constexpr uint32_t kPoolAssignBindingCount = 5;
constexpr uint32_t kScanBindingCount = 3;
constexpr uint32_t kPoolInvBindingCount = 4;
constexpr uint32_t kPoolMembersBindingCount = 6;
constexpr uint32_t kPoolReduceBindingCount = 12;
constexpr uint32_t kPoolEdgeFlagBindingCount = 3;
constexpr uint32_t kPoolRowCountBindingCount = 2;
constexpr uint32_t kPoolEmitBindingCount = 6;
// Three scan sets, because the same pipeline runs over three different buffer triples and
// all three stay resident: rewriting one set between dispatches would work only as long as
// nobody later merges these into one command buffer.
constexpr uint32_t kBnReluBindingCount = 3;
constexpr uint32_t kBlockEpilogueBindingCount = 6;
constexpr uint32_t kBlockSetCount = 6;   // conv2 LUT, conv2 ONLINE, bn+relu, epilogue, fused1, fused2
constexpr uint32_t kBlockBindingTotal =
    2 * kSplineBindingCount + kBnReluBindingCount + kBlockEpilogueBindingCount +
    2 * kSplineFusedBindingCount;
constexpr uint32_t kPoolSetCount = 10;
constexpr uint32_t kPoolBindingTotal =
    kPoolAssignBindingCount + 3 * kScanBindingCount + kPoolInvBindingCount +
    kPoolMembersBindingCount + kPoolReduceBindingCount + kPoolEdgeFlagBindingCount +
    kPoolRowCountBindingCount + kPoolEmitBindingCount;
constexpr uint32_t kDescriptorSetCount = 4 + kPoolSetCount + kBlockSetCount;
constexpr uint32_t kDescriptorBindingTotal =
    kGraphBindingCount + 3 * kSplineBindingCount + kPoolBindingTotal + kBlockBindingTotal;

void requireVk(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 std::to_string(static_cast<int>(result)));
    }
}

// Optional sampler capabilities must never become a requirement for existing
// Vulkan 1.0 kernels. Query failures simply leave the CPU sampler available.
bool hasVulkanExtension(VkPhysicalDevice physical, const char* name) {
    for (;;) {
        uint32_t count = 0;
        VkResult result = physical == VK_NULL_HANDLE
            ? vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr)
            : vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
        if (result != VK_SUCCESS) return false;
        std::vector<VkExtensionProperties> list(count);
        result = physical == VK_NULL_HANDLE
            ? vkEnumerateInstanceExtensionProperties(nullptr, &count, list.data())
            : vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, list.data());
        if (result == VK_INCOMPLETE) continue;
        if (result != VK_SUCCESS) return false;
        return std::any_of(list.begin(), list.begin() + count,
            [name](const VkExtensionProperties& entry) { return std::strcmp(entry.extensionName, name) == 0; });
    }
}

VkDeviceSize checkedBytes(std::initializer_list<uint64_t> factors) {
    uint64_t value = 1;
    for (uint64_t factor : factors) {
        if (factor != 0 && value > std::numeric_limits<uint64_t>::max() / factor) {
            throw std::runtime_error("DAGr buffer size overflow");
        }
        value *= factor;
    }
    return static_cast<VkDeviceSize>(value);
}

struct MappedBuffer {
    bool deviceLocal = false;   // allocated from a DEVICE_LOCAL-only type; never mapped
    uint32_t memoryType = 0;    // the Vulkan memory type index it was allocated from
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize capacity = 0;
    VkDeviceSize allocationBytes = 0;
    int hostPreference = 0;
    bool coherent = true;
};

struct StageTiming {
    int64_t engineWallNs = 0;
    int64_t prepareNs = 0;
    int64_t dispatchWallNs = 0;
    int64_t gpuCommandNs = -1;
    int64_t readbackNs = 0;
};

// Borrowed only during one synchronous runPool JNI call. Region copies transfer the
// active prefix directly into the final mapped input, so ART never has to expose or
// copy the complete high-water Java scratch array. No Java references are retained.
struct PoolInputArrays {
    JNIEnv* env;
    jfloatArray nodeX;
    jfloatArray nodePos;
    jintArray nodeBatch;
    jintArray edges;
};

// Per-call candidate; no global mode or retained Java references. Only active results
// cross JNI after the fence. In particular, output scratch is never copied into native.
struct PoolOutputArrays {
    JNIEnv* env;
    jintArray inv;
    jintArray counts;
    jfloatArray x;
    jfloatArray pos;
    jintArray edges;
    jfloatArray attr;
};

void writeFloatRegion(JNIEnv* env, jfloatArray array, uint64_t count, const MappedBuffer& buffer) {
    if (buffer.mapped == nullptr || count > buffer.size / sizeof(jfloat) ||
        count > static_cast<uint64_t>(std::numeric_limits<jsize>::max()))
        throw std::runtime_error("pool float output region exceeds mapped capacity");
    if (count != 0) env->SetFloatArrayRegion(array, 0, static_cast<jsize>(count),
                                            static_cast<const jfloat*>(buffer.mapped));
    if (env->ExceptionCheck()) throw std::runtime_error("Cannot copy pool float output region");
}

void writeIntRegion(JNIEnv* env, jintArray array, uint64_t sourceOffset, uint64_t targetOffset,
                    uint64_t count, const MappedBuffer& buffer) {
    if (buffer.mapped == nullptr || sourceOffset + count > buffer.size / sizeof(jint) ||
        targetOffset + count > static_cast<uint64_t>(std::numeric_limits<jsize>::max()))
        throw std::runtime_error("pool int output region exceeds mapped capacity");
    if (count != 0) env->SetIntArrayRegion(array, static_cast<jsize>(targetOffset), static_cast<jsize>(count),
                                         static_cast<const jint*>(buffer.mapped) + sourceOffset);
    if (env->ExceptionCheck()) throw std::runtime_error("Cannot copy pool int output region");
}

struct PoolImageInput {
    jfloatArray feature;
    float* sampledOutput;  // Optional debug readback, after the complete pool fence.
    bool residentBlock1 = false;
    const float* ownedFeature=nullptr;
    uint32_t ownedGeometrySaved=0;
    int32_t ownedPrefix=-1;
};

struct Block1ImageInput {
    const float* feature;
    const dagr_image_gpu::TapRecord* taps;
    const float* polarity;
};
struct Block1ImagePush { uint32_t nodeCount, groupsPerRow; };
struct Block1ImageState {
    MappedBuffer feature, taps, polarity;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkBuffer boundPositions = VK_NULL_HANDLE, boundOutput = VK_NULL_HANDLE;
    uint32_t capacity = 0;
};

struct PoolImagePush {
    uint32_t nodeCount, eventChannels, imageChannels, plane, groupsPerRow, baseNode = 0;
};
static_assert(sizeof(PoolImagePush) == 24);

struct PoolImageState {
    MappedBuffer events, feature, taps;
    std::vector<float> channelLastScratch;  // CPU fallback, reused by this slot only.
    // Independent snapshots prove input equivalence; they do not rely on node count,
    // Java array identity, or a promise that the producer remained unchanged.
    std::vector<float> prefixEvents, prefixPositions, prefixFeature;
    uint32_t prefixNodes = 0;
    dagr_image_gpu::ArithmeticGuard prefixArithmetic{};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkBuffer boundEvents = VK_NULL_HANDLE; // Descriptor identity only; never owns the source buffer.
    uint32_t eventChannels = 0, imageChannels = 0;
    dagr_image_gpu::Geometry geometry{};
    bool ready = false;
};

void copyFloatRegion(JNIEnv* env, jfloatArray array, uint64_t count, MappedBuffer& buffer) {
    if (buffer.mapped == nullptr || count > buffer.size / sizeof(jfloat) ||
        count > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
        throw std::runtime_error("pool float region exceeds mapped input capacity");
    }
    env->GetFloatArrayRegion(array, 0, static_cast<jsize>(count),
                            static_cast<jfloat*>(buffer.mapped));
    if (env->ExceptionCheck()) throw std::runtime_error("Cannot copy pool float input region");
}

void copyIntRegion(JNIEnv* env, jintArray array, uint64_t count, MappedBuffer& buffer) {
    if (buffer.mapped == nullptr || count > buffer.size / sizeof(jint) ||
        count > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
        throw std::runtime_error("pool int region exceeds mapped input capacity");
    }
    env->GetIntArrayRegion(array, 0, static_cast<jsize>(count),
                          static_cast<jint*>(buffer.mapped));
    if (env->ExceptionCheck()) throw std::runtime_error("Cannot copy pool int input region");
}

int64_t elapsedNanos(std::chrono::steady_clock::time_point start,
                    std::chrono::steady_clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

// Diagnostic-only ABI, mirrored by DagrGraphNative.POOL_PROFILE_NAMES. Parent
// timings overlap their children; only the documented partitions may be summed.
struct DetailedPoolProfile {
    static constexpr size_t kCount = 26;
    std::array<int64_t, kCount> values{};
};

// Fixed diagnostic ABI: 13 header fields followed by five (kernelId, gpuNs) pairs.
// This snapshot is engine-wide, not part of a slot; slotId identifies its producer.
struct DetailedKernelProfile {
    static constexpr uint32_t kMaxSegments = 5;
    static constexpr uint32_t kQueryCount = kMaxSegments * 2;
    static constexpr size_t kHeaderCount = 13;
    static constexpr size_t kCount = kHeaderCount + kQueryCount;
    std::array<int64_t, kCount> values{};
    DetailedKernelProfile() {
        values[9] = values[11] = -1;
        for (size_t i = 0; i < kMaxSegments; ++i) values[kHeaderCount + 2 * i + 1] = -1;
    }
};

// Diagnostic-only trace spans: no trace API call when detailed profiling is OFF.
// Native CPU phases can then be correlated with scheduler/frequency tracks rather
// than attributing changes in wall time to work that did not change.
class PoolDiagnosticTrace {
public:
    explicit PoolDiagnosticTrace(const char* name) noexcept {
        if (name && ATrace_isEnabled()) { ATrace_beginSection(name); active_ = true; }
    }
    ~PoolDiagnosticTrace() { stop(); }
    void stop() noexcept { if (active_) { ATrace_endSection(); active_ = false; } }
private:
    bool active_ = false;
};
constexpr const char* kPoolPhaseTraceNames[] = {
    "DAGR_pool_available", "DAGR_pool_jni", "DAGR_pool_jniChecks", "DAGR_pool_acquire", "DAGR_pool_release",
    "DAGR_pool_engine", "DAGR_pool_prepare", "DAGR_pool_cpu", "DAGR_pool_cpuAvailable",
    "DAGR_pool_eventCopy", "DAGR_pool_featureCopy", "DAGR_pool_positionCopy", "DAGR_pool_edgeCopy",
    "DAGR_pool_eventValidation", "DAGR_pool_featureValidation", "DAGR_pool_positionValidation", "DAGR_pool_edgeValidation",
    "DAGR_pool_tapPrepare", "DAGR_pool_arithmeticClassify", "DAGR_pool_flush", "DAGR_pool_fallback",
    "DAGR_pool_prepareResidual", "DAGR_pool_dispatch", "DAGR_pool_readback", "DAGR_pool_engineResidual", "DAGR_pool_jniResidual"
};

class OptionalPoolPhase {
public:
    OptionalPoolPhase(DetailedPoolProfile* profile, size_t field) noexcept
        : destination_(profile ? &profile->values[field] : nullptr), trace_(profile ? kPoolPhaseTraceNames[field] : nullptr) {
        if (destination_) start_ = std::chrono::steady_clock::now();
    }
    ~OptionalPoolPhase() { stop(); }
    void stop() noexcept {
        if (destination_) {
            *destination_ += elapsedNanos(start_, std::chrono::steady_clock::now());
            destination_ = nullptr;
            trace_.stop();
        }
    }
private:
    int64_t* destination_;
    PoolDiagnosticTrace trace_;
    std::chrono::steady_clock::time_point start_{};
};

int64_t threadCpuNanosForPoolProfile() noexcept {
    timespec stamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &stamp) != 0) return -1;
    return static_cast<int64_t>(stamp.tv_sec) * 1'000'000'000LL + stamp.tv_nsec;
}

// Declared outside the JNI try block: its destructor runs AFTER every array view
// destructor (including actual Release*ArrayElements), so jniWall contains them.
class OptionalPoolJniProfile {
public:
    explicit OptionalPoolJniProfile(DetailedPoolProfile* profile) noexcept : profile_(profile) {
        if (profile_) start_ = std::chrono::steady_clock::now();
    }
    void success() noexcept { success_ = true; }
    ~OptionalPoolJniProfile() {
        if (!profile_) return;
        auto& v = profile_->values;
        v[1] = elapsedNanos(start_, std::chrono::steady_clock::now());
        if (!success_) return; // Partial/error profiles are never reported as available.
        v[25] = v[1] - v[2] - v[3] - v[4] - v[5];
        v[0] = 1;
    }
private:
    DetailedPoolProfile* profile_;
    bool success_ = false;
    std::chrono::steady_clock::time_point start_{};
};

struct ScopedHostTimer {
    int64_t& total;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~ScopedHostTimer() { total += elapsedNanos(start, std::chrono::steady_clock::now()); }
};

// Field order and packing must match the push_constant blocks in the two shaders exactly;
// std430 on scalars-only blocks is plain sequential uint packing.
struct GraphPush {
    uint32_t eventCount;
    uint32_t queueDepth;
    uint32_t height;
    uint32_t width;
    uint32_t radiusInt;
    uint32_t deltaTus;
    uint32_t maxNeighbors;
    uint32_t minIndex;
    uint32_t edgeStride;
    uint32_t baseNode = 0;
};

struct SplinePush {
    uint32_t nodeCount;
    uint32_t inChannels;
    uint32_t outChannels;
    uint32_t kernelSize;
    uint32_t maxNeighbors;
    uint32_t edgeStride;
    uint32_t maxValueBits;
};

// Layer-1 fused-offset variant. The online kernel evaluates four spline basis functions
// per edge and touches four (Cin,Cout) matrices; this one indexes a single fused matrix per
// integer offset. Both are kept: the online kernel is the numerical oracle the LUT path is
// A/B'd against on the same input, because a table built with a transposed index produces
// plausible output that no aggregate check rejects (measured 8.4e-01 relative error).
struct OnlineFusedPush { SplinePush spline; uint32_t epsBits; };
static_assert(sizeof(OnlineFusedPush) == 8 * sizeof(uint32_t));

struct OnlineRowState {
    bool valid=false;
    uint32_t nodes=0,channels=0,maxBits=0,profile=0;
    std::vector<float> x,pos;
    std::vector<std::vector<int32_t>> incoming;
};

struct SplineLutPush {
    uint32_t nodeCount;
    uint32_t inChannels;
    uint32_t outChannels;
    uint32_t radius;
    uint32_t maxNeighbors;
    uint32_t edgeStride;
    uint32_t widthBits;
    uint32_t heightBits;
    uint32_t nodesPerRow;
};

static_assert(sizeof(GraphPush) == 10 * sizeof(uint32_t));
static_assert(sizeof(SplinePush) == 7 * sizeof(uint32_t));
struct PoolAssignPush {
    uint32_t nodeCount;
    uint32_t capacity;
    uint32_t sizeXBits;
    uint32_t sizeYBits;
    uint32_t sizeTBits;
    uint32_t sizeBBits;
    uint32_t strideX;
    uint32_t strideY;
    uint32_t strideT;
    uint32_t strideB;
    uint32_t groupsPerRow;
};

struct ScanPush {
    uint32_t count;
    uint32_t totalSlot;
};
static_assert(sizeof(ScanPush) == 2 * sizeof(uint32_t));

struct PoolNodePush {          // shared by pool_inv and pool_members
    uint32_t nodeCount;
    uint32_t groupsPerRow;
    uint32_t clusterCapacity;
    uint32_t suffixBase;
};

struct PoolReducePush {
    uint32_t clusterCount;
    uint32_t channels;
    uint32_t whInvXBits;
    uint32_t whInvYBits;
    uint32_t groupsPerRow;
    uint32_t aggrMean;      // 0 = scatter_max (pool1..pool3), 1 = mean (pool4)
    uint32_t cacheEpoch, cacheChannels;
};

struct PoolEdgeFlagPush {
    uint32_t slotCount;
    uint32_t nodeCount;
    uint32_t edgeStride;
    uint32_t wordsPerRow;
    uint32_t groupsPerRow;
};

struct PoolRowCountPush {
    uint32_t clusterCount;
    uint32_t wordsPerRow;
    uint32_t groupsPerRow;
};

struct PoolEmitPush {
    uint32_t clusterCount;
    uint32_t wordsPerRow;
    uint32_t maxEdges;
    uint32_t invScaleBits;
    uint32_t groupsPerRow;
};

struct SplineLutPackedPush {
    uint32_t nodeCount;
    uint32_t inChannels;
    uint32_t outChannels;
    uint32_t radius;
    uint32_t maxNeighbors;
    uint32_t edgeStride;
    uint32_t widthBits;
    uint32_t heightBits;
    uint32_t groupsPerRow;
    uint32_t nodesPerGroup;
};

static_assert(sizeof(SplineLutPush) == 9 * sizeof(uint32_t));
struct BlockEpiloguePackedPush {
    uint32_t nodeCount;
    uint32_t channels;
    uint32_t origChannels;
    uint32_t epsBits;
    uint32_t groupsPerRow;
    uint32_t nodesPerGroup;
};

static_assert(sizeof(SplineLutPackedPush) == 10 * sizeof(uint32_t));
struct SplineLutFusedPush {
    uint32_t nodeCount;
    uint32_t inChannels;
    uint32_t outChannels;
    uint32_t radius;
    uint32_t maxNeighbors;
    uint32_t edgeStride;
    uint32_t widthBits;
    uint32_t heightBits;
    uint32_t groupsPerRow;
    uint32_t nodesPerGroup;
    uint32_t epsBits;
    uint32_t tail;           // 1 = BN+ReLU (conv1), 2 = skip epilogue (conv2)
    uint32_t origChannels;
    uint32_t baseNode = 0;
};

static_assert(sizeof(BlockEpiloguePackedPush) == 6 * sizeof(uint32_t));
static_assert(sizeof(SplineLutFusedPush) == 14 * sizeof(uint32_t));
static_assert(sizeof(PoolAssignPush) == 11 * sizeof(uint32_t));
static_assert(sizeof(PoolReducePush) == 8 * sizeof(uint32_t));
static_assert(sizeof(PoolEdgeFlagPush) == 5 * sizeof(uint32_t));
struct BnReluPush {
    uint32_t nodeCount;
    uint32_t channels;
    uint32_t epsBits;
    uint32_t groupsPerRow;
};

struct BlockEpiloguePush {
    uint32_t nodeCount;
    uint32_t channels;
    uint32_t origChannels;
    uint32_t epsBits;
    uint32_t groupsPerRow;
};

static_assert(sizeof(PoolEmitPush) == 5 * sizeof(uint32_t));
static_assert(sizeof(BnReluPush) == 4 * sizeof(uint32_t));
static_assert(sizeof(BlockEpiloguePush) == 5 * sizeof(uint32_t));

std::vector<uint32_t> loadAsset(AAssetManager* assets, const char* path) {
    AAsset* asset = AAssetManager_open(assets, path, AASSET_MODE_BUFFER);
    if (asset == nullptr) {
        throw std::runtime_error(std::string("missing shader asset: ") + path);
    }
    const size_t bytes = static_cast<size_t>(AAsset_getLength(asset));
    if (bytes == 0 || (bytes % 4) != 0) {
        AAsset_close(asset);
        throw std::runtime_error(std::string("bad SPIR-V size for ") + path);
    }
    std::vector<uint32_t> words(bytes / 4);
    std::memcpy(words.data(), AAsset_getBuffer(asset), bytes);
    AAsset_close(asset);
    return words;
}

class DagrEngine {
public:
    // Dispatch geometry, declared first because public entry points return it.
    struct Grid2D {
        uint32_t x;
        uint32_t y;
        uint32_t perRow;
    };

    explicit DagrEngine(AAssetManager* assets) {
        residentAssets_=assets;
        try {
            createInstance();
            selectPhysicalDevice();
            createDevice();
            graphSpirv_ = loadAsset(assets, kGraphShaderAsset);
            graphSpiral4Spirv_ = loadAsset(assets, kGraphSpiral4ShaderAsset);
            splineSpirv_ = loadAsset(assets, kSplineShaderAsset);
            const char* layer2Assets[] = {"shaders/dagr_layer2_static_conv1.comp.spv",
                "shaders/dagr_layer2_static_conv2.comp.spv", "shaders/dagr_layer2_packed_conv1.comp.spv",
                "shaders/dagr_layer2_packed_conv2.comp.spv", "shaders/dagr_layer2_fused_conv1.comp.spv",
                "shaders/dagr_layer2_fused_conv2.comp.spv",
                "shaders/dagr_layer2_vec4_conv1.comp.spv", "shaders/dagr_layer2_vec4_conv2.comp.spv",
                "shaders/dagr_layer2_root_transpose_conv1.comp.spv"};
            for (size_t i = 0; i < 9; ++i) layer2Spirv_[i] = loadAsset(assets, layer2Assets[i]);
            splineLutSpirv_ = loadAsset(assets, kSplineLutShaderAsset);
            splineLutPackedSpirv_ = loadAsset(assets, kSplineLutPackedShaderAsset);
            blockEpiloguePackedSpirv_ = loadAsset(assets, kBlockEpiloguePackedShaderAsset);
            splineLutFusedSpirv_ = loadAsset(assets, kSplineLutFusedShaderAsset);
            splineLutFusedStaticConv1Spirv_ = loadAsset(assets, kSplineLutFusedStaticConv1Asset);
            splineLutFusedStaticConv2Spirv_ = loadAsset(assets, kSplineLutFusedStaticConv2Asset);
            poolAssignSpirv_ = loadAsset(assets, kPoolAssignShaderAsset);
            scanSpirv_ = loadAsset(assets, kScanShaderAsset);
            poolInvSpirv_ = loadAsset(assets, kPoolInvShaderAsset);
            poolMembersSpirv_ = loadAsset(assets, kPoolMembersShaderAsset);
            poolReduceSpirv_ = loadAsset(assets, kPoolReduceShaderAsset);
            poolEdgeFlagSpirv_ = loadAsset(assets, kPoolEdgeFlagShaderAsset);
            poolRowCountSpirv_ = loadAsset(assets, kPoolRowCountShaderAsset);
            poolEmitSpirv_ = loadAsset(assets, kPoolEmitShaderAsset);
            poolImageSpirv_ = loadAsset(assets, kPoolImageShaderAsset);
            block1ImageSpirv_ = loadAsset(assets, "shaders/dagr_block1_image_prepare.comp.spv");
            bnReluSpirv_ = loadAsset(assets, kBnReluShaderAsset);
            blockEpilogueSpirv_ = loadAsset(assets, kBlockEpilogueShaderAsset);
            createPipelines();
            createCommands();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~DagrEngine() { cleanup(); }

    void cleanup() noexcept {
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);
            releaseResidentFeatures();
            destroyResidentGeometry();
            // No descriptor can be used after this wait. Release per-slot pools before
            // the buffers they reference and before the shared descriptor-set layouts.
            for (auto& entry : descriptorSlots_) {
                if (entry.second.pool != VK_NULL_HANDLE)
                    vkDestroyDescriptorPool(device_, entry.second.pool, nullptr);
            }
            descriptorSlots_.clear();
            reuseBuffers_ = false;
            destroyBlock1ImageState();
            if (block1ImagePipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, block1ImagePipeline_, nullptr);
            if (block1ImagePipelineLayout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, block1ImagePipelineLayout_, nullptr);
            if (block1ImageModule_ != VK_NULL_HANDLE) vkDestroyShaderModule(device_, block1ImageModule_, nullptr);
            if (block1ImageSetLayout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, block1ImageSetLayout_, nullptr);
            clearBufferCache();
            destroyCurrentSlotBuffers();
            for (auto& entry : slots_) {
                swapState(entry.second);
                destroyCurrentSlotBuffers();
            }
            slots_.clear();
            const VkPipeline blockPipelines[] = {bnReluPipeline_, blockEpiloguePipeline_};
            for (VkPipeline pipeline : blockPipelines) {
                if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline, nullptr);
            }
            if (bnReluPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, bnReluPipelineLayout_, nullptr);
            if (blockEpiloguePipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, blockEpiloguePipelineLayout_, nullptr);
            if (bnReluModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, bnReluModule_, nullptr);
            if (blockEpilogueModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, blockEpilogueModule_, nullptr);
            if (bnReluSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, bnReluSetLayout_, nullptr);
            if (blockEpilogueSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, blockEpilogueSetLayout_, nullptr);
            const VkPipeline poolPipelines[] = {
                poolAssignPipeline_,   scanPipeline_,          poolInvPipeline_,
                poolMembersPipeline_,  poolReducePipeline_,    poolEdgeFlagPipeline_,
                poolRowCountPipeline_, poolEmitPipeline_, poolImagePipeline_};
            for (VkPipeline pipeline : poolPipelines) {
                if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline, nullptr);
            }
            const VkPipelineLayout poolPipelineLayouts[] = {
                poolAssignPipelineLayout_,   scanPipelineLayout_,
                poolInvPipelineLayout_,      poolMembersPipelineLayout_,
                poolReducePipelineLayout_,   poolEdgeFlagPipelineLayout_,
                poolRowCountPipelineLayout_, poolEmitPipelineLayout_, poolImagePipelineLayout_};
            for (VkPipelineLayout layout : poolPipelineLayouts) {
                if (layout != VK_NULL_HANDLE)
                    vkDestroyPipelineLayout(device_, layout, nullptr);
            }
            const VkShaderModule poolModules[] = {
                poolAssignModule_,   scanModule_,          poolInvModule_,
                poolMembersModule_,  poolReduceModule_,    poolEdgeFlagModule_,
                poolRowCountModule_, poolEmitModule_, poolImageModule_};
            for (VkShaderModule module : poolModules) {
                if (module != VK_NULL_HANDLE)
                    vkDestroyShaderModule(device_, module, nullptr);
            }
            const VkDescriptorSetLayout poolSetLayouts[] = {
                poolAssignSetLayout_,   scanSetLayout_,          poolInvSetLayout_,
                poolMembersSetLayout_,  poolReduceSetLayout_,    poolEdgeFlagSetLayout_,
                poolRowCountSetLayout_, poolEmitSetLayout_, poolImageSetLayout_};
            for (VkDescriptorSetLayout layout : poolSetLayouts) {
                if (layout != VK_NULL_HANDLE)
                    vkDestroyDescriptorSetLayout(device_, layout, nullptr);
            }
            if (splineLutPackedPipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutPackedPipeline_, nullptr);
            if (splineLutPacked128Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutPacked128Pipeline_, nullptr);
            if (blockEpiloguePackedPipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, blockEpiloguePackedPipeline_, nullptr);
            if (blockEpiloguePacked128Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, blockEpiloguePacked128Pipeline_, nullptr);
            if (blockEpiloguePackedPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, blockEpiloguePackedPipelineLayout_, nullptr);
            if (blockEpiloguePackedModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, blockEpiloguePackedModule_, nullptr);
            if (splineLutFusedPipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutFusedPipeline_, nullptr);
            if (splineLutFused128Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutFused128Pipeline_, nullptr);
            if (splineLutFusedStaticConv1Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutFusedStaticConv1Pipeline_, nullptr);
            if (splineLutFusedStaticConv2Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutFusedStaticConv2Pipeline_, nullptr);
            if (splineLutFusedPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, splineLutFusedPipelineLayout_, nullptr);
            if (splineLutFusedModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineLutFusedModule_, nullptr);
            if (splineLutFusedStaticConv1Module_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineLutFusedStaticConv1Module_, nullptr);
            if (splineLutFusedStaticConv2Module_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineLutFusedStaticConv2Module_, nullptr);
            if (splineFusedSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, splineFusedSetLayout_, nullptr);
            if (splineLutPackedPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, splineLutPackedPipelineLayout_, nullptr);
            if (splineLutPackedModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineLutPackedModule_, nullptr);
            if (splineLutPipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splineLutPipeline_, nullptr);
            if (splineLutPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, splineLutPipelineLayout_, nullptr);
            if (splineLutModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineLutModule_, nullptr);
            if (splineLutSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, splineLutSetLayout_, nullptr);
            if (splinePipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, splinePipeline_, nullptr);
            for (VkPipeline pipeline : layer2Pipelines_)
                if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline, nullptr);
            for (VkShaderModule module : layer2Modules_)
                if (module != VK_NULL_HANDLE) vkDestroyShaderModule(device_, module, nullptr);
            if (graphPipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, graphPipeline_, nullptr);
            if (graphSpiral4Pipeline_ != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, graphSpiral4Pipeline_, nullptr);
            if (splinePipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, splinePipelineLayout_, nullptr);
            if (graphPipelineLayout_ != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, graphPipelineLayout_, nullptr);
            if (splineModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, splineModule_, nullptr);
            if (graphModule_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, graphModule_, nullptr);
            if (graphSpiral4Module_ != VK_NULL_HANDLE)
                vkDestroyShaderModule(device_, graphSpiral4Module_, nullptr);
            if (pool_ != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(device_, pool_, nullptr);
            if (splineSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, splineSetLayout_, nullptr);
            if (graphSetLayout_ != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, graphSetLayout_, nullptr);
            if (queryPool_ != VK_NULL_HANDLE)
                vkDestroyQueryPool(device_, queryPool_, nullptr);
            if (kernelQueryPool_ != VK_NULL_HANDLE)
                vkDestroyQueryPool(device_, kernelQueryPool_, nullptr);
            if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
            if (commandPool_ != VK_NULL_HANDLE)
                vkDestroyCommandPool(device_, commandPool_, nullptr);
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }

    DagrEngine(const DagrEngine&) = delete;
    DagrEngine& operator=(const DagrEngine&) = delete;

    /**
     * Sizes every buffer for the largest window this instance will run. Called once; a
     * second call with bigger bounds reallocates.
     */
    void configure(uint32_t maxNodes, uint32_t maxNeighbors, uint32_t queueDepth,
                   uint32_t height, uint32_t width, uint32_t inChannels,
                   uint32_t outChannels, uint32_t kernelSize) {
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        if (maxNodes == 0 || maxNeighbors == 0 || queueDepth == 0 || height == 0 ||
            width == 0 || inChannels == 0 || outChannels == 0 || kernelSize < 2) {
            throw std::runtime_error("all DAGr dimensions must be positive (kernelSize >= 2)");
        }
        const uint64_t edgeStride64 = static_cast<uint64_t>(maxNodes) * maxNeighbors;
        if (edgeStride64 > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("maxNodes * maxNeighbors exceeds uint32 range");
        }
        const uint64_t graphGroups = 1u + (static_cast<uint64_t>(maxNodes) - 1u) / 64u;
        if (graphGroups > properties_.limits.maxComputeWorkGroupCount[0]) {
            throw std::runtime_error("maxNodes exceeds graph dispatch capacity");
        }
        const uint32_t splineDispatchWidth =
            std::min(properties_.limits.maxComputeWorkGroupCount[0], 65535u);
        const uint64_t splineRows =
            1u + (static_cast<uint64_t>(maxNodes) - 1u) / splineDispatchWidth;
        if (splineRows > properties_.limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("maxNodes exceeds 2-D spline dispatch capacity");
        }

        requireVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(configure)");
        // Handles may be recycled after the slot's node buffers are destroyed.
        // Force a descriptor rewrite on the next GPU preparation even if the
        // numeric VkBuffer values happen to match their former identities.
        block1Image_.boundOutput=VK_NULL_HANDLE; block1Image_.boundPositions=VK_NULL_HANDLE;
        configured_ = false;
        weightsUploaded_ = false;
        prefixCachedNodes_ = 0;
        graphBuilt_ = false;
        graphNodeCount_ = 0;
        // The block and pool descriptor sets reference nodeIn_/nodePos_/edges_/counts_/
        // nodeOut_, which are destroyed below, so their readiness cannot survive a
        // re-configure: every upload after this has to be repeated.
        prefixCachedNodes_ = 0;
        lutUploaded_ = false;
        lutRadius_ = 0;
        prefixCachedNodes_ = 0;
        onlineRowState_.valid = false;
        blockReady_ = false;
        layerOnline_ = false;
        for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
        poolConfigured_ = false;
        destroyPoolImageState(poolImage_);
        for (MappedBuffer* b : poolBuffers()) destroyBuffer(*b);
        for (MappedBuffer* b : allBuffers()) destroyBuffer(*b);

        maxNodes_ = maxNodes;
        maxNeighbors_ = maxNeighbors;
        queueDepth_ = queueDepth;
        height_ = height;
        width_ = width;
        inChannels_ = inChannels;
        outChannels_ = outChannels;
        kernelSize_ = kernelSize;
        edgeStride_ = static_cast<uint32_t>(edgeStride64);

        const bool dl = deviceLocalMode();
        try {
            // Host-built inputs stay host-visible in every mode: the event queue is written by
            // the CPU each window, and moving 35 MB through staging would confound the A/B.
            posInt_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes, 3}));
            indices_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            timestamps_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            eventQueue_ = createBuffer(
                checkedBytes({sizeof(uint32_t), queueDepth, height, width}));
            queueCounts_ = createBuffer(checkedBytes({sizeof(uint32_t), height, width}));
            // Everything the kernels read or write among themselves follows the mode.
            edges_ = createBuffer(checkedBytes({sizeof(uint32_t), 2, edgeStride_}), dl);
            counts_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}), dl);
            nodeIn_ = createBuffer(checkedBytes({sizeof(float), maxNodes, inChannels}), dl);
            nodePos_ = createBuffer(checkedBytes({sizeof(float), maxNodes, 3}), dl);
            splineWeight_ = createBuffer(checkedBytes(
                {sizeof(float), kernelSize, kernelSize, inChannels, outChannels}), dl);
            rootWeight_ =
                createBuffer(checkedBytes({sizeof(float), outChannels, inChannels}), dl);
            rootWeightT_ =
                createBuffer(checkedBytes({sizeof(float), inChannels, outChannels}), dl);
            nodeOut_ = createBuffer(checkedBytes({sizeof(float), maxNodes, outChannels}), dl);
            if (dl) {
                staging_ = createBuffer(checkedBytes({sizeof(float), maxNodes, inChannels + 3u}));
                readback_ = createBuffer(checkedBytes({sizeof(float), maxNodes, outChannels}));
            } else {
                staging_ = createBuffer(4);
                readback_ = createBuffer(4);
            }
            // The fused-offset table is sized by uploadOffsetLut, which is the only caller
            // that knows the radius. A 4-byte placeholder keeps the descriptor write in
            // configure() valid; a later upload reallocates and rewrites just that binding.
            offsetLut_ = createBuffer(4);

            writeDescriptors();
            configured_ = true;
        } catch (...) {
            for (MappedBuffer* b : allBuffers()) destroyBuffer(*b);
            throw;
        }
    }

    void uploadWeights(const float* spline, const float* root) {
        if (!configured_) throw std::runtime_error("uploadWeights before configure");
        writeBuffer(splineWeight_, spline,
                    static_cast<VkDeviceSize>(kernelSize_) * kernelSize_ * inChannels_ *
                        outChannels_ * sizeof(float));
        writeBuffer(rootWeight_, root,
                    static_cast<VkDeviceSize>(outChannels_) * inChannels_ * sizeof(float));
        writeBuffer(rootWeightT_, transposed(root, outChannels_, inChannels_).data(),
                    static_cast<VkDeviceSize>(outChannels_) * inChannels_ * sizeof(float));
        prefixCachedNodes_ = 0;
        weightsUploaded_ = true;
    }

    /**
     * Builds the final per-pixel event queue exactly as ev_graph.py does, then dispatches
     * the graph shader. A reverse event scan writes each pixel's newest Q entries directly;
     * this is equivalent to repeated newest-first shifts but is O(N) instead of O(N * Q).
     */
    /**
     * Host side of graph construction: validation, the per-pixel event queue, and the edge
     * sentinel fill. Split out of buildGraph so the fused single-submit path runs exactly
     * the same preparation -- if the two ever diverge, the fused path's output would differ
     * from the two-submit path's for reasons that have nothing to do with submission.
     */
    uint32_t prepareGraphInputs(const int32_t* posInt, uint32_t nodeCount, uint32_t radiusInt,
                            const char* caller, uint32_t preserveNodes = 0) {
        if (!configured_) throw std::runtime_error(std::string(caller) + " before configure");
        if (nodeCount == 0) throw std::runtime_error("nodeCount must be positive");
        if (nodeCount > maxNodes_) throw std::runtime_error("nodeCount exceeds maxNodes");
        if (radiusInt > std::max(width_, height_)) {
            throw std::runtime_error("radiusInt is larger than the configured image");
        }
        if(ownedGraphQueue_ && preserveNodes>0)return prepareOwnedGraphAppend(posInt,nodeCount,preserveNodes);
        prefixCachedNodes_ = 0;
        graphBuilt_ = false;
        graphNodeCount_ = 0;

        for (uint32_t e = 0; e < nodeCount; ++e) {
            const int32_t x = posInt[3 * e];
            const int32_t y = posInt[3 * e + 1];
            if (x < 0 || y < 0 || x >= static_cast<int32_t>(width_) ||
                y >= static_cast<int32_t>(height_)) {
                throw std::runtime_error("event position is outside the configured image");
            }
        }

        // Plane-major (Q, H, W) queue -- upstream's layout, which a device A/B showed is
        // the right one for the spiral scan (see dagr_graph.comp) -- with a per-pixel count
        // as the loop bound instead of a -1 sentinel. Only the 275 KB of counts are cleared
        // per window; the 35 MB queue is never filled, and stale entries past a pixel's
        // count are simply never read.
        auto* queue = static_cast<int32_t*>(eventQueue_.mapped);
        auto* queueCounts = static_cast<uint32_t*>(queueCounts_.mapped);
        std::fill(queueCounts, queueCounts + static_cast<size_t>(height_) * width_, 0u);
        auto* idx = static_cast<int32_t*>(indices_.mapped);
        auto* ts = static_cast<int32_t*>(timestamps_.mapped);
        auto* pos = static_cast<int32_t*>(posInt_.mapped);
        std::memcpy(pos, posInt, static_cast<size_t>(nodeCount) * 3 * sizeof(int32_t));

        const size_t plane = static_cast<size_t>(height_) * width_;
        for (uint32_t e = 0; e < nodeCount; ++e) {
            idx[e] = static_cast<int32_t>(e);
            ts[e] = posInt[3 * e + 2];
        }

        for (uint32_t reverse = nodeCount; reverse > 0; --reverse) {
            const uint32_t e = reverse - 1;
            const size_t cell = static_cast<size_t>(posInt[3 * e + 1]) * width_ +
                                static_cast<size_t>(posInt[3 * e + 0]);
            uint32_t& count = queueCounts[cell];
            if (count < queueDepth_) {
                queue[static_cast<size_t>(count) * plane + cell] =
                    static_cast<int32_t>(e);
                ++count;
            } else {
                // A final bounded queue can evict predecessors of OLD destinations.
                preserveNodes = 0;
            }
        }

        // Upstream pre-fills the edge buffer with -1 and leaves unfilled slots at -1; the
        // shader writes only what it finds, so the sentinel must be laid down here -- by the
        // host when the buffer is mapped, by vkCmdFillBuffer at the head of the command
        // buffer when it is device-local (dispatchBlock1 does that).
        if (!edges_.deviceLocal) {
            // Only the slots of this window's nodes: the graph shader writes node i's slots
            // at i * maxNeighbors, the conv kernels read counts[dst] slots for dst < nodeCount,
            // and runPool flags slotCount = nodeCount * maxNeighbors. Filling up to
            // edgeStride_ (maxNodes-based) would scale with the slot's capacity, not the window.
            auto* edges = static_cast<int32_t*>(edges_.mapped);
            const size_t used = static_cast<size_t>(nodeCount) * maxNeighbors_;
            const size_t saved = static_cast<size_t>(preserveNodes) * maxNeighbors_;
            std::fill(edges + saved, edges + used, -1);
            std::fill(edges + edgeStride_ + saved, edges + edgeStride_ + used, -1);
            flush(edges_);
        }

        flush(eventQueue_);
        flush(queueCounts_);
        flush(indices_);
        flush(timestamps_);
        flush(posInt_);
        return preserveNodes;
    }

    void buildGraph(const int32_t* posInt, uint32_t nodeCount, uint32_t radiusInt,
                    uint32_t deltaTus) {
        graphTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (edges_.deviceLocal) {
            throw std::runtime_error(
                "buildGraph is not wired for device-local mode (no sentinel fill); use runBlock1");
        }
        prepareGraphInputs(posInt, nodeCount, radiusInt, "buildGraph");
        graphTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        GraphPush push{nodeCount, queueDepth_, height_, width_, radiusInt, deltaTus,
                       maxNeighbors_, 0u, edgeStride_};
        const auto dispatchStart = std::chrono::steady_clock::now();
        graphTiming_.gpuCommandNs =
            dispatch(graphPipelineForRadius(radiusInt), graphPipelineLayout_, graphSet_, &push, sizeof(push),
                     1u + (nodeCount - 1u) / 64u);
        graphTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());
        graphBuilt_ = true;
        graphNodeCount_ = nodeCount;
        graphTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    void uploadGraph(const int32_t* edgeIndex, uint32_t edgeCount, uint32_t nodeCount) {
        graphTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!configured_) throw std::runtime_error("uploadGraph before configure");
        if (edges_.deviceLocal) {
            throw std::runtime_error("uploadGraph is not wired for device-local mode");
        }
        if (nodeCount == 0 || nodeCount > maxNodes_) {
            throw std::runtime_error("uploadGraph nodeCount is out of range");
        }
        if (edgeCount > static_cast<uint64_t>(nodeCount) * maxNeighbors_) {
            throw std::runtime_error("edgeCount exceeds graph capacity");
        }
        prefixCachedNodes_ = 0;
        graphBuilt_ = false;
        graphNodeCount_ = 0;

        auto* edges = static_cast<int32_t*>(edges_.mapped);
        auto* counts = static_cast<uint32_t*>(counts_.mapped);
        // Only this graph's nodes (see prepareGraphInputs): a resident slot may be sized
        // well above nodeCount, and no kernel reads past nodeCount * maxNeighbors.
        const size_t used = static_cast<size_t>(nodeCount) * maxNeighbors_;
        std::fill(edges, edges + used, -1);
        std::fill(edges + edgeStride_, edges + edgeStride_ + used, -1);
        std::fill(counts, counts + nodeCount, 0u);

        for (uint32_t e = 0; e < edgeCount; ++e) {
            const int32_t src = edgeIndex[e];
            const int32_t dst = edgeIndex[edgeCount + e];
            if (src < 0 || dst < 0 || src >= static_cast<int32_t>(nodeCount) ||
                dst >= static_cast<int32_t>(nodeCount)) {
                throw std::runtime_error("edge index is outside nodeCount");
            }
            const uint32_t slot = counts[dst]++;
            if (slot >= maxNeighbors_) {
                throw std::runtime_error("a destination exceeds maxNeighbors");
            }
            const size_t offset = static_cast<size_t>(dst) * maxNeighbors_ + slot;
            edges[offset] = src;
            edges[edgeStride_ + offset] = dst;
        }

        flush(edges_);
        flush(counts_);
        graphBuilt_ = true;
        graphNodeCount_ = nodeCount;
        graphTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
        graphTiming_.engineWallNs = graphTiming_.prepareNs;
    }

    /**
     * Installs the layer-1 fused-offset table: one (Cin, Cout) matrix per integer offset,
     * (2r+1)^2 of them. Reallocates the buffer and rewrites binding 4 of the LUT set.
     *
     * The caller owns the table's provenance. It is generated from the checkpoint's spline
     * weights AND the frozen width/height/max_value/radius -- a change to any of those
     * invalidates it -- so the host records the radius it was built for and refuses a run
     * whose radius disagrees, rather than silently indexing a differently-shaped table.
     */
    void uploadOffsetLut(const float* lut, uint32_t radius) {
        if (!configured_) throw std::runtime_error("uploadOffsetLut before configure");
        const uint32_t side = 2u * radius + 1u;
        const VkDeviceSize bytes =
            checkedBytes({sizeof(float), side, side, inChannels_, outChannels_});
        requireVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(uploadOffsetLut)");
        prefixCachedNodes_ = 0;
        lutUploaded_ = false;
        destroyBuffer(offsetLut_);
        offsetLut_ = createBuffer(bytes, deviceLocalMode());
        writeBuffer(offsetLut_, lut, bytes);

        VkDescriptorBufferInfo info{offsetLut_.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = splineLutSet_;
        w.dstBinding = 4;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        updateDescriptors(1, &w);
        if (blockReady_) {
            // The fused conv1 set also reads this table; keep it pointed at the new buffer.
            VkWriteDescriptorSet wf = w;
            wf.dstSet = splineFusedSet1_;
            updateDescriptors(1, &wf);
        }
        lutRadius_ = radius;
        lutUploaded_ = true;
    }

    void runSpline(const float* nodeIn, const float* nodePos, uint32_t nodeCount,
                   float maxValue, float* out, int32_t* edgesOut, uint32_t* countsOut) {
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        splineTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!configured_) throw std::runtime_error("runSpline before configure");
        if (!weightsUploaded_) throw std::runtime_error("runSpline before uploadWeights");
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runSpline is not wired for device-local mode; use runBlock1");
        }
        if (!graphBuilt_) throw std::runtime_error("runSpline before graph construction");
        if (nodeCount != graphNodeCount_) {
            throw std::runtime_error("runSpline nodeCount does not match the current graph");
        }
        if (!std::isfinite(maxValue) || maxValue <= 0.0f) {
            throw std::runtime_error("maxValue must be finite and positive");
        }
        std::memcpy(nodeIn_.mapped, nodeIn,
                    static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float));
        std::memcpy(nodePos_.mapped, nodePos,
                    static_cast<size_t>(nodeCount) * 3 * sizeof(float));
        flush(nodeIn_);
        flush(nodePos_);
        splineTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        uint32_t bits;
        std::memcpy(&bits, &maxValue, sizeof(bits));
        // Keep X at the Vulkan portability floor even when a desktop driver advertises a
        // larger value, so the >65k path is deterministic and continuously tested.
        const uint32_t usableX =
            std::min(properties_.limits.maxComputeWorkGroupCount[0], 65535u);
        const uint32_t groupsY = 1u + (nodeCount - 1u) / usableX;
        // Balance the final row instead of dispatching usableX*groupsY groups and letting
        // thousands of padded groups return immediately (114,696 -> 57,348 x 2).
        const uint32_t groupsX = 1u + (nodeCount - 1u) / groupsY;
        SplinePush push{nodeCount, inChannels_, outChannels_, kernelSize_, maxNeighbors_,
                        edgeStride_, bits};
        // One workgroup per destination node: the edge buffer is already grouped by
        // destination, so each group reads a contiguous slot range and writes only its
        // own node -- no atomics, no sort.
        const auto dispatchStart = std::chrono::steady_clock::now();
        splineTiming_.gpuCommandNs =
            dispatch(splinePipeline_, splinePipelineLayout_, splineSet_, &push,
                     sizeof(push), groupsX, groupsY);
        splineTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());

        const auto readbackStart = std::chrono::steady_clock::now();
        invalidate(nodeOut_);
        std::memcpy(out, nodeOut_.mapped,
                    static_cast<size_t>(nodeCount) * outChannels_ * sizeof(float));
        if (edgesOut != nullptr) {
            invalidate(edges_);
            std::memcpy(edgesOut, edges_.mapped,
                        2 * static_cast<size_t>(edgeStride_) * sizeof(int32_t));
        }
        if (countsOut != nullptr) {
            invalidate(counts_);
            std::memcpy(countsOut, counts_.mapped,
                        static_cast<size_t>(nodeCount) * sizeof(uint32_t));
        }
        splineTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        splineTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /**
     * Layer-1 spline via the fused offset table: one matrix read per edge instead of four.
     *
     * Deliberately a separate entry point rather than a mode flag on runSpline, so an A/B
     * on the same window runs both kernels over the SAME graph and the same buffers, and a
     * divergence can only come from the kernel under test. Timing lands in the same
     * splineTiming_ block, so the two paths are compared on identical instrumentation.
     */
    /** Packed variant of the layer-1 table dispatch: 64/Cout nodes per workgroup. */
    Grid2D packedGrid(uint32_t nodeCount, uint32_t channels, uint32_t lanes) {
        if (lanes != 64u && lanes != 128u) {
            throw std::runtime_error("packed kernels are built for 64 or 128 lanes");
        }
        if (channels == 0 || lanes % channels != 0u) {
            throw std::runtime_error(
                "packed kernels need the channel count to divide the lane count");
        }
        const uint32_t nodesPerGroup = lanes / channels;
        const uint32_t groups = 1u + (nodeCount - 1u) / nodesPerGroup;
        return grid2d(groups, 1u);
    }
    VkPipeline packedConvPipeline(uint32_t lanes) const {
        return lanes == 128u ? splineLutPacked128Pipeline_ : splineLutPackedPipeline_;
    }
    VkPipeline packedEpiloguePipeline(uint32_t lanes) const {
        return lanes == 128u ? blockEpiloguePacked128Pipeline_ : blockEpiloguePackedPipeline_;
    }

    void runSplineLut(const float* nodeIn, const float* nodePos, uint32_t nodeCount,
                      float width, float height, uint32_t radius, float* out,
                      uint32_t packedLanes = 0) {
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        const auto engineStart = std::chrono::steady_clock::now();
        if (!configured_) throw std::runtime_error("runSplineLut before configure");
        if (!lutUploaded_) throw std::runtime_error("runSplineLut before uploadOffsetLut");
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runSplineLut is not wired for device-local mode; use runBlock1");
        }
        if (radius != lutRadius_) {
            throw std::runtime_error("radius disagrees with the uploaded offset table");
        }
        if (nodeCount == 0 || nodeCount > maxNodes_) {
            throw std::runtime_error("runSplineLut nodeCount is out of range");
        }
        if (!graphBuilt_ || graphNodeCount_ != nodeCount) {
            throw std::runtime_error("runSplineLut without a matching graph");
        }

        std::memcpy(nodeIn_.mapped, nodeIn,
                    static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float));
        std::memcpy(nodePos_.mapped, nodePos,
                    static_cast<size_t>(nodeCount) * 3 * sizeof(float));
        flush(nodeIn_);
        flush(nodePos_);

        const uint32_t usableX =
            std::min(properties_.limits.maxComputeWorkGroupCount[0], 65535u);
        const uint32_t groupsY = 1u + (nodeCount - 1u) / usableX;
        const uint32_t groupsX = 1u + (nodeCount - 1u) / groupsY;

        uint32_t wbits, hbits;
        std::memcpy(&wbits, &width, sizeof(wbits));
        std::memcpy(&hbits, &height, sizeof(hbits));
        SplineLutPush push{nodeCount, inChannels_, outChannels_, radius, maxNeighbors_,
                           edgeStride_, wbits, hbits, groupsX};

        const auto dispatchStart = std::chrono::steady_clock::now();
        if (packedLanes != 0u) {
            const Grid2D g = packedGrid(nodeCount, outChannels_, packedLanes);
            SplineLutPackedPush ppush{nodeCount, inChannels_, outChannels_, radius,
                                      maxNeighbors_, edgeStride_, wbits, hbits, g.perRow,
                                      packedLanes / outChannels_};
            splineTiming_.gpuCommandNs =
                dispatch(packedConvPipeline(packedLanes), splineLutPackedPipelineLayout_,
                         splineLutSet_, &ppush, sizeof(ppush), g.x, g.y);
        } else {
            splineTiming_.gpuCommandNs =
                dispatch(splineLutPipeline_, splineLutPipelineLayout_, splineLutSet_, &push,
                         sizeof(push), groupsX, groupsY);
        }
        splineTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());

        const auto readbackStart = std::chrono::steady_clock::now();
        invalidate(nodeOut_);
        std::memcpy(out, nodeOut_.mapped,
                    static_cast<size_t>(nodeCount) * outChannels_ * sizeof(float));
        splineTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        splineTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /**
     * One submit: build the graph, then run layer-1 SplineConv through the fused offset
     * table, then read back. Numerically this must equal buildGraph + runSplineLut exactly
     * -- same kernels, same buffers, same push constants -- so the instrumentation test
     * asserts bit equality, not a tolerance. What changes is only the number of
     * submit/wait round trips: two become one.
     *
     * Per-stage GPU timings are still filled in (graphTiming_/splineTiming_ from the
     * in-buffer timestamps) so this path can feed a cost profile directly; fusedTiming_
     * carries the total and the host wall time.
     */
    void runGraphSplineLutFused(const int32_t* posInt, const float* nodeIn,
                                const float* nodePos, uint32_t nodeCount,
                                uint32_t radiusInt, uint32_t deltaTus, float width,
                                float height, uint32_t radius, float* out) {
        fusedTiming_ = StageTiming{};
        graphTiming_ = StageTiming{};
        splineTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!weightsUploaded_) {
            throw std::runtime_error("runGraphSplineLutFused before uploadWeights");
        }
        if (!lutUploaded_) {
            throw std::runtime_error("runGraphSplineLutFused before uploadOffsetLut");
        }
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runGraphSplineLutFused is not wired for device-local mode");
        }
        if (radius != lutRadius_) {
            throw std::runtime_error("radius disagrees with the uploaded offset table");
        }
        prepareGraphInputs(posInt, nodeCount, radiusInt, "runGraphSplineLutFused");
        std::memcpy(nodeIn_.mapped, nodeIn,
                    static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float));
        std::memcpy(nodePos_.mapped, nodePos,
                    static_cast<size_t>(nodeCount) * 3 * sizeof(float));
        flush(nodeIn_);
        flush(nodePos_);
        fusedTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        const uint32_t usableX =
            std::min(properties_.limits.maxComputeWorkGroupCount[0], 65535u);
        const uint32_t groupsY = 1u + (nodeCount - 1u) / usableX;
        const uint32_t groupsX = 1u + (nodeCount - 1u) / groupsY;
        uint32_t wbits, hbits;
        std::memcpy(&wbits, &width, sizeof(wbits));
        std::memcpy(&hbits, &height, sizeof(hbits));

        const GraphPush graphPush{nodeCount, queueDepth_, height_,       width_,
                                  radiusInt, deltaTus,    maxNeighbors_, 0u,
                                  edgeStride_};
        const SplineLutPush splinePush{nodeCount,  inChannels_, outChannels_,
                                       radius,     maxNeighbors_, edgeStride_,
                                       wbits,      hbits,       groupsX};

        const auto dispatchStart = std::chrono::steady_clock::now();
        int64_t gpuTotal = -1, gpuGraph = -1, gpuSpline = -1;
        dispatchFused(graphPush, 1u + (nodeCount - 1u) / 64u, splinePush, groupsX, groupsY,
                      &gpuTotal, &gpuGraph, &gpuSpline);
        fusedTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());
        fusedTiming_.gpuCommandNs = gpuTotal;
        graphTiming_.gpuCommandNs = gpuGraph;
        splineTiming_.gpuCommandNs = gpuSpline;
        graphBuilt_ = true;
        graphNodeCount_ = nodeCount;

        const auto readbackStart = std::chrono::steady_clock::now();
        invalidate(nodeOut_);
        std::memcpy(out, nodeOut_.mapped,
                    static_cast<size_t>(nodeCount) * outChannels_ * sizeof(float));
        fusedTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        fusedTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /**
     * Sizes the pooling buffers. Separate from configure() because pooling runs on a
     * different channel count than the spline block it follows (80 in at pool1 against the
     * block's 16 out) and because its capacities are quadratic in the CLUSTER count, not in
     * the node count -- a bound that has to be stated rather than inferred.
     *
     * @param maxClusters upper bound on distinct occupied voxels in one window
     * @param voxelCapacity 1 + sum_d floor(1/size_d)*stride_d, NOT prod(num_voxels): the
     *   pooled t reaches exactly 1.0 while end is 0.9999999, so raw ids overshoot prod
     * @param maxPoolEdges upper bound on deduplicated output edges
     */
    void configurePool(uint32_t maxNodes, uint32_t maxClusters, uint32_t maxChannels,
                       uint32_t voxelCapacity, uint32_t maxPoolEdges) {
        if (!configured_) throw std::runtime_error("configurePool before configure");
        if (maxNodes == 0 || maxClusters == 0 || maxChannels == 0 || voxelCapacity == 0 ||
            maxPoolEdges == 0) {
            throw std::runtime_error("all pooling dimensions must be positive");
        }
        if (maxNodes > maxNodes_) {
            throw std::runtime_error("configurePool maxNodes exceeds configure's maxNodes");
        }
        // The bitmap is the one quadratic term: clusterCount^2 bits. 377 KiB at pool1's
        // 1753 clusters, and it is why this method takes maxClusters as an explicit bound
        // instead of deriving one from maxNodes.
        const uint32_t wordsPerRow = (maxClusters + 31u) / 32u;
        const uint64_t bitmapWords = static_cast<uint64_t>(maxClusters) * wordsPerRow;
        if (bitmapWords > (1ull << 28)) {
            throw std::runtime_error("pooling bitmap exceeds 1 GiB; maxClusters is too large");
        }

        requireVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(configurePool)");
        poolConfigured_ = false;
        destroyPoolImageState(poolImage_);
        for (MappedBuffer* b : poolBuffers()) destroyBuffer(*b);
        maxClusters_ = maxClusters;
        maxPoolNodes_ = maxNodes;
        maxChannels_ = maxChannels;
        voxelCapacity_ = voxelCapacity;
        maxPoolEdges_ = maxPoolEdges;
        bitmapWords_ = static_cast<uint32_t>(bitmapWords);

        try {
            poolInput_ = createBuffer(checkedBytes({sizeof(float), maxNodes, maxChannels}));
            nodeBatch_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            clusterRaw_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            occupancy_ = createBuffer(checkedBytes({sizeof(uint32_t), voxelCapacity}));
            voxelNewId_ = createBuffer(checkedBytes({sizeof(uint32_t), voxelCapacity}));
            inv_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            clusterCounts_ = createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            clusterBase_ = createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            clusterFill_ = createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            members_ = createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            poolMaxNodes_=0; poolMaxEpoch_=0;
            poolSuffixMembers_=createBuffer(checkedBytes({sizeof(uint32_t), maxNodes}));
            poolSuffixCounts_=createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            poolMaxCache_=createBuffer(checkedBytes({sizeof(float), voxelCapacity, maxChannels}));
            poolMaxEpochs_=createBuffer(checkedBytes({sizeof(uint32_t), voxelCapacity}));
            std::memset(poolMaxEpochs_.mapped,0,static_cast<size_t>(poolMaxEpochs_.size)); flush(poolMaxEpochs_);
            bitmap_ = createBuffer(checkedBytes({sizeof(uint32_t), bitmapWords_}));
            rowCount_ = createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            rowBase_ = createBuffer(checkedBytes({sizeof(uint32_t), maxClusters}));
            poolX_ = createBuffer(checkedBytes({sizeof(float), maxClusters, maxChannels}));
            poolPos_ = createBuffer(checkedBytes({sizeof(float), maxClusters, 3}));
            poolEdges_ = createBuffer(checkedBytes({sizeof(uint32_t), 2, maxPoolEdges}));
            poolAttr_ = createBuffer(checkedBytes({sizeof(float), maxPoolEdges, 3}));
            scanTotal_ = createBuffer(checkedBytes({sizeof(uint32_t), 4}));
            errorFlag_ = createBuffer(checkedBytes({sizeof(uint32_t), 4}));
            writePoolDescriptors();
            poolConfigured_ = true;
        } catch (...) {
            for (MappedBuffer* b : poolBuffers()) destroyBuffer(*b);
            throw;
        }
    }

    void configurePoolImage(uint32_t eventChannels, uint32_t imageChannels,
                            int32_t featureHeight, int32_t featureWidth,
                            int32_t modelHeight, int32_t modelWidth) {
        if (!poolConfigured_ || nodeIn_.deviceLocal)
            throw std::runtime_error("configurePoolImage needs a host-visible configured pool");
        const dagr_image_gpu::Geometry geometry{featureHeight, featureWidth, modelHeight, modelWidth};
        const uint64_t channels = static_cast<uint64_t>(eventChannels) + imageChannels;
        if (eventChannels == 0 || imageChannels == 0 || channels > maxChannels_ ||
            channels * maxPoolNodes_ > std::numeric_limits<uint32_t>::max() - 63ull ||
            dagr_image_gpu::prepareTaps(geometry, nullptr, 0, 0, nullptr, 0) != dagr_image_gpu::PrepareStatus::ok)
            throw std::runtime_error("invalid pool image geometry or channel capacity");
        const uint64_t features = static_cast<uint64_t>(featureHeight) * featureWidth * imageChannels;
        if (features > static_cast<uint64_t>(std::numeric_limits<jsize>::max()))
            throw std::runtime_error("pool image feature shape exceeds Java array limits");
        if (poolImage_.ready && poolImage_.eventChannels == eventChannels &&
            poolImage_.imageChannels == imageChannels &&
            poolImage_.geometry.featureHeight == featureHeight && poolImage_.geometry.featureWidth == featureWidth &&
            poolImage_.geometry.modelHeight == modelHeight && poolImage_.geometry.modelWidth == modelWidth) return;
        // No work is in flight between JNI calls. Preserve the prior image configuration
        // if allocation fails; configurePool itself explicitly invalidates this state.
        if (shaderRteFloat32_) ensurePoolImagePipeline();
        PoolImageState next{};
        try {
            next.events = createBuffer(checkedBytes({maxPoolNodes_, eventChannels, sizeof(float)}));
            next.feature = createBuffer(checkedBytes({features, sizeof(float)}));
            next.taps = createBuffer(checkedBytes({maxPoolNodes_, sizeof(dagr_image_gpu::TapRecord)}));
            if (shaderRteFloat32_) {
                VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
                VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
                poolInfo.maxSets = 1; poolInfo.poolSizeCount = 1; poolInfo.pPoolSizes = &size;
                requireVk(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &next.pool), "create pool image descriptors");
                VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                allocate.descriptorPool = next.pool; allocate.descriptorSetCount = 1;
                allocate.pSetLayouts = &poolImageSetLayout_;
                requireVk(vkAllocateDescriptorSets(device_, &allocate, &next.set), "allocate pool image descriptors");
                const std::array<VkDescriptorBufferInfo, 4> infos{{
                    {next.events.buffer, 0, VK_WHOLE_SIZE}, {next.feature.buffer, 0, VK_WHOLE_SIZE},
                    {next.taps.buffer, 0, VK_WHOLE_SIZE}, {poolInput_.buffer, 0, VK_WHOLE_SIZE}}};
                std::array<VkWriteDescriptorSet, 4> writes{};
                for (uint32_t i = 0; i < writes.size(); ++i) {
                    writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                    writes[i].dstSet = next.set; writes[i].dstBinding = i;
                    writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo = &infos[i];
                }
                updateDescriptors(static_cast<uint32_t>(writes.size()), writes.data());
                next.boundEvents = next.events.buffer;
            }
            next.eventChannels = eventChannels; next.imageChannels = imageChannels;
            next.geometry = geometry; next.ready = true;
        } catch (...) {
            destroyPoolImageState(next);
            throw;
        }
        destroyPoolImageState(poolImage_);
        poolImage_ = std::move(next);
    }

    uint32_t poolImageEventChannels() const {
        if (!poolImage_.ready) throw std::runtime_error("runPoolWithImage before configurePoolImage");
        return poolImage_.eventChannels;
    }
    uint64_t poolImageFeatureElements() const {
        (void)poolImageEventChannels();
        return static_cast<uint64_t>(poolImage_.geometry.featureHeight) *
               poolImage_.geometry.featureWidth * poolImage_.imageChannels;
    }
    uint32_t poolImageChannels() const { return poolImageEventChannels() + poolImage_.imageChannels; }
    void resetPoolImageStats() {
        poolImageTapsNs_ = 0; poolImageUploadBytes_ = 0; poolImageGpuUsed_ = 0;
        poolImageFallbackMask_ = 0; poolImageCpuSampleNs_ = 0;
    }
    void copyPoolImageStats(int64_t* out) const {
        out[0] = poolImageTapsNs_; out[1] = poolImageUploadBytes_;
        out[2] = poolImageGpuUsed_; out[3] = poolImageFallbackMask_; out[4] = poolImageCpuSampleNs_;
    }

    /**
     * One pooling layer: grid_cluster -> consecutive renumber -> edge remap/dedup ->
     * scatter_max -> pooled positions -> pooled Cartesian attributes.
     *
     * Ten dispatches in one command buffer, sized from configured capacities. Empty padded
     * cluster rows do no reduction or emission; the three scan totals are read and checked
     * after one fence. The optional image sampler precedes these unchanged pool kernels.
     *
     * @param edges the destination-keyed CSR from the graph shader (-1 in unused slots), or
     *   equally a compact (2, E) list with edgeStride == E -- the layouts coincide
     * @return the cluster count; summary receives {clusters, edges, errorFlag}
     */
    uint32_t runPool(const float* nodeX, const float* nodePos, const int32_t* nodeBatchIn,
                     const int32_t* edges, uint32_t nodeCount, uint32_t slotCount,
                     uint32_t edgeStride, uint32_t channels, const float* voxelSize4,
                     const uint32_t* stride4, uint32_t capacity, float whInvX, float whInvY,
                     float maxValue, bool aggrMean, int32_t* outInv, uint32_t* outCounts,
                     float* outX, float* outPos, int32_t* outEdges, float* outAttr,
                     uint32_t* summary, const PoolInputArrays* inputArrays = nullptr,
                     const PoolImageInput* imageInput = nullptr,
                     const PoolOutputArrays* outputArrays = nullptr) {
        const uint32_t previousPoolMaxNodes=poolMaxNodes_;
        poolMaxNodes_=0; // Failed calls, fallbacks and non-image writers cannot commit a cache.
        const uint32_t previousPoolImageNodes = poolImage_.prefixNodes;
        poolImage_.prefixNodes = 0; // Any failure or non-image writer invalidates reuse.
        poolTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        DetailedPoolProfile* const detail = detailedPoolProfiling_ && imageInput ? &detailedPoolProfile_ : nullptr;
        const int64_t prepareCpuStart = detail ? threadCpuNanosForPoolProfile() : -1;
        if (!poolConfigured_) throw std::runtime_error("runPool before configurePool");
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runPool is not wired for device-local mode");
        }
        if (nodeCount == 0 || nodeCount > maxNodes_ || nodeCount > maxPoolNodes_) {
            throw std::runtime_error("runPool nodeCount is out of range");
        }
        if (channels == 0 || channels > maxChannels_) {
            throw std::runtime_error("runPool channels exceeds configurePool's maxChannels");
        }
        if (static_cast<uint64_t>(nodeCount) * channels >
            static_cast<uint64_t>(poolInput_.size / sizeof(float))) {
            throw std::runtime_error("runPool input exceeds configurePool's buffer capacity");
        }
        if (capacity == 0 || capacity > voxelCapacity_) {
            throw std::runtime_error("runPool voxel capacity exceeds the configured table");
        }
        // edges == nullptr means "pool the graph already resident in edges_", which is how
        // the assembled network runs: the graph shader wrote it, and copying it out to the
        // host and back would cost more than the pooling itself. A caller-supplied compact
        // (2, E) list is the other mode, used to feed a bundle's own official edges.
        const bool useResidentGraph = inputArrays ? inputArrays->edges == nullptr : edges == nullptr;
        if (useResidentGraph) {
            if (!graphBuilt_ || graphNodeCount_ != nodeCount) {
                throw std::runtime_error("runPool without edges needs a matching graph");
            }
            edgeStride = edgeStride_;
            slotCount = nodeCount * maxNeighbors_;   // this window's slots only
        }
        if (slotCount == 0 || slotCount > edgeStride) {
            throw std::runtime_error("runPool slotCount must be positive and <= edgeStride");
        }
        if (static_cast<uint64_t>(edgeStride) * 2ull >
            static_cast<uint64_t>(edges_.size / sizeof(int32_t))) {
            throw std::runtime_error("runPool edge buffer is larger than the graph buffer");
        }
        if (!std::isfinite(maxValue) || maxValue <= 0.0f || !std::isfinite(whInvX) ||
            whInvX <= 0.0f || !std::isfinite(whInvY) || whInvY <= 0.0f) {
            throw std::runtime_error("runPool received a non-positive scale");
        }

        Grid2D sampleGrid{};
        PoolImagePush samplePush{};
        bool sampleOnGpu = false;
        const MappedBuffer* imageEvents = &poolImage_.events;
        bool checkedEventContents = false;
        if (imageInput != nullptr) {
            if (inputArrays == nullptr || channels != poolImageChannels())
                throw std::runtime_error("pool image channels or JNI input mode disagree");
            sampleGrid = grid2d(nodeCount * channels, 64u);
            if (static_cast<uint64_t>(sampleGrid.x) * sampleGrid.y * 64ull > std::numeric_limits<uint32_t>::max())
                throw std::runtime_error("pool image padded dispatch exceeds uint32 indexing");
            samplePush = PoolImagePush{nodeCount, poolImage_.eventChannels, poolImage_.imageChannels,
                static_cast<uint32_t>(poolImage_.geometry.featureHeight * poolImage_.geometry.featureWidth), sampleGrid.perRow};
            {
            OptionalPoolPhase copyEvent(detail, 9);
            if (imageInput->residentBlock1) {
                const float* resident = residentBlockOutput(nodeCount);
                if (poolImage_.eventChannels != blockOutChannels_)
                    throw std::runtime_error("resident block channel mismatch");
                // No owner can mutate this buffer while the engine mutex is held.
                // memcpy below preserves its checked bits; borrowing keeps it read-only.
                checkedEventContents = validatedPoolHandoff_ && residentBlockFiniteWitness_;
                if (residentPoolEvents_) {
                    // Producer fence/invalidate and token checks already completed. This
                    // slot's nodeOut stays alive and read-only through the synchronous pool.
                    imageEvents = &nodeOut_;
                    ++followThroughUsage_[3];
                } else {
                    std::memcpy(poolImage_.events.mapped, resident,
                        static_cast<size_t>(nodeCount) * poolImage_.eventChannels * sizeof(float));
                }
                residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0; // Single-use producer/consumer handoff.
            } else {
                copyFloatRegion(inputArrays->env, inputArrays->nodeX,
                                static_cast<uint64_t>(nodeCount) * poolImage_.eventChannels, poolImage_.events);
                residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
            }
            }
            {
            OptionalPoolPhase copyFeature(detail, 10);
            if(imageInput->ownedFeature)std::copy_n(imageInput->ownedFeature,poolImageFeatureElements(),static_cast<float*>(poolImage_.feature.mapped));
            else copyFloatRegion(inputArrays->env, imageInput->feature, poolImageFeatureElements(), poolImage_.feature);
            }
            {
            OptionalPoolPhase copyPositionsBatch(detail, 11);
            if(imageInput->ownedFeature) {
                if(imageInput->ownedGeometrySaved>nodeCount)throw std::runtime_error("owned geometry span");
                std::fill(static_cast<int32_t*>(nodeBatch_.mapped)+imageInput->ownedGeometrySaved,static_cast<int32_t*>(nodeBatch_.mapped)+nodeCount,0);
            } else {
                copyFloatRegion(inputArrays->env, inputArrays->nodePos, 3ull * nodeCount, nodePos_);
                copyIntRegion(inputArrays->env, inputArrays->nodeBatch, nodeCount, nodeBatch_);
            }
            }
            if (!useResidentGraph) {
                OptionalPoolPhase copyEdges(detail, 12);
                // This upload may use a compact layout rather than the installed CSR.
                // A failed copy/validation must not leave that old graph marked usable.
                prefixCachedNodes_ = 0;
        graphBuilt_ = false;
                graphNodeCount_ = 0;
                copyIntRegion(inputArrays->env, inputArrays->edges, 2ull * edgeStride, edges_);
            }
            sampleOnGpu = preparePoolImage(nodeCount, slotCount, edgeStride, useResidentGraph,
                                           imageInput->residentBlock1, *imageEvents, checkedEventContents, previousPoolImageNodes,imageInput->ownedPrefix,imageInput->ownedFeature!=nullptr);
            samplePush.baseNode = static_cast<uint32_t>(poolImagePrefixStats_[0]);
            sampleGrid = grid2d(std::max(1u, (nodeCount - samplePush.baseNode) * channels), 64u);
            samplePush.groupsPerRow = sampleGrid.perRow;
            if (sampleOnGpu) {
                OptionalPoolPhase flushInputs(detail, 19);
                bindPoolImageEvents(*imageEvents);
                // Borrowed nodeOut has no new host writes; retain the original producer
                // shader-write -> shader-read/host-read barrier and completed fence.
                if (imageEvents == &poolImage_.events) flush(poolImage_.events);
                flush(poolImage_.feature); flush(poolImage_.taps);
            }
        } else if (inputArrays != nullptr) {
            // All JNI lengths and engine capacities were validated before these writes.
            // GetArrayRegion is an exact primitive copy: no arithmetic, no critical view,
            // and no array access is held over the GPU submit/fence wait.
            copyFloatRegion(inputArrays->env, inputArrays->nodeX,
                            static_cast<uint64_t>(nodeCount) * channels, poolInput_);
            copyFloatRegion(inputArrays->env, inputArrays->nodePos, 3ull * nodeCount, nodePos_);
            copyIntRegion(inputArrays->env, inputArrays->nodeBatch, nodeCount, nodeBatch_);
            if (!useResidentGraph) {
                copyIntRegion(inputArrays->env, inputArrays->edges, 2ull * edgeStride, edges_);
            }
        } else {
            std::memcpy(poolInput_.mapped, nodeX,
                        static_cast<size_t>(nodeCount) * channels * sizeof(float));
            std::memcpy(nodePos_.mapped, nodePos,
                        static_cast<size_t>(nodeCount) * 3 * sizeof(float));
            std::memcpy(nodeBatch_.mapped, nodeBatchIn,
                        static_cast<size_t>(nodeCount) * sizeof(int32_t));
            if (!useResidentGraph) {
                std::memcpy(edges_.mapped, edges,
                            2 * static_cast<size_t>(edgeStride) * sizeof(int32_t));
            }
        }
        {
        OptionalPoolPhase flushInputs(detail, 19);
        if (!sampleOnGpu) flush(poolInput_);
        flush(nodePos_);
        flush(nodeBatch_);
        if (!useResidentGraph) flush(edges_);
        }
        if (detail && prepareCpuStart >= 0) {
            const int64_t cpuEnd = threadCpuNanosForPoolProfile();
            if (cpuEnd >= prepareCpuStart) {
                detail->values[7] = cpuEnd - prepareCpuStart;
                detail->values[8] = 1;
            }
        }
        poolTiming_.prepareNs = elapsedNanos(engineStart, std::chrono::steady_clock::now());

        // ---- the whole layer in one command buffer ------------------------------------
        //
        // The ten dispatches used to be ten submits because three of them produce counts the
        // host read back to size what followed: the cluster count set the bitmap's row width
        // and every cluster-indexed grid, the edge count sized the emit dispatch. Sizing all
        // of that from the CONFIGURED CAPACITY instead removes both round trips and changes
        // no result: clusters past the live count have zero members, so pool_reduce skips
        // them, their bitmap rows stay clear, pool_row_count writes zero and pool_emit
        // writes nothing. The bitmap's row width is now the capacity's, which shifts where
        // the bits live but not which bits are set, and the edge order is still row-ascending
        // then bit-ascending. configurePool guarantees the capacity is an upper bound.
        const uint32_t clusters = maxClusters_;
        const uint32_t wordsPerRow = (clusters + 31u) / 32u;
        uint32_t sizeBits[4];
        for (int i = 0; i < 4; ++i) std::memcpy(&sizeBits[i], &voxelSize4[i], sizeof(float));
        uint32_t whInvBits[2];
        std::memcpy(&whInvBits[0], &whInvX, sizeof(float));
        std::memcpy(&whInvBits[1], &whInvY, sizeof(float));
        uint32_t invScaleBits;
        const float invScale = 1.0f / (2.0f * maxValue);
        std::memcpy(&invScaleBits, &invScale, sizeof(float));

        const Grid2D nodeGrid = grid2d(nodeCount, 64u);
        const Grid2D clusterGrid = grid2d(clusters, 1u);   // one workgroup per cluster
        const Grid2D rowGrid = grid2d(clusters, 64u);
        const Grid2D slotGrid = grid2d(slotCount, 64u);
        const PoolAssignPush assignPush{nodeCount, capacity, sizeBits[0], sizeBits[1],
                                        sizeBits[2], sizeBits[3], stride4[0], stride4[1],
                                        stride4[2], stride4[3], nodeGrid.perRow};
        const bool maxCacheActive=poolMaxEnabled_ && sampleOnGpu && imageInput &&
            imageInput->residentBlock1 && !aggrMean;
        const std::array<uint32_t,10> maxKey{sizeBits[0],sizeBits[1],sizeBits[2],sizeBits[3],
            stride4[0],stride4[1],stride4[2],stride4[3],capacity,channels};
        uint32_t maxPreserved=0;
        if(maxCacheActive) {
            if(previousPoolMaxNodes>0 && previousPoolMaxNodes==samplePush.baseNode && poolMaxKey_==maxKey)
                maxPreserved=previousPoolMaxNodes;
            else {
                if(poolMaxEpoch_==std::numeric_limits<uint32_t>::max()) {
                    // The previous synchronous fence has completed before this host clear.
                    std::memset(poolMaxEpochs_.mapped,0,static_cast<size_t>(poolMaxEpochs_.size));
                    flush(poolMaxEpochs_); poolMaxEpoch_=0;
                }
                ++poolMaxEpoch_;
            }
        }
        if(imageInput) poolMaxStats_={int64_t(maxCacheActive),int64_t(maxPreserved),
            int64_t(nodeCount-maxPreserved),int64_t(maxCacheActive?poolMaxEpoch_:0),int64_t(channels)};
        const PoolNodePush nodePush{nodeCount, nodeGrid.perRow, clusters, maxCacheActive?maxPreserved:nodeCount};
        const PoolReducePush reducePush{clusters,           channels, whInvBits[0],
                                        whInvBits[1],       clusterGrid.perRow,
                                        aggrMean ? 1u : 0u, maxCacheActive?poolMaxEpoch_:0u, maxChannels_};
        const PoolEdgeFlagPush flagPush{slotCount, nodeCount, edgeStride, wordsPerRow,
                                        slotGrid.perRow};
        const PoolRowCountPush rowPush{clusters, wordsPerRow, rowGrid.perRow};
        const PoolEmitPush emitPush{clusters, wordsPerRow, maxPoolEdges_, invScaleBits,
                                    rowGrid.perRow};

        const auto dispatchStart = std::chrono::steady_clock::now();
        beginRecording();
        if (sampleOnGpu) {
            recordDispatch(poolImagePipeline_, poolImagePipelineLayout_, poolImage_.set,
                           &samplePush, sizeof(samplePush), sampleGrid.x, sampleGrid.y);
        }
        // Zeroed on the GPU rather than by the host: the bitmap alone is several megabytes
        // at capacity, and a fill inside this buffer costs no round trip.
        recordZeroFill(occupancy_, capacity);
        recordZeroFill(clusterCounts_, clusters);
        recordZeroFill(clusterFill_, clusters);
        if(maxCacheActive) recordZeroFill(poolSuffixCounts_,clusters);
        recordZeroFill(bitmap_, bitmapWords_);
        recordZeroFill(errorFlag_, 4);
        recordTransferBarrier();
        // K1 assign -> raw voxel id per node, occupancy bits
        recordDispatch(poolAssignPipeline_, poolAssignPipelineLayout_, poolAssignSet_,
                       &assignPush, sizeof(assignPush), nodeGrid.x, nodeGrid.y);
        // K2 scan over occupancy -> dense cluster ids; total to slot 0
        recordScan(scanVoxelSet_, capacity, 0u);
        // K3 inv + per-cluster counts
        recordDispatch(poolInvPipeline_, poolInvPipelineLayout_, poolInvSet_, &nodePush,
                       sizeof(nodePush), nodeGrid.x, nodeGrid.y);
        // K2 scan over counts -> member-list bases; total to slot 1, checked against n
        recordScan(scanCountsSet_, clusters, 1u);
        // K4 members
        recordDispatch(poolMembersPipeline_, poolMembersPipelineLayout_, poolMembersSet_,
                       &nodePush, sizeof(nodePush), nodeGrid.x, nodeGrid.y);
        // K5 reduce
        recordDispatch(poolReducePipeline_, poolReducePipelineLayout_, poolReduceSet_,
                       &reducePush, sizeof(reducePush), clusterGrid.x, clusterGrid.y);
        // K6 edge flags
        recordDispatch(poolEdgeFlagPipeline_, poolEdgeFlagPipelineLayout_, poolEdgeFlagSet_,
                       &flagPush, sizeof(flagPush), slotGrid.x, slotGrid.y);
        // K7 row counts + K2 scan -> output bases; edge total to slot 2
        recordDispatch(poolRowCountPipeline_, poolRowCountPipelineLayout_, poolRowCountSet_,
                       &rowPush, sizeof(rowPush), rowGrid.x, rowGrid.y);
        recordScan(scanRowsSet_, clusters, 2u);
        // K8 emit
        recordDispatch(poolEmitPipeline_, poolEmitPipelineLayout_, poolEmitSet_, &emitPush,
                       sizeof(emitPush), rowGrid.x, rowGrid.y);
        const int64_t gpuNs = endRecordingAndSubmit();

        if (imageInput != nullptr) poolImageGpuUsed_ = sampleOnGpu ? 1 : 0;

        // Everything the host used to read mid-layer is now read once, after the fence.
        throwOnPoolError();
        invalidate(scanTotal_);
        const uint32_t* totals = static_cast<const uint32_t*>(scanTotal_.mapped);
        const uint32_t clusterCount = totals[0];
        const uint32_t memberTotal = totals[1];
        const uint32_t edgeCount = totals[2];
        if (clusterCount == 0 || clusterCount > maxClusters_) {
            throw std::runtime_error("pooling produced " + std::to_string(clusterCount) +
                                     " clusters, past the configured maximum");
        }
        if (memberTotal != nodeCount) {
            throw std::runtime_error("pooling lost nodes: cluster counts do not sum to n");
        }
        if (edgeCount > maxPoolEdges_) {
            throw std::runtime_error("pooling produced " + std::to_string(edgeCount) +
                                     " edges, past the configured maximum");
        }
        poolTiming_.gpuCommandNs = gpuNs;
        poolTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());

        const auto readbackStart = std::chrono::steady_clock::now();
        if (imageInput != nullptr || outputArrays != nullptr) {
            // Finish every fallible invalidation before writing any caller-owned output
            // in the new path, including its optional sampled-input diagnostic.
            if (outInv != nullptr || (outputArrays && outputArrays->inv)) invalidate(inv_);
            if (outCounts != nullptr || (outputArrays && outputArrays->counts)) invalidate(clusterCounts_);
            invalidate(poolX_); invalidate(poolPos_); invalidate(poolEdges_); invalidate(poolAttr_);
            if (imageInput != nullptr && imageInput->sampledOutput != nullptr) invalidate(poolInput_);
        }
        if (outputArrays != nullptr) {
            JNIEnv* env = outputArrays->env;
            // The packed layout is validated before the first Java output write.
            const auto edgeRegions = dagr_pool_output::packedEdgeRegions(edgeCount, maxPoolEdges_);
            if (outputArrays->inv) writeIntRegion(env, outputArrays->inv, 0, 0, nodeCount, inv_);
            if (outputArrays->counts) writeIntRegion(env, outputArrays->counts, 0, 0, clusterCount, clusterCounts_);
            writeFloatRegion(env, outputArrays->x, static_cast<uint64_t>(clusterCount) * channels, poolX_);
            writeFloatRegion(env, outputArrays->pos, 3ull * clusterCount, poolPos_);
            for (const auto& region : edgeRegions)
                writeIntRegion(env, outputArrays->edges, region.sourceOffset, region.targetOffset, region.count, poolEdges_);
            writeFloatRegion(env, outputArrays->attr, 3ull * edgeCount, poolAttr_);
        } else {
            if (outInv != nullptr) {
                if (imageInput == nullptr) invalidate(inv_);
                std::memcpy(outInv, inv_.mapped, static_cast<size_t>(nodeCount) * sizeof(int32_t));
            }
            if (outCounts != nullptr) {
                if (imageInput == nullptr) invalidate(clusterCounts_);
                std::memcpy(outCounts, clusterCounts_.mapped,
                            static_cast<size_t>(clusterCount) * sizeof(uint32_t));
            }
            if (imageInput == nullptr) invalidate(poolX_);
            std::memcpy(outX, poolX_.mapped,
                        static_cast<size_t>(clusterCount) * channels * sizeof(float));
            if (imageInput == nullptr) invalidate(poolPos_);
            std::memcpy(outPos, poolPos_.mapped,
                        static_cast<size_t>(clusterCount) * 3 * sizeof(float));
            if (imageInput == nullptr) invalidate(poolEdges_);
            const auto* packed = static_cast<const int32_t*>(poolEdges_.mapped);
            std::memcpy(outEdges, packed, static_cast<size_t>(edgeCount) * sizeof(int32_t));
            std::memcpy(outEdges + edgeCount, packed + maxPoolEdges_,
                        static_cast<size_t>(edgeCount) * sizeof(int32_t));
            if (imageInput == nullptr) invalidate(poolAttr_);
            std::memcpy(outAttr, poolAttr_.mapped,
                        static_cast<size_t>(edgeCount) * 3 * sizeof(float));
        }
        summary[0] = clusterCount;
        summary[1] = edgeCount;
        summary[2] = static_cast<const uint32_t*>(errorFlag_.mapped)[0];
        if (imageInput != nullptr && imageInput->sampledOutput != nullptr)
            std::memcpy(imageInput->sampledOutput, poolInput_.mapped,
                        static_cast<size_t>(nodeCount) * channels * sizeof(float));
        if (poolImagePrefixEnabled_ && imageInput != nullptr && imageInput->residentBlock1) {
            const auto* ev = static_cast<const float*>(imageEvents->mapped);
            const auto* pos = static_cast<const float*>(nodePos_.mapped);
            const auto* feature = static_cast<const float*>(poolImage_.feature.mapped);
            const size_t begin=verifiedPrefixWork_?size_t(poolImagePrefixStats_[0]):0;
            poolImage_.prefixEvents.resize(size_t(nodeCount)*poolImage_.eventChannels);
            poolImage_.prefixPositions.resize(size_t(nodeCount)*3);
            std::copy(ev+begin*poolImage_.eventChannels,ev+size_t(nodeCount)*poolImage_.eventChannels,
                poolImage_.prefixEvents.data()+begin*poolImage_.eventChannels);
            std::copy(pos+begin*3,pos+size_t(nodeCount)*3,poolImage_.prefixPositions.data()+begin*3);
            if(!begin)poolImage_.prefixFeature.assign(feature, feature + poolImageFeatureElements());
            poolImage_.prefixNodes = nodeCount; // Commit only after all outputs succeeded.
        }
        if(maxCacheActive) {
            poolMaxNodes_=nodeCount; poolMaxKey_=maxKey;
        }
        poolTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        poolTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
        if (detail) {
            auto& v = detail->values;
            v[5] = poolTiming_.engineWallNs;
            v[6] = poolTiming_.prepareNs;
            v[17] = poolImageTapsNs_;
            v[20] = poolImageCpuSampleNs_;
            v[21] = v[6];
            for (size_t i = 9; i <= 20; ++i) v[21] -= v[i];
            v[22] = poolTiming_.dispatchWallNs;
            v[23] = poolTiming_.readbackNs;
            v[24] = v[5] - v[6] - v[22] - v[23];
        }
        return clusterCount;
    }

    /**
     * Installs everything block 1 needs beyond the first convolution: the second conv's
     * fused offset table and root weight, the skip Linear, and the three BatchNorms.
     *
     * The second conv shares the first's graph and its 81 integer offsets, so it takes the
     * same static table -- 81 x 16 x 16 = 81 KiB. What it does not share is the input: the
     * skip branch reads the BLOCK's original input, so both tensors have to stay resident
     * while the block runs, which is why this allocates its own intermediates rather than
     * ping-ponging through nodeIn_.
     *
     * BN rows are running_mean, running_var, gamma, beta -- eval-mode statistics. Both
     * convolutions are bias=False; the betas are the block's only additive terms.
     */
    void uploadBlock1Params(const float* lutConv2, const float* rootConv2,
                            const float* skipWeight, const float* bn1, const float* bn2,
                            const float* bnSkip, uint32_t radius, uint32_t midChannels,
                            uint32_t outChannels, float eps) {
        if (!configured_) throw std::runtime_error("uploadBlock1Params before configure");
        if (midChannels == 0 || outChannels == 0) {
            throw std::runtime_error("block channel counts must be positive");
        }
        if (radius != lutRadius_ || !lutUploaded_) {
            throw std::runtime_error(
                "uploadBlock1Params needs conv1's table installed at the same radius");
        }
        if (midChannels != outChannels_) {
            throw std::runtime_error(
                "uploadBlock1Params: midChannels must equal configure()'s outChannels");
        }
        if (outChannels > outChannels_) {
            throw std::runtime_error(
                "uploadBlock1Params: outChannels exceeds nodeOut_/readback_ from configure()");
        }
        if (!std::isfinite(eps) || eps <= 0.0f) {
            throw std::runtime_error("bn_eps must be finite and positive");
        }
        const uint32_t side = 2u * radius + 1u;
        requireVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(uploadBlock1Params)");
        prefixCachedNodes_ = 0;
        onlineRowState_.valid = false;
        blockReady_ = false;
        for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
        midChannels_ = midChannels;
        blockOutChannels_ = outChannels;
        bnEps_ = eps;
        try {
            const bool dl = deviceLocalMode();
            nodeA_ = createBuffer(checkedBytes({sizeof(float), maxNodes_, midChannels}), dl);
            nodeB_ = createBuffer(checkedBytes({sizeof(float), maxNodes_, outChannels}), dl);
            offsetLut2_ = createBuffer(
                checkedBytes({sizeof(float), side, side, midChannels, outChannels}), dl);
            splineWeight2_ = createBuffer(4);          // placeholder: this path uses the table
            rootWeight2_ =
                createBuffer(checkedBytes({sizeof(float), outChannels, midChannels}), dl);
            rootWeight2T_ =
                createBuffer(checkedBytes({sizeof(float), midChannels, outChannels}), dl);
            skipWeight_ =
                createBuffer(checkedBytes({sizeof(float), outChannels, inChannels_}), dl);
            skipWeightT_ =
                createBuffer(checkedBytes({sizeof(float), inChannels_, outChannels}), dl);
            bn1_ = createBuffer(checkedBytes({sizeof(float), 4, midChannels}), dl);
            bn2_ = createBuffer(checkedBytes({sizeof(float), 4, outChannels}), dl);
            bnSkip_ = createBuffer(checkedBytes({sizeof(float), 4, outChannels}), dl);

            writeBuffer(offsetLut2_, lutConv2, offsetLut2_.size);
            writeBuffer(rootWeight2_, rootConv2, rootWeight2_.size);
            writeBuffer(rootWeight2T_, transposed(rootConv2, outChannels, midChannels).data(),
                        rootWeight2T_.size);
            writeBuffer(skipWeight_, skipWeight, skipWeight_.size);
            writeBuffer(skipWeightT_, transposed(skipWeight, outChannels, inChannels_).data(),
                        skipWeightT_.size);
            writeBuffer(bn1_, bn1, bn1_.size);
            writeBuffer(bn2_, bn2, bn2_.size);
            writeBuffer(bnSkip_, bnSkip, bnSkip_.size);
            writeBlockDescriptors(false);
            layerOnline_ = false;
            blockReady_ = true;
        } catch (...) {
            for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
            throw;
        }
    }

    /**
     * The deep-layer counterpart of uploadBlock1Params: the second conv's ONLINE spline
     * weights instead of a fused table. Layers 2-5 run on pooled graphs (<= 1,753 nodes,
     * <= 8,922 edges) whose integer offsets are data-dependent, and they are 12% of the
     * network's spline work, so the four-tap online kernel is the right tool -- a per-window
     * table would be an optimisation of something that is not the bottleneck.
     *
     * Everything else is the residual Layer exactly as in block 1: conv -> BN1 -> ReLU ->
     * conv -> BN2, plus Linear(original input) -> BN_skip, summed, ReLU.
     */
    void uploadLayerParams(const float* splineW2, const float* rootConv2,
                           const float* skipWeight, const float* bn1, const float* bn2,
                           const float* bnSkip, uint32_t midChannels, uint32_t outChannels,
                           float eps) {
        if (!configured_) throw std::runtime_error("uploadLayerParams before configure");
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("uploadLayerParams is not wired for device-local mode");
        }
        if (midChannels == 0 || outChannels == 0) {
            throw std::runtime_error("layer channel counts must be positive");
        }
        if (midChannels != outChannels_) {
            throw std::runtime_error(
                "uploadLayerParams: midChannels must equal configure()'s outChannels, which "
                "is the first conv's output width");
        }
        if (outChannels > outChannels_) {
            throw std::runtime_error(
                "uploadLayerParams: outChannels exceeds nodeOut_'s width from configure()");
        }
        if (!std::isfinite(eps) || eps <= 0.0f) {
            throw std::runtime_error("bn_eps must be finite and positive");
        }
        requireVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(uploadLayerParams)");
        prefixCachedNodes_ = 0;
        onlineRowState_.valid = false;
        blockReady_ = false;
        for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
        midChannels_ = midChannels;
        blockOutChannels_ = outChannels;
        bnEps_ = eps;
        try {
            nodeA_ = createBuffer(checkedBytes({sizeof(float), maxNodes_, midChannels}));
            nodeB_ = createBuffer(checkedBytes({sizeof(float), maxNodes_, outChannels}));
            offsetLut2_ = createBuffer(4);             // placeholder: this path is online
            splineWeight2_ = createBuffer(checkedBytes(
                {sizeof(float), kernelSize_, kernelSize_, midChannels, outChannels}));
            rootWeight2_ =
                createBuffer(checkedBytes({sizeof(float), outChannels, midChannels}));
            rootWeight2T_ = createBuffer(4);           // fused path is not used with online conv2
            skipWeight_ =
                createBuffer(checkedBytes({sizeof(float), outChannels, inChannels_}));
            skipWeightT_ = createBuffer(4);
            bn1_ = createBuffer(checkedBytes({sizeof(float), 4, midChannels}));
            bn2_ = createBuffer(checkedBytes({sizeof(float), 4, outChannels}));
            bnSkip_ = createBuffer(checkedBytes({sizeof(float), 4, outChannels}));
            std::memcpy(splineWeight2_.mapped, splineW2,
                        static_cast<size_t>(splineWeight2_.size));
            std::memcpy(rootWeight2_.mapped, rootConv2,
                        static_cast<size_t>(rootWeight2_.size));
            std::memcpy(skipWeight_.mapped, skipWeight,
                        static_cast<size_t>(skipWeight_.size));
            std::memcpy(bn1_.mapped, bn1, static_cast<size_t>(bn1_.size));
            std::memcpy(bn2_.mapped, bn2, static_cast<size_t>(bn2_.size));
            std::memcpy(bnSkip_.mapped, bnSkip, static_cast<size_t>(bnSkip_.size));
            for (MappedBuffer* b : blockBuffers()) flush(*b);
            writeBlockDescriptors(true);
            layerOnline_ = true;
            blockReady_ = true;
        } catch (...) {
            for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
            throw;
        }
    }

    /**
     * One residual Layer on an already-pooled graph, in one submit: conv1 (online), BN+ReLU,
     * conv2 (online), skip epilogue. The graph arrives as a compact (2, E) list -- pooling
     * emits exactly that -- and is converted to the destination-keyed CSR on the host, which
     * at <= 8,922 edges costs nothing worth removing yet.
     */
    void runLayer(const int32_t* edgeIndex, uint32_t edgeCount, const float* nodeIn,
                  const float* nodePos, uint32_t nodeCount, float maxValue, float* out) {
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        blockTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!blockReady_ || !layerOnline_) {
            throw std::runtime_error("runLayer before uploadLayerParams");
        }
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runLayer is not wired for device-local mode");
        }
        if (!weightsUploaded_) throw std::runtime_error("runLayer before uploadWeights");
        if (!std::isfinite(maxValue) || maxValue <= 0.0f) {
            throw std::runtime_error("maxValue must be finite and positive");
        }
        auto nextRows=prepareOnlineRows(edgeIndex,edgeCount,nodeIn,nodePos,nodeCount,maxValue);
        uploadGraph(edgeIndex, edgeCount, nodeCount);
        std::memcpy(nodeIn_.mapped, nodeIn,
                    static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float));
        std::memcpy(nodePos_.mapped, nodePos,
                    static_cast<size_t>(nodeCount) * 3 * sizeof(float));
        flush(nodeIn_);
        flush(nodePos_);
        blockTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        uint32_t bits, epsBits;
        std::memcpy(&bits, &maxValue, sizeof(bits));
        std::memcpy(&epsBits, &bnEps_, sizeof(epsBits));
        const Grid2D convGrid = splineGrid(nodeCount);
        const Grid2D elemGrid = grid2d(nodeCount * midChannels_, 64u);
        const Grid2D nodeGrid = grid2d(nodeCount, 64u);
        const SplinePush conv1Push{nodeCount,     inChannels_, outChannels_, kernelSize_,
                                   maxNeighbors_, edgeStride_, bits};
        const BnReluPush bnPush{nodeCount, midChannels_, epsBits, elemGrid.perRow};
        const SplinePush conv2Push{nodeCount,     midChannels_, blockOutChannels_, kernelSize_,
                                   maxNeighbors_, edgeStride_,  bits};
        const BlockEpiloguePush epiloguePush{nodeCount, blockOutChannels_, inChannels_,
                                             epsBits, nodeGrid.perRow};
        const auto dispatchStart = std::chrono::steady_clock::now();
        try {
        dispatchOnlineLayer(conv1Push, convGrid, bnPush, elemGrid, conv2Push, epiloguePush,
                            nodeGrid, /*withEpilogue=*/true);
        } catch(...) { onlineRowDispatch_=false; throw; }
        onlineRowDispatch_=false;
        blockTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());

        const auto readbackStart = std::chrono::steady_clock::now();
        invalidate(nodeOut_);
        std::memcpy(out, nodeOut_.mapped,
                    static_cast<size_t>(nodeCount) * blockOutChannels_ * sizeof(float));
        blockTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        if(onlineRowsEnabled_) { nextRows.valid=true; onlineRowState_=std::move(nextRows); }
        blockTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /**
     * ConvBlock = conv (online) -> BN -> ReLU, the unit the detection head is built from
     * (stem, cls_conv, reg_conv). Output comes from nodeA_, i.e. after the activation.
     * Needs uploadLayerParams to have provided bn1_ and nodeA_; the conv2/skip parameters
     * it also carries are simply not dispatched.
     */
    void runConvBlock(const int32_t* edgeIndex, uint32_t edgeCount, const float* nodeIn,
                      const float* nodePos, uint32_t nodeCount, float maxValue, float* out) {
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        blockTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!blockReady_ || !layerOnline_) {
            throw std::runtime_error("runConvBlock before uploadLayerParams");
        }
        if (nodeIn_.deviceLocal) {
            throw std::runtime_error("runConvBlock is not wired for device-local mode");
        }
        if (!weightsUploaded_) throw std::runtime_error("runConvBlock before uploadWeights");
        if (!std::isfinite(maxValue) || maxValue <= 0.0f) {
            throw std::runtime_error("maxValue must be finite and positive");
        }
        uploadGraph(edgeIndex, edgeCount, nodeCount);
        std::memcpy(nodeIn_.mapped, nodeIn,
                    static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float));
        std::memcpy(nodePos_.mapped, nodePos,
                    static_cast<size_t>(nodeCount) * 3 * sizeof(float));
        flush(nodeIn_);
        flush(nodePos_);
        blockTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        uint32_t bits, epsBits;
        std::memcpy(&bits, &maxValue, sizeof(bits));
        std::memcpy(&epsBits, &bnEps_, sizeof(epsBits));
        const Grid2D convGrid = splineGrid(nodeCount);
        const Grid2D elemGrid = grid2d(nodeCount * midChannels_, 64u);
        const Grid2D nodeGrid = grid2d(nodeCount, 64u);
        const SplinePush conv1Push{nodeCount,     inChannels_, outChannels_, kernelSize_,
                                   maxNeighbors_, edgeStride_, bits};
        const BnReluPush bnPush{nodeCount, midChannels_, epsBits, elemGrid.perRow};
        const SplinePush unused{};
        const BlockEpiloguePush unusedEpilogue{};
        const auto dispatchStart = std::chrono::steady_clock::now();
        dispatchOnlineLayer(conv1Push, convGrid, bnPush, elemGrid, unused, unusedEpilogue,
                            nodeGrid, /*withEpilogue=*/false);
        blockTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());

        const auto readbackStart = std::chrono::steady_clock::now();
        invalidate(nodeA_);
        std::memcpy(out, nodeA_.mapped,
                    static_cast<size_t>(nodeCount) * midChannels_ * sizeof(float));
        blockTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        blockTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /** Six preconfigured head slots, one command buffer; no shader or bias arithmetic changes. */
    void runHeadBatch(const int32_t* slotIds, const int32_t* edgeIndex, uint32_t edgeCount,
                      const float* nodeIn, const float* nodePos, uint32_t nodeCount,
                      float maxValue, const std::array<float*, 6>& outputs) {
        headTiming_ = StageTiming{};
        const auto engineStart = std::chrono::steady_clock::now();
        if (!residentDescriptors_) throw std::runtime_error("runHeadBatch requires resident descriptors");
        if (nodeCount == 0 || !std::isfinite(maxValue) || maxValue <= 0.0f)
            throw std::runtime_error("runHeadBatch requires positive nodeCount and finite positive maxValue");
        for (size_t i = 0; i < 6; ++i) {
            if (slotIds[i] < 0 || (slotIds[i] != currentSlot_ && slots_.find(slotIds[i]) == slots_.end()))
                throw std::runtime_error("runHeadBatch slot does not exist");
            for (size_t j = 0; j < i; ++j) if (slotIds[i] == slotIds[j])
                throw std::runtime_error("runHeadBatch needs six distinct slots");
        }
        for (uint64_t i = 0; i < 64ull * nodeCount; ++i) if (!std::isfinite(nodeIn[i]))
            throw std::runtime_error("runHeadBatch input features must be finite");
        for (uint64_t i = 0; i < 3ull * nodeCount; ++i) if (!std::isfinite(nodePos[i]))
            throw std::runtime_error("runHeadBatch input positions must be finite");
        std::vector<uint32_t> degree(nodeCount, 0u);
        uint32_t maxDegree = 0;
        for (uint32_t e = 0; e < edgeCount; ++e) {
            const int32_t src = edgeIndex[e], dst = edgeIndex[edgeCount + e];
            if (src < 0 || dst < 0 || static_cast<uint32_t>(src) >= nodeCount ||
                static_cast<uint32_t>(dst) >= nodeCount)
                throw std::runtime_error("runHeadBatch graph endpoint is outside nodeCount");
            maxDegree = std::max(maxDegree, ++degree[static_cast<uint32_t>(dst)]);
        }
        struct HeadStage {
            // Borrowed value copies: selectSlot swaps owning members, so references to
            // those members would silently refer to another slot before recording finishes.
            MappedBuffer input, output;
            VkDescriptorSet spline = VK_NULL_HANDLE, bn = VK_NULL_HANDLE;
            SplinePush splinePush{};
            BnReluPush bnPush{};
            Grid2D splineGrid{}, bnGrid{};
        };
        std::array<HeadStage, 6> stages{};
        constexpr std::array<uint32_t, 6> widths{64u, 64u, 64u, 2u, 4u, 1u};
        uint32_t maxValueBits;
        std::memcpy(&maxValueBits, &maxValue, sizeof(maxValueBits));
        const VkDeviceSize inputBytes = checkedBytes({nodeCount, 64u, sizeof(float)});
        const VkDeviceSize posBytes = checkedBytes({nodeCount, 3u, sizeof(float)});
        // Validate all six slots/grids before any upload or command recording.
        for (size_t i = 0; i < stages.size(); ++i) {
            selectSlot(slotIds[i]);
            if (!configured_ || !weightsUploaded_ || inChannels_ != 64u ||
                outChannels_ != widths[i] || kernelSize_ != 5u)
                throw std::runtime_error("runHeadBatch slot has incompatible weights or channels");
            if (nodeCount > maxNodes_ || maxDegree > maxNeighbors_ ||
                edgeCount > static_cast<uint64_t>(nodeCount) * maxNeighbors_)
                throw std::runtime_error("runHeadBatch graph exceeds slot capacity");
            if (nodeIn_.deviceLocal || nodeIn_.mapped == nullptr || nodePos_.mapped == nullptr ||
                nodeIn_.size < inputBytes || nodePos_.size < posBytes)
                throw std::runtime_error("runHeadBatch needs sufficiently sized host-visible inputs");
            if (i < 3 && (!blockReady_ || !layerOnline_ || midChannels_ != 64u || blockOutChannels_ != 64u))
                throw std::runtime_error("runHeadBatch ConvBlock parameters are not prepared");
            auto& stage = stages[i];
            stage.input = nodeIn_;
            stage.output = i < 3 ? nodeA_ : nodeOut_;
            if (stage.output.deviceLocal || stage.output.mapped == nullptr ||
                stage.output.size < checkedBytes({nodeCount, widths[i], sizeof(float)}))
                throw std::runtime_error("runHeadBatch output buffer is not ready");
            if (i < 3 && (nodeOut_.mapped == nullptr || nodeOut_.size < inputBytes))
                throw std::runtime_error("runHeadBatch convolution temporary is not ready");
            stage.spline = splineSet_; stage.bn = bnReluSet_;
            stage.splinePush = SplinePush{nodeCount, inChannels_, outChannels_, kernelSize_,
                                         maxNeighbors_, edgeStride_, maxValueBits};
            stage.splineGrid = splineGrid(nodeCount);
            if (i < 3) {
                uint32_t epsBits;
                std::memcpy(&epsBits, &bnEps_, sizeof(epsBits));
                stage.bnGrid = grid2d(nodeCount * 64u, 64u);
                stage.bnPush = BnReluPush{nodeCount, 64u, epsBits, stage.bnGrid.perRow};
            }
        }
        // Keep each slot's own CSR layout/stride. The JNI mutex prevents reconfiguration
        // or descriptor-mode changes until the one fence and all output copies complete.
        for (size_t i = 0; i < stages.size(); ++i) {
            selectSlot(slotIds[i]);
            uploadGraph(edgeIndex, edgeCount, nodeCount);
            std::memcpy(nodePos_.mapped, nodePos, static_cast<size_t>(posBytes));
            flush(nodePos_);
            if (i == 0) {
                std::memcpy(nodeIn_.mapped, nodeIn, static_cast<size_t>(inputBytes));
                flush(nodeIn_);
            }
        }
        headTiming_.prepareNs = elapsedNanos(engineStart, std::chrono::steady_clock::now());
        const auto dispatchStart = std::chrono::steady_clock::now();
        beginRecording();
        auto copyTo = [&](size_t source, std::initializer_list<size_t> targets) {
            // The ordinary recordDispatch barrier does not cover transfer reads.
            VkMemoryBarrier toCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            toCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            toCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &toCopy, 0, nullptr, 0, nullptr);
            const VkBufferCopy region{0, 0, inputBytes};
            for (size_t target : targets)
                vkCmdCopyBuffer(commandBuffer_, stages[source].output.buffer,
                                stages[target].input.buffer, 1, &region);
            recordTransferBarrier();
        };
        for (size_t i = 0; i < 3; ++i) {
            const auto& stage = stages[i];
            recordDispatch(splinePipeline_, splinePipelineLayout_, stage.spline,
                           &stage.splinePush, sizeof(stage.splinePush), stage.splineGrid.x, stage.splineGrid.y);
            recordDispatch(bnReluPipeline_, bnReluPipelineLayout_, stage.bn,
                           &stage.bnPush, sizeof(stage.bnPush), stage.bnGrid.x, stage.bnGrid.y);
            if (i == 0) copyTo(0, {1, 2});
            if (i == 1) copyTo(1, {3});
            if (i == 2) copyTo(2, {4, 5});
        }
        for (size_t i = 3; i < stages.size(); ++i) {
            const auto& stage = stages[i];
            recordDispatch(splinePipeline_, splinePipelineLayout_, stage.spline,
                           &stage.splinePush, sizeof(stage.splinePush), stage.splineGrid.x, stage.splineGrid.y);
        }
        headTiming_.gpuCommandNs = endRecordingAndSubmit();
        headTiming_.dispatchWallNs = elapsedNanos(dispatchStart, std::chrono::steady_clock::now());
        const auto readbackStart = std::chrono::steady_clock::now();
        // All fallible invalidations finish before publishing any caller-owned output.
        for (const auto& stage : stages) invalidate(stage.output);
        for (size_t i = 0; i < stages.size(); ++i)
            std::memcpy(outputs[i], stages[i].output.mapped,
                        static_cast<size_t>(nodeCount) * widths[i] * sizeof(float));
        headTiming_.readbackNs = elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        headTiming_.engineWallNs = elapsedNanos(engineStart, std::chrono::steady_clock::now());
    }

    /**
     * All of block 1 in ONE submit: graph, conv1, BN+ReLU, conv2, then the skip epilogue.
     *
     * Five dispatches with a memory barrier between each; the whole block is 87.9% of the
     * network's spline work, so this is the piece whose submission overhead is worth
     * removing. Numerically it must equal the desktop's 17_block_out.
     */
    void runBlock1(const int32_t* posInt, const float* nodeIn, const float* nodePos,
                   uint32_t nodeCount, uint32_t radiusInt, uint32_t deltaTus, float width,
                   float height, uint32_t radius, float* out, uint32_t packedLanes = 0,
                   bool fused = false, JNIEnv* outputEnv = nullptr, jfloatArray outputArray = nullptr,
                   const Block1ImageInput* imageInput = nullptr, int32_t ownedPreserve = -1,bool ownedPrefixFinite=false) {
        ownedGraphPreparedRows_=nodeCount;ownedGraphOverflow_=false;
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        blockTiming_ = StageTiming{};
        if (fused && (packedLanes == 0u || layerOnline_)) {
            throw std::runtime_error("the fused block needs packed lanes and the LUT path");
        }
        if (imageInput != nullptr && (!block1ImageGpuAvailable() || !fused || inChannels_ != 19u ||
                blockOutChannels_ != 16u || width != 320.f || height != 215.f))
            throw std::runtime_error("GPU block1 preparation requires the guarded fixed host-visible block1 path");
        const auto engineStart = std::chrono::steady_clock::now();
        if (!blockReady_) throw std::runtime_error("runBlock1 before uploadBlock1Params");
        if (!weightsUploaded_) throw std::runtime_error("runBlock1 before uploadWeights");
        if (radius != lutRadius_) {
            throw std::runtime_error("radius disagrees with the uploaded offset tables");
        }
        if (outChannels_ != midChannels_) {
            throw std::runtime_error(
                "block 1's first conv must output the second conv's input width");
        }
        uint32_t wkey, hkey;
        std::memcpy(&wkey, &width, sizeof(wkey)); std::memcpy(&hkey, &height, sizeof(hkey));
        const std::array<uint32_t, 5> key{radiusInt, deltaTus, radius, wkey, hkey};
        uint32_t saved = 0;
        if(ownedPreserve>=0) {
            if(uint32_t(ownedPreserve)>nodeCount || (ownedPreserve>0 && !ownedPrefixResident(ownedPreserve)))
                throw std::runtime_error("owned block prefix witness invalid");
            saved=uint32_t(ownedPreserve);
        } else if (prefixEnabled_ && fused && !layerOnline_ && !nodeIn_.deviceLocal && imageInput == nullptr &&
                prefixCachedNodes_ > 0 && prefixCachedNodes_ <= nodeCount && prefixKey_ == key &&
                graphBuilt_ && graphNodeCount_ == prefixCachedNodes_ &&
                std::memcmp(posInt_.mapped, posInt, size_t(prefixCachedNodes_) * 3 * sizeof(int32_t)) == 0 &&
                std::memcmp(nodePos_.mapped, nodePos, size_t(prefixCachedNodes_) * 3 * sizeof(float)) == 0 &&
                std::memcmp(nodeIn_.mapped, nodeIn, size_t(prefixCachedNodes_) * inChannels_ * sizeof(float)) == 0) {
            saved = prefixCachedNodes_;
        }
        const uint32_t requestedSaved = saved;
        saved = prepareGraphInputs(posInt, nodeCount, radiusInt, "runBlock1", saved);
        prefixStats_ = {int64_t(saved), int64_t(nodeCount - saved), int64_t(requestedSaved > saved)};
        const uint32_t dispatchNodes = std::max(1u, nodeCount - saved);
        const size_t inBytes = static_cast<size_t>(nodeCount) * inChannels_ * sizeof(float);
        const size_t posBytes = static_cast<size_t>(nodeCount) * 3 * sizeof(float);
        if (nodeIn_.deviceLocal) {
            // Both inputs into one staging buffer; the command buffer copies them across
            // before the first kernel, and copies the output back after the last.
            auto* stage = static_cast<uint8_t*>(staging_.mapped);
            std::memcpy(stage, nodeIn, inBytes);
            std::memcpy(stage + inBytes, nodePos, posBytes);
            flush(staging_);
        } else {
            // saved is established by exact input, position and graph prefix checks.
            const size_t begin=verifiedPrefixWork_?saved:0;
            if (imageInput == nullptr) std::memcpy(static_cast<float*>(nodeIn_.mapped)+begin*inChannels_,
                nodeIn+begin*inChannels_,inBytes-begin*inChannels_*sizeof(float));
            std::memcpy(static_cast<float*>(nodePos_.mapped)+begin*3,nodePos+begin*3,posBytes-begin*3*sizeof(float));
            if (imageInput == nullptr) flush(nodeIn_);
            flush(nodePos_);
            if (imageInput != nullptr) prepareBlock1Image(*imageInput, nodeCount);
        }
        blockTiming_.prepareNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());

        uint32_t wbits, hbits, epsBits;
        std::memcpy(&wbits, &width, sizeof(wbits));
        std::memcpy(&hbits, &height, sizeof(hbits));
        std::memcpy(&epsBits, &bnEps_, sizeof(epsBits));
        const Grid2D nodeGrid = grid2d(nodeCount, 64u);
        const Grid2D convGrid = splineGrid(nodeCount);
        const Grid2D elemGrid = grid2d(nodeCount * midChannels_, 64u);

        const GraphPush graphPush{nodeCount, queueDepth_, height_,       width_,
                                  radiusInt, deltaTus,    maxNeighbors_, 0u,
                                  edgeStride_, saved};
        const SplineLutPush conv1Push{nodeCount,     inChannels_, outChannels_, radius,
                                      maxNeighbors_, edgeStride_, wbits,        hbits,
                                      convGrid.perRow};
        const BnReluPush bnPush{nodeCount, midChannels_, epsBits, elemGrid.perRow};
        const SplineLutPush conv2Push{nodeCount,     midChannels_, blockOutChannels_, radius,
                                      maxNeighbors_, edgeStride_,  wbits,             hbits,
                                      convGrid.perRow};
        const BlockEpiloguePush epiloguePush{nodeCount, blockOutChannels_, inChannels_,
                                             epsBits, nodeGrid.perRow};

        const auto dispatchStart = std::chrono::steady_clock::now();
        dispatchBlock1(graphPush, 1u + (dispatchNodes - 1u) / 64u, conv1Push, convGrid, bnPush,
                       elemGrid, conv2Push, epiloguePush, nodeGrid, packedLanes, fused, imageInput != nullptr);
        blockTiming_.dispatchWallNs =
            elapsedNanos(dispatchStart, std::chrono::steady_clock::now());
        graphBuilt_ = true;
        graphNodeCount_ = nodeCount;

        const auto readbackStart = std::chrono::steady_clock::now();
        const size_t outBytes = static_cast<size_t>(nodeCount) * blockOutChannels_ * sizeof(float);
        if (nodeOut_.deviceLocal) {
            invalidate(readback_);
        } else {
            invalidate(nodeOut_);
        }
        const auto* mappedOutput = static_cast<const float*>(nodeOut_.deviceLocal ? readback_.mapped : nodeOut_.mapped);
        if (outputEnv != nullptr) {
            // The fence and invalidate above make this mapped range CPU-readable.
            // Copy its active prefix directly into Java; no JNI output view/copy-in.
            outputEnv->SetFloatArrayRegion(outputArray, 0, static_cast<jsize>(outBytes / sizeof(float)), mappedOutput);
            if (outputEnv->ExceptionCheck()) throw std::runtime_error("block1 output region transfer failed");
        } else if (out != nullptr) std::memcpy(out, mappedOutput, outBytes);
        else {
            // Preserve the first failing finite check before pooling can observe this
            // result, without allocating/pinning/copying an N*16 Java intermediate.
            // Private full-network witness certifies the unchanged output prefix.
            // Queue eviction drops saved to zero, so all recomputed rows are checked.
            const size_t checkedBegin=ownedPrefixFinite && ownedPreserve>=0?size_t(saved)*blockOutChannels_:0;
            if (vectorizedBlockValidation_) {
                if (!dagrAllFiniteVectorized(mappedOutput+checkedBegin, outBytes / sizeof(float)-checkedBegin))
                    throw std::runtime_error("non-finite resident block1 output");
            } else {
                for (size_t i=checkedBegin; i<outBytes/sizeof(float); ++i)
                    if (!std::isfinite(mappedOutput[i])) throw std::runtime_error("non-finite resident block1 output");
            }
            residentBlockFiniteWitness_ = true; // Full active tensor checked above, after fence/invalidate.
            residentBlockNodes_ = nodeCount;
        }
        blockTiming_.readbackNs =
            elapsedNanos(readbackStart, std::chrono::steady_clock::now());
        blockTiming_.engineWallNs =
            elapsedNanos(engineStart, std::chrono::steady_clock::now());
        prefixCachedNodes_ = nodeCount; prefixKey_ = key;

    }

#include "ResidentGeometry.cpp.inc"
#include "ResidentFeatures.cpp.inc"
#include "ResidentNetwork.cpp.inc"

    bool ownedGraphQueue_=false;
    uint32_t ownedGraphPreparedRows_=0;
    bool ownedGraphOverflow_=false;
    void setOwnedGraphQueue(bool enabled){ownedGraphQueue_=enabled;}
    bool ownedPrefixResident(uint32_t n)const {
        return n>0 && prefixCachedNodes_==n && graphBuilt_ && graphNodeCount_==n &&
            !layerOnline_ && !nodeIn_.deviceLocal && !edges_.deviceLocal;
    }
    uint32_t prepareOwnedGraphAppend(const int32_t* input,uint32_t n,uint32_t from) {
        for(uint32_t i=from;i<n;++i)if(input[3*i]<0 || input[3*i]>=int32_t(width_) ||
            input[3*i+1]<0 || input[3*i+1]>=int32_t(height_))throw std::runtime_error("invalid owned graph coordinate");
        prefixCachedNodes_=0;graphBuilt_=false;graphNodeCount_=0;
        auto* queue=static_cast<int32_t*>(eventQueue_.mapped);
        auto* counts=static_cast<uint32_t*>(queueCounts_.mapped);
        auto* indices=static_cast<int32_t*>(indices_.mapped);
        auto* times=static_cast<int32_t*>(timestamps_.mapped);
        auto* pos=static_cast<int32_t*>(posInt_.mapped);
        const size_t plane=size_t(width_)*height_;bool overflow=false;
        for(uint32_t i=from;i<n;++i) {
            indices[i]=int32_t(i);times[i]=input[3*i+2];std::copy_n(input+3*i,3,pos+3*i);
            const size_t pixel=size_t(input[3*i+1])*width_+input[3*i];const uint32_t count=counts[pixel];
            overflow|=count==queueDepth_;
            for(uint32_t q=std::min(count,queueDepth_-1);q>0;--q)queue[size_t(q)*plane+pixel]=queue[size_t(q-1)*plane+pixel];
            queue[pixel]=int32_t(i);counts[pixel]=std::min(count+1,queueDepth_);
        }
        // Eviction from a bounded pixel queue can alter OLD destination neighbors.
        // Recompute all block rows until reverse-dependency scheduling is connected.
        const uint32_t saved=overflow?0:from;
        auto* edges=static_cast<int32_t*>(edges_.mapped);
        std::fill(edges+size_t(saved)*maxNeighbors_,edges+size_t(n)*maxNeighbors_,-1);
        std::fill(edges+edgeStride_+size_t(saved)*maxNeighbors_,edges+edgeStride_+size_t(n)*maxNeighbors_,-1);
        flush(edges_);flush(eventQueue_);flush(queueCounts_);flush(indices_);flush(timestamps_);flush(posInt_);
        ownedGraphPreparedRows_=n-from;ownedGraphOverflow_=overflow;return saved;
    }

    bool verifiedPrefixWork_ = false;
    void setVerifiedPrefixWork(bool enabled) {verifiedPrefixWork_=enabled;}
    struct NativeTailCapacity : std::runtime_error { using std::runtime_error::runtime_error; };
    struct NativeTailView {
        const float* x; const float* pos; const int32_t* edges;
        uint32_t nodes, channels, edgeCount;
    };
    struct NativeTailBuffers {
        std::vector<float> coordinates, layer, image, transpose, x, pos, attr;
        std::vector<int32_t> edges, batch;
        std::vector<uint32_t> counts;
        std::vector<int32_t> cachedIncoming;
        std::array<uint32_t,3> cachedProfile{};
        bool layerValid=false;
    };
    std::array<NativeTailBuffers,4> nativeTailBuffers_;
    std::array<std::array<std::vector<float>,6>,2> nativeTailHeadBuffers_;
    std::array<std::array<std::vector<float>,3>,2> ownedDenseCache_;
    std::array<std::array<float,7>,2> ownedBiasCache_{};
    std::array<bool,2> ownedDenseValid_{};
    int64_t ownedHeadsPruned_=0;
    void invalidateNativeTailState() {for(auto& b:nativeTailBuffers_)b.layerValid=false;ownedDenseValid_.fill(false);}

    static void validateNativeTailGraph(const NativeTailView& v) {
        if(!v.nodes || !v.channels)throw std::runtime_error("native tail empty graph");
        if(!dagrAllFiniteVectorized(v.x,size_t(v.nodes)*v.channels) ||
           !dagrAllFiniteVectorized(v.pos,size_t(v.nodes)*3))
            throw std::runtime_error("Non-finite event stage output");
        for(size_t i=0;i<size_t(v.edgeCount)*2;++i)
            if(v.edges[i]<0 || uint32_t(v.edges[i])>=v.nodes)
                throw std::runtime_error("Invalid runtime graph endpoint");
    }
    void requireNativeTailCapacity(const NativeTailView& v,uint32_t channels) const {
        if(v.nodes>maxNodes_ || inChannels_!=channels)
            throw NativeTailCapacity("native tail slot shape/capacity needs host configuration");
        std::vector<uint32_t> degrees(v.nodes,0);
        for(uint32_t i=0;i<v.edgeCount;++i) {
            const int32_t dst=v.edges[v.edgeCount+i];
            if(dst<0 || uint32_t(dst)>=v.nodes)throw std::runtime_error("native tail invalid destination");
            if(++degrees[dst]>maxNeighbors_)
                throw NativeTailCapacity("native tail incoming degree needs host configuration");
        }
    }
    // Same warmed slots/weights/shaders as Kotlin orchestration. No degree clipping,
    // approximate dirty mask, or change to temporal/voxel rules. Intermediate arrays
    // remain C++ owned. Capacity growth returns to the ordinary configured path.
    void runNativeTail(const int32_t* ids, NativeTailView graph, bool allowReuse,
            const std::array<const float*,3>& features,const int32_t* poolInts,const float* poolFloats,
            const float* biases,const std::array<float*,6>& dense,int64_t* stats,bool cacheOwnedHeads=false) {
        validateNativeTailGraph(graph);
        std::fill(stats,stats+12,0);
        if(!allowReuse)invalidateNativeTailState();
        std::array<NativeTailView,2> headInputs{};
        std::array<bool,2> sameHeadInputs{};ownedHeadsPruned_=0;
        const float maxValues[4]={.0625f,.1f,.2f,.4f};
        auto timing=[&](uint32_t stage) {int64_t t[5]{};copyTiming(stage,t);stats[0]+=t[3];++stats[1];};
        for(uint32_t j=0;j<4;++j) {
            auto& b=nativeTailBuffers_[j];
            selectSlot(ids[j]);
            requireNativeTailCapacity(graph,graph.channels+2);
            if(!blockReady_ || !layerOnline_ || blockOutChannels_!=64)
                throw NativeTailCapacity("native tail layer weights not configured");
            const std::array<uint32_t,3> profile{uint32_t(ids[j]),uint32_t(layer2Mode_),deepPackedEpilogueLanes_};
            bool same=allowReuse && b.layerValid && b.cachedProfile==profile &&
                b.coordinates.size()==size_t(graph.nodes)*(graph.channels+2) &&
                b.layer.size()==size_t(graph.nodes)*64 && b.cachedIncoming.size()==size_t(graph.edgeCount)*2 &&
                (graph.edgeCount==0 || std::memcmp(b.cachedIncoming.data(),graph.edges,size_t(graph.edgeCount)*8)==0);
            for(uint32_t i=0;same && i<graph.nodes;++i) {
                const float* row=b.coordinates.data()+size_t(i)*(graph.channels+2);
                same=std::memcmp(row,graph.x+size_t(i)*graph.channels,size_t(graph.channels)*4)==0 &&
                    std::memcmp(row+graph.channels,graph.pos+3*i,8)==0;
            }
            if(same) {
                // Pooling consumes this slot's current adjacency and CURRENT timestamps.
                // Only the convolution output is reused; its spline basis depends on XY.
                uploadGraph(graph.edges,graph.edgeCount,graph.nodes);
                ++stats[10];stats[11]+=graph.nodes;
            } else {
                b.layerValid=false;
                b.coordinates.resize(size_t(graph.nodes)*(graph.channels+2));
                for(uint32_t i=0;i<graph.nodes;++i) {
                    float* row=b.coordinates.data()+size_t(i)*(graph.channels+2);
                    std::copy_n(graph.x+size_t(i)*graph.channels,graph.channels,row);
                    row[graph.channels]=graph.pos[3*i];row[graph.channels+1]=graph.pos[3*i+1];
                }
                b.layer.resize(size_t(graph.nodes)*64);
                runLayer(graph.edges,graph.edgeCount,b.coordinates.data(),graph.pos,graph.nodes,maxValues[j],b.layer.data());
                timing(4);
                if(graph.edgeCount)b.cachedIncoming.assign(graph.edges,graph.edges+size_t(graph.edgeCount)*2);
                else b.cachedIncoming.clear();
                b.cachedProfile=profile;b.layerValid=true;
            }
            graph={b.layer.data(),graph.pos,graph.edges,graph.nodes,64,graph.edgeCount};
            validateNativeTailGraph(graph);
            if(j>=2){headInputs[j-2]=graph;sameHeadInputs[j-2]=same;}
            if(j==3)break;
            if(!poolConfigured_ || graph.nodes>maxPoolNodes_ || maxChannels_<128)
                throw NativeTailCapacity("native tail pooling needs host configuration");
            const int heights[3]={27,14,7},widths[3]={40,20,10};
            const dagr_image_gpu::Geometry geometry{heights[j],widths[j],215,320};
            b.image.resize(size_t(graph.nodes)*128);
            dagr_image_gpu::sampleCpuReference(geometry,64,features[j],graph.pos,graph.nodes,
                graph.x,64,b.image.data(),b.transpose);
            b.x.resize(size_t(maxClusters_)*128);b.pos.resize(size_t(maxClusters_)*3);
            b.edges.resize(size_t(maxPoolEdges_)*2);b.attr.resize(size_t(maxPoolEdges_)*3);
            b.counts.resize(maxClusters_);b.batch.assign(graph.nodes,0);
            const int32_t* config=poolInts+j*6;const float* f=poolFloats+j*7;
            uint32_t strides[4];for(int i=0;i<4;++i)strides[i]=uint32_t(config[i]);
            uint32_t summary[3]{};
            runPool(b.image.data(),graph.pos,b.batch.data(),nullptr,graph.nodes,0,0,128,
                f,strides,uint32_t(config[4]),f[4],f[5],f[6],config[5]!=0,nullptr,b.counts.data(),
                b.x.data(),b.pos.data(),b.edges.data(),b.attr.data(),summary);
            timing(3);
            if(summary[2]!=0 || !summary[0] || summary[0]>maxClusters_ || summary[1]>maxPoolEdges_)
                throw std::runtime_error("native tail invalid pool summary");
            uint64_t total=0;for(uint32_t i=0;i<summary[0];++i) {
                if(!b.counts[i])throw std::runtime_error("native tail empty cluster");
                total+=b.counts[i];
            }
            if(total!=graph.nodes || !dagrAllFiniteVectorized(b.attr.data(),size_t(summary[1])*3))
                throw std::runtime_error("native tail invalid pool output");
            graph={b.x.data(),b.pos.data(),b.edges.data(),summary[0],128,summary[1]};
            validateNativeTailGraph(graph);
            stats[2+j]=summary[0];stats[5+j]=summary[1];
        }
        const uint32_t channels[6]={64,64,64,2,4,1};
        for(uint32_t h=0;h<2;++h) {
            const int cellsForHead=h==0?140:35;const uint32_t denseChannels[3]={2,4,1};
            if(cacheOwnedHeads && sameHeadInputs[h] && ownedDenseValid_[h] &&
                std::memcmp(ownedBiasCache_[h].data(),biases+h*7,7*sizeof(float))==0) {
                for(uint32_t k=0;k<3;++k)std::copy(ownedDenseCache_[h][k].begin(),ownedDenseCache_[h][k].end(),dense[h*3+k]);
                stats[8+h]=headInputs[h].nodes;++ownedHeadsPruned_;continue;
            }
            ownedDenseValid_[h]=false;
            const auto& v=headInputs[h];std::array<float*,6> outputs{};
            for(uint32_t k=0;k<6;++k) {
                selectSlot(ids[4+h*6+k]);requireNativeTailCapacity(v,64);
                auto& out=nativeTailHeadBuffers_[h][k];out.resize(size_t(v.nodes)*channels[k]);outputs[k]=out.data();
            }
            runHeadBatch(ids+4+h*6,v.edges,v.edgeCount,v.x,v.pos,v.nodes,maxValues[h+2],outputs);
            timing(5);stats[8+h]=v.nodes;
            uint32_t biasOffset=h*7;
            for(uint32_t k=0;k<6;++k) {
                if(k>=3) {
                    for(uint32_t i=0;i<v.nodes;++i)for(uint32_t c=0;c<channels[k];++c)
                        outputs[k][size_t(i)*channels[k]+c]+=biases[biasOffset+c];
                    biasOffset+=channels[k];
                }
                if(!dagrAllFiniteVectorized(outputs[k],size_t(v.nodes)*channels[k]))
                    throw std::runtime_error("Non-finite event stage output");
            }
            const int width=h==0?14:7,height=h==0?10:5,cells=width*height;
            const float sx=1.f/float(width),sy=1.f/float(height);
            std::vector<int32_t> winners(cells,-1);
            for(uint32_t i=0;i<v.nodes;++i) {
                const float xf=v.pos[3*i]/sx,yf=v.pos[3*i+1]/sy;
                if(!(xf>=0.f && xf<float(width) && yf>=0.f && yf<float(height)))
                    throw std::runtime_error("native tail node outside dense grid");
                winners[int(yf)*width+int(xf)]=i;
            }
            for(uint32_t k=0;k<3;++k) {
                std::fill_n(dense[h*3+k],size_t(cells)*channels[k+3],0.f);
                for(int cell=0;cell<cells;++cell)if(winners[cell]>=0)
                    for(uint32_t c=0;c<channels[k+3];++c)
                        dense[h*3+k][size_t(c)*cells+cell]=outputs[k+3][size_t(winners[cell])*channels[k+3]+c];
            }
            if(cacheOwnedHeads) {
                for(uint32_t k=0;k<3;++k)ownedDenseCache_[h][k].assign(dense[h*3+k],dense[h*3+k]+size_t(cellsForHead)*denseChannels[k]);
                std::copy_n(biases+h*7,7,ownedBiasCache_[h].data());ownedDenseValid_[h]=true;
            }
        }
    }

    NativeTailBuffers ownedPool1_;
    NativeTailView runOwnedPool1(JNIEnv* env,const dagr_spatial::PackedInput& input,
        const float* feature,const int32_t* config,const float* f,uint32_t geometrySaved,uint32_t poolSaved) {
        if(!poolConfigured_ || !poolImage_.ready || poolImage_.eventChannels!=16 || poolImage_.imageChannels!=64)
            throw NativeTailCapacity("owned Pool1 requires warmed image pool slot");
        if(poolImage_.prefixNodes!=poolSaved)poolSaved=0;
        validatedPoolHandoff_=true;residentPoolEvents_=true;vectorizedPoolArithmetic_=true;
        auto& b=ownedPool1_;b.x.resize(size_t(maxClusters_)*80);b.pos.resize(size_t(maxClusters_)*3);
        b.edges.resize(size_t(maxPoolEdges_)*2);b.attr.resize(size_t(maxPoolEdges_)*3);b.counts.resize(maxClusters_);
        uint32_t strides[4];for(int j=0;j<4;++j)strides[j]=config[j];
        const PoolInputArrays arrays{env,nullptr,nullptr,nullptr,nullptr};
        const PoolImageInput image{nullptr,nullptr,true,feature,geometrySaved,int32_t(poolSaved)};
        uint32_t summary[3]{};
        runPool(nullptr,nullptr,nullptr,nullptr,input.nodes,0,0,80,f,strides,config[4],f[4],f[5],f[6],false,
            nullptr,b.counts.data(),b.x.data(),b.pos.data(),b.edges.data(),b.attr.data(),summary,&arrays,&image);
        if(summary[2] || !summary[0] || summary[0]>maxClusters_ || summary[1]>maxPoolEdges_)
            throw std::runtime_error("owned Pool1 invalid output");
        NativeTailView graph{b.x.data(),b.pos.data(),b.edges.data(),summary[0],80,summary[1]};
        validateNativeTailGraph(graph);return graph;
    }

    bool block1ImageGpuAvailable() const { return shaderRteFloat32_ && memoryMode_ == 0; }
    void copyBlock1ImageUsage(int64_t* out) const {
        out[0]=block1ImageCalls_; out[1]=block1ImageNodes_; out[2]=block1ImageUploadBytes_;
        out[3]=block1ImageGpuAvailable()?1:0;
    }
    const MappedBuffer& block1PreparedInput(uint32_t n) {
        if (!graphBuilt_ || graphNodeCount_!=n || inChannels_!=19 || nodeIn_.deviceLocal)
            throw std::runtime_error("block1 prepared input is not currently available");
        invalidate(nodeIn_); return nodeIn_;
    }

    const float* residentBlockOutput(uint32_t expectedNodes) const {
        if (expectedNodes == 0 || residentBlockNodes_ != expectedNodes ||
            !graphBuilt_ || graphNodeCount_ != expectedNodes || nodeOut_.deviceLocal)
            throw std::runtime_error("resident block1 handoff is missing, stale or unsupported");
        return static_cast<const float*>(nodeOut_.mapped);
    }

    void patchResidentBlock1ForTest(uint32_t expectedNodes, uint32_t index, uint32_t bits) {
#ifdef DAGR_ENABLE_TEST_HOOKS
        // A resident token is only published after the synchronous block fence and
        // invalidate. Validate everything before touching the mapped output. The
        // configured (not recycled allocation) capacity permits inactive-tail tests.
        (void)residentBlockOutput(expectedNodes);
        const uint64_t capacity = static_cast<uint64_t>(maxNodes_) * blockOutChannels_;
        if (nodeOut_.mapped == nullptr || index >= capacity ||
            static_cast<uint64_t>(index) >= nodeOut_.size / sizeof(float))
            throw std::runtime_error("resident block poison index exceeds configured capacity");
        invalidate(nodeOut_);
        if (index < static_cast<uint64_t>(expectedNodes) * blockOutChannels_)
            residentBlockFiniteWitness_ = false; // Keep token/error ordering, revoke only checked contents.
        std::memcpy(static_cast<float*>(nodeOut_.mapped) + index, &bits, sizeof(bits));
        flush(nodeOut_);
        // Deliberately preserve the token: the real pool copies and validates this
        // value, then consumes the token with the original failure ordering.
#else
        (void)expectedNodes; (void)index; (void)bits;
        throw std::runtime_error("resident block poisoning requires debug test hooks");
#endif
    }

    /** The block input width the skip Linear must match: configure()'s inChannels. */
    uint32_t blockSkipWidth() const {
        if (!configured_) throw std::runtime_error("blockSkipWidth before configure");
        return inChannels_;
    }

    uint32_t kernelSize() const {
        if (!configured_) throw std::runtime_error("kernelSize before configure");
        return kernelSize_;
    }
    /** Width of runLayer's output (or runConvBlock's, which is midChannels_ == this). */
    uint32_t layerOutChannels() const {
        if (!blockReady_) throw std::runtime_error("layerOutChannels before uploadLayerParams");
        return layerOnline_ ? std::max(blockOutChannels_, midChannels_) : blockOutChannels_;
    }

    /**
     * Fills every node-output buffer with NaN. A kernel that skips an element -- a lane
     * mapping that misses the tail of a non-divisible node count, say -- would otherwise
     * leave the previous run's correct value there and pass a bit-identity check against
     * it. After this, any element a kernel does not write is NaN and fails maxAbsDiff.
     */
    void poisonOutputs() {
        onlineRowState_.valid=false;
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        if (!configured_) throw std::runtime_error("poisonOutputs before configure");
        const uint32_t nan = 0x7FC00000u;
        // readback_ included: in device-local mode the host reads IT, not nodeOut_, so a
        // short or skipped readback copy would otherwise hand back the previous window.
        for (MappedBuffer* b : {&nodeOut_, &nodeA_, &nodeB_, &readback_}) {
            if (b->buffer == VK_NULL_HANDLE) continue;
            if (b->deviceLocal) {
                fillBufferSync(*b, nan);
                continue;
            }
            if (b->mapped == nullptr) continue;
            auto* words = static_cast<uint32_t*>(b->mapped);
            std::fill(words, words + b->size / sizeof(uint32_t), nan);
            flush(*b);
        }
    }

    void setMemoryPreference(int mode) {
        if (mode != 0 && mode != 1) throw std::runtime_error("memory preference must be 0 or 1");
        memoryPreference_ = mode;
    }

    void setMemoryMode(int mode) {
        if (mode != 0 && mode != 2) throw std::runtime_error("memory mode must be 0 or 2");
        memoryMode_ = mode;
    }
    bool deviceLocalMode() const { return memoryMode_ == 2; }

    void setBufferReuse(bool enabled) {
        if (enabled) bufferCache_.reserve(kBufferCacheCount);
        reuseBuffers_ = enabled;
        if (!enabled) clearBufferCache();
    }

    /**
     * Layer slots. Everything configure() / uploadWeights() / uploadOffsetLut() /
     * uploadBlock1Params() / uploadLayerParams() / configurePool() produce -- buffers,
     * dimensions, readiness flags -- belongs to the CURRENT slot. Switching slots swaps that
     * state in and out and re-points the shared descriptor sets at the slot's buffers, so a
     * pipeline can keep every stage's weights and buffers resident instead of rebuilding
     * them each window (each rebuild costs a vkDeviceWaitIdle and 11-16 buffer lifecycles).
     * Slot 0 is the initial slot; an engine that never calls selectSlot behaves as before.
     * Nothing is in flight between calls (every submit waits on its fence), so the
     * descriptor rewrite needs no synchronization.
     */
    void selectSlot(int32_t id) {
        poolPrepareAhead_.clear();
        residentBlockFiniteWitness_ = false; residentBlockNodes_ = 0;
        ++selectSlotCalls_;
        ScopedHostTimer timer{selectSlotNs_};
        if (id < 0) throw std::runtime_error("slot id must be non-negative");
        if (id == currentSlot_) {
            if (residentDescriptors_) activateResidentDescriptors();
            return;
        }
        const int32_t previousSlot = currentSlot_;
        auto previousHandles = sharedDescriptorSets_;
        const auto handles = descriptorHandlePointers();
        for (size_t i = 0; i < handles.size(); ++i) previousHandles[i] = *handles[i];
        LayerState& target = slots_[id];          // default (unconfigured) state when new
        LayerState& previous = slots_[currentSlot_];
        swapState(previous);                      // members -> previous
        swapState(target);                        // target -> members
        currentSlot_ = id;
        if (residentDescriptors_) {
            try {
                activateResidentDescriptors();
            } catch (...) {
                // Activation may allocate a private pool or refresh descriptors. A failed
                // selection must leave both buffer ownership and the active handles on the
                // previous slot, otherwise a caller's retry/configure can corrupt it.
                swapState(target);
                swapState(previous);
                currentSlot_ = previousSlot;
                activateDescriptorHandles(previousHandles);
                throw;
            }
        } else {
            activateDescriptorHandles(sharedDescriptorSets_);
            refreshCurrentDescriptors();
        }
        ++selectSlotSwitches_;
    }
    int32_t currentSlot() const { return currentSlot_; }

    void setResidentDescriptors(bool enabled) {
        if (enabled == residentDescriptors_) return;
        auto previous = sharedDescriptorSets_;
        const auto handles = descriptorHandlePointers();
        for (size_t i = 0; i < handles.size(); ++i) previous[i] = *handles[i];
        try {
            if (enabled) {
                // Shared-mode configure/growth may have replaced any slot's buffers. Each
                // cached set must be refreshed once when this epoch first visits it.
                ++descriptorEpoch_;
                activateResidentDescriptors();
            } else {
                activateDescriptorHandles(sharedDescriptorSets_);
                refreshCurrentDescriptors();
            }
            residentDescriptors_ = enabled;
        } catch (...) {
            // A failed allocation/refresh must leave the previous mode's handles active.
            activateDescriptorHandles(previous);
            throw;
        }
    }

    void resetDescriptorStats() {
        selectSlotCalls_ = 0; selectSlotSwitches_ = 0; selectSlotNs_ = 0;
        descriptorUpdateCalls_ = 0; descriptorWrites_ = 0; descriptorUpdateNs_ = 0;
    }

    void copyDescriptorStats(int64_t* out) const {
        out[0] = static_cast<int64_t>(selectSlotCalls_);
        out[1] = static_cast<int64_t>(selectSlotSwitches_);
        out[2] = selectSlotNs_;
        out[3] = static_cast<int64_t>(descriptorUpdateCalls_);
        out[4] = static_cast<int64_t>(descriptorWrites_);
        out[5] = descriptorUpdateNs_;
        out[6] = static_cast<int64_t>(std::count_if(descriptorSlots_.begin(), descriptorSlots_.end(),
            [](const auto& entry) { return entry.second.pool != VK_NULL_HANDLE; }));
    }

    void failNextDescriptorAllocationForTest() {
#ifndef DAGR_ENABLE_TEST_HOOKS
        throw std::runtime_error("descriptor allocation fault injection requires a debug build");
#else
        failNextDescriptorAllocation_ = true;
#endif
    }

    std::string memoryTypeReport() const {
        // Per-buffer types, not "last chosen": staging/placeholder allocations come after
        // the device-local ones and would otherwise report a host-visible type for mode 2.
        std::string out = "reuse=" + std::to_string(reuseBuffers_) +
                          " allocationHits=" + std::to_string(bufferCacheHits_) +
                          " allocations=" + std::to_string(bufferAllocations_) +
                          " cachedBytes=" + std::to_string(bufferCacheBytes_) +
                          " mode=" + std::to_string(memoryMode_) +
                          " preference=" + std::to_string(memoryPreference_) +
                          " nodeIn=" + std::to_string(nodeIn_.memoryType) +
                          " edges=" + std::to_string(edges_.memoryType) +
                          " nodeOut=" + std::to_string(nodeOut_.memoryType) +
                          " eventQueue=" + std::to_string(eventQueue_.memoryType) +
                          " nodeInDeviceLocal=" + (nodeIn_.deviceLocal ? "1" : "0") + ";";
        for (uint32_t i = 0; i < memoryProperties_.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = memoryProperties_.memoryTypes[i].propertyFlags;
            out += " type" + std::to_string(i) + "(heap" +
                   std::to_string(memoryProperties_.memoryTypes[i].heapIndex) + ")=";
            if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) out += "DL|";
            if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) out += "HV|";
            if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) out += "HC|";
            if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) out += "HCACHED|";
            if (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) out += "LAZY|";
            if (f & VK_MEMORY_PROPERTY_PROTECTED_BIT) out += "PROT|";
            out += "0x" + std::to_string(static_cast<unsigned>(f));
        }
        for (uint32_t i = 0; i < memoryProperties_.memoryHeapCount; ++i) {
            out += " heap" + std::to_string(i) + "=" +
                   std::to_string(memoryProperties_.memoryHeaps[i].size / (1024 * 1024)) + "MB";
            if (memoryProperties_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                out += "(DL)";
        }
        return out;
    }

    uint32_t poolMaxClusters() const { return maxClusters_; }
    uint32_t poolMaxEdges() const { return maxPoolEdges_; }
    bool poolInputRegions() const { return poolInputRegions_; }
    void setPoolInputRegions(bool enabled) { poolInputRegions_ = enabled; }

    // Engine-wide scheduling experiment: slots retain their existing descriptors and
    // arithmetic. Every JNI run is synchronous under g_mutex, so a mode change cannot
    // race an in-flight command buffer. A new engine starts in the legacy mode.
    void setDeepPackedEpilogue(int lanes) {
        if (lanes != 0 && lanes != 64 && lanes != 128)
            throw std::runtime_error("deep packed epilogue lanes must be 0, 64 or 128");
        deepPackedEpilogueLanes_ = static_cast<uint32_t>(lanes);
    }

    void setDetailedPoolProfiling(bool enabled) {
        detailedPoolProfiling_ = enabled;
        detailedPoolProfile_ = DetailedPoolProfile{};
    }
    DetailedPoolProfile* beginDetailedPoolProfile() {
        if (!detailedPoolProfiling_) return nullptr;
        detailedPoolProfile_ = DetailedPoolProfile{};
        return &detailedPoolProfile_;
    }
    void copyDetailedPoolProfile(int64_t* out) const {
        std::copy(detailedPoolProfile_.values.begin(), detailedPoolProfile_.values.end(), out);
    }

    void setDetailedKernelProfiling(bool enabled) {
        // Lazy, separate pool: disabled production retains its original four queries
        // and records no new reset/write/read commands. JNI holds g_mutex and all runs
        // wait for their fence, so toggling/reusing this pool cannot race an old submit.
        if (enabled && kernelQueryPool_ == VK_NULL_HANDLE && timestampValidBits_ > 0 &&
            properties_.limits.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = DetailedKernelProfile::kQueryCount;
            requireVk(vkCreateQueryPool(device_, &info, nullptr, &kernelQueryPool_),
                      "vkCreateQueryPool(DAGr detailed kernels)");
        }
        detailedKernelProfiling_ = enabled;
        detailedKernelProfile_ = DetailedKernelProfile{};
        detailedKernelProfile_.values[1] = enabled ? 1 : 0;
    }
    void beginDetailedKernelCall() {
        if (!detailedKernelProfiling_) return;
        detailedKernelProfile_ = DetailedKernelProfile{};
        auto& v = detailedKernelProfile_.values;
        v[1] = 1; v[2] = 4; // Failed/incomplete until the complete JNI run succeeds.
        v[3] = ++kernelProfileSequence_; v[5] = currentSlot_;
        v[7] = timestampValidBits_;
    }
    void completeDetailedKernelCall(bool success) {
        if (!detailedKernelProfiling_) return;
        auto& v = detailedKernelProfile_.values;
        if (!success) v[2] = 4;
        v[0] = success && v[2] == 1 ? 1 : 0;
    }
    void copyDetailedKernelProfile(int64_t* out) const {
        std::copy(detailedKernelProfile_.values.begin(), detailedKernelProfile_.values.end(), out);
    }
    void setFusedPoolTapPrepare(bool enabled) { fusedPoolTapPrepare_ = enabled; }
    void setBlockOutputFiniteCheckMode(bool enabled) { vectorizedBlockValidation_ = enabled; }
    void setPoolEventFiniteCheckMode(bool enabled) { vectorizedPoolEventValidation_ = enabled; }

    void setFollowThroughCandidates(bool tapCache, uint32_t layer2Mode) {
        if (layer2Mode > 7u) throw std::runtime_error("layer2 mode must be 0 through 7");
        if (layer2Mode != 0u) {
            // Modes 5/6 reuse only the existing first/second fused module.
            const uint32_t first = layer2Mode == 7u ? 8u : layer2Mode >= 5u ? layer2Mode - 1u : (layer2Mode - 1u) * 2u;
            const uint32_t end = layer2Mode == 7u ? 9u : layer2Mode >= 5u ? layer2Mode : layer2Mode * 2u;
            for (uint32_t i = first; i < end; ++i) {
                if (layer2Modules_[i] == VK_NULL_HANDLE) layer2Modules_[i] = makeModule(layer2Spirv_[i]);
                if (layer2Pipelines_[i] == VK_NULL_HANDLE)
                    layer2Pipelines_[i] = makePipeline(layer2Modules_[i], (layer2Mode == 3u || layer2Mode == 5u || layer2Mode == 6u) ? splineLutFusedPipelineLayout_ : splinePipelineLayout_);
            }
        }
        poolTapCacheEnabled_ = tapCache; layer2Mode_ = layer2Mode;
    }
    void copyFollowThroughUsage(jlong* out) const {
        for (size_t i = 0; i < 13; ++i) out[i] = static_cast<jlong>(followThroughUsage_[i]);
    }
    void setResidentPoolEvents(bool enabled) { residentPoolEvents_ = enabled; }
    void setValidatedPoolHandoff(bool enabled) { validatedPoolHandoff_ = enabled; }
    void setPoolPrepareAheadMode(int mode) {
        if (mode<0 || mode>2) throw std::runtime_error("invalid pool preparation schedule");
        poolPrepareAhead_.clear(); poolPrepareAhead_.mode=mode;
    }
    void copyPoolPrepareAheadStats(jlong* out) const {
        for (size_t i=0;i<10;++i) out[i]=poolPrepareAhead_.stats[i];
    }
    bool armPoolPrepareAhead(JNIEnv* env,jfloatArray feature,jfloatArray positions,
                             int n,int channels,int height,int width) {
        auto& a=poolPrepareAhead_; a.clear();
        if (a.mode==0) return true;
        if (n<=0 || n>150000 || channels<=0 || height<=0 || width<=0 ||
            static_cast<int64_t>(channels)*height*width>std::numeric_limits<jsize>::max() ||
            !feature || !positions || env->GetArrayLength(positions)!=3*n ||
            env->GetArrayLength(feature)!=static_cast<int64_t>(channels)*height*width)
            throw std::runtime_error("invalid pool preparation snapshots");
        // Other algorithm candidates retain their original paths.
        if (fusedPoolTapPrepare_ || vectorizedPoolTaps_ || poolTapCacheEnabled_ ||
            vectorizedPoolArithmetic_ || nodeOut_.deviceLocal) return true;
        try {
            a.positions.resize(static_cast<size_t>(n)*3);
            a.feature.resize(static_cast<size_t>(channels)*height*width);
            a.taps.resize(n);
        } catch (const std::bad_alloc&) { ++a.stats[4]; return true; }
        env->GetFloatArrayRegion(positions,0,3*n,a.positions.data());
        if (env->ExceptionCheck()) return false;
        env->GetFloatArrayRegion(feature,0,static_cast<jsize>(a.feature.size()),a.feature.data());
        if (env->ExceptionCheck()) return false;
        a.nodes=n; a.slot=currentSlot_;
        a.geometry=dagr_image_gpu::Geometry{height,width,215,320};
        a.armed=true; ++a.stats[0]; return true;
    }

    void setVectorizedPoolTaps(bool enabled) { vectorizedPoolTaps_ = enabled; }
    void setVectorizedPoolArithmetic(bool enabled) { vectorizedPoolArithmetic_ = enabled; }

    std::vector<int32_t> copyPoolVoxelKeys(uint32_t nodes, uint32_t clusters) {
        if (!poolConfigured_ || nodes==0 || nodes>maxPoolNodes_ || clusters==0 || clusters>maxClusters_)
            throw std::runtime_error("voxel diagnostic outside pool capacity");
        invalidate(scanTotal_);invalidate(clusterRaw_);invalidate(inv_);
        const auto* totals=static_cast<const uint32_t*>(scanTotal_.mapped);
        if(totals[0]!=clusters || totals[1]!=nodes) throw std::runtime_error("voxel diagnostic mismatched pool result");
        const auto* raw=static_cast<const uint32_t*>(clusterRaw_.mapped);
        const auto* inv=static_cast<const uint32_t*>(inv_.mapped);
        std::vector<int32_t> keys(clusters,-1);
        for(uint32_t i=0;i<nodes;++i) {
            if(inv[i]>=clusters || raw[i]>INT32_MAX) throw std::runtime_error("invalid voxel mapping");
            auto& key=keys[inv[i]];
            if(key!=-1 && key!=static_cast<int32_t>(raw[i])) throw std::runtime_error("inconsistent voxel identity");
            key=static_cast<int32_t>(raw[i]);
        }
        for(uint32_t i=0;i<clusters;++i)
            if(keys[i]<0 || (i>0 && keys[i]<=keys[i-1])) throw std::runtime_error("voxel keys not strictly ordered");
        return keys;
    }
    // Per-slot nodeA (post-BN conv1), nodeB (raw conv2) and final nodeOut stay resident.
    // Dependency checks preserve ordered incoming edges and original accumulation order.
    void setPoolMaxIncremental(bool enabled, bool reset) {
        if(reset || enabled!=poolMaxEnabled_) {
            poolMaxNodes_=0;
            for(auto& item:slots_) item.second.poolMaxNodes=0;
        }
        poolMaxEnabled_=enabled; poolMaxStats_.fill(0);
    }
    void copyPoolMaxStats(int64_t* out) const {
        std::copy(poolMaxStats_.begin(),poolMaxStats_.end(),out);
    }
    void setOnlineRowIncremental(bool enabled, bool reset) {
        if (enabled && properties_.apiVersion < VK_API_VERSION_1_1)
            throw std::runtime_error("row dispatch needs Vulkan 1.1");
        if (enabled && !onlineDispatchBase_) {
            onlineDispatchBase_=reinterpret_cast<PFN_vkCmdDispatchBase>(vkGetDeviceProcAddr(device_,"vkCmdDispatchBase"));
            if(!onlineDispatchBase_)throw std::runtime_error("vkCmdDispatchBase unavailable on device");
        }
        if (reset || enabled != onlineRowsEnabled_) {
            onlineRowState_.valid = false;
            for (auto& item : slots_) item.second.onlineRows.valid = false;
        }
        onlineRowsEnabled_ = enabled;
        onlineRowDispatch_ = false;
        onlineRowStats_.fill(0);
    }
    void copyOnlineRowStats(int64_t* out) const {
        std::copy(onlineRowStats_.begin(), onlineRowStats_.end(), out);
    }
    OnlineRowState prepareOnlineRows(const int32_t* edges, uint32_t edgeCount,
            const float* x, const float* pos, uint32_t nodes, float maxValue) {
        onlineRowDispatch_ = false;
        onlineRowStats_.fill(0);
        OnlineRowState next;
        if (!onlineRowsEnabled_) { onlineRowState_.valid = false; return next; }
        if (outChannels_ != 64 || midChannels_ != 64 || blockOutChannels_ != 64 ||
                (layer2Mode_ != 0 && layer2Mode_ != 6) ||
                nodes > properties_.limits.maxComputeWorkGroupCount[0])
            throw std::runtime_error("online row candidate shape/profile not supported");
        next.nodes=nodes; next.channels=inChannels_;
        std::memcpy(&next.maxBits,&maxValue,4);
        next.profile=layer2Mode_;
        next.x.assign(x,x+size_t(nodes)*inChannels_);
        next.pos.assign(pos,pos+size_t(nodes)*3);
        next.incoming.resize(nodes);
        for(uint32_t e=0;e<edgeCount;++e) {
            const int32_t src=edges[e],dst=edges[edgeCount+e];
            if(src<0 || dst<0 || uint32_t(src)>=nodes || uint32_t(dst)>=nodes)
                throw std::runtime_error("online row invalid edge");
            next.incoming[dst].push_back(src);
        }
        const auto& old=onlineRowState_;
        const bool reuse=old.valid && old.channels==inChannels_ &&
            old.maxBits==next.maxBits && old.profile==next.profile;
        onlineDirty1_.assign(nodes,1); onlineDirty2_.assign(nodes,1);
        if(reuse) {
            std::vector<uint8_t> changedX(nodes,1),changedPos(nodes,1),changedEdges(nodes,1);
            for(uint32_t i=0;i<std::min(nodes,old.nodes);++i) {
                changedX[i]=std::memcmp(x+size_t(i)*inChannels_,old.x.data()+size_t(i)*inChannels_,size_t(inChannels_)*4)!=0;
                changedPos[i]=std::memcmp(pos+size_t(i)*3,old.pos.data()+size_t(i)*3,8)!=0;
                changedEdges[i]=next.incoming[i]!=old.incoming[i];
            }
            for(uint32_t i=0;i<nodes;++i) {
                bool dirty=changedX[i] || changedPos[i] || changedEdges[i];
                for(int32_t src:next.incoming[i]) dirty=dirty || changedX[src] || changedPos[src];
                onlineDirty1_[i]=dirty;
            }
            for(uint32_t i=0;i<nodes;++i) {
                // Include the original-input skip path, not only conv1 dependencies.
                bool dirty=onlineDirty1_[i] || changedX[i] || changedPos[i] || changedEdges[i];
                for(int32_t src:next.incoming[i]) dirty=dirty || onlineDirty1_[src] || changedPos[src];
                onlineDirty2_[i]=dirty;
            }
        }
        onlineRowStats_[0]=nodes;
        onlineRowStats_[1]=std::count(onlineDirty1_.begin(),onlineDirty1_.end(),uint8_t(1));
        onlineRowStats_[2]=std::count(onlineDirty2_.begin(),onlineDirty2_.end(),uint8_t(1));
        onlineRowStats_[7]=!reuse;
        onlineRowState_.valid=false; // a failed dispatch cannot leave a valid cache
        onlineRowDispatch_=true;
        return next;
    }
    void setPoolImagePrefix(bool enabled) { poolImagePrefixEnabled_=enabled; poolImagePrefixStats_={0,0}; }
    void copyPoolImagePrefixStats(int64_t* out) const { std::copy(poolImagePrefixStats_.begin(),poolImagePrefixStats_.end(),out); }
    void setBlock1Prefix(bool enabled) {
        prefixEnabled_ = enabled;
        if (!enabled) prefixCachedNodes_ = 0;
    }
    void copyBlock1PrefixStats(int64_t* out) const {
        std::copy(prefixStats_.begin(), prefixStats_.end(), out);
    }

    void setBlock1StaticChannels(bool enabled) {
        // Lazy immutable pipelines; disabled production records the legacy shaders.
        // Create both before committing the engine-wide flag, which never lives in slots.
        if (enabled) {
            if (splineLutFusedStaticConv1Module_ == VK_NULL_HANDLE)
                splineLutFusedStaticConv1Module_ = makeModule(splineLutFusedStaticConv1Spirv_);
            if (splineLutFusedStaticConv1Pipeline_ == VK_NULL_HANDLE)
                splineLutFusedStaticConv1Pipeline_ =
                    makePipeline(splineLutFusedStaticConv1Module_, splineLutFusedPipelineLayout_);
            if (splineLutFusedStaticConv2Module_ == VK_NULL_HANDLE)
                splineLutFusedStaticConv2Module_ = makeModule(splineLutFusedStaticConv2Spirv_);
            if (splineLutFusedStaticConv2Pipeline_ == VK_NULL_HANDLE)
                splineLutFusedStaticConv2Pipeline_ =
                    makePipeline(splineLutFusedStaticConv2Module_, splineLutFusedPipelineLayout_);
        }
        block1StaticChannels_ = enabled;
    }

    // Independent scheduling candidates. JNI serializes setters with synchronous runs;
    // all validation/optional pipeline creation completes before any mode is changed.
    // These flags belong to the engine, not a layer slot; a new engine resets them.
    void setBlock1GpuCandidates(bool fixedSpiral, int conv1Lanes, int conv2Lanes) {
        if ((conv1Lanes != 0 && conv1Lanes != 64) ||
            (conv2Lanes != 0 && conv2Lanes != 64))
            throw std::runtime_error("block1 candidate lanes must be 0 or 64");
        if (fixedSpiral && graphSpiral4Pipeline_ == VK_NULL_HANDLE) {
            if (graphSpiral4Module_ == VK_NULL_HANDLE)
                graphSpiral4Module_ = makeModule(graphSpiral4Spirv_);
            graphSpiral4Pipeline_ = makePipeline(graphSpiral4Module_, graphPipelineLayout_);
        }
        graphFixedSpiral4_ = fixedSpiral;
        block1Conv1Lanes_ = static_cast<uint32_t>(conv1Lanes);
        block1Conv2Lanes_ = static_cast<uint32_t>(conv2Lanes);
    }
    void copyBlock1GpuCandidates(int32_t* out) const {
        out[0] = graphFixedSpiral4_ ? 1 : 0;
        out[1] = static_cast<int32_t>(block1Conv1Lanes_);
        out[2] = static_cast<int32_t>(block1Conv2Lanes_);
    }

    // Complete active graph, including unused -1 slots. Unlike the historical spline
    // debug output this packs the two active rows without the spare capacity between
    // them. No dispatch, timing reset, graph mutation or resident-token consumption.
    uint64_t activeGraphEdgeElements(uint32_t nodeCount) const {
        if (!configured_ || !graphBuilt_ || nodeCount == 0 || nodeCount != graphNodeCount_)
            throw std::runtime_error("copyGraphRaw requires the current complete graph");
        if (edges_.deviceLocal || counts_.deviceLocal)
            throw std::runtime_error("copyGraphRaw requires host-visible graph buffers");
        return 2ull * nodeCount * maxNeighbors_;
    }
    void copyGraphRaw(uint32_t nodeCount, int32_t* edgesOut, uint32_t* countsOut) {
        const size_t rowElements = static_cast<size_t>(activeGraphEdgeElements(nodeCount) / 2u);
        // Finish both potentially failing invalidations before touching either output.
        invalidate(edges_);
        invalidate(counts_);
        const auto* edges = static_cast<const int32_t*>(edges_.mapped);
        std::memcpy(edgesOut, edges, rowElements * sizeof(int32_t));
        std::memcpy(edgesOut + rowElements, edges + edgeStride_, rowElements * sizeof(int32_t));
        std::memcpy(countsOut, counts_.mapped, static_cast<size_t>(nodeCount) * sizeof(uint32_t));
    }

    uint64_t offsetLutElements(uint32_t radius) const {
        if (!configured_) throw std::runtime_error("LUT size requested before configure");
        const uint64_t side = 2ull * radius + 1ull;
        return side * side * inChannels_ * outChannels_;
    }

    const char* deviceName() const { return properties_.deviceName; }

    uint64_t splineWeightElements() const {
        if (!configured_) throw std::runtime_error("weights requested before configure");
        return static_cast<uint64_t>(kernelSize_) * kernelSize_ * inChannels_ * outChannels_;
    }
    uint64_t rootWeightElements() const {
        if (!configured_) throw std::runtime_error("weights requested before configure");
        return static_cast<uint64_t>(outChannels_) * inChannels_;
    }
    uint64_t nodeInputElements(uint32_t nodeCount) const {
        if (!configured_) throw std::runtime_error("input requested before configure");
        return static_cast<uint64_t>(nodeCount) * inChannels_;
    }
    uint64_t nodePositionElements(uint32_t nodeCount) const {
        if (!configured_) throw std::runtime_error("position requested before configure");
        return static_cast<uint64_t>(nodeCount) * 3u;
    }
    uint64_t nodeOutputElements(uint32_t nodeCount) const {
        if (!configured_) throw std::runtime_error("output requested before configure");
        return static_cast<uint64_t>(nodeCount) * outChannels_;
    }
    uint64_t debugEdgeElements() const {
        if (!configured_) throw std::runtime_error("edges requested before configure");
        return static_cast<uint64_t>(edgeStride_) * 2u;
    }

    void copyTiming(uint32_t stage, int64_t* out) const {
        const StageTiming* timing = nullptr;
        if (stage == 0) timing = &graphTiming_;
        if (stage == 1) timing = &splineTiming_;
        if (stage == 2) timing = &fusedTiming_;
        if (stage == 3) timing = &poolTiming_;
        if (stage == 4) timing = &blockTiming_;
        if (stage == 5) timing = &headTiming_;
        if (timing == nullptr) throw std::runtime_error("unknown DAGr timing stage");
        out[0] = timing->engineWallNs;
        out[1] = timing->prepareNs;
        out[2] = timing->dispatchWallNs;
        out[3] = timing->gpuCommandNs;
        out[4] = timing->readbackNs;
    }

private:
    VkPipeline graphPipelineForRadius(uint32_t radius) const {
        return graphFixedSpiral4_ && radius == 4u ? graphSpiral4Pipeline_ : graphPipeline_;
    }

    struct DescriptorState {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        std::array<VkDescriptorSet, kDescriptorSetCount> sets{};
        uint64_t epoch = 0;
    };

    std::array<VkDescriptorSet*, kDescriptorSetCount> descriptorHandlePointers() {
        return {&graphSet_, &splineSet_, &splineLutSet_,
                &poolAssignSet_, &scanVoxelSet_, &scanCountsSet_, &scanRowsSet_, &poolInvSet_,
                &poolMembersSet_, &poolReduceSet_, &poolEdgeFlagSet_, &poolRowCountSet_, &poolEmitSet_,
                &splineLutSet2_, &splineOnlineSet2_, &bnReluSet_, &blockEpilogueSet_,
                &splineFusedSet1_, &splineFusedSet2_, &splineRootTransposedSet_};
    }

    void activateDescriptorHandles(const std::array<VkDescriptorSet, kDescriptorSetCount>& sets) {
        const auto handles = descriptorHandlePointers();
        for (size_t i = 0; i < handles.size(); ++i) *handles[i] = sets[i];
    }

    void refreshCurrentDescriptors() {
        if (configured_) writeDescriptors();
        if (blockReady_) writeBlockDescriptors(layerOnline_);
        if (poolConfigured_) writePoolDescriptors();
    }

    void allocateDescriptorState(DescriptorState& state) {
#ifdef DAGR_ENABLE_TEST_HOOKS
        if (failNextDescriptorAllocation_) {
            failNextDescriptorAllocation_ = false;
            throw std::runtime_error("injected descriptor allocation failure");
        }
#endif
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kDescriptorBindingTotal};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets = kDescriptorSetCount;
        info.poolSizeCount = 1; info.pPoolSizes = &size;
        requireVk(vkCreateDescriptorPool(device_, &info, nullptr, &state.pool),
                  "vkCreateDescriptorPool(resident slot)");
        const std::array<VkDescriptorSetLayout, kDescriptorSetCount> layouts{
            graphSetLayout_, splineSetLayout_, splineLutSetLayout_,
            poolAssignSetLayout_, scanSetLayout_, scanSetLayout_, scanSetLayout_, poolInvSetLayout_,
            poolMembersSetLayout_, poolReduceSetLayout_, poolEdgeFlagSetLayout_, poolRowCountSetLayout_, poolEmitSetLayout_,
            splineLutSetLayout_, splineSetLayout_, bnReluSetLayout_, blockEpilogueSetLayout_,
            splineFusedSetLayout_, splineFusedSetLayout_, splineSetLayout_};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = state.pool; allocate.descriptorSetCount = kDescriptorSetCount;
        allocate.pSetLayouts = layouts.data();
        const VkResult result = vkAllocateDescriptorSets(device_, &allocate, state.sets.data());
        if (result != VK_SUCCESS) {
            vkDestroyDescriptorPool(device_, state.pool, nullptr);
            state.pool = VK_NULL_HANDLE;
            requireVk(result, "vkAllocateDescriptorSets(resident slot)");
        }
    }

    void activateResidentDescriptors() {
        auto& state = descriptorSlots_[currentSlot_];
        if (state.pool == VK_NULL_HANDLE) allocateDescriptorState(state);
        activateDescriptorHandles(state.sets);
        if (state.epoch != descriptorEpoch_) {
            refreshCurrentDescriptors();
            state.epoch = descriptorEpoch_;
        }
    }

    void updateDescriptors(uint32_t count, const VkWriteDescriptorSet* writes) {
        ++descriptorUpdateCalls_;
        descriptorWrites_ += count;
        ScopedHostTimer timer{descriptorUpdateNs_};
        vkUpdateDescriptorSets(device_, count, writes, 0, nullptr);
    }

    /** Per-slot state; see selectSlot(). Mirrors the members one for one. */
    struct LayerState {
        MappedBuffer posInt, indices, timestamps, eventQueue, queueCounts, edges, counts;
        MappedBuffer nodeIn, nodePos, splineWeight, rootWeight, rootWeightT, nodeOut, offsetLut;
        MappedBuffer staging, readback;
        MappedBuffer nodeA, nodeB, offsetLut2, splineWeight2, rootWeight2, rootWeight2T;
        MappedBuffer skipWeight, skipWeightT, bn1, bn2, bnSkip;
        MappedBuffer poolInput, nodeBatch, clusterRaw, occupancy, voxelNewId, inv, clusterCounts;
        MappedBuffer clusterBase, clusterFill, members, bitmap, rowCount, rowBase, poolX, poolPos;
        MappedBuffer poolEdges, poolAttr, scanTotal, errorFlag;
        PoolImageState poolImage;
        MappedBuffer poolSuffixMembers, poolSuffixCounts, poolMaxCache, poolMaxEpochs;
        uint32_t poolMaxEpoch=0, poolMaxNodes=0;
        std::array<uint32_t,10> poolMaxKey{};
        uint32_t maxNodes = 0, maxNeighbors = 0, queueDepth = 0, height = 0, width = 0;
        uint32_t inChannels = 0, outChannels = 0, kernelSize = 0, edgeStride = 0;
        uint32_t midChannels = 0, blockOutChannels = 0;
        float bnEps = 1e-5f;
        uint32_t lutRadius = 0;
        uint32_t maxClusters = 0, maxPoolNodes = 0, maxChannels = 0, voxelCapacity = 0;
        uint32_t maxPoolEdges = 0, bitmapWords = 0;
        bool configured = false, weightsUploaded = false, graphBuilt = false, lutUploaded = false;
        bool blockReady = false, layerOnline = false, poolConfigured = false;
        uint32_t graphNodeCount = 0;
        uint32_t prefixCachedNodes = 0;
        std::array<uint32_t, 5> prefixKey{};
        OnlineRowState onlineRows;
    };

    void swapState(LayerState& t) {
        using std::swap;
        swap(posInt_, t.posInt); swap(indices_, t.indices); swap(timestamps_, t.timestamps);
        swap(eventQueue_, t.eventQueue); swap(queueCounts_, t.queueCounts); swap(edges_, t.edges);
        swap(counts_, t.counts); swap(nodeIn_, t.nodeIn); swap(nodePos_, t.nodePos);
        swap(splineWeight_, t.splineWeight); swap(rootWeight_, t.rootWeight);
        swap(rootWeightT_, t.rootWeightT); swap(nodeOut_, t.nodeOut); swap(offsetLut_, t.offsetLut);
        swap(staging_, t.staging); swap(readback_, t.readback);
        swap(nodeA_, t.nodeA); swap(nodeB_, t.nodeB); swap(offsetLut2_, t.offsetLut2);
        swap(splineWeight2_, t.splineWeight2); swap(rootWeight2_, t.rootWeight2);
        swap(rootWeight2T_, t.rootWeight2T); swap(skipWeight_, t.skipWeight);
        swap(skipWeightT_, t.skipWeightT); swap(bn1_, t.bn1); swap(bn2_, t.bn2); swap(bnSkip_, t.bnSkip);
        swap(poolInput_, t.poolInput); swap(nodeBatch_, t.nodeBatch); swap(clusterRaw_, t.clusterRaw);
        swap(occupancy_, t.occupancy); swap(voxelNewId_, t.voxelNewId); swap(inv_, t.inv);
        swap(clusterCounts_, t.clusterCounts); swap(clusterBase_, t.clusterBase);
        swap(clusterFill_, t.clusterFill); swap(members_, t.members); swap(bitmap_, t.bitmap);
        swap(rowCount_, t.rowCount); swap(rowBase_, t.rowBase); swap(poolX_, t.poolX);
        swap(poolPos_, t.poolPos); swap(poolEdges_, t.poolEdges); swap(poolAttr_, t.poolAttr);
        swap(scanTotal_, t.scanTotal); swap(errorFlag_, t.errorFlag);
        swap(poolImage_, t.poolImage);
        swap(poolSuffixMembers_,t.poolSuffixMembers); swap(poolSuffixCounts_,t.poolSuffixCounts);
        swap(poolMaxCache_,t.poolMaxCache); swap(poolMaxEpochs_,t.poolMaxEpochs);
        swap(poolMaxEpoch_,t.poolMaxEpoch); swap(poolMaxNodes_,t.poolMaxNodes); swap(poolMaxKey_,t.poolMaxKey);
        swap(maxNodes_, t.maxNodes); swap(maxNeighbors_, t.maxNeighbors); swap(queueDepth_, t.queueDepth);
        swap(height_, t.height); swap(width_, t.width); swap(inChannels_, t.inChannels);
        swap(outChannels_, t.outChannels); swap(kernelSize_, t.kernelSize); swap(edgeStride_, t.edgeStride);
        swap(midChannels_, t.midChannels); swap(blockOutChannels_, t.blockOutChannels);
        swap(bnEps_, t.bnEps); swap(lutRadius_, t.lutRadius);
        swap(maxClusters_, t.maxClusters); swap(maxPoolNodes_, t.maxPoolNodes);
        swap(maxChannels_, t.maxChannels); swap(voxelCapacity_, t.voxelCapacity);
        swap(maxPoolEdges_, t.maxPoolEdges); swap(bitmapWords_, t.bitmapWords);
        swap(configured_, t.configured); swap(weightsUploaded_, t.weightsUploaded);
        swap(graphBuilt_, t.graphBuilt); swap(lutUploaded_, t.lutUploaded);
        swap(blockReady_, t.blockReady); swap(layerOnline_, t.layerOnline);
        swap(poolConfigured_, t.poolConfigured); swap(graphNodeCount_, t.graphNodeCount);
        swap(prefixCachedNodes_, t.prefixCachedNodes); swap(prefixKey_, t.prefixKey);
        swap(onlineRowState_,t.onlineRows);
    }

    void destroyCurrentSlotBuffers() noexcept {
        destroyPoolImageState(poolImage_);
        for (MappedBuffer* b : allBuffers()) destroyBuffer(*b);
        for (MappedBuffer* b : poolBuffers()) destroyBuffer(*b);
        for (MappedBuffer* b : blockBuffers()) destroyBuffer(*b);
        configured_ = false; weightsUploaded_ = false; graphBuilt_ = false; lutUploaded_ = false;
        prefixCachedNodes_ = 0;
        onlineRowState_.valid = false;
        blockReady_ = false; layerOnline_ = false; poolConfigured_ = false;
    }

    std::vector<MappedBuffer*> allBuffers() {
        return {&posInt_,     &indices_,       &timestamps_,   &eventQueue_,  &queueCounts_,
                &edges_,
                &counts_,     &nodeIn_,        &nodePos_,      &splineWeight_,
                &rootWeight_, &rootWeightT_,   &nodeOut_,      &offsetLut_,    &staging_,
                &readback_};
    }

    std::vector<MappedBuffer*> blockBuffers() {
        return {&nodeA_,        &nodeB_,       &offsetLut2_, &splineWeight2_, &rootWeight2_,
                &rootWeight2T_, &skipWeight_,  &skipWeightT_, &bn1_,          &bn2_,
                &bnSkip_};
    }

    std::vector<MappedBuffer*> poolBuffers() {
        return {&poolInput_,     &nodeBatch_,     &clusterRaw_,   &occupancy_,    &voxelNewId_, &inv_,
                &clusterCounts_, &clusterBase_,  &clusterFill_,  &members_,    &bitmap_,
                &rowCount_,      &rowBase_,      &poolX_,        &poolPos_,    &poolEdges_,
                &poolAttr_,      &scanTotal_,    &errorFlag_, &poolSuffixMembers_, &poolSuffixCounts_, &poolMaxCache_, &poolMaxEpochs_};
    }

    void destroyBlock1ImageState() noexcept {
        if (block1Image_.pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_,block1Image_.pool,nullptr);
        destroyBuffer(block1Image_.feature); destroyBuffer(block1Image_.taps); destroyBuffer(block1Image_.polarity);
        block1Image_=Block1ImageState{};
    }
    void prepareBlock1Image(const Block1ImageInput& input, uint32_t n) {
        if (!input.feature || !input.taps || !input.polarity || n==0 || n>maxNodes_)
            throw std::runtime_error("invalid GPU block1 image input");
        if (block1ImageModule_==VK_NULL_HANDLE) block1ImageModule_=makeModule(block1ImageSpirv_);
        if (block1ImageSetLayout_==VK_NULL_HANDLE) block1ImageSetLayout_=makeSetLayout(5);
        if (block1ImagePipelineLayout_==VK_NULL_HANDLE)
            block1ImagePipelineLayout_=makePipelineLayout(block1ImageSetLayout_,sizeof(Block1ImagePush));
        if (block1ImagePipeline_==VK_NULL_HANDLE)
            block1ImagePipeline_=makePipeline(block1ImageModule_,block1ImagePipelineLayout_);
        if (block1Image_.capacity<n) {
            destroyBlock1ImageState();
            block1Image_.feature=createBuffer(checkedBytes({16u,108u,160u,sizeof(float)}));
            block1Image_.taps=createBuffer(checkedBytes({maxNodes_,sizeof(dagr_image_gpu::TapRecord)}));
            block1Image_.polarity=createBuffer(checkedBytes({maxNodes_,sizeof(float)}));
            VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,5};
            VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            poolInfo.maxSets=1; poolInfo.poolSizeCount=1; poolInfo.pPoolSizes=&size;
            requireVk(vkCreateDescriptorPool(device_,&poolInfo,nullptr,&block1Image_.pool),"create block1 image descriptors");
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool=block1Image_.pool; allocate.descriptorSetCount=1; allocate.pSetLayouts=&block1ImageSetLayout_;
            requireVk(vkAllocateDescriptorSets(device_,&allocate,&block1Image_.set),"allocate block1 image descriptors");
            block1Image_.capacity=maxNodes_;
        }
        if (block1Image_.boundOutput!=nodeIn_.buffer || block1Image_.boundPositions!=nodePos_.buffer) {
            const std::array<VkDescriptorBufferInfo,5> infos{{
                {block1Image_.feature.buffer,0,VK_WHOLE_SIZE},{block1Image_.taps.buffer,0,VK_WHOLE_SIZE},
                {nodePos_.buffer,0,VK_WHOLE_SIZE},{block1Image_.polarity.buffer,0,VK_WHOLE_SIZE},
                {nodeIn_.buffer,0,VK_WHOLE_SIZE}}};
            std::array<VkWriteDescriptorSet,5> writes{};
            for(uint32_t i=0;i<writes.size();++i) {
                writes[i]=VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[i].dstSet=block1Image_.set; writes[i].dstBinding=i; writes[i].descriptorCount=1;
                writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo=&infos[i];
            }
            updateDescriptors(static_cast<uint32_t>(writes.size()),writes.data());
            block1Image_.boundOutput=nodeIn_.buffer; block1Image_.boundPositions=nodePos_.buffer;
        }
        std::memcpy(block1Image_.feature.mapped,input.feature,16u*108u*160u*sizeof(float));
        std::memcpy(block1Image_.taps.mapped,input.taps,static_cast<size_t>(n)*sizeof(dagr_image_gpu::TapRecord));
        std::memcpy(block1Image_.polarity.mapped,input.polarity,static_cast<size_t>(n)*sizeof(float));
        flush(block1Image_.feature); flush(block1Image_.taps); flush(block1Image_.polarity);
        block1ImageUploadBytes_=16u*108u*160u*sizeof(float)+static_cast<int64_t>(n)*(sizeof(dagr_image_gpu::TapRecord)+4*sizeof(float));
    }

    void destroyPoolImageState(PoolImageState& state) noexcept {
        if (state.pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, state.pool, nullptr);
        // Descriptors are gone before their mapped storage can enter the reuse cache.
        releaseBuffer(state.events); releaseBuffer(state.feature); releaseBuffer(state.taps);
        state = PoolImageState{};
    }

    void ensurePoolImagePipeline() {
        // Lazy and retryable: the disabled candidate creates no extra VkPipeline.
        if (!shaderRteFloat32_) throw std::runtime_error("pool image GPU sampler requires RTE float32");
        if (poolImageModule_ == VK_NULL_HANDLE) poolImageModule_ = makeModule(poolImageSpirv_);
        if (poolImageSetLayout_ == VK_NULL_HANDLE) poolImageSetLayout_ = makeSetLayout(4);
        if (poolImagePipelineLayout_ == VK_NULL_HANDLE)
            poolImagePipelineLayout_ = makePipelineLayout(poolImageSetLayout_, sizeof(PoolImagePush));
        if (poolImagePipeline_ == VK_NULL_HANDLE)
            poolImagePipeline_ = makePipeline(poolImageModule_, poolImagePipelineLayout_);
    }

    void bindPoolImageEvents(const MappedBuffer& events) {
        if (poolImage_.boundEvents == events.buffer) return;
        VkDescriptorBufferInfo info{events.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = poolImage_.set; write.dstBinding = 0;
        write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &info;
        updateDescriptors(1, &write);
        poolImage_.boundEvents = events.buffer;
    }

    bool preparePoolImage(uint32_t nodeCount, uint32_t slotCount, uint32_t edgeStride,
                          bool useResidentGraph, bool residentBlock1, const MappedBuffer& events, bool checkedEventContents, uint32_t previousNodes,int32_t ownedPrefix=-1,bool ownedValidated=false) {
        if (layerOnline_) ++followThroughUsage_[12]; // Image preparation after an online backbone layer.
        DetailedPoolProfile* const detail = detailedPoolProfiling_ ? &detailedPoolProfile_ : nullptr;
        const auto* positions = static_cast<const float*>(nodePos_.mapped);
        const auto* batch = static_cast<const int32_t*>(nodeBatch_.mapped);
        uint32_t saved=0;
        if(ownedPrefix>=0) {
            if(uint32_t(ownedPrefix)>previousNodes || uint32_t(ownedPrefix)>nodeCount)throw std::runtime_error("owned pool prefix span");
            saved=uint32_t(ownedPrefix);
        } else if (poolImagePrefixEnabled_ && prefixEnabled_ && residentBlock1 && previousNodes>0 && previousNodes<=nodeCount &&
            poolImage_.prefixEvents.size()==size_t(previousNodes)*poolImage_.eventChannels &&
            poolImage_.prefixPositions.size()==size_t(previousNodes)*3 &&
            poolImage_.prefixFeature.size()==poolImageFeatureElements() &&
            std::memcmp(poolImage_.prefixEvents.data(),events.mapped,poolImage_.prefixEvents.size()*sizeof(float))==0 &&
            std::memcmp(poolImage_.prefixPositions.data(),positions,poolImage_.prefixPositions.size()*sizeof(float))==0 &&
            std::memcmp(poolImage_.prefixFeature.data(),poolImage_.feature.mapped,poolImage_.prefixFeature.size()*sizeof(float))==0) saved=previousNodes;
        poolImagePrefixStats_={int64_t(saved),int64_t(nodeCount-saved)};
        const auto finite = [](const MappedBuffer& buffer, uint64_t count) {
            const auto* values = static_cast<const float*>(buffer.mapped);
            for (uint64_t i = 0; i < count; ++i) if (!std::isfinite(values[i]))
                throw std::runtime_error("pool image features and events must be finite");
        };
        {
        OptionalPoolPhase eventValidation(detail, 13);
        if (checkedEventContents || (verifiedPrefixWork_ && saved==nodeCount)) {
            // Validation is reused only for this completed, unmodified resident producer.
            // External arrays and debug-mutated active contents still take the original scan.
            ++followThroughUsage_[5];
        } else if (vectorizedPoolEventValidation_ && residentBlock1) {
            // Same active mapped tensor, after the original copies/token consumption
            // and before feature/position validation. Never scan spare capacity.
            if (!dagrAllFiniteVectorized(static_cast<const float*>(events.mapped),
                    static_cast<size_t>(nodeCount) * poolImage_.eventChannels))
                throw std::runtime_error("pool image features and events must be finite");
        } else {
            finite(events, static_cast<uint64_t>(nodeCount) * poolImage_.eventChannels);
        }
        }
        {
        OptionalPoolPhase featureValidation(detail, 14);
        if(!ownedValidated && (!verifiedPrefixWork_ || !saved))finite(poolImage_.feature, poolImageFeatureElements());
        }
        {
        OptionalPoolPhase positionValidation(detail, 15);
        // Batch is an external array and is deliberately checked in full.
        if(!ownedValidated && verifiedPrefixWork_ && saved)for(uint32_t i=0;i<saved;++i)
            if(batch[i]!=0)throw std::runtime_error("pool image positions or batch are outside the model domain");
        for (uint32_t i = ownedValidated?nodeCount:(verifiedPrefixWork_?saved:0); i < nodeCount; ++i) {
            const float x = positions[3u * i], y = positions[3u * i + 1u], t = positions[3u * i + 2u];
            // This candidate consumes the same single-image model domain as Pipeline.run.
            // Reject before recording, so malformed positions cannot reach pool_assign.
            if (!(x >= 0.0f && x < 1.0f && y >= 0.0f && y < 1.0f && t >= 0.0f && t <= 1.0f) || batch[i] != 0)
                throw std::runtime_error("pool image positions or batch are outside the model domain");
        }
        }
        if (!useResidentGraph) {
            OptionalPoolPhase edgeValidation(detail, 16);
            const auto* values = static_cast<const int32_t*>(edges_.mapped);
            for (uint32_t i = 0; i < slotCount; ++i) {
                const int32_t src = values[i], dst = values[edgeStride + i];
                if (src == -1) continue;
                if (src < 0 || dst < 0 || static_cast<uint32_t>(src) >= nodeCount || static_cast<uint32_t>(dst) >= nodeCount)
                    throw std::runtime_error("pool image edge endpoint is outside nodeCount");
            }
        }
        const uint32_t preparedNodes=nodeCount-saved;
        PoolDiagnosticTrace tapsTrace(detail ? "DAGR_pool_tapPrepare" : nullptr);
        const auto tapsStart = std::chrono::steady_clock::now();
        dagr_image_gpu::ArithmeticGuard arithmetic{};
        dagr_image_gpu::PrepareStatus result;
        const bool preparedAhead = residentBlock1 && !fusedPoolTapPrepare_ && !vectorizedPoolTaps_ &&
            !poolTapCacheEnabled_ && !vectorizedPoolArithmetic_ && poolPrepareAhead_.consume(
                currentSlot_,poolImage_.geometry,nodeCount,positions,
                static_cast<const float*>(poolImage_.feature.mapped),static_cast<size_t>(poolImageFeatureElements()),
                static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped),arithmetic);
        if (preparedAhead) {
            result=dagr_image_gpu::PrepareStatus::ok;
        } else if (fusedPoolTapPrepare_) {
            const auto prepared = dagr_image_gpu::prepareTapsAndClassifyArithmetic(
                poolImage_.geometry, positions + 3ull * saved, 3ull * preparedNodes, static_cast<int32_t>(preparedNodes),
                static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved, maxPoolNodes_ - saved,
                static_cast<const float*>(poolImage_.feature.mapped), static_cast<size_t>(poolImageFeatureElements()));
            result = prepared.status; arithmetic = prepared.arithmetic;
        } else if (vectorizedPoolTaps_ && residentBlock1) {
            ++followThroughUsage_[7];
            result = dagr_image_gpu::prepareTapsVectorized(poolImage_.geometry, positions + 3ull * saved, 3ull * preparedNodes,
                static_cast<int32_t>(preparedNodes), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved, maxPoolNodes_ - saved);
        } else if (poolTapCacheEnabled_ && residentBlock1) {
            ++followThroughUsage_[0];
            result = dagr_image_gpu::prepareTapsCached(poolImage_.geometry, positions + 3ull * saved, 3ull * preparedNodes,
                static_cast<int32_t>(preparedNodes), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved,
                maxPoolNodes_ - saved, poolTapCache_);
        } else {
            result = dagr_image_gpu::prepareTaps(poolImage_.geometry, positions + 3ull * saved, 3ull * preparedNodes,
                static_cast<int32_t>(preparedNodes), static_cast<dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped) + saved, maxPoolNodes_ - saved);
        }
        poolImageTapsNs_ = elapsedNanos(tapsStart, std::chrono::steady_clock::now());
        tapsTrace.stop();
        if (result != dagr_image_gpu::PrepareStatus::ok)
            throw std::runtime_error("pool image tap preparation failed: " + std::to_string(static_cast<uint32_t>(result)));
        // Counts active bytes written by the host, including CPU-generated tap records.
        poolImageUploadBytes_ = static_cast<int64_t>(
            (static_cast<uint64_t>(nodeCount) * (poolImage_.eventChannels + 4ull) + poolImageFeatureElements()) * 4ull +
            static_cast<uint64_t>(preparedAhead ? nodeCount : preparedNodes) * sizeof(dagr_image_gpu::TapRecord) + (useResidentGraph ? 0ull : 8ull * edgeStride));
        if (&events != &poolImage_.events)
            poolImageUploadBytes_ -= static_cast<int64_t>(nodeCount) * poolImage_.eventChannels * sizeof(float);
        if(verifiedPrefixWork_ && saved>0 && !preparedAhead) {
            // The retained prefix taps and feature bytes are unchanged. Classify only
            // new taps and merge extrema; the exponent guard must be recomputed.
            const auto* suffix=static_cast<const dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped)+saved;
            const auto tail=vectorizedPoolArithmetic_ && residentBlock1
                ?dagr_image_gpu::classifyArithmeticVectorized(nullptr,0,suffix,preparedNodes)
                :dagr_image_gpu::classifyArithmetic(nullptr,0,suffix,preparedNodes);
            arithmetic=poolImage_.prefixArithmetic;
            arithmetic.reasonMask|=tail.reasonMask;
            arithmetic.hasNonzeroTap|=tail.hasNonzeroTap;
            arithmetic.tapMinExponent=std::min(arithmetic.tapMinExponent,tail.tapMinExponent);
            if(arithmetic.hasNonzeroFeature && arithmetic.hasNonzeroTap &&
                arithmetic.featureMinExponent+arithmetic.tapMinExponent < -102)
                arithmetic.reasonMask|=dagr_image_gpu::exponentRisk;
        } else if ((!fusedPoolTapPrepare_ || saved > 0) && !preparedAhead) {
        OptionalPoolPhase classify(detail, 18);
        if (vectorizedPoolArithmetic_ && residentBlock1) {
            ++followThroughUsage_[10];
            arithmetic = dagr_image_gpu::classifyArithmeticVectorized(
                static_cast<const float*>(poolImage_.feature.mapped), static_cast<size_t>(poolImageFeatureElements()),
                static_cast<const dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped), nodeCount);
        } else {
            arithmetic = dagr_image_gpu::classifyArithmetic(
                static_cast<const float*>(poolImage_.feature.mapped), static_cast<size_t>(poolImageFeatureElements()),
                static_cast<const dagr_image_gpu::TapRecord*>(poolImage_.taps.mapped), nodeCount);
        }
        }
        poolImage_.prefixArithmetic=arithmetic; // Valid only once prefixNodes commits after successful pooling.
        poolImageFallbackMask_ = arithmetic.reasonMask | (shaderRteFloat32_ ? 0u : dagr_image_gpu::missingRte);
        if (poolImageFallbackMask_ == 0) return true;

        // Preserve the same CPU FP sequence for every input outside the proven GPU
        // arithmetic domain. Both paths feed the very same mapped pooling input;
        // this path creates no Java [N,Cev+Cim] array and records no sampler dispatch.
        const auto sampleStart = std::chrono::steady_clock::now();
        // Synchronize the retained GPU prefix before CPU suffix writes and flush.
        if (saved > 0) invalidate(poolInput_);
        dagr_image_gpu::sampleCpuReference(poolImage_.geometry, static_cast<int32_t>(poolImage_.imageChannels),
            static_cast<const float*>(poolImage_.feature.mapped), positions + 3ull * saved, static_cast<int32_t>(preparedNodes),
            static_cast<const float*>(events.mapped) + size_t(saved) * poolImage_.eventChannels, static_cast<int32_t>(poolImage_.eventChannels),
            static_cast<float*>(poolInput_.mapped) + size_t(saved) * poolImageChannels(), poolImage_.channelLastScratch);
        poolImageCpuSampleNs_ = elapsedNanos(sampleStart, std::chrono::steady_clock::now());
        // Logical active host writes, not cache flush bytes or allocator zero fills.
        poolImageUploadBytes_ += static_cast<int64_t>((poolImageFeatureElements() +
            static_cast<uint64_t>(preparedNodes) * poolImageChannels()) * sizeof(float));
        return false;
    }

    void createInstance() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "handyevent-dagr";
        app.apiVersion = VK_API_VERSION_1_1; // isolated row-dispatch prototype
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        const char* extension = VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
        properties2Enabled_ = hasVulkanExtension(VK_NULL_HANDLE, extension);
        if (properties2Enabled_) { info.enabledExtensionCount = 1; info.ppEnabledExtensionNames = &extension; }
        VkResult result = vkCreateInstance(&info, nullptr, &instance_);
        if (result != VK_SUCCESS && properties2Enabled_) {
            properties2Enabled_ = false;
            info.enabledExtensionCount = 0; info.ppEnabledExtensionNames = nullptr;
            instance_ = VK_NULL_HANDLE;
            result = vkCreateInstance(&info, nullptr, &instance_);
        }
        requireVk(result, "vkCreateInstance");
    }

    void selectPhysicalDevice() {
        uint32_t count = 0;
        requireVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "enumerate(count)");
        if (count == 0) throw std::runtime_error("no Vulkan physical device");
        std::vector<VkPhysicalDevice> devices(count);
        requireVk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()),
                  "enumerate(list)");
        int best = -1;
        for (VkPhysicalDevice candidate : devices) {
            uint32_t families = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
            std::vector<VkQueueFamilyProperties> list(families);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, list.data());
            for (uint32_t family = 0; family < families; ++family) {
                if (list[family].queueCount == 0 ||
                    (list[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) {
                    continue;
                }
                int score = 1;
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(candidate, &props);
                if (list[family].timestampValidBits > 0) score += 1000;
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 20;
                if (score > best) {
                    best = score;
                    physicalDevice_ = candidate;
                    queueFamilyIndex_ = family;
                    properties_ = props;
                    timestampValidBits_ = list[family].timestampValidBits;
                }
            }
        }
        if (physicalDevice_ == VK_NULL_HANDLE) {
            throw std::runtime_error("no compute-capable Vulkan device");
        }
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memoryProperties_);
    }

    void createDevice() {
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = queueFamilyIndex_;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queueInfo;
        // The optional extension only permits per-entry-point SPIR-V controls;
        // enabling it does not alter the arithmetic modes of existing kernels.
        const char* extension = VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME;
        if (properties2Enabled_ && hasVulkanExtension(physicalDevice_, extension)) {
            const auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2KHR>(
                vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceProperties2KHR"));
            if (query != nullptr) {
                VkPhysicalDeviceFloatControlsPropertiesKHR controls{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES_KHR};
                VkPhysicalDeviceProperties2KHR properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR};
                properties.pNext = &controls;
                query(physicalDevice_, &properties);
                shaderRteFloat32_ = controls.shaderRoundingModeRTEFloat32 == VK_TRUE;
            }
        }
        if (shaderRteFloat32_) { info.enabledExtensionCount = 1; info.ppEnabledExtensionNames = &extension; }
        VkResult result = vkCreateDevice(physicalDevice_, &info, nullptr, &device_);
        if (result != VK_SUCCESS && shaderRteFloat32_) {
            shaderRteFloat32_ = false;
            info.enabledExtensionCount = 0; info.ppEnabledExtensionNames = nullptr;
            device_ = VK_NULL_HANDLE;
            result = vkCreateDevice(physicalDevice_, &info, nullptr, &device_);
        }
        requireVk(result, "vkCreateDevice");
        vkGetDeviceQueue(device_, queueFamilyIndex_, 0, &queue_);
    }

    /**
     * Storage buffer, host-visible and persistently mapped by default. With deviceLocal it
     * comes from a DEVICE_LOCAL-only type instead (the S24 Ultra exposes three: types 0-2)
     * and is never mapped; the host reaches it only through staging copies. That is the
     * memory-type A/B: every kernel in the port reads host-visible memory, and whether the
     * GPU caches those reads is what decides the packed epilogue's 3.1 ms for 35 MMAC.
     */
    MappedBuffer createBuffer(VkDeviceSize size, bool deviceLocal = false) {
        MappedBuffer out;
        out.deviceLocal = deviceLocal;
        out.size = std::max<VkDeviceSize>(size, 4);
        out.hostPreference = memoryPreference_;
        if (out.size > properties_.limits.maxStorageBufferRange) {
            throw std::runtime_error("DAGr buffer exceeds maxStorageBufferRange: " +
                                     std::to_string(out.size));
        }
        // Only completed allocations enter this cache. Keep logical descriptor ranges
        // unchanged and preserve createBuffer's host zero-initialization contract.
        if (reuseBuffers_) {
            auto best = bufferCache_.end();
            for (auto it = bufferCache_.begin(); it != bufferCache_.end(); ++it) {
                if (it->deviceLocal == deviceLocal && it->hostPreference == memoryPreference_ &&
                    it->capacity >= out.size && it->capacity <= std::max<VkDeviceSize>(4096, out.size * 2) &&
                    (best == bufferCache_.end() || it->capacity < best->capacity)) best = it;
            }
            if (best != bufferCache_.end()) {
                const VkDeviceSize logicalSize = out.size;
                out = *best;
                bufferCacheBytes_ -= out.allocationBytes;
                bufferCache_.erase(best);
                out.size = logicalSize;
                if (out.mapped) std::memset(out.mapped, 0, static_cast<size_t>(out.size));
                lastMemoryType_ = out.memoryType;
                ++bufferCacheHits_;
                return out;
            }
        }
        out.capacity = out.size;
        if (reuseBuffers_ && out.size >= 65536) {
            const VkDeviceSize rounded = ((out.size + 65535) / 65536) * 65536;
            if (rounded <= properties_.limits.maxStorageBufferRange) out.capacity = rounded;
        }
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = out.capacity;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        try {
            requireVk(vkCreateBuffer(device_, &info, nullptr, &out.buffer), "vkCreateBuffer");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, out.buffer, &requirements);
            out.allocationBytes = requirements.size;
            ++bufferAllocations_;
            uint32_t chosen = std::numeric_limits<uint32_t>::max();
            uint32_t fallback = std::numeric_limits<uint32_t>::max();
            if (deviceLocal) {
                for (uint32_t i = 0; i < memoryProperties_.memoryTypeCount; ++i) {
                    if ((requirements.memoryTypeBits & (1U << i)) == 0) continue;
                    const VkMemoryPropertyFlags flags =
                        memoryProperties_.memoryTypes[i].propertyFlags;
                    if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
                        (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0 &&
                        (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) == 0 &&
                        (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) == 0) {
                        chosen = i;
                        break;
                    }
                }
                if (chosen == std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error(
                        "no DEVICE_LOCAL-only memory type for a storage buffer");
                }
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                allocate.allocationSize = requirements.size;
                allocate.memoryTypeIndex = chosen;
                requireVk(vkAllocateMemory(device_, &allocate, nullptr, &out.memory),
                          "vkAllocateMemory(device-local)");
                requireVk(vkBindBufferMemory(device_, out.buffer, out.memory, 0),
                          "vkBindBufferMemory(device-local)");
                out.coherent = true;      // nothing to flush: it is never mapped
                out.memoryType = chosen;
                lastMemoryType_ = chosen;
                return out;
            }
            // Preference 0 (original): the first HOST_COHERENT type. Preference 1: the first
            // HOST_CACHED type, coherent as fallback. On a unified-memory GPU the two can
            // differ in how the GPU caches its own reads of the buffer, which is what the
            // memory-type A/B measures; flush()/invalidate() make both correct.
            const VkMemoryPropertyFlags wanted =
                memoryPreference_ == 1 ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                                       : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for (uint32_t i = 0; i < memoryProperties_.memoryTypeCount; ++i) {
                if ((requirements.memoryTypeBits & (1U << i)) == 0) continue;
                const VkMemoryPropertyFlags flags =
                    memoryProperties_.memoryTypes[i].propertyFlags;
                if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
                if (fallback == std::numeric_limits<uint32_t>::max()) fallback = i;
                if ((flags & wanted) != 0) {
                    chosen = i;
                    break;
                }
            }
            if (chosen == std::numeric_limits<uint32_t>::max() && memoryPreference_ == 1) {
                for (uint32_t i = 0; i < memoryProperties_.memoryTypeCount; ++i) {
                    if ((requirements.memoryTypeBits & (1U << i)) == 0) continue;
                    const VkMemoryPropertyFlags flags =
                        memoryProperties_.memoryTypes[i].propertyFlags;
                    if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                        (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
                        chosen = i;
                        break;
                    }
                }
            }
            if (chosen == std::numeric_limits<uint32_t>::max()) chosen = fallback;
            if (chosen == std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("no host-visible memory type for a storage buffer");
            }
            out.coherent = (memoryProperties_.memoryTypes[chosen].propertyFlags &
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            out.memoryType = chosen;
            lastMemoryType_ = chosen;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex = chosen;
            requireVk(vkAllocateMemory(device_, &allocate, nullptr, &out.memory),
                      "vkAllocateMemory");
            requireVk(vkBindBufferMemory(device_, out.buffer, out.memory, 0),
                      "vkBindBufferMemory");
            requireVk(vkMapMemory(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped),
                      "vkMapMemory");
            std::memset(out.mapped, 0, static_cast<size_t>(out.size));
            return out;
        } catch (...) {
            if (out.mapped != nullptr) vkUnmapMemory(device_, out.memory);
            if (out.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device_, out.buffer, nullptr);
            if (out.memory != VK_NULL_HANDLE) vkFreeMemory(device_, out.memory, nullptr);
            throw;
        }
    }

    void destroyBuffer(MappedBuffer& b) {
        if (reuseBuffers_ && b.buffer != VK_NULL_HANDLE && b.allocationBytes <= kBufferCacheBytes) {
            while (!bufferCache_.empty() && (bufferCache_.size() >= kBufferCacheCount ||
                   bufferCacheBytes_ + b.allocationBytes > kBufferCacheBytes)) {
                bufferCacheBytes_ -= bufferCache_.front().allocationBytes;
                releaseBuffer(bufferCache_.front());
                bufferCache_.erase(bufferCache_.begin());
            }
            bufferCache_.push_back(b);
            bufferCacheBytes_ += b.allocationBytes;
            b = MappedBuffer{};
            return;
        }
        releaseBuffer(b);
    }

    void clearBufferCache() noexcept {
        for (auto& b : bufferCache_) releaseBuffer(b);
        bufferCache_.clear();
        bufferCacheBytes_ = 0;
    }

    void releaseBuffer(MappedBuffer& b) noexcept {
        if (b.memory != VK_NULL_HANDLE) {
            if (b.mapped != nullptr) vkUnmapMemory(device_, b.memory);
        }
        if (b.buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, b.buffer, nullptr);
            b.buffer = VK_NULL_HANDLE;
        }
        if (b.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device_, b.memory, nullptr);
            b.memory = VK_NULL_HANDLE;
        }
        b = MappedBuffer{};
    }

    void flush(const MappedBuffer& b) {
        if (b.deviceLocal || b.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = b.memory;
        range.size = VK_WHOLE_SIZE;
        requireVk(vkFlushMappedMemoryRanges(device_, 1, &range),
                  "vkFlushMappedMemoryRanges");
    }

    void invalidate(const MappedBuffer& b) {
        if (b.deviceLocal || b.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = b.memory;
        range.size = VK_WHOLE_SIZE;
        requireVk(vkInvalidateMappedMemoryRanges(device_, 1, &range),
                  "vkInvalidateMappedMemoryRanges");
    }

    VkShaderModule makeModule(const std::vector<uint32_t>& words) {
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = words.size() * sizeof(uint32_t);
        info.pCode = words.data();
        VkShaderModule module = VK_NULL_HANDLE;
        requireVk(vkCreateShaderModule(device_, &info, nullptr, &module),
                  "vkCreateShaderModule");
        return module;
    }

    VkDescriptorSetLayout makeSetLayout(uint32_t bindingCount) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(bindingCount);
        for (uint32_t i = 0; i < bindingCount; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = bindingCount;
        info.pBindings = bindings.data();
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        requireVk(vkCreateDescriptorSetLayout(device_, &info, nullptr, &layout),
                  "vkCreateDescriptorSetLayout");
        return layout;
    }

    void createPipelines() {
        graphSetLayout_ = makeSetLayout(kGraphBindingCount);
        splineSetLayout_ = makeSetLayout(kSplineBindingCount);
        // The LUT variant has the same binding count and types; only binding 4's contents
        // differ (fused offset table instead of spline weights), so it reuses the layout
        // shape but needs its own set, because both sets stay resident for A/B runs.
        splineLutSetLayout_ = makeSetLayout(kSplineBindingCount);

        poolAssignSetLayout_ = makeSetLayout(kPoolAssignBindingCount);
        scanSetLayout_ = makeSetLayout(kScanBindingCount);
        poolInvSetLayout_ = makeSetLayout(kPoolInvBindingCount);
        poolMembersSetLayout_ = makeSetLayout(kPoolMembersBindingCount);
        poolReduceSetLayout_ = makeSetLayout(kPoolReduceBindingCount);
        poolEdgeFlagSetLayout_ = makeSetLayout(kPoolEdgeFlagBindingCount);
        poolRowCountSetLayout_ = makeSetLayout(kPoolRowCountBindingCount);
        poolEmitSetLayout_ = makeSetLayout(kPoolEmitBindingCount);

        bnReluSetLayout_ = makeSetLayout(kBnReluBindingCount);
        blockEpilogueSetLayout_ = makeSetLayout(kBlockEpilogueBindingCount);
        splineFusedSetLayout_ = makeSetLayout(kSplineFusedBindingCount);

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      kGraphBindingCount + 3 * kSplineBindingCount +
                                          kPoolBindingTotal + kBlockBindingTotal};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 4 + kPoolSetCount + kBlockSetCount;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        requireVk(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &pool_),
                  "vkCreateDescriptorPool");

        const VkDescriptorSetLayout layouts[4] = {graphSetLayout_, splineSetLayout_,
                                                  splineLutSetLayout_, splineSetLayout_};
        VkDescriptorSet sets[4]{};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool_;
        allocate.descriptorSetCount = 4;
        allocate.pSetLayouts = layouts;
        requireVk(vkAllocateDescriptorSets(device_, &allocate, sets),
                  "vkAllocateDescriptorSets");
        graphSet_ = sets[0];
        splineSet_ = sets[1];
        splineLutSet_ = sets[2];
        splineRootTransposedSet_ = sets[3];

        graphModule_ = makeModule(graphSpirv_);
        splineModule_ = makeModule(splineSpirv_);
        graphPipelineLayout_ = makePipelineLayout(graphSetLayout_, sizeof(GraphPush));
        splinePipelineLayout_ = makePipelineLayout(splineSetLayout_, sizeof(SplinePush));
        graphPipeline_ = makePipeline(graphModule_, graphPipelineLayout_);
        splinePipeline_ = makePipeline(splineModule_, splinePipelineLayout_);
        splineLutModule_ = makeModule(splineLutSpirv_);
        splineLutPipelineLayout_ =
            makePipelineLayout(splineLutSetLayout_, sizeof(SplineLutPush));
        splineLutPipeline_ = makePipeline(splineLutModule_, splineLutPipelineLayout_);
        // Same descriptor layout (and later the same sets) as the unpacked table kernel;
        // only the push block and the lane mapping differ.
        splineLutPackedModule_ = makeModule(splineLutPackedSpirv_);
        splineLutPackedPipelineLayout_ =
            makePipelineLayout(splineLutSetLayout_, sizeof(SplineLutPackedPush));
        splineLutPackedPipeline_ =
            makePipelineWithLanes(splineLutPackedModule_, splineLutPackedPipelineLayout_, 64u);
        splineLutPacked128Pipeline_ =
            makePipelineWithLanes(splineLutPackedModule_, splineLutPackedPipelineLayout_, 128u);

        const VkDescriptorSetLayout poolLayouts[kPoolSetCount] = {
            poolAssignSetLayout_,   scanSetLayout_,          scanSetLayout_,
            scanSetLayout_,         poolInvSetLayout_,       poolMembersSetLayout_,
            poolReduceSetLayout_,   poolEdgeFlagSetLayout_,  poolRowCountSetLayout_,
            poolEmitSetLayout_};
        VkDescriptorSet poolSets[kPoolSetCount]{};
        VkDescriptorSetAllocateInfo poolAllocate{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        poolAllocate.descriptorPool = pool_;
        poolAllocate.descriptorSetCount = kPoolSetCount;
        poolAllocate.pSetLayouts = poolLayouts;
        requireVk(vkAllocateDescriptorSets(device_, &poolAllocate, poolSets),
                  "vkAllocateDescriptorSets(pool)");
        poolAssignSet_ = poolSets[0];
        scanVoxelSet_ = poolSets[1];
        scanCountsSet_ = poolSets[2];
        scanRowsSet_ = poolSets[3];
        poolInvSet_ = poolSets[4];
        poolMembersSet_ = poolSets[5];
        poolReduceSet_ = poolSets[6];
        poolEdgeFlagSet_ = poolSets[7];
        poolRowCountSet_ = poolSets[8];
        poolEmitSet_ = poolSets[9];

        poolAssignModule_ = makeModule(poolAssignSpirv_);
        scanModule_ = makeModule(scanSpirv_);
        poolInvModule_ = makeModule(poolInvSpirv_);
        poolMembersModule_ = makeModule(poolMembersSpirv_);
        poolReduceModule_ = makeModule(poolReduceSpirv_);
        poolEdgeFlagModule_ = makeModule(poolEdgeFlagSpirv_);
        poolRowCountModule_ = makeModule(poolRowCountSpirv_);
        poolEmitModule_ = makeModule(poolEmitSpirv_);

        poolAssignPipelineLayout_ =
            makePipelineLayout(poolAssignSetLayout_, sizeof(PoolAssignPush));
        scanPipelineLayout_ = makePipelineLayout(scanSetLayout_, sizeof(ScanPush));
        poolInvPipelineLayout_ = makePipelineLayout(poolInvSetLayout_, sizeof(PoolNodePush));
        poolMembersPipelineLayout_ =
            makePipelineLayout(poolMembersSetLayout_, sizeof(PoolNodePush));
        poolReducePipelineLayout_ =
            makePipelineLayout(poolReduceSetLayout_, sizeof(PoolReducePush));
        poolEdgeFlagPipelineLayout_ =
            makePipelineLayout(poolEdgeFlagSetLayout_, sizeof(PoolEdgeFlagPush));
        poolRowCountPipelineLayout_ =
            makePipelineLayout(poolRowCountSetLayout_, sizeof(PoolRowCountPush));
        poolEmitPipelineLayout_ = makePipelineLayout(poolEmitSetLayout_, sizeof(PoolEmitPush));

        poolAssignPipeline_ = makePipeline(poolAssignModule_, poolAssignPipelineLayout_);
        scanPipeline_ = makePipeline(scanModule_, scanPipelineLayout_);
        poolInvPipeline_ = makePipeline(poolInvModule_, poolInvPipelineLayout_);
        poolMembersPipeline_ = makePipeline(poolMembersModule_, poolMembersPipelineLayout_);
        poolReducePipeline_ = makePipeline(poolReduceModule_, poolReducePipelineLayout_);
        poolEdgeFlagPipeline_ = makePipeline(poolEdgeFlagModule_, poolEdgeFlagPipelineLayout_);
        poolRowCountPipeline_ = makePipeline(poolRowCountModule_, poolRowCountPipelineLayout_);
        poolEmitPipeline_ = makePipeline(poolEmitModule_, poolEmitPipelineLayout_);

        const VkDescriptorSetLayout blockLayouts[kBlockSetCount] = {
            splineLutSetLayout_,    splineSetLayout_,      bnReluSetLayout_,
            blockEpilogueSetLayout_, splineFusedSetLayout_, splineFusedSetLayout_};
        VkDescriptorSet blockSets[kBlockSetCount]{};
        VkDescriptorSetAllocateInfo blockAllocate{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        blockAllocate.descriptorPool = pool_;
        blockAllocate.descriptorSetCount = kBlockSetCount;
        blockAllocate.pSetLayouts = blockLayouts;
        requireVk(vkAllocateDescriptorSets(device_, &blockAllocate, blockSets),
                  "vkAllocateDescriptorSets(block)");
        splineLutSet2_ = blockSets[0];
        splineOnlineSet2_ = blockSets[1];
        bnReluSet_ = blockSets[2];
        blockEpilogueSet_ = blockSets[3];
        splineFusedSet1_ = blockSets[4];
        splineFusedSet2_ = blockSets[5];
        const auto descriptorHandles = descriptorHandlePointers();
        for (size_t i = 0; i < descriptorHandles.size(); ++i)
            sharedDescriptorSets_[i] = *descriptorHandles[i];

        bnReluModule_ = makeModule(bnReluSpirv_);
        blockEpilogueModule_ = makeModule(blockEpilogueSpirv_);
        bnReluPipelineLayout_ = makePipelineLayout(bnReluSetLayout_, sizeof(BnReluPush));
        blockEpiloguePipelineLayout_ =
            makePipelineLayout(blockEpilogueSetLayout_, sizeof(BlockEpiloguePush));
        bnReluPipeline_ = makePipeline(bnReluModule_, bnReluPipelineLayout_);
        blockEpiloguePipeline_ =
            makePipeline(blockEpilogueModule_, blockEpiloguePipelineLayout_);
        blockEpiloguePackedModule_ = makeModule(blockEpiloguePackedSpirv_);
        blockEpiloguePackedPipelineLayout_ =
            makePipelineLayout(blockEpilogueSetLayout_, sizeof(BlockEpiloguePackedPush));
        blockEpiloguePackedPipeline_ = makePipelineWithLanes(
            blockEpiloguePackedModule_, blockEpiloguePackedPipelineLayout_, 64u);
        blockEpiloguePacked128Pipeline_ = makePipelineWithLanes(
            blockEpiloguePackedModule_, blockEpiloguePackedPipelineLayout_, 128u);
        splineLutFusedModule_ = makeModule(splineLutFusedSpirv_);
        splineLutFusedPipelineLayout_ =
            makePipelineLayout(splineFusedSetLayout_, sizeof(SplineLutFusedPush));
        splineLutFusedPipeline_ =
            makePipelineWithLanes(splineLutFusedModule_, splineLutFusedPipelineLayout_, 64u);
        splineLutFused128Pipeline_ =
            makePipelineWithLanes(splineLutFusedModule_, splineLutFusedPipelineLayout_, 128u);
    }

    VkPipelineLayout makePipelineLayout(VkDescriptorSetLayout setLayout, uint32_t pushSize) {
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 1;
        info.pSetLayouts = &setLayout;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        requireVk(vkCreatePipelineLayout(device_, &info, nullptr, &layout),
                  "vkCreatePipelineLayout");
        return layout;
    }

    /**
     * Pipeline whose workgroup width comes from specialization constant 0. One SPIR-V, two
     * pipelines (64 and 128 lanes), so the lane-count A/B compares identical code.
     */
    VkPipeline makePipelineWithLanes(VkShaderModule module, VkPipelineLayout layout,
                                     uint32_t lanes) {
        VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo spec{};
        spec.mapEntryCount = 1;
        spec.pMapEntries = &entry;
        spec.dataSize = sizeof(uint32_t);
        spec.pData = &lanes;
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &spec;
        info.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        requireVk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                           &pipeline),
                  "vkCreateComputePipelines(specialised)");
        return pipeline;
    }

    VkPipeline makePipeline(VkShaderModule module, VkPipelineLayout layout) {
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        requireVk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                           &pipeline),
                  "vkCreateComputePipelines");
        return pipeline;
    }

    void createCommands() {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = queueFamilyIndex_;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        requireVk(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_),
                  "vkCreateCommandPool");
        VkCommandBufferAllocateInfo allocate{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = commandPool_;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        requireVk(vkAllocateCommandBuffers(device_, &allocate, &commandBuffer_),
                  "vkAllocateCommandBuffers");
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        requireVk(vkCreateFence(device_, &fenceInfo, nullptr, &fence_), "vkCreateFence");
        if (timestampValidBits_ > 0 && properties_.limits.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            // 4, not 2: a fused submit writes top / after-graph / after-spline so the
            // single-submit path still reports the per-stage split, not just a total.
            queryInfo.queryCount = 4;
            if (vkCreateQueryPool(device_, &queryInfo, nullptr, &queryPool_) != VK_SUCCESS) {
                queryPool_ = VK_NULL_HANDLE;
            }
        }
    }

    void writeOne(VkDescriptorSet set, uint32_t binding, const MappedBuffer& b,
                  std::vector<VkDescriptorBufferInfo>& infos,
                  std::vector<VkWriteDescriptorSet>& writes) {
        infos.push_back({b.buffer, 0, VK_WHOLE_SIZE});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes.push_back(w);
    }

    /**
     * Splits `items` into a 2-D workgroup grid. The X extent is capped at the Vulkan
     * portability floor of 65535 even where the driver allows more, so the wrap path is
     * deterministic and exercised on every device rather than only on the ones that need it.
     */
    Grid2D grid2d(uint32_t items, uint32_t localSize) {
        if (items == 0 || localSize == 0) {
            throw std::runtime_error("empty dispatch requested");
        }
        const uint32_t groups = 1u + (items - 1u) / localSize;
        const uint32_t usableX =
            std::min(properties_.limits.maxComputeWorkGroupCount[0], 65535u);
        const uint32_t y = 1u + (groups - 1u) / usableX;
        if (y > properties_.limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("dispatch exceeds the 2-D workgroup limit");
        }
        const uint32_t x = 1u + (groups - 1u) / y;
        return Grid2D{x, y, x};
    }

    /** One workgroup per node -- the shape both spline kernels are dispatched with. */
    Grid2D splineGrid(uint32_t nodeCount) { return grid2d(nodeCount, 1u); }

    void writeBlockDescriptors(bool online) {
        std::vector<VkDescriptorBufferInfo> infos;
        std::vector<VkWriteDescriptorSet> writes;
        infos.reserve(kBlockBindingTotal);
        writes.reserve(kBlockBindingTotal);

        // conv2: same pipeline as conv1, different input, table, root and output.
        writeOne(splineLutSet2_, 0, nodeA_, infos, writes);
        writeOne(splineLutSet2_, 1, nodePos_, infos, writes);
        writeOne(splineLutSet2_, 2, edges_, infos, writes);
        writeOne(splineLutSet2_, 3, counts_, infos, writes);
        writeOne(splineLutSet2_, 4, offsetLut2_, infos, writes);
        writeOne(splineLutSet2_, 5, rootWeight2_, infos, writes);
        writeOne(splineLutSet2_, 6, nodeB_, infos, writes);

        // Same buffers through the ONLINE kernel, for layers that have no static table.
        writeOne(splineOnlineSet2_, 0, nodeA_, infos, writes);
        writeOne(splineOnlineSet2_, 1, nodePos_, infos, writes);
        writeOne(splineOnlineSet2_, 2, edges_, infos, writes);
        writeOne(splineOnlineSet2_, 3, counts_, infos, writes);
        writeOne(splineOnlineSet2_, 4, splineWeight2_, infos, writes);
        writeOne(splineOnlineSet2_, 5, rootWeight2_, infos, writes);
        writeOne(splineOnlineSet2_, 6, nodeB_, infos, writes);

        // conv1 writes nodeOut_; BN+ReLU consumes it and writes nodeA_, which frees nodeOut_
        // to receive the block's final output.
        writeOne(bnReluSet_, 0, nodeOut_, infos, writes);
        writeOne(bnReluSet_, 1, bn1_, infos, writes);
        writeOne(bnReluSet_, 2, nodeA_, infos, writes);

        writeOne(blockEpilogueSet_, 0, nodeB_, infos, writes);
        writeOne(blockEpilogueSet_, 1, nodeIn_, infos, writes);   // the BLOCK's own input
        writeOne(blockEpilogueSet_, 2, skipWeight_, infos, writes);
        writeOne(blockEpilogueSet_, 3, bn2_, infos, writes);
        writeOne(blockEpilogueSet_, 4, bnSkip_, infos, writes);
        writeOne(blockEpilogueSet_, 5, nodeOut_, infos, writes);

        // Fused conv1: nodeIn_ -> nodeA_ with BN1+ReLU in the lane. The skip-only bindings
        // must still point at something valid; they are not read when tail == 1.
        writeOne(splineFusedSet1_, 0, nodeIn_, infos, writes);
        writeOne(splineFusedSet1_, 1, nodePos_, infos, writes);
        writeOne(splineFusedSet1_, 2, edges_, infos, writes);
        writeOne(splineFusedSet1_, 3, counts_, infos, writes);
        writeOne(splineFusedSet1_, 4, online ? splineWeight_ : offsetLut_, infos, writes);
        writeOne(splineFusedSet1_, 5, online ? rootWeight_ : rootWeightT_, infos, writes);
        writeOne(splineFusedSet1_, 6, nodeA_, infos, writes);
        writeOne(splineFusedSet1_, 7, bn1_, infos, writes);
        writeOne(splineFusedSet1_, 8, bnSkip_, infos, writes);
        writeOne(splineFusedSet1_, 9, online ? skipWeight_ : skipWeightT_, infos, writes);
        writeOne(splineFusedSet1_, 10, nodeIn_, infos, writes);
        // Fused conv2: nodeA_ -> nodeOut_ with BN2 + skip(BN_skip(W_skipT . x0)) + ReLU.
        writeOne(splineFusedSet2_, 0, nodeA_, infos, writes);
        writeOne(splineFusedSet2_, 1, nodePos_, infos, writes);
        writeOne(splineFusedSet2_, 2, edges_, infos, writes);
        writeOne(splineFusedSet2_, 3, counts_, infos, writes);
        writeOne(splineFusedSet2_, 4, online ? splineWeight2_ : offsetLut2_, infos, writes);
        writeOne(splineFusedSet2_, 5, online ? rootWeight2_ : rootWeight2T_, infos, writes);
        writeOne(splineFusedSet2_, 6, nodeOut_, infos, writes);
        writeOne(splineFusedSet2_, 7, bn2_, infos, writes);
        writeOne(splineFusedSet2_, 8, bnSkip_, infos, writes);
        writeOne(splineFusedSet2_, 9, online ? skipWeight_ : skipWeightT_, infos, writes);
        writeOne(splineFusedSet2_, 10, nodeIn_, infos, writes);

        for (size_t i = 0; i < writes.size(); ++i) writes[i].pBufferInfo = &infos[i];
        updateDescriptors(static_cast<uint32_t>(writes.size()), writes.data());
    }

    /**
     * Records the whole block into one command buffer: graph, conv1, BN+ReLU, conv2,
     * epilogue. Every stage reads what the previous one wrote, so each pair is separated by
     * a shader-write -> shader-read barrier; without them the dispatches may overlap and the
     * failure is a rare wrong answer under load rather than a crash.
     */
    /** conv1 (online) -> BN+ReLU [-> conv2 (online) -> skip epilogue], one submit. */
    void dispatchOnlineLayer(const SplinePush& conv1Push, const Grid2D& convGrid,
                             const BnReluPush& bnPush, const Grid2D& elemGrid,
                             const SplinePush& conv2Push,
                             const BlockEpiloguePush& epiloguePush, const Grid2D& nodeGrid,
                             bool withEpilogue) {
        const bool specializedLayer2 = layer2Mode_ != 0u && withEpilogue &&
            conv1Push.inChannels == 82u && conv1Push.outChannels == 64u && conv1Push.kernelSize == 5u &&
            conv2Push.inChannels == 64u && conv2Push.outChannels == 64u && conv2Push.kernelSize == 5u;
        const bool rootTransposed = specializedLayer2 && layer2Mode_ == 7u;
        const bool firstOnlyFused = specializedLayer2 && layer2Mode_ == 5u;
        const bool secondOnlyFused = specializedLayer2 && layer2Mode_ == 6u;
        const uint32_t variant = specializedLayer2 && layer2Mode_ <= 4u ? (layer2Mode_ - 1u) * 2u : 0u;
        const bool fusedLayer2 = specializedLayer2 && layer2Mode_ == 3u;
        if (specializedLayer2) ++followThroughUsage_[rootTransposed ? 11u : secondOnlyFused ? 9u : firstOnlyFused ? 8u : layer2Mode_ == 4u ? 6u : fusedLayer2 ? 4u : layer2Mode_];
        const Grid2D layerGrid = specializedLayer2 && layer2Mode_ == 2u ?
            packedGrid(conv1Push.nodeCount, 64u, 128u) :
            specializedLayer2 && layer2Mode_ == 4u ? packedGrid(conv1Push.nodeCount, 16u, 64u) : convGrid;
        // Reuse the already compiled packed epilogue for the online deep layers.
        // Only the lane-to-(node,channel) mapping changes; each output keeps the same
        // serial skip accumulation and BN/add/ReLU sequence as the legacy kernel.
        const bool packedEpilogue = withEpilogue && deepPackedEpilogueLanes_ != 0;
        Grid2D packedEpilogueGrid{};
        BlockEpiloguePackedPush packedEpiloguePush{};
        if (packedEpilogue) {
            packedEpilogueGrid = packedGrid(epiloguePush.nodeCount,
                                            epiloguePush.channels, deepPackedEpilogueLanes_);
            packedEpiloguePush = BlockEpiloguePackedPush{
                epiloguePush.nodeCount, epiloguePush.channels, epiloguePush.origChannels,
                epiloguePush.epsBits, packedEpilogueGrid.perRow,
                deepPackedEpilogueLanes_ / epiloguePush.channels};
        }
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 4);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                queryPool_, 0);
        }
        beginDetailedKernelRecording(withEpilogue ? 4 : 5, conv1Push.nodeCount);
        VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        auto barrier = [&]() {
            vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0,
                                 nullptr, 0, nullptr);
        };
        auto record = [&](int64_t kernelId, VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
                          const void* push, uint32_t pushSize, uint32_t x, uint32_t y) {
            const int segment = recordDetailedKernelStart(kernelId);
            vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                    1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               pushSize, push);
            const bool sparse=onlineRowDispatch_ && withEpilogue &&
                (kernelId==2 || kernelId==3 || kernelId==4 || kernelId==7);
            if(sparse) {
                if(y!=1)throw std::runtime_error("row dispatch expects one grid row");
                const bool first=kernelId==2 || kernelId==3;
                const auto& dirty=first?onlineDirty1_:onlineDirty2_;
                for(uint32_t b=0;b<dirty.size();) {
                    if(!dirty[b]) { ++b; continue; }
                    uint32_t e=b+1;while(e<dirty.size() && dirty[e])++e;
                    // All selected kernels use one workgroup per 64-channel node.
                    // base Y stays zero, so NumWorkGroups.x does not change row identity.
                    onlineDispatchBase_(commandBuffer_,b,0,0,e-b,1,1);
                    if(kernelId!=3) {
                        onlineRowStats_[first?3:4]+=e-b;
                        onlineRowStats_[first?5:6]++;
                    }
                    b=e;
                }
            } else vkCmdDispatch(commandBuffer_, x, y, 1);
            recordDetailedKernelEnd(segment);
        };
        if (fusedLayer2 || firstOnlyFused) {
            const OnlineFusedPush p1{conv1Push, bnPush.epsBits};
            record(6, layer2Pipelines_[4], splineLutFusedPipelineLayout_, splineFusedSet1_,
                   &p1, sizeof(p1), layerGrid.x, layerGrid.y);
        } else if (rootTransposed) {
            record(2, layer2Pipelines_[8], splinePipelineLayout_, splineRootTransposedSet_,
                   &conv1Push, sizeof(conv1Push), layerGrid.x, layerGrid.y);
        } else {
            record(2, specializedLayer2 && !secondOnlyFused ? layer2Pipelines_[variant] : splinePipeline_,
                   splinePipelineLayout_, splineSet_, &conv1Push, sizeof(conv1Push), layerGrid.x, layerGrid.y);
        }
        barrier();
        if (queryPool_ != VK_NULL_HANDLE)
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 1);
        if (!fusedLayer2 && !firstOnlyFused) {
            record(3, bnReluPipeline_, bnReluPipelineLayout_, bnReluSet_, &bnPush, sizeof(bnPush),
                   elemGrid.x, elemGrid.y);
            barrier();
        }
        if (withEpilogue) {
            if (fusedLayer2 || secondOnlyFused) {
                const OnlineFusedPush p2{conv2Push, epiloguePush.epsBits};
                record(7, layer2Pipelines_[5], splineLutFusedPipelineLayout_, splineFusedSet2_,
                       &p2, sizeof(p2), layerGrid.x, layerGrid.y);
            } else {
                record(4, specializedLayer2 && !firstOnlyFused && !rootTransposed ? layer2Pipelines_[variant + 1u] : splinePipeline_,
                       splinePipelineLayout_, splineOnlineSet2_, &conv2Push, sizeof(conv2Push), layerGrid.x, layerGrid.y);
            }
            barrier();
            if (queryPool_ != VK_NULL_HANDLE)
                vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 2);
            if (!fusedLayer2 && !secondOnlyFused) {
                if (packedEpilogue) {
                    record(5, packedEpiloguePipeline(deepPackedEpilogueLanes_),
                           blockEpiloguePackedPipelineLayout_, blockEpilogueSet_,
                           &packedEpiloguePush, sizeof(packedEpiloguePush),
                           packedEpilogueGrid.x, packedEpilogueGrid.y);
                } else {
                    record(5, blockEpiloguePipeline_, blockEpiloguePipelineLayout_, blockEpilogueSet_,
                           &epiloguePush, sizeof(epiloguePush), nodeGrid.x, nodeGrid.y);
                }
            }
        } else if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 2);
        }
        VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &toHost, 0, nullptr, 0, nullptr);
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 3);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences");
        blockTiming_.gpuCommandNs = readGpuNanos(0, 3);
        graphTiming_.gpuCommandNs = readGpuNanos(0, 1);     // here: conv1 alone
        splineTiming_.gpuCommandNs = readGpuNanos(1, 2);    // bn+relu (+ conv2)
        finishDetailedKernelRecording();
    }

    void dispatchBlock1(const GraphPush& graphPush, uint32_t graphGroupsX,
                        const SplineLutPush& conv1Push, const Grid2D& convGrid,
                        const BnReluPush& bnPush, const Grid2D& elemGrid,
                        const SplineLutPush& conv2Push,
                        const BlockEpiloguePush& epiloguePush, const Grid2D& nodeGrid,
                        uint32_t packedLanes, bool fused = false, bool imagePreparation = false) {
        // Packed dispatch reuses the same descriptor sets; only push block and grid change.
        const bool packed = packedLanes != 0u;
        // Only the fused block1 path opts into independent group widths. Legacy packed
        // and unpacked APIs retain their requested geometry; deep layers are unaffected.
        const uint32_t conv1Lanes = fused && block1Conv1Lanes_ != 0u ? block1Conv1Lanes_ : packedLanes;
        const uint32_t conv2Lanes = fused && block1Conv2Lanes_ != 0u ? block1Conv2Lanes_ : packedLanes;
        const SplineLutFusedPush f1{conv1Push.nodeCount,  conv1Push.inChannels,
                                    conv1Push.outChannels, conv1Push.radius,
                                    conv1Push.maxNeighbors, conv1Push.edgeStride,
                                    conv1Push.widthBits,   conv1Push.heightBits,
                                    0u, packed ? conv1Lanes / conv1Push.outChannels : 1u,
                                    epiloguePush.epsBits, 1u, epiloguePush.origChannels, graphPush.baseNode};
        const SplineLutFusedPush f2{conv2Push.nodeCount,  conv2Push.inChannels,
                                    conv2Push.outChannels, conv2Push.radius,
                                    conv2Push.maxNeighbors, conv2Push.edgeStride,
                                    conv2Push.widthBits,   conv2Push.heightBits,
                                    0u, packed ? conv2Lanes / conv2Push.outChannels : 1u,
                                    epiloguePush.epsBits, 2u, epiloguePush.origChannels, graphPush.baseNode};
        const Grid2D g1 = packed ? packedGrid(std::max(1u, conv1Push.nodeCount - graphPush.baseNode), conv1Push.outChannels,
                                              conv1Lanes)
                                 : convGrid;
        const Grid2D g2 = packed ? packedGrid(std::max(1u, conv2Push.nodeCount - graphPush.baseNode), conv2Push.outChannels,
                                              conv2Lanes)
                                 : convGrid;
        const Grid2D ge = packed ? packedGrid(epiloguePush.nodeCount, epiloguePush.channels,
                                              packedLanes)
                                 : nodeGrid;
        const SplineLutPackedPush p1{conv1Push.nodeCount,  conv1Push.inChannels,
                                     conv1Push.outChannels, conv1Push.radius,
                                     conv1Push.maxNeighbors, conv1Push.edgeStride,
                                     conv1Push.widthBits,   conv1Push.heightBits,
                                     g1.perRow, packed ? packedLanes / conv1Push.outChannels : 1u};
        const SplineLutPackedPush p2{conv2Push.nodeCount,  conv2Push.inChannels,
                                     conv2Push.outChannels, conv2Push.radius,
                                     conv2Push.maxNeighbors, conv2Push.edgeStride,
                                     conv2Push.widthBits,   conv2Push.heightBits,
                                     g2.perRow, packed ? packedLanes / conv2Push.outChannels : 1u};
        const BlockEpiloguePackedPush pe{epiloguePush.nodeCount, epiloguePush.channels,
                                         epiloguePush.origChannels, epiloguePush.epsBits,
                                         ge.perRow,
                                         packed ? packedLanes / epiloguePush.channels : 1u};
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        if (nodeIn_.deviceLocal) {
            // Device-local mode: inputs arrive by copy, the edge sentinel is laid down by a
            // fill, and the kernels wait on a transfer -> compute barrier. The GPU timestamp
            // window below starts AFTER this, so the kernel timing is comparable across
            // modes; the copies show up in dispatch wall time instead.
            const VkDeviceSize inBytes =
                static_cast<VkDeviceSize>(graphPush.eventCount) * inChannels_ * sizeof(float);
            const VkDeviceSize posBytes =
                static_cast<VkDeviceSize>(graphPush.eventCount) * 3 * sizeof(float);
            VkBufferCopy inRegion{0, 0, inBytes};
            VkBufferCopy posRegion{inBytes, 0, posBytes};
            vkCmdCopyBuffer(commandBuffer_, staging_.buffer, nodeIn_.buffer, 1, &inRegion);
            vkCmdCopyBuffer(commandBuffer_, staging_.buffer, nodePos_.buffer, 1, &posRegion);
            vkCmdFillBuffer(commandBuffer_, edges_.buffer, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
            VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            upload.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            upload.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &upload, 0,
                                 nullptr, 0, nullptr);
        }
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 4);
            // BOTTOM_OF_PIPE, not TOP: a TOP_OF_PIPE stamp latches as soon as earlier
            // commands have started, so in device-local mode it could be taken while the
            // staging copies and the sentinel fill are still running and the "kernel"
            // window would include them. BOTTOM_OF_PIPE latches once everything recorded
            // before it has completed; with nothing before it (mode 0) the two coincide.
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 0);
        }

        VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        auto barrier = [&]() {
            vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0,
                                 nullptr, 0, nullptr);
        };
        beginDetailedKernelRecording(fused ? 1 : (packed ? 2 : 3), graphPush.eventCount);
        auto record = [&](int64_t kernelId, VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
                          const void* push, uint32_t pushSize, uint32_t x, uint32_t y) {
            const int segment = recordDetailedKernelStart(kernelId);
            vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                                    1, &set, 0, nullptr);
            vkCmdPushConstants(commandBuffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               pushSize, push);
            vkCmdDispatch(commandBuffer_, x, y, 1);
            recordDetailedKernelEnd(segment);
        };

        if (imagePreparation) {
            const auto grid=grid2d(graphPush.eventCount*19u,64u);
            const Block1ImagePush push{graphPush.eventCount,grid.perRow};
            vkCmdBindPipeline(commandBuffer_,VK_PIPELINE_BIND_POINT_COMPUTE,block1ImagePipeline_);
            vkCmdBindDescriptorSets(commandBuffer_,VK_PIPELINE_BIND_POINT_COMPUTE,block1ImagePipelineLayout_,0,1,&block1Image_.set,0,nullptr);
            vkCmdPushConstants(commandBuffer_,block1ImagePipelineLayout_,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),&push);
            vkCmdDispatch(commandBuffer_,grid.x,grid.y,1);
            barrier(); // Complete nodeIn writes before the unchanged graph/conv kernels.
            ++block1ImageCalls_; block1ImageNodes_+=graphPush.eventCount;
        }
        record(1, graphPipelineForRadius(graphPush.radiusInt), graphPipelineLayout_, graphSet_, &graphPush, sizeof(graphPush),
               graphGroupsX, 1u);
        barrier();
        if (fused) {
            // Three dispatches for the whole block: graph, conv1(+BN1+ReLU), conv2(+skip).
            VkPipeline fp1 = conv1Lanes == 128u ? splineLutFused128Pipeline_ : splineLutFusedPipeline_;
            VkPipeline fp2 = conv2Lanes == 128u ? splineLutFused128Pipeline_ : splineLutFusedPipeline_;
            // Constants are valid only for the complete declared shape and tail. All
            // other shapes and lane widths keep their original dynamic shader.
            if (block1StaticChannels_) {
                if (conv1Lanes == 128u && f1.inChannels == 19u && f1.outChannels == 16u &&
                    f1.origChannels == 19u && f1.tail == 1u)
                    fp1 = splineLutFusedStaticConv1Pipeline_;
                if (conv2Lanes == 128u && f2.inChannels == 16u && f2.outChannels == 16u &&
                    f2.origChannels == 19u && f2.tail == 2u)
                    fp2 = splineLutFusedStaticConv2Pipeline_;
            }
            SplineLutFusedPush fa = f1;
            fa.groupsPerRow = g1.perRow;
            record(6, fp1, splineLutFusedPipelineLayout_, splineFusedSet1_, &fa, sizeof(fa),
                   g1.x, g1.y);
            barrier();
            if (queryPool_ != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    queryPool_, 1);
            }
            SplineLutFusedPush fb = f2;
            fb.groupsPerRow = g2.perRow;
            record(7, fp2, splineLutFusedPipelineLayout_, splineFusedSet2_, &fb, sizeof(fb),
                   g2.x, g2.y);
            if (queryPool_ != VK_NULL_HANDLE) {
                barrier();
                vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    queryPool_, 2);
            }
        } else {
        if (packed) {
            record(2, packedConvPipeline(packedLanes), splineLutPackedPipelineLayout_,
                   splineLutSet_, &p1, sizeof(p1), g1.x, g1.y);
        } else {
            record(2, splineLutPipeline_, splineLutPipelineLayout_, splineLutSet_, &conv1Push,
                   sizeof(conv1Push), convGrid.x, convGrid.y);
        }
        barrier();
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 1);
        }
        record(3, bnReluPipeline_, bnReluPipelineLayout_, bnReluSet_, &bnPush, sizeof(bnPush),
               elemGrid.x, elemGrid.y);
        barrier();
        if (packed) {
            record(4, packedConvPipeline(packedLanes), splineLutPackedPipelineLayout_,
                   splineLutSet2_, &p2, sizeof(p2), g2.x, g2.y);
        } else {
            record(4, splineLutPipeline_, splineLutPipelineLayout_, splineLutSet2_, &conv2Push,
                   sizeof(conv2Push), convGrid.x, convGrid.y);
        }
        barrier();
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 2);
        }
        if (packed) {
            record(5, packedEpiloguePipeline(packedLanes), blockEpiloguePackedPipelineLayout_,
                   blockEpilogueSet_, &pe, sizeof(pe), ge.x, ge.y);
        } else {
            record(5, blockEpiloguePipeline_, blockEpiloguePipelineLayout_, blockEpilogueSet_,
                   &epiloguePush, sizeof(epiloguePush), nodeGrid.x, nodeGrid.y);
        }
        }

        VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &toHost, 0, nullptr, 0, nullptr);
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 3);
        }
        if (nodeOut_.deviceLocal) {
            const VkDeviceSize outBytes = static_cast<VkDeviceSize>(epiloguePush.nodeCount) *
                                          epiloguePush.channels * sizeof(float);
            VkBufferCopy region{0, 0, outBytes};
            vkCmdCopyBuffer(commandBuffer_, nodeOut_.buffer, readback_.buffer, 1, &region);
            VkMemoryBarrier down{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            down.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            down.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &down, 0, nullptr, 0,
                                 nullptr);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
        poolPrepareAhead_.compute(2); // noexcept; private CPU snapshots only
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences");
        poolPrepareAhead_.compute(1); // Serial control: identical work after fence
        blockTiming_.gpuCommandNs = readGpuNanos(0, 3);
        graphTiming_.gpuCommandNs = readGpuNanos(0, 1);
        splineTiming_.gpuCommandNs = readGpuNanos(1, 2);
        finishDetailedKernelRecording();
    }

    /**
     * Writes host bytes into a buffer: memcpy+flush when it is mapped, a staging copy
     * through a temporary host-visible buffer when it is device-local. Uploads are rare
     * (weights, tables), so the temporary buffer is created and destroyed per call.
     */
    void writeBuffer(MappedBuffer& dst, const void* data, VkDeviceSize bytes) {
        if (bytes > dst.size) throw std::runtime_error("writeBuffer past the end");
        if (!dst.deviceLocal) {
            std::memcpy(dst.mapped, data, static_cast<size_t>(bytes));
            flush(dst);
            return;
        }
        MappedBuffer staging = createBuffer(bytes);
        try {
            std::memcpy(staging.mapped, data, static_cast<size_t>(bytes));
            flush(staging);
            copyBufferSync(staging, dst, bytes);
        } catch (...) {
            destroyBuffer(staging);
            throw;
        }
        destroyBuffer(staging);
    }

    /** Row-major (rows, cols) -> (cols, rows). Values unchanged, so a kernel that reads
     *  the transposed copy performs the same products in the same order. */
    static std::vector<float> transposed(const float* m, uint32_t rows, uint32_t cols) {
        std::vector<float> t(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c)
                t[static_cast<size_t>(c) * rows + r] = m[static_cast<size_t>(r) * cols + c];
        return t;
    }

    /** One-off vkCmdCopyBuffer, submitted and waited on its own. */
    void copyBufferSync(const MappedBuffer& src, const MappedBuffer& dst, VkDeviceSize bytes) {
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(commandBuffer_, src.buffer, dst.buffer, 1, &region);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit(copy)");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(copy)");
    }

    /** vkCmdFillBuffer on its own submit -- poisoning a device-local buffer. */
    void fillBufferSync(const MappedBuffer& dst, uint32_t value) {
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        vkCmdFillBuffer(commandBuffer_, dst.buffer, 0, VK_WHOLE_SIZE, value);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr,
                             0, nullptr);
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit(fill)");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(fill)");
    }

    void clear(MappedBuffer& buffer, uint64_t elements) {
        const uint64_t capacity = buffer.size / sizeof(uint32_t);
        if (elements > capacity) {
            throw std::runtime_error("clear past the end of a pooling buffer");
        }
        auto* words = static_cast<uint32_t*>(buffer.mapped);
        std::fill(words, words + elements, 0u);
    }

    int64_t runScan(VkDescriptorSet set, uint32_t count, uint32_t totalSlot = 0u) {
        ScanPush push{count, totalSlot};
        // One workgroup, always: the scan shader loops internally. See dagr_scan.comp for
        // why that is adequate here and where it would stop being adequate.
        return dispatch(scanPipeline_, scanPipelineLayout_, set, &push, sizeof(push), 1u, 1u);
    }

    void recordScan(VkDescriptorSet set, uint32_t count, uint32_t totalSlot) {
        ScanPush push{count, totalSlot};
        recordDispatch(scanPipeline_, scanPipelineLayout_, set, &push, sizeof(push), 1u, 1u);
    }

    uint32_t readScanTotal() {
        invalidate(scanTotal_);
        return static_cast<const uint32_t*>(scanTotal_.mapped)[0];
    }

    void throwOnPoolError() {
        invalidate(errorFlag_);
        const uint32_t code = static_cast<const uint32_t*>(errorFlag_.mapped)[0];
        if (code == 0u) return;
        if (code == 1u) throw std::runtime_error("pooling: a negative voxel index");
        if (code == 2u) {
            throw std::runtime_error(
                "pooling: a raw voxel id past the occupancy capacity -- the capacity must "
                "be 1 + sum_d floor(1/size_d)*stride_d, not prod(num_voxels)");
        }
        throw std::runtime_error("pooling: output edge capacity exceeded");
    }

    void writePoolDescriptors() {
        std::vector<VkDescriptorBufferInfo> infos;
        std::vector<VkWriteDescriptorSet> writes;
        infos.reserve(kPoolBindingTotal);
        writes.reserve(kPoolBindingTotal);

        writeOne(poolAssignSet_, 0, nodePos_, infos, writes);
        writeOne(poolAssignSet_, 1, nodeBatch_, infos, writes);
        writeOne(poolAssignSet_, 2, clusterRaw_, infos, writes);
        writeOne(poolAssignSet_, 3, occupancy_, infos, writes);
        writeOne(poolAssignSet_, 4, errorFlag_, infos, writes);

        // Three bindings of the same layout over three different triples, so one scan
        // pipeline serves all three stages without rewriting descriptors between dispatches.
        writeOne(scanVoxelSet_, 0, occupancy_, infos, writes);
        writeOne(scanVoxelSet_, 1, voxelNewId_, infos, writes);
        writeOne(scanVoxelSet_, 2, scanTotal_, infos, writes);
        writeOne(scanCountsSet_, 0, clusterCounts_, infos, writes);
        writeOne(scanCountsSet_, 1, clusterBase_, infos, writes);
        writeOne(scanCountsSet_, 2, scanTotal_, infos, writes);
        writeOne(scanRowsSet_, 0, rowCount_, infos, writes);
        writeOne(scanRowsSet_, 1, rowBase_, infos, writes);
        writeOne(scanRowsSet_, 2, scanTotal_, infos, writes);

        writeOne(poolInvSet_, 0, clusterRaw_, infos, writes);
        writeOne(poolInvSet_, 1, voxelNewId_, infos, writes);
        writeOne(poolInvSet_, 2, inv_, infos, writes);
        writeOne(poolInvSet_, 3, clusterCounts_, infos, writes);

        writeOne(poolMembersSet_, 0, inv_, infos, writes);
        writeOne(poolMembersSet_, 1, clusterBase_, infos, writes);
        writeOne(poolMembersSet_, 2, clusterFill_, infos, writes);
        writeOne(poolMembersSet_, 3, members_, infos, writes);
        writeOne(poolMembersSet_, 4, poolSuffixCounts_, infos, writes);
        writeOne(poolMembersSet_, 5, poolSuffixMembers_, infos, writes);

        // Pooling widens the preceding block with sampled RGB channels (19 -> 80 at
        // pool1). Its independent input allocation preserves the resident graph and
        // the spline descriptors without forcing configure() to destroy/rebuild them.
        writeOne(poolReduceSet_, 0, poolInput_, infos, writes);
        writeOne(poolReduceSet_, 1, nodePos_, infos, writes);
        writeOne(poolReduceSet_, 2, members_, infos, writes);
        writeOne(poolReduceSet_, 3, clusterBase_, infos, writes);
        writeOne(poolReduceSet_, 4, clusterCounts_, infos, writes);
        writeOne(poolReduceSet_, 5, poolX_, infos, writes);
        writeOne(poolReduceSet_, 6, poolPos_, infos, writes);
        writeOne(poolReduceSet_, 7, clusterRaw_, infos, writes);
        writeOne(poolReduceSet_, 8, poolMaxCache_, infos, writes);
        writeOne(poolReduceSet_, 9, poolMaxEpochs_, infos, writes);
        writeOne(poolReduceSet_, 10, poolSuffixMembers_, infos, writes);
        writeOne(poolReduceSet_, 11, poolSuffixCounts_, infos, writes);

        writeOne(poolEdgeFlagSet_, 0, inv_, infos, writes);
        writeOne(poolEdgeFlagSet_, 1, edges_, infos, writes);
        writeOne(poolEdgeFlagSet_, 2, bitmap_, infos, writes);

        writeOne(poolRowCountSet_, 0, bitmap_, infos, writes);
        writeOne(poolRowCountSet_, 1, rowCount_, infos, writes);

        writeOne(poolEmitSet_, 0, bitmap_, infos, writes);
        writeOne(poolEmitSet_, 1, rowBase_, infos, writes);
        writeOne(poolEmitSet_, 2, poolPos_, infos, writes);
        writeOne(poolEmitSet_, 3, poolEdges_, infos, writes);
        writeOne(poolEmitSet_, 4, poolAttr_, infos, writes);
        writeOne(poolEmitSet_, 5, errorFlag_, infos, writes);

        for (size_t i = 0; i < writes.size(); ++i) writes[i].pBufferInfo = &infos[i];
        updateDescriptors(static_cast<uint32_t>(writes.size()), writes.data());
    }

    void writeDescriptors() {
        std::vector<VkDescriptorBufferInfo> infos;
        std::vector<VkWriteDescriptorSet> writes;
        // reserve: the infos vector must not reallocate while pBufferInfo pointers into it
        // are being handed out below
        infos.reserve(kGraphBindingCount + kSplineBindingCount);
        writes.reserve(kGraphBindingCount + kSplineBindingCount);

        writeOne(graphSet_, 0, posInt_, infos, writes);
        writeOne(graphSet_, 1, indices_, infos, writes);
        writeOne(graphSet_, 2, timestamps_, infos, writes);
        writeOne(graphSet_, 3, eventQueue_, infos, writes);
        writeOne(graphSet_, 4, edges_, infos, writes);
        writeOne(graphSet_, 5, counts_, infos, writes);
        writeOne(graphSet_, 6, queueCounts_, infos, writes);

        writeOne(splineSet_, 0, nodeIn_, infos, writes);
        writeOne(splineSet_, 1, nodePos_, infos, writes);
        writeOne(splineSet_, 2, edges_, infos, writes);
        writeOne(splineSet_, 3, counts_, infos, writes);
        writeOne(splineSet_, 4, splineWeight_, infos, writes);
        writeOne(splineSet_, 5, rootWeight_, infos, writes);
        writeOne(splineSet_, 6, nodeOut_, infos, writes);

        writeOne(splineRootTransposedSet_, 0, nodeIn_, infos, writes);
        writeOne(splineRootTransposedSet_, 1, nodePos_, infos, writes);
        writeOne(splineRootTransposedSet_, 2, edges_, infos, writes);
        writeOne(splineRootTransposedSet_, 3, counts_, infos, writes);
        writeOne(splineRootTransposedSet_, 4, splineWeight_, infos, writes);
        writeOne(splineRootTransposedSet_, 5, rootWeightT_, infos, writes);
        writeOne(splineRootTransposedSet_, 6, nodeOut_, infos, writes);

        writeOne(splineLutSet_, 0, nodeIn_, infos, writes);
        writeOne(splineLutSet_, 1, nodePos_, infos, writes);
        writeOne(splineLutSet_, 2, edges_, infos, writes);
        writeOne(splineLutSet_, 3, counts_, infos, writes);
        writeOne(splineLutSet_, 4, offsetLut_, infos, writes);
        writeOne(splineLutSet_, 5, rootWeight_, infos, writes);
        writeOne(splineLutSet_, 6, nodeOut_, infos, writes);

        for (size_t i = 0; i < writes.size(); ++i) writes[i].pBufferInfo = &infos[i];
        updateDescriptors(static_cast<uint32_t>(writes.size()), writes.data());
    }

    /**
     * Recording helpers for stages that used to be one submit per dispatch.
     *
     * A submit plus its fence wait is 0.6-0.8 ms warm on this device, which is why pooling
     * cost 21.8 ms of wall for 1.3 ms of GPU: ten round trips per layer, four layers. These
     * record into the single command buffer instead, so a whole layer is one submit; the
     * dependencies that the fences used to provide become memory barriers.
     */
    void beginRecording() {
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 4);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, 0);
        }
    }

    /** Zeroes the first `elements` words on the GPU, replacing a host memset plus flush. */
    void recordZeroFill(const MappedBuffer& buffer, uint64_t elements) {
        if (elements > buffer.size / sizeof(uint32_t)) {
            throw std::runtime_error("clear past the end of a pooling buffer");
        }
        if (elements == 0) return;
        vkCmdFillBuffer(commandBuffer_, buffer.buffer, 0, elements * sizeof(uint32_t), 0u);
    }

    void recordTransferBarrier() {
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr,
                             0, nullptr);
    }

    /** One dispatch followed by the shader-write dependency the next stage or the host needs. */
    void recordDispatch(VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
                        const void* push, uint32_t pushSize, uint32_t groupsX,
                        uint32_t groupsY = 1u) {
        if (groupsX == 0 || groupsY == 0 ||
            groupsX > properties_.limits.maxComputeWorkGroupCount[0] ||
            groupsY > properties_.limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("invalid Vulkan dispatch dimensions");
        }
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                                &set, 0, nullptr);
        vkCmdPushConstants(commandBuffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize,
                           push);
        vkCmdDispatch(commandBuffer_, groupsX, groupsY, 1);
        // Later kernels both read and write what earlier ones produced (the counts are
        // accumulated with atomics into buffers a fill just zeroed), so the destination mask
        // covers writes as well as reads; HOST_READ covers the readback after the fence.
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }

    int64_t endRecordingAndSubmit() {
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 1);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        return readGpuNanos();
    }

    int64_t dispatch(VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
                     const void* push, uint32_t pushSize, uint32_t groupsX,
                     uint32_t groupsY = 1u) {
        if (groupsX == 0 || groupsY == 0 ||
            groupsX > properties_.limits.maxComputeWorkGroupCount[0] ||
            groupsY > properties_.limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("invalid Vulkan dispatch dimensions");
        }
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 4);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                queryPool_, 0);
        }
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                                &set, 0, nullptr);
        vkCmdPushConstants(commandBuffer_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize,
                           push);
        vkCmdDispatch(commandBuffer_, groupsX, groupsY, 1);

        // A fence supplies execution ordering, but the shader writes still need an
        // explicit memory dependency before either the host reads them or the next compute
        // submission consumes them. Cover both destinations because buildGraph and
        // runSpline intentionally use the same helper.
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 1);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences");
        return readGpuNanos();
    }

    /**
     * Graph construction and layer-1 SplineConv in ONE command buffer and ONE submit.
     *
     * Two separate submits cost two round trips through the driver and two fence waits: on
     * the measured full window the host-side wall time exceeded the summed GPU time by
     * roughly 5 ms, and none of that gap is compute. Recording both dispatches together
     * removes one submit/wait entirely; the graph->spline dependency is expressed as a
     * memory barrier inside the buffer instead of as a fence on the host.
     *
     * The barrier between them is not optional. The spline kernel reads `edges` and
     * `counts`, which the graph kernel writes; without an explicit dependency the two
     * dispatches may overlap, and the failure would be a rare wrong answer under load
     * rather than a crash.
     *
     * Timestamps: 0 = top, 1 = after graph, 2 = after spline. So a fused run still reports
     * the per-stage GPU split, and a cost profile does not have to fall back to the
     * two-submit path to see where the time goes.
     */
    void dispatchFused(const GraphPush& graphPush, uint32_t graphGroupsX,
                       const SplineLutPush& splinePush, uint32_t splineGroupsX,
                       uint32_t splineGroupsY, int64_t* gpuTotalNs, int64_t* gpuGraphNs,
                       int64_t* gpuSplineNs) {
        const uint32_t limitX = properties_.limits.maxComputeWorkGroupCount[0];
        const uint32_t limitY = properties_.limits.maxComputeWorkGroupCount[1];
        if (graphGroupsX == 0 || graphGroupsX > limitX || splineGroupsX == 0 ||
            splineGroupsX > limitX || splineGroupsY == 0 || splineGroupsY > limitY) {
            throw std::runtime_error("invalid Vulkan dispatch dimensions");
        }
        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &begin), "vkBeginCommandBuffer");
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 4);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                queryPool_, 0);
        }

        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                          graphPipelineForRadius(graphPush.radiusInt));
        vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                graphPipelineLayout_, 0, 1, &graphSet_, 0, nullptr);
        vkCmdPushConstants(commandBuffer_, graphPipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(GraphPush), &graphPush);
        vkCmdDispatch(commandBuffer_, graphGroupsX, 1, 1);

        VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0,
                             nullptr, 0, nullptr);
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 1);
        }

        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                          splineLutPipeline_);
        vkCmdBindDescriptorSets(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                splineLutPipelineLayout_, 0, 1, &splineLutSet_, 0, nullptr);
        vkCmdPushConstants(commandBuffer_, splineLutPipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SplineLutPush),
                           &splinePush);
        vkCmdDispatch(commandBuffer_, splineGroupsX, splineGroupsY, 1);

        VkMemoryBarrier toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        toHost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &toHost, 0, nullptr, 0, nullptr);
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                queryPool_, 2);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commandBuffer_;
        requireVk(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
        requireVk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences");

        *gpuTotalNs = readGpuNanos(0, 2);
        *gpuGraphNs = readGpuNanos(0, 1);
        *gpuSplineNs = readGpuNanos(1, 2);
    }

    int64_t timestampDeltaNanos(uint64_t first, uint64_t last) const {
        uint64_t ticks;
        if (timestampValidBits_ >= 64) {
            ticks = last - first;
        } else {
            const uint64_t mask = (1ULL << timestampValidBits_) - 1ULL;
            ticks = (last - first) & mask;
        }
        const double nanos = static_cast<double>(ticks) * properties_.limits.timestampPeriod;
        if (!std::isfinite(nanos) ||
            nanos > static_cast<double>(std::numeric_limits<int64_t>::max())) {
            return std::numeric_limits<int64_t>::max();
        }
        return static_cast<int64_t>(nanos);
    }

    int64_t readGpuNanos(uint32_t first = 0, uint32_t last = 1) {
        if (queryPool_ == VK_NULL_HANDLE) return -1;
        uint64_t timestamps[4]{};
        const uint32_t count = last + 1u;
        requireVk(vkGetQueryPoolResults(device_, queryPool_, 0, count,
                                        count * sizeof(uint64_t), timestamps,
                                        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT),
                  "vkGetQueryPoolResults(DAGr)");
        return timestampDeltaNanos(timestamps[first], timestamps[last]);
    }

    void beginDetailedKernelRecording(int64_t pathId, uint32_t nodes) {
        if (!detailedKernelProfiling_) return;
        auto& v = detailedKernelProfile_.values;
        v[4] = pathId; v[6] = nodes;
        if (kernelQueryPool_ != VK_NULL_HANDLE)
            vkCmdResetQueryPool(commandBuffer_, kernelQueryPool_, 0, DetailedKernelProfile::kQueryCount);
    }
    void recordDetailedKernelExecutionGate(VkPipelineStageFlags destination) {
        // Profile-only execution dependency. ALL_COMMANDS includes the timestamp
        // write operation, even if the implementation latches TOP at a later stage.
        // Empty access scopes add no new availability/visibility requirements; the
        // original memory barriers remain responsible for the actual data hazards.
        vkCmdPipelineBarrier(commandBuffer_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             destination, 0, 0, nullptr, 0, nullptr, 0, nullptr);
    }
    int recordDetailedKernelStart(int64_t kernelId) {
        if (!detailedKernelProfiling_ || kernelQueryPool_ == VK_NULL_HANDLE) return -1;
        auto& v = detailedKernelProfile_.values;
        const auto segment = static_cast<uint32_t>(v[8]);
        if (segment >= DetailedKernelProfile::kMaxSegments)
            throw std::runtime_error("DAGr detailed kernel query capacity exceeded");
        v[DetailedKernelProfile::kHeaderCount + 2 * segment] = kernelId;
        ++v[8];
        // Serialized diagnostic envelope, never production shader active time:
        // drain prior work -> start write -> gate subsequent compute -> dispatch.
        // A timestamp's second scope contains only its write, so a BOTTOM start
        // alone would NOT prevent the following shader from starting too early.
        recordDetailedKernelExecutionGate(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            kernelQueryPool_, 2 * segment);
        recordDetailedKernelExecutionGate(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        return static_cast<int>(segment);
    }
    void recordDetailedKernelEnd(int segment) {
        if (segment < 0) return;
        vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            kernelQueryPool_, 2 * static_cast<uint32_t>(segment) + 1);
        // Keep later compute/transfer work behind this end write as well. This
        // deliberately perturbs scheduling; OFF never records any of these gates.
        recordDetailedKernelExecutionGate(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    void finishDetailedKernelRecording() {
        if (!detailedKernelProfiling_) return;
        auto& v = detailedKernelProfile_.values;
        v[9] = blockTiming_.gpuCommandNs;
        if (kernelQueryPool_ == VK_NULL_HANDLE) { v[2] = 2; return; }
        const auto count = static_cast<uint32_t>(v[8]) * 2;
        uint64_t stamps[DetailedKernelProfile::kQueryCount]{};
        const auto start = std::chrono::steady_clock::now();
        const auto cpuStart = threadCpuNanosForPoolProfile();
        // The original fence already completed; no new fence wait or WAIT_BIT.
        const VkResult result = vkGetQueryPoolResults(device_, kernelQueryPool_, 0, count,
            count * sizeof(uint64_t), stamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        const auto cpuEnd = threadCpuNanosForPoolProfile();
        v[10] = elapsedNanos(start, std::chrono::steady_clock::now());
        v[12] = cpuStart >= 0 && cpuEnd >= cpuStart ? 1 : 0;
        v[11] = v[12] ? cpuEnd - cpuStart : -1;
        if (result != VK_SUCCESS) { v[2] = 3; return; }
        for (uint32_t i = 0; i < count / 2; ++i)
            v[DetailedKernelProfile::kHeaderCount + 2 * i + 1] =
                timestampDeltaNanos(stamps[2 * i], stamps[2 * i + 1]);
        v[2] = 1; // available still remains false until output handling succeeds.
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    bool properties2Enabled_ = false, shaderRteFloat32_ = false;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memoryProperties_{};
    uint32_t queueFamilyIndex_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    VkQueryPool kernelQueryPool_ = VK_NULL_HANDLE;
    bool detailedKernelProfiling_ = false;
    int64_t kernelProfileSequence_ = 0;
    DetailedKernelProfile detailedKernelProfile_{};
    uint32_t timestampValidBits_ = 0;

    VkDescriptorSetLayout graphSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout splineSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet graphSet_ = VK_NULL_HANDLE;
    VkDescriptorSet splineSet_ = VK_NULL_HANDLE;
    VkDescriptorSet splineRootTransposedSet_ = VK_NULL_HANDLE;
    VkShaderModule graphModule_ = VK_NULL_HANDLE;
    VkShaderModule graphSpiral4Module_ = VK_NULL_HANDLE;
    VkShaderModule splineModule_ = VK_NULL_HANDLE;
    VkShaderModule layer2Modules_[9]{};
    VkPipeline layer2Pipelines_[9]{};
    VkShaderModule splineLutModule_ = VK_NULL_HANDLE;
    VkPipelineLayout graphPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout splinePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline graphPipeline_ = VK_NULL_HANDLE;
    VkPipeline graphSpiral4Pipeline_ = VK_NULL_HANDLE;
    VkPipeline splinePipeline_ = VK_NULL_HANDLE;
    VkPipeline splineLutPipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout splineLutPipelineLayout_ = VK_NULL_HANDLE;
    VkShaderModule splineLutPackedModule_ = VK_NULL_HANDLE;
    VkPipelineLayout splineLutPackedPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline splineLutPackedPipeline_ = VK_NULL_HANDLE;
    VkPipeline splineLutPacked128Pipeline_ = VK_NULL_HANDLE;
    VkShaderModule blockEpiloguePackedModule_ = VK_NULL_HANDLE;
    VkPipelineLayout blockEpiloguePackedPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline blockEpiloguePackedPipeline_ = VK_NULL_HANDLE;
    VkPipeline blockEpiloguePacked128Pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout splineFusedSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSet splineFusedSet1_ = VK_NULL_HANDLE;     // conv1 + BN1 + ReLU -> nodeA_
    VkDescriptorSet splineFusedSet2_ = VK_NULL_HANDLE;     // conv2 + skip epilogue -> nodeOut_
    VkShaderModule splineLutFusedModule_ = VK_NULL_HANDLE;
    VkPipelineLayout splineLutFusedPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline splineLutFusedPipeline_ = VK_NULL_HANDLE;
    VkPipeline splineLutFused128Pipeline_ = VK_NULL_HANDLE;
    VkShaderModule splineLutFusedStaticConv1Module_ = VK_NULL_HANDLE;
    VkShaderModule splineLutFusedStaticConv2Module_ = VK_NULL_HANDLE;
    VkPipeline splineLutFusedStaticConv1Pipeline_ = VK_NULL_HANDLE;
    VkPipeline splineLutFusedStaticConv2Pipeline_ = VK_NULL_HANDLE;
    MappedBuffer rootWeightT_{};      // (Cin, Cout) transposed copy for the fused kernel
    MappedBuffer rootWeight2T_{};
    MappedBuffer skipWeightT_{};      // (origChannels, Cout)

    // Pooling: eight pipelines, ten descriptor sets. Declared as a block so the teardown
    // order below can mirror it exactly.
    VkDescriptorSetLayout poolAssignSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout scanSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolInvSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolMembersSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolReduceSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolEdgeFlagSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolRowCountSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolEmitSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSet poolAssignSet_ = VK_NULL_HANDLE;
    VkDescriptorSet scanVoxelSet_ = VK_NULL_HANDLE;
    VkDescriptorSet scanCountsSet_ = VK_NULL_HANDLE;
    VkDescriptorSet scanRowsSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolInvSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolMembersSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolReduceSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolEdgeFlagSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolRowCountSet_ = VK_NULL_HANDLE;
    VkDescriptorSet poolEmitSet_ = VK_NULL_HANDLE;
    VkShaderModule poolAssignModule_ = VK_NULL_HANDLE;
    VkShaderModule scanModule_ = VK_NULL_HANDLE;
    VkShaderModule poolInvModule_ = VK_NULL_HANDLE;
    VkShaderModule poolMembersModule_ = VK_NULL_HANDLE;
    VkShaderModule poolReduceModule_ = VK_NULL_HANDLE;
    VkShaderModule poolEdgeFlagModule_ = VK_NULL_HANDLE;
    VkShaderModule poolRowCountModule_ = VK_NULL_HANDLE;
    VkShaderModule poolEmitModule_ = VK_NULL_HANDLE;
    VkPipelineLayout poolAssignPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout scanPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolInvPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolMembersPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolReducePipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolEdgeFlagPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolRowCountPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout poolEmitPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline poolAssignPipeline_ = VK_NULL_HANDLE;
    VkPipeline scanPipeline_ = VK_NULL_HANDLE;
    VkPipeline poolInvPipeline_ = VK_NULL_HANDLE;
    VkPipeline poolMembersPipeline_ = VK_NULL_HANDLE;
    VkPipeline poolReducePipeline_ = VK_NULL_HANDLE;
    VkPipeline poolEdgeFlagPipeline_ = VK_NULL_HANDLE;
    VkPipeline poolRowCountPipeline_ = VK_NULL_HANDLE;
    VkPipeline poolEmitPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout poolImageSetLayout_ = VK_NULL_HANDLE;
    VkShaderModule poolImageModule_ = VK_NULL_HANDLE;
    VkPipelineLayout poolImagePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline poolImagePipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout block1ImageSetLayout_ = VK_NULL_HANDLE;
    VkShaderModule block1ImageModule_ = VK_NULL_HANDLE;
    VkPipelineLayout block1ImagePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline block1ImagePipeline_ = VK_NULL_HANDLE;
    Block1ImageState block1Image_{};
    int64_t block1ImageCalls_=0, block1ImageNodes_=0, block1ImageUploadBytes_=0;

    VkDescriptorSetLayout bnReluSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout blockEpilogueSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSet splineLutSet2_ = VK_NULL_HANDLE;
    VkDescriptorSet splineOnlineSet2_ = VK_NULL_HANDLE;   // deep layers: conv2 without a table
    VkDescriptorSet bnReluSet_ = VK_NULL_HANDLE;
    VkDescriptorSet blockEpilogueSet_ = VK_NULL_HANDLE;
    VkShaderModule bnReluModule_ = VK_NULL_HANDLE;
    VkShaderModule blockEpilogueModule_ = VK_NULL_HANDLE;
    VkPipelineLayout bnReluPipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout blockEpiloguePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline bnReluPipeline_ = VK_NULL_HANDLE;
    VkPipeline blockEpiloguePipeline_ = VK_NULL_HANDLE;

    MappedBuffer nodeA_{};
    MappedBuffer nodeB_{};
    MappedBuffer offsetLut2_{};
    MappedBuffer splineWeight2_{};   // (K*K, mid, out) for the online conv2 of deep layers
    bool layerOnline_ = false;       // uploadLayerParams (online) vs uploadBlock1Params (LUT)
    MappedBuffer rootWeight2_{};
    MappedBuffer skipWeight_{};
    MappedBuffer bn1_{};
    MappedBuffer bn2_{};
    MappedBuffer bnSkip_{};
    uint32_t midChannels_ = 0;
    uint32_t blockOutChannels_ = 0;
    float bnEps_ = 1e-5f;
    bool blockReady_ = false;
    StageTiming blockTiming_{};
    bool residentBlockFiniteWitness_ = false;
    uint32_t residentBlockNodes_ = 0; // Invalidated by slot selection; not retained per slot.
    StageTiming headTiming_{};

    MappedBuffer queueCounts_{};   // (H*W,) filled depth per pixel, the queue loop bound
    MappedBuffer poolInput_{};
    MappedBuffer nodeBatch_{};
    MappedBuffer clusterRaw_{};
    MappedBuffer occupancy_{};
    MappedBuffer voxelNewId_{};
    MappedBuffer inv_{};
    MappedBuffer clusterCounts_{};
    MappedBuffer clusterBase_{};
    MappedBuffer clusterFill_{};
    MappedBuffer members_{};
    MappedBuffer poolSuffixMembers_{}, poolSuffixCounts_{}, poolMaxCache_{}, poolMaxEpochs_{};
    uint32_t poolMaxEpoch_=0, poolMaxNodes_=0;
    std::array<uint32_t,10> poolMaxKey_{};
    bool poolMaxEnabled_=false;
    std::array<int64_t,5> poolMaxStats_{};
    MappedBuffer bitmap_{};
    MappedBuffer rowCount_{};
    MappedBuffer rowBase_{};
    MappedBuffer poolX_{};
    MappedBuffer poolPos_{};
    MappedBuffer poolEdges_{};
    MappedBuffer poolAttr_{};
    MappedBuffer scanTotal_{};
    MappedBuffer errorFlag_{};
    uint32_t maxClusters_ = 0;
    uint32_t maxPoolNodes_ = 0;
    uint32_t maxChannels_ = 0;
    uint32_t voxelCapacity_ = 0;
    uint32_t maxPoolEdges_ = 0;
    uint32_t bitmapWords_ = 0;
    bool poolConfigured_ = false;
    StageTiming poolTiming_{};
    PoolImageState poolImage_{};
    int64_t poolImageTapsNs_ = 0, poolImageUploadBytes_ = 0;  // Last image call, not per slot.
    int64_t poolImageGpuUsed_ = 0, poolImageFallbackMask_ = 0, poolImageCpuSampleNs_ = 0;
    std::map<int32_t, LayerState> slots_;   // every slot except the current one
    int32_t currentSlot_ = 0;
    int memoryPreference_ = 0;      // 0 = coherent first, 1 = cached first
    uint32_t deepPackedEpilogueLanes_ = 0; // Engine-wide; deliberately absent from SlotState.
    bool graphFixedSpiral4_ = false;
    uint32_t block1Conv1Lanes_ = 0, block1Conv2Lanes_ = 0;
    bool vectorizedBlockValidation_ = false; // Only resident block1's existing finite check.
    bool vectorizedPoolEventValidation_ = false; // Independent, resident pool1 event check only.
    bool block1StaticChannels_ = false; // Exact-shape GPU candidate, engine-wide.
    bool poolTapCacheEnabled_ = false;
    bool vectorizedPoolTaps_ = false;
    bool vectorizedPoolArithmetic_ = false;
    uint32_t layer2Mode_ = 0;
    uint64_t followThroughUsage_[13]{};
    bool residentPoolEvents_ = false;
    bool validatedPoolHandoff_ = false;
    DagrPoolPrepareAhead poolPrepareAhead_;
    dagr_image_gpu::AxisTapCache poolTapCache_;
    bool detailedPoolProfiling_ = false; // Profile only; disabled creates no new clock reads.
    DetailedPoolProfile detailedPoolProfile_{};
    uint32_t lastMemoryType_ = 0;
    // 0 = every buffer host-visible (the port so far); 2 = the block's GPU-side buffers from
    // a DEVICE_LOCAL-only type, with staging for input and readback. Applied at configure().
    int memoryMode_ = 0;
    static constexpr size_t kBufferCacheCount = 96;
    static constexpr VkDeviceSize kBufferCacheBytes = 128ULL * 1024 * 1024;
    bool reuseBuffers_ = false;
    bool poolInputRegions_ = false;  // JNI transport experiment; engine-wide, not slot state.
    bool fusedPoolTapPrepare_ = false; // Equivalent CPU candidate; never restored from a slot.
    bool residentDescriptors_ = false;
#ifdef DAGR_ENABLE_TEST_HOOKS
    bool failNextDescriptorAllocation_ = false;  // Debug-only one-shot fault injection.
#endif
    uint64_t descriptorEpoch_ = 0;
    std::array<VkDescriptorSet, kDescriptorSetCount> sharedDescriptorSets_{};
    std::map<int32_t, DescriptorState> descriptorSlots_;
    uint64_t selectSlotCalls_ = 0, selectSlotSwitches_ = 0, descriptorUpdateCalls_ = 0, descriptorWrites_ = 0;
    int64_t selectSlotNs_ = 0, descriptorUpdateNs_ = 0;
    std::vector<MappedBuffer> bufferCache_;
    VkDeviceSize bufferCacheBytes_ = 0;
    uint64_t bufferCacheHits_ = 0;
    uint64_t bufferAllocations_ = 0;
    MappedBuffer staging_{};        // host-visible: nodeIn then nodePos, per window
    MappedBuffer readback_{};       // host-visible: nodeOut copied out at the end
    VkDescriptorSetLayout splineLutSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSet splineLutSet_ = VK_NULL_HANDLE;
    bool lutUploaded_ = false;
    uint32_t lutRadius_ = 0;
    std::vector<uint32_t> graphSpirv_;
    std::vector<uint32_t> graphSpiral4Spirv_;
    std::vector<uint32_t> splineSpirv_;
    std::vector<uint32_t> layer2Spirv_[9];
    std::vector<uint32_t> splineLutSpirv_;
    std::vector<uint32_t> splineLutPackedSpirv_;
    std::vector<uint32_t> blockEpiloguePackedSpirv_;
    std::vector<uint32_t> splineLutFusedSpirv_;
    std::vector<uint32_t> splineLutFusedStaticConv1Spirv_;
    std::vector<uint32_t> splineLutFusedStaticConv2Spirv_;
    std::vector<uint32_t> poolAssignSpirv_;
    std::vector<uint32_t> scanSpirv_;
    std::vector<uint32_t> poolInvSpirv_;
    std::vector<uint32_t> poolMembersSpirv_;
    std::vector<uint32_t> poolReduceSpirv_;
    std::vector<uint32_t> poolEdgeFlagSpirv_;
    std::vector<uint32_t> poolRowCountSpirv_;
    std::vector<uint32_t> poolEmitSpirv_;
    std::vector<uint32_t> poolImageSpirv_;
    std::vector<uint32_t> block1ImageSpirv_;
    std::vector<uint32_t> bnReluSpirv_;
    std::vector<uint32_t> blockEpilogueSpirv_;

    MappedBuffer posInt_, indices_, timestamps_, eventQueue_, edges_, counts_;
    MappedBuffer nodeIn_, nodePos_, splineWeight_, rootWeight_, nodeOut_;
    MappedBuffer offsetLut_;

    uint32_t maxNodes_ = 0, maxNeighbors_ = 0, queueDepth_ = 0;
    uint32_t height_ = 0, width_ = 0;
    uint32_t inChannels_ = 0, outChannels_ = 0, kernelSize_ = 0, edgeStride_ = 0;
    bool configured_ = false;
    bool weightsUploaded_ = false;
    bool graphBuilt_ = false;
    uint32_t prefixCachedNodes_ = 0;
    std::array<uint32_t, 5> prefixKey_{};
    bool poolImagePrefixEnabled_ = false;
    std::array<int64_t,2> poolImagePrefixStats_{};
    OnlineRowState onlineRowState_;
    bool onlineRowsEnabled_=false, onlineRowDispatch_=false;
    PFN_vkCmdDispatchBase onlineDispatchBase_=nullptr;
    std::vector<uint8_t> onlineDirty1_,onlineDirty2_;
    std::array<int64_t,8> onlineRowStats_{};
    bool prefixEnabled_ = false;
    std::array<int64_t, 3> prefixStats_{};
    uint32_t graphNodeCount_ = 0;
    StageTiming graphTiming_{};
    StageTiming splineTiming_{};
    StageTiming fusedTiming_{};
};

DagrEngine* g_engine = nullptr;
jobject g_residentAssetsOwner = nullptr;
std::string g_lastError;
std::mutex g_mutex;
uint64_t g_engineMutationEpoch=1;

void requireArrayLength(JNIEnv* env, jarray array, uint64_t minimum, const char* name) {
    if (array == nullptr) throw std::runtime_error(std::string(name) + " is null");
    if (minimum > static_cast<uint64_t>(std::numeric_limits<jsize>::max()) ||
        static_cast<uint64_t>(env->GetArrayLength(array)) < minimum) {
        throw std::runtime_error(std::string(name) + " is shorter than required");
    }
}

class ScopedFloatArray {
public:
    ScopedFloatArray(JNIEnv* env, jfloatArray array, bool optional = false,
                     DetailedPoolProfile* outputProfile = nullptr)
        : env_(env), array_(array), outputProfile_(outputProfile) {
        if (array_ == nullptr) {
            if (!optional) throw std::runtime_error("required float array is null");
            return;
        }
        OptionalPoolPhase acquire(outputProfile_, 3);
        data_ = env_->GetFloatArrayElements(array_, nullptr);
        if (data_ == nullptr) throw std::runtime_error("GetFloatArrayElements failed");
    }
    ~ScopedFloatArray() {
        if (data_ != nullptr) {
            OptionalPoolPhase release(outputProfile_, 4);
            env_->ReleaseFloatArrayElements(array_, data_, releaseMode_);
        }
    }
    jfloat* get() const { return data_; }
    void commit() { releaseMode_ = 0; }

private:
    JNIEnv* env_;
    jfloatArray array_;
    jfloat* data_ = nullptr;
    jint releaseMode_ = JNI_ABORT;
    DetailedPoolProfile* outputProfile_;
};

class ScopedIntArray {
public:
    ScopedIntArray(JNIEnv* env, jintArray array, bool optional = false,
                   DetailedPoolProfile* outputProfile = nullptr)
        : env_(env), array_(array), outputProfile_(outputProfile) {
        if (array_ == nullptr) {
            if (!optional) throw std::runtime_error("required int array is null");
            return;
        }
        OptionalPoolPhase acquire(outputProfile_, 3);
        data_ = env_->GetIntArrayElements(array_, nullptr);
        if (data_ == nullptr) throw std::runtime_error("GetIntArrayElements failed");
    }
    ~ScopedIntArray() {
        if (data_ != nullptr) {
            OptionalPoolPhase release(outputProfile_, 4);
            env_->ReleaseIntArrayElements(array_, data_, releaseMode_);
        }
    }
    jint* get() const { return data_; }
    void commit() { releaseMode_ = 0; }

private:
    JNIEnv* env_;
    jintArray array_;
    jint* data_ = nullptr;
    jint releaseMode_ = JNI_ABORT;
    DetailedPoolProfile* outputProfile_;
};

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_create(JNIEnv* env, jobject, jobject assetManager) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        delete g_engine;
        g_engine = nullptr;
        if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}
        AAssetManager* assets = AAssetManager_fromJava(env, assetManager);
        if (assets == nullptr) throw std::runtime_error("null AAssetManager");
        g_residentAssetsOwner=env->NewGlobalRef(assetManager);
        if(!g_residentAssetsOwner)throw std::runtime_error("resident assets owner allocation");
        g_engine = new DagrEngine(assets);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_destroy(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    delete g_engine;
    g_engine = nullptr;
    if(g_residentAssetsOwner){env->DeleteGlobalRef(g_residentAssetsOwner);g_residentAssetsOwner=nullptr;}
    g_lastError.clear();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handyevent_DagrGraphNative_lastError(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    return env->NewStringUTF(g_lastError.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handyevent_DagrGraphNative_deviceName(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    return env->NewStringUTF(g_engine != nullptr ? g_engine->deviceName() : "");
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_configure(
    JNIEnv*, jobject, jint maxNodes, jint maxNeighbors, jint queueDepth, jint height,
    jint width, jint inChannels, jint outChannels, jint kernelSize) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (maxNodes <= 0 || maxNeighbors <= 0 || queueDepth <= 0 || height <= 0 ||
            width <= 0 || inChannels <= 0 || outChannels <= 0 || kernelSize < 2) {
            throw std::runtime_error("invalid non-positive DAGr configuration");
        }
        g_engine->configure(static_cast<uint32_t>(maxNodes),
                            static_cast<uint32_t>(maxNeighbors),
                            static_cast<uint32_t>(queueDepth),
                            static_cast<uint32_t>(height), static_cast<uint32_t>(width),
                            static_cast<uint32_t>(inChannels),
                            static_cast<uint32_t>(outChannels),
                            static_cast<uint32_t>(kernelSize));
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_uploadOffsetLut(JNIEnv* env, jobject,
                                                            jfloatArray lut, jint radius) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (radius < 0) throw std::runtime_error("radius must be non-negative");
        const uint32_t r = static_cast<uint32_t>(radius);
        requireArrayLength(env, lut, g_engine->offsetLutElements(r), "offsetLut");
        ScopedFloatArray l(env, lut);
        g_engine->uploadOffsetLut(l.get(), r);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runSplineLut(JNIEnv* env, jobject,
                                                         jfloatArray nodeIn,
                                                         jfloatArray nodePos,
                                                         jint nodeCount, jfloat width,
                                                         jfloat height, jint radius,
                                                         jfloatArray out, jint packedLanes) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || radius < 0) {
            throw std::runtime_error("nodeCount must be positive and radius non-negative");
        }
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        requireArrayLength(env, nodeIn, g_engine->nodeInputElements(n), "nodeIn");
        requireArrayLength(env, nodePos, 3ull * n, "nodePos");
        requireArrayLength(env, out, g_engine->nodeOutputElements(n), "out");
        ScopedFloatArray xi(env, nodeIn);
        ScopedFloatArray pi(env, nodePos);
        ScopedFloatArray oo(env, out);
        g_engine->runSplineLut(xi.get(), pi.get(), n, width, height,
                               static_cast<uint32_t>(radius), oo.get(),
                               packedLanes < 0 ? 0u : static_cast<uint32_t>(packedLanes));
        // Release mode defaults to JNI_ABORT, which DISCARDS the writes; commit() is what
        // makes the results visible to Kotlin. Omitting it returns an all-zero array and
        // looks exactly like a GPU that computed nothing.
        oo.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_uploadWeights(JNIEnv* env, jobject,
                                                          jfloatArray spline,
                                                          jfloatArray root) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        requireArrayLength(env, spline, g_engine->splineWeightElements(), "spline");
        requireArrayLength(env, root, g_engine->rootWeightElements(), "root");
        ScopedFloatArray s(env, spline);
        ScopedFloatArray r(env, root);
        g_engine->uploadWeights(s.get(), r.get());
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_buildGraph(JNIEnv* env, jobject,
                                                       jintArray posInt, jint nodeCount,
                                                       jint radiusInt, jint deltaTus) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || radiusInt < 0 || deltaTus < 0) {
            throw std::runtime_error("invalid graph scalar argument");
        }
        requireArrayLength(env, posInt, static_cast<uint64_t>(nodeCount) * 3u, "posInt");
        ScopedIntArray p(env, posInt);
        g_engine->buildGraph(reinterpret_cast<const int32_t*>(p.get()),
                             static_cast<uint32_t>(nodeCount),
                             static_cast<uint32_t>(radiusInt),
                             static_cast<uint32_t>(deltaTus));
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_uploadGraph(JNIEnv* env, jobject,
                                                        jintArray edgeIndex,
                                                        jint edgeCount, jint nodeCount) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (edgeCount < 0 || nodeCount <= 0) {
            throw std::runtime_error("invalid uploadGraph scalar argument");
        }
        requireArrayLength(env, edgeIndex, static_cast<uint64_t>(edgeCount) * 2u,
                           "edgeIndex");
        ScopedIntArray edges(env, edgeIndex);
        g_engine->uploadGraph(reinterpret_cast<const int32_t*>(edges.get()),
                              static_cast<uint32_t>(edgeCount),
                              static_cast<uint32_t>(nodeCount));
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_copyGraphRaw(JNIEnv* env, jobject, jint nodeCount,
                                                        jintArray edgesOut, jintArray countsOut) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        if (nodeCount <= 0) throw std::runtime_error("copyGraphRaw nodeCount must be positive");
        const auto n = static_cast<uint32_t>(nodeCount);
        requireArrayLength(env, edgesOut, g_engine->activeGraphEdgeElements(n), "edgesOut");
        requireArrayLength(env, countsOut, n, "countsOut");
        if (env->IsSameObject(edgesOut, countsOut))
            throw std::runtime_error("copyGraphRaw outputs must not alias");
        ScopedIntArray edges(env, edgesOut);
        ScopedIntArray counts(env, countsOut);
        g_engine->copyGraphRaw(n, reinterpret_cast<int32_t*>(edges.get()),
                              reinterpret_cast<uint32_t*>(counts.get()));
        edges.commit();
        counts.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runSpline(JNIEnv* env, jobject,
                                                      jfloatArray nodeIn,
                                                      jfloatArray nodePos, jint nodeCount,
                                                      jfloat maxValue, jfloatArray out,
                                                      jintArray edgesOut,
                                                      jintArray countsOut) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || !std::isfinite(maxValue) || maxValue <= 0.0f) {
            throw std::runtime_error("invalid runSpline scalar argument");
        }
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        requireArrayLength(env, nodeIn, g_engine->nodeInputElements(n), "nodeIn");
        requireArrayLength(env, nodePos, g_engine->nodePositionElements(n), "nodePos");
        requireArrayLength(env, out, g_engine->nodeOutputElements(n), "out");
        if (edgesOut != nullptr) {
            requireArrayLength(env, edgesOut, g_engine->debugEdgeElements(), "edgesOut");
        }
        if (countsOut != nullptr) {
            requireArrayLength(env, countsOut, n, "countsOut");
        }

        ScopedFloatArray xi(env, nodeIn);
        ScopedFloatArray pi(env, nodePos);
        ScopedFloatArray oo(env, out);
        ScopedIntArray eo(env, edgesOut, true);
        ScopedIntArray co(env, countsOut, true);
        g_engine->runSpline(xi.get(), pi.get(), n, maxValue, oo.get(),
                            reinterpret_cast<int32_t*>(eo.get()),
                            reinterpret_cast<uint32_t*>(co.get()));
        oo.commit();
        if (eo.get() != nullptr) eo.commit();
        if (co.get() != nullptr) co.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_uploadBlock1Params(
    JNIEnv* env, jobject, jfloatArray lutConv2, jfloatArray rootConv2,
    jfloatArray skipWeight, jfloatArray bn1, jfloatArray bn2, jfloatArray bnSkip,
    jint radius, jint midChannels, jint outChannels, jfloat eps) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (radius < 0 || midChannels <= 0 || outChannels <= 0) {
            throw std::runtime_error("uploadBlock1Params received an invalid dimension");
        }
        const uint64_t side = 2ull * static_cast<uint32_t>(radius) + 1ull;
        const uint64_t mid = static_cast<uint32_t>(midChannels);
        const uint64_t outc = static_cast<uint32_t>(outChannels);
        requireArrayLength(env, lutConv2, side * side * mid * outc, "lutConv2");
        requireArrayLength(env, rootConv2, outc * mid, "rootConv2");
        // The skip weight is (outChannels, the BLOCK's input width), and only the engine
        // knows that width -- it comes from configure(), not from this call's arguments.
        // Without this check a short array would be memcpy'd past its end.
        requireArrayLength(env, skipWeight, outc * g_engine->blockSkipWidth(), "skipWeight");
        requireArrayLength(env, bn1, 4ull * mid, "bn1");
        requireArrayLength(env, bn2, 4ull * outc, "bn2");
        requireArrayLength(env, bnSkip, 4ull * outc, "bnSkip");
        ScopedFloatArray l2(env, lutConv2);
        ScopedFloatArray r2(env, rootConv2);
        ScopedFloatArray sw(env, skipWeight);
        ScopedFloatArray b1(env, bn1);
        ScopedFloatArray b2(env, bn2);
        ScopedFloatArray bs(env, bnSkip);
        g_engine->uploadBlock1Params(l2.get(), r2.get(), sw.get(), b1.get(), b2.get(),
                                     bs.get(), static_cast<uint32_t>(radius),
                                     static_cast<uint32_t>(midChannels),
                                     static_cast<uint32_t>(outChannels), eps);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_uploadLayerParams(
    JNIEnv* env, jobject, jfloatArray splineW2, jfloatArray rootConv2, jfloatArray skipWeight,
    jfloatArray bn1, jfloatArray bn2, jfloatArray bnSkip, jint midChannels, jint outChannels,
    jfloat eps) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (midChannels <= 0 || outChannels <= 0) {
            throw std::runtime_error("uploadLayerParams received an invalid channel count");
        }
        const uint64_t mid = static_cast<uint32_t>(midChannels);
        const uint64_t outc = static_cast<uint32_t>(outChannels);
        const uint64_t kk = g_engine->kernelSize();
        requireArrayLength(env, splineW2, kk * kk * mid * outc, "splineW2");
        requireArrayLength(env, rootConv2, outc * mid, "rootConv2");
        requireArrayLength(env, skipWeight, outc * g_engine->blockSkipWidth(), "skipWeight");
        requireArrayLength(env, bn1, 4ull * mid, "bn1");
        requireArrayLength(env, bn2, 4ull * outc, "bn2");
        requireArrayLength(env, bnSkip, 4ull * outc, "bnSkip");
        ScopedFloatArray w2(env, splineW2);
        ScopedFloatArray r2(env, rootConv2);
        ScopedFloatArray sw(env, skipWeight);
        ScopedFloatArray b1(env, bn1);
        ScopedFloatArray b2(env, bn2);
        ScopedFloatArray bs(env, bnSkip);
        g_engine->uploadLayerParams(w2.get(), r2.get(), sw.get(), b1.get(), b2.get(),
                                    bs.get(), static_cast<uint32_t>(midChannels),
                                    static_cast<uint32_t>(outChannels), eps);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runLayer(
    JNIEnv* env, jobject, jintArray edgeIndex, jint edgeCount, jfloatArray nodeIn,
    jfloatArray nodePos, jint nodeCount, jfloat maxValue, jboolean convBlockOnly,
    jfloatArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    if (g_engine) g_engine->beginDetailedKernelCall();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || edgeCount < 0) {
            throw std::runtime_error("runLayer received an empty node set or negative edges");
        }
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        const uint32_t e = static_cast<uint32_t>(edgeCount);
        requireArrayLength(env, edgeIndex, 2ull * e, "edgeIndex");
        requireArrayLength(env, nodeIn, g_engine->nodeInputElements(n), "nodeIn");
        requireArrayLength(env, nodePos, 3ull * n, "nodePos");
        requireArrayLength(env, out, static_cast<uint64_t>(n) * g_engine->layerOutChannels(),
                           "out");
        ScopedIntArray ei(env, edgeIndex);
        ScopedFloatArray xi(env, nodeIn);
        ScopedFloatArray pi(env, nodePos);
        ScopedFloatArray oo(env, out);
        if (convBlockOnly == JNI_TRUE) {
            g_engine->runConvBlock(ei.get(), e, xi.get(), pi.get(), n, maxValue, oo.get());
        } else {
            g_engine->runLayer(ei.get(), e, xi.get(), pi.get(), n, maxValue, oo.get());
        }
        oo.commit();
        g_engine->completeDetailedKernelCall(true);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        if (g_engine) g_engine->completeDetailedKernelCall(false);
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runHeadBatch(
    JNIEnv* env, jobject, jintArray slotIds, jintArray edgeIndex, jint edgeCount,
    jfloatArray nodeIn, jfloatArray nodePos, jint nodeCount, jfloat maxValue,
    jfloatArray outStem, jfloatArray outClsConv, jfloatArray outRegConv,
    jfloatArray outClsPred, jfloatArray outRegPred, jfloatArray outObjPred) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || edgeCount < 0)
            throw std::runtime_error("runHeadBatch needs positive nodeCount and nonnegative edges");
        requireArrayLength(env, slotIds, 6, "head slotIds");
        if (env->GetArrayLength(slotIds) != 6)
            throw std::runtime_error("runHeadBatch needs exactly six slotIds");
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        const uint32_t e = static_cast<uint32_t>(edgeCount);
        requireArrayLength(env, edgeIndex, 2ull * e, "head edgeIndex");
        requireArrayLength(env, nodeIn, 64ull * n, "head nodeIn");
        requireArrayLength(env, nodePos, 3ull * n, "head nodePos");
        const std::array<jfloatArray, 6> outArrays{outStem, outClsConv, outRegConv,
                                                outClsPred, outRegPred, outObjPred};
        constexpr std::array<uint32_t, 6> widths{64u, 64u, 64u, 2u, 4u, 1u};
        for (size_t i = 0; i < outArrays.size(); ++i) {
            requireArrayLength(env, outArrays[i], static_cast<uint64_t>(n) * widths[i], "head output");
            if (env->IsSameObject(outArrays[i], nodeIn) || env->IsSameObject(outArrays[i], nodePos))
                throw std::runtime_error("runHeadBatch output must not alias input");
            for (size_t j = 0; j < i; ++j) if (env->IsSameObject(outArrays[i], outArrays[j]))
                throw std::runtime_error("runHeadBatch outputs must be independent arrays");
        }
        ScopedIntArray ids(env, slotIds);
        // N>0,E=0 is a valid isolated graph. Avoid requesting a view of an empty array.
        ScopedIntArray ei(env, e == 0 ? nullptr : edgeIndex, true);
        ScopedFloatArray xi(env, nodeIn), pi(env, nodePos);
        ScopedFloatArray stem(env, outStem), clsConv(env, outClsConv), regConv(env, outRegConv);
        ScopedFloatArray clsPred(env, outClsPred), regPred(env, outRegPred), objPred(env, outObjPred);
        g_engine->runHeadBatch(ids.get(), ei.get(), e, xi.get(), pi.get(), n, maxValue,
                              {stem.get(), clsConv.get(), regConv.get(), clsPred.get(), regPred.get(), objPred.get()});
        // Publish only after the complete fence/readback succeeds. These non-critical views
        // retain the existing JNI semantics without blocking GC across Vulkan execution.
        stem.commit(); clsConv.commit(); regConv.commit();
        clsPred.commit(); regPred.commit(); objPred.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

static jboolean runBlock1Jni(
    JNIEnv* env, jintArray posInt, jfloatArray nodeIn, jfloatArray nodePos,
    jint nodeCount, jint radiusInt, jint deltaTus, jfloat width, jfloat height, jint radius,
    jfloatArray out, jint packedLanes, jboolean fused, bool outputRegions, bool residentOutput = false) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    if (g_engine) g_engine->beginDetailedKernelCall();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || radiusInt < 0 || deltaTus < 0 || radius < 0 || packedLanes < 0) {
            throw std::runtime_error("runBlock1 received a negative or empty argument");
        }
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        requireArrayLength(env, posInt, 3ull * n, "posInt");
        requireArrayLength(env, nodeIn, g_engine->nodeInputElements(n), "nodeIn");
        requireArrayLength(env, nodePos, 3ull * n, "nodePos");
        if (!residentOutput) requireArrayLength(env, out, static_cast<uint64_t>(n) * g_engine->layerOutChannels(), "out");
        ScopedIntArray pp(env, posInt);
        ScopedFloatArray xi(env, nodeIn);
        ScopedFloatArray pi(env, nodePos);
        if (outputRegions && (env->IsSameObject(out,nodeIn) || env->IsSameObject(out,nodePos)))
            throw std::runtime_error("block1 region output must not alias input");
        ScopedFloatArray oo(env, (outputRegions || residentOutput) ? nullptr : out, true);
        g_engine->runBlock1(pp.get(), xi.get(), pi.get(), n,
                            static_cast<uint32_t>(radiusInt),
                            static_cast<uint32_t>(deltaTus), width, height,
                            static_cast<uint32_t>(radius), oo.get(),
                            static_cast<uint32_t>(packedLanes), fused == JNI_TRUE,
                            outputRegions ? env : nullptr, outputRegions ? out : nullptr);
        if (!outputRegions && !residentOutput) oo.commit();
        g_engine->completeDetailedKernelCall(true);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        if (g_engine) g_engine->completeDetailedKernelCall(false);
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runBlock1(
    JNIEnv* env, jobject, jintArray posInt, jfloatArray nodeIn, jfloatArray nodePos,
    jint nodeCount, jint radiusInt, jint deltaTus, jfloat width, jfloat height, jint radius,
    jfloatArray out, jint packedLanes, jboolean fused) {
    return runBlock1Jni(env,posInt,nodeIn,nodePos,nodeCount,radiusInt,deltaTus,width,height,radius,out,packedLanes,fused,false);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runBlock1OutputRegions(
    JNIEnv* env, jobject, jintArray posInt, jfloatArray nodeIn, jfloatArray nodePos,
    jint nodeCount, jint radiusInt, jint deltaTus, jfloat width, jfloat height, jint radius,
    jfloatArray out, jint packedLanes, jboolean fused) {
    return runBlock1Jni(env,posInt,nodeIn,nodePos,nodeCount,radiusInt,deltaTus,width,height,radius,out,packedLanes,fused,true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runBlock1Resident(
    JNIEnv* env, jobject, jintArray posInt, jfloatArray nodeIn, jfloatArray nodePos,
    jint nodeCount, jint radiusInt, jint deltaTus, jfloat width, jfloat height, jint radius,
    jint packedLanes, jboolean fused) {
    return runBlock1Jni(env,posInt,nodeIn,nodePos,nodeCount,radiusInt,deltaTus,width,height,radius,nullptr,packedLanes,fused,false,true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_copyResidentBlock1(JNIEnv* env, jobject, jint n, jfloatArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine || n<=0) throw std::runtime_error("resident block unavailable");
        const float* data=g_engine->residentBlockOutput(static_cast<uint32_t>(n));
        const uint64_t count=static_cast<uint64_t>(n)*g_engine->layerOutChannels();
        requireArrayLength(env,out,count,"out");
        env->SetFloatArrayRegion(out,0,static_cast<jsize>(count),data);
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
    } catch(const std::exception& e) { g_lastError=e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runBlock1Direct(
    JNIEnv* env, jobject, jobject posInt, jobject nodeIn, jfloatArray nodePos,
    jint n, jfloatArray out, jboolean residentOutput) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    if (g_engine) g_engine->beginDetailedKernelCall();
    try {
        if (!g_engine || n<=0 || n>150000 || !posInt || !nodeIn)
            throw std::runtime_error("invalid direct block1 arguments");
        if (g_engine->blockSkipWidth()!=19 || g_engine->layerOutChannels()!=16)
            throw std::runtime_error("direct block1 entry requires the fixed 19-to-16 channel model");
        const auto* pp=static_cast<const int32_t*>(env->GetDirectBufferAddress(posInt));
        const auto* xi=static_cast<const float*>(env->GetDirectBufferAddress(nodeIn));
        if (!pp || !xi || reinterpret_cast<uintptr_t>(pp)%alignof(int32_t) || reinterpret_cast<uintptr_t>(xi)%alignof(float) ||
            env->GetDirectBufferCapacity(posInt)<static_cast<jlong>(n)*3*4 ||
            env->GetDirectBufferCapacity(nodeIn)<static_cast<jlong>(g_engine->nodeInputElements(n))*4)
            throw std::runtime_error("direct block1 input capacity/alignment mismatch");
        requireArrayLength(env,nodePos,static_cast<uint64_t>(n)*3,"nodePos");
        const bool resident=residentOutput==JNI_TRUE;
        if (!resident) requireArrayLength(env,out,static_cast<uint64_t>(n)*g_engine->layerOutChannels(),"out");
        ScopedFloatArray pi(env,nodePos), oo(env,resident ? nullptr : out,true);
        // This entry point is deliberately fixed to the shipped block1 model contract.
        g_engine->runBlock1(pp,xi,pi.get(),static_cast<uint32_t>(n),4,10000,320.f,215.f,4,oo.get(),128,true);
        if (!resident) oo.commit();
        g_engine->completeDetailedKernelCall(true);
        return JNI_TRUE;
    } catch(const std::exception& e) {
        if (g_engine) g_engine->completeDetailedKernelCall(false);
        g_lastError=e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_block1ImageGpuAvailable(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    return g_engine && g_engine->block1ImageGpuAvailable() ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_block1ImageGpuStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    int64_t values[4]{};
    if (g_engine) g_engine->copyBlock1ImageUsage(values);
    jlongArray out=env->NewLongArray(4);
    if(out) env->SetLongArrayRegion(out,0,4,reinterpret_cast<const jlong*>(values));
    return out;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_copyBlock1PreparedInput(JNIEnv* env,jobject,jint n,jfloatArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch; g_lastError.clear();
    try {
        if(!g_engine || n<=0 || n>150000) throw std::runtime_error("invalid block1 input observation");
        requireArrayLength(env,out,static_cast<uint64_t>(n)*19,"block1 prepared input");
        writeFloatRegion(env,out,static_cast<uint64_t>(n)*19,g_engine->block1PreparedInput(n));
        return JNI_TRUE;
    } catch(const std::exception& e) { g_lastError=e.what();return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runBlock1ImageGpu(
    JNIEnv* env,jobject,jobject posInt,jobject taps,jfloatArray feature,jfloatArray nodePos,jfloatArray polarity,
    jint n,jfloatArray out,jboolean residentOutput) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch; g_lastError.clear();
    if(g_engine) g_engine->beginDetailedKernelCall();
    try {
        if(!g_engine || n<=0 || n>150000 || !posInt || !taps || !feature ||
                env->GetArrayLength(feature)!=16*108*160 || !g_engine->block1ImageGpuAvailable())
            throw std::runtime_error("invalid guarded GPU block1 arguments");
        if(g_engine->blockSkipWidth()!=19 || g_engine->layerOutChannels()!=16)
            throw std::runtime_error("GPU block1 entry requires the fixed 19-to-16 channel model");
        const auto* pp=static_cast<const int32_t*>(env->GetDirectBufferAddress(posInt));
        const auto* tt=static_cast<const dagr_image_gpu::TapRecord*>(env->GetDirectBufferAddress(taps));
        if(!pp || !tt || reinterpret_cast<uintptr_t>(pp)%alignof(int32_t) ||
                reinterpret_cast<uintptr_t>(tt)%alignof(dagr_image_gpu::TapRecord) ||
                env->GetDirectBufferCapacity(posInt)<static_cast<jlong>(n)*3*4 ||
                env->GetDirectBufferCapacity(taps)<static_cast<jlong>(n)*32)
            throw std::runtime_error("GPU block1 input capacity/alignment mismatch");
        requireArrayLength(env,nodePos,static_cast<uint64_t>(n)*3,"nodePos");
        requireArrayLength(env,polarity,n,"polarity");
        const bool resident=residentOutput==JNI_TRUE;
        if(!resident) requireArrayLength(env,out,static_cast<uint64_t>(n)*16,"out");
        ScopedFloatArray ff(env,feature),pi(env,nodePos),pol(env,polarity),oo(env,resident?nullptr:out,true);
        const Block1ImageInput input{ff.get(),tt,pol.get()};
        g_engine->runBlock1(pp,nullptr,pi.get(),static_cast<uint32_t>(n),4,10000,320.f,215.f,4,
                           oo.get(),128,true,nullptr,nullptr,&input);
        if(!resident) oo.commit();
        g_engine->completeDetailedKernelCall(true); return JNI_TRUE;
    } catch(const std::exception& e) {
        if(g_engine) g_engine->completeDetailedKernelCall(false);
        g_lastError=e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_configurePool(JNIEnv*, jobject, jint maxNodes,
                                                          jint maxClusters, jint maxChannels,
                                                          jint voxelCapacity,
                                                          jint maxPoolEdges) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (maxNodes <= 0 || maxClusters <= 0 || maxChannels <= 0 || voxelCapacity <= 0 ||
            maxPoolEdges <= 0) {
            throw std::runtime_error("configurePool arguments must be positive");
        }
        g_engine->configurePool(static_cast<uint32_t>(maxNodes),
                                static_cast<uint32_t>(maxClusters),
                                static_cast<uint32_t>(maxChannels),
                                static_cast<uint32_t>(voxelCapacity),
                                static_cast<uint32_t>(maxPoolEdges));
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_configurePoolImage(
    JNIEnv*, jobject, jint eventChannels, jint imageChannels, jint featureHeight,
    jint featureWidth, jint modelHeight, jint modelWidth) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (eventChannels <= 0 || imageChannels <= 0)
            throw std::runtime_error("pool image channels must be positive");
        g_engine->configurePoolImage(static_cast<uint32_t>(eventChannels), static_cast<uint32_t>(imageChannels),
                                     featureHeight, featureWidth, modelHeight, modelWidth);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolImageStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    if (g_engine == nullptr) { g_lastError = "engine not created"; return nullptr; }
    int64_t values[5]{};
    g_engine->copyPoolImageStats(values);
    const jlong converted[5]{static_cast<jlong>(values[0]), static_cast<jlong>(values[1]),
        static_cast<jlong>(values[2]), static_cast<jlong>(values[3]), static_cast<jlong>(values[4])};
    jlongArray result = env->NewLongArray(5);
    if (result == nullptr) return nullptr;
    env->SetLongArrayRegion(result, 0, 5, converted);
    return env->ExceptionCheck() ? nullptr : result;
}

static jboolean runPoolWithImageImpl(
    JNIEnv* env, jfloatArray eventX, jfloatArray featureCHW, jfloatArray nodePos,
    jintArray nodeBatch, jintArray edges, jintArray intConfig, jfloatArray floatConfig,
    jintArray outInv, jintArray outCounts, jfloatArray outX, jfloatArray outPos,
    jintArray outEdges, jfloatArray outAttr, jintArray outSummary, jfloatArray outSampledInput,
    bool outputRegions, bool residentBlock = false) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    DetailedPoolProfile* const detail = g_engine ? g_engine->beginDetailedPoolProfile() : nullptr;
    OptionalPoolJniProfile jniProfile(detail);
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        OptionalPoolPhase checks(detail, 2);
        g_engine->resetPoolImageStats();
#ifndef DAGR_ENABLE_TEST_HOOKS
        if (outSampledInput != nullptr)
            throw std::runtime_error("sampled input diagnostics require a debug build");
#endif
        requireArrayLength(env, intConfig, 10, "intConfig");
        requireArrayLength(env, floatConfig, 7, "floatConfig");
        requireArrayLength(env, outSummary, 3, "outSummary");
        ScopedIntArray cfg(env, intConfig);
        ScopedFloatArray fcfg(env, floatConfig);
        const int32_t* c = cfg.get();
        const float* f = fcfg.get();
        for (int i = 0; i < 10; ++i) if (c[i] < 0)
            throw std::runtime_error("pool image intConfig holds a negative value");
        if (c[0] == 0 || c[9] > 1) throw std::runtime_error("pool image needs nodes and max/mean aggregation");
        for (int i = 0; i < 7; ++i) if (!std::isfinite(f[i]) || f[i] <= 0.0f)
            throw std::runtime_error("pool image floatConfig must be finite and positive");
        for (int i = 5; i < 9; ++i) if (c[i] == 0)
            throw std::runtime_error("pool image voxel strides must be positive");
        const uint32_t n = static_cast<uint32_t>(c[0]), slots = static_cast<uint32_t>(c[1]);
        const uint32_t edgeStride = static_cast<uint32_t>(c[2]), channels = static_cast<uint32_t>(c[3]);
        const uint32_t capacity = static_cast<uint32_t>(c[4]);
        const uint32_t strides[4]{static_cast<uint32_t>(c[5]), static_cast<uint32_t>(c[6]),
                                  static_cast<uint32_t>(c[7]), static_cast<uint32_t>(c[8])};
        const uint32_t eventChannels = g_engine->poolImageEventChannels();
        if (channels != g_engine->poolImageChannels())
            throw std::runtime_error("pool image configured output channels disagree");
        const uint64_t featureElements = g_engine->poolImageFeatureElements();
        const uint32_t maxClusters = g_engine->poolMaxClusters(), maxEdges = g_engine->poolMaxEdges();
        if (residentBlock) {
            if (eventX != nullptr || edges != nullptr) throw std::runtime_error("resident block requires the resident graph and no Java feature input");
            (void)g_engine->residentBlockOutput(n);
        } else requireArrayLength(env, eventX, static_cast<uint64_t>(n) * eventChannels, "eventX");
        requireArrayLength(env, featureCHW, featureElements, "featureCHW");
        if (static_cast<uint64_t>(env->GetArrayLength(featureCHW)) != featureElements)
            throw std::runtime_error("featureCHW must match the configured shape exactly");
        requireArrayLength(env, nodePos, 3ull * n, "nodePos");
        requireArrayLength(env, nodeBatch, n, "nodeBatch");
        if (edges != nullptr) requireArrayLength(env, edges, 2ull * edgeStride, "edges");
        requireArrayLength(env, outX, static_cast<uint64_t>(maxClusters) * channels, "outX");
        requireArrayLength(env, outPos, 3ull * maxClusters, "outPos");
        requireArrayLength(env, outEdges, 2ull * maxEdges, "outEdges");
        requireArrayLength(env, outAttr, 3ull * maxEdges, "outAttr");
        if (outInv != nullptr) requireArrayLength(env, outInv, n, "outInv");
        if (outCounts != nullptr) requireArrayLength(env, outCounts, maxClusters, "outCounts");
        if (outSampledInput != nullptr)
            requireArrayLength(env, outSampledInput, static_cast<uint64_t>(n) * channels, "outSampledInput");
        const std::array<jarray, 7> inputs{eventX, featureCHW, nodePos, nodeBatch, edges, intConfig, floatConfig};
        const std::array<jarray, 8> outputs{outInv, outCounts, outX, outPos, outEdges, outAttr, outSummary, outSampledInput};
        for (size_t i = 0; i < outputs.size(); ++i) if (outputs[i] != nullptr) {
            for (jarray input : inputs) if (input != nullptr && env->IsSameObject(outputs[i], input))
                throw std::runtime_error("pool image output must not alias input");
            for (size_t j = 0; j < i; ++j) if (outputs[j] != nullptr && env->IsSameObject(outputs[i], outputs[j]))
                throw std::runtime_error("pool image outputs must be independent");
        }
        checks.stop();
        ScopedIntArray oi(env, outputRegions ? nullptr : outInv, true, detail),
            oc(env, outputRegions ? nullptr : outCounts, true, detail),
            oe(env, outputRegions ? nullptr : outEdges, true, detail), os(env, outSummary, false, detail);
        ScopedFloatArray ox(env, outputRegions ? nullptr : outX, true, detail),
            op(env, outputRegions ? nullptr : outPos, true, detail),
            oa(env, outputRegions ? nullptr : outAttr, true, detail), sampled(env, outSampledInput, true, detail);
        const PoolInputArrays inputArrays{env, eventX, nodePos, nodeBatch, edges};
        const PoolOutputArrays outputArrays{env, outInv, outCounts, outX, outPos, outEdges, outAttr};
        const PoolImageInput imageInput{featureCHW, sampled.get(), residentBlock};
        uint32_t summary[3]{};
        g_engine->runPool(nullptr, nullptr, nullptr, nullptr, n, slots, edgeStride, channels,
            f, strides, capacity, f[4], f[5], f[6], c[9] != 0, oi.get(), reinterpret_cast<uint32_t*>(oc.get()),
            ox.get(), op.get(), oe.get(), oa.get(), summary, &inputArrays, &imageInput,
            outputRegions ? &outputArrays : nullptr);
        for (int i = 0; i < 3; ++i) os.get()[i] = static_cast<int32_t>(summary[i]);
        if (oi.get() != nullptr) oi.commit();
        if (oc.get() != nullptr) oc.commit();
        if (sampled.get() != nullptr) sampled.commit();
        if (!outputRegions) { ox.commit(); op.commit(); oe.commit(); oa.commit(); }
        os.commit();
        jniProfile.success();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

static jboolean runPoolImpl(
    JNIEnv* env, jfloatArray nodeX, jfloatArray nodePos, jintArray nodeBatch,
    jintArray edges, jintArray intConfig, jfloatArray floatConfig, jintArray outInv,
    jintArray outCounts, jfloatArray outX, jfloatArray outPos, jintArray outEdges,
    jfloatArray outAttr, jintArray outSummary, bool outputRegions) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        requireArrayLength(env, intConfig, 10, "intConfig");
        requireArrayLength(env, floatConfig, 7, "floatConfig");
        requireArrayLength(env, outSummary, 3, "outSummary");
        ScopedIntArray cfg(env, intConfig);
        ScopedFloatArray fcfg(env, floatConfig);
        const int32_t* c = cfg.get();
        for (int i = 0; i < 10; ++i) {
            if (c[i] < 0) throw std::runtime_error("intConfig holds a negative value");
        }
        const uint32_t nodeCount = static_cast<uint32_t>(c[0]);
        const uint32_t slotCount = static_cast<uint32_t>(c[1]);
        const uint32_t edgeStride = static_cast<uint32_t>(c[2]);
        const uint32_t channels = static_cast<uint32_t>(c[3]);
        const uint32_t capacity = static_cast<uint32_t>(c[4]);
        const uint32_t strides[4] = {
            static_cast<uint32_t>(c[5]), static_cast<uint32_t>(c[6]),
            static_cast<uint32_t>(c[7]), static_cast<uint32_t>(c[8])};
        const uint32_t maxClusters = g_engine->poolMaxClusters();
        const uint32_t maxEdges = g_engine->poolMaxEdges();
        if (maxClusters == 0) throw std::runtime_error("runPool before configurePool");

        requireArrayLength(env, nodeX, static_cast<uint64_t>(nodeCount) * channels, "nodeX");
        requireArrayLength(env, nodePos, 3ull * nodeCount, "nodePos");
        requireArrayLength(env, nodeBatch, nodeCount, "nodeBatch");
        if (edges != nullptr) requireArrayLength(env, edges, 2ull * edgeStride, "edges");
        // Output arrays are sized by the CONFIGURED maxima, not by the cluster count: the
        // caller cannot know the latter before the run, and a short array would otherwise
        // be discovered only after the GPU work is done.
        requireArrayLength(env, outX, static_cast<uint64_t>(maxClusters) * channels, "outX");
        requireArrayLength(env, outPos, 3ull * maxClusters, "outPos");
        requireArrayLength(env, outEdges, 2ull * maxEdges, "outEdges");
        requireArrayLength(env, outAttr, 3ull * maxEdges, "outAttr");
        if (outInv != nullptr) requireArrayLength(env, outInv, nodeCount, "outInv");
        if (outCounts != nullptr) requireArrayLength(env, outCounts, maxClusters, "outCounts");

        if (outputRegions) {
            const std::array<jarray, 6> inputs{nodeX, nodePos, nodeBatch, edges, intConfig, floatConfig};
            const std::array<jarray, 7> outputs{outInv, outCounts, outX, outPos, outEdges, outAttr, outSummary};
            for (size_t i = 0; i < outputs.size(); ++i) if (outputs[i] != nullptr) {
                for (jarray input : inputs) if (input != nullptr && env->IsSameObject(outputs[i], input))
                    throw std::runtime_error("pool region output must not alias input");
                for (size_t j = 0; j < i; ++j) if (outputs[j] != nullptr && env->IsSameObject(outputs[i], outputs[j]))
                    throw std::runtime_error("pool region outputs must be independent");
            }
        }
        const bool useRegions = g_engine->poolInputRegions();
        const PoolInputArrays inputArrays{env, nodeX, nodePos, nodeBatch, edges};
        const PoolOutputArrays outputArrays{env, outInv, outCounts, outX, outPos, outEdges, outAttr};
        // The region path must not construct input views: GetArrayElements may copy the
        // entire Java allocation even when only a small active prefix is consumed.
        ScopedFloatArray xi(env, useRegions ? nullptr : nodeX, true);
        ScopedFloatArray pi(env, useRegions ? nullptr : nodePos, true);
        ScopedIntArray bi(env, useRegions ? nullptr : nodeBatch, true);
        ScopedIntArray ei(env, useRegions ? nullptr : edges, true);
        ScopedIntArray oi(env, outputRegions ? nullptr : outInv, true);
        ScopedIntArray oc(env, outputRegions ? nullptr : outCounts, true);
        ScopedFloatArray ox(env, outputRegions ? nullptr : outX, true);
        ScopedFloatArray op(env, outputRegions ? nullptr : outPos, true);
        ScopedIntArray oe(env, outputRegions ? nullptr : outEdges, true);
        ScopedFloatArray oa(env, outputRegions ? nullptr : outAttr, true);
        ScopedIntArray os(env, outSummary);

        const float* f = fcfg.get();
        uint32_t summary[3]{};
        g_engine->runPool(xi.get(), pi.get(), bi.get(), ei.get(), nodeCount, slotCount,
                          edgeStride, channels, f, strides, capacity, f[4], f[5], f[6],
                          c[9] != 0, oi.get(), reinterpret_cast<uint32_t*>(oc.get()),
                           ox.get(), op.get(), oe.get(), oa.get(), summary,
                           useRegions ? &inputArrays : nullptr, nullptr,
                           outputRegions ? &outputArrays : nullptr);
        for (int i = 0; i < 3; ++i) os.get()[i] = static_cast<int32_t>(summary[i]);
        // Every out array needs its commit: the default release mode is JNI_ABORT, which
        // throws the writes away and returns zeros that look like a GPU that did nothing.
        if (oi.get() != nullptr) oi.commit();
        if (oc.get() != nullptr) oc.commit();
        if (!outputRegions) { ox.commit(); op.commit(); oe.commit(); oa.commit(); }
        os.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

// Separate entry points keep this experiment per invocation, with no engine-wide mode
// to leak across pipeline owners or reference/candidate legs.
#define DAGR_POOL_OUTPUT_JNI(name, regions) \
extern "C" JNIEXPORT jboolean JNICALL Java_com_example_handyevent_DagrGraphNative_##name( \
    JNIEnv* env, jobject, jfloatArray nodeX, jfloatArray nodePos, jintArray nodeBatch, \
    jintArray edges, jintArray intConfig, jfloatArray floatConfig, jintArray outInv, \
    jintArray outCounts, jfloatArray outX, jfloatArray outPos, jintArray outEdges, \
    jfloatArray outAttr, jintArray outSummary) { \
    return runPoolImpl(env, nodeX, nodePos, nodeBatch, edges, intConfig, floatConfig, outInv, \
        outCounts, outX, outPos, outEdges, outAttr, outSummary, regions); \
}
DAGR_POOL_OUTPUT_JNI(runPool, false)
DAGR_POOL_OUTPUT_JNI(runPoolOutputRegions, true)
#undef DAGR_POOL_OUTPUT_JNI

#define DAGR_POOL_IMAGE_OUTPUT_JNI(name, regions) \
extern "C" JNIEXPORT jboolean JNICALL Java_com_example_handyevent_DagrGraphNative_##name( \
    JNIEnv* env, jobject, jfloatArray eventX, jfloatArray featureCHW, jfloatArray nodePos, \
    jintArray nodeBatch, jintArray edges, jintArray intConfig, jfloatArray floatConfig, \
    jintArray outInv, jintArray outCounts, jfloatArray outX, jfloatArray outPos, \
    jintArray outEdges, jfloatArray outAttr, jintArray outSummary, jfloatArray outSampledInput) { \
    return runPoolWithImageImpl(env, eventX, featureCHW, nodePos, nodeBatch, edges, intConfig, \
        floatConfig, outInv, outCounts, outX, outPos, outEdges, outAttr, outSummary, outSampledInput, regions); \
}
DAGR_POOL_IMAGE_OUTPUT_JNI(runPoolWithImage, false)
DAGR_POOL_IMAGE_OUTPUT_JNI(runPoolWithImageOutputRegions, true)
#undef DAGR_POOL_IMAGE_OUTPUT_JNI

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runPoolWithResidentBlock1Image(
    JNIEnv* env, jobject, jfloatArray featureCHW, jfloatArray nodePos, jintArray nodeBatch,
    jintArray intConfig, jfloatArray floatConfig, jintArray outCounts, jfloatArray outX,
    jfloatArray outPos, jintArray outEdges, jfloatArray outAttr, jintArray outSummary) {
    return runPoolWithImageImpl(env,nullptr,featureCHW,nodePos,nodeBatch,nullptr,intConfig,floatConfig,
        nullptr,outCounts,outX,outPos,outEdges,outAttr,outSummary,nullptr,false,true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runPoolWithResidentBlock1ImageOutputRegions(
    JNIEnv* env, jobject, jfloatArray featureCHW, jfloatArray nodePos, jintArray nodeBatch,
    jintArray intConfig, jfloatArray floatConfig, jintArray outCounts, jfloatArray outX,
    jfloatArray outPos, jintArray outEdges, jfloatArray outAttr, jintArray outSummary) {
    return runPoolWithImageImpl(env,nullptr,featureCHW,nodePos,nodeBatch,nullptr,intConfig,floatConfig,
        nullptr,outCounts,outX,outPos,outEdges,outAttr,outSummary,nullptr,true,true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_runGraphSplineLutFused(
    JNIEnv* env, jobject, jintArray posInt, jfloatArray nodeIn, jfloatArray nodePos,
    jint nodeCount, jint radiusInt, jint deltaTus, jfloat width, jfloat height,
    jint radius, jfloatArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || radiusInt < 0 || deltaTus < 0 || radius < 0) {
            throw std::runtime_error("fused run received a negative or empty argument");
        }
        const uint32_t n = static_cast<uint32_t>(nodeCount);
        requireArrayLength(env, posInt, 3ull * n, "posInt");
        requireArrayLength(env, nodeIn, g_engine->nodeInputElements(n), "nodeIn");
        requireArrayLength(env, nodePos, 3ull * n, "nodePos");
        requireArrayLength(env, out, g_engine->nodeOutputElements(n), "out");
        ScopedIntArray pp(env, posInt);
        ScopedFloatArray xi(env, nodeIn);
        ScopedFloatArray pi(env, nodePos);
        ScopedFloatArray oo(env, out);
        g_engine->runGraphSplineLutFused(pp.get(), xi.get(), pi.get(), n,
                                         static_cast<uint32_t>(radiusInt),
                                         static_cast<uint32_t>(deltaTus), width, height,
                                         static_cast<uint32_t>(radius), oo.get());
        oo.commit();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handyevent_DagrGraphNative_memoryTypeReport(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    if (g_engine == nullptr) return env->NewStringUTF("engine not created");
    return env->NewStringUTF(g_engine->memoryTypeReport().c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setMemoryPreference(JNIEnv*, jobject, jint mode) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setMemoryPreference(mode);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_selectSlot(JNIEnv*, jobject, jint id) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->selectSlot(id);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setBufferReuse(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setBufferReuse(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolInputRegions(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setPoolInputRegions(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setDetailedPoolProfiling(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setDetailedPoolProfiling(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setDetailedKernelProfiling(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setDetailedKernelProfiling(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readDetailedKernelProfile(JNIEnv* env, jobject, jlongArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, DetailedKernelProfile::kCount, "kernelProfileOut");
        int64_t native[DetailedKernelProfile::kCount]{};
        jlong values[DetailedKernelProfile::kCount]{};
        g_engine->copyDetailedKernelProfile(native);
        for (size_t i = 0; i < DetailedKernelProfile::kCount; ++i) values[i] = static_cast<jlong>(native[i]);
        env->SetLongArrayRegion(out, 0, static_cast<jsize>(DetailedKernelProfile::kCount), values);
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readFollowThroughUsage(JNIEnv* env, jobject, jlongArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, 6, "followThroughUsage");
        jlong values[13]{}; g_engine->copyFollowThroughUsage(values);
        // Preserve the existing six-counter API while extending current receipts.
        env->SetLongArrayRegion(out, 0, env->GetArrayLength(out) >= 13 ? 13 : env->GetArrayLength(out) >= 12 ? 12 : env->GetArrayLength(out) >= 11 ? 11 : env->GetArrayLength(out) >= 10 ? 10 : env->GetArrayLength(out) >= 9 ? 9 : env->GetArrayLength(out) >= 8 ? 8 : env->GetArrayLength(out) >= 7 ? 7 : 6, values);
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setResidentPoolEvents(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setResidentPoolEvents(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setVectorizedPoolTaps(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setVectorizedPoolTaps(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}
extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setVectorizedPoolArithmetic(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setVectorizedPoolArithmetic(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setValidatedPoolHandoff(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setValidatedPoolHandoff(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setFollowThroughCandidates(JNIEnv*, jobject,
        jboolean tapCache, jint layer2Mode) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        if (layer2Mode < 0) throw std::runtime_error("layer2 mode must be nonnegative");
        g_engine->setFollowThroughCandidates(tapCache == JNI_TRUE, static_cast<uint32_t>(layer2Mode));
        return JNI_TRUE;
    } catch (const std::exception& e) { g_lastError = e.what(); return JNI_FALSE; }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setBlock1StaticChannels(JNIEnv*, jobject,
        jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setBlock1StaticChannels(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setBlockOutputFiniteCheckMode(JNIEnv*, jobject,
        jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setBlockOutputFiniteCheckMode(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolEventFiniteCheckMode(JNIEnv*, jobject,
        jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setPoolEventFiniteCheckMode(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_patchResidentBlock1ForTest(JNIEnv*, jobject,
        jint nodeCount, jint index, jint bits) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        if (nodeCount <= 0 || index < 0)
            throw std::runtime_error("resident block poison range must be nonnegative with positive nodes");
        g_engine->patchResidentBlock1ForTest(static_cast<uint32_t>(nodeCount),
                                           static_cast<uint32_t>(index), static_cast<uint32_t>(bits));
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrGraphNative_blockOutputFiniteCheckForTest(JNIEnv* env, jobject,
        jfloatArray values, jint offset, jint count, jboolean vectorized) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
#ifdef DAGR_ENABLE_TEST_HOOKS
        if (offset < 0 || count < 0) throw std::runtime_error("finite test range must be nonnegative");
        requireArrayLength(env, values, static_cast<uint64_t>(offset) + static_cast<uint64_t>(count),
                           "finiteTestValues");
        if (count == 0) return 1;
        ScopedFloatArray input(env, values);
        const float* start = input.get() + offset;
        if (vectorized == JNI_TRUE)
            return dagrAllFiniteVectorized(start, static_cast<size_t>(count)) ? 1 : 0;
        for (jint i = 0; i < count; ++i)
            if (!std::isfinite(start[i])) return 0;
        return 1;
#else
        (void)env; (void)values; (void)offset; (void)count; (void)vectorized;
        throw std::runtime_error("finite test hook requires a debug build");
#endif
    } catch (const std::exception& e) {
        g_lastError = e.what(); return -1;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setBlock1GpuCandidates(JNIEnv*, jobject,
        jboolean fixedSpiral, jint conv1Lanes, jint conv2Lanes) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setBlock1GpuCandidates(fixedSpiral == JNI_TRUE, conv1Lanes, conv2Lanes);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readBlock1GpuCandidates(JNIEnv* env, jobject, jintArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, 3, "block1GpuCandidatesOut");
        int32_t native[3]{};
        g_engine->copyBlock1GpuCandidates(native);
        const jint values[3]{native[0], native[1], native[2]};
        env->SetIntArrayRegion(out, 0, 3, values);
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setFusedPoolTapPrepare(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setFusedPoolTapPrepare(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what(); return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readDetailedPoolProfile(JNIEnv* env, jobject, jlongArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (!g_engine) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, DetailedPoolProfile::kCount, "poolProfileOut");
        int64_t native[DetailedPoolProfile::kCount]{};
        jlong values[DetailedPoolProfile::kCount]{};
        g_engine->copyDetailedPoolProfile(native);
        for (size_t i = 0; i < DetailedPoolProfile::kCount; ++i) values[i] = static_cast<jlong>(native[i]);
        env->SetLongArrayRegion(out, 0, static_cast<jsize>(DetailedPoolProfile::kCount), values);
        return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setDeepPackedEpilogue(JNIEnv*, jobject, jint lanes) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setDeepPackedEpilogue(lanes);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setResidentDescriptors(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setResidentDescriptors(enabled == JNI_TRUE);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_resetDescriptorStats(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->resetDescriptorStats();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_failNextDescriptorAllocationForTest(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->failNextDescriptorAllocationForTest();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readDescriptorStats(JNIEnv* env, jobject, jlongArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, 7, "descriptorStatsOut");
        int64_t stats[7]{};
        g_engine->copyDescriptorStats(stats);
        jlong values[7];
        for (size_t i = 0; i < 7; ++i) values[i] = static_cast<jlong>(stats[i]);
        env->SetLongArrayRegion(out, 0, 7, values);
        if (env->ExceptionCheck()) return JNI_FALSE;
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setMemoryMode(JNIEnv*, jobject, jint mode) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->setMemoryMode(mode);
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_poisonOutputs(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        g_engine->poisonOutputs();
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_readTimings(JNIEnv* env, jobject, jint stage,
                                                        jlongArray out) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    g_lastError.clear();
    try {
        if (g_engine == nullptr) throw std::runtime_error("engine not created");
        requireArrayLength(env, out, 5, "timingsOut");
        int64_t native[5]{};
        g_engine->copyTiming(static_cast<uint32_t>(stage), native);
        jlong values[5];
        for (size_t i = 0; i < 5; ++i) values[i] = static_cast<jlong>(native[i]);
        env->SetLongArrayRegion(out, 0, 5, values);
        if (env->ExceptionCheck()) return JNI_FALSE;
        return JNI_TRUE;
    } catch (const std::exception& e) {
        g_lastError = e.what();
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_setBlock1Prefix(JNIEnv* env, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    try { if (!g_engine) throw std::runtime_error("prefix before create");
        g_engine->setBlock1Prefix(enabled == JNI_TRUE);
    } catch (const std::exception& e) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what()); }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_block1PrefixStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    if (!g_engine) return nullptr;
    int64_t values[3]{}; g_engine->copyBlock1PrefixStats(values);
    jlongArray out = env->NewLongArray(3);
    if (out) { jlong converted[3]{values[0],values[1],values[2]}; env->SetLongArrayRegion(out,0,3,converted); }
    return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolImagePrefix(JNIEnv* env, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    try { if (!g_engine) throw std::runtime_error("engine not created");
        g_engine->setPoolImagePrefix(enabled==JNI_TRUE);
    } catch (const std::exception& e) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what()); }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolImagePrefixStats(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    int64_t values[2]={0,0}; if(g_engine) g_engine->copyPoolImagePrefixStats(values);
    jlong data[2]={values[0],values[1]};
    jlongArray out=env->NewLongArray(2);if(out)env->SetLongArrayRegion(out,0,2,data);return out;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolVoxelKeys(JNIEnv* env,jobject,jint nodes,jint clusters) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    try {
        if(!g_engine || nodes<=0 || clusters<=0) throw std::runtime_error("invalid voxel diagnostic request");
        const auto keys=g_engine->copyPoolVoxelKeys(nodes,clusters);
        jintArray out=env->NewIntArray(clusters);if(out)env->SetIntArrayRegion(out,0,clusters,keys.data());return out;
    } catch(const std::exception& e) {env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());return nullptr;}
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolPrepareAheadMode(JNIEnv*,jobject,jint mode) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch; g_lastError.clear();
    try { if(!g_engine) return JNI_FALSE; g_engine->setPoolPrepareAheadMode(mode); return JNI_TRUE; }
    catch(const std::exception& e) { g_lastError=e.what(); return JNI_FALSE; }
}
extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_armPoolPrepareAhead(JNIEnv* env,jobject,
    jfloatArray feature,jfloatArray positions,jint n,jint channels,jint height,jint width) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch; g_lastError.clear();
    try { if(!g_engine) return JNI_FALSE; return g_engine->armPoolPrepareAhead(env,feature,positions,n,channels,height,width)?JNI_TRUE:JNI_FALSE; }
    catch(const std::exception& e) { g_lastError=e.what(); return JNI_FALSE; }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolPrepareAheadStats(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    jlong values[10]{}; if(g_engine) g_engine->copyPoolPrepareAheadStats(values);
    jlongArray out=env->NewLongArray(10); if(out) env->SetLongArrayRegion(out,0,10,values); return out;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setOnlineRowIncremental(JNIEnv*,jobject,jboolean enabled,jboolean reset) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;g_lastError.clear();
    try { if(!g_engine)throw std::runtime_error("row mode before create");
        g_engine->setOnlineRowIncremental(enabled==JNI_TRUE,reset==JNI_TRUE);return JNI_TRUE;
    } catch(const std::exception& e) { g_lastError=e.what();return JNI_FALSE; }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_onlineRowStats(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    if(!g_engine) {env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),"row stats before create");return nullptr;}
    int64_t stats[8]{};g_engine->copyOnlineRowStats(stats);
    jlong values[8];for(int i=0;i<8;++i)values[i]=stats[i];
    jlongArray out=env->NewLongArray(8);if(out)env->SetLongArrayRegion(out,0,8,values);return out;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrGraphNative_setPoolMaxIncremental(JNIEnv*,jobject,jboolean enabled,jboolean reset) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;g_lastError.clear();
    try { if(!g_engine)throw std::runtime_error("pool max mode before create");
        g_engine->setPoolMaxIncremental(enabled==JNI_TRUE,reset==JNI_TRUE);return JNI_TRUE;
    } catch(const std::exception& e) { g_lastError=e.what();return JNI_FALSE; }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolMaxStats(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;
    if(!g_engine) {env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),"pool max stats before create");return nullptr;}
    int64_t stats[5]{};g_engine->copyPoolMaxStats(stats);
    jlong values[5];for(int i=0;i<5;++i)values[i]=stats[i];
    jlongArray out=env->NewLongArray(5);if(out)env->SetLongArrayRegion(out,0,5,values);return out;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrGraphNative_runNativeTail(
    JNIEnv* env,jobject,jintArray slotIds,jfloatArray x,jfloatArray pos,jintArray edges,
    jint nodes,jint channels,jint edgeCount,jboolean allowReuse,jfloatArray f2,jfloatArray f3,jfloatArray f4,
    jintArray poolInts,jfloatArray poolFloats,jfloatArray biases,
    jfloatArray c1,jfloatArray r1,jfloatArray o1,jfloatArray c2,jfloatArray r2,jfloatArray o2,jlongArray statsOut) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;g_lastError.clear();
    int64_t stats[12]{};
    try {
        if(!g_engine || nodes<=0 || channels!=80 || edgeCount<0)
            throw std::runtime_error("native tail requires configured pool1 graph");
        requireArrayLength(env,slotIds,16,"tail slot IDs");
        requireArrayLength(env,x,uint64_t(nodes)*channels,"tail x");
        requireArrayLength(env,pos,uint64_t(nodes)*3,"tail pos");
        requireArrayLength(env,edges,uint64_t(edgeCount)*2,"tail edges");
        requireArrayLength(env,f2,64*27*40,"tail feature2");
        requireArrayLength(env,f3,64*14*20,"tail feature3");
        requireArrayLength(env,f4,64*7*10,"tail feature4");
        requireArrayLength(env,poolInts,18,"tail pool ints");requireArrayLength(env,poolFloats,21,"tail pool floats");
        requireArrayLength(env,biases,14,"tail biases");requireArrayLength(env,statsOut,12,"tail stats");
        const std::array<jfloatArray,6> outs{c1,r1,o1,c2,r2,o2};
        const uint32_t lengths[6]={280,560,140,70,140,35};
        for(size_t i=0;i<outs.size();++i) {
            requireArrayLength(env,outs[i],lengths[i],"tail dense output");
            for(size_t j=0;j<i;++j)if(env->IsSameObject(outs[i],outs[j]))throw std::runtime_error("aliased native tail outputs");
            for(jarray input:std::array<jarray,9>{x,pos,edges,f2,f3,f4,poolInts,poolFloats,biases})
                if(env->IsSameObject(outs[i],input))throw std::runtime_error("native tail output aliases input");
        }
        ScopedIntArray ids(env,slotIds),ei(env,edges),config(env,poolInts);
        ScopedFloatArray xi(env,x),pi(env,pos),a(env,f2),b(env,f3),c(env,f4),f(env,poolFloats),bias(env,biases);
        for(int i=0;i<16;++i)if(ids.get()[i]<0)throw std::runtime_error("native tail negative slot");
        for(int i=0;i<18;++i)if(config.get()[i]<0)throw std::runtime_error("native tail invalid pool config");
        for(int i=0;i<21;++i)if(!(f.get()[i]>0.f) || !std::isfinite(f.get()[i]))throw std::runtime_error("native tail invalid pool scale");
        if(!dagrAllFiniteVectorized(a.get(),64*27*40) || !dagrAllFiniteVectorized(b.get(),64*14*20) ||
            !dagrAllFiniteVectorized(c.get(),64*7*10) || !dagrAllFiniteVectorized(bias.get(),14))
            throw std::runtime_error("native tail non-finite feature/bias");
        // Small dense outputs are private temporaries. A failed call publishes nothing.
        std::array<std::vector<float>,6> values;std::array<float*,6> pointers{};
        for(size_t i=0;i<6;++i){values[i].resize(lengths[i]);pointers[i]=values[i].data();}
        g_engine->runNativeTail(ids.get(),{xi.get(),pi.get(),ei.get(),uint32_t(nodes),uint32_t(channels),uint32_t(edgeCount)},allowReuse==JNI_TRUE,
            {a.get(),b.get(),c.get()},config.get(),f.get(),bias.get(),pointers,stats);
        for(size_t i=0;i<6;++i)env->SetFloatArrayRegion(outs[i],0,lengths[i],values[i].data());
        if(env->ExceptionCheck())return -1;
        jlong result[12];for(int i=0;i<12;++i)result[i]=stats[i];env->SetLongArrayRegion(statsOut,0,12,result);
        return env->ExceptionCheck()?-1:0;
    } catch(const DagrEngine::NativeTailCapacity& e) {
        g_lastError=e.what();
        g_engine->invalidateNativeTailState();
        jlong result[12];for(int i=0;i<12;++i)result[i]=stats[i];env->SetLongArrayRegion(statsOut,0,12,result);
        return env->ExceptionCheck()?-1:1;
    } catch(const std::exception& e) {if(g_engine)g_engine->invalidateNativeTailState();g_lastError=e.what();return -1;}
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrGraphNative_setVerifiedPrefixWork(JNIEnv*, jobject, jboolean enabled) {
    std::lock_guard<std::mutex> lock(g_mutex);++g_engineMutationEpoch;if(g_engine)g_engine->setVerifiedPrefixWork(enabled);
}
// Legacy JNI calls conservatively invalidate this private input/slot witness,
// including diagnostic reads. Owned calls return their own timing/counters.
namespace {
struct OwnedBlockProof {
    uint64_t mutation=0,handle=0,first=0,last=0;
    int64_t origin=-1,rgb=-1;
    uint32_t nodes=0;int32_t slot=-1;bool full=false;
} ownedBlockProof;
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_runSpatialBlock1(JNIEnv* env,jobject,jlong handle,jint slot,jfloatArray output) {
    std::lock_guard<std::mutex> engineLock(g_mutex);
    std::lock_guard<std::mutex> stateLock(dagr_spatial::registryMutex());
    const auto proof=ownedBlockProof;ownedBlockProof={};g_lastError.clear();
    try {
        if(!g_engine || slot<0)throw std::invalid_argument("owned block requires configured engine slot");
        auto& state=dagr_spatial::resolve(handle);
        const auto& input=state.prepare();const uint32_t n=input.nodes;
        if(!n)throw std::invalid_argument("owned block empty input");
        if(output)requireArrayLength(env,output,size_t(n)*16,"owned block output");
        g_engine->selectSlot(slot);
        if(g_engine->blockSkipWidth()!=19 || g_engine->layerOutChannels()!=16)
            throw std::invalid_argument("owned block requires fixed block1 slot");
        uint32_t saved=0;
        if(proof.mutation==g_engineMutationEpoch && proof.handle==uint64_t(handle) && proof.slot==slot &&
            proof.origin==input.origin && proof.rgb==input.rgbEpoch && proof.nodes>0 && proof.nodes<=n &&
            input.firstId==proof.first && state.node(proof.nodes-1).id==proof.last && g_engine->ownedPrefixResident(proof.nodes))saved=proof.nodes;
        g_engine->setBlock1Prefix(true);g_engine->setVerifiedPrefixWork(true);g_engine->setOwnedGraphQueue(true);
        g_engine->runBlock1(input.integers.data(),input.packed.data(),input.positions.data(),n,
            4,10000,320.f,215.f,4,nullptr,128,true,output?env:nullptr,output,nullptr,int32_t(saved));
        g_engine->setOwnedGraphQueue(false);
        int64_t prefix[3]{},timing[5]{};g_engine->copyBlock1PrefixStats(prefix);g_engine->copyTiming(4,timing);
        jlong values[13]={n,int64_t(saved),prefix[0],input.stats[1],input.stats[2],input.stats[3],
            g_engine->ownedGraphPreparedRows_,g_engine->ownedGraphOverflow_?1:0,timing[0],timing[1],timing[2],timing[3],timing[4]};
        ownedBlockProof={g_engineMutationEpoch,uint64_t(handle),input.firstId,input.lastId,input.origin,input.rgbEpoch,n,slot};
        auto out=env->NewLongArray(13);if(out)env->SetLongArrayRegion(out,0,13,values);
        if(env->ExceptionCheck())ownedBlockProof={};return out;
    }catch(const std::exception& e) {
        if(g_engine)g_engine->setOwnedGraphQueue(false);g_lastError=e.what();
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());return nullptr;
    }
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_runSpatialNetwork(JNIEnv* env,jobject,jlong handle,jint blockSlot,
    jintArray slotIds,jintArray poolInts,jfloatArray poolFloats,jfloatArray biases,
    jfloatArray c1,jfloatArray r1,jfloatArray o1,jfloatArray c2,jfloatArray r2,jfloatArray o2,jboolean optimized) {
    std::lock_guard<std::mutex> engineLock(g_mutex);
    std::lock_guard<std::mutex> stateLock(dagr_spatial::registryMutex());
    const auto proof=ownedBlockProof;ownedBlockProof={};g_lastError.clear();
    try {
        if(!g_engine || blockSlot<0)throw std::invalid_argument("owned network requires warmed slots");
        const auto cpuBegin=threadCpuNanosForPoolProfile();
        auto& state=dagr_spatial::resolve(handle);const auto& input=state.prepare(optimized==JNI_TRUE);const uint32_t n=input.nodes;
        const auto cpuPrepared=threadCpuNanosForPoolProfile();
        if(!n)throw std::invalid_argument("owned network empty input handled by caller");
        const float* f1=state.feature(1);const std::array<const float*,3> features{state.feature(2),state.feature(3),state.feature(4)};
        requireArrayLength(env,slotIds,16,"owned slots");requireArrayLength(env,poolInts,24,"owned pool configuration");
        requireArrayLength(env,poolFloats,28,"owned pool scales");requireArrayLength(env,biases,14,"owned head biases");
        const std::array<jfloatArray,6> outs{c1,r1,o1,c2,r2,o2};const uint32_t lengths[6]={280,560,140,70,140,35};
        for(size_t i=0;i<6;++i){requireArrayLength(env,outs[i],lengths[i],"owned dense output");
            for(size_t j=0;j<i;++j)if(env->IsSameObject(outs[i],outs[j]))throw std::invalid_argument("aliased owned dense output");
            if(env->IsSameObject(outs[i],biases)||env->IsSameObject(outs[i],poolFloats))throw std::invalid_argument("owned output aliases input");}
        ScopedIntArray ids(env,slotIds),ints(env,poolInts);ScopedFloatArray scales(env,poolFloats),bias(env,biases);
        for(int i=0;i<16;++i)if(ids.get()[i]<0)throw std::invalid_argument("owned negative slot");
        for(int i=0;i<24;++i)if(ints.get()[i]<0)throw std::invalid_argument("owned negative pool configuration");
        for(int i=0;i<28;++i)if(!(scales.get()[i]>0.f) || !std::isfinite(scales.get()[i]))throw std::invalid_argument("owned invalid pool scale");
        if(!dagrAllFiniteVectorized(bias.get(),14))throw std::invalid_argument("owned nonfinite bias");
        g_engine->selectSlot(blockSlot);
        const bool sameOwner=proof.full && proof.mutation==g_engineMutationEpoch && proof.handle==uint64_t(handle) && proof.slot==blockSlot;
        uint32_t geometrySaved=0;
        if(sameOwner && proof.origin==input.origin && proof.nodes>0 && proof.nodes<=n && input.firstId==proof.first &&
            state.node(proof.nodes-1).id==proof.last && g_engine->ownedPrefixResident(proof.nodes))geometrySaved=proof.nodes;
        const uint32_t saved=proof.rgb==input.rgbEpoch?geometrySaved:0;
        g_engine->setBlock1Prefix(true);g_engine->setPoolImagePrefix(true);g_engine->setVerifiedPrefixWork(true);
        g_engine->setOwnedGraphQueue(true);
        const auto cpuBlockBegin=threadCpuNanosForPoolProfile();
        g_engine->runBlock1(input.integers.data(),input.packed.data(),input.positions.data(),n,
            4,10000,320.f,215.f,4,nullptr,128,true,nullptr,nullptr,nullptr,int32_t(saved),optimized==JNI_TRUE && proof.full);
        g_engine->setOwnedGraphQueue(false);
        int64_t block[5]{},prefix[3]{};g_engine->copyTiming(4,block);g_engine->copyBlock1PrefixStats(prefix);
        const auto cpuBlockEnd=threadCpuNanosForPoolProfile();
        const auto graph=g_engine->runOwnedPool1(env,input,f1,ints.get(),scales.get(),geometrySaved,uint32_t(prefix[0]));
        const auto cpuPoolEnd=threadCpuNanosForPoolProfile();
        int64_t pool[5]{},poolPrefix[2]{};g_engine->copyTiming(3,pool);g_engine->copyPoolImagePrefixStats(poolPrefix);
        std::array<std::vector<float>,6> values;std::array<float*,6> pointers{};
        for(size_t i=0;i<6;++i){values[i].resize(lengths[i]);pointers[i]=values[i].data();}
        int64_t tail[12]{};g_engine->runNativeTail(ids.get(),graph,sameOwner,features,ints.get()+6,scales.get()+7,bias.get(),pointers,tail,optimized==JNI_TRUE);
        const auto cpuTailEnd=threadCpuNanosForPoolProfile();
        jlong result[29]={block[3]+pool[3]+tail[0],n,int64_t(saved),prefix[0],poolPrefix[0],tail[10],graph.nodes,
            tail[2],tail[3],tail[4],graph.edgeCount,tail[5],tail[6],tail[7],g_engine->ownedGraphPreparedRows_,
            g_engine->ownedGraphOverflow_?1:0,n-input.stats[2],n-input.stats[1],block[0],pool[0],tail[1],tail[11],
            cpuPrepared-cpuBegin,cpuBlockBegin-cpuPrepared,cpuBlockEnd-cpuBlockBegin,cpuPoolEnd-cpuBlockEnd,
            cpuTailEnd-cpuPoolEnd,cpuTailEnd-cpuBegin,g_engine->ownedHeadsPruned_};
        for(size_t i=0;i<6;++i)env->SetFloatArrayRegion(outs[i],0,lengths[i],values[i].data());
        auto stats=env->NewLongArray(29);if(stats)env->SetLongArrayRegion(stats,0,29,result);
        if(!env->ExceptionCheck())ownedBlockProof={g_engineMutationEpoch,uint64_t(handle),input.firstId,input.lastId,input.origin,input.rgbEpoch,n,blockSlot,true};
        return stats;
    }catch(const std::exception& e) {
        if(g_engine){g_engine->setOwnedGraphQueue(false);g_engine->invalidateNativeTailState();}g_lastError=e.what();
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());return nullptr;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_runResidentSpatialNetwork(JNIEnv* env,jobject,jlong handle,jint blockSlot,
    jintArray slotIds,jintArray poolInts,jfloatArray poolFloats,jfloatArray biases,
    jfloatArray c1,jfloatArray r1,jfloatArray o1,jfloatArray c2,jfloatArray r2,jfloatArray o2,jlongArray ledgerArray) {
    std::lock_guard<std::mutex> engineLock(g_mutex);
    std::lock_guard<std::mutex> stateLock(dagr_spatial::registryMutex());
    ++g_engineMutationEpoch;ownedBlockProof={};g_lastError.clear();
    try {
        if(!g_engine || blockSlot<0)throw std::invalid_argument("resident requires warmed slots");
        const auto cpuBegin=threadCpuNanosForPoolProfile();
        const auto wallBegin=std::chrono::steady_clock::now();
        auto& state=dagr_spatial::resolve(handle);
        const auto& input=state.prepare(false);
        if(!input.nodes)throw std::invalid_argument("resident empty input handled by caller");
        const std::array<const float*,4> features{state.feature(1),state.feature(2),state.feature(3),state.feature(4)};
        requireArrayLength(env,slotIds,16,"resident slots");requireArrayLength(env,poolInts,24,"resident pool ints");
        requireArrayLength(env,poolFloats,28,"resident pool scales");requireArrayLength(env,biases,14,"resident biases");
        if(!ledgerArray || env->GetArrayLength(ledgerArray)!=16)throw std::invalid_argument("resident ledger length");
        const std::array<jfloatArray,6> arrays{c1,r1,o1,c2,r2,o2};
        const uint32_t lengths[6]={280,560,140,70,140,35};
        for(size_t i=0;i<6;++i) {
            requireArrayLength(env,arrays[i],lengths[i],"resident dense output");
            for(size_t j=0;j<i;++j)if(env->IsSameObject(arrays[i],arrays[j]))throw std::invalid_argument("resident outputs alias");
            if(env->IsSameObject(arrays[i],biases)||env->IsSameObject(arrays[i],poolFloats))
                throw std::invalid_argument("resident output aliases input");
        }
        ScopedIntArray ids(env,slotIds),ints(env,poolInts);
        ScopedFloatArray scales(env,poolFloats),bias(env,biases);
        for(int i=0;i<16;++i) {
            if(ids.get()[i]<0 || ids.get()[i]==blockSlot)throw std::invalid_argument("resident invalid slot");
            for(int j=0;j<i;++j)if(ids.get()[i]==ids.get()[j])throw std::invalid_argument("resident duplicate slot");
        }
        for(int i=0;i<24;++i)if(ints.get()[i]<0)throw std::invalid_argument("resident negative pool configuration");
        for(int i=0;i<28;++i)if(!(scales.get()[i]>0.f)||!std::isfinite(scales.get()[i]))
            throw std::invalid_argument("resident invalid pool scale");
        if(!dagrAllFiniteVectorized(bias.get(),14))throw std::invalid_argument("resident nonfinite bias");
        std::array<std::vector<float>,6> values;std::array<float*,6> outputs{};
        for(size_t i=0;i<6;++i){values[i].resize(lengths[i]);outputs[i]=values[i].data();}
        int64_t stats[29]{},ledger[16]{};
        const auto callCpu=threadCpuNanosForPoolProfile();
        g_engine->runResidentNetwork(blockSlot,ids.get(),input.integers.data(),input.packed.data(),input.positions.data(),
            input.nodes,features,ints.get(),scales.get(),bias.get(),outputs,stats,ledger);
        ledger[4]+=callCpu-cpuBegin; // includes state.prepare and boundary validation.
        // Allocate the return object before publishing any caller-owned output.
        // A Java write failure is propagated immediately; no more JNI calls are
        // made with a pending exception and no cache proof is committed.
        auto result=env->NewLongArray(29);
        if(!result || env->ExceptionCheck())return nullptr;
        for(size_t i=0;i<6;++i) {
            env->SetFloatArrayRegion(arrays[i],0,lengths[i],values[i].data());
            if(env->ExceptionCheck())return nullptr;
        }
        ledger[9]=elapsedNanos(wallBegin,std::chrono::steady_clock::now());
        ledger[10]=threadCpuNanosForPoolProfile()-cpuBegin;stats[27]=ledger[10];
        env->SetLongArrayRegion(ledgerArray,0,16,ledger);
        if(env->ExceptionCheck())return nullptr;
        env->SetLongArrayRegion(result,0,29,stats);
        if(env->ExceptionCheck())return nullptr;
        return result;
    } catch(const std::exception& e) {
        if(g_engine){g_engine->setOwnedGraphQueue(false);g_engine->invalidateNativeTailState();}
        g_lastError=e.what();
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());
        return nullptr;
    }
}
