// CPU geometry ABI for the experimental GPU sampler. No FP-control pragmas here:
// including this declaration must not change the Vulkan engine's arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <type_traits>
#include <vector>

namespace dagr_image_gpu {

struct Geometry {
    int32_t featureHeight, featureWidth, modelHeight, modelWidth;
};

// Matches std430 { ivec4 pixel; vec4 weight; }: offsets 0/16, array stride 32.
// Order is NW, NE, SW, SE. Pixels are indices within one CHW channel plane;
// -1 means skip that tap (not "multiply a zero sample by its weight").
struct alignas(16) TapRecord {
    int32_t pixel[4];
    float weight[4];
};
static_assert(std::is_standard_layout_v<TapRecord>);
static_assert(sizeof(TapRecord) == 32 && alignof(TapRecord) == 16);
static_assert(offsetof(TapRecord, pixel) == 0 && offsetof(TapRecord, weight) == 16);

enum class PrepareStatus : uint32_t {
    ok = 0,
    invalidGeometry,
    invalidNodeCount,
    shortPositions,
    shortOutput,
    nullStorage,
    overlappingStorage,
    nonFinitePosition,
    addressOverflow,
};

// Allocation-free. Validates all active input before writing any record; failure
// leaves output untouched. Spare input/output capacity is ignored and preserved.
// N=0 accepts null storage but still validates geometry. All three active position
// components must be finite. Finite extreme coordinates retain the original core's
// behavior, including possible NaN weights on degenerate feature axes; callers must
// not infer that finite positions imply finite weights outside the model domain.
// The caller owns both spans and must keep them stable for the synchronous call.
PrepareStatus prepareTaps(const Geometry& geometry, const float* positions,
                          size_t positionElements, int32_t nodeCount,
                          TapRecord* records, size_t recordCapacity) noexcept;

// Opt-in ARM64 four-event geometry calculation. Exact scalar operation order;
// original implementation handles out-of-domain coordinates, tails and large geometry.
PrepareStatus prepareTapsVectorized(const Geometry& geometry, const float* positions,
                                   size_t positionElements, int32_t nodeCount,
                                   TapRecord* records, size_t recordCapacity) noexcept;

// Exact coordinate-value cache, never an array-identity or quantized-position cache.
// One engine owns it synchronously. Geometry changes invalidate both axes.
struct AxisTapCache {
    struct Entry { uint32_t bits = 0; float coordinate = 0; bool valid = false; };
    std::array<Entry, 1024> x{}, y{};
    Geometry geometry{};
    bool ready = false;
};
PrepareStatus prepareTapsCached(const Geometry& geometry, const float* positions,
                               size_t positionElements, int32_t nodeCount,
                               TapRecord* records, size_t recordCapacity,
                               AxisTapCache& cache) noexcept;

// Stable diagnostic mask. missingRte is added by the Vulkan caller; the remaining
// bits are determined using integer float encodings, without FP classification.
enum FallbackReason : uint32_t {
    missingRte = 1u,
    featureSubnormal = 2u,
    featureMagnitude = 4u,
    featureNonFinite = 8u,
    tapRange = 16u,
    tapSubnormal = 32u,
    exponentRisk = 64u,
    invalidStorage = 128u,
};
struct ArithmeticGuard {
    uint32_t reasonMask = 0;
    int32_t featureMinExponent = 128, tapMinExponent = 128;
    bool hasNonzeroFeature = false, hasNonzeroTap = false;
};

// This sufficient (deliberately conservative) domain makes all four products and
// partial sums normal or zero. RTE plus NoContraction then matches the CPU order
// even on devices that flush subnormals. Only pixel>=0 taps participate. Prepared
// pixel indices and all span lengths must have been validated by the caller.
ArithmeticGuard classifyArithmetic(const float* feature, size_t featureElements,
                                   const TapRecord* records, size_t nodeCount) noexcept;

struct PreparedArithmetic {
    PrepareStatus status;
    ArithmeticGuard arithmetic;
};

// Opt-in alternative to prepareTaps followed by classifyArithmetic. Keeps the
// same complete prevalidation and FP32 geometry; classifies each valid tap while
// it is generated instead of scanning the record buffer again. Features are
// still classified in full on every call, after all records have been written.
// There is no cache, allocation or retained state. On failure records are
// untouched and arithmetic is not a valid result. On success both records and
// all ArithmeticGuard fields match the two reference calls (including empty
// inputs, null feature storage, skipped taps and every fallback reason).
// Feature span validity remains the caller's responsibility, as in the reference
// classifier. Engine finite-value validation and missingRte handling are separate
// requirements; this entry point does not replace either one.
PreparedArithmetic prepareTapsAndClassifyArithmetic(
    const Geometry& geometry, const float* positions, size_t positionElements,
    int32_t nodeCount, TapRecord* records, size_t recordCapacity,
    const float* feature, size_t featureElements) noexcept;

// Exact original transposeChannelLast + sampleInto loops, isolated in this TU.
// Caller has already validated finite inputs, shapes, non-overlapping storage and
// capacities. Scratch is owned by one synchronous pool slot and reused. Resizing
// can throw before output is touched; this call retains no borrowed pointers.
void sampleCpuReference(const Geometry& geometry, int32_t imageChannels,
                        const float* feature, const float* positions, int32_t nodeCount,
                        const float* events, int32_t eventChannels, float* output,
                        std::vector<float>& channelLastScratch);

}  // namespace dagr_image_gpu
