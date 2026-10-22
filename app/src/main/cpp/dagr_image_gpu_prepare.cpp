#include "dagr_image_gpu_prepare.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Keep the core's translation-unit FP controls isolated from dagr_engine.cpp.
#include "dagr_image_sampling_core.h"

#if defined(__FAST_MATH__)
#error "DAGr sampling geometry requires strict floating-point evaluation"
#endif

namespace dagr_image_gpu {

PrepareStatus prepareTaps(const Geometry& g, const float* positions,
                          size_t positionElements, int32_t nodeCount,
                          TapRecord* records, size_t recordCapacity) noexcept {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (g.featureHeight <= 0 || g.featureWidth <= 0 || g.modelHeight <= 1 ||
        g.modelWidth <= 1 || static_cast<int64_t>(g.featureHeight) * g.featureWidth >
                                    std::numeric_limits<int32_t>::max())
        return PrepareStatus::invalidGeometry;
    // The reference core indexes positions with signed 3*i.
    if (nodeCount < 0 || nodeCount > std::numeric_limits<int32_t>::max() / 3)
        return PrepareStatus::invalidNodeCount;
    const size_t n = static_cast<size_t>(nodeCount);
    if (positionElements < 3u * n) return PrepareStatus::shortPositions;
    if (recordCapacity < n) return PrepareStatus::shortOutput;
    if (n == 0) return PrepareStatus::ok;
    if (positions == nullptr || records == nullptr) return PrepareStatus::nullStorage;
    const uintptr_t inStart = reinterpret_cast<uintptr_t>(positions);
    const uintptr_t outStart = reinterpret_cast<uintptr_t>(records);
    constexpr uintptr_t addressMax = std::numeric_limits<uintptr_t>::max();
    if (n > addressMax / (3u * sizeof(float)) || n > addressMax / sizeof(TapRecord))
        return PrepareStatus::addressOverflow;
    const uintptr_t inBytes = n * 3u * sizeof(float), outBytes = n * sizeof(TapRecord);
    if (inStart > addressMax - inBytes || outStart > addressMax - outBytes)
        return PrepareStatus::addressOverflow;
    if (inStart < outStart + outBytes && outStart < inStart + inBytes)
        return PrepareStatus::overlappingStorage;
    for (size_t i = 0; i < 3u * n; ++i)
        if (!std::isfinite(positions[i])) return PrepareStatus::nonFinitePosition;

    const dagr_image::Geometry reference{1, g.featureHeight, g.featureWidth,
                                         g.modelHeight, g.modelWidth};
    for (int32_t i = 0; i < nodeCount; ++i) {
        TapRecord record{{-1, -1, -1, -1}, {0.0f, 0.0f, 0.0f, 0.0f}};
        dagr_image::Taps taps{};
        if (dagr_image::taps(reference, positions, i, taps)) {
            const auto put = [&](int k, bool valid, int32_t x, int32_t y, float weight) {
                if (!valid) return;
                record.pixel[k] = y * g.featureWidth + x;
                record.weight[k] = weight;
            };
            put(0, taps.west && taps.north, taps.x0, taps.y0, taps.nw);
            put(1, taps.east && taps.north, taps.x1, taps.y0, taps.ne);
            put(2, taps.west && taps.south, taps.x0, taps.y1, taps.sw);
            put(3, taps.east && taps.south, taps.x1, taps.y1, taps.se);
        }
        records[i] = record;
    }
    return PrepareStatus::ok;
}

PrepareStatus prepareTapsVectorized(const Geometry& g, const float* positions,
                          size_t positionElements, int32_t nodeCount,
                          TapRecord* records, size_t recordCapacity) noexcept {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (g.featureHeight <= 0 || g.featureWidth <= 0 || g.modelHeight <= 1 ||
        g.modelWidth <= 1 || static_cast<int64_t>(g.featureHeight) * g.featureWidth >
                                    std::numeric_limits<int32_t>::max())
        return PrepareStatus::invalidGeometry;
    // The reference core indexes positions with signed 3*i.
    if (nodeCount < 0 || nodeCount > std::numeric_limits<int32_t>::max() / 3)
        return PrepareStatus::invalidNodeCount;
    const size_t n = static_cast<size_t>(nodeCount);
    if (positionElements < 3u * n) return PrepareStatus::shortPositions;
    if (recordCapacity < n) return PrepareStatus::shortOutput;
    if (n == 0) return PrepareStatus::ok;
    if (positions == nullptr || records == nullptr) return PrepareStatus::nullStorage;
    const uintptr_t inStart = reinterpret_cast<uintptr_t>(positions);
    const uintptr_t outStart = reinterpret_cast<uintptr_t>(records);
    constexpr uintptr_t addressMax = std::numeric_limits<uintptr_t>::max();
    if (n > addressMax / (3u * sizeof(float)) || n > addressMax / sizeof(TapRecord))
        return PrepareStatus::addressOverflow;
    const uintptr_t inBytes = n * 3u * sizeof(float), outBytes = n * sizeof(TapRecord);
    if (inStart > addressMax - inBytes || outStart > addressMax - outBytes)
        return PrepareStatus::addressOverflow;
    if (inStart < outStart + outBytes && outStart < inStart + inBytes)
        return PrepareStatus::overlappingStorage;
    for (size_t i = 0; i < 3u * n; ++i)
        if (!std::isfinite(positions[i])) return PrepareStatus::nonFinitePosition;


#if defined(__aarch64__)
    // Bounded image geometry keeps every lane's float->int conversion representable.
    // Foreign geometry and coordinates retain the independent scalar implementation.
    if (g.featureHeight>65536 || g.featureWidth>65536 || g.modelHeight>65536 || g.modelWidth>65536)
        return prepareTaps(g,positions,positionElements,nodeCount,records,recordCapacity);
    const auto zero=vdupq_n_f32(0.0f),one=vdupq_n_f32(1.0f),two=vdupq_n_f32(2.0f);
    const auto lower=vdupq_n_f32(-1.0f);
    int32_t i=0;
    for (;i+4<=nodeCount;i+=4) {
        const float32x4x3_t p=vld3q_f32(positions+3*i);
        const auto domain=vandq_u32(vandq_u32(vcgeq_f32(p.val[0],zero),vcltq_f32(p.val[0],one)),
                                   vandq_u32(vcgeq_f32(p.val[1],zero),vcltq_f32(p.val[1],one)));
        if (vminvq_u32(domain)!=UINT32_MAX) {
            (void)prepareTaps(g,positions+3*i,12,4,records+i,4);
            continue;
        }
        // Keep every normalization/unnormalization FP32 operation and its order.
        const auto gx=vsubq_f32(vdivq_f32(vmulq_f32(two,vmulq_n_f32(p.val[0],static_cast<float>(g.modelWidth))),
                                          vdupq_n_f32(static_cast<float>(g.modelWidth-1))),one);
        const auto gy=vsubq_f32(vdivq_f32(vmulq_f32(two,vmulq_n_f32(p.val[1],static_cast<float>(g.modelHeight))),
                                          vdupq_n_f32(static_cast<float>(g.modelHeight-1))),one);
        const auto x=vmulq_n_f32(vdivq_f32(vaddq_f32(gx,one),two),static_cast<float>(g.featureWidth-1));
        const auto y=vmulq_n_f32(vdivq_f32(vaddq_f32(gy,one),two),static_cast<float>(g.featureHeight-1));
        const auto inside=vandq_u32(vandq_u32(vcgtq_f32(x,lower),vcltq_f32(x,vdupq_n_f32(static_cast<float>(g.featureWidth)))),
                                   vandq_u32(vcgtq_f32(y,lower),vcltq_f32(y,vdupq_n_f32(static_cast<float>(g.featureHeight)))));
        const auto x0=vcvtq_s32_f32(vrndmq_f32(x)),y0=vcvtq_s32_f32(vrndmq_f32(y));
        const auto x1=vaddq_s32(x0,vdupq_n_s32(1)),y1=vaddq_s32(y0,vdupq_n_s32(1));
        const auto west=vandq_u32(vcgeq_s32(x0,vdupq_n_s32(0)),vcltq_s32(x0,vdupq_n_s32(g.featureWidth)));
        const auto east=vandq_u32(vcgeq_s32(x1,vdupq_n_s32(0)),vcltq_s32(x1,vdupq_n_s32(g.featureWidth)));
        const auto north=vandq_u32(vcgeq_s32(y0,vdupq_n_s32(0)),vcltq_s32(y0,vdupq_n_s32(g.featureHeight)));
        const auto south=vandq_u32(vcgeq_s32(y1,vdupq_n_s32(0)),vcltq_s32(y1,vdupq_n_s32(g.featureHeight)));
        const auto wx0=vsubq_f32(vcvtq_f32_s32(x1),x),wx1=vsubq_f32(x,vcvtq_f32_s32(x0));
        const auto wy0=vsubq_f32(vcvtq_f32_s32(y1),y),wy1=vsubq_f32(y,vcvtq_f32_s32(y0));
        const uint32x4_t mask[4]={vandq_u32(inside,vandq_u32(west,north)),vandq_u32(inside,vandq_u32(east,north)),
            vandq_u32(inside,vandq_u32(west,south)),vandq_u32(inside,vandq_u32(east,south))};
        int32x4x4_t pixels;float32x4x4_t weights;
        pixels.val[0]=vaddq_s32(vmulq_n_s32(y0,g.featureWidth),x0);
        pixels.val[1]=vaddq_s32(vmulq_n_s32(y0,g.featureWidth),x1);
        pixels.val[2]=vaddq_s32(vmulq_n_s32(y1,g.featureWidth),x0);
        pixels.val[3]=vaddq_s32(vmulq_n_s32(y1,g.featureWidth),x1);
        weights.val[0]=vmulq_f32(wx0,wy0);weights.val[1]=vmulq_f32(wx1,wy0);
        weights.val[2]=vmulq_f32(wx0,wy1);weights.val[3]=vmulq_f32(wx1,wy1);
        for(int k=0;k<4;++k) {
            pixels.val[k]=vbslq_s32(mask[k],pixels.val[k],vdupq_n_s32(-1));
            weights.val[k]=vbslq_f32(mask[k],weights.val[k],zero);
        }
        alignas(16) int32_t packedPixels[16];alignas(16) float packedWeights[16];
        vst4q_s32(packedPixels,pixels);vst4q_f32(packedWeights,weights);
        for(int lane=0;lane<4;++lane) {
            std::memcpy(records[i+lane].pixel,packedPixels+4*lane,16);
            std::memcpy(records[i+lane].weight,packedWeights+4*lane,16);
        }
    }
    if(i<nodeCount) return prepareTaps(g,positions+3*i,3u*(nodeCount-i),nodeCount-i,records+i,nodeCount-i);
    return PrepareStatus::ok;
#else
    return prepareTaps(g,positions,positionElements,nodeCount,records,recordCapacity);
#endif
}

// Opt-in coordinate cache; the original reference above remains independent.
PrepareStatus prepareTapsCached(const Geometry& g, const float* positions,
                          size_t positionElements, int32_t nodeCount,
                          TapRecord* records, size_t recordCapacity, AxisTapCache& cache) noexcept {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (g.featureHeight <= 0 || g.featureWidth <= 0 || g.modelHeight <= 1 ||
        g.modelWidth <= 1 || static_cast<int64_t>(g.featureHeight) * g.featureWidth >
                                    std::numeric_limits<int32_t>::max())
        return PrepareStatus::invalidGeometry;
    // The reference core indexes positions with signed 3*i.
    if (nodeCount < 0 || nodeCount > std::numeric_limits<int32_t>::max() / 3)
        return PrepareStatus::invalidNodeCount;
    const size_t n = static_cast<size_t>(nodeCount);
    if (positionElements < 3u * n) return PrepareStatus::shortPositions;
    if (recordCapacity < n) return PrepareStatus::shortOutput;
    if (n == 0) return PrepareStatus::ok;
    if (positions == nullptr || records == nullptr) return PrepareStatus::nullStorage;
    const uintptr_t inStart = reinterpret_cast<uintptr_t>(positions);
    const uintptr_t outStart = reinterpret_cast<uintptr_t>(records);
    constexpr uintptr_t addressMax = std::numeric_limits<uintptr_t>::max();
    if (n > addressMax / (3u * sizeof(float)) || n > addressMax / sizeof(TapRecord))
        return PrepareStatus::addressOverflow;
    const uintptr_t inBytes = n * 3u * sizeof(float), outBytes = n * sizeof(TapRecord);
    if (inStart > addressMax - inBytes || outStart > addressMax - outBytes)
        return PrepareStatus::addressOverflow;
    if (inStart < outStart + outBytes && outStart < inStart + inBytes)
        return PrepareStatus::overlappingStorage;
    for (size_t i = 0; i < 3u * n; ++i)
        if (!std::isfinite(positions[i])) return PrepareStatus::nonFinitePosition;

    if (!cache.ready || cache.geometry.featureHeight != g.featureHeight ||
        cache.geometry.featureWidth != g.featureWidth || cache.geometry.modelHeight != g.modelHeight ||
        cache.geometry.modelWidth != g.modelWidth) {
        cache.x = {}; cache.y = {}; cache.geometry = g; cache.ready = true;
    }
    const auto coordinate = [](float position, int32_t model, int32_t extent,
                               std::array<AxisTapCache::Entry, 1024>& entries) {
        uint32_t bits; std::memcpy(&bits, &position, sizeof(bits));
        const uint32_t hash = ((bits ^ (bits >> 16u)) * 2654435761u) >> 22u;
        auto& entry = entries[hash];
        if (!entry.valid || entry.bits != bits) {
            // Exactly the reference normalization/unnormalization, including FP32 rounding.
            const float normalized = 2.0f * (position * static_cast<float>(model)) /
                                     static_cast<float>(model - 1) - 1.0f;
            const float value = ((normalized + 1.0f) / 2.0f) * static_cast<float>(extent - 1);
            entry = {bits, value, true};
        }
        return entry.coordinate;
    };
    const dagr_image::Geometry reference{1, g.featureHeight, g.featureWidth,
                                         g.modelHeight, g.modelWidth};
    for (int32_t i = 0; i < nodeCount; ++i) {
        TapRecord record{{-1, -1, -1, -1}, {0.0f, 0.0f, 0.0f, 0.0f}};
        dagr_image::Taps taps{};
        bool valid;
        const float px = positions[3 * i], py = positions[3 * i + 1];
        if (!(px >= 0.0f && px < 1.0f && py >= 0.0f && py < 1.0f)) {
            // Preserve the generic reference's behavior for extreme/foreign domains.
            valid = dagr_image::taps(reference, positions, i, taps);
        } else {
            const float x = coordinate(px, g.modelWidth, g.featureWidth, cache.x);
            const float y = coordinate(py, g.modelHeight, g.featureHeight, cache.y);
            valid = !(x <= -1.0f || x >= static_cast<float>(g.featureWidth) ||
                      y <= -1.0f || y >= static_cast<float>(g.featureHeight));
            if (valid) {
                taps.x0 = dagr_image::sampleFloor(x); taps.y0 = dagr_image::sampleFloor(y);
                taps.x1 = taps.x0 + 1; taps.y1 = taps.y0 + 1;
                taps.nw = (static_cast<float>(taps.x1) - x) * (static_cast<float>(taps.y1) - y);
                taps.ne = (x - static_cast<float>(taps.x0)) * (static_cast<float>(taps.y1) - y);
                taps.sw = (static_cast<float>(taps.x1) - x) * (y - static_cast<float>(taps.y0));
                taps.se = (x - static_cast<float>(taps.x0)) * (y - static_cast<float>(taps.y0));
                taps.west = taps.x0 >= 0 && taps.x0 < g.featureWidth;
                taps.east = taps.x1 >= 0 && taps.x1 < g.featureWidth;
                taps.north = taps.y0 >= 0 && taps.y0 < g.featureHeight;
                taps.south = taps.y1 >= 0 && taps.y1 < g.featureHeight;
            }
        }
        if (valid) {
            const auto put = [&](int k, bool valid, int32_t x, int32_t y, float weight) {
                if (!valid) return;
                record.pixel[k] = y * g.featureWidth + x;
                record.weight[k] = weight;
            };
            put(0, taps.west && taps.north, taps.x0, taps.y0, taps.nw);
            put(1, taps.east && taps.north, taps.x1, taps.y0, taps.ne);
            put(2, taps.west && taps.south, taps.x0, taps.y1, taps.sw);
            put(3, taps.east && taps.south, taps.x1, taps.y1, taps.se);
        }
        records[i] = record;
    }
    return PrepareStatus::ok;
}

ArithmeticGuard classifyArithmetic(const float* feature, size_t featureElements,
                                   const TapRecord* records, size_t nodeCount) noexcept {
    ArithmeticGuard guard{};
    if ((featureElements != 0 && feature == nullptr) || (nodeCount != 0 && records == nullptr)) {
        guard.reasonMask = invalidStorage;
        return guard;
    }
    for (size_t i = 0; i < featureElements; ++i) {
        uint32_t bits;
        std::memcpy(&bits, feature + i, sizeof(bits));
        const uint32_t magnitude = bits & 0x7fffffffu;
        if (magnitude == 0) continue;
        guard.hasNonzeroFeature = true;
        const uint32_t encodedExponent = magnitude >> 23u;
        if (encodedExponent == 255u) { guard.reasonMask |= featureNonFinite; continue; }
        if (encodedExponent == 0u) { guard.reasonMask |= featureSubnormal; continue; }
        const int32_t exponent = static_cast<int32_t>(encodedExponent) - 127;
        guard.featureMinExponent = std::min(guard.featureMinExponent, exponent);
        if (exponent >= 125) guard.reasonMask |= featureMagnitude;
    }
    for (size_t i = 0; i < nodeCount; ++i) {
        for (uint32_t k = 0; k < 4; ++k) {
            if (records[i].pixel[k] < 0) continue;
            uint32_t bits;
            std::memcpy(&bits, &records[i].weight[k], sizeof(bits));
            const uint32_t magnitude = bits & 0x7fffffffu;
            if (magnitude == 0) continue;  // Both zero signs are allowed.
            guard.hasNonzeroTap = true;
            if ((bits >> 31u) != 0u || magnitude > 0x3f800000u) {
                guard.reasonMask |= tapRange; continue;
            }
            const uint32_t encodedExponent = magnitude >> 23u;
            if (encodedExponent == 0u) { guard.reasonMask |= tapSubnormal; continue; }
            guard.tapMinExponent = std::min(guard.tapMinExponent,
                                           static_cast<int32_t>(encodedExponent) - 127);
        }
    }
    // With L=Ef+Ew>=-102 every rounded product and partial sum is an integer
    // multiple of 2^(L-23)>=2^-125, so no nonzero intermediate is subnormal.
    // Four products with |feature|<2^125 and tap<=1 cannot overflow binary32.
    // All-zero sides skip the exponent test only after all other checks above.
    if (guard.hasNonzeroFeature && guard.hasNonzeroTap &&
        guard.featureMinExponent + guard.tapMinExponent < -102)
        guard.reasonMask |= exponentRisk;
    return guard;
}

PreparedArithmetic prepareTapsAndClassifyArithmetic(
    const Geometry& g, const float* positions, size_t positionElements,
    int32_t nodeCount, TapRecord* records, size_t recordCapacity,
    const float* feature, size_t featureElements) noexcept {
    // Keep the reference entry points above independent for differential tests.
    // This validation deliberately has the same order as prepareTaps, including
    // checking every active position before any output write or feature access.
    if (g.featureHeight <= 0 || g.featureWidth <= 0 || g.modelHeight <= 1 ||
        g.modelWidth <= 1 || static_cast<int64_t>(g.featureHeight) * g.featureWidth >
                                    std::numeric_limits<int32_t>::max())
        return {PrepareStatus::invalidGeometry, {}};
    if (nodeCount < 0 || nodeCount > std::numeric_limits<int32_t>::max() / 3)
        return {PrepareStatus::invalidNodeCount, {}};
    const size_t n = static_cast<size_t>(nodeCount);
    if (positionElements < 3u * n) return {PrepareStatus::shortPositions, {}};
    if (recordCapacity < n) return {PrepareStatus::shortOutput, {}};
    if (n != 0) {
        if (positions == nullptr || records == nullptr) return {PrepareStatus::nullStorage, {}};
        const uintptr_t inStart = reinterpret_cast<uintptr_t>(positions);
        const uintptr_t outStart = reinterpret_cast<uintptr_t>(records);
        constexpr uintptr_t addressMax = std::numeric_limits<uintptr_t>::max();
        if (n > addressMax / (3u * sizeof(float)) || n > addressMax / sizeof(TapRecord))
            return {PrepareStatus::addressOverflow, {}};
        const uintptr_t inBytes = n * 3u * sizeof(float), outBytes = n * sizeof(TapRecord);
        if (inStart > addressMax - inBytes || outStart > addressMax - outBytes)
            return {PrepareStatus::addressOverflow, {}};
        if (inStart < outStart + outBytes && outStart < inStart + inBytes)
            return {PrepareStatus::overlappingStorage, {}};
        for (size_t i = 0; i < 3u * n; ++i)
            if (!std::isfinite(positions[i])) return {PrepareStatus::nonFinitePosition, {}};
    }

    ArithmeticGuard tapGuard{};
    const dagr_image::Geometry reference{1, g.featureHeight, g.featureWidth,
                                         g.modelHeight, g.modelWidth};
    for (int32_t i = 0; i < nodeCount; ++i) {
        TapRecord record{{-1, -1, -1, -1}, {0.0f, 0.0f, 0.0f, 0.0f}};
        dagr_image::Taps taps{};
        if (dagr_image::taps(reference, positions, i, taps)) {
            const auto put = [&](int k, bool valid, int32_t x, int32_t y, float weight) {
                if (!valid) return;
                record.pixel[k] = y * g.featureWidth + x;
                record.weight[k] = weight;
                // Integer encoding checks are the reference tap loop's checks,
                // performed on the exact value that is written to the record.
                uint32_t bits;
                std::memcpy(&bits, &weight, sizeof(bits));
                const uint32_t magnitude = bits & 0x7fffffffu;
                if (magnitude == 0) return;
                tapGuard.hasNonzeroTap = true;
                if ((bits >> 31u) != 0u || magnitude > 0x3f800000u) {
                    tapGuard.reasonMask |= tapRange; return;
                }
                const uint32_t encodedExponent = magnitude >> 23u;
                if (encodedExponent == 0u) { tapGuard.reasonMask |= tapSubnormal; return; }
                tapGuard.tapMinExponent = std::min(tapGuard.tapMinExponent,
                                                   static_cast<int32_t>(encodedExponent) - 127);
            };
            put(0, taps.west && taps.north, taps.x0, taps.y0, taps.nw);
            put(1, taps.east && taps.north, taps.x1, taps.y0, taps.ne);
            put(2, taps.west && taps.south, taps.x0, taps.y1, taps.sw);
            put(3, taps.east && taps.south, taps.x1, taps.y1, taps.se);
        }
        records[i] = record;
    }

    // Reuse the original full feature scan. A missing nonempty feature span must
    // return only invalidStorage with default fields, just as the reference does
    // before looking at any tap. Scanning after generation also preserves the
    // reference's read order if the caller's feature span aliases record output.
    ArithmeticGuard guard = classifyArithmetic(feature, featureElements, nullptr, 0);
    if ((guard.reasonMask & invalidStorage) != 0) return {PrepareStatus::ok, guard};
    guard.reasonMask |= tapGuard.reasonMask;
    guard.tapMinExponent = tapGuard.tapMinExponent;
    guard.hasNonzeroTap = tapGuard.hasNonzeroTap;
    if (guard.hasNonzeroFeature && guard.hasNonzeroTap &&
        guard.featureMinExponent + guard.tapMinExponent < -102)
        guard.reasonMask |= exponentRisk;
    return {PrepareStatus::ok, guard};
}

void sampleCpuReference(const Geometry& g, int32_t imageChannels,
                        const float* feature, const float* positions, int32_t nodeCount,
                        const float* events, int32_t eventChannels, float* output,
                        std::vector<float>& channelLastScratch) {
    if (imageChannels <= 0 || eventChannels <= 0 ||
        imageChannels > std::numeric_limits<int32_t>::max() - eventChannels ||
        prepareTaps(g, nullptr, 0, 0, nullptr, 0) != PrepareStatus::ok || nodeCount < 0 ||
        nodeCount > std::numeric_limits<int32_t>::max() / 3)
        throw std::runtime_error("invalid CPU pool image shape");
    if (nodeCount == 0) return;
    if (feature == nullptr || positions == nullptr || events == nullptr || output == nullptr)
        throw std::runtime_error("null CPU pool image storage");
    const uint64_t elements = static_cast<uint64_t>(g.featureHeight) * g.featureWidth * imageChannels;
    if (elements > channelLastScratch.max_size())
        throw std::runtime_error("CPU pool image scratch exceeds address capacity");
    channelLastScratch.resize(static_cast<size_t>(elements));
    const dagr_image::Geometry reference{imageChannels, g.featureHeight, g.featureWidth, g.modelHeight, g.modelWidth};
    dagr_image::transposeChannelLast(reference, feature, channelLastScratch.data());
    dagr_image::sampleInto(reference, channelLastScratch.data(), positions, nodeCount,
                           events, eventChannels, output, eventChannels + imageChannels, eventChannels);
}

}  // namespace dagr_image_gpu
