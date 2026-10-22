// Scheduling experiment: exact existing CPU preparation on private storage while
// block1's GPU command is in flight. No GPU buffer is accessed by compute().
#pragma once
#include "dagr_image_gpu_prepare.h"
#include <chrono>
#include <cstring>
#include <vector>

struct DagrPoolPrepareAhead {
    bool armed=false, ready=false;
    int mode=0, slot=-1;
    uint32_t nodes=0;
    dagr_image_gpu::Geometry geometry{};
    std::vector<float> positions, feature;
    std::vector<dagr_image_gpu::TapRecord> taps;
    dagr_image_gpu::ArithmeticGuard arithmetic{};
    // armed, computed, consumed, mismatch, preparation failure, last compute ns,
    // last compare/copy ns, last nodes, last reason mask, last execution mode.
    int64_t stats[10]{};

    void clear() noexcept { armed=false; ready=false; }
    void compute(int expectedMode) noexcept {
        if (!armed || mode!=expectedMode) return;
        armed=false;
        const auto start=std::chrono::steady_clock::now();
        const auto status=dagr_image_gpu::prepareTaps(geometry,positions.data(),positions.size(),
            static_cast<int32_t>(nodes),taps.data(),taps.size());
        if (status==dagr_image_gpu::PrepareStatus::ok) {
            arithmetic=dagr_image_gpu::classifyArithmetic(feature.data(),feature.size(),taps.data(),nodes);
            ready=true; ++stats[1]; stats[8]=arithmetic.reasonMask;
        } else { ready=false; ++stats[4]; }
        stats[5]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        stats[7]=nodes; stats[9]=expectedMode;
    }

    bool consume(int currentSlot,const dagr_image_gpu::Geometry& g,uint32_t n,
                 const float* pos,const float* feat,size_t featureCount,
                 dagr_image_gpu::TapRecord* output,dagr_image_gpu::ArithmeticGuard& guard) noexcept {
        if (!ready) return false;
        ready=false; // Single use, including mismatches. Never trust array identity.
        const auto start=std::chrono::steady_clock::now();
        const bool match=slot==currentSlot && n==nodes && featureCount==feature.size() &&
            g.featureHeight==geometry.featureHeight && g.featureWidth==geometry.featureWidth &&
            g.modelHeight==geometry.modelHeight && g.modelWidth==geometry.modelWidth &&
            std::memcmp(pos,positions.data(),positions.size()*sizeof(float))==0 &&
            std::memcmp(feat,feature.data(),feature.size()*sizeof(float))==0;
        if (match) {
            std::memcpy(output,taps.data(),taps.size()*sizeof(taps[0]));
            guard=arithmetic; ++stats[2];
        } else ++stats[3];
        stats[6]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        return match;
    }
};
