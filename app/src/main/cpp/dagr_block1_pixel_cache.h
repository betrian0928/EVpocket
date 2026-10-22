#pragma once
#include "dagr_image_sampling_core.h"
#include <cstdint>
#include <cstring>

namespace dagr_image {
struct Block1PixelCacheCounts { uint64_t hits=0, misses=0, fallback=0; };

// The caller clears valid[320*215] for EACH feature map/call and supplies independent
// [320*215,16] scratch. Only exact model-grid coordinates share samples. Other positions
// retain the original single-row calculation; t never participates in image sampling.
inline Block1PixelCacheCounts sampleBlock1PixelCached(const float* channelLast,
        const float* positions, int32_t nodes, float* packed, float* samples, uint8_t* valid) {
    const Geometry geometry{16,108,160,215,320};
    Block1PixelCacheCounts counts;
    for(int32_t i=0;i<nodes;++i) {
        const float px=positions[3*i],py=positions[3*i+1];
        const int x=px>=0.f && px<1.f ? static_cast<int>(px*320.f+1e-3f) : -1;
        const int y=py>=0.f && py<1.f ? static_cast<int>(py*215.f+1e-3f) : -1;
        float* row=packed+static_cast<size_t>(i)*19;
        if(x>=0 && x<320 && y>=0 && y<215 && px==static_cast<float>(x)/320.f && py==static_cast<float>(y)/215.f) {
            const size_t key=static_cast<size_t>(y)*320+x;
            float* cached=samples+key*16;
            if(!valid[key]) {
                sampleInto(geometry,channelLast,positions+3*i,1,nullptr,0,cached,16,0);
                valid[key]=1;counts.misses++;
            } else counts.hits++;
            std::memcpy(row+1,cached,16*sizeof(float));
        } else {
            sampleInto(geometry,channelLast,positions+3*i,1,nullptr,0,row,19,1);
            counts.fallback++;
        }
    }
    return counts;
}
}
