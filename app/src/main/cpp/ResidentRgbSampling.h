#pragma once
#include "dagr_image_gpu_prepare.h"

namespace dagr_resident {
// Kept in its own translation unit: the original sampling core changes floating
// point contraction settings and must not be included into dagr_engine.cpp.
void sampleRgbCpuReference(const dagr_image_gpu::Geometry& geometry,
                          const float* feature, const float* positions, uint32_t nodes,
                          float* output, std::vector<float>& channelLastScratch);
}
