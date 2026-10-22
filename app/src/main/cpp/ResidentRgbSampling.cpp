#include "ResidentRgbSampling.h"
#include "dagr_image_sampling_core.h"
#include <limits>
#include <stdexcept>

namespace dagr_resident {
void sampleRgbCpuReference(const dagr_image_gpu::Geometry& g,
                          const float* feature, const float* positions, uint32_t nodes,
                          float* output, std::vector<float>& scratch) {
    if(nodes>uint32_t(std::numeric_limits<int32_t>::max()/3) ||
       dagr_image_gpu::prepareTaps(g,nullptr,0,0,nullptr,0)!=dagr_image_gpu::PrepareStatus::ok)
        throw std::invalid_argument("resident RGB sample geometry");
    if(nodes==0)return;
    if(!feature || !positions || !output)throw std::invalid_argument("resident RGB sample storage");
    const uint64_t elements=uint64_t(g.featureHeight)*g.featureWidth*64;
    if(elements>scratch.max_size())throw std::invalid_argument("resident RGB sample capacity");
    scratch.resize(size_t(elements));
    const dagr_image::Geometry original{64,g.featureHeight,g.featureWidth,g.modelHeight,g.modelWidth};
    dagr_image::transposeChannelLast(original,feature,scratch.data());
    // Same production sampler, including align_corners, zero padding, all four
    // terms in their original order, and signed-zero/subnormal handling.
    dagr_image::sampleInto(original,scratch.data(),positions,int32_t(nodes),nullptr,0,output,64,0);
}
}
