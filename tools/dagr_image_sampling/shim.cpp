#include "dagr_image_sampling_core.h"
extern "C" {
void dagr_sample_reference(int32_t C, int32_t H, int32_t W, int32_t mh, int32_t mw,
                           const float* feature, const float* pos, int32_t n, float* out) {
    dagr_image::Geometry g{C, H, W, mh, mw};
    dagr_image::sampleReference(g, feature, pos, n, out);
}
void dagr_sample_into(int32_t C, int32_t H, int32_t W, int32_t mh, int32_t mw,
                      const float* feature, const float* pos, int32_t n,
                      const float* eventValues, int32_t eventChannels, float* out, int32_t stride, int32_t imageOffset) {
    dagr_image::Geometry g{C, H, W, mh, mw};
    std::vector<float> scratch(static_cast<std::size_t>(C) * H * W);
    dagr_image::transposeChannelLast(g, feature, scratch.data());
    dagr_image::sampleInto(g, scratch.data(), pos, n, eventValues, eventChannels, out, stride, imageOffset);
}
}
