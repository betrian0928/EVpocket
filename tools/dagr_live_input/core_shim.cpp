// Desktop shim: exposes the JNI-free core to ctypes for the conformance check.
#include "dagr_live_input_core.h"
extern "C" {
int32_t dagr_live_advance(const int32_t* xyp, const int32_t* ts, int32_t begin, int32_t end,
                          float x1, float y1, float x2, float y2, int32_t rotation,
                          int64_t* state, float* pos, float* pol) {
    dagr_live::Roi roi{x1, y1, x2, y2, rotation};
    return dagr_live::advance(xyp, ts, begin, end, roi, state, pos, pol);
}
int32_t dagr_live_map(float x1, float y1, float x2, float y2, int32_t rotation, int32_t x, int32_t y) {
    dagr_live::Roi roi{x1, y1, x2, y2, rotation};
    return dagr_live::mapEvent(roi, x, y);
}
}
