#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace dagr_pool_output {

struct Region {
    uint32_t sourceOffset;
    uint32_t targetOffset;
    uint32_t count;
};

// GPU edges are [sources(capacity), destinations(capacity)]. Java's active prefix is
// [sources(count), destinations(count)]; the capacity tail must remain untouched.
inline std::array<Region, 2> packedEdgeRegions(uint32_t count, uint32_t capacity) {
    if (count > capacity || capacity > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) / 2u)
        throw std::runtime_error("pool packed edge region exceeds JNI array limits");
    return {{{0u, 0u, count}, {capacity, count, count}}};
}

}  // namespace dagr_pool_output
