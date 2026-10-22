#include <jni.h>

#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kLogTag[] = "SslaLiteVulkan";
constexpr char kShaderAsset[] = "shaders/ssla_lite_tile.comp.spv";
// Shape is configurable so the same kernel can time MOS_S's four stages
// (hidden 12/24/48/96, 2 layers each) without a second implementation.
constexpr uint32_t kMaxLayerCount = 16;
// The shader keeps its per-tile working vectors in 128-float shared arrays.
constexpr uint32_t kMaxStateChannels = 128;
constexpr uint32_t kFeatureChannels = 6;
constexpr uint32_t kHeadChannels = 5;
constexpr uint64_t kFenceTimeoutNs = 5'000'000'000ULL;

void logError(const std::string& message) {
    __android_log_print(ANDROID_LOG_ERROR, kLogTag, "%s", message.c_str());
}

void throwJava(JNIEnv* env, const char* className, const std::string& message) {
    logError(message);
    jclass errorClass = env->FindClass(className);
    if (errorClass != nullptr) env->ThrowNew(errorClass, message.c_str());
}

void requireVk(VkResult result, const char* operation) {
    if (result == VK_SUCCESS) return;
    std::ostringstream message;
    message << operation << " failed with VkResult " << static_cast<int>(result);
    throw std::runtime_error(message.str());
}

struct MappedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool coherent = false;
};

/**
 * IEEE binary16 encode, round-to-nearest-even. Mirrors SslaLiteFp16.kt exactly; an implicit
 * __fp16 conversion is deliberately avoided because its rounding is toolchain-defined and
 * the CPU reference must see the identical values for parity to mean anything.
 */
inline float halfToFloat(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000U) << 16U;
    const uint32_t exponent = (static_cast<uint32_t>(half) >> 10U) & 0x1FU;
    const uint32_t mantissa = static_cast<uint32_t>(half) & 0x3FFU;
    uint32_t bits;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            uint32_t m = mantissa;
            int32_t e = -1;
            do { m <<= 1U; e++; } while ((m & 0x400U) == 0U);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23U) | ((m & 0x3FFU) << 13U);
        }
    } else if (exponent == 0x1FU) {
        bits = sign | 0x7F800000U | (mantissa << 13U);
    } else {
        bits = sign | ((exponent - 15U + 127U) << 23U) | (mantissa << 13U);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline uint16_t floatToHalf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const int32_t rawExponent = static_cast<int32_t>((bits >> 23U) & 0xFFU);
    const uint32_t mantissa = bits & 0x7FFFFFU;
    const int32_t exponent = rawExponent - 127 + 15;

    if (exponent >= 0x1F) {
        if (rawExponent == 0xFF && mantissa != 0U) return static_cast<uint16_t>(sign | 0x7E00U);
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<uint16_t>(sign);
        const uint32_t shifted = mantissa | 0x800000U;
        const int32_t shift = 14 - exponent;
        const uint32_t result = shifted >> shift;
        const uint32_t roundBit = 1U << (shift - 1);
        const uint32_t remainder = shifted & ((1U << shift) - 1U);
        const uint32_t rounded =
            (remainder > roundBit || (remainder == roundBit && (result & 1U) != 0U))
                ? result + 1U
                : result;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t result = (static_cast<uint32_t>(exponent) << 10U) | (mantissa >> 13U);
    const uint32_t remainder = mantissa & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (result & 1U) != 0U)) {
        return static_cast<uint16_t>(sign | (result + 1U));
    }
    return static_cast<uint16_t>(sign | result);
}

struct PushConstants {
    uint32_t activeCount;
    uint32_t layer;
    uint32_t mode;
    uint32_t tileCount;
    uint32_t stateChannels;
    uint32_t featureChannels;
    // Weight-block offsets in the shader scale with the layer count, so it has to travel
    // with every dispatch rather than being a compile-time constant on either side.
    uint32_t layerCount;
    uint32_t tilesPerGroup;
    uint32_t gridX;
    uint32_t tileSizePx;
    uint32_t sensorWidth;
    uint32_t sensorHeight;
    uint32_t activeFromControl;
};

static_assert(sizeof(PushConstants) == 52);

class Engine {
public:
    /**
     * Replaces the seed-generated weights with a trained checkpoint. The layout is the
     * kernel's own order (see the shader header); a length mismatch is rejected rather
     * than padded, because a silently truncated upload would run and produce plausible
     * nonsense. Persistent state is cleared: it was accumulated under the old weights.
     */
    void loadWeights(JNIEnv* env, jfloatArray source) {
        ensureHealthy();
        waitForPreviousWork();
        const auto length = static_cast<uint32_t>(env->GetArrayLength(source));
        if (length != weightCount_) {
            throw std::invalid_argument(
                "weight array length " + std::to_string(length) +
                " does not match this shape's " + std::to_string(weightCount_)
            );
        }
        std::vector<float> staging(weightCount_);
        env->GetFloatArrayRegion(source, 0, static_cast<jsize>(weightCount_), staging.data());
        if (env->ExceptionCheck()) throw std::runtime_error("weight upload copy failed");
        for (uint32_t index = 0; index < weightCount_; ++index) {
            if (!std::isfinite(staging[index])) {
                throw std::invalid_argument("uploaded weight contains NaN or infinity");
            }
        }
        quantisePackAndHash(staging.data());
        inFlight_ = false;
        clearBuffer(state_);
        clearBuffer(scratchA_);
        clearBuffer(scratchB_);
        clearBuffer(head_);
    }

    uint32_t weightCount() const { return weightCount_; }

    void setFrontendGeometry(uint32_t gridX, uint32_t tilePx, uint32_t width, uint32_t height) {
        if (gridX == 0 || tilePx == 0 || width == 0 || height == 0) {
            throw std::invalid_argument("frontend geometry must be positive");
        }
        frontendGridX_ = gridX;
        frontendTilePx_ = tilePx;
        frontendSensorW_ = width;
        frontendSensorH_ = height;
    }

    /**
     * Fused-frontend submission: raw packed events in, the GPU does the binning, the 3x3
     * merge, feature construction, compaction and the layer/head passes in one command
     * buffer, sized by indirect dispatches off the GPU-side active counter. The CPU's
     * per-event work collapses to one memcpy; nothing here touches the layer arithmetic,
     * which is the same parity-locked code path the descriptor route uses.
     */
    void submitEvents(JNIEnv* env, jintArray xyp, jint count) {
        ensureHealthy();
        if (inFlight_) {
            throw std::logic_error("a dispatch is already in flight; await it before submitting");
        }
        if (frontendGridX_ == 0) {
            throw std::logic_error("frontend geometry not set");
        }
        if (count <= 0 || static_cast<uint32_t>(count) > kMaxEventsPerWindow) {
            throw std::invalid_argument("event count outside 1..65536");
        }
        if (env->GetArrayLength(xyp) < count) {
            throw std::invalid_argument("event array shorter than count");
        }
        env->GetIntArrayRegion(xyp, 0, count, static_cast<jint*>(events_.mapped));
        if (env->ExceptionCheck()) throw std::runtime_error("event upload copy failed");
        flush(events_);

        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &beginInfo), "vkBeginCommandBuffer");
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 2);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, 0);
        }
        vkCmdFillBuffer(commandBuffer_, accum_.buffer, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(commandBuffer_, control_.buffer, 0, VK_WHOLE_SIZE, 0);
        VkMemoryBarrier fillBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        fillBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fillBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            commandBuffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fillBarrier, 0, nullptr, 0, nullptr
        );
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(
            commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_,
            0, 1, &descriptorSet_, 0, nullptr
        );

        PushConstants scatter{
            static_cast<uint32_t>(count), 0, 2, tileCount_, stateChannels_,
            kFeatureChannels, layerCount_, tilesPerGroup_,
            frontendGridX_, frontendTilePx_, frontendSensorW_, frontendSensorH_, 0U
        };
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(scatter), &scatter);
        vkCmdDispatch(commandBuffer_, (static_cast<uint32_t>(count) + 63U) / 64U, 1, 1);
        shaderBarrier();

        PushConstants compact = scatter;
        compact.mode = 3;
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(compact), &compact);
        vkCmdDispatch(commandBuffer_, (tileCount_ + 63U) / 64U, 1, 1);
        shaderBarrier();

        PushConstants prep = scatter;
        prep.mode = 4;
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(prep), &prep);
        vkCmdDispatch(commandBuffer_, 1, 1, 1);
        VkMemoryBarrier indirectBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        indirectBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        indirectBarrier.dstAccessMask =
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(
            commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &indirectBarrier, 0, nullptr, 0, nullptr
        );

        for (uint32_t layer = 0; layer < layerCount_; ++layer) {
            PushConstants constants{
                maxActiveTiles_, layer, 0, tileCount_, stateChannels_,
                kFeatureChannels, layerCount_, tilesPerGroup_,
                frontendGridX_, frontendTilePx_, frontendSensorW_, frontendSensorH_, 1U
            };
            vkCmdPushConstants(commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(constants), &constants);
            vkCmdDispatchIndirect(commandBuffer_, control_.buffer, 4 * sizeof(uint32_t));
            shaderBarrier();
        }
        PushConstants headConstants{
            maxActiveTiles_, layerCount_ - 1, 1, tileCount_, stateChannels_,
            kFeatureChannels, layerCount_, tilesPerGroup_,
            frontendGridX_, frontendTilePx_, frontendSensorW_, frontendSensorH_, 1U
        };
        vkCmdPushConstants(commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(headConstants), &headConstants);
        vkCmdDispatchIndirect(commandBuffer_, control_.buffer, 8 * sizeof(uint32_t));

        VkMemoryBarrier hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            commandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0, nullptr, 0, nullptr
        );
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 1);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer_;
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        const VkResult submitResult = vkQueueSubmit(queue_, 1, &submitInfo, fence_);
        if (submitResult != VK_SUCCESS) {
            poisoned_ = true;
            requireVk(submitResult, "vkQueueSubmit");
        }
        inFlight_ = true;
        inFlightEvents_ = true;
        inFlightActiveCount_ = maxActiveTiles_;
    }

    /** Completes a fused submission: returns the GPU-determined active count after copying
     *  the compacted tile ids and head outputs out. Failure semantics match awaitDispatch:
     *  the state may have advanced, so anything wrong here poisons the engine. */
    int32_t awaitEvents(JNIEnv* env, jintArray idsOut, jfloatArray headOut, jlongArray statsOut) {
        ensureHealthy();
        if (!inFlight_ || !inFlightEvents_) {
            throw std::logic_error("no fused dispatch is in flight to await");
        }
        inFlight_ = false;
        inFlightEvents_ = false;
        const auto hostStarted = std::chrono::steady_clock::now();
        try {
            VkResult waitResult = VK_TIMEOUT;
            if (spinWaitBudgetNs_ > 0) {
                const auto spinDeadline = std::chrono::steady_clock::now() +
                    std::chrono::nanoseconds(spinWaitBudgetNs_);
                do {
                    const VkResult status = vkGetFenceStatus(device_, fence_);
                    if (status == VK_SUCCESS) { waitResult = VK_SUCCESS; break; }
                    if (status != VK_NOT_READY) { waitResult = status; break; }
#if defined(__aarch64__) || defined(__arm__)
                    __asm__ __volatile__("yield" ::: "memory");
#endif
                } while (std::chrono::steady_clock::now() < spinDeadline);
            }
            if (waitResult == VK_TIMEOUT) {
                waitResult = vkWaitForFences(device_, 1, &fence_, VK_TRUE, kFenceTimeoutNs);
            }
            if (waitResult == VK_TIMEOUT) {
                poisonAndThrow("Vulkan dispatch exceeded the 5 second safety timeout");
            }
            if (waitResult != VK_SUCCESS) {
                poisoned_ = true;
                requireVk(waitResult, "vkWaitForFences");
            }
            invalidate(control_);
            uint32_t activeCount = static_cast<const uint32_t*>(control_.mapped)[0];
            if (activeCount > maxActiveTiles_) activeCount = maxActiveTiles_;
            if (env->GetArrayLength(idsOut) < static_cast<jsize>(activeCount) ||
                env->GetArrayLength(headOut) <
                    static_cast<jsize>(activeCount * kHeadChannels)) {
                poisonAndThrow("fused output arrays are smaller than the active count");
            }
            invalidate(activeTiles_);
            invalidate(head_);
            if (activeCount > 0) {
                env->SetIntArrayRegion(
                    idsOut, 0, static_cast<jsize>(activeCount),
                    static_cast<const jint*>(activeTiles_.mapped));
                env->SetFloatArrayRegion(
                    headOut, 0, static_cast<jsize>(activeCount * kHeadChannels),
                    static_cast<const jfloat*>(head_.mapped));
                if (env->ExceptionCheck()) throw std::runtime_error("fused output copy failed");
            }
            const int64_t blockedNanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - hostStarted).count();
            submitWaitNanos_ += blockedNanos;
            submitWaitSamples_ += 1;
            jlong stats[2] = {readGpuNanos(), blockedNanos};
            env->SetLongArrayRegion(statsOut, 0, 2, stats);
            return static_cast<int32_t>(activeCount);
        } catch (...) {
            poisoned_ = true;
            throw;
        }
    }

    void setSpinWaitBudgetNs(int64_t budgetNs) {
        spinWaitBudgetNs_ = budgetNs < 0 ? 0 : budgetNs;
    }

    /** Accumulated submit->fence wall time across dispatches. */
    int64_t submitWaitNanos() const { return submitWaitNanos_; }

    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    ~Engine() {
        if (poisoned_) {
            // A timed-out/device-lost queue may never make forward progress. Vulkan does not
            // provide a bounded way to reclaim resources still owned by such a device, so
            // deliberately leak this one process-lifetime engine instead of defeating the
            // dispatch timeout with an unbounded vkDeviceWaitIdle/destruction path.
            logError("abandoning poisoned Vulkan engine after a bounded failure");
            return;
        }
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
        if (device_ != VK_NULL_HANDLE && queryPool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(device_, queryPool_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(device_, fence_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && commandPool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, commandPool_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, pipeline_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && pipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && descriptorPool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE && descriptorSetLayout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
        }
        if (device_ != VK_NULL_HANDLE) {
            destroyBuffer(activeTiles_);
            destroyBuffer(features_);
            destroyBuffer(state_);
            destroyBuffer(scratchA_);
            destroyBuffer(scratchB_);
            destroyBuffer(weights_);
            destroyBuffer(events_);
            destroyBuffer(accum_);
            destroyBuffer(control_);
            destroyBuffer(head_);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
    }

    void initialize(
        AAssetManager* assetManager,
        uint32_t tileCount,
        uint32_t maxActiveTiles,
        uint32_t stateChannels,
        uint32_t featureChannels,
        uint32_t layers,
        uint32_t weightSeed
    ) {
        if (assetManager == nullptr) throw std::invalid_argument("Android AssetManager is null");
        if (tileCount == 0 || maxActiveTiles == 0) {
            throw std::invalid_argument("tileCount and maxActiveTiles must be positive");
        }
        if (featureChannels != kFeatureChannels) {
            throw std::invalid_argument("shader contract requires 6 input features");
        }
        if (stateChannels == 0 || stateChannels > kMaxStateChannels) {
            throw std::invalid_argument("stateChannels must be in 1..128");
        }
        if (stateChannels % 4 != 0) {
            // The shader's matvec loops advance four channels per step (vec4 loads).
            throw std::invalid_argument("stateChannels must be a multiple of 4");
        }
        if (layers == 0 || layers > kMaxLayerCount) {
            throw std::invalid_argument("layers must be in 1..16");
        }
        stateChannels_ = stateChannels;
        layerCount_ = layers;
        // Measured on device: five tiles per group (h=12) is 2.0x; two per group (h=24)
        // loses 23% -- the extra barriers and shared staging outweigh one shared weight
        // load between only two tiles. The slot path therefore needs at least four tiles
        // per group, i.e. h <= 16. Everything wider stays on the strided path.
        tilesPerGroup_ = stateChannels <= 16 ? (64U / stateChannels) : 1U;

        tileCount_ = tileCount;
        maxActiveTiles_ = maxActiveTiles;
        weightSeed_ = weightSeed;

        createInstance();
        selectPhysicalDevice();
        createDevice();
        createBuffers();
        initializeWeights();
        createDescriptors();
        createPipeline(assetManager);
        createCommandsAndQueries();
        reset();
    }

    /**
     * Switches the per-element upload contract checks. Strict is the default and every
     * correctness test runs under it; a throughput run may relax it and must record that it
     * did. This never changes what the shader computes.
     */
    void setStrictValidation(bool strict) { strictValidation_ = strict; }

    void reset() {
        inFlight_ = false;
        ensureHealthy();
        waitForPreviousWork();
        clearBuffer(state_);
        clearBuffer(scratchA_);
        clearBuffer(scratchB_);
        clearBuffer(head_);
    }

    void submitDispatch(
        JNIEnv* env,
        jintArray tileIds,
        jfloatArray inputFeatures,
        jint activeCount
    ) {
        ensureHealthy();
        if (inFlight_) {
            throw std::logic_error("a dispatch is already in flight; await it before submitting");
        }
        if (activeCount < 0 || static_cast<uint32_t>(activeCount) > maxActiveTiles_) {
            throw std::invalid_argument("activeCount exceeds the configured fixed budget");
        }
        const jsize tileArrayLength = env->GetArrayLength(tileIds);
        const jsize featureArrayLength = env->GetArrayLength(inputFeatures);
        const int64_t requiredFeatures = static_cast<int64_t>(activeCount) * kFeatureChannels;
        if (tileArrayLength < activeCount || featureArrayLength < requiredFeatures) {
            throw std::invalid_argument("dispatch arrays are shorter than activeCount requires");
        }
        if (activeCount == 0) {
            // Nothing reaches the GPU; the flight is a bookkeeping placeholder so the
            // submit/await pairing stays symmetric for the caller.
            inFlight_ = true;
            inFlightActiveCount_ = 0;
            return;
        }

        env->GetIntArrayRegion(
            tileIds,
            0,
            activeCount,
            reinterpret_cast<jint*>(activeTiles_.mapped)
        );
        env->GetFloatArrayRegion(
            inputFeatures,
            0,
            static_cast<jsize>(requiredFeatures),
            reinterpret_cast<jfloat*>(features_.mapped)
        );
        if (env->ExceptionCheck()) throw std::runtime_error("JNI array copy failed");

        // These are defense-in-depth contract checks over every element of the upload, and
        // they cost a full scalar pass over activeCount ids plus activeCount*6 features on
        // every dispatch. That is measurable at MOS_S shapes, so they are switchable: strict
        // stays the default and every correctness test runs under it, while a throughput run
        // may declare that it measured the relaxed path. Relaxing never changes what the
        // shader computes -- it only stops re-proving an invariant the scheduler establishes
        // by construction (buildDescriptor sorts and dedups) on the way in.
        if (strictValidation_) {
            const auto* copiedTiles = static_cast<const uint32_t*>(activeTiles_.mapped);
            for (jint index = 0; index < activeCount; ++index) {
                if (copiedTiles[index] >= tileCount_) {
                    throw std::invalid_argument(
                        "active tile id is outside the persistent state grid"
                    );
                }
                if (index > 0 && copiedTiles[index - 1] >= copiedTiles[index]) {
                    throw std::invalid_argument(
                        "active tile ids must be strictly increasing and unique"
                    );
                }
            }
            const auto* copiedFeatures = static_cast<const float*>(features_.mapped);
            for (int64_t index = 0; index < requiredFeatures; ++index) {
                if (!std::isfinite(copiedFeatures[index])) {
                    throw std::invalid_argument("input feature contains NaN or infinity");
                }
            }
        }
        flush(activeTiles_);
        flush(features_);

        requireVk(vkResetCommandBuffer(commandBuffer_, 0), "vkResetCommandBuffer");

        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(commandBuffer_, &beginInfo), "vkBeginCommandBuffer");

        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer_, queryPool_, 0, 2);
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool_, 0);
        }
        vkCmdBindPipeline(commandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(
            commandBuffer_,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout_,
            0,
            1,
            &descriptorSet_,
            0,
            nullptr
        );

        for (uint32_t layer = 0; layer < layerCount_; ++layer) {
            PushConstants constants{
                static_cast<uint32_t>(activeCount),
                layer,
                0,
                tileCount_,
                stateChannels_,
                kFeatureChannels,
                layerCount_,
                tilesPerGroup_,
                0U, 0U, 0U, 0U, 0U
            };
            vkCmdPushConstants(
                commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(constants), &constants
            );
            vkCmdDispatch(
                commandBuffer_,
                (static_cast<uint32_t>(activeCount) + tilesPerGroup_ - 1) / tilesPerGroup_,
                1,
                1
            );
            shaderBarrier();
        }

        PushConstants headConstants{
            static_cast<uint32_t>(activeCount),
            layerCount_ - 1,
            1,
            tileCount_,
            stateChannels_,
            kFeatureChannels,
            layerCount_,
            tilesPerGroup_,
            0U, 0U, 0U, 0U, 0U
        };
        vkCmdPushConstants(
            commandBuffer_, pipelineLayout_, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(headConstants), &headConstants
        );
        vkCmdDispatch(commandBuffer_, static_cast<uint32_t>(activeCount), 1, 1);

        VkMemoryBarrier hostBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(
            commandBuffer_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &hostBarrier,
            0,
            nullptr,
            0,
            nullptr
        );
        if (queryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool_, 1);
        }
        requireVk(vkEndCommandBuffer(commandBuffer_), "vkEndCommandBuffer");

        VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer_;
        // Keep the previous signaled fence intact until command recording has succeeded.
        // Otherwise a pre-submit recording error would leave a fence that can never signal.
        requireVk(vkResetFences(device_, 1, &fence_), "vkResetFences");
        const VkResult submitResult = vkQueueSubmit(queue_, 1, &submitInfo, fence_);
        if (submitResult != VK_SUCCESS) {
            poisoned_ = true;
            requireVk(submitResult, "vkQueueSubmit");
        }
        inFlight_ = true;
        inFlightActiveCount_ = static_cast<uint32_t>(activeCount);
    }

    /**
     * Completes the in-flight dispatch: waits on its fence and copies the head output out.
     * Deferring this until the next submission lets the GPU run behind event aggregation,
     * which removes the fence floor from the dispatch path. From submission onward the
     * recurrent state may already have changed, so any failure here must poison the
     * engine: retrying the same scheduler seed would apply the same events twice and
     * silently corrupt the persistent state.
     */
    std::pair<int64_t, int64_t> awaitDispatch(JNIEnv* env, jfloatArray output) {
        ensureHealthy();
        if (!inFlight_) {
            throw std::logic_error("no dispatch is in flight to await");
        }
        inFlight_ = false;
        if (inFlightActiveCount_ == 0) {
            return {0, timestampValidBits_ == 0 ? -1 : 0};
        }
        const int64_t requiredOutput =
            static_cast<int64_t>(inFlightActiveCount_) * kHeadChannels;
        if (env->GetArrayLength(output) < requiredOutput) {
            throw std::invalid_argument("output array is shorter than the in-flight dispatch");
        }
        const auto hostStarted = std::chrono::steady_clock::now();
        try {
            // A dispatch here is 0.14-0.56 ms of GPU work, but blocking on the fence cost a
            // measured 0.69 ms of pure submit->signal latency that did not scale with the
            // workload -- the sleep/wake round trip is more expensive than the job. Spin on
            // the fence status first and only block if the budget runs out, so a short job
            // is picked up as soon as it signals. Zero budget restores the blocking path.
            VkResult waitResult = VK_TIMEOUT;
            if (spinWaitBudgetNs_ > 0) {
                const auto spinDeadline =
                    std::chrono::steady_clock::now() +
                    std::chrono::nanoseconds(spinWaitBudgetNs_);
                do {
                    const VkResult status = vkGetFenceStatus(device_, fence_);
                    if (status == VK_SUCCESS) { waitResult = VK_SUCCESS; break; }
                    if (status != VK_NOT_READY) { waitResult = status; break; }
                    // No sched_yield here: the producer thread is runnable, so yielding
                    // hands the core away and the fence is noticed a scheduling quantum
                    // late. A bare pause keeps the poll tight for a sub-millisecond job.
#if defined(__aarch64__) || defined(__arm__)
                    __asm__ __volatile__("yield" ::: "memory");
#endif
                } while (std::chrono::steady_clock::now() < spinDeadline);
            }
            if (waitResult == VK_TIMEOUT) {
                waitResult = vkWaitForFences(device_, 1, &fence_, VK_TRUE, kFenceTimeoutNs);
            }
            if (waitResult == VK_TIMEOUT) {
                poisonAndThrow("Vulkan dispatch exceeded the 5 second safety timeout");
            }
            if (waitResult != VK_SUCCESS) {
                poisoned_ = true;
                requireVk(waitResult, "vkWaitForFences");
            }
            const auto hostFinished = std::chrono::steady_clock::now();
            const int64_t hostNanos = std::chrono::duration_cast<std::chrono::nanoseconds>(
                hostFinished - hostStarted
            ).count();

            invalidate(head_);
            env->SetFloatArrayRegion(
                output,
                0,
                static_cast<jsize>(requiredOutput),
                reinterpret_cast<const jfloat*>(head_.mapped)
            );
            if (env->ExceptionCheck()) throw std::runtime_error("JNI output copy failed");

            submitWaitNanos_ += hostNanos;
            submitWaitSamples_ += 1;
            return {hostNanos, readGpuNanos()};
        } catch (...) {
            poisoned_ = true;
            throw;
        }
    }

    void poisonAfterCommittedFailure() noexcept {
        poisoned_ = true;
    }

    std::string description() const {
        std::ostringstream value;
        value << properties_.deviceName
              << "|api=" << VK_VERSION_MAJOR(properties_.apiVersion)
              << '.' << VK_VERSION_MINOR(properties_.apiVersion)
              << '.' << VK_VERSION_PATCH(properties_.apiVersion)
              << "|driver=" << properties_.driverVersion
              << "|queueFamily=" << queueFamilyIndex_
              << "|timestampBits=" << timestampValidBits_
              << "|weightSeed=" << weightSeed_
              << "|weightFnv1a64=" << std::hex << std::setw(16) << std::setfill('0')
              << weightHash_;
        return value.str();
    }

private:
    void ensureHealthy() const {
        if (poisoned_) {
            throw std::runtime_error("Vulkan engine is poisoned after an earlier bounded failure");
        }
    }

    [[noreturn]] void poisonAndThrow(const char* message) {
        poisoned_ = true;
        throw std::runtime_error(message);
    }

    void createInstance() {
        VkApplicationInfo applicationInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        applicationInfo.pApplicationName = "HandyEvent SSLA-lite";
        applicationInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        applicationInfo.pEngineName = "fixed-sparse-state";
        applicationInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        applicationInfo.apiVersion = VK_API_VERSION_1_0;

        VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        createInfo.pApplicationInfo = &applicationInfo;
        requireVk(vkCreateInstance(&createInfo, nullptr, &instance_), "vkCreateInstance");
    }

    void selectPhysicalDevice() {
        uint32_t deviceCount = 0;
        requireVk(vkEnumeratePhysicalDevices(instance_, &deviceCount, nullptr),
                  "vkEnumeratePhysicalDevices(count)");
        if (deviceCount == 0) throw std::runtime_error("no Vulkan physical device is available");
        std::vector<VkPhysicalDevice> devices(deviceCount);
        requireVk(vkEnumeratePhysicalDevices(instance_, &deviceCount, devices.data()),
                  "vkEnumeratePhysicalDevices(list)");

        int bestScore = std::numeric_limits<int>::min();
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties candidateProperties{};
            vkGetPhysicalDeviceProperties(candidate, &candidateProperties);
            uint32_t familyCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
            std::vector<VkQueueFamilyProperties> families(familyCount);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());
            for (uint32_t family = 0; family < familyCount; ++family) {
                if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 ||
                    families[family].queueCount == 0) continue;
                int score = (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0 ? 100 : 0;
                // Prefer an auditable GPU-time signal over a dedicated queue that cannot
                // timestamp work. Host end-to-end timing remains available either way.
                if (families[family].timestampValidBits > 0) score += 1'000;
                if (candidateProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 20;
                if (candidateProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 10;
                if (score > bestScore) {
                    bestScore = score;
                    physicalDevice_ = candidate;
                    properties_ = candidateProperties;
                    queueFamilyIndex_ = family;
                    timestampValidBits_ = families[family].timestampValidBits;
                }
            }
        }
        if (physicalDevice_ == VK_NULL_HANDLE) {
            throw std::runtime_error("no Vulkan compute queue is available");
        }
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memoryProperties_);
    }

    void createDevice() {
        const float priority = 1.0F;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = queueFamilyIndex_;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;

        VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        createInfo.queueCreateInfoCount = 1;
        createInfo.pQueueCreateInfos = &queueInfo;
        requireVk(vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, queueFamilyIndex_, 0, &queue_);
    }

    void createBuffers() {
        const VkDeviceSize activeBytes = sizeof(uint32_t) * maxActiveTiles_;
        const VkDeviceSize featureBytes = sizeof(float) * maxActiveTiles_ * kFeatureChannels;
        const VkDeviceSize stateBytes = sizeof(float) * layerCount_ * tileCount_ * stateChannels_;
        const VkDeviceSize scratchBytes = sizeof(float) * maxActiveTiles_ * stateChannels_;
        // [Win h*F][per layer Wq|Wv|Wg|Wo h*h][per layer gamma h | beta h][headW 5h][headB 5]
        const uint32_t inputWeights = stateChannels_ * kFeatureChannels;
        const uint32_t matrixWeights = layerCount_ * 4 * stateChannels_ * stateChannels_;
        const uint32_t normWeights = layerCount_ * 2 * stateChannels_;
        const uint32_t headWeights = kHeadChannels * stateChannels_ + kHeadChannels;
        weightCount_ = inputWeights + matrixWeights + normWeights + headWeights;

        activeTiles_ = createMappedBuffer(activeBytes);
        features_ = createMappedBuffer(featureBytes);
        state_ = createMappedBuffer(stateBytes);
        scratchA_ = createMappedBuffer(scratchBytes);
        scratchB_ = createMappedBuffer(scratchBytes);
        // Two halves per uint32; the count is always even because every block length is a
        // multiple of the channel count, which is a multiple of four.
        weights_ = createMappedBuffer(sizeof(uint32_t) * ((weightCount_ + 1U) / 2U));
        head_ = createMappedBuffer(sizeof(float) * maxActiveTiles_ * kHeadChannels);
        // GPU front end: raw events in, per-tile window accumulators, and the control
        // block (active counter + the two indirect dispatch commands).
        events_ = createMappedBuffer(sizeof(uint32_t) * kMaxEventsPerWindow);
        accum_ = createMappedBuffer(
            sizeof(int32_t) * 4ULL * tileCount_, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        control_ = createMappedBuffer(
            sizeof(uint32_t) * 16ULL,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    }

    MappedBuffer createMappedBuffer(
        VkDeviceSize requestedSize,
        VkBufferUsageFlags extraUsage = 0
    ) {
        MappedBuffer result;
        result.size = requestedSize;
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = requestedSize;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extraUsage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        requireVk(vkCreateBuffer(device_, &bufferInfo, nullptr, &result.buffer), "vkCreateBuffer");

        try {
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, result.buffer, &requirements);
            uint32_t memoryType = std::numeric_limits<uint32_t>::max();
            uint32_t visibleFallback = std::numeric_limits<uint32_t>::max();
            for (uint32_t index = 0; index < memoryProperties_.memoryTypeCount; ++index) {
                if ((requirements.memoryTypeBits & (1U << index)) == 0) continue;
                const VkMemoryPropertyFlags flags =
                    memoryProperties_.memoryTypes[index].propertyFlags;
                if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
                if (visibleFallback == std::numeric_limits<uint32_t>::max()) {
                    visibleFallback = index;
                }
                if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
                    memoryType = index;
                    break;
                }
            }
            if (memoryType == std::numeric_limits<uint32_t>::max()) memoryType = visibleFallback;
            if (memoryType == std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("no host-visible Vulkan memory type is available");
            }

            VkMemoryAllocateInfo allocationInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocationInfo.allocationSize = requirements.size;
            allocationInfo.memoryTypeIndex = memoryType;
            requireVk(vkAllocateMemory(device_, &allocationInfo, nullptr, &result.memory),
                      "vkAllocateMemory");
            requireVk(vkBindBufferMemory(device_, result.buffer, result.memory, 0),
                      "vkBindBufferMemory");
            requireVk(vkMapMemory(
                device_, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped
            ), "vkMapMemory");
            result.coherent = (memoryProperties_.memoryTypes[memoryType].propertyFlags &
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            return result;
        } catch (...) {
            if (result.mapped != nullptr && result.memory != VK_NULL_HANDLE) {
                vkUnmapMemory(device_, result.memory);
            }
            if (result.buffer != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, result.buffer, nullptr);
            }
            if (result.memory != VK_NULL_HANDLE) {
                vkFreeMemory(device_, result.memory, nullptr);
            }
            throw;
        }
    }

    void destroyBuffer(MappedBuffer& buffer) {
        if (buffer.mapped != nullptr) vkUnmapMemory(device_, buffer.memory);
        if (buffer.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device_, buffer.buffer, nullptr);
        if (buffer.memory != VK_NULL_HANDLE) vkFreeMemory(device_, buffer.memory, nullptr);
        buffer = {};
    }

    void flush(const MappedBuffer& buffer) {
        if (buffer.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = buffer.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        requireVk(vkFlushMappedMemoryRanges(device_, 1, &range), "vkFlushMappedMemoryRanges");
    }

    void invalidate(const MappedBuffer& buffer) {
        if (buffer.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = buffer.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        requireVk(vkInvalidateMappedMemoryRanges(device_, 1, &range),
                  "vkInvalidateMappedMemoryRanges");
    }

    void clearBuffer(MappedBuffer& buffer) {
        std::memset(buffer.mapped, 0, static_cast<size_t>(buffer.size));
        flush(buffer);
    }

    void initializeWeights() {
        std::vector<float> staging(weightCount_);
        float* values = staging.data();
        uint32_t state = weightSeed_ == 0 ? 0x6D2B79F5U : weightSeed_;
        auto nextValue = [&state]() {
            state ^= state << 13U;
            state ^= state >> 17U;
            state ^= state << 5U;
            const int32_t centered = static_cast<int32_t>(state & 0xFFFFU) - 32768;
            return static_cast<float>(centered) / 32768.0F;
        };
        // Order must match SslaLiteCpuReferenceBackend exactly: Win and the q/v/g/o
        // matrices at 0.075, then per-layer gamma near 1 / beta near 0, then the head.
        const uint32_t matrixCount = stateChannels_ * kFeatureChannels +
            layerCount_ * 4 * stateChannels_ * stateChannels_;
        for (uint32_t index = 0; index < matrixCount; ++index) {
            values[index] = nextValue() * 0.075F;
        }
        const uint32_t normStart = matrixCount;
        const uint32_t normCount = layerCount_ * 2 * stateChannels_;
        for (uint32_t index = 0; index < normCount; ++index) {
            values[normStart + index] = (index % (2 * stateChannels_) < stateChannels_)
                ? 1.0F + nextValue() * 0.05F
                : nextValue() * 0.05F;
        }
        for (uint32_t index = normStart + normCount; index < weightCount_; ++index) {
            values[index] = nextValue() * 0.075F;
        }

        quantisePackAndHash(values);
    }

    /**
     * Quantises to binary16, packs two per uint32 into the SSBO, and hashes the quantised
     * fp32 values. Shared by the seed path and by uploaded weights so a loaded checkpoint
     * is stored and fingerprinted exactly like a generated one -- weightFnv1a64 in the
     * device description then identifies which weights actually ran.
     */
    void quantisePackAndHash(float* values) {
        for (uint32_t index = 0; index < weightCount_; ++index) {
            values[index] = halfToFloat(floatToHalf(values[index]));
        }
        auto* packed = static_cast<uint32_t*>(weights_.mapped);
        const uint32_t packedCount = (weightCount_ + 1U) / 2U;
        for (uint32_t word = 0; word < packedCount; ++word) {
            const uint32_t low = floatToHalf(values[2U * word]);
            const uint32_t high = (2U * word + 1U) < weightCount_
                ? floatToHalf(values[2U * word + 1U])
                : 0U;
            packed[word] = low | (high << 16U);
        }

        constexpr uint64_t offsetBasis = 1469598103934665603ULL;
        constexpr uint64_t prime = 1099511628211ULL;
        weightHash_ = offsetBasis;
        const auto* bytes = reinterpret_cast<const uint8_t*>(values);
        for (size_t index = 0; index < sizeof(float) * weightCount_; ++index) {
            weightHash_ ^= bytes[index];
            weightHash_ *= prime;
        }
        flush(weights_);
    }


    void createDescriptors() {
        std::vector<VkDescriptorSetLayoutBinding> bindings(10);
        for (uint32_t index = 0; index < static_cast<uint32_t>(bindings.size()); ++index) {
            bindings[index].binding = index;
            bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[index].descriptorCount = 1;
            bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
        };
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        requireVk(vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &descriptorSetLayout_),
                  "vkCreateDescriptorSetLayout");

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = static_cast<uint32_t>(bindings.size());
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        requireVk(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_),
                  "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo allocationInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
        };
        allocationInfo.descriptorPool = descriptorPool_;
        allocationInfo.descriptorSetCount = 1;
        allocationInfo.pSetLayouts = &descriptorSetLayout_;
        requireVk(vkAllocateDescriptorSets(device_, &allocationInfo, &descriptorSet_),
                  "vkAllocateDescriptorSets");

        MappedBuffer* buffers[] = {
            &activeTiles_, &features_, &state_, &scratchA_, &scratchB_, &weights_, &head_,
            &events_, &accum_, &control_
        };
        std::vector<VkDescriptorBufferInfo> bufferInfos(bindings.size());
        std::vector<VkWriteDescriptorSet> writes(bindings.size());
        for (uint32_t index = 0; index < static_cast<uint32_t>(bindings.size()); ++index) {
            bufferInfos[index].buffer = buffers[index]->buffer;
            bufferInfos[index].offset = 0;
            bufferInfos[index].range = buffers[index]->size;
            writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[index].dstSet = descriptorSet_;
            writes[index].dstBinding = index;
            writes[index].descriptorCount = 1;
            writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[index].pBufferInfo = &bufferInfos[index];
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    void createPipeline(AAssetManager* assetManager) {
        AAsset* asset = AAssetManager_open(assetManager, kShaderAsset, AASSET_MODE_BUFFER);
        if (asset == nullptr) {
            throw std::runtime_error(std::string("missing compiled shader asset: ") + kShaderAsset);
        }
        const off_t byteCount = AAsset_getLength(asset);
        if (byteCount <= 0 || byteCount % 4 != 0) {
            AAsset_close(asset);
            throw std::runtime_error("compiled shader is empty or not 32-bit aligned");
        }
        std::vector<uint32_t> spirv(static_cast<size_t>(byteCount) / sizeof(uint32_t));
        const int readCount = AAsset_read(asset, spirv.data(), static_cast<size_t>(byteCount));
        AAsset_close(asset);
        if (readCount != byteCount) throw std::runtime_error("could not read the complete shader asset");

        VkShaderModuleCreateInfo shaderInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shaderInfo.codeSize = static_cast<size_t>(byteCount);
        shaderInfo.pCode = spirv.data();
        VkShaderModule shaderModule = VK_NULL_HANDLE;
        requireVk(vkCreateShaderModule(device_, &shaderInfo, nullptr, &shaderModule),
                  "vkCreateShaderModule");

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = sizeof(PushConstants);
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushRange;
        try {
            requireVk(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &pipelineLayout_),
                      "vkCreatePipelineLayout");

            VkPipelineShaderStageCreateInfo stageInfo{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
            };
            stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stageInfo.module = shaderModule;
            stageInfo.pName = "main";
            // Shared-memory sizing per shape (constant_id 0). Multi-tile groups only pay
            // for the weights they stage; every other shape reserves a single word, so the
            // slot path cannot cost the legacy path its occupancy.
            const uint32_t sharedWeightWords =
                tilesPerGroup_ > 1U ? 2U * stateChannels_ * stateChannels_ : 1U;
            VkSpecializationMapEntry specEntry{0U, 0U, sizeof(uint32_t)};
            VkSpecializationInfo specInfo{};
            specInfo.mapEntryCount = 1;
            specInfo.pMapEntries = &specEntry;
            specInfo.dataSize = sizeof(uint32_t);
            specInfo.pData = &sharedWeightWords;
            stageInfo.pSpecializationInfo = &specInfo;
            VkComputePipelineCreateInfo pipelineInfo{
                VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
            };
            pipelineInfo.stage = stageInfo;
            pipelineInfo.layout = pipelineLayout_;
            requireVk(vkCreateComputePipelines(
                device_, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline_
            ), "vkCreateComputePipelines");
        } catch (...) {
            vkDestroyShaderModule(device_, shaderModule, nullptr);
            throw;
        }
        vkDestroyShaderModule(device_, shaderModule, nullptr);
    }

    void createCommandsAndQueries() {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamilyIndex_;
        requireVk(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_),
                  "vkCreateCommandPool");

        VkCommandBufferAllocateInfo allocationInfo{
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
        };
        allocationInfo.commandPool = commandPool_;
        allocationInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocationInfo.commandBufferCount = 1;
        requireVk(vkAllocateCommandBuffers(device_, &allocationInfo, &commandBuffer_),
                  "vkAllocateCommandBuffers");

        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        requireVk(vkCreateFence(device_, &fenceInfo, nullptr, &fence_), "vkCreateFence");

        if (timestampValidBits_ > 0) {
            VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queryInfo.queryCount = 2;
            requireVk(vkCreateQueryPool(device_, &queryInfo, nullptr, &queryPool_),
                      "vkCreateQueryPool");
        }
    }

    void shaderBarrier() {
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            commandBuffer_,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            &barrier,
            0,
            nullptr,
            0,
            nullptr
        );
    }

    void waitForPreviousWork() {
        ensureHealthy();
        if (fence_ == VK_NULL_HANDLE) return;
        const VkResult result = vkWaitForFences(device_, 1, &fence_, VK_TRUE, kFenceTimeoutNs);
        if (result == VK_TIMEOUT) poisonAndThrow("previous Vulkan work did not complete");
        if (result != VK_SUCCESS) {
            poisoned_ = true;
            requireVk(result, "vkWaitForFences(reset)");
        }
    }

    int64_t readGpuNanos() {
        if (queryPool_ == VK_NULL_HANDLE) return -1;
        uint64_t timestamps[2] = {};
        const VkResult result = vkGetQueryPoolResults(
            device_,
            queryPool_,
            0,
            2,
            sizeof(timestamps),
            timestamps,
            sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
        );
        requireVk(result, "vkGetQueryPoolResults");
        uint64_t delta = 0;
        if (timestampValidBits_ >= 64) {
            delta = timestamps[1] - timestamps[0];
        } else {
            const uint64_t mask = (1ULL << timestampValidBits_) - 1ULL;
            delta = (timestamps[1] - timestamps[0]) & mask;
        }
        const double nanos = static_cast<double>(delta) * properties_.limits.timestampPeriod;
        if (nanos > static_cast<double>(std::numeric_limits<int64_t>::max())) return -1;
        return static_cast<int64_t>(nanos);
    }

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memoryProperties_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queueFamilyIndex_ = 0;
    uint32_t timestampValidBits_ = 0;

    VkDescriptorSetLayout descriptorSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    // Submit->fence wall time, the part of a dispatch that is neither GPU execution
    // nor marshalling. Measured all along but previously discarded at the JNI edge.
    bool inFlight_ = false;
    bool inFlightEvents_ = false;
    uint32_t inFlightActiveCount_ = 0;
    // Nanoseconds to spin on vkGetFenceStatus before falling back to a blocking wait.
    int64_t spinWaitBudgetNs_ = 0;
    int64_t submitWaitNanos_ = 0;
    int64_t submitWaitSamples_ = 0;
    uint32_t stateChannels_ = 32;
    uint32_t layerCount_ = 3;
    uint32_t tilesPerGroup_ = 1;
    MappedBuffer events_{};
    MappedBuffer accum_{};
    MappedBuffer control_{};
    uint32_t frontendGridX_ = 0;
    uint32_t frontendTilePx_ = 0;
    uint32_t frontendSensorW_ = 0;
    uint32_t frontendSensorH_ = 0;
    static constexpr uint32_t kMaxEventsPerWindow = 65536;

    MappedBuffer activeTiles_;
    MappedBuffer features_;
    MappedBuffer state_;
    MappedBuffer scratchA_;
    MappedBuffer scratchB_;
    MappedBuffer weights_;
    MappedBuffer head_;

    uint32_t tileCount_ = 0;
    uint32_t maxActiveTiles_ = 0;
    uint32_t weightCount_ = 0;
    uint32_t weightSeed_ = 0;
    bool strictValidation_ = true;
    uint64_t weightHash_ = 0;
    bool poisoned_ = false;
};

Engine* fromHandle(jlong handle) {
    if (handle == 0) throw std::invalid_argument("native SSLA-lite handle is closed");
    return reinterpret_cast<Engine*>(static_cast<uintptr_t>(handle));
}


/**
 * Native port of SslaLiteScalePyramid. The Kotlin implementation is kept as the reference
 * and a device test holds this one to bit-identical rows; this exists because the
 * per-event accumulate loop is the single largest CPU term at camera rates, and moving it
 * out of ART (bounds checks, no pinned arrays) cuts its cost several-fold with zero
 * semantic change -- the "no accuracy loss" thermal lever.
 */
class PyramidEngine {
public:
    PyramidEngine(int sensorWidth, int sensorHeight, int baseTile, int scaleCount)
        : baseTile_(baseTile), scaleCount_(scaleCount) {
        int tile = baseTile;
        for (int scale = 0; scale < scaleCount; ++scale) {
            const int gx = 1 + (sensorWidth - 1) / tile;
            const int gy = 1 + (sensorHeight - 1) / tile;
            gridX_.push_back(gx);
            tileCount_.push_back(gx * gy);
            counts_.emplace_back(gx * gy, 0);
            polarity_.emplace_back(gx * gy, 0);
            localX_.emplace_back(gx * gy, 0);
            localY_.emplace_back(gx * gy, 0);
            minTs_.emplace_back(gx * gy, 0);
            touchedGen_.emplace_back(gx * gy, 0);
            touchedList_.emplace_back(gx * gy, 0);
            touchedCount_.push_back(0);
            tile *= 2;
        }
    }

    /** Accumulates one batch; returns {firstUnwrappedUs, lastUnwrappedUs} of the batch. */
    std::pair<int64_t, int64_t> accumulate(const int32_t* xyp, const int32_t* ts, int count) {
        const int tile = baseTile_;
        const int gx = gridX_[0];
        int32_t* marks = touchedGen_[0].data();
        int32_t* list = touchedList_[0].data();
        int64_t firstUs = -1;
        int64_t lastUs = lastUnwrappedUs_;
        for (int index = 0; index < count; ++index) {
            const uint32_t packed = static_cast<uint32_t>(xyp[index]);
            const int x = static_cast<int>(packed >> 11U);
            const int y = static_cast<int>((packed >> 1U) & 0x3FFU);
            const int tileIndex = (y / tile) * gx + (x / tile);
            if (marks[tileIndex] != generation_) {
                marks[tileIndex] = generation_;
                list[touchedCount_[0]++] = tileIndex;
                counts_[0][tileIndex] = 0;
                polarity_[0][tileIndex] = 0;
                localX_[0][tileIndex] = 0;
                localY_[0][tileIndex] = 0;
                minTs_[0][tileIndex] = INT64_MAX;
            }
            counts_[0][tileIndex]++;
            polarity_[0][tileIndex] += (packed & 1U) != 0U ? 1 : -1;
            localX_[0][tileIndex] += x % tile;
            localY_[0][tileIndex] += y % tile;

            int64_t unwrapped =
                static_cast<int64_t>(static_cast<uint32_t>(ts[index])) + tsEpochUs_;
            if (lastUs >= 0 && unwrapped < lastUs &&
                lastUs - unwrapped > (1LL << 31)) {
                tsEpochUs_ += 1LL << 32;
                unwrapped += 1LL << 32;
            }
            lastUs = unwrapped;
            if (firstUs < 0) firstUs = unwrapped;
            if (unwrapped < minTs_[0][tileIndex]) minTs_[0][tileIndex] = unwrapped;
        }
        lastUnwrappedUs_ = lastUs;
        return {firstUs, lastUs};
    }

    /** Derives every coarser scale from the base accumulators (exact integer reduction). */
    void reduce() {
        for (int scale = 1; scale < scaleCount_; ++scale) {
            const int childTile = baseTile_ << (scale - 1);
            const int childGx = gridX_[scale - 1];
            const int parentGx = gridX_[scale];
            int32_t* marks = touchedGen_[scale].data();
            int32_t* list = touchedList_[scale].data();
            for (int position = 0; position < touchedCount_[scale - 1]; ++position) {
                const int child = touchedList_[scale - 1][position];
                const int childX = child % childGx;
                const int childY = child / childGx;
                const int parent = (childY >> 1) * parentGx + (childX >> 1);
                if (marks[parent] != generation_) {
                    marks[parent] = generation_;
                    list[touchedCount_[scale]++] = parent;
                    counts_[scale][parent] = 0;
                    polarity_[scale][parent] = 0;
                    localX_[scale][parent] = 0;
                    localY_[scale][parent] = 0;
                    minTs_[scale][parent] = INT64_MAX;
                }
                const int64_t childCount = counts_[scale - 1][child];
                counts_[scale][parent] += childCount;
                polarity_[scale][parent] += polarity_[scale - 1][child];
                localX_[scale][parent] +=
                    localX_[scale - 1][child] +
                    static_cast<int64_t>(childTile) * (childX & 1) * childCount;
                localY_[scale][parent] +=
                    localY_[scale - 1][child] +
                    static_cast<int64_t>(childTile) * (childY & 1) * childCount;
                const int64_t childMin = minTs_[scale - 1][child];
                if (childMin < minTs_[scale][parent]) minTs_[scale][parent] = childMin;
            }
        }
    }

    int fetch(int scale, int32_t* tiles, int64_t* cnt, int64_t* pol,
              int64_t* lx, int64_t* ly, int64_t* mins) const {
        const int touched = touchedCount_[scale];
        for (int position = 0; position < touched; ++position) {
            const int tileIndex = touchedList_[scale][position];
            tiles[position] = tileIndex;
            cnt[position] = counts_[scale][tileIndex];
            pol[position] = polarity_[scale][tileIndex];
            lx[position] = localX_[scale][tileIndex];
            ly[position] = localY_[scale][tileIndex];
            mins[position] = minTs_[scale][tileIndex];
        }
        return touched;
    }

    void resetWindow() {
        for (int scale = 0; scale < scaleCount_; ++scale) touchedCount_[scale] = 0;
        if (++generation_ == INT32_MAX) {
            for (auto& marks : touchedGen_) std::fill(marks.begin(), marks.end(), 0);
            generation_ = 1;
        }
    }

    int scaleCount() const { return scaleCount_; }

private:
    int baseTile_;
    int scaleCount_;
    std::vector<int> gridX_;
    std::vector<int> tileCount_;
    std::vector<std::vector<int64_t>> counts_;
    std::vector<std::vector<int64_t>> polarity_;
    std::vector<std::vector<int64_t>> localX_;
    std::vector<std::vector<int64_t>> localY_;
    std::vector<std::vector<int64_t>> minTs_;
    std::vector<std::vector<int32_t>> touchedGen_;
    std::vector<std::vector<int32_t>> touchedList_;
    std::vector<int> touchedCount_;
    int32_t generation_ = 1;
    int64_t tsEpochUs_ = 0;
    int64_t lastUnwrappedUs_ = -1;
};

PyramidEngine* pyramidFromHandle(jlong handle) {
    if (handle == 0) throw std::invalid_argument("null pyramid handle");
    return reinterpret_cast<PyramidEngine*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_create(
    JNIEnv* env,
    jobject,
    jobject javaAssetManager,
    jint tileCount,
    jint maxActiveTiles,
    jint stateChannels,
    jint featureChannels,
    jint layers,
    jint weightSeed
) {
    try {
        if (tileCount <= 0 || maxActiveTiles <= 0 || stateChannels <= 0 ||
            featureChannels <= 0 || layers <= 0) {
            throw std::invalid_argument("native SSLA-lite dimensions must be positive");
        }
        AAssetManager* assetManager = AAssetManager_fromJava(env, javaAssetManager);
        auto engine = std::make_unique<Engine>();
        engine->initialize(
            assetManager,
            static_cast<uint32_t>(tileCount),
            static_cast<uint32_t>(maxActiveTiles),
            static_cast<uint32_t>(stateChannels),
            static_cast<uint32_t>(featureChannels),
            static_cast<uint32_t>(layers),
            static_cast<uint32_t>(weightSeed)
        );
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(engine.release()));
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_reset(JNIEnv* env, jobject, jlong handle) {
    try {
        fromHandle(handle)->reset();
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_submitDispatch(
    JNIEnv* env,
    jobject,
    jlong handle,
    jintArray tileIds,
    jfloatArray features,
    jint activeCount
) {
    try {
        if (tileIds == nullptr || features == nullptr) {
            throw std::invalid_argument("native dispatch arrays must not be null");
        }
        fromHandle(handle)->submitDispatch(env, tileIds, features, activeCount);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_awaitDispatch(
    JNIEnv* env,
    jobject,
    jlong handle,
    jfloatArray output
) {
    try {
        if (output == nullptr) {
            throw std::invalid_argument("native dispatch arrays must not be null");
        }
        return static_cast<jlong>(fromHandle(handle)->awaitDispatch(env, output).second);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
        return -1;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_weightCount(
    JNIEnv* env,
    jobject,
    jlong handle
) {
    try {
        return static_cast<jint>(fromHandle(handle)->weightCount());
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_loadWeights(
    JNIEnv* env,
    jobject,
    jlong handle,
    jfloatArray weights
) {
    try {
        if (weights == nullptr) throw std::invalid_argument("weight array must not be null");
        fromHandle(handle)->loadWeights(env, weights);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_setSpinWaitBudgetNs(
    JNIEnv* env,
    jobject,
    jlong handle,
    jlong budgetNs
) {
    try {
        fromHandle(handle)->setSpinWaitBudgetNs(static_cast<int64_t>(budgetNs));
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_setFrontendGeometry(
    JNIEnv* env, jobject, jlong handle, jint gridX, jint tilePx, jint width, jint height
) {
    try {
        fromHandle(handle)->setFrontendGeometry(
            static_cast<uint32_t>(gridX), static_cast<uint32_t>(tilePx),
            static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_submitEvents(
    JNIEnv* env, jobject, jlong handle, jintArray xyp, jint count
) {
    try {
        if (xyp == nullptr) throw std::invalid_argument("event array must not be null");
        fromHandle(handle)->submitEvents(env, xyp, count);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_awaitEvents(
    JNIEnv* env, jobject, jlong handle, jintArray idsOut, jfloatArray headOut,
    jlongArray statsOut
) {
    try {
        if (idsOut == nullptr || headOut == nullptr || statsOut == nullptr) {
            throw std::invalid_argument("fused output arrays must not be null");
        }
        return fromHandle(handle)->awaitEvents(env, idsOut, headOut, statsOut);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
        return -1;
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_submitWaitNanos(
    JNIEnv* env,
    jobject,
    jlong handle
) {
    try {
        return static_cast<jlong>(fromHandle(handle)->submitWaitNanos());
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            throwJava(env, "java/lang/IllegalStateException", error.what());
        }
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_setStrictValidation(
    JNIEnv* env,
    jobject,
    jlong handle,
    jboolean strict
) {
    try {
        fromHandle(handle)->setStrictValidation(strict == JNI_TRUE);
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_describe(JNIEnv* env, jobject, jlong handle) {
    try {
        const std::string value = fromHandle(handle)->description();
        return env->NewStringUTF(value.c_str());
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_poison(JNIEnv* env, jobject, jlong handle) {
    try {
        fromHandle(handle)->poisonAfterCommittedFailure();
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteVulkanNative_destroy(JNIEnv* env, jobject, jlong handle) {
    try {
        delete fromHandle(handle);
    } catch (const std::exception& error) {
        throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_create(
    JNIEnv* env, jobject, jint width, jint height, jint baseTile, jint scaleCount
) {
    try {
        if (width <= 0 || height <= 0 || baseTile <= 0 || scaleCount <= 0) {
            throw std::invalid_argument("invalid pyramid geometry");
        }
        return reinterpret_cast<jlong>(new PyramidEngine(width, height, baseTile, scaleCount));
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_accumulate(
    JNIEnv* env, jobject, jlong handle, jintArray xyp, jintArray ts, jint count,
    jlongArray batchRangeOut
) {
    try {
        if (xyp == nullptr || ts == nullptr || batchRangeOut == nullptr) {
            throw std::invalid_argument("pyramid arrays must not be null");
        }
        if (count < 0 || env->GetArrayLength(xyp) < count ||
            env->GetArrayLength(ts) < count || env->GetArrayLength(batchRangeOut) < 2) {
            throw std::invalid_argument("pyramid batch arrays are too short");
        }
        auto* engine = pyramidFromHandle(handle);
        auto* xypData = static_cast<int32_t*>(env->GetPrimitiveArrayCritical(xyp, nullptr));
        auto* tsData = static_cast<int32_t*>(env->GetPrimitiveArrayCritical(ts, nullptr));
        std::pair<int64_t, int64_t> range{-1, -1};
        if (xypData != nullptr && tsData != nullptr) {
            range = engine->accumulate(xypData, tsData, count);
        }
        if (tsData != nullptr) env->ReleasePrimitiveArrayCritical(ts, tsData, JNI_ABORT);
        if (xypData != nullptr) env->ReleasePrimitiveArrayCritical(xyp, xypData, JNI_ABORT);
        jlong out[2] = {range.first, range.second};
        env->SetLongArrayRegion(batchRangeOut, 0, 2, out);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_reduce(JNIEnv* env, jobject, jlong handle) {
    try {
        pyramidFromHandle(handle)->reduce();
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_fetch(
    JNIEnv* env, jobject, jlong handle, jint scale,
    jintArray tiles, jlongArray counts, jlongArray polarity,
    jlongArray localX, jlongArray localY, jlongArray minTs
) {
    try {
        auto* engine = pyramidFromHandle(handle);
        if (scale < 0 || scale >= engine->scaleCount()) {
            throw std::invalid_argument("scale out of range");
        }
        auto* t = static_cast<int32_t*>(env->GetPrimitiveArrayCritical(tiles, nullptr));
        auto* c = static_cast<int64_t*>(env->GetPrimitiveArrayCritical(counts, nullptr));
        auto* p = static_cast<int64_t*>(env->GetPrimitiveArrayCritical(polarity, nullptr));
        auto* lx = static_cast<int64_t*>(env->GetPrimitiveArrayCritical(localX, nullptr));
        auto* ly = static_cast<int64_t*>(env->GetPrimitiveArrayCritical(localY, nullptr));
        auto* m = static_cast<int64_t*>(env->GetPrimitiveArrayCritical(minTs, nullptr));
        jint rows = 0;
        if (t && c && p && lx && ly && m) rows = engine->fetch(scale, t, c, p, lx, ly, m);
        if (m) env->ReleasePrimitiveArrayCritical(minTs, m, 0);
        if (ly) env->ReleasePrimitiveArrayCritical(localY, ly, 0);
        if (lx) env->ReleasePrimitiveArrayCritical(localX, lx, 0);
        if (p) env->ReleasePrimitiveArrayCritical(polarity, p, 0);
        if (c) env->ReleasePrimitiveArrayCritical(counts, c, 0);
        if (t) env->ReleasePrimitiveArrayCritical(tiles, t, 0);
        return rows;
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
        return -1;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_resetWindow(JNIEnv* env, jobject, jlong handle) {
    try {
        pyramidFromHandle(handle)->resetWindow();
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_SslaLiteNativePyramid_destroy(JNIEnv* env, jobject, jlong handle) {
    try {
        delete pyramidFromHandle(handle);
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) throwJava(env, "java/lang/IllegalStateException", error.what());
    }
}
