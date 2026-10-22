#include "mos_vulkan.h"
#include "mos_fp16.h"

#include <android/asset_manager.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void requireVk(VkResult result, const char* operation) {
    if (result == VK_SUCCESS) return;
    std::ostringstream message;
    message << operation << " failed with VkResult " << static_cast<int>(result);
    throw std::runtime_error(message.str());
}

constexpr uint64_t kFenceTimeoutNs = 5'000'000'000ULL;
constexpr uint32_t kBindingCount = 10;

struct HeadPushConstants {
    uint32_t cells, width, classes;
    uint32_t clsConvW, clsConvB, regConvW, regConvB;
    uint32_t clsPredW, clsPredB, regPredW, regPredB, objPredW, objPredB, pad;
};
static_assert(sizeof(HeadPushConstants) == 56, "head push constants changed size");

struct MappedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    bool coherent = true;
};

struct PushConstants {
    uint32_t eventCount;
    uint32_t activePatchCount;
    uint32_t hidden;
    uint32_t inputSize;
    uint32_t offsets;
    uint32_t qOffset;
    uint32_t vOffset;
    uint32_t gOffset;
    uint32_t oOffset;
    uint32_t entryCount;
    uint32_t stateOffset;
    uint32_t normOffset;
    uint32_t resetState;
    uint32_t patchesPerGroup;
};
static_assert(sizeof(PushConstants) == 56, "push constant block changed size");

/** Where one layer's weights and states live inside the shared buffers. */
struct LayerPlacement {
    MosLayerSpec spec{};
    uint32_t qOffset = 0, vOffset = 0, gOffset = 0, oOffset = 0;
    uint32_t stateOffset = 0;
    uint32_t normOffset = 0;
};

}  // namespace

struct MosVulkan::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    uint32_t queueFamilyIndex = 0;
    uint32_t timestampValidBits = 0;
    bool shaderFloat16 = false;
    bool storageBuffer16 = false;
    bool hasFloat16Extension = false;
    bool has16BitStorageExtension = false;
    bool float16Enabled = false;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    std::map<uint32_t, VkPipeline> reducePipelines;  // keyed by hidden size
    VkShaderModule scanShader = VK_NULL_HANDLE;
    VkShaderModule reduceShader = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    int64_t lastScanNanos = -1;
    int64_t lastOutputNanos = -1;

    MappedBuffer weights, features, state, patchStart, entries, activePatches, products;
    MappedBuffer eventRanges, normProj, featuresOut;
    // The head gets its own descriptor set rather than borrowing slots from the layer set:
    // two shaders disagreeing about what a binding number holds has already cost one bug here.
    MappedBuffer headWeights, headGrid, headResult;
    VkDescriptorSetLayout headSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool headPool = VK_NULL_HANDLE;
    VkDescriptorSet headSet = VK_NULL_HANDLE;
    VkPipelineLayout headPipelineLayout = VK_NULL_HANDLE;
    VkPipeline headPipeline = VK_NULL_HANDLE;
    VkShaderModule headShader = VK_NULL_HANDLE;
    std::vector<uint8_t> headSpirv;
    uint32_t headWidth = 0, headClasses = 0;
    HeadPushConstants headConstants{};

    std::vector<LayerPlacement> layers;
    std::map<uint32_t, VkPipeline> scanPipelines;  // keyed by hidden size
    std::map<uint32_t, uint32_t> scanPatchesPerGroup;  // patches a scan workgroup covers
    uint32_t maxEvents = 0;
    uint32_t maxEntries = 0;
    std::vector<uint8_t> scanSpirv, reduceSpirv;
    AAssetManager* probeAssets = nullptr;

    ~Impl() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            for (MappedBuffer* b : {&weights, &features, &state, &patchStart, &entries,
                                    &activePatches, &eventRanges, &products, &normProj,
                                    &featuresOut, &headWeights, &headGrid, &headResult}) {
                if (b->mapped != nullptr) vkUnmapMemory(device, b->memory);
                if (b->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b->buffer, nullptr);
                if (b->memory != VK_NULL_HANDLE) vkFreeMemory(device, b->memory, nullptr);
            }
            if (queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, queryPool, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (commandPool != VK_NULL_HANDLE) vkDestroyCommandPool(device, commandPool, nullptr);
            for (auto& entry : scanPipelines) {
                if (entry.second != VK_NULL_HANDLE) vkDestroyPipeline(device, entry.second, nullptr);
            }
            for (auto& entry : reducePipelines) {
                if (entry.second != VK_NULL_HANDLE) vkDestroyPipeline(device, entry.second, nullptr);
            }
            if (reduceShader != VK_NULL_HANDLE) vkDestroyShaderModule(device, reduceShader, nullptr);
            if (headPipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, headPipeline, nullptr);
            if (headPipelineLayout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, headPipelineLayout, nullptr);
            if (headShader != VK_NULL_HANDLE) vkDestroyShaderModule(device, headShader, nullptr);
            if (headPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, headPool, nullptr);
            if (headSetLayout != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device, headSetLayout, nullptr);
            if (pipelineLayout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            if (scanShader != VK_NULL_HANDLE) vkDestroyShaderModule(device, scanShader, nullptr);
            if (descriptorPool != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(device, descriptorPool, nullptr);
            if (setLayout != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    }

    void createInstance() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "HandyEvent MOS_S";
        // 1.1 for vkGetPhysicalDeviceFeatures2 in core, which is how fp16 support is
        // discovered. Universally available on Android devices of this generation.
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        requireVk(vkCreateInstance(&info, nullptr, &instance), "vkCreateInstance");
    }

    void selectPhysicalDevice() {
        uint32_t count = 0;
        requireVk(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate(count)");
        if (count == 0) throw std::runtime_error("no Vulkan physical device is available");
        std::vector<VkPhysicalDevice> devices(count);
        requireVk(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate(list)");
        int best = std::numeric_limits<int>::min();
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            uint32_t families = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
            std::vector<VkQueueFamilyProperties> list(families);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, list.data());
            for (uint32_t family = 0; family < families; ++family) {
                if ((list[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
                if (list[family].queueCount == 0) continue;
                int score = 0;
                // A queue that can timestamp is worth more than a dedicated one: without it
                // there is no GPU-side number to report, only host wall time.
                if (list[family].timestampValidBits > 0) score += 1000;
                if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 20;
                if (score > best) {
                    best = score;
                    physicalDevice = candidate;
                    properties = props;
                    queueFamilyIndex = family;
                    timestampValidBits = list[family].timestampValidBits;
                }
            }
        }
        if (physicalDevice == VK_NULL_HANDLE) {
            throw std::runtime_error("no Vulkan compute queue is available");
        }
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

        VkPhysicalDeviceShaderFloat16Int8Features f16{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures storage16{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &f16};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                           &storage16};
        // The NDK's libvulkan stub only exports the 1.0 entry points that match minSdk, so
        // the 1.1 feature query has to come from the loader at runtime.
        auto getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2"));
        if (getFeatures2 == nullptr) {
            getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2KHR"));
        }
        if (getFeatures2 != nullptr) {
            getFeatures2(physicalDevice, &features);
            shaderFloat16 = f16.shaderFloat16 != VK_FALSE;
            storageBuffer16 = storage16.storageBuffer16BitAccess != VK_FALSE;
        }

        uint32_t extensionCount = 0;
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> extensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount,
                                             extensions.data());
        for (const auto& extension : extensions) {
            const std::string name = extension.extensionName;
            if (name == "VK_KHR_shader_float16_int8") hasFloat16Extension = true;
            if (name == "VK_KHR_16bit_storage") has16BitStorageExtension = true;
        }
    }

    void createDevice() {
        const float priority = 1.0F;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = queueFamilyIndex;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &queueInfo;

        // Half precision is opt-in per device: the extension has to be enabled and the
        // feature bit turned on, or a shader that declares float16_t fails to create.
        std::vector<const char*> enabled;
        VkPhysicalDeviceShaderFloat16Int8Features f16{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures storage16{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        if (shaderFloat16 && storageBuffer16 && hasFloat16Extension &&
            has16BitStorageExtension) {
            enabled.push_back("VK_KHR_shader_float16_int8");
            enabled.push_back("VK_KHR_16bit_storage");
            f16.shaderFloat16 = VK_TRUE;
            storage16.storageBuffer16BitAccess = VK_TRUE;
            storage16.pNext = &f16;
            info.pNext = &storage16;
            float16Enabled = true;
        }
        info.enabledExtensionCount = static_cast<uint32_t>(enabled.size());
        info.ppEnabledExtensionNames = enabled.empty() ? nullptr : enabled.data();
        requireVk(vkCreateDevice(physicalDevice, &info, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue);
    }

    MappedBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags extra = 0) {
        MappedBuffer out;
        out.size = std::max<VkDeviceSize>(size, 4);
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = out.size;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        requireVk(vkCreateBuffer(device, &info, nullptr, &out.buffer), "vkCreateBuffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, out.buffer, &requirements);
        uint32_t chosen = std::numeric_limits<uint32_t>::max();
        uint32_t fallback = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            if ((requirements.memoryTypeBits & (1U << i)) == 0) continue;
            const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[i].propertyFlags;
            if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
            if (fallback == std::numeric_limits<uint32_t>::max()) fallback = i;
            if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) { chosen = i; break; }
        }
        if (chosen == std::numeric_limits<uint32_t>::max()) {
            chosen = fallback;
            out.coherent = false;
        }
        if (chosen == std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("no host-visible memory type for a storage buffer");
        }
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = chosen;
        requireVk(vkAllocateMemory(device, &allocate, nullptr, &out.memory), "vkAllocateMemory");
        requireVk(vkBindBufferMemory(device, out.buffer, out.memory, 0), "vkBindBufferMemory");
        requireVk(vkMapMemory(device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped),
                  "vkMapMemory");
        std::memset(out.mapped, 0, static_cast<size_t>(out.size));
        return out;
    }

    void flush(const MappedBuffer& buffer) {
        if (buffer.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = buffer.memory;
        range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device, 1, &range);
    }

    void invalidate(const MappedBuffer& buffer) {
        if (buffer.coherent) return;
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = buffer.memory;
        range.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(device, 1, &range);
    }

    void createDescriptors() {
        VkDescriptorSetLayoutBinding bindings[kBindingCount]{};
        for (uint32_t i = 0; i < kBindingCount; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = kBindingCount;
        layoutInfo.pBindings = bindings;
        requireVk(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &setLayout),
                  "vkCreateDescriptorSetLayout");

        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindingCount};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        requireVk(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool),
                  "vkCreateDescriptorPool");

        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = descriptorPool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &setLayout;
        requireVk(vkAllocateDescriptorSets(device, &allocate, &descriptorSet),
                  "vkAllocateDescriptorSets");
    }

    void writeDescriptors() {
        VkBuffer buffers[kBindingCount] = {
            weights.buffer, features.buffer, state.buffer, patchStart.buffer,
            entries.buffer, activePatches.buffer, eventRanges.buffer, products.buffer,
            normProj.buffer, featuresOut.buffer};
        VkDescriptorBufferInfo infos[kBindingCount]{};
        VkWriteDescriptorSet writes[kBindingCount]{};
        for (uint32_t i = 0; i < kBindingCount; ++i) {
            infos[i].buffer = buffers[i];
            infos[i].offset = 0;
            infos[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descriptorSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, kBindingCount, writes, 0, nullptr);
    }

    static std::vector<uint8_t> loadAsset(AAssetManager* assets, const char* name) {
        AAsset* asset = AAssetManager_open(assets, name, AASSET_MODE_BUFFER);
        if (asset == nullptr) throw std::runtime_error(std::string(name) + " is missing");
        const off_t length = AAsset_getLength(asset);
        std::vector<uint8_t> blob(static_cast<size_t>(length));
        const int read = AAsset_read(asset, blob.data(), static_cast<size_t>(length));
        AAsset_close(asset);
        if (read != static_cast<int>(length)) {
            throw std::runtime_error(std::string("short read on ") + name);
        }
        return blob;
    }

    void loadShader(AAssetManager* assets) {
        probeAssets = assets;
        scanSpirv = loadAsset(assets, "shaders/mos_layer.comp.spv");
        reduceSpirv = loadAsset(assets, "shaders/mos_reduce.comp.spv");
        headSpirv = loadAsset(assets, "shaders/mos_head.comp.spv");
    }

    VkShaderModule makeModule(const std::vector<uint8_t>& spirv) {
        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = spirv.size();
        moduleInfo.pCode = reinterpret_cast<const uint32_t*>(spirv.data());
        VkShaderModule module = VK_NULL_HANDLE;
        requireVk(vkCreateShaderModule(device, &moduleInfo, nullptr, &module),
                  "vkCreateShaderModule");
        return module;
    }

    /** One pipeline per distinct channel count. Every lane owns exactly one channel of one
     *  patch, and the workgroup covers as many patches as fit in about three wavefronts:
     *  sized to hidden alone, a 12-channel layer used 12 lanes of every 64-lane wavefront. */
    void createScanPipeline(uint32_t hidden) {
        if (scanPipelines.count(hidden) != 0) return;
        const uint32_t target =
            std::min(192U, properties.limits.maxComputeWorkGroupInvocations);
        const uint32_t patchesPerGroup = std::max(1U, target / hidden);
        const uint32_t localSize = hidden * patchesPerGroup;
        scanPatchesPerGroup.emplace(hidden, patchesPerGroup);
        VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo specialization{1, &entry, sizeof(uint32_t), &localSize};
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = scanShader;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &specialization;
        info.layout = pipelineLayout;
        VkPipeline created = VK_NULL_HANDLE;
        requireVk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &created),
                  "vkCreateComputePipelines(scan)");
        scanPipelines.emplace(hidden, created);
    }

    /** The reduce keeps its whole mean/variance inside one workgroup, so the workgroup is
     *  the channel count too. */
    void createReducePipeline(uint32_t hidden) {
        if (reducePipelines.count(hidden) != 0) return;
        const uint32_t localSize = hidden;
        VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo specialization{1, &entry, sizeof(uint32_t), &localSize};
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = reduceShader;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &specialization;
        info.layout = pipelineLayout;
        VkPipeline created = VK_NULL_HANDLE;
        requireVk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &created),
                  "vkCreateComputePipelines(reduce)");
        reducePipelines.emplace(hidden, created);
    }

    void createPipeline() {
        scanShader = makeModule(scanSpirv);
        reduceShader = makeModule(reduceSpirv);

        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &setLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &range;
        requireVk(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &pipelineLayout),
                  "vkCreatePipelineLayout");

    }

    void createCommands() {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamilyIndex;
        requireVk(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool),
                  "vkCreateCommandPool");
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.commandPool = commandPool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        requireVk(vkAllocateCommandBuffers(device, &allocate, &commandBuffer),
                  "vkAllocateCommandBuffers");
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        requireVk(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");
        if (timestampValidBits > 0) {
            VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            queryInfo.queryCount = 3;
            if (vkCreateQueryPool(device, &queryInfo, nullptr, &queryPool) != VK_SUCCESS) {
                queryPool = VK_NULL_HANDLE;
            }
        }
    }

    void createHeadPipeline(uint32_t width) {
        if (headPipeline != VK_NULL_HANDLE) return;
        VkDescriptorSetLayoutBinding bindings[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.bindingCount = 3;
        layoutInfo.pBindings = bindings;
        requireVk(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &headSetLayout),
                  "vkCreateDescriptorSetLayout(head)");
        VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        requireVk(vkCreateDescriptorPool(device, &poolInfo, nullptr, &headPool),
                  "vkCreateDescriptorPool(head)");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = headPool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &headSetLayout;
        requireVk(vkAllocateDescriptorSets(device, &allocate, &headSet),
                  "vkAllocateDescriptorSets(head)");

        headShader = makeModule(headSpirv);
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HeadPushConstants)};
        VkPipelineLayoutCreateInfo pipeInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipeInfo.setLayoutCount = 1;
        pipeInfo.pSetLayouts = &headSetLayout;
        pipeInfo.pushConstantRangeCount = 1;
        pipeInfo.pPushConstantRanges = &range;
        requireVk(vkCreatePipelineLayout(device, &pipeInfo, nullptr, &headPipelineLayout),
                  "vkCreatePipelineLayout(head)");
        VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
        VkSpecializationInfo specialization{1, &entry, sizeof(uint32_t), &width};
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = headShader;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &specialization;
        info.layout = headPipelineLayout;
        requireVk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr,
                                           &headPipeline),
                  "vkCreateComputePipelines(head)");
    }

    int64_t readGpuNanos() {
        lastScanNanos = -1;
        lastOutputNanos = -1;
        if (queryPool == VK_NULL_HANDLE) return -1;
        uint64_t stamps[3]{};
        const VkResult result = vkGetQueryPoolResults(
            device, queryPool, 0, 3, sizeof(stamps), stamps, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (result != VK_SUCCESS || stamps[2] <= stamps[0]) return -1;
        const double period = properties.limits.timestampPeriod;
        if (period <= 0.0) return -1;
        lastScanNanos = static_cast<int64_t>(
            static_cast<double>(stamps[1] - stamps[0]) * period);
        lastOutputNanos = static_cast<int64_t>(
            static_cast<double>(stamps[2] - stamps[1]) * period);
        return static_cast<int64_t>(static_cast<double>(stamps[2] - stamps[0]) * period);
    }
};

MosVulkan::MosVulkan(AAssetManager* assets) : impl_(std::make_unique<Impl>()) {
    impl_->createInstance();
    impl_->selectPhysicalDevice();
    impl_->createDevice();
    impl_->createDescriptors();
    impl_->loadShader(assets);
    impl_->createPipeline();
    impl_->createCommands();
}

MosVulkan::~MosVulkan() = default;

void MosVulkan::configure(const std::vector<MosLayerSpec>& specs, uint32_t maxEvents,
                          uint32_t maxEntries) {
    if (specs.empty()) throw std::runtime_error("configure needs at least one layer");
    Impl& impl = *impl_;
    impl.maxEvents = maxEvents;
    impl.maxEntries = maxEntries;
    impl.layers.clear();

    uint64_t weightCursor = 0;
    uint64_t stateCursor = 0;
    uint64_t normCursor = 0;
    uint32_t maxHidden = 0, maxOffsets = 0;
    uint64_t productFloats = 0, featureFloats = 0;
    for (const MosLayerSpec& spec : specs) {
        if (spec.hidden == 0 || spec.inputSize == 0 || spec.offsets == 0 ||
            spec.patchCount == 0 || spec.maxEvents == 0) {
            throw std::runtime_error("layer spec must be fully populated");
        }
        if (spec.hidden > 128) {
            throw std::runtime_error("the scan keeps state in registers for at most 128 channels");
        }
        LayerPlacement placement;
        placement.spec = spec;
        const uint64_t proj = static_cast<uint64_t>(spec.offsets) * spec.hidden * spec.inputSize;
        const uint64_t out = static_cast<uint64_t>(spec.offsets) * spec.hidden * spec.hidden;
        placement.qOffset = static_cast<uint32_t>(weightCursor);
        placement.vOffset = static_cast<uint32_t>(weightCursor + proj);
        placement.gOffset = static_cast<uint32_t>(weightCursor + 2 * proj);
        placement.oOffset = static_cast<uint32_t>(weightCursor + 3 * proj);
        weightCursor += 3 * proj + out;
        placement.stateOffset = static_cast<uint32_t>(stateCursor);
        stateCursor += static_cast<uint64_t>(spec.patchCount) * spec.hidden;
        placement.normOffset = static_cast<uint32_t>(normCursor);
        normCursor += 2ULL * spec.hidden;
        if (spec.hidden != spec.inputSize) {
            normCursor += static_cast<uint64_t>(spec.hidden) * spec.inputSize;
        }
        impl.layers.push_back(placement);
        maxHidden = std::max(maxHidden, spec.hidden);
        maxOffsets = std::max(maxOffsets, spec.offsets);
        productFloats = std::max(
            productFloats,
            static_cast<uint64_t>(spec.maxEvents) * spec.offsets * spec.hidden);
        featureFloats = std::max(
            featureFloats, static_cast<uint64_t>(spec.maxEvents) * spec.hidden);
        impl.createScanPipeline(spec.hidden);
        impl.createReducePipeline(spec.hidden);
    }

    impl.weights = impl.createBuffer(sizeof(float) * weightCursor);
    impl.state = impl.createBuffer(sizeof(float) * stateCursor);
    impl.features = impl.createBuffer(sizeof(float) * featureFloats,
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    impl.featuresOut = impl.createBuffer(sizeof(float) * featureFloats,
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    impl.normProj = impl.createBuffer(sizeof(float) * normCursor);
    impl.patchStart = impl.createBuffer(sizeof(uint32_t) * (maxEntries + 2ULL));
    impl.entries = impl.createBuffer(sizeof(uint32_t) * maxEntries);
    impl.activePatches = impl.createBuffer(sizeof(uint32_t) * (maxEntries + 1ULL));
    // eventCount+1 offsets, then one index per entry.
    impl.eventRanges = impl.createBuffer(sizeof(uint32_t) * (maxEvents + 1ULL + maxEntries));
    impl.products = impl.createBuffer(sizeof(float) * productFloats);
    impl.writeDescriptors();
}

void MosVulkan::uploadWeights(uint32_t layer, const float* fusedQ, const float* fusedV,
                              const float* fusedG, const float* fusedOut,
                              const float* gamma, const float* beta,
                              const float* inputProj) {
    Impl& impl = *impl_;
    if (layer >= impl.layers.size()) throw std::runtime_error("layer index out of range");
    const LayerPlacement& placement = impl.layers[layer];
    const uint32_t h = placement.spec.hidden;
    const uint32_t in = placement.spec.inputSize;
    const uint32_t P = placement.spec.offsets;
    auto* target = static_cast<float*>(impl.weights.mapped);
    // Row-major (rows, cols) in, column-major out: element (i, j) lands at j * rows + i, so
    // the lane owning row i reads next to its neighbour's address.
    auto transpose = [target](const float* src, uint32_t base, uint32_t rows, uint32_t cols,
                              uint32_t blocks) {
        for (uint32_t b = 0; b < blocks; ++b) {
            const float* s = src + static_cast<size_t>(b) * rows * cols;
            float* d = target + base + static_cast<size_t>(b) * rows * cols;
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < cols; ++j) d[j * rows + i] = s[i * cols + j];
            }
        }
    };
    transpose(fusedQ, placement.qOffset, h, in, P);
    transpose(fusedV, placement.vOffset, h, in, P);
    transpose(fusedG, placement.gOffset, h, in, P);
    transpose(fusedOut, placement.oOffset, h, h, P);
    impl.flush(impl.weights);

    auto* norm = static_cast<float*>(impl.normProj.mapped);
    std::memcpy(norm + placement.normOffset, gamma, sizeof(float) * h);
    std::memcpy(norm + placement.normOffset + h, beta, sizeof(float) * h);
    if (h != in) {
        if (inputProj == nullptr) {
            throw std::runtime_error("a layer whose widths differ needs an input projection");
        }
        // Column-major, same reason as the fused blocks: lane `ch` owns output row ch.
        float* dst = norm + placement.normOffset + 2 * h;
        for (uint32_t i = 0; i < h; ++i) {
            for (uint32_t j = 0; j < in; ++j) dst[j * h + i] = inputProj[i * in + j];
        }
    }
    impl.flush(impl.normProj);
}

void MosVulkan::resetState() {
    Impl& impl = *impl_;
    std::memset(impl.state.mapped, 0, static_cast<size_t>(impl.state.size));
    impl.flush(impl.state);
}

int64_t MosVulkan::run(uint32_t layer, const float* features, bool uploadFeatures,
                       uint32_t eventCount,
                       const uint32_t* patchStart, uint32_t activePatchCount,
                       const uint32_t* entries, uint32_t entryCount,
                       const uint32_t* activePatches, const uint32_t* eventRanges,
                       bool resetState, float* output) {
    Impl& impl = *impl_;
    if (layer >= impl.layers.size()) throw std::runtime_error("layer index out of range");
    const LayerPlacement& placement = impl.layers[layer];
    if (eventCount > placement.spec.maxEvents || entryCount > impl.maxEntries ||
        static_cast<uint64_t>(entryCount) * placement.spec.hidden >
            impl.products.size / sizeof(float)) {
        throw std::runtime_error(
            "layer " + std::to_string(layer) + " exceeded its capacity: " +
            std::to_string(eventCount) + " events / " + std::to_string(entryCount) +
            " entries against a bound of " + std::to_string(placement.spec.maxEvents));
    }
    const uint32_t h = placement.spec.hidden;
    const uint32_t in = placement.spec.inputSize;
    const uint32_t P = placement.spec.offsets;

    std::memcpy(impl.eventRanges.mapped, eventRanges,
                sizeof(uint32_t) * (eventCount + 1 + entryCount));
    impl.flush(impl.eventRanges);
    if (uploadFeatures) {
        std::memcpy(impl.features.mapped, features, sizeof(float) * eventCount * in);
        impl.flush(impl.features);
    }
    std::memcpy(impl.patchStart.mapped, patchStart, sizeof(uint32_t) * (activePatchCount + 1));
    std::memcpy(impl.entries.mapped, entries, sizeof(uint32_t) * entryCount);
    std::memcpy(impl.activePatches.mapped, activePatches, sizeof(uint32_t) * activePatchCount);
    impl.flush(impl.patchStart);
    impl.flush(impl.entries);
    impl.flush(impl.activePatches);

    requireVk(vkResetCommandBuffer(impl.commandBuffer, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    requireVk(vkBeginCommandBuffer(impl.commandBuffer, &begin), "vkBeginCommandBuffer");
    if (impl.queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(impl.commandBuffer, impl.queryPool, 0, 3);
        vkCmdWriteTimestamp(impl.commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            impl.queryPool, 0);
    }
    // No buffer needs clearing any more: the reduce visits exactly the entries each event
    // owns, so an offset clipped at the frame border is simply never in anyone's list.
    vkCmdBindDescriptorSets(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            impl.pipelineLayout, 0, 1, &impl.descriptorSet, 0, nullptr);
    PushConstants constants{eventCount, activePatchCount, h, in, P,
                            placement.qOffset, placement.vOffset, placement.gOffset,
                            placement.oOffset, entryCount, placement.stateOffset,
                            placement.normOffset, resetState ? 1u : 0u,
                            impl.scanPatchesPerGroup.at(h)};
    vkCmdPushConstants(impl.commandBuffer, impl.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(constants), &constants);

    vkCmdBindPipeline(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      impl.scanPipelines.at(h));
    const uint32_t perGroup = impl.scanPatchesPerGroup.at(h);
    vkCmdDispatch(impl.commandBuffer, (activePatchCount + perGroup - 1) / perGroup, 1, 1);

    VkMemoryBarrier between{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(impl.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0, nullptr,
                         0, nullptr);

    if (impl.queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(impl.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            impl.queryPool, 1);
    }

    vkCmdPipelineBarrier(impl.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0, nullptr,
                         0, nullptr);

    vkCmdBindPipeline(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      impl.reducePipelines.at(h));
    vkCmdDispatch(impl.commandBuffer, eventCount, 1, 1);

    // The reduced output becomes the next layer's input in place. Copying rather than
    // ping-ponging the binding keeps one descriptor set for every layer and every pass.
    VkMemoryBarrier beforeCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    beforeCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    beforeCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(impl.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &beforeCopy, 0, nullptr,
                         0, nullptr);
    VkBufferCopy region{0, 0, sizeof(float) * eventCount * h};
    vkCmdCopyBuffer(impl.commandBuffer, impl.featuresOut.buffer, impl.features.buffer,
                    1, &region);

    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(impl.commandBuffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    if (impl.queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(impl.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                            impl.queryPool, 2);
    }
    requireVk(vkEndCommandBuffer(impl.commandBuffer), "vkEndCommandBuffer");

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &impl.commandBuffer;
    requireVk(vkResetFences(impl.device, 1, &impl.fence), "vkResetFences");
    requireVk(vkQueueSubmit(impl.queue, 1, &submit, impl.fence), "vkQueueSubmit");
    const VkResult waited =
        vkWaitForFences(impl.device, 1, &impl.fence, VK_TRUE, kFenceTimeoutNs);
    if (waited == VK_TIMEOUT) throw std::runtime_error("MOS layer dispatch timed out");
    requireVk(waited, "vkWaitForFences");

    if (output != nullptr) {
        impl.invalidate(impl.featuresOut);
        std::memcpy(output, impl.featuresOut.mapped, sizeof(float) * eventCount * h);
    }
    return impl.readGpuNanos();
}

void MosVulkan::uploadHead(const std::vector<float>& blocks, uint32_t width,
                           uint32_t classes, uint32_t maxCells) {
    Impl& impl = *impl_;
    impl.headWidth = width;
    impl.headClasses = classes;
    impl.createHeadPipeline(width);
    impl.headWeights = impl.createBuffer(sizeof(float) * blocks.size());
    impl.headGrid = impl.createBuffer(sizeof(float) * maxCells * width);
    impl.headResult = impl.createBuffer(sizeof(float) * maxCells * (5 + classes));
    std::memcpy(impl.headWeights.mapped, blocks.data(), sizeof(float) * blocks.size());
    impl.flush(impl.headWeights);

    VkBuffer buffers[3] = {impl.headWeights.buffer, impl.headGrid.buffer,
                           impl.headResult.buffer};
    VkDescriptorBufferInfo infos[3]{};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        infos[i].buffer = buffers[i];
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = impl.headSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(impl.device, 3, writes, 0, nullptr);

    // Offsets into the single weight blob, in the order uploadHead documents.
    uint32_t cursor = 0;
    auto take = [&cursor](uint32_t n) { const uint32_t at = cursor; cursor += n; return at; };
    impl.headConstants.width = width;
    impl.headConstants.classes = classes;
    impl.headConstants.clsConvW = take(width * width);
    impl.headConstants.clsConvB = take(width);
    impl.headConstants.regConvW = take(width * width);
    impl.headConstants.regConvB = take(width);
    impl.headConstants.clsPredW = take(classes * width);
    impl.headConstants.clsPredB = take(classes);
    impl.headConstants.regPredW = take(4 * width);
    impl.headConstants.regPredB = take(4);
    impl.headConstants.objPredW = take(width);
    impl.headConstants.objPredB = take(1);
    if (cursor != blocks.size()) {
        throw std::runtime_error("head weight blob is " + std::to_string(blocks.size()) +
                                 " floats, layout expects " + std::to_string(cursor));
    }
}

int64_t MosVulkan::runHead(const float* grid, uint32_t cells, float* headOut) {
    Impl& impl = *impl_;
    if (impl.headPipeline == VK_NULL_HANDLE) throw std::runtime_error("head not uploaded");
    const uint32_t width = impl.headWidth;
    const uint32_t channels = 5 + impl.headClasses;
    std::memcpy(impl.headGrid.mapped, grid, sizeof(float) * cells * width);
    impl.flush(impl.headGrid);

    requireVk(vkResetCommandBuffer(impl.commandBuffer, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    requireVk(vkBeginCommandBuffer(impl.commandBuffer, &begin), "vkBeginCommandBuffer");
    vkCmdBindPipeline(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, impl.headPipeline);
    vkCmdBindDescriptorSets(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            impl.headPipelineLayout, 0, 1, &impl.headSet, 0, nullptr);
    impl.headConstants.cells = cells;
    vkCmdPushConstants(impl.commandBuffer, impl.headPipelineLayout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(impl.headConstants),
                       &impl.headConstants);
    vkCmdDispatch(impl.commandBuffer, cells, 1, 1);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(impl.commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    requireVk(vkEndCommandBuffer(impl.commandBuffer), "vkEndCommandBuffer");

    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &impl.commandBuffer;
    requireVk(vkResetFences(impl.device, 1, &impl.fence), "vkResetFences");
    requireVk(vkQueueSubmit(impl.queue, 1, &submit, impl.fence), "vkQueueSubmit(head)");
    const VkResult waited =
        vkWaitForFences(impl.device, 1, &impl.fence, VK_TRUE, kFenceTimeoutNs);
    if (waited == VK_TIMEOUT) throw std::runtime_error("head dispatch timed out");
    requireVk(waited, "vkWaitForFences(head)");
    impl.invalidate(impl.headResult);
    std::memcpy(headOut, impl.headResult.mapped, sizeof(float) * cells * channels);
    return 0;
}

namespace {
/** IEEE binary32 to binary16, round-to-nearest-even; probe operands are all in range. */
float halfToFloat(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
    const uint32_t exponent = (bits >> 10U) & 0x1FU;
    const uint32_t mantissa = bits & 0x03FFU;
    uint32_t out = 0;
    if (exponent == 0) out = sign;
    else if (exponent == 31) out = sign | 0x7F800000U | (mantissa << 13U);
    else out = sign | ((exponent + 127U - 15U) << 23U) | (mantissa << 13U);
    float value = 0.0F;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

/** IEEE binary32 to binary16, round-to-nearest-even; probe operands are all in range. */
uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mantissa = bits & 0x007FFFFFU;
    if (exponent <= 0) return static_cast<uint16_t>(sign);
    if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    const uint32_t rounded = mantissa + 0x00001000U;
    if ((rounded & 0x00800000U) != 0U) { ++exponent; mantissa = 0; }
    else { mantissa = rounded; }
    if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10U) |
                                 (mantissa >> 13U));
}
}  // namespace

int64_t MosVulkan::probeGemm(uint32_t m, uint32_t n, uint32_t k, int iterations, int variant) {
    // 0: fp32 2x2 register tile.  1: fp32 4x4, to separate "the shader" from "the device".
    // 2: fp16 arithmetic, to separate "the precision" from either.  3: fp32 4x4 over a 64x64
    // output tile, which keeps 256 threads as well as the wider tile.
    Impl& impl = *impl_;
    const bool half = variant == 2 || variant == 5;
    if (half && !impl.float16Enabled) return -1;
    const size_t elementSize = half ? sizeof(uint16_t) : sizeof(float);
    struct GemmConstants { uint32_t m, n, k, pad; };

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo layoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 3;
    layoutInfo.pBindings = bindings;
    requireVk(vkCreateDescriptorSetLayout(impl.device, &layoutInfo, nullptr, &layout),
              "probe layout");
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    requireVk(vkCreateDescriptorPool(impl.device, &poolInfo, nullptr, &pool), "probe pool");
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    requireVk(vkAllocateDescriptorSets(impl.device, &allocate, &set), "probe set");

    MappedBuffer a = impl.createBuffer(elementSize * m * k);
    MappedBuffer b = impl.createBuffer(elementSize * k * n);
    MappedBuffer c = impl.createBuffer(elementSize * m * n);
    const auto store = [&](void* base, uint32_t index, float value) {
        if (half) static_cast<uint16_t*>(base)[index] = floatToHalf(value);
        else static_cast<float*>(base)[index] = value;
    };
    for (uint32_t i = 0; i < m * k; ++i) store(a.mapped, i, static_cast<float>((i % 17) - 8) * 0.03F);
    for (uint32_t i = 0; i < k * n; ++i) store(b.mapped, i, static_cast<float>((i % 13) - 6) * 0.05F);
    impl.flush(a);
    impl.flush(b);

    VkBuffer buffers[3] = {a.buffer, b.buffer, c.buffer};
    VkDescriptorBufferInfo infos[3]{};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        infos[i].buffer = buffers[i];
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(impl.device, 3, writes, 0, nullptr);

    const auto spirv = Impl::loadAsset(
        impl.probeAssets,
        variant == 5   ? "shaders/mos_gemm_probe4v16.comp.spv"
        : variant == 4 ? "shaders/mos_gemm_probe4v.comp.spv"
        : variant == 3 ? "shaders/mos_gemm_probe8.comp.spv"
        : variant == 2 ? "shaders/mos_gemm_probe16.comp.spv"
        : variant == 1 ? "shaders/mos_gemm_probe4.comp.spv"
                       : "shaders/mos_gemm_probe.comp.spv");
    VkShaderModule module = impl.makeModule(spirv);
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GemmConstants)};
    VkPipelineLayoutCreateInfo pipeInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeInfo.setLayoutCount = 1;
    pipeInfo.pSetLayouts = &layout;
    pipeInfo.pushConstantRangeCount = 1;
    pipeInfo.pPushConstantRanges = &range;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    requireVk(vkCreatePipelineLayout(impl.device, &pipeInfo, nullptr, &pipelineLayout),
              "probe pipeline layout");
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = pipelineLayout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    requireVk(vkCreateComputePipelines(impl.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                       &pipeline), "probe pipeline");

    bool mismatch = false;
    int64_t best = std::numeric_limits<int64_t>::max();
    for (int run = 0; run < iterations; ++run) {
        requireVk(vkResetCommandBuffer(impl.commandBuffer, 0), "reset");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        requireVk(vkBeginCommandBuffer(impl.commandBuffer, &begin), "begin");
        if (impl.queryPool != VK_NULL_HANDLE) {
            // Two contiguous queries, and read exactly those two. Writing 0 and 2 while
            // reading 0..2 with VK_QUERY_RESULT_WAIT_BIT waits forever on the query in the
            // middle, which was reset and never written -- the probe hung rather than failed.
            vkCmdResetQueryPool(impl.commandBuffer, impl.queryPool, 0, 2);
            vkCmdWriteTimestamp(impl.commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                impl.queryPool, 0);
        }
        vkCmdBindPipeline(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(impl.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout, 0, 1, &set, 0, nullptr);
        GemmConstants constants{m, n, k, 0};
        vkCmdPushConstants(impl.commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(constants), &constants);
        const uint32_t tile = variant >= 3 ? 64U : 32U;
        vkCmdDispatch(impl.commandBuffer, (n + tile - 1) / tile, (m + tile - 1) / tile, 1);
        if (impl.queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(impl.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                impl.queryPool, 1);
        }
        requireVk(vkEndCommandBuffer(impl.commandBuffer), "end");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &impl.commandBuffer;
        requireVk(vkResetFences(impl.device, 1, &impl.fence), "fences");
        requireVk(vkQueueSubmit(impl.queue, 1, &submit, impl.fence), "submit");
        requireVk(vkWaitForFences(impl.device, 1, &impl.fence, VK_TRUE, kFenceTimeoutNs),
                  "wait");
        uint64_t stamps[2]{};
        if (impl.queryPool != VK_NULL_HANDLE &&
            vkGetQueryPoolResults(impl.device, impl.queryPool, 0, 2, sizeof(stamps), stamps,
                                  sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
                == VK_SUCCESS && stamps[1] > stamps[0]) {
            const int64_t ns = static_cast<int64_t>(
                static_cast<double>(stamps[1] - stamps[0]) *
                impl.properties.limits.timestampPeriod);
            best = std::min(best, ns);
        }
    }

    // A fast shader that computes the wrong thing is worth nothing, and the failure mode
    // here is silent: a mis-tiled variant that leaves most of its output untouched looks like
    // a breakthrough. Check a spread of outputs against a host GEMM before believing any
    // number this returns.
    impl.invalidate(c);
    const auto loadA = [&](uint32_t i) {
        return half ? halfToFloat(static_cast<uint16_t*>(a.mapped)[i])
                    : static_cast<float*>(a.mapped)[i];
    };
    const auto loadB = [&](uint32_t i) {
        return half ? halfToFloat(static_cast<uint16_t*>(b.mapped)[i])
                    : static_cast<float*>(b.mapped)[i];
    };
    const auto loadC = [&](uint32_t i) {
        return half ? halfToFloat(static_cast<uint16_t*>(c.mapped)[i])
                    : static_cast<float*>(c.mapped)[i];
    };
    const float tolerance = half ? 3e-2F : 1e-3F;
    const uint32_t stride = std::max(1U, (m * n) / 97U);
    for (uint32_t index = 0; index < m * n; index += stride) {
        const uint32_t row = index / n;
        const uint32_t col = index % n;
        float expected = 0.0F;
        for (uint32_t kk = 0; kk < k; ++kk) expected += loadA(row * k + kk) * loadB(kk * n + col);
        const float actual = loadC(index);
        const float scale = std::max(1.0F, std::fabs(expected));
        if (std::fabs(actual - expected) / scale > tolerance) {
            mismatch = true;
            break;
        }
    }

    vkDestroyPipeline(impl.device, pipeline, nullptr);
    vkDestroyPipelineLayout(impl.device, pipelineLayout, nullptr);
    vkDestroyShaderModule(impl.device, module, nullptr);
    vkDestroyDescriptorPool(impl.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(impl.device, layout, nullptr);
    for (MappedBuffer* buffer : {&a, &b, &c}) {
        vkUnmapMemory(impl.device, buffer->memory);
        vkDestroyBuffer(impl.device, buffer->buffer, nullptr);
        vkFreeMemory(impl.device, buffer->memory, nullptr);
    }
    if (mismatch) return -2;
    return best == std::numeric_limits<int64_t>::max() ? -1 : best;
}

std::string MosVulkan::describeFloat16() const {
    const Impl& impl = *impl_;
    std::ostringstream out;
    out << impl.properties.deviceName
        << "  shaderFloat16=" << (impl.shaderFloat16 ? "yes" : "no")
        << "  storageBuffer16BitAccess=" << (impl.storageBuffer16 ? "yes" : "no")
        << "  VK_KHR_shader_float16_int8=" << (impl.hasFloat16Extension ? "yes" : "no")
        << "  VK_KHR_16bit_storage=" << (impl.has16BitStorageExtension ? "yes" : "no")
        << "  enabled=" << (impl.float16Enabled ? "yes" : "no");
    return out.str();
}

const char* MosVulkan::deviceName() const { return impl_->properties.deviceName; }

int64_t MosVulkan::lastScanNanos() const { return impl_->lastScanNanos; }
int64_t MosVulkan::lastOutputNanos() const { return impl_->lastOutputNanos; }
