#include <jni.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <algorithm>
#include <vector>
#include <atomic>
#include <array>
#include <mutex>
#include <sched.h>
#include <unistd.h>
#include <sys/resource.h>
#include <time.h>
#include <cerrno>
#include <android/trace.h>

#include "dagr_image_sampling_core.h"
#include "dagr_block1_prepare_specialized.h"
#include "dagr_block1_pixel_cache.h"
#include "dagr_image_gpu_prepare.h"

// This translation unit must match the Kotlin reference's individual FP32 operations.
// Keep these settings local: changing contraction for the graph/conv kernels is unrelated.
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#else
#error "DAGr image sampling requires Clang's translation-unit FP controls"
#endif
#if defined(__FAST_MATH__)
#error "DAGr image sampling requires strict floating-point validation and evaluation"
#endif

namespace {

static_assert(sizeof(jfloat) == 4 && std::numeric_limits<jfloat>::is_iec559);
std::atomic<uint64_t> eventInputValidationCalls{0};
std::atomic<uint64_t> block1SpecializedCalls{0};
std::atomic<uint64_t> block1PixelCacheCounts[4]{};
thread_local bool block1PreparationTrace = false;

// Debug-only opt-in. OFF never calls tracing APIs or reads a clock.
class PreparationTraceScope {
public:
    PreparationTraceScope(bool enabled, const char* name) : active_(enabled && ATrace_isEnabled()) {
        if (active_) ATrace_beginSection(name);
    }
    ~PreparationTraceScope() { if (active_) ATrace_endSection(); }
    void next(const char* name) {
        if (active_) { ATrace_endSection(); ATrace_beginSection(name); }
    }
private:
    bool active_;
};

void throwJava(JNIEnv* env, const char* className, const char* message) {
    if (env->ExceptionCheck()) return;
    jclass type = env->FindClass(className);
    if (type != nullptr) {
        env->ThrowNew(type, message);
        env->DeleteLocalRef(type);
    }
}

// GetFloatArrayElements is deliberately non-critical: validation may throw a Java
// exception, and normal JVM allocation/GC must remain possible while these views live.
class FloatArrayElements {
public:
    FloatArrayElements(JNIEnv* env, jfloatArray array, jint releaseMode)
        : env_(env), array_(array), releaseMode_(releaseMode),
          data_(env->GetFloatArrayElements(array, nullptr)) {
        if (data_ == nullptr) {
            throwJava(env_, "java/lang/OutOfMemoryError", "Cannot access DAGr sampling array");
        }
    }
    ~FloatArrayElements() {
        if (data_ != nullptr) env_->ReleaseFloatArrayElements(array_, data_, releaseMode_);
    }
    FloatArrayElements(const FloatArrayElements&) = delete;
    FloatArrayElements& operator=(const FloatArrayElements&) = delete;
    jfloat* data() const { return data_; }
private:
    JNIEnv* env_;
    jfloatArray array_;
    jint releaseMode_;
    jfloat* data_;
};

bool checkedProduct(JNIEnv* env, jint a, jint b, jint* result) {
    // Callers provide nonnegative dimensions. Two jint factors fit int64_t.
    const int64_t product = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    if (product > std::numeric_limits<jsize>::max() ||
        static_cast<uint64_t>(product) > std::numeric_limits<std::size_t>::max() / sizeof(jfloat)) {
        throwJava(env, "java/lang/ArithmeticException", "DAGr sampling shape exceeds array limits");
        return false;
    }
    *result = static_cast<jint>(product);
    return true;
}

bool finiteArray(const jfloat* values, jsize count) {
    for (jsize i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) return false;
    }
    return true;
}

// Channel-last scratch for sampleAlignedInto, reused across calls of the same thread
// (the event pipeline samples five maps per window on one worker).
thread_local std::vector<float> g_channelLast;
thread_local std::vector<float> g_gridSamples;
thread_local std::vector<uint8_t> g_gridValid;

}  // namespace

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_example_handyevent_DagrImageNative_yuv420Rgb(
        JNIEnv* env, jobject, jobject yBuffer, jobject uBuffer, jobject vBuffer, jintArray metadata) {
    if (!metadata || env->GetArrayLength(metadata) != 16) {
        throwJava(env,"java/lang/IllegalArgumentException","YUV metadata must contain 16 integers");
        return nullptr;
    }
    jint m[16]; env->GetIntArrayRegion(metadata,0,16,m);
    if (env->ExceptionCheck()) return nullptr;
    const int64_t right=static_cast<int64_t>(m[0])+m[2];
    const int64_t bottom=static_cast<int64_t>(m[1])+m[3];
    const int64_t pixels=static_cast<int64_t>(m[2])*m[3];
    if (m[0]<0 || m[1]<0 || m[2]<=0 || m[3]<=0 || right>INT32_MAX || bottom>INT32_MAX ||
        pixels>INT32_MAX/3) {
        throwJava(env,"java/lang/IllegalArgumentException","Invalid YUV crop or output size");
        return nullptr;
    }
    const jobject buffers[]={yBuffer,uBuffer,vBuffer};
    const uint8_t* planes[3];
    for (int p=0;p<3;++p) {
        const int k=4+4*p;
        const int64_t r=p==0 ? right : (right+1)/2;
        const int64_t b=p==0 ? bottom : (bottom+1)/2;
        const jlong capacity=buffers[p] ? env->GetDirectBufferCapacity(buffers[p]) : -1;
        planes[p]=buffers[p] ? static_cast<const uint8_t*>(env->GetDirectBufferAddress(buffers[p])) : nullptr;
        if (!planes[p] || m[k]<0 || m[k+1]<=0 || m[k+2]<=0 || m[k+3]>capacity ||
            (r-1)*m[k+2]>=m[k+1] || m[k]+(b-1)*m[k+1]+(r-1)*m[k+2]>=m[k+3]) {
            throwJava(env,"java/lang/IllegalArgumentException","YUV direct plane is truncated or has invalid strides");
            return nullptr;
        }
    }
    jbyteArray output=env->NewByteArray(static_cast<jsize>(pixels*3));
    if (!output) return nullptr;
    jbyte* dst=env->GetByteArrayElements(output,nullptr);
    if (!dst) return nullptr;
    size_t index=0;
    const auto sample=[&](int p,int x,int y) {
        const int k=4+4*p;
        return static_cast<int>(planes[p][static_cast<size_t>(m[k])+static_cast<size_t>(y)*m[k+1]+
            static_cast<size_t>(x)*m[k+2]]);
    };
    for (int y=m[1];y<bottom;++y) for (int x=m[0];x<right;++x) {
        const int luma=std::max(0,sample(0,x,y)-16);
        const int u=sample(1,x/2,y/2)-128, v=sample(2,x/2,y/2)-128;
        dst[index++]=static_cast<jbyte>(std::clamp((298*luma+409*v+128)>>8,0,255));
        dst[index++]=static_cast<jbyte>(std::clamp((298*luma-100*u-208*v+128)>>8,0,255));
        dst[index++]=static_cast<jbyte>(std::clamp((298*luma+516*u+128)>>8,0,255));
    }
    env->ReleaseByteArrayElements(output,dst,0);
    return output;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrImageNative_allFinite(JNIEnv* env, jobject, jfloatArray values) {
    if (values == nullptr) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr finite-check array must not be null");
        return JNI_FALSE;
    }
    const jsize count = env->GetArrayLength(values);
    if (count == 0) return JNI_TRUE;
    FloatArrayElements input(env, values, JNI_ABORT);
    if (input.data() == nullptr) return JNI_FALSE;  // Preserve allocation/access exception.
    return finiteArray(input.data(), count) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_DagrImageNative_eventInputValidationCount(JNIEnv*, jobject) {
    return static_cast<jlong>(eventInputValidationCalls.load(std::memory_order_relaxed));
}

// Keep the reference's observable order: shape, polarity, all-position finite scan,
// then the first out-of-domain node. Views are read-only and never held over GPU work.
extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrImageNative_validateEventInput(JNIEnv* env, jobject,
        jfloatArray positions, jfloatArray polarity) {
    if (positions == nullptr || polarity == nullptr) {
        throwJava(env,"java/lang/IllegalArgumentException","Event input must not be null"); return -4;
    }
    const jsize positionCount=env->GetArrayLength(positions), nodes=env->GetArrayLength(polarity);
    if (static_cast<int64_t>(nodes)*3 != positionCount) {
        throwJava(env,"java/lang/IllegalArgumentException","Event input shape mismatch"); return -4;
    }
    eventInputValidationCalls.fetch_add(1,std::memory_order_relaxed);
    if (nodes == 0) return -1;
    {
        FloatArrayElements input(env,polarity,JNI_ABORT);
        if (input.data()==nullptr) return -4;
        for (jsize i=0;i<nodes;++i)
            if (input.data()[i]!=-1.0f && input.data()[i]!=1.0f) return -2;
    }
    FloatArrayElements input(env,positions,JNI_ABORT);
    if (input.data()==nullptr) return -4;
    if (!finiteArray(input.data(),positionCount)) return -3;
    for (jsize i=0;i<nodes;++i) {
        const float x=input.data()[3*i],y=input.data()[3*i+1],t=input.data()[3*i+2];
        if (!(x>=0.0f && x<1.0f && y>=0.0f && y<1.0f && t>=0.0f && t<=1.0f)) return i;
    }
    return -1;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrImageNative_allUnitInterval(JNIEnv* env, jobject, jfloatArray values) {
    if (values == nullptr) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr range-check array must not be null");
        return JNI_FALSE;
    }
    const jsize count = env->GetArrayLength(values);
    if (count == 0) return JNI_TRUE;
    FloatArrayElements input(env, values, JNI_ABORT);
    if (input.data() == nullptr) return JNI_FALSE;  // Preserve allocation/access exception.
    for (jsize i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, input.data() + i, sizeof(bits));
        // Nonnegative IEEE-754 floats have increasing unsigned encodings. Only encodings
        // from +0 through 1 and the exceptional -0 encoding belong to the closed interval.
        // This also rejects every NaN/Inf and negative subnormal without FP arithmetic.
        if (bits > UINT32_C(0x3f800000) && bits != UINT32_C(0x80000000)) return JNI_FALSE;
    }
    return JNI_TRUE;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_example_handyevent_DagrImageNative_sampleAligned(
        JNIEnv* env, jobject,
        jfloatArray feature, jint channels, jint featureHeight, jint featureWidth,
        jfloatArray nodePos, jint modelHeight, jint modelWidth) {
    if (feature == nullptr || nodePos == nullptr) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr sampling arrays must not be null");
        return nullptr;
    }
    if (channels <= 0 || featureHeight <= 0 || featureWidth <= 0 ||
        modelHeight <= 1 || modelWidth <= 1) {
        throwJava(env, "java/lang/IllegalArgumentException", "Invalid DAGr sampling dimensions");
        return nullptr;
    }

    const jsize featureLength = env->GetArrayLength(feature);
    const jsize positionLength = env->GetArrayLength(nodePos);
    if (positionLength % 3 != 0) {
        throwJava(env, "java/lang/IllegalArgumentException", "Node positions must have shape [N,3]");
        return nullptr;
    }
    const jint nodeCount = positionLength / 3;
    jint plane = 0;
    jint expectedFeatures = 0;
    jint outputLength = 0;
    if (!checkedProduct(env, featureHeight, featureWidth, &plane) ||
        !checkedProduct(env, plane, channels, &expectedFeatures)) return nullptr;
    if (featureLength != expectedFeatures) {
        throwJava(env, "java/lang/IllegalArgumentException", "Feature length does not match [C,H,W]");
        return nullptr;
    }
    if (!checkedProduct(env, nodeCount, channels, &outputLength)) return nullptr;

    FloatArrayElements input(env, feature, JNI_ABORT);
    if (input.data() == nullptr) return nullptr;
    if (!finiteArray(input.data(), featureLength)) {
        throwJava(env, "java/lang/IllegalArgumentException", "Features must contain only finite values");
        return nullptr;
    }
    // Validate feature contents even for N=0, matching the Kotlin reference.
    if (nodeCount == 0) return env->NewFloatArray(0);

    FloatArrayElements positions(env, nodePos, JNI_ABORT);
    if (positions.data() == nullptr) return nullptr;
    if (!finiteArray(positions.data(), positionLength)) {
        throwJava(env, "java/lang/IllegalArgumentException", "All position components must be finite");
        return nullptr;
    }

    jfloatArray output = env->NewFloatArray(outputLength);
    if (output == nullptr) return nullptr;  // JVM has raised OutOfMemoryError.
    FloatArrayElements result(env, output, 0);
    if (result.data() == nullptr) return nullptr;
    // NewFloatArray is zero-initialized, including every out-of-bounds sample. The loop
    // itself lives in dagr_image_sampling_core.h (sampleReference) so the desktop check and
    // sampleAlignedInto share it.
    const dagr_image::Geometry geometry{channels, featureHeight, featureWidth, modelHeight, modelWidth};
    dagr_image::sampleReference(geometry, input.data(), positions.data(), nodeCount, result.data());
    return output;
}

// Sample straight into a strided [N, stride] buffer: image channels at
// [imageOffset, imageOffset + channels), optionally the caller's event channels
// [0, eventChannels) copied from eventValues[N, eventChannels]. Columns outside those two
// ranges are left untouched. Bit-identical to sampleAligned followed by per-node copies
// (dagr_image_sampling_core.h explains why); eventValues are copied verbatim, not validated.
static void sampleAlignedIntoImpl(
        JNIEnv* env,
        jfloatArray feature, jint channels, jint featureHeight, jint featureWidth,
        jfloatArray nodePos, jint modelHeight, jint modelWidth,
        jfloatArray eventValues, jint eventChannels,
        jfloatArray out, jint stride, jint imageOffset, bool spareCapacity, bool gridCache = false) {
    if (feature == nullptr || nodePos == nullptr || out == nullptr) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr sampling arrays must not be null");
        return;
    }
    if (channels <= 0 || featureHeight <= 0 || featureWidth <= 0 ||
        modelHeight <= 1 || modelWidth <= 1) {
        throwJava(env, "java/lang/IllegalArgumentException", "Invalid DAGr sampling dimensions");
        return;
    }
    if (stride <= 0 || imageOffset < 0 || static_cast<int64_t>(imageOffset) + channels > stride) {
        throwJava(env, "java/lang/IllegalArgumentException", "Image channels do not fit the output row");
        return;
    }
    if (eventValues == nullptr ? eventChannels != 0 : (eventChannels <= 0 || eventChannels > imageOffset)) {
        throwJava(env, "java/lang/IllegalArgumentException", "Event channels must precede the image channels");
        return;
    }
    const jsize featureLength = env->GetArrayLength(feature);
    const jsize positionLength = env->GetArrayLength(nodePos);
    if (positionLength % 3 != 0) {
        throwJava(env, "java/lang/IllegalArgumentException", "Node positions must have shape [N,3]");
        return;
    }
    const jint nodeCount = positionLength / 3;
    jint plane = 0;
    jint expectedFeatures = 0;
    jint outputLength = 0;
    jint eventLength = 0;
    if (!checkedProduct(env, featureHeight, featureWidth, &plane) ||
        !checkedProduct(env, plane, channels, &expectedFeatures) ||
        !checkedProduct(env, nodeCount, stride, &outputLength) ||
        !checkedProduct(env, nodeCount, eventChannels, &eventLength)) return;
    if (featureLength != expectedFeatures) {
        throwJava(env, "java/lang/IllegalArgumentException", "Feature length does not match [C,H,W]");
        return;
    }
    if (env->GetArrayLength(out) < outputLength ||
        (!spareCapacity && env->GetArrayLength(out) != outputLength)) {
        throwJava(env, "java/lang/IllegalArgumentException", "Output length does not match [N,stride]");
        return;
    }
    if (eventValues != nullptr && env->GetArrayLength(eventValues) != eventLength) {
        throwJava(env, "java/lang/IllegalArgumentException", "Event values do not match [N,eventChannels]");
        return;
    }
    if (spareCapacity && (env->IsSameObject(out, feature) || env->IsSameObject(out, nodePos) ||
                          (eventValues != nullptr && env->IsSameObject(out, eventValues)))) {
        throwJava(env, "java/lang/IllegalArgumentException", "Scratch output must not alias input");
        return;
    }

    FloatArrayElements input(env, feature, JNI_ABORT);
    if (input.data() == nullptr) return;
    if (!finiteArray(input.data(), featureLength)) {
        throwJava(env, "java/lang/IllegalArgumentException", "Features must contain only finite values");
        return;
    }
    if (nodeCount == 0) return;   // feature contents validated even for N=0, like sampleAligned

    FloatArrayElements positions(env, nodePos, JNI_ABORT);
    if (positions.data() == nullptr) return;
    if (!finiteArray(positions.data(), positionLength)) {
        throwJava(env, "java/lang/IllegalArgumentException", "All position components must be finite");
        return;
    }
    const dagr_image::Geometry geometry{channels, featureHeight, featureWidth, modelHeight, modelWidth};
    try {
        g_channelLast.resize(static_cast<std::size_t>(expectedFeatures));
    } catch (const std::bad_alloc&) {
        throwJava(env, "java/lang/OutOfMemoryError", "Cannot allocate the channel-last feature scratch");
        return;
    }
    dagr_image::transposeChannelLast(geometry, input.data(), g_channelLast.data());

    FloatArrayElements result(env, out, 0);
    if (result.data() == nullptr) return;
    if (gridCache && eventValues == nullptr && channels == 16 && modelWidth == 320 &&
            modelHeight == 215 && nodeCount >= 8192) {
        // Events at the same quantized model pixel sample exactly the same image row.
        // Cache only within this call; every new RGB feature map invalidates the cache.
        // Arbitrary/subpixel positions use the original loop, preserving its FP32 order.
        try {
            g_gridSamples.resize(static_cast<size_t>(modelWidth) * modelHeight * channels);
            g_gridValid.assign(static_cast<size_t>(modelWidth) * modelHeight, 0);
        } catch (const std::bad_alloc&) {
            throwJava(env, "java/lang/OutOfMemoryError", "Cannot allocate pixel sampling cache");
            return;
        }
        const float* pos = positions.data();
        for (int32_t i = 0; i < nodeCount; ++i) {
            float* row = result.data() + static_cast<size_t>(i) * stride;
            const float px = pos[3*i], py = pos[3*i+1];
            // Bounds precede float-to-int conversion, including huge finite coordinates.
            const int x = px >= 0.f && px < 1.f ? static_cast<int>(px * modelWidth + 1e-3f) : -1;
            const int y = py >= 0.f && py < 1.f ? static_cast<int>(py * modelHeight + 1e-3f) : -1;
            if (x >= 0 && x < modelWidth && y >= 0 && y < modelHeight &&
                    px == static_cast<float>(x) / modelWidth && py == static_cast<float>(y) / modelHeight) {
                const size_t key = static_cast<size_t>(y) * modelWidth + x;
                float* sample = g_gridSamples.data() + key * channels;
                if (!g_gridValid[key]) {
                    dagr_image::sampleInto(geometry, g_channelLast.data(), pos + 3*i, 1,
                                          nullptr, 0, sample, channels, 0);
                    g_gridValid[key] = 1;
                }
                std::memcpy(row + imageOffset, sample, static_cast<size_t>(channels) * sizeof(float));
            } else {
                dagr_image::sampleInto(geometry, g_channelLast.data(), pos + 3*i, 1,
                                      nullptr, 0, row, stride, imageOffset);
            }
        }
        return;
    }
    if (eventValues == nullptr) {
        dagr_image::sampleInto(geometry, g_channelLast.data(), positions.data(), nodeCount,
                               nullptr, 0, result.data(), stride, imageOffset);
        return;
    }
    FloatArrayElements events(env, eventValues, JNI_ABORT);
    if (events.data() == nullptr) return;
    dagr_image::sampleInto(geometry, g_channelLast.data(), positions.data(), nodeCount,
                           events.data(), eventChannels, result.data(), stride, imageOffset);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_sampleAlignedIntoGridCached(
        JNIEnv* env, jobject, jfloatArray feature, jint channels, jint featureHeight, jint featureWidth,
        jfloatArray nodePos, jint modelHeight, jint modelWidth, jfloatArray out, jint stride, jint imageOffset) {
    sampleAlignedIntoImpl(env, feature, channels, featureHeight, featureWidth, nodePos,
                          modelHeight, modelWidth, nullptr, 0, out, stride, imageOffset, true, true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_prepareBlock1DirectNative(
        JNIEnv* env, jobject, jfloatArray feature, jfloatArray nodePos, jfloatArray polarity,
        jobject packedBuffer, jobject positionBuffer, jboolean fusedPrepare, jboolean specializedPrepare, jboolean pixelCache) {
    PreparationTraceScope total(block1PreparationTrace, "DAGR_block1_prepare_jni");
    PreparationTraceScope phase(block1PreparationTrace, "DAGR_block1_prepare_shape");
    if ((fusedPrepare == JNI_TRUE) + (specializedPrepare == JNI_TRUE) + (pixelCache == JNI_TRUE) > 1) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 preparation candidates are exclusive"); return;
    }
    if (!feature || !nodePos || !polarity || env->GetArrayLength(feature)!=16*108*160 ||
            env->GetArrayLength(nodePos)%3!=0) {
        throwJava(env,"java/lang/IllegalArgumentException","Invalid fixed block1 input shapes"); return;
    }
    const jsize n=env->GetArrayLength(nodePos)/3;
    if (n>150000 || env->GetArrayLength(polarity)!=n || !packedBuffer || !positionBuffer ||
            env->GetDirectBufferCapacity(packedBuffer)<static_cast<jlong>(n)*19*4 ||
            env->GetDirectBufferCapacity(positionBuffer)<static_cast<jlong>(n)*3*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 direct capacity is invalid"); return;
    }
    auto* packed=static_cast<float*>(env->GetDirectBufferAddress(packedBuffer));
    auto* positionsInt=static_cast<int32_t*>(env->GetDirectBufferAddress(positionBuffer));
    if (!packed || !positionsInt || reinterpret_cast<uintptr_t>(packed)%alignof(float) ||
            reinterpret_cast<uintptr_t>(positionsInt)%alignof(int32_t) ||
            env->IsSameObject(packedBuffer,positionBuffer)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 requires independent aligned direct buffers"); return;
    }
    // Reject overlapping slices too; ordinary pipeline allocations are independent.
    const uintptr_t a=reinterpret_cast<uintptr_t>(packed),b=reinterpret_cast<uintptr_t>(positionsInt);
    if (a<b+static_cast<uintptr_t>(n)*3*4 && b<a+static_cast<uintptr_t>(n)*19*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 buffers overlap"); return;
    }
    phase.next("DAGR_block1_prepare_acquire");
    FloatArrayElements f(env,feature,JNI_ABORT),p(env,nodePos,JNI_ABORT),pol(env,polarity,JNI_ABORT);
    if (!f.data() || !p.data() || !pol.data()) return;
    phase.next("DAGR_block1_prepare_finite");
    if (!finiteArray(f.data(),16*108*160) || !finiteArray(p.data(),n*3)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 inputs must be finite"); return;
    }
    phase.next("DAGR_block1_prepare_domain");
    for(jsize i=0;i<n;++i) {
        if (!(p.data()[3*i]>=0.f && p.data()[3*i]<1.f && p.data()[3*i+1]>=0.f && p.data()[3*i+1]<1.f &&
              p.data()[3*i+2]>=0.f && p.data()[3*i+2]<=1.f && (pol.data()[i]==1.f || pol.data()[i]==-1.f))) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 input outside frozen model domain"); return;
        }
    }
    phase.next("DAGR_block1_prepare_transpose");
    const dagr_image::Geometry geometry{16,108,160,215,320};
    try { g_channelLast.resize(16*108*160); }
    catch(const std::bad_alloc&) { throwJava(env,"java/lang/OutOfMemoryError","Block1 sampling scratch"); return; }
    dagr_image::transposeChannelLast(geometry,f.data(),g_channelLast.data());
    phase.next("DAGR_block1_prepare_sample");
    if (specializedPrepare == JNI_TRUE) {
        block1SpecializedCalls.fetch_add(1, std::memory_order_relaxed);
        if (dagr_image::prepareBlock1Specialized(g_channelLast.data(), p.data(), pol.data(), n, packed, positionsInt)) {
            phase.next("DAGR_block1_prepare_release"); return;
        }
    }
    if (fusedPrepare == JNI_TRUE && dagr_image::prepareBlock1Fused(
            g_channelLast.data(), p.data(), pol.data(), n, packed, positionsInt)) {
        phase.next("DAGR_block1_prepare_release"); return;
    }
    // Reference stays available for A/B and replays the original partial writes before
    // throwing if a valid normalized coordinate rounds outside the frozen model image.
    if (pixelCache == JNI_TRUE && n>=8192) {
        try {
            g_gridSamples.resize(320*215*16);
            g_gridValid.assign(320*215,0);
        } catch(const std::bad_alloc&) {
            throwJava(env,"java/lang/OutOfMemoryError","Block1 pixel sampling scratch");return;
        }
        const auto counts=dagr_image::sampleBlock1PixelCached(g_channelLast.data(),p.data(),n,
            packed,g_gridSamples.data(),g_gridValid.data());
        block1PixelCacheCounts[0].fetch_add(1,std::memory_order_relaxed);
        block1PixelCacheCounts[1].fetch_add(counts.hits,std::memory_order_relaxed);
        block1PixelCacheCounts[2].fetch_add(counts.misses,std::memory_order_relaxed);
        block1PixelCacheCounts[3].fetch_add(counts.fallback,std::memory_order_relaxed);
    } else dagr_image::sampleInto(geometry,g_channelLast.data(),p.data(),n,nullptr,0,packed,19,1);
    phase.next("DAGR_block1_prepare_pack");
    for(jsize i=0;i<n;++i) {
        packed[19*i]=pol.data()[i]; packed[19*i+17]=p.data()[3*i]; packed[19*i+18]=p.data()[3*i+1];
        positionsInt[3*i]=static_cast<int32_t>(p.data()[3*i]*320.f+1e-3f);
        positionsInt[3*i+1]=static_cast<int32_t>(p.data()[3*i+1]*215.f+1e-3f);
        positionsInt[3*i+2]=static_cast<int32_t>(p.data()[3*i+2]*1000000.f+1e-3f);
        if (positionsInt[3*i]>=320 || positionsInt[3*i+1]>=215) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 rounded position outside image"); return;
        }
    }
    // f/p/pol destruct before phase/total, so the release slice includes JNI_ABORT releases.
    phase.next("DAGR_block1_prepare_release");
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrImageNative_prepareBlock1PrefixDirectNative(
        JNIEnv* env, jobject, jfloatArray feature, jfloatArray nodePos, jfloatArray polarity,
        jobject packedBuffer, jobject positionBuffer,
        jfloatArray oldFeature, jfloatArray oldPos, jfloatArray oldPolarity) {
    const jboolean fusedPrepare=JNI_FALSE, specializedPrepare=JNI_FALSE, pixelCache=JNI_FALSE;
    // The caller owns the SAME direct buffers as the previous successful prepare.
    // Cache snapshots are immutable; graph/activation reuse has another native guard.
    PreparationTraceScope total(block1PreparationTrace, "DAGR_block1_prepare_jni");
    PreparationTraceScope phase(block1PreparationTrace, "DAGR_block1_prepare_shape");
    if ((fusedPrepare == JNI_TRUE) + (specializedPrepare == JNI_TRUE) + (pixelCache == JNI_TRUE) > 1) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 preparation candidates are exclusive"); return 0;
    }
    if (!feature || !nodePos || !polarity || env->GetArrayLength(feature)!=16*108*160 ||
            env->GetArrayLength(nodePos)%3!=0) {
        throwJava(env,"java/lang/IllegalArgumentException","Invalid fixed block1 input shapes"); return 0;
    }
    const jsize n=env->GetArrayLength(nodePos)/3;
    if (n>150000 || env->GetArrayLength(polarity)!=n || !packedBuffer || !positionBuffer ||
            env->GetDirectBufferCapacity(packedBuffer)<static_cast<jlong>(n)*19*4 ||
            env->GetDirectBufferCapacity(positionBuffer)<static_cast<jlong>(n)*3*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 direct capacity is invalid"); return 0;
    }
    auto* packed=static_cast<float*>(env->GetDirectBufferAddress(packedBuffer));
    auto* positionsInt=static_cast<int32_t*>(env->GetDirectBufferAddress(positionBuffer));
    if (!packed || !positionsInt || reinterpret_cast<uintptr_t>(packed)%alignof(float) ||
            reinterpret_cast<uintptr_t>(positionsInt)%alignof(int32_t) ||
            env->IsSameObject(packedBuffer,positionBuffer)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 requires independent aligned direct buffers"); return 0;
    }
    // Reject overlapping slices too; ordinary pipeline allocations are independent.
    const uintptr_t a=reinterpret_cast<uintptr_t>(packed),b=reinterpret_cast<uintptr_t>(positionsInt);
    if (a<b+static_cast<uintptr_t>(n)*3*4 && b<a+static_cast<uintptr_t>(n)*19*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 buffers overlap"); return 0;
    }
    phase.next("DAGR_block1_prepare_acquire");
    FloatArrayElements f(env,feature,JNI_ABORT),p(env,nodePos,JNI_ABORT),pol(env,polarity,JNI_ABORT);
    if (!f.data() || !p.data() || !pol.data()) return 0;
    phase.next("DAGR_block1_prepare_finite");
    if (!finiteArray(f.data(),16*108*160) || !finiteArray(p.data(),n*3)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 inputs must be finite"); return 0;
    }
    phase.next("DAGR_block1_prepare_domain");
    for(jsize i=0;i<n;++i) {
        if (!(p.data()[3*i]>=0.f && p.data()[3*i]<1.f && p.data()[3*i+1]>=0.f && p.data()[3*i+1]<1.f &&
              p.data()[3*i+2]>=0.f && p.data()[3*i+2]<=1.f && (pol.data()[i]==1.f || pol.data()[i]==-1.f))) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 input outside frozen model domain"); return 0;
        }
    }
    jsize saved=0;
    if (oldFeature && oldPos && oldPolarity && env->GetArrayLength(oldFeature)==16*108*160 &&
            env->GetArrayLength(oldPos)%3==0) {
        const jsize oldN=env->GetArrayLength(oldPos)/3;
        if (oldN>0 && oldN<=n && env->GetArrayLength(oldPolarity)==oldN) {
            FloatArrayElements of(env,oldFeature,JNI_ABORT),op(env,oldPos,JNI_ABORT),ov(env,oldPolarity,JNI_ABORT);
            if (!of.data() || !op.data() || !ov.data()) return 0;
            if (std::memcmp(of.data(),f.data(),16*108*160*sizeof(float))==0 &&
                std::memcmp(op.data(),p.data(),static_cast<size_t>(oldN)*3*sizeof(float))==0 &&
                std::memcmp(ov.data(),pol.data(),static_cast<size_t>(oldN)*sizeof(float))==0) saved=oldN;
        }
    }
    phase.next("DAGR_block1_prepare_transpose");
    const dagr_image::Geometry geometry{16,108,160,215,320};
    try { g_channelLast.resize(16*108*160); }
    catch(const std::bad_alloc&) { throwJava(env,"java/lang/OutOfMemoryError","Block1 sampling scratch"); return 0; }
    dagr_image::transposeChannelLast(geometry,f.data(),g_channelLast.data());
    phase.next("DAGR_block1_prepare_sample");
    if (specializedPrepare == JNI_TRUE) {
        block1SpecializedCalls.fetch_add(1, std::memory_order_relaxed);
        if (dagr_image::prepareBlock1Specialized(g_channelLast.data(), p.data(), pol.data(), n, packed, positionsInt)) {
            phase.next("DAGR_block1_prepare_release"); return 0;
        }
    }
    if (fusedPrepare == JNI_TRUE && dagr_image::prepareBlock1Fused(
            g_channelLast.data(), p.data(), pol.data(), n, packed, positionsInt)) {
        phase.next("DAGR_block1_prepare_release"); return 0;
    }
    // Reference stays available for A/B and replays the original partial writes before
    // throwing if a valid normalized coordinate rounds outside the frozen model image.
    if (pixelCache == JNI_TRUE && n>=8192) {
        try {
            g_gridSamples.resize(320*215*16);
            g_gridValid.assign(320*215,0);
        } catch(const std::bad_alloc&) {
            throwJava(env,"java/lang/OutOfMemoryError","Block1 pixel sampling scratch");return 0;
        }
        const auto counts=dagr_image::sampleBlock1PixelCached(g_channelLast.data(),p.data(),n,
            packed,g_gridSamples.data(),g_gridValid.data());
        block1PixelCacheCounts[0].fetch_add(1,std::memory_order_relaxed);
        block1PixelCacheCounts[1].fetch_add(counts.hits,std::memory_order_relaxed);
        block1PixelCacheCounts[2].fetch_add(counts.misses,std::memory_order_relaxed);
        block1PixelCacheCounts[3].fetch_add(counts.fallback,std::memory_order_relaxed);
    } else dagr_image::sampleInto(geometry,g_channelLast.data(),p.data()+3*saved,n-saved,nullptr,0,packed+19*saved,19,1);
    phase.next("DAGR_block1_prepare_pack");
    for(jsize i=saved;i<n;++i) {
        packed[19*i]=pol.data()[i]; packed[19*i+17]=p.data()[3*i]; packed[19*i+18]=p.data()[3*i+1];
        positionsInt[3*i]=static_cast<int32_t>(p.data()[3*i]*320.f+1e-3f);
        positionsInt[3*i+1]=static_cast<int32_t>(p.data()[3*i+1]*215.f+1e-3f);
        positionsInt[3*i+2]=static_cast<int32_t>(p.data()[3*i+2]*1000000.f+1e-3f);
        if (positionsInt[3*i]>=320 || positionsInt[3*i+1]>=215) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 rounded position outside image"); return 0;
        }
    }
    // f/p/pol destruct before phase/total, so the release slice includes JNI_ABORT releases.
    phase.next("DAGR_block1_prepare_release");
    return saved;
}

// Default-off prefix for a GPU sampler. The original complete feature/position
// validation order and graph integer coordinate arithmetic are kept on the CPU.
// No [N,19] samples are materialized. Guard rejection is replayed by the caller
// through prepareBlock1DirectNative, preserving the original fallback result.
extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrImageNative_prepareBlock1GpuTapsNative(
        JNIEnv* env, jobject, jfloatArray feature, jfloatArray nodePos, jfloatArray polarity,
        jobject positionBuffer, jobject tapBuffer) {
    if (!feature || !nodePos || !polarity || env->GetArrayLength(feature)!=16*108*160 ||
            env->GetArrayLength(nodePos)%3!=0) {
        throwJava(env,"java/lang/IllegalArgumentException","Invalid fixed block1 input shapes"); return 128;
    }
    const jsize n=env->GetArrayLength(nodePos)/3;
    if (n>150000 || env->GetArrayLength(polarity)!=n || !positionBuffer || !tapBuffer ||
            env->GetDirectBufferCapacity(positionBuffer)<static_cast<jlong>(n)*3*4 ||
            env->GetDirectBufferCapacity(tapBuffer)<static_cast<jlong>(n)*32) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 direct capacity is invalid"); return 128;
    }
    auto* positionsInt=static_cast<int32_t*>(env->GetDirectBufferAddress(positionBuffer));
    auto* records=static_cast<dagr_image_gpu::TapRecord*>(env->GetDirectBufferAddress(tapBuffer));
    if (!positionsInt || !records || env->IsSameObject(positionBuffer,tapBuffer) || reinterpret_cast<uintptr_t>(positionsInt)%alignof(int32_t) ||
            reinterpret_cast<uintptr_t>(records)%alignof(dagr_image_gpu::TapRecord)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 GPU tap buffers require independent aligned storage"); return 128;
    }
    const uintptr_t a=reinterpret_cast<uintptr_t>(positionsInt),b=reinterpret_cast<uintptr_t>(records);
    if (a<b+static_cast<uintptr_t>(n)*32 && b<a+static_cast<uintptr_t>(n)*3*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 buffers overlap"); return 128;
    }
    FloatArrayElements f(env,feature,JNI_ABORT),p(env,nodePos,JNI_ABORT),pol(env,polarity,JNI_ABORT);
    if (!f.data() || !p.data() || !pol.data()) return 128;
    if (!finiteArray(f.data(),16*108*160) || !finiteArray(p.data(),n*3)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 inputs must be finite"); return 128;
    }
    for(jsize i=0;i<n;++i) {
        if (!(p.data()[3*i]>=0.f && p.data()[3*i]<1.f && p.data()[3*i+1]>=0.f && p.data()[3*i+1]<1.f &&
              p.data()[3*i+2]>=0.f && p.data()[3*i+2]<=1.f && (pol.data()[i]==1.f || pol.data()[i]==-1.f))) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 input outside frozen model domain"); return 128;
        }
    }
    // A rounded-boundary rejection is replayed in the old routine so its partial
    // packed-buffer writes and original exception remain observable to the caller.
    for(jsize i=0;i<n;++i) {
        positionsInt[3*i]=static_cast<int32_t>(p.data()[3*i]*320.f+1e-3f);
        positionsInt[3*i+1]=static_cast<int32_t>(p.data()[3*i+1]*215.f+1e-3f);
        positionsInt[3*i+2]=static_cast<int32_t>(p.data()[3*i+2]*1000000.f+1e-3f);
        if (positionsInt[3*i]>=320 || positionsInt[3*i+1]>=215) return 256;
    }
    const dagr_image_gpu::Geometry geometry{108,160,215,320};
    const auto result=dagr_image_gpu::prepareTaps(geometry,p.data(),static_cast<size_t>(n)*3,n,records,n);
    if (result!=dagr_image_gpu::PrepareStatus::ok) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 GPU tap preparation failed"); return 128;
    }
    return static_cast<jint>(dagr_image_gpu::classifyArithmetic(f.data(),16*108*160,records,n).reasonMask);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrImageNative_setBlock1PreparationTrace(JNIEnv*, jobject, jboolean enabled) {
#ifdef DAGR_ENABLE_TEST_HOOKS
    block1PreparationTrace = enabled == JNI_TRUE;
    return JNI_TRUE;
#else
    block1PreparationTrace = false;
    return enabled == JNI_TRUE ? JNI_FALSE : JNI_TRUE;
#endif
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_sampleAlignedInto(
        JNIEnv* env, jobject, jfloatArray feature, jint channels, jint featureHeight, jint featureWidth,
        jfloatArray nodePos, jint modelHeight, jint modelWidth, jfloatArray eventValues, jint eventChannels,
        jfloatArray out, jint stride, jint imageOffset) {
    sampleAlignedIntoImpl(env, feature, channels, featureHeight, featureWidth, nodePos,
                          modelHeight, modelWidth, eventValues, eventChannels, out, stride, imageOffset, false);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_sampleAlignedIntoScratch(
        JNIEnv* env, jobject, jfloatArray feature, jint channels, jint featureHeight, jint featureWidth,
        jfloatArray nodePos, jint modelHeight, jint modelWidth, jfloatArray eventValues, jint eventChannels,
        jfloatArray out, jint stride, jint imageOffset) {
    sampleAlignedIntoImpl(env, feature, channels, featureHeight, featureWidth, nodePos,
                          modelHeight, modelWidth, eventValues, eventChannels, out, stride, imageOffset, true);
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_DagrImageNative_block1SpecializedCount(JNIEnv*, jobject) {
    return static_cast<jlong>(block1SpecializedCalls.load(std::memory_order_relaxed));
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrImageNative_block1PixelCacheStats(JNIEnv* env, jobject) {
    jlong values[4];
    for(size_t i=0;i<4;++i)values[i]=static_cast<jlong>(block1PixelCacheCounts[i].load(std::memory_order_relaxed));
    jlongArray out=env->NewLongArray(4);
    if(out)env->SetLongArrayRegion(out,0,4,values);
    return out;
}

// Independent cache owns its checked input snapshots and transpose. No caller-provided
// "old input" array is trusted. Direct buffers remain private to the pipeline and are
// retained by JNI global references until explicit reset/close or buffer replacement.
namespace {
struct NativeInputCache {
    bool valid=false;
    jsize nodes=0;
    jobject packedRef=nullptr, positionRef=nullptr;
    std::vector<float> feature, positions, polarity, channelLast;
    std::array<int64_t,7> stats{};
    std::array<int64_t,4> geometryStats{};
    void releaseRefs(JNIEnv* env) {
        if(packedRef)env->DeleteGlobalRef(packedRef);
        if(positionRef)env->DeleteGlobalRef(positionRef);
        packedRef=nullptr;positionRef=nullptr;valid=false;nodes=0;
    }
};
NativeInputCache nativeInputCache;
std::mutex nativeInputCacheMutex;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_clearBlock1NativeInputCache(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    nativeInputCache.releaseRefs(env);
    nativeInputCache=NativeInputCache{};
}

// Drop every validity witness and JNI owner, while keeping only allocation capacity.
// No retained bytes can be consumed until the ordinary full validation/commit succeeds.
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrImageNative_invalidateBlock1NativeInputCacheRetainingCapacity(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    nativeInputCache.releaseRefs(env);
    nativeInputCache.feature.clear();nativeInputCache.positions.clear();
    nativeInputCache.polarity.clear();nativeInputCache.channelLast.clear();
    nativeInputCache.stats.fill(0);nativeInputCache.geometryStats.fill(0);
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrImageNative_block1NativeInputCacheCapacity(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    const auto& s=nativeInputCache;
    jlong values[7]={static_cast<jlong>(s.feature.capacity()*sizeof(float)),
        static_cast<jlong>(s.positions.capacity()*sizeof(float)),
        static_cast<jlong>(s.polarity.capacity()*sizeof(float)),
        static_cast<jlong>(s.channelLast.capacity()*sizeof(float)),
        s.valid?1:0,s.nodes,(s.packedRef?1:0)+(s.positionRef?1:0)};
    jlongArray out=env->NewLongArray(7);
    if(out)env->SetLongArrayRegion(out,0,7,values);return out;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrImageNative_block1NativeInputCacheStats(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    jlong values[7];for(int i=0;i<7;++i)values[i]=nativeInputCache.stats[i];
    jlongArray out=env->NewLongArray(7);if(out)env->SetLongArrayRegion(out,0,7,values);return out;
}

// n, checked geometry reused, newly validated/converted rows, resampled feature rows.
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrImageNative_block1NativeGeometryStats(JNIEnv* env,jobject) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    jlong values[4];for(int i=0;i<4;++i)values[i]=nativeInputCache.geometryStats[i];
    jlongArray out=env->NewLongArray(4);if(out)env->SetLongArrayRegion(out,0,4,values);return out;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrImageNative_prepareBlock1CachedDirectNative(
    JNIEnv* env,jobject,jfloatArray feature,jfloatArray nodePos,jfloatArray polarity,
    jobject packedBuffer,jobject positionBuffer,jboolean allowReuse) {
    std::lock_guard<std::mutex> lock(nativeInputCacheMutex);
    auto& state=nativeInputCache;
    const bool priorValid=state.valid;state.valid=false;state.stats.fill(0);state.geometryStats.fill(0);
    PreparationTraceScope total(block1PreparationTrace,"DAGR_block1_cached_prepare_jni");
    PreparationTraceScope phase(block1PreparationTrace,"DAGR_block1_cached_shape");
    if(!feature || !nodePos || !polarity || env->GetArrayLength(feature)!=16*108*160 ||
        env->GetArrayLength(nodePos)%3!=0) {
        throwJava(env,"java/lang/IllegalArgumentException","Invalid fixed block1 input shapes");return 0;
    }
    const jsize n=env->GetArrayLength(nodePos)/3;
    if(n==0 || n>150000 || env->GetArrayLength(polarity)!=n || !packedBuffer || !positionBuffer ||
        env->GetDirectBufferCapacity(packedBuffer)<static_cast<jlong>(n)*19*4 ||
        env->GetDirectBufferCapacity(positionBuffer)<static_cast<jlong>(n)*3*4) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 direct capacity is invalid");return 0;
    }
    auto* packed=static_cast<float*>(env->GetDirectBufferAddress(packedBuffer));
    auto* integers=static_cast<int32_t*>(env->GetDirectBufferAddress(positionBuffer));
    const uintptr_t a=reinterpret_cast<uintptr_t>(packed),b=reinterpret_cast<uintptr_t>(integers);
    if(!packed || !integers || a%alignof(float) || b%alignof(int32_t) ||
        env->IsSameObject(packedBuffer,positionBuffer) ||
        (a<b+static_cast<uintptr_t>(n)*3*4 && b<a+static_cast<uintptr_t>(n)*19*4)) {
        throwJava(env,"java/lang/IllegalArgumentException","Block1 requires independent aligned direct buffers");return 0;
    }
    phase.next("DAGR_block1_cached_acquire");
    FloatArrayElements f(env,feature,JNI_ABORT),p(env,nodePos,JNI_ABORT),pol(env,polarity,JNI_ABORT);
    if(!f.data() || !p.data() || !pol.data())return 0;
    try {
        phase.next("DAGR_block1_cached_compare");
        const bool sameBuffers=state.packedRef && state.positionRef &&
            env->IsSameObject(state.packedRef,packedBuffer) && env->IsSameObject(state.positionRef,positionBuffer);
        const bool comparable=allowReuse==JNI_TRUE && priorValid && sameBuffers;
        const bool sameFeature=comparable && state.feature.size()==16*108*160 &&
            std::memcmp(state.feature.data(),f.data(),state.feature.size()*sizeof(float))==0;
        jsize geometrySaved=0;
        if(comparable && state.nodes>0 && state.nodes<=n &&
            state.positions.size()==static_cast<size_t>(state.nodes)*3 &&
            state.polarity.size()==static_cast<size_t>(state.nodes) &&
            std::memcmp(state.positions.data(),p.data(),state.positions.size()*sizeof(float))==0 &&
            std::memcmp(state.polarity.data(),pol.data(),state.polarity.size()*sizeof(float))==0) geometrySaved=state.nodes;
        // RGB refresh invalidates every packed feature row, but not byte-identical
        // event geometry in the same private buffers. Never reuse fused activations.
        const jsize saved=sameFeature ? geometrySaved : 0;
        phase.next("DAGR_block1_cached_validate");
        // The equality proof is against snapshots committed only after successful
        // finite/domain/rounded-pixel checks, so old values need no second scan.
        if((!sameFeature && !finiteArray(f.data(),16*108*160)) || !finiteArray(p.data()+3*geometrySaved,(n-geometrySaved)*3)) {
            throwJava(env,"java/lang/IllegalArgumentException","Block1 inputs must be finite");return 0;
        }
        for(jsize i=geometrySaved;i<n;++i) {
            if(!(p.data()[3*i]>=0.f && p.data()[3*i]<1.f && p.data()[3*i+1]>=0.f && p.data()[3*i+1]<1.f &&
                p.data()[3*i+2]>=0.f && p.data()[3*i+2]<=1.f && (pol.data()[i]==1.f || pol.data()[i]==-1.f))) {
                throwJava(env,"java/lang/IllegalArgumentException","Block1 input outside frozen model domain");return 0;
            }
        }
        phase.next("DAGR_block1_cached_transpose");
        const dagr_image::Geometry geometry{16,108,160,215,320};
        if(!sameFeature) {
            state.channelLast.resize(16*108*160);
            dagr_image::transposeChannelLast(geometry,f.data(),state.channelLast.data());
        }
        phase.next("DAGR_block1_cached_sample");
        dagr_image::sampleInto(geometry,state.channelLast.data(),p.data()+3*saved,n-saved,nullptr,0,packed+19*saved,19,1);
        for(jsize i=saved;i<n;++i) {
            packed[19*i]=pol.data()[i];packed[19*i+17]=p.data()[3*i];packed[19*i+18]=p.data()[3*i+1];
        }
        for(jsize i=geometrySaved;i<n;++i) {
            integers[3*i]=static_cast<int32_t>(p.data()[3*i]*320.f+1e-3f);
            integers[3*i+1]=static_cast<int32_t>(p.data()[3*i+1]*215.f+1e-3f);
            integers[3*i+2]=static_cast<int32_t>(p.data()[3*i+2]*1000000.f+1e-3f);
            if(integers[3*i]>=320 || integers[3*i+1]>=215) {
                throwJava(env,"java/lang/IllegalArgumentException","Block1 rounded position outside image");return 0;
            }
        }
        phase.next("DAGR_block1_cached_commit");
        if(!sameBuffers) {
            state.releaseRefs(env);
            state.packedRef=env->NewGlobalRef(packedBuffer);
            if(!state.packedRef)return 0;
            state.positionRef=env->NewGlobalRef(positionBuffer);
            if(!state.positionRef) {state.releaseRefs(env);return 0;}
        }
        if(!sameFeature)state.feature.assign(f.data(),f.data()+16*108*160);
        state.positions.resize(static_cast<size_t>(n)*3);state.polarity.resize(n);
        std::copy(p.data()+3*geometrySaved,p.data()+3*n,state.positions.data()+3*geometrySaved);
        std::copy(pol.data()+geometrySaved,pol.data()+n,state.polarity.data()+geometrySaved);
        state.nodes=n;state.valid=true;
        state.geometryStats={n,geometrySaved,n-geometrySaved,n-saved};
        state.stats={n,saved,n-saved,int64_t(n-geometrySaved)*4,!sameFeature,!sameFeature,
            int64_t(state.feature.size()+state.positions.size()+state.polarity.size())};
        phase.next("DAGR_block1_cached_release");
        return saved;
    } catch(const std::bad_alloc&) {
        throwJava(env,"java/lang/OutOfMemoryError","Block1 native input cache");return 0;
    } catch(const std::exception& e) {
        throwJava(env,"java/lang/IllegalArgumentException",e.what());return 0;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_handyevent_DagrImageNative_rawFloatArraysEqual(JNIEnv* env,jobject,jfloatArray a,jfloatArray b) {
    if(!a || !b) {throwJava(env,"java/lang/IllegalArgumentException","Null equality input");return JNI_FALSE;}
    const jsize n=env->GetArrayLength(a);
    if(n!=env->GetArrayLength(b))return JNI_FALSE;
    if(n==0 || env->IsSameObject(a,b))return JNI_TRUE;
    FloatArrayElements av(env,a,JNI_ABORT),bv(env,b,JNI_ABORT);
    if(!av.data() || !bv.data())return JNI_FALSE;
    return std::memcmp(av.data(),bv.data(),static_cast<size_t>(n)*sizeof(float))==0?JNI_TRUE:JNI_FALSE;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrImageNative_currentThreadExecution(JNIEnv* env,jobject) {
    cpu_set_t allowed;CPU_ZERO(&allowed);
    const int affinityResult=sched_getaffinity(0,sizeof(allowed),&allowed);
    uint64_t mask=0;
    if(affinityResult==0)for(unsigned k=0;k<64 && k<CPU_SETSIZE;++k)if(CPU_ISSET(k,&allowed))mask|=uint64_t(1)<<k;
    errno=0;const int priority=getpriority(PRIO_PROCESS,0);const bool priorityOk=errno==0;
    timespec cpu{},wall{};
    const bool cpuOk=clock_gettime(CLOCK_THREAD_CPUTIME_ID,&cpu)==0;
    const bool wallOk=clock_gettime(CLOCK_MONOTONIC,&wall)==0;
    jlong values[6]={gettid(),sched_getcpu(),priorityOk?priority:INT32_MIN,
        affinityResult==0?static_cast<jlong>(mask):-1,
        cpuOk?cpu.tv_sec*1000000000LL+cpu.tv_nsec:-1,
        wallOk?wall.tv_sec*1000000000LL+wall.tv_nsec:-1};
    jlongArray out=env->NewLongArray(6);if(out)env->SetLongArrayRegion(out,0,6,values);return out;
}
