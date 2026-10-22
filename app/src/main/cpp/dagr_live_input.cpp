#include <jni.h>

#include <cstdint>

#include "dagr_live_input_core.h"

// Same translation-unit FP discipline as dagr_image_sampling.cpp: the Kotlin reference is
// the contract, so nothing here may contract or reassociate.
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#else
#error "DAGr live input requires Clang's translation-unit FP controls"
#endif
#if defined(__FAST_MATH__)
#error "DAGr live input requires strict floating-point evaluation"
#endif

namespace {

void throwJava(JNIEnv* env, const char* className, const char* message) {
    if (env->ExceptionCheck()) return;
    jclass type = env->FindClass(className);
    if (type != nullptr) {
        env->ThrowNew(type, message);
        env->DeleteLocalRef(type);
    }
}

}  // namespace

// Returns the index at which processing stopped; see dagr_live_input_core.h::advance.
// Arrays are pinned with the critical API for the duration of the loop; no JNI call happens
// while they are held, and every argument is validated before pinning.
extern "C" JNIEXPORT jint JNICALL
Java_com_example_handyevent_DagrInputNative_advance(
        JNIEnv* env, jobject, jintArray xyp, jintArray ts, jint begin, jint end,
        jfloat roiX1, jfloat roiY1, jfloat roiX2, jfloat roiY2, jint rotation,
        jlongArray state, jfloatArray pos, jfloatArray pol) {
    if (xyp == nullptr || ts == nullptr || state == nullptr || pos == nullptr || pol == nullptr) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr input arrays must not be null");
        return begin;
    }
    if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270) {
        throwJava(env, "java/lang/IllegalArgumentException", "Invalid event rotation");
        return begin;
    }
    const jsize xypLength = env->GetArrayLength(xyp);
    const jsize tsLength = env->GetArrayLength(ts);
    const jsize stateLength = env->GetArrayLength(state);
    const jsize posLength = env->GetArrayLength(pos);
    const jsize polLength = env->GetArrayLength(pol);
    if (begin < 0 || end < begin || end > xypLength || end > tsLength) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr input range is outside the batch arrays");
        return begin;
    }
    if (stateLength != dagr_live::kStateSize) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr input state has the wrong size");
        return begin;
    }
    jlong header[dagr_live::kStateSize];
    env->GetLongArrayRegion(state, 0, dagr_live::kStateSize, header);
    if (env->ExceptionCheck()) return begin;
    const jlong capacity = header[dagr_live::kCapacity];
    const jlong count = header[dagr_live::kCount];
    if (capacity <= 0 || capacity > polLength || capacity > posLength / 3 ||
        count < 0 || count > capacity || header[dagr_live::kStart] < dagr_live::kNone ||
        header[dagr_live::kLastLow] < dagr_live::kNone) {
        throwJava(env, "java/lang/IllegalArgumentException", "DAGr input state is inconsistent with its buffers");
        return begin;
    }

    const dagr_live::Roi roi{roiX1, roiY1, roiX2, roiY2, rotation};
    jint* xypData = static_cast<jint*>(env->GetPrimitiveArrayCritical(xyp, nullptr));
    if (xypData == nullptr) return begin;
    jint* tsData = static_cast<jint*>(env->GetPrimitiveArrayCritical(ts, nullptr));
    if (tsData == nullptr) { env->ReleasePrimitiveArrayCritical(xyp, xypData, JNI_ABORT); return begin; }
    jfloat* posData = static_cast<jfloat*>(env->GetPrimitiveArrayCritical(pos, nullptr));
    if (posData == nullptr) {
        env->ReleasePrimitiveArrayCritical(ts, tsData, JNI_ABORT);
        env->ReleasePrimitiveArrayCritical(xyp, xypData, JNI_ABORT);
        return begin;
    }
    jfloat* polData = static_cast<jfloat*>(env->GetPrimitiveArrayCritical(pol, nullptr));
    if (polData == nullptr) {
        env->ReleasePrimitiveArrayCritical(pos, posData, JNI_ABORT);
        env->ReleasePrimitiveArrayCritical(ts, tsData, JNI_ABORT);
        env->ReleasePrimitiveArrayCritical(xyp, xypData, JNI_ABORT);
        return begin;
    }
    static_assert(sizeof(jlong) == sizeof(int64_t) && sizeof(jint) == sizeof(int32_t));
    int64_t* s = reinterpret_cast<int64_t*>(header);
    const jint stopped = dagr_live::advance(reinterpret_cast<const int32_t*>(xypData),
                                            reinterpret_cast<const int32_t*>(tsData), begin, end, roi, s,
                                            posData, polData);
    env->ReleasePrimitiveArrayCritical(pol, polData, 0);
    env->ReleasePrimitiveArrayCritical(pos, posData, 0);
    env->ReleasePrimitiveArrayCritical(ts, tsData, JNI_ABORT);
    env->ReleasePrimitiveArrayCritical(xyp, xypData, JNI_ABORT);
    env->SetLongArrayRegion(state, 0, dagr_live::kStateSize, header);
    return stopped;
}
