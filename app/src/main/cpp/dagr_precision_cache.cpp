#include <jni.h>
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// FP32 arithmetic is preserved around conversions. No graph/coordinate changes.
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrCacheNative_convert(JNIEnv* env,jobject,jfloatArray floats,
    jshortArray half,jbyteArray bytes,jfloatArray scaleArray,jint plane,jboolean encode) {
    try {
        if(!floats || plane<=0 || (!!half==!!bytes))throw std::runtime_error("invalid cache conversion inputs");
        const int n=env->GetArrayLength(floats);
        if(n<=0 || n%plane!=0)throw std::runtime_error("invalid cache shape");
        std::vector<float> values(n);
        if(encode) {
            env->GetFloatArrayRegion(floats,0,n,values.data());
            for(float v:values)if(!std::isfinite(v))throw std::runtime_error("nonfinite cache input");
        }
        if(half) {
            if(env->GetArrayLength(half)!=n)throw std::runtime_error("invalid half length");
            std::vector<int16_t> h(n);
            if(encode) {
                for(float v:values)if(std::abs(v)>65504.f)throw std::runtime_error("half range exceeded");
                int i=0;
                for(;i+4<=n;i+=4)vst1_u16(reinterpret_cast<uint16_t*>(h.data()+i),vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(values.data()+i))));
                for(;i<n;++i) { const __fp16 v=static_cast<__fp16>(values[i]);std::memcpy(&h[i],&v,2); }
                env->SetShortArrayRegion(half,0,n,h.data());
            } else {
                env->GetShortArrayRegion(half,0,n,h.data());
                int i=0;
                for(;i+4<=n;i+=4)vst1q_f32(values.data()+i,vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(h.data()+i)))));
                for(;i<n;++i) { __fp16 v;std::memcpy(&v,&h[i],2);values[i]=v; }
                env->SetFloatArrayRegion(floats,0,n,values.data());
            }
        } else {
            const int channels=n/plane;
            if(env->GetArrayLength(bytes)!=n || !scaleArray || env->GetArrayLength(scaleArray)!=channels)
                throw std::runtime_error("invalid int8 shape");
            std::vector<int8_t> q(n);std::vector<float> scales(channels);
            if(!encode) {env->GetByteArrayRegion(bytes,0,n,q.data());env->GetFloatArrayRegion(scaleArray,0,channels,scales.data());}
            for(int c=0;c<channels;++c) {
                const int begin=c*plane,end=begin+plane;
                if(encode) {
                    float32x4_t maximum=vdupq_n_f32(0.f);int i=begin;
                    for(;i+4<=end;i+=4)maximum=vmaxq_f32(maximum,vabsq_f32(vld1q_f32(values.data()+i)));
                    float m=vmaxvq_f32(maximum);for(;i<end;++i)m=std::max(m,std::abs(values[i]));
                    scales[c]=m==0.f?1.f:m/127.f;
                }
                const float scale=scales[c];if(!(scale>0.f) || !std::isfinite(scale))throw std::runtime_error("invalid int8 scale");
                int i=begin;
                if(encode) {
                    for(;i+4<=end;i+=4) {
                        auto x=vdivq_f32(vld1q_f32(values.data()+i),vdupq_n_f32(scale));
                        x=vmaxq_f32(vdupq_n_f32(-127.f),vminq_f32(vdupq_n_f32(127.f),x));
                        const auto shorts=vqmovn_s32(vcvtnq_s32_f32(x));
                        const auto packed=vqmovn_s16(vcombine_s16(shorts,vdup_n_s16(0)));
                        const uint32_t word=vget_lane_u32(vreinterpret_u32_s8(packed),0);std::memcpy(q.data()+i,&word,4);
                    }
                    for(;i<end;++i)q[i]=static_cast<int8_t>(std::clamp(std::nearbyint(values[i]/scale),-127.f,127.f));
                } else {
                    for(;i+8<=end;i+=8) {
                        const auto h=vmovl_s8(vld1_s8(q.data()+i));
                        vst1q_f32(values.data()+i,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))),scale));
                        vst1q_f32(values.data()+i+4,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h))),scale));
                    }
                    for(;i<end;++i)values[i]=q[i]*scale;
                }
            }
            if(encode) {env->SetByteArrayRegion(bytes,0,n,q.data());env->SetFloatArrayRegion(scaleArray,0,channels,scales.data());}
            else env->SetFloatArrayRegion(floats,0,n,values.data());
        }
    } catch(const std::exception& e) {env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());}
}
