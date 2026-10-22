#include "dagr_spatial_store.h"
#include <jni.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cstring>
#include "dagr_image_sampling_core.h"

void dagr_spatial::Store::setFeatures(const std::array<const float*,5>& values,int64_t epoch) {
    const size_t counts[5]={16*108*160,64*54*80,64*27*40,64*14*20,64*7*10};
    for(size_t j=0;j<5;++j) {
        if(!values[j])throw std::invalid_argument("null owned RGB feature");
        for(size_t i=0;i<counts[j];++i)if(!std::isfinite(values[j][i]))throw std::invalid_argument("nonfinite owned RGB feature");
    }
    std::array<std::vector<float>,4> next;
    for(size_t j=0;j<4;++j)next[j].assign(values[j+1],values[j+1]+counts[j+1]);
    setFeature0(values[0],counts[0],epoch);features_=std::move(next);allFeatureEpoch_=epoch;
}

void dagr_spatial::Store::setFeature0(const float* values,size_t count,int64_t epoch) {
    if(count!=16*108*160 || !values || epoch<=rgbEpoch_ || epoch<0 || revision_==INT64_MAX)
        throw std::invalid_argument("invalid owned RGB feature epoch/shape");
    for(size_t i=0;i<count;++i)if(!std::isfinite(values[i]))throw std::invalid_argument("nonfinite owned RGB feature");
    if(!input_) {
        auto p=std::make_unique<PackedInput>();p->packed.resize(nodes_.size()*19);p->positions.resize(nodes_.size()*3);
        p->integers.resize(nodes_.size()*3);p->channelLast.resize(count);input_=std::move(p);
    }
    dagr_image::transposeChannelLast({16,108,160,215,320},values,input_->channelLast.data());
    feature0Epoch_=epoch;rgb(epoch);
}
const dagr_spatial::PackedInput& dagr_spatial::Store::prepare(bool reuseExpiredFeatures) {
    if(!input_ || feature0Epoch_!=rgbEpoch_)throw std::invalid_argument("owned RGB feature missing or invalidated");
    auto& p=*input_;uint32_t geometrySaved=0;
    // Owned API only expires a chronological prefix and never edits surviving
    // records. Identity endpoints therefore prove survival in O(1), without memcmp.
    if(p.nodes && p.nodes<=size_ && p.origin==start_ && node(0).id==p.firstId && node(p.nodes-1).id==p.lastId)
        geometrySaved=p.nodes;
    uint32_t saved=p.rgbEpoch==rgbEpoch_?geometrySaved:0,moved=0;
    // Sampling depends on XY, polarity and feature epoch, not normalized time.
    // Retain exact sampled bytes after chronological expiry; dense compaction is
    // still O(retained), explicitly not a stable-slot incremental GPU claim.
    if(reuseExpiredFeatures && p.rgbEpoch==rgbEpoch_ && size_ && p.nodes && node(0).id>=p.firstId) {
        const uint64_t offset=node(0).id-p.firstId;
        if(offset<p.nodes) {
            const uint32_t retained=p.nodes-uint32_t(offset);
            if(retained<=size_ && node(retained-1).id==p.lastId) {
                saved=retained;
                if(offset){std::memmove(p.packed.data(),p.packed.data()+size_t(offset)*19,size_t(retained)*19*sizeof(float));moved=retained;}
            }
        }
    }
    for(uint32_t i=geometrySaved;i<size_;++i) {
        const auto& n=node(i);p.positions[3*i]=n.x;p.positions[3*i+1]=n.y;p.positions[3*i+2]=float(n.time-start_)/1000000.f;
        p.integers[3*i]=pixel(n.x,320);p.integers[3*i+1]=pixel(n.y,215);
        p.integers[3*i+2]=int32_t(p.positions[3*i+2]*1000000.f+1e-3f);
    }
    if(saved<size_)dagr_image::sampleInto({16,108,160,215,320},p.channelLast.data(),p.positions.data()+3*saved,
        size_-saved,nullptr,0,p.packed.data()+19*saved,19,1);
    for(uint32_t i=saved;i<size_;++i) {
        const auto& n=node(i);p.packed[19*i]=n.pol;p.packed[19*i+17]=n.x;p.packed[19*i+18]=n.y;
    }
    p.nodes=size_;p.firstId=size_?node(0).id:0;p.lastId=size_?node(size_-1).id:0;p.origin=start_;p.rgbEpoch=rgbEpoch_;
    p.stats={size_,geometrySaved,saved,int64_t(size_-saved)*19,int64_t(size_-geometrySaved),moved};return p;
}

namespace {
std::mutex mutex;
std::unordered_map<int64_t,std::unique_ptr<dagr_spatial::Store>> stores;
int64_t nextHandle=1;
dagr_spatial::Store& get(jlong handle) {
    const auto i=stores.find(handle);if(i==stores.end())throw std::invalid_argument("closed spatial handle");return *i->second;
}
void failure(JNIEnv* env,const std::exception& e) {if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());}
}
std::mutex& dagr_spatial::registryMutex(){return mutex;}
dagr_spatial::Store& dagr_spatial::resolve(int64_t handle){return get(handle);}
extern "C" JNIEXPORT jlong JNICALL
Java_com_example_handyevent_DagrSpatialNative_create(JNIEnv* env,jobject,jint capacity) {
    std::lock_guard<std::mutex> lock(mutex);
    try {if(nextHandle==INT64_MAX)throw std::overflow_error("spatial handles exhausted");
        auto p=std::make_unique<dagr_spatial::Store>(capacity);const auto h=nextHandle++;
        stores.emplace(h,std::move(p));return h;
    }catch(const std::exception& e){failure(env,e);return 0;}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_close(JNIEnv*,jobject,jlong handle) {
    std::lock_guard<std::mutex> lock(mutex);stores.erase(handle);
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_advance(JNIEnv* env,jobject,jlong h,jlong start,jlong cutoff,jfloatArray xyPol,jlongArray times) {
    std::lock_guard<std::mutex> lock(mutex);
    jfloat* p=nullptr;jlong* t=nullptr;
    try {
        auto& s=get(h);
        if(!xyPol || !times || env->GetArrayLength(xyPol)!=int64_t(env->GetArrayLength(times))*3)
            throw std::invalid_argument("invalid spatial delta shape");
        const jsize n=env->GetArrayLength(times);
        if(n) {p=env->GetFloatArrayElements(xyPol,nullptr);if(!p)return;
            t=env->GetLongArrayElements(times,nullptr);if(!t){env->ReleaseFloatArrayElements(xyPol,p,JNI_ABORT);return;}}
        s.advance(start,cutoff,p,t,n);
    }catch(const std::exception& e){failure(env,e);}
    if(t)env->ReleaseLongArrayElements(times,t,JNI_ABORT);
    if(p)env->ReleaseFloatArrayElements(xyPol,p,JNI_ABORT);
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrSpatialNative_stats(JNIEnv* env,jobject,jlong h) {
    std::lock_guard<std::mutex> lock(mutex);try {const auto& s=get(h).stats();jlong a[12];std::copy(s.begin(),s.end(),a);
        auto out=env->NewLongArray(12);if(out)env->SetLongArrayRegion(out,0,12,a);return out;
    }catch(const std::exception& e){failure(env,e);return nullptr;}
}
extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_handyevent_DagrSpatialNative_dirty(JNIEnv* env,jobject,jlong h) {
    std::lock_guard<std::mutex> lock(mutex);try {const auto& d=get(h).dirty();std::vector<jint> keys(d.begin(),d.end());
        auto out=env->NewIntArray(keys.size());if(out && !keys.empty())env->SetIntArrayRegion(out,0,keys.size(),keys.data());return out;
    }catch(const std::exception& e){failure(env,e);return nullptr;}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_acknowledge(JNIEnv* env,jobject,jlong h,jlong revision) {
    std::lock_guard<std::mutex> lock(mutex);try{get(h).acknowledge(revision);}catch(const std::exception& e){failure(env,e);}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_rgb(JNIEnv* env,jobject,jlong h,jlong epoch) {
    std::lock_guard<std::mutex> lock(mutex);try{get(h).rgb(epoch);}catch(const std::exception& e){failure(env,e);}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_snapshot(JNIEnv* env,jobject,jlong h,jfloatArray positions,jfloatArray polarity,jlongArray ids) {
    std::lock_guard<std::mutex> lock(mutex);try {
        auto& s=get(h);const uint32_t n=s.size();
        if(!positions || !polarity || !ids || env->GetArrayLength(positions)!=int64_t(n)*3 ||
            env->GetArrayLength(polarity)!=int64_t(n) || env->GetArrayLength(ids)!=int64_t(n) || env->IsSameObject(positions,polarity))
            throw std::invalid_argument("spatial snapshot shape or alias");
        std::vector<float> p(size_t(n)*3),v(n);std::vector<int64_t> keys(n);s.snapshot(p.data(),v.data(),keys.data());
        std::vector<jlong> longs(keys.begin(),keys.end());
        if(n){env->SetFloatArrayRegion(positions,0,n*3,p.data());env->SetFloatArrayRegion(polarity,0,n,v.data());env->SetLongArrayRegion(ids,0,n,longs.data());}
    }catch(const std::exception& e){failure(env,e);}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_audit(JNIEnv* env,jobject,jlong h) {
    std::lock_guard<std::mutex> lock(mutex);try{get(h).audit();}catch(const std::exception& e){failure(env,e);}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_feature0(JNIEnv* env,jobject,jlong h,jlong epoch,jfloatArray feature) {
    std::lock_guard<std::mutex> lock(mutex);jfloat* values=nullptr;
    try {
        auto& s=get(h);if(!feature || env->GetArrayLength(feature)!=16*108*160)throw std::invalid_argument("owned feature shape");
        values=env->GetFloatArrayElements(feature,nullptr);if(!values)return;s.setFeature0(values,16*108*160,epoch);
    }catch(const std::exception& e){failure(env,e);}
    if(values)env->ReleaseFloatArrayElements(feature,values,JNI_ABORT);
}
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrSpatialNative_prepare(JNIEnv* env,jobject,jlong h) {
    std::lock_guard<std::mutex> lock(mutex);try {const auto& p=get(h).prepare();jlong values[6];std::copy(p.stats.begin(),p.stats.end(),values);
        auto out=env->NewLongArray(6);if(out)env->SetLongArrayRegion(out,0,6,values);return out;
    }catch(const std::exception& e){failure(env,e);return nullptr;}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_preparedSnapshot(JNIEnv* env,jobject,jlong h,jfloatArray packed,jintArray integers) {
    std::lock_guard<std::mutex> lock(mutex);try {const auto& p=get(h).prepare();
        if(!packed || !integers || env->GetArrayLength(packed)!=int64_t(p.nodes)*19 || env->GetArrayLength(integers)!=int64_t(p.nodes)*3)
            throw std::invalid_argument("owned prepared snapshot shape");
        if(p.nodes){env->SetFloatArrayRegion(packed,0,p.nodes*19,p.packed.data());env->SetIntArrayRegion(integers,0,p.nodes*3,p.integers.data());}
    }catch(const std::exception& e){failure(env,e);}
}
extern "C" JNIEXPORT void JNICALL
Java_com_example_handyevent_DagrSpatialNative_features(JNIEnv* env,jobject,jlong h,jlong epoch,
    jfloatArray f0,jfloatArray f1,jfloatArray f2,jfloatArray f3,jfloatArray f4) {
    std::lock_guard<std::mutex> lock(mutex);
    const std::array<jfloatArray,5> arrays{f0,f1,f2,f3,f4};std::array<jfloat*,5> p{};
    try {
        auto& s=get(h);const jsize counts[5]={16*108*160,64*54*80,64*27*40,64*14*20,64*7*10};
        for(size_t j=0;j<5;++j)if(!arrays[j] || env->GetArrayLength(arrays[j])!=counts[j])throw std::invalid_argument("owned RGB shapes");
        bool valid=true;for(size_t j=0;j<5;++j){p[j]=env->GetFloatArrayElements(arrays[j],nullptr);if(!p[j]){valid=false;break;}}
        if(valid)s.setFeatures({p[0],p[1],p[2],p[3],p[4]},epoch);
    }catch(const std::exception& e){failure(env,e);}
    for(size_t j=0;j<5;++j)if(p[j])env->ReleaseFloatArrayElements(arrays[j],p[j],JNI_ABORT);
}
