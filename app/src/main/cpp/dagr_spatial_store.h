#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// CPU-owned event membership. Morton identifies a spatial bucket, never an event.
// Stable monotonically allocated event IDs distinguish repeated XY/time/polarity.
// No caller can mutate retained bytes; all mutations enter through advance().
namespace dagr_spatial {
struct PackedInput {
    std::vector<float> packed,positions,channelLast;
    std::vector<int32_t> integers;
    uint32_t nodes=0;uint64_t firstId=0,lastId=0;
    int64_t origin=-1,rgbEpoch=-1;
    std::array<int64_t,6> stats{};
};
class Store {
public:
    static constexpr uint32_t width=320,height=215,block=16,buckets=1024,none=UINT32_MAX;
    struct alignas(16) Node {uint64_t id=0;int64_t time=0;float x=0,y=0,pol=0;uint32_t key=0,prev=none,next=none;};
    static_assert(alignof(Node)==16 && sizeof(Node)%16==0);
    struct Bucket {uint32_t head=none,count=0;};
    static int pixel(float x,int scale) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        return int(x*float(scale)+1e-3f);
    }
    static uint32_t checkedCapacity(uint32_t n) {
        if(!n || n>150000)throw std::invalid_argument("invalid spatial capacity");return n;
    }
    explicit Store(uint32_t capacity):nodes_(checkedCapacity(capacity)),order_(capacity),free_(capacity) {
        for(uint32_t i=0;i<capacity;++i)free_[i]=capacity-i-1;
        freeCount_=capacity;dirtyKeys_.reserve(buckets);stats_[11]=-1;
    }
    static uint32_t morton(uint32_t x,uint32_t y) {
        uint32_t key=0;for(uint32_t i=0;i<5;++i)key|=((x>>i)&1)<<(2*i)|((y>>i)&1)<<(2*i+1);
        return key;
    }
    // [start,cutoff), ordered packet events. Validation completes before mutation.
    // Complexity O(new + expired + touched buckets); surviving nodes are not read.
    template<class Time>void advance(int64_t start,int64_t cutoff,const float* xyPol,const Time* times,uint32_t count) {
        if(start<0 || cutoff<start || cutoff-start>1000000 || (initialized_ && (start<start_ || cutoff<cutoff_)))
            throw std::invalid_argument("nonmonotone or invalid spatial window");
        if(count>nodes_.size() || (count && (!xyPol || !times)))throw std::invalid_argument("invalid delta storage");
        int64_t last=lastAccepted_;
        for(uint32_t i=0;i<count;++i) {
            const float x=xyPol[3*i],y=xyPol[3*i+1],p=xyPol[3*i+2];
            if(!(x>=0 && x<1 && y>=0 && y<1 && (p==1 || p==-1)) ||
                pixel(x,320)>=320 || pixel(y,215)>=215 ||
                times[i]<start || times[i]>=cutoff || times[i]<last || (initialized_ && times[i]<cutoff_))
                throw std::invalid_argument("invalid or late event delta");
            last=times[i];
        }
        uint32_t expired=0;
        while(expired<size_ && nodes_[order_[(head_+expired)%nodes_.size()]].time<start)++expired;
        if(size_-expired+count>nodes_.size())throw std::invalid_argument("spatial capacity exceeded");
        if(nextId_>uint64_t(INT64_MAX)-count || revision_==INT64_MAX)throw std::overflow_error("spatial revision exhausted");
        const uint32_t before=size_,retained=size_-expired;uint64_t touches=0;
        for(uint32_t i=0;i<expired;++i) {
            const uint32_t slot=order_[head_];const auto& n=nodes_[slot];auto& b=grid_[n.key];
            touches+=markNeighborhood(n.x,n.y);
            if(n.prev!=none)nodes_[n.prev].next=n.next;else b.head=n.next;
            if(n.next!=none)nodes_[n.next].prev=n.prev;
            --b.count;free_[freeCount_++]=slot;head_=(head_+1)%nodes_.size();--size_;
        }
        for(uint32_t i=0;i<count;++i) {
            const uint32_t slot=free_[--freeCount_];auto& n=nodes_[slot];
            n={nextId_++,times[i],xyPol[3*i],xyPol[3*i+1],xyPol[3*i+2],0,none,none};
            n.key=morton(uint32_t(pixel(n.x,320))/block,uint32_t(pixel(n.y,215))/block);
            auto& b=grid_[n.key];n.next=b.head;if(b.head!=none)nodes_[b.head].prev=slot;
            b.head=slot;++b.count;order_[(head_+size_)%nodes_.size()]=slot;++size_;
            touches+=markNeighborhood(n.x,n.y);
        }
        if(count || expired)++geometryRevision_;
        ++revision_;start_=start;cutoff_=cutoff;lastAccepted_=last;initialized_=true;
        // Explicit work counters, not inferred cache hit rates or bus byte counts.
        stats_={int64_t(size_),int64_t(retained),count,expired,revision_,geometryRevision_,count,
            int64_t(expired)*2+(expired<before?1:0),int64_t(touches),int64_t(dirtyKeys_.size()),
            int64_t(snapshotRows_),int64_t(rgbEpoch_)};
    }
    void rgb(int64_t epoch) {
        if(epoch<0 || epoch<=rgbEpoch_)throw std::invalid_argument("RGB epochs must increase");
        if(revision_==INT64_MAX)throw std::overflow_error("spatial revision exhausted");
        rgbEpoch_=epoch;stats_[11]=epoch;stats_[4]=++revision_; // geometry and membership deliberately survive
    }
    void acknowledge(int64_t revision) {
        if(revision!=revision_)throw std::invalid_argument("stale dirty acknowledgement");
        for(uint32_t key:dirtyKeys_)dirtyBits_[key/64]&=~(uint64_t(1)<<(key%64));
        dirtyKeys_.clear();stats_[9]=0;
    }
    uint32_t size()const{return size_;}
    const Node& node(uint32_t i)const {return nodes_[order_[(head_+i)%nodes_.size()]];}
    int64_t origin()const{return start_;}
    int64_t rgbEpoch()const{return rgbEpoch_;}
    void setFeature0(const float* values,size_t count,int64_t epoch);
    void setFeatures(const std::array<const float*,5>& values,int64_t epoch);
    const float* feature(uint32_t index)const {
        if(index<1 || index>4 || allFeatureEpoch_!=rgbEpoch_)throw std::invalid_argument("complete owned RGB features required");
        return features_[index-1].data();
    }
    const PackedInput& prepare(bool reuseExpiredFeatures=false);
    int64_t revision()const{return revision_;}
    const std::array<int64_t,12>& stats()const{return stats_;}
    const std::vector<uint32_t>& dirty()const{return dirtyKeys_;}
    template<class F>void each(F f)const {
        for(uint32_t i=0;i<size_;++i)f(i,nodes_[order_[(head_+i)%nodes_.size()]]);
    }
    // Compatibility/oracle only. Its O(N) work is exposed, not counted as delta speed.
    void snapshot(float* positions,float* polarity,int64_t* ids) {
        each([&](uint32_t i,const Node& n){positions[3*i]=n.x;positions[3*i+1]=n.y;
            positions[3*i+2]=float(n.time-start_)/1000000.f;polarity[i]=n.pol;ids[i]=int64_t(n.id);});
        snapshotRows_+=size_;stats_[10]=snapshotRows_;
    }
    // Diagnostic invariant audit; never called on the append/expiry hot path.
    void audit()const {
        std::vector<uint8_t> seen(nodes_.size(),0);uint32_t total=0;
        for(uint32_t key=0;key<buckets;++key) {
            uint32_t count=0,prev=none;
            for(uint32_t p=grid_[key].head;p!=none;p=nodes_[p].next) {
                if(p>=nodes_.size() || seen[p] || nodes_[p].prev!=prev || nodes_[p].key!=key)
                    throw std::runtime_error("spatial bucket invariant");
                seen[p]=1;prev=p;++count;
            }
            if(count!=grid_[key].count)throw std::runtime_error("spatial bucket count");total+=count;
        }
        if(total!=size_ || size_+freeCount_!=nodes_.size())throw std::runtime_error("spatial size invariant");
        int64_t last=-1;uint64_t id=0;
        each([&](uint32_t,const Node& n){if(n.time<last || n.id<=id)throw std::runtime_error("spatial order invariant");last=n.time;id=n.id;});
    }
private:
    uint32_t markNeighborhood(float xf,float yf) {
        // Input graph radius=4 pixels. This marks seed candidate buckets only;
        // downstream message/pooling dependencies must still be propagated exactly.
        const int x=pixel(xf,320),y=pixel(yf,215);uint32_t touches=0;
        for(int by=std::max(0,y-4)/16;by<=std::min(214,y+4)/16;++by)
            for(int bx=std::max(0,x-4)/16;bx<=std::min(319,x+4)/16;++bx) {
                const uint32_t key=morton(bx,by);const uint64_t bit=uint64_t(1)<<(key%64);
                if(!(dirtyBits_[key/64]&bit)){dirtyBits_[key/64]|=bit;dirtyKeys_.push_back(key);}
                ++touches;
            }
        return touches;
    }
    std::vector<Node> nodes_;std::vector<uint32_t> order_,free_,dirtyKeys_;
    std::array<Bucket,buckets> grid_{};std::array<uint64_t,buckets/64> dirtyBits_{};
    uint32_t freeCount_=0,head_=0,size_=0;uint64_t nextId_=1,snapshotRows_=0;
    int64_t start_=0,cutoff_=0,lastAccepted_=-1,revision_=0,geometryRevision_=0,rgbEpoch_=-1;
    bool initialized_=false;std::array<int64_t,12> stats_{};
    std::unique_ptr<PackedInput> input_;
    int64_t feature0Epoch_=-1;
    std::array<std::vector<float>,4> features_;
    int64_t allFeatureEpoch_=-1;
};
// Callers hold this mutex while resolving and consuming a state, never cache a
// raw pointer across calls. Engine lock precedes registry lock; no reverse edge.
std::mutex& registryMutex();
Store& resolve(int64_t handle);
} // namespace dagr_spatial
