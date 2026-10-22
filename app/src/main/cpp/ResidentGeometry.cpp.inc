    // Included inside DagrEngine's public section. All buffers below are owned
    // independently of selectSlot()/LayerState. The caller holds g_mutex and
    // completes the previous fence before prepare/destroy. This subsystem never
    // submits, waits, records timestamps, or executes a feature convolution.
    struct ResidentGeometryNodePush {
        uint32_t mode, inputCapacity, clusterCapacity, voxelCapacity;
        uint32_t sizeXBits, sizeYBits, sizeTBits, sizeBBits;
        uint32_t strideX, strideY, strideT, strideB;
        uint32_t whInvXBits, whInvYBits, groupsPerRow;
    };
    struct ResidentGeometryEdgePush {
        uint32_t mode, inputKind, inputCapacity, inputEdgeCapacity;
        uint32_t inputEdgeStride, inputNeighbors, clusterCapacity;
        uint32_t wordsPerRow, maxEdges, groupsPerRow;
    };
    struct ResidentGeometryScanPush { uint32_t count, totalSlot; };
    static_assert(sizeof(ResidentGeometryNodePush)==60);
    static_assert(sizeof(ResidentGeometryEdgePush)==40);
    static_assert(sizeof(ResidentGeometryScanPush)==8);

    struct ResidentGeometryLevel {
        uint32_t inputCapacity=0, clusterCapacity=0, voxelCapacity=0;
        uint32_t maxEdges=0, wordsPerRow=0;
        MappedBuffer raw, occupancy, voxelNew, inv, counts, bases, fill, members;
        MappedBuffer positions, bitmap, rowCounts, rowBases, edges, meta;
        // Valid only after successful readResidentGeometry().
        uint32_t nodes=0, edgeCount=0, inputNodes=0;
        std::vector<float> hostPositions;
        std::vector<int32_t> hostEdges; // compact [2,edgeCount], unlike GPU capacity stride
        std::vector<uint32_t> hostCounts;
        VkDescriptorPool descriptorPool=VK_NULL_HANDLE;
        VkDescriptorSet nodeSet=VK_NULL_HANDLE, edgeSet=VK_NULL_HANDLE;
        std::array<VkDescriptorSet,3> scanSets{};
        ResidentGeometryNodePush nodePush{};
        ResidentGeometryEdgePush edgePush{};
        uint32_t recordNodeBound=0, recordEdgeBound=0;
    };
    std::array<ResidentGeometryLevel,4> residentGeometry_;
    MappedBuffer residentGeometryInputMeta_;
    uint32_t residentGeometryInputNodes_=0;
    bool residentGeometryPrepared_=false, residentGeometryReady_=false;
    VkShaderModule residentGeometryNodeModule_=VK_NULL_HANDLE;
    VkShaderModule residentGeometryEdgeModule_=VK_NULL_HANDLE;
    VkShaderModule residentGeometryScanModule_=VK_NULL_HANDLE;
    VkDescriptorSetLayout residentGeometryNodeSetLayout_=VK_NULL_HANDLE;
    VkDescriptorSetLayout residentGeometryEdgeSetLayout_=VK_NULL_HANDLE;
    VkDescriptorSetLayout residentGeometryScanSetLayout_=VK_NULL_HANDLE;
    VkPipelineLayout residentGeometryNodeLayout_=VK_NULL_HANDLE;
    VkPipelineLayout residentGeometryEdgeLayout_=VK_NULL_HANDLE;
    VkPipelineLayout residentGeometryScanLayout_=VK_NULL_HANDLE;
    VkPipeline residentGeometryNodePipeline_=VK_NULL_HANDLE;
    VkPipeline residentGeometryEdgePipeline_=VK_NULL_HANDLE;
    VkPipeline residentGeometryScanPipeline_=VK_NULL_HANDLE;

    static uint32_t residentGeometryFloatBits(float value) {
        uint32_t bits; std::memcpy(&bits,&value,sizeof(bits)); return bits;
    }
    static uint32_t residentGeometryCheckedU32(uint64_t value,const char* message) {
        if(value>std::numeric_limits<uint32_t>::max()) throw std::runtime_error(message);
        return static_cast<uint32_t>(value);
    }

    void destroyResidentGeometryLevel(ResidentGeometryLevel& level) noexcept {
        if(level.descriptorPool!=VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device_,level.descriptorPool,nullptr);
        for(MappedBuffer* buffer : {&level.raw,&level.occupancy,&level.voxelNew,&level.inv,
                &level.counts,&level.bases,&level.fill,&level.members,&level.positions,
                &level.bitmap,&level.rowCounts,&level.rowBases,&level.edges,&level.meta})
            releaseBuffer(*buffer);
        level=ResidentGeometryLevel{};
    }
    // Hook before DagrEngine destroys its VkDevice and after its final fence.
    void destroyResidentGeometry() noexcept {
        residentGeometryPrepared_=false; residentGeometryReady_=false;
        for(auto& level:residentGeometry_) destroyResidentGeometryLevel(level);
        releaseBuffer(residentGeometryInputMeta_);
        for(VkPipeline* pipeline : {&residentGeometryNodePipeline_,&residentGeometryEdgePipeline_,
                                   &residentGeometryScanPipeline_}) {
            if(*pipeline!=VK_NULL_HANDLE) vkDestroyPipeline(device_,*pipeline,nullptr);
            *pipeline=VK_NULL_HANDLE;
        }
        for(VkPipelineLayout* layout : {&residentGeometryNodeLayout_,&residentGeometryEdgeLayout_,
                                        &residentGeometryScanLayout_}) {
            if(*layout!=VK_NULL_HANDLE) vkDestroyPipelineLayout(device_,*layout,nullptr);
            *layout=VK_NULL_HANDLE;
        }
        for(VkShaderModule* module : {&residentGeometryNodeModule_,&residentGeometryEdgeModule_,
                                      &residentGeometryScanModule_}) {
            if(*module!=VK_NULL_HANDLE) vkDestroyShaderModule(device_,*module,nullptr);
            *module=VK_NULL_HANDLE;
        }
        for(VkDescriptorSetLayout* layout : {&residentGeometryNodeSetLayout_,
                &residentGeometryEdgeSetLayout_,&residentGeometryScanSetLayout_}) {
            if(*layout!=VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_,*layout,nullptr);
            *layout=VK_NULL_HANDLE;
        }
        residentGeometryInputNodes_=0;
    }

    void initializeResidentGeometry(AAssetManager* assets) {
        if(residentGeometryNodePipeline_!=VK_NULL_HANDLE) return;
        if(!assets) throw std::runtime_error("resident geometry needs assets");
        if(properties_.limits.maxPerStageDescriptorStorageBuffers<12u ||
           properties_.limits.maxDescriptorSetStorageBuffers<12u)
            throw std::runtime_error("resident geometry needs twelve storage bindings");
        try {
            residentGeometryNodeSetLayout_=makeSetLayout(12);
            residentGeometryEdgeSetLayout_=makeSetLayout(9);
            residentGeometryScanSetLayout_=makeSetLayout(3);
            residentGeometryNodeLayout_=makePipelineLayout(residentGeometryNodeSetLayout_,sizeof(ResidentGeometryNodePush));
            residentGeometryEdgeLayout_=makePipelineLayout(residentGeometryEdgeSetLayout_,sizeof(ResidentGeometryEdgePush));
            residentGeometryScanLayout_=makePipelineLayout(residentGeometryScanSetLayout_,sizeof(ResidentGeometryScanPush));
            residentGeometryNodeModule_=makeModule(loadAsset(assets,"shaders/dagr_resident_geometry_nodes.comp.spv"));
            residentGeometryEdgeModule_=makeModule(loadAsset(assets,"shaders/dagr_resident_geometry_edges.comp.spv"));
            residentGeometryScanModule_=makeModule(loadAsset(assets,"shaders/dagr_resident_geometry_scan.comp.spv"));
            residentGeometryNodePipeline_=makePipeline(residentGeometryNodeModule_,residentGeometryNodeLayout_);
            residentGeometryEdgePipeline_=makePipeline(residentGeometryEdgeModule_,residentGeometryEdgeLayout_);
            residentGeometryScanPipeline_=makePipeline(residentGeometryScanModule_,residentGeometryScanLayout_);
            residentGeometryInputMeta_=createBuffer(4*sizeof(uint32_t));
        } catch(...) { destroyResidentGeometry(); throw; }
    }

    void writeResidentGeometrySet(VkDescriptorSet set,
                                  std::initializer_list<const MappedBuffer*> buffers) {
        std::vector<VkDescriptorBufferInfo> infos;
        std::vector<VkWriteDescriptorSet> writes;
        infos.reserve(buffers.size()); writes.reserve(buffers.size());
        uint32_t binding=0;
        for(const MappedBuffer* buffer:buffers) {
            if(!buffer || buffer->buffer==VK_NULL_HANDLE)
                throw std::runtime_error("resident geometry missing descriptor buffer");
            writeOne(set,binding++,*buffer,infos,writes);
        }
        for(size_t i=0;i<writes.size();++i) writes[i].pBufferInfo=&infos[i];
        updateDescriptors(static_cast<uint32_t>(writes.size()),writes.data());
    }

    void allocateResidentGeometryLevel(ResidentGeometryLevel& level,uint32_t inputCapacity,
            uint32_t clusterCapacity,uint32_t voxelCapacity,uint32_t maxEdges) {
        if(level.descriptorPool!=VK_NULL_HANDLE && level.inputCapacity==inputCapacity &&
           level.clusterCapacity==clusterCapacity && level.voxelCapacity==voxelCapacity &&
           level.maxEdges==maxEdges) return;
        destroyResidentGeometryLevel(level);
        level.inputCapacity=inputCapacity; level.clusterCapacity=clusterCapacity;
        level.voxelCapacity=voxelCapacity; level.maxEdges=maxEdges;
        level.wordsPerRow=(clusterCapacity+31u)/32u;
        try {
            auto words=[&](uint64_t count){return createBuffer(checkedBytes({sizeof(uint32_t),count}));};
            level.raw=words(inputCapacity); level.inv=words(inputCapacity); level.members=words(inputCapacity);
            level.occupancy=words(voxelCapacity); level.voxelNew=words(voxelCapacity);
            level.counts=words(clusterCapacity); level.bases=words(clusterCapacity); level.fill=words(clusterCapacity);
            level.positions=words(uint64_t(clusterCapacity)*3);
            level.bitmap=words(uint64_t(clusterCapacity)*level.wordsPerRow);
            level.rowCounts=words(clusterCapacity); level.rowBases=words(clusterCapacity);
            level.edges=words(uint64_t(maxEdges)*2); level.meta=words(4);
            VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,30u};
            VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pool.maxSets=5; pool.poolSizeCount=1; pool.pPoolSizes=&poolSize;
            requireVk(vkCreateDescriptorPool(device_,&pool,nullptr,&level.descriptorPool),"resident geometry descriptor pool");
            std::array<VkDescriptorSetLayout,5> layouts{residentGeometryNodeSetLayout_,
                residentGeometryEdgeSetLayout_,residentGeometryScanSetLayout_,
                residentGeometryScanSetLayout_,residentGeometryScanSetLayout_};
            std::array<VkDescriptorSet,5> sets{};
            VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate.descriptorPool=level.descriptorPool; allocate.descriptorSetCount=5;
            allocate.pSetLayouts=layouts.data();
            requireVk(vkAllocateDescriptorSets(device_,&allocate,sets.data()),"resident geometry descriptor sets");
            level.nodeSet=sets[0];level.edgeSet=sets[1];
            std::copy_n(sets.data()+2,3,level.scanSets.data());
        } catch(...) { destroyResidentGeometryLevel(level); throw; }
    }

    // Call AFTER preparing block1 graph buffers and BEFORE beginRecording().
    // inputEdges is the original incoming layout [2,inputEdgeStride]; every node
    // retains inputMaxNeighbors slots. Four configs are the existing 24 ints and
    // 28 floats from runSpatialNetwork, without recomputing float constants.
    void prepareResidentGeometry(AAssetManager* assets,uint32_t inputNodes,
            const int32_t* poolInts,const float* poolFloats,
            const MappedBuffer& inputPositions,const MappedBuffer& inputEdges,
            uint32_t inputEdgeStride,uint32_t inputMaxNeighbors) {
        residentGeometryPrepared_=false; residentGeometryReady_=false;
        for(auto& level:residentGeometry_) level.nodes=level.edgeCount=level.inputNodes=0;
        if(!poolInts || !poolFloats || !inputNodes || !inputMaxNeighbors ||
           inputPositions.size<checkedBytes({inputNodes,3u,sizeof(float)}) ||
           inputEdges.size<checkedBytes({inputEdgeStride,2u,sizeof(uint32_t)}) ||
           uint64_t(inputNodes)*inputMaxNeighbors>inputEdgeStride)
            throw std::runtime_error("invalid resident geometry root shape");
        for(uint32_t k=0;k<4;++k) {
            for(uint32_t j=0;j<4;++j) if(poolInts[k*6+j]<0)
                throw std::runtime_error("resident geometry negative voxel stride");
            if(poolInts[k*6+4]<=0 || poolInts[k*6+5]!=(k==3?1:0))
                throw std::runtime_error("resident geometry invalid voxel capacity/aggregation");
            for(uint32_t j=0;j<7;++j) if(!(poolFloats[k*7+j]>0.f) || !std::isfinite(poolFloats[k*7+j]))
                throw std::runtime_error("resident geometry invalid voxel scale");
        }
        initializeResidentGeometry(assets);
        residentGeometryInputNodes_=inputNodes;
        uint32_t initialMeta[4]{inputNodes,inputNodes,0,0};
        std::memcpy(residentGeometryInputMeta_.mapped,initialMeta,sizeof(initialMeta));
        flush(residentGeometryInputMeta_);
        // Retain a previously larger root bound to avoid allocation on shrinking
        // windows. Actual input length always comes from the root metadata.
        uint32_t inputBound=std::max(inputNodes,residentGeometry_[0].inputCapacity);
        uint64_t edgeBound=uint64_t(inputBound)*inputMaxNeighbors;
        for(uint32_t k=0;k<4;++k) {
            const uint32_t voxels=uint32_t(poolInts[k*6+4]);
            const uint32_t clusters=std::min(inputBound,voxels);
            const uint64_t pairs=uint64_t(clusters)*(clusters-1u);
            const uint32_t edges=residentGeometryCheckedU32(std::max<uint64_t>(1,std::min(edgeBound,pairs)),
                "resident geometry edge bound overflows uint32");
            auto& level=residentGeometry_[k];
            allocateResidentGeometryLevel(level,inputBound,clusters,voxels,edges);
            const MappedBuffer& upstreamMeta=k?residentGeometry_[k-1].meta:residentGeometryInputMeta_;
            const MappedBuffer& upstreamPos=k?residentGeometry_[k-1].positions:inputPositions;
            const MappedBuffer& upstreamEdges=k?residentGeometry_[k-1].edges:inputEdges;
            writeResidentGeometrySet(level.nodeSet,{&upstreamPos,&upstreamMeta,&level.raw,&level.occupancy,
                &level.voxelNew,&level.inv,&level.counts,&level.bases,&level.fill,&level.members,&level.positions,&level.meta});
            writeResidentGeometrySet(level.edgeSet,{&level.inv,&upstreamEdges,&upstreamMeta,&level.positions,
                &level.bitmap,&level.rowCounts,&level.rowBases,&level.edges,&level.meta});
            writeResidentGeometrySet(level.scanSets[0],{&level.occupancy,&level.voxelNew,&level.meta});
            writeResidentGeometrySet(level.scanSets[1],{&level.counts,&level.bases,&level.meta});
            writeResidentGeometrySet(level.scanSets[2],{&level.rowCounts,&level.rowBases,&level.meta});
            const float* f=poolFloats+k*7; const int32_t* p=poolInts+k*6;
            level.nodePush={0,inputBound,clusters,voxels,
                residentGeometryFloatBits(f[0]),residentGeometryFloatBits(f[1]),
                residentGeometryFloatBits(f[2]),residentGeometryFloatBits(f[3]),
                uint32_t(p[0]),uint32_t(p[1]),uint32_t(p[2]),uint32_t(p[3]),
                residentGeometryFloatBits(f[4]),residentGeometryFloatBits(f[5]),0};
            const uint32_t upstreamEdgeCapacity=k?residentGeometry_[k-1].maxEdges:inputEdgeStride;
            level.edgePush={0,k?1u:0u,inputBound,upstreamEdgeCapacity,upstreamEdgeCapacity,
                k?0u:inputMaxNeighbors,clusters,level.wordsPerRow,edges,0};
            level.recordNodeBound=k?inputBound:inputNodes;
            level.recordEdgeBound=k?upstreamEdgeCapacity:residentGeometryCheckedU32(uint64_t(inputNodes)*inputMaxNeighbors,
                "resident root edge count overflows uint32");
            inputBound=clusters; edgeBound=edges;
        }
        residentGeometryPrepared_=true;
    }

    // Caller has begun commandBuffer_ and recorded block1 GRAPH only. Existing
    // recordDispatch provides the compute-write dependency into pool1.
    void recordResidentGeometry() {
        if(!residentGeometryPrepared_) throw std::runtime_error("resident geometry is not prepared");
        residentGeometryReady_=false;
        for(auto& level:residentGeometry_) level.nodes=level.edgeCount=level.inputNodes=0;
        for(auto& level:residentGeometry_) {
            recordZeroFill(level.occupancy,level.voxelCapacity);
            recordZeroFill(level.counts,level.clusterCapacity);
            recordZeroFill(level.fill,level.clusterCapacity);
            recordZeroFill(level.bitmap,uint64_t(level.clusterCapacity)*level.wordsPerRow);
            recordZeroFill(level.rowCounts,level.clusterCapacity);
            recordZeroFill(level.meta,4);
            recordTransferBarrier();
            auto nodes=[&](uint32_t mode) {
                auto push=level.nodePush;push.mode=mode;
                const Grid2D grid=mode==3?grid2d(level.clusterCapacity,1u):grid2d(level.recordNodeBound,64u);
                push.groupsPerRow=grid.perRow;
                recordDispatch(residentGeometryNodePipeline_,residentGeometryNodeLayout_,level.nodeSet,
                    &push,sizeof(push),grid.x,grid.y);
            };
            auto scan=[&](uint32_t index,uint32_t count) {
                const ResidentGeometryScanPush push{count,index};
                recordDispatch(residentGeometryScanPipeline_,residentGeometryScanLayout_,level.scanSets[index],
                    &push,sizeof(push),1,1);
            };
            auto edges=[&](uint32_t mode) {
                auto push=level.edgePush;push.mode=mode;
                const Grid2D grid=grid2d(mode==0?level.recordEdgeBound:level.clusterCapacity,64u);
                push.groupsPerRow=grid.perRow;
                recordDispatch(residentGeometryEdgePipeline_,residentGeometryEdgeLayout_,level.edgeSet,
                    &push,sizeof(push),grid.x,grid.y);
            };
            nodes(0);scan(0,level.voxelCapacity);nodes(1);scan(1,level.clusterCapacity);
            nodes(2);nodes(3);edges(0);edges(1);scan(2,level.clusterCapacity);edges(2);
        }
    }

    // Exactly one readback boundary, after A's completed fence. No activation
    // tensors are copied. Leave every level invalid when any stage fails.
    void readResidentGeometry() {
        if(!residentGeometryPrepared_) throw std::runtime_error("resident geometry read before prepare");
        residentGeometryReady_=false;
        for(auto& level:residentGeometry_) level.nodes=level.edgeCount=level.inputNodes=0;
        std::array<std::array<uint32_t,4>,4> summaries{};
        uint32_t expectedInput=residentGeometryInputNodes_;
        for(uint32_t k=0;k<4;++k) {
            auto& level=residentGeometry_[k];
            level.nodes=level.edgeCount=level.inputNodes=0;
            invalidate(level.meta);std::memcpy(summaries[k].data(),level.meta.mapped,4*sizeof(uint32_t));
            const auto& m=summaries[k];
            if(m[3] || m[0]==0 || m[0]>level.clusterCapacity || m[1]!=expectedInput || m[2]>level.maxEdges)
                throw std::runtime_error("resident geometry invalid pool "+std::to_string(k+1)+
                    " meta="+std::to_string(m[0])+","+std::to_string(m[1])+","+std::to_string(m[2])+","+std::to_string(m[3]));
            expectedInput=m[0];
        }
        // Complete all invalidations before exposing any CPU-owned graph.
        for(auto& level:residentGeometry_) {invalidate(level.positions);invalidate(level.edges);invalidate(level.counts);}
        expectedInput=residentGeometryInputNodes_;
        for(uint32_t k=0;k<4;++k) {
            auto& level=residentGeometry_[k]; const auto& m=summaries[k];
            level.hostPositions.resize(size_t(m[0])*3);level.hostCounts.resize(m[0]);
            level.hostEdges.resize(size_t(m[2])*2);
            std::memcpy(level.hostPositions.data(),level.positions.mapped,size_t(m[0])*3*sizeof(float));
            std::memcpy(level.hostCounts.data(),level.counts.mapped,size_t(m[0])*sizeof(uint32_t));
            if(m[2]) {
                const auto* packed=static_cast<const int32_t*>(level.edges.mapped);
                std::memcpy(level.hostEdges.data(),packed,size_t(m[2])*sizeof(int32_t));
                std::memcpy(level.hostEdges.data()+m[2],packed+level.maxEdges,size_t(m[2])*sizeof(int32_t));
            }
            if(!dagrAllFiniteVectorized(level.hostPositions.data(),level.hostPositions.size()))
                throw std::runtime_error("resident geometry nonfinite pooled position");
            uint64_t total=0;
            for(uint32_t count:level.hostCounts) {if(!count)throw std::runtime_error("resident geometry empty cluster");total+=count;}
            if(total!=expectedInput)throw std::runtime_error("resident geometry counts do not cover input");
            int32_t previousSrc=-1,previousDst=-1;
            for(uint32_t e=0;e<m[2];++e) {
                const int32_t src=level.hostEdges[e],dst=level.hostEdges[m[2]+e];
                if(src<0 || dst<0 || uint32_t(src)>=m[0] || uint32_t(dst)>=m[0] || src==dst ||
                   src<previousSrc || (src==previousSrc && dst<=previousDst))
                    throw std::runtime_error("resident geometry invalid/noncanonical edge");
                previousSrc=src;previousDst=dst;
            }
            expectedInput=m[0];
        }
        expectedInput=residentGeometryInputNodes_;
        for(uint32_t k=0;k<4;++k) {
            auto& level=residentGeometry_[k];level.nodes=summaries[k][0];level.edgeCount=summaries[k][2];
            level.inputNodes=expectedInput;expectedInput=level.nodes;
        }
        residentGeometryReady_=true;
    }
