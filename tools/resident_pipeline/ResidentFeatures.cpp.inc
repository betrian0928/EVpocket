// Included inside DagrEngine, after ResidentGeometry.cpp.inc. All buffer members
// below are engine-owned; captured stage buffers/sets are borrowed VALUE copies.
// No slot switch, descriptor update, host feature read, or extra submit occurs
// between beginRecording() and endRecordingAndSubmit() in pass B.

struct ResidentFeaturePoolPush {
    uint32_t clusters,inputNodes,eventChannels,imageChannels,outputStride,groupsPerRow,mean,errorBit;
};
struct ResidentFeatureValidatePush { uint32_t elements,errorBit,groupsPerRow; };
struct ResidentFeatureStage {
    MappedBuffer input{},output{};
    VkDescriptorSet spline=VK_NULL_HANDLE,bn=VK_NULL_HANDLE,second=VK_NULL_HANDLE;
    VkDescriptorSet epilogue=VK_NULL_HANDLE,fused1=VK_NULL_HANDLE,fused2=VK_NULL_HANDLE;
    SplinePush conv1{},conv2{};
    BnReluPush bnPush{};
    BlockEpiloguePackedPush epiloguePush{};
    SplineLutFusedPush lut1{},lut2{};
    Grid2D convGrid{},bnGrid{},epilogueGrid{},lutGrid{};
    uint32_t kind=0,nodes=0,channels=0,epsBits=0;
};
MappedBuffer residentFeatureError_{};
std::array<MappedBuffer,4> residentFeatureImages_{};
VkShaderModule residentFeaturePoolModule_=VK_NULL_HANDLE,residentFeatureValidateModule_=VK_NULL_HANDLE;
VkDescriptorSetLayout residentFeaturePoolSetLayout_=VK_NULL_HANDLE,residentFeatureValidateSetLayout_=VK_NULL_HANDLE;
VkPipelineLayout residentFeaturePoolLayout_=VK_NULL_HANDLE,residentFeatureValidateLayout_=VK_NULL_HANDLE;
VkPipeline residentFeaturePoolPipeline_=VK_NULL_HANDLE,residentFeatureValidatePipeline_=VK_NULL_HANDLE;
VkDescriptorPool residentFeatureDescriptorPool_=VK_NULL_HANDLE;
std::array<VkDescriptorSet,4> residentFeaturePoolSets_{};
std::array<VkDescriptorSet,21> residentFeatureValidateSets_{};

static int64_t residentFeatureCpuNow() {
    timespec value{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&value)!=0)
        throw std::runtime_error("resident feature thread CPU clock unavailable");
    return int64_t(value.tv_sec)*1000000000LL+value.tv_nsec;
}
static uint32_t residentFeatureFloatBits(float value) {
    uint32_t result;std::memcpy(&result,&value,sizeof(result));return result;
}

void releaseResidentFeatures() noexcept {
    if(residentFeatureDescriptorPool_!=VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device_,residentFeatureDescriptorPool_,nullptr);
    residentFeatureDescriptorPool_=VK_NULL_HANDLE;
    residentFeaturePoolSets_.fill(VK_NULL_HANDLE);residentFeatureValidateSets_.fill(VK_NULL_HANDLE);
    if(residentFeaturePoolPipeline_!=VK_NULL_HANDLE)vkDestroyPipeline(device_,residentFeaturePoolPipeline_,nullptr);
    if(residentFeatureValidatePipeline_!=VK_NULL_HANDLE)vkDestroyPipeline(device_,residentFeatureValidatePipeline_,nullptr);
    residentFeaturePoolPipeline_=residentFeatureValidatePipeline_=VK_NULL_HANDLE;
    if(residentFeaturePoolLayout_!=VK_NULL_HANDLE)vkDestroyPipelineLayout(device_,residentFeaturePoolLayout_,nullptr);
    if(residentFeatureValidateLayout_!=VK_NULL_HANDLE)vkDestroyPipelineLayout(device_,residentFeatureValidateLayout_,nullptr);
    residentFeaturePoolLayout_=residentFeatureValidateLayout_=VK_NULL_HANDLE;
    if(residentFeaturePoolSetLayout_!=VK_NULL_HANDLE)vkDestroyDescriptorSetLayout(device_,residentFeaturePoolSetLayout_,nullptr);
    if(residentFeatureValidateSetLayout_!=VK_NULL_HANDLE)vkDestroyDescriptorSetLayout(device_,residentFeatureValidateSetLayout_,nullptr);
    residentFeaturePoolSetLayout_=residentFeatureValidateSetLayout_=VK_NULL_HANDLE;
    if(residentFeaturePoolModule_!=VK_NULL_HANDLE)vkDestroyShaderModule(device_,residentFeaturePoolModule_,nullptr);
    if(residentFeatureValidateModule_!=VK_NULL_HANDLE)vkDestroyShaderModule(device_,residentFeatureValidateModule_,nullptr);
    residentFeaturePoolModule_=residentFeatureValidateModule_=VK_NULL_HANDLE;
    destroyBuffer(residentFeatureError_);
    for(auto& buffer:residentFeatureImages_)destroyBuffer(buffer);
}

void configureResidentFeatures(AAssetManager* assets) {
    if(residentFeaturePoolPipeline_!=VK_NULL_HANDLE && residentFeatureValidatePipeline_!=VK_NULL_HANDLE &&
       residentFeatureDescriptorPool_!=VK_NULL_HANDLE)return;
    if(!assets)throw std::runtime_error("resident feature assets unavailable");
    releaseResidentFeatures();
    try {
        residentFeaturePoolModule_=makeModule(loadAsset(assets,"shaders/dagr_resident_features_pool.comp.spv"));
        residentFeatureValidateModule_=makeModule(loadAsset(assets,"shaders/dagr_resident_features_validate.comp.spv"));
        residentFeaturePoolSetLayout_=makeSetLayout(8);
        residentFeatureValidateSetLayout_=makeSetLayout(2);
        residentFeaturePoolLayout_=makePipelineLayout(residentFeaturePoolSetLayout_,sizeof(ResidentFeaturePoolPush));
        residentFeatureValidateLayout_=makePipelineLayout(residentFeatureValidateSetLayout_,sizeof(ResidentFeatureValidatePush));
        residentFeaturePoolPipeline_=makePipeline(residentFeaturePoolModule_,residentFeaturePoolLayout_);
        residentFeatureValidatePipeline_=makePipeline(residentFeatureValidateModule_,residentFeatureValidateLayout_);
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4u*8u+21u*2u};
        VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        info.maxSets=25;info.poolSizeCount=1;info.pPoolSizes=&size;
        requireVk(vkCreateDescriptorPool(device_,&info,nullptr,&residentFeatureDescriptorPool_),"resident feature descriptor pool");
        std::array<VkDescriptorSetLayout,25> layouts{};
        for(size_t i=0;i<layouts.size();++i)layouts[i]=i<4?residentFeaturePoolSetLayout_:residentFeatureValidateSetLayout_;
        std::array<VkDescriptorSet,25> sets{};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool=residentFeatureDescriptorPool_;allocate.descriptorSetCount=uint32_t(layouts.size());
        allocate.pSetLayouts=layouts.data();
        requireVk(vkAllocateDescriptorSets(device_,&allocate,sets.data()),"resident feature descriptor allocation");
        std::copy_n(sets.begin(),4,residentFeaturePoolSets_.begin());
        std::copy_n(sets.begin()+4,21,residentFeatureValidateSets_.begin());
        residentFeatureError_=createBuffer(sizeof(uint32_t));
    } catch(...) {releaseResidentFeatures();throw;}
}

void residentFeatureBind(VkDescriptorSet set,std::initializer_list<MappedBuffer> buffers) {
    std::vector<VkDescriptorBufferInfo> infos;std::vector<VkWriteDescriptorSet> writes;
    infos.reserve(buffers.size());writes.reserve(buffers.size());
    uint32_t binding=0;
    for(const auto& buffer:buffers) {
        if(buffer.buffer==VK_NULL_HANDLE || !buffer.size)
            throw std::runtime_error("resident feature binding has no buffer");
        writeOne(set,binding++,buffer,infos,writes);
    }
    for(size_t i=0;i<writes.size();++i)writes[i].pBufferInfo=&infos[i];
    updateDescriptors(uint32_t(writes.size()),writes.data());
}

// kind: 0 original fused/static block1; 1 complete online residual;
//       2 online head ConvBlock; 3 online head prediction convolution.
ResidentFeatureStage prepareResidentFeatureStage(int32_t slot,uint32_t kind,uint32_t nodes,
        uint32_t inputChannels,uint32_t outputChannels,const float* pos,
        const int32_t* edgeIndex,uint32_t edgeCount,float maxValue) {
    if(slot<0 || (slot!=currentSlot_ && slots_.find(slot)==slots_.end()))
        throw NativeTailCapacity("resident feature slot is not configured");
    selectSlot(slot);
    if(!configured_ || !weightsUploaded_ || nodes>maxNodes_ || inChannels_!=inputChannels ||
       outChannels_!=outputChannels || kernelSize_!=5)
        throw NativeTailCapacity("resident feature slot shape/weights need configuration");
    const auto inputBytes=checkedBytes({nodes,inputChannels,sizeof(float)});
    const auto positionBytes=checkedBytes({nodes,3u,sizeof(float)});
    if(nodeIn_.deviceLocal || !nodeIn_.mapped || !nodePos_.mapped ||
       nodeIn_.size<inputBytes || nodePos_.size<positionBytes)
        throw NativeTailCapacity("resident feature slot input capacity");
    if(kind!=3 && (!blockReady_ || midChannels_!=outputChannels || blockOutChannels_!=outputChannels ||
                   (kind==0?layerOnline_:!layerOnline_)))
        throw NativeTailCapacity("resident feature block parameters unavailable");
    if(kind==0 && (!lutUploaded_ || !block1StaticChannels_ ||
                  splineLutFusedStaticConv1Pipeline_==VK_NULL_HANDLE ||
                  splineLutFusedStaticConv2Pipeline_==VK_NULL_HANDLE ||
                  (block1Conv1Lanes_!=0u && block1Conv1Lanes_!=128u) ||
                  (block1Conv2Lanes_!=0u && block1Conv2Lanes_!=128u)))
        throw std::runtime_error("resident features require the original static128 block1");
    if(kind!=0)uploadGraph(edgeIndex,edgeCount,nodes);
    // Pass A owns block1's existing CSR. Never upload/rebuild that graph here.
    // The continuous path will overwrite activation buffers without running the
    // ordinary cache commit hooks. Do not leave an old reuse proof behind.
    prefixCachedNodes_=0;onlineRowState_=OnlineRowState{};
    poolImage_.prefixNodes=0;poolMaxNodes_=0;
    std::memcpy(nodePos_.mapped,pos,size_t(positionBytes));flush(nodePos_);
    ResidentFeatureStage stage{};
    stage.kind=kind;stage.nodes=nodes;stage.channels=outputChannels;
    stage.input=nodeIn_;stage.output=kind==2?nodeA_:nodeOut_;
    if(!stage.output.mapped || stage.output.size<checkedBytes({nodes,outputChannels,sizeof(float)}))
        throw NativeTailCapacity("resident feature slot output capacity");
    stage.spline=splineSet_;stage.bn=bnReluSet_;stage.second=splineOnlineSet2_;
    stage.epilogue=blockEpilogueSet_;stage.fused1=splineFusedSet1_;stage.fused2=splineFusedSet2_;
    stage.epsBits=residentFeatureFloatBits(bnEps_);
    stage.convGrid=splineGrid(nodes);stage.bnGrid=grid2d(nodes*outputChannels,64);
    stage.conv1={nodes,inputChannels,outputChannels,kernelSize_,maxNeighbors_,edgeStride_,residentFeatureFloatBits(maxValue)};
    stage.conv2={nodes,outputChannels,outputChannels,kernelSize_,maxNeighbors_,edgeStride_,residentFeatureFloatBits(maxValue)};
    stage.bnPush={nodes,outputChannels,stage.epsBits,stage.bnGrid.perRow};
    if(kind==1) {
        stage.epilogueGrid=packedGrid(nodes,outputChannels,128);
        stage.epiloguePush={nodes,outputChannels,inputChannels,stage.epsBits,stage.epilogueGrid.perRow,128/outputChannels};
    }
    if(kind==0) {
        stage.lutGrid=packedGrid(nodes,16,128);
        stage.lut1={nodes,19,16,lutRadius_,maxNeighbors_,edgeStride_,
            residentFeatureFloatBits(float(width_)),residentFeatureFloatBits(float(height_)),
            stage.lutGrid.perRow,8,stage.epsBits,1,19,0};
        stage.lut2=stage.lut1;stage.lut2.inChannels=16;stage.lut2.tail=2;
    }
    return stage;
}

void recordResidentFeatureStage(const ResidentFeatureStage& stage) {
    const auto& g=stage.convGrid;
    if(stage.kind==0) {
        recordDispatch(splineLutFusedStaticConv1Pipeline_,splineLutFusedPipelineLayout_,stage.fused1,
            &stage.lut1,sizeof(stage.lut1),stage.lutGrid.x,stage.lutGrid.y);
        recordDispatch(splineLutFusedStaticConv2Pipeline_,splineLutFusedPipelineLayout_,stage.fused2,
            &stage.lut2,sizeof(stage.lut2),stage.lutGrid.x,stage.lutGrid.y);
        return;
    }
    recordDispatch(splinePipeline_,splinePipelineLayout_,stage.spline,
        &stage.conv1,sizeof(stage.conv1),g.x,g.y);
    if(stage.kind==3)return;
    recordDispatch(bnReluPipeline_,bnReluPipelineLayout_,stage.bn,
        &stage.bnPush,sizeof(stage.bnPush),stage.bnGrid.x,stage.bnGrid.y);
    if(stage.kind==2)return;
    if(stage.conv1.inChannels==82u) {
        // Original mode6: online conv1 + BN/ReLU, then fused conv2+skip.
        const OnlineFusedPush push{stage.conv2,stage.epsBits};
        recordDispatch(layer2Pipelines_[5],splineLutFusedPipelineLayout_,stage.fused2,
            &push,sizeof(push),g.x,g.y);
    } else {
        recordDispatch(splinePipeline_,splinePipelineLayout_,stage.second,
            &stage.conv2,sizeof(stage.conv2),g.x,g.y);
        recordDispatch(packedEpiloguePipeline(128),blockEpiloguePackedPipelineLayout_,stage.epilogue,
            &stage.epiloguePush,sizeof(stage.epiloguePush),stage.epilogueGrid.x,stage.epilogueGrid.y);
    }
}

void recordResidentFeatureCopy(const MappedBuffer& source,const MappedBuffer& destination,VkDeviceSize bytes) {
    if(!bytes || bytes>source.size || bytes>destination.size || source.buffer==destination.buffer)
        throw std::runtime_error("resident feature invalid copy");
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,1,&barrier,0,nullptr,0,nullptr);
    const VkBufferCopy region{0,0,bytes};
    vkCmdCopyBuffer(commandBuffer_,source.buffer,destination.buffer,1,&region);
    recordTransferBarrier();
}

// slotIds = block1, layer2..5, head1(stem,cls,reg,cls_pred,reg_pred,obj_pred), head2(same).
// sampledRgb64[p] contains the CPU reference's row-major 64 RGB samples at the
// INPUT positions of pool p+1. packedBlock1 contains polarity | RGB16 | X | Y.
// stats[0..8]: GPU ns, prepare wall, submit wall, readback wall, uploaded bytes,
// actual final read bytes (including error word), prepare CPU, readback CPU, total CPU.
void runResidentFeatures(const int32_t* slotIds,const float* packedBlock1,const float* inputPositions,
        uint32_t inputNodes,const std::array<const float*,4>& sampledRgb64,
        const float* biases,const std::array<float*,6>& dense,int64_t* stats) {
    const int64_t totalCpu=residentFeatureCpuNow();
    const auto started=std::chrono::steady_clock::now();
    if(!stats)throw std::runtime_error("resident feature stats unavailable");
    std::fill(stats,stats+9,0);
    if(!slotIds || !packedBlock1 || !inputPositions || !biases || !inputNodes ||
       residentFeatureDescriptorPool_==VK_NULL_HANDLE || !residentDescriptors_ ||
       layer2Mode_!=6u || deepPackedEpilogueLanes_!=128u || layer2Pipelines_[5]==VK_NULL_HANDLE)
        throw std::runtime_error("resident features need valid inputs, configured pipelines, and static/mode6/deep128");
    if(!residentGeometryReady_)
        throw std::runtime_error("resident features cannot consume an incomplete geometry pass");
    for(uint32_t i=0;i<17;++i)for(uint32_t j=0;j<i;++j)
        if(slotIds[i]==slotIds[j])throw std::runtime_error("resident feature slots must be distinct");
    for(float* output:dense)if(!output)throw std::runtime_error("resident feature dense output missing");
    if(!dagrAllFiniteVectorized(packedBlock1,size_t(inputNodes)*19) ||
       !dagrAllFiniteVectorized(inputPositions,size_t(inputNodes)*3) || !dagrAllFiniteVectorized(biases,14))
        throw std::runtime_error("resident feature nonfinite input");
    // An incomplete geometry pass is never a feature input. Validate all four
    // active shapes before uploading anything or recording pass B.
    uint32_t previous=inputNodes;
    for(uint32_t p=0;p<4;++p) {
        const auto& geometry=residentGeometry_[p];
        if(!geometry.nodes || geometry.inputNodes!=previous || geometry.nodes>geometry.clusterCapacity ||
           geometry.edgeCount>geometry.maxEdges || geometry.hostPositions.size()!=size_t(geometry.nodes)*3 ||
           geometry.hostEdges.size()!=size_t(geometry.edgeCount)*2 || geometry.hostCounts.size()!=geometry.nodes ||
           !geometry.members.buffer || !geometry.bases.buffer || !geometry.counts.buffer || !geometry.positions.buffer)
            throw NativeTailCapacity("resident features require a complete validated geometry tape");
        if(!sampledRgb64[p] || !dagrAllFiniteVectorized(sampledRgb64[p],size_t(previous)*64))
            throw std::runtime_error("resident feature invalid RGB samples");
        previous=geometry.nodes;
    }
    invalidateNativeTailState();
    std::array<ResidentFeatureStage,17> stages{};
    stages[0]=prepareResidentFeatureStage(slotIds[0],0,inputNodes,19,16,inputPositions,nullptr,0,.01f);
    std::memcpy(stages[0].input.mapped,packedBlock1,size_t(inputNodes)*19*sizeof(float));flush(stages[0].input);
    stats[4]+=int64_t(inputNodes)*22*sizeof(float);
    const float scale[4]={.0625f,.1f,.2f,.4f};
    for(uint32_t p=0;p<4;++p) {
        const auto& geometry=residentGeometry_[p];
        stages[p+1]=prepareResidentFeatureStage(slotIds[p+1],1,geometry.nodes,p==0?82:130,64,
            geometry.hostPositions.data(),geometry.hostEdges.data(),geometry.edgeCount,scale[p]);
        stats[4]+=int64_t(geometry.nodes)*3*sizeof(float);
        // uploadGraph writes both fixed-stride edge rows and active counts.
        stats[4]+=int64_t(geometry.nodes)*(2*stages[p+1].conv1.maxNeighbors+1)*sizeof(uint32_t);
        const VkDeviceSize imageBytes=checkedBytes({geometry.inputNodes,64u,sizeof(float)});
        auto& image=residentFeatureImages_[p];
        if(image.size<imageBytes) {
            MappedBuffer replacement=createBuffer(imageBytes);destroyBuffer(image);image=replacement;
        }
        std::memcpy(image.mapped,sampledRgb64[p],size_t(imageBytes));flush(image);stats[4]+=imageBytes;
    }
    constexpr uint32_t headWidths[6]={64,64,64,2,4,1};
    for(uint32_t h=0;h<2;++h) {
        const auto& geometry=residentGeometry_[h+2];
        for(uint32_t k=0;k<6;++k) {
            const uint32_t index=5+h*6+k;
            stages[index]=prepareResidentFeatureStage(slotIds[index],k<3?2:3,geometry.nodes,64,headWidths[k],
                geometry.hostPositions.data(),geometry.hostEdges.data(),geometry.edgeCount,scale[h+2]);
            stats[4]+=int64_t(geometry.nodes)*3*sizeof(float);
            stats[4]+=int64_t(geometry.nodes)*(2*stages[index].conv1.maxNeighbors+1)*sizeof(uint32_t);
        }
    }
    // All descriptor updates are completed before command recording. Each set is
    // unique: no later slot selection can redirect a recorded stage's bindings.
    for(uint32_t i=0;i<17;++i)
        residentFeatureBind(residentFeatureValidateSets_[i],{stages[i].output,residentFeatureError_});
    std::array<ResidentFeaturePoolPush,4> poolPush{};
    std::array<Grid2D,4> poolGrid{};
    for(uint32_t p=0;p<4;++p) {
        const auto& geometry=residentGeometry_[p];
        residentFeatureBind(residentFeaturePoolSets_[p],{stages[p].output,residentFeatureImages_[p],
            geometry.members,geometry.bases,geometry.counts,geometry.positions,stages[p+1].input,residentFeatureError_});
        residentFeatureBind(residentFeatureValidateSets_[17+p],{stages[p+1].input,residentFeatureError_});
        poolGrid[p]=splineGrid(geometry.nodes);
        poolPush[p]={geometry.nodes,geometry.inputNodes,p==0?16u:64u,64,p==0?82u:130u,
                     poolGrid[p].perRow,p==3?1u:0u,1u<<(17+p)};
    }
    // Construct winners now; no malformed position can fail after pass B starts.
    std::array<std::vector<int32_t>,2> winners;
    for(uint32_t h=0;h<2;++h) {
        const int width=h==0?14:7,height=h==0?10:5;
        const float sx=1.f/float(width),sy=1.f/float(height);
        const auto& geometry=residentGeometry_[h+2];winners[h].assign(width*height,-1);
        for(uint32_t i=0;i<geometry.nodes;++i) {
            const float x=geometry.hostPositions[3*i]/sx,y=geometry.hostPositions[3*i+1]/sy;
            if(!(x>=0.f && x<float(width) && y>=0.f && y<float(height)))
                throw std::runtime_error("resident feature node outside dense grid");
            winners[h][int(y)*width+int(x)]=int32_t(i);
        }
    }
    stats[1]=elapsedNanos(started,std::chrono::steady_clock::now());
    stats[6]=residentFeatureCpuNow()-totalCpu;
    const auto dispatched=std::chrono::steady_clock::now();
    beginRecording();recordZeroFill(residentFeatureError_,1);recordTransferBarrier();
    auto validate=[&](uint32_t index,uint32_t elements) {
        const auto grid=grid2d(elements,64);
        const ResidentFeatureValidatePush push{elements,1u<<index,grid.perRow};
        recordDispatch(residentFeatureValidatePipeline_,residentFeatureValidateLayout_,residentFeatureValidateSets_[index],
            &push,sizeof(push),grid.x,grid.y);
    };
    recordResidentFeatureStage(stages[0]);validate(0,inputNodes*16);
    for(uint32_t p=0;p<4;++p) {
        recordDispatch(residentFeaturePoolPipeline_,residentFeaturePoolLayout_,residentFeaturePoolSets_[p],
            &poolPush[p],sizeof(poolPush[p]),poolGrid[p].x,poolGrid[p].y);
        validate(17+p,poolPush[p].clusters*poolPush[p].outputStride);
        recordResidentFeatureStage(stages[p+1]);validate(p+1,stages[p+1].nodes*64);
    }
    // Dedicated layer4 output remains intact while layer5 runs and feeds head1.
    for(uint32_t h=0;h<2;++h) {
        const uint32_t first=5+h*6;
        const VkDeviceSize bytes=checkedBytes({stages[first].nodes,64u,sizeof(float)});
        recordResidentFeatureCopy(stages[h+3].output,stages[first].input,bytes);
        for(uint32_t k=0;k<6;++k) {
            const uint32_t index=first+k;
            recordResidentFeatureStage(stages[index]);validate(index,stages[index].nodes*headWidths[k]);
            if(k==0) {
                recordResidentFeatureCopy(stages[index].output,stages[first+1].input,bytes);
                recordResidentFeatureCopy(stages[index].output,stages[first+2].input,bytes);
            } else if(k==1)recordResidentFeatureCopy(stages[index].output,stages[first+3].input,bytes);
            else if(k==2) {
                recordResidentFeatureCopy(stages[index].output,stages[first+4].input,bytes);
                recordResidentFeatureCopy(stages[index].output,stages[first+5].input,bytes);
            }
        }
    }
    stats[0]=endRecordingAndSubmit();
    stats[2]=elapsedNanos(dispatched,std::chrono::steady_clock::now());
    const auto readStarted=std::chrono::steady_clock::now();
    const int64_t readCpu=residentFeatureCpuNow();
    invalidate(residentFeatureError_);stats[5]=sizeof(uint32_t);
    const uint32_t error=*static_cast<const uint32_t*>(residentFeatureError_.mapped);
    if(error)throw std::runtime_error("resident feature nonfinite/invalid stage mask="+std::to_string(error));
    std::array<std::vector<float>,6> result;
    constexpr uint32_t channels[3]={2,4,1};
    for(uint32_t h=0;h<2;++h) {
        uint32_t biasOffset=h*7;
        for(uint32_t k=0;k<3;++k) {
            const auto& stage=stages[5+h*6+3+k];
            const size_t values=size_t(stage.nodes)*channels[k];
            invalidate(stage.output);
            std::vector<float> predictions(values);
            std::memcpy(predictions.data(),stage.output.mapped,values*sizeof(float));stats[5]+=values*sizeof(float);
            for(uint32_t i=0;i<stage.nodes;++i)for(uint32_t c=0;c<channels[k];++c)
                predictions[size_t(i)*channels[k]+c]+=biases[biasOffset+c];
            biasOffset+=channels[k];
            if(!dagrAllFiniteVectorized(predictions.data(),values))
                throw std::runtime_error("resident feature nonfinite head after bias");
            auto& output=result[h*3+k];output.assign(winners[h].size()*channels[k],0.f);
            for(size_t cell=0;cell<winners[h].size();++cell)if(winners[h][cell]>=0)
                for(uint32_t c=0;c<channels[k];++c)
                    output[size_t(c)*winners[h].size()+cell]=predictions[size_t(winners[h][cell])*channels[k]+c];
        }
    }
    // Atomic publication at this API boundary: all six complete heads passed.
    for(uint32_t i=0;i<6;++i)std::copy(result[i].begin(),result[i].end(),dense[i]);
    stats[3]=elapsedNanos(readStarted,std::chrono::steady_clock::now());
    stats[7]=residentFeatureCpuNow()-readCpu;
    stats[8]=residentFeatureCpuNow()-totalCpu;
    residentBlockFiniteWitness_=false;residentBlockNodes_=0;
    invalidateNativeTailState();
}
