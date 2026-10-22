    // Complete phase-1 path. Every call rebuilds geometry and features; no old
    // incremental proof is consumed or published by this execution mode.
    AAssetManager* residentAssets_ = nullptr; // JNI retains the Java owner.
    std::array<std::vector<float>,4> residentRgbSamples_;
    std::array<std::vector<float>,4> residentRgbScratch_;

    void runResidentNetwork(int32_t blockSlot, const int32_t* tailSlots,
            const int32_t* integers, const float* packed, const float* positions,
            uint32_t n, const std::array<const float*,4>& features,
            const int32_t* poolInts, const float* poolFloats, const float* biases,
            const std::array<float*,6>& dense, int64_t* owned, int64_t* ledger) {
        const auto start=std::chrono::steady_clock::now();
        const auto cpuStart=threadCpuNanosForPoolProfile();
        std::fill_n(owned,29,0);std::fill_n(ledger,16,0);ledger[0]=1;
        if(!n)throw std::invalid_argument("resident empty input belongs to caller");
        if(!residentAssets_)throw std::runtime_error("resident assets unavailable");
        invalidateNativeTailState();residentBlockFiniteWitness_=false;residentBlockNodes_=0;
        setOwnedGraphQueue(false);
        selectSlot(blockSlot);
        if(!configured_ || !blockReady_ || layerOnline_ || !weightsUploaded_ || !lutUploaded_ ||
           !residentDescriptors_ || nodePos_.deviceLocal || nodeIn_.deviceLocal || edges_.deviceLocal ||
           !nodePos_.mapped || !nodeIn_.mapped || !edges_.mapped || !counts_.mapped ||
           !eventQueue_.mapped || !queueCounts_.mapped || !indices_.mapped || !timestamps_.mapped || !posInt_.mapped ||
           inChannels_!=19 || blockOutChannels_!=16 || width_!=320 || height_!=215 ||
           maxNeighbors_!=16 || queueDepth_!=128 || lutRadius_!=4)
            throw std::runtime_error("resident requires configured exact block1 slots");
        if(!dagrAllFiniteVectorized(packed,size_t(n)*19) ||
           !dagrAllFiniteVectorized(positions,size_t(n)*3))
            throw std::invalid_argument("resident nonfinite input");
        configureResidentFeatures(residentAssets_);
        prepareGraphInputs(integers,n,4,"resident geometry",0);
        std::memcpy(nodePos_.mapped,positions,size_t(n)*3*sizeof(float));flush(nodePos_);
        prepareResidentGeometry(residentAssets_,n,poolInts,poolFloats,nodePos_,edges_,edgeStride_,maxNeighbors_);
        const auto beforeA=std::chrono::steady_clock::now();
        ledger[4]=threadCpuNanosForPoolProfile()-cpuStart;
        beginRecording();
        const GraphPush graphPush{n,queueDepth_,height_,width_,4u,10000u,maxNeighbors_,0u,edgeStride_,0u};
        recordDispatch(graphFixedSpiral4_?graphSpiral4Pipeline_:graphPipeline_,graphPipelineLayout_,graphSet_,
                       &graphPush,sizeof(graphPush),1u+(n-1u)/64u,1u);
        recordResidentGeometry();
        ledger[2]=endRecordingAndSubmit();++ledger[1];
        ledger[5]=elapsedNanos(beforeA,std::chrono::steady_clock::now());
        const auto bridgeCpu=threadCpuNanosForPoolProfile();
        graphBuilt_=true;graphNodeCount_=n;prefixCachedNodes_=0;
        readResidentGeometry();
        // Pool RGB is sampled at its INPUT positions, never at pooled centroids.
        const int heights[4]={54,27,14,7},widths[4]={80,40,20,10};
        std::array<const float*,4> sampled{};
        for(size_t j=0;j<4;++j) {
            const auto& geom=residentGeometry_[j];
            const float* pos=j?residentGeometry_[j-1].hostPositions.data():positions;
            const uint32_t count=j?residentGeometry_[j-1].nodes:n;
            if(geom.inputNodes!=count)throw std::runtime_error("resident geometry chain mismatch");
            auto& sample=residentRgbSamples_[j];sample.resize(size_t(count)*64);
            dagr_resident::sampleRgbCpuReference({heights[j],widths[j],215,320},features[j],pos,count,
                                               sample.data(),residentRgbScratch_[j]);
            sampled[j]=sample.data();
            owned[6+j]=geom.nodes;owned[10+j]=geom.edgeCount;
            ledger[11]+=int64_t(geom.hostPositions.size()*sizeof(float)+
                               geom.hostEdges.size()*sizeof(int32_t)+geom.hostCounts.size()*sizeof(uint32_t));
        }
        // Geometry readback also includes metadata; actual ABI is 4 uints/level.
        ledger[11]+=4*4*sizeof(uint32_t);
        ledger[6]=threadCpuNanosForPoolProfile()-bridgeCpu;
        std::array<int32_t,17> slots{};slots[0]=blockSlot;std::copy_n(tailSlots,16,slots.data()+1);
        int64_t b[9]{};
        runResidentFeatures(slots.data(),packed,positions,n,sampled,biases,dense,b);
        ++ledger[1];ledger[3]=b[0];ledger[6]+=b[6];ledger[7]=b[2];ledger[8]=b[7];
        ledger[12]=b[4];ledger[13]=b[5];
        ledger[9]=elapsedNanos(start,std::chrono::steady_clock::now());
        ledger[10]=threadCpuNanosForPoolProfile()-cpuStart;
        owned[0]=ledger[2]+ledger[3];owned[1]=n;owned[20]=2;
        owned[27]=ledger[10];
        invalidateNativeTailState();residentBlockFiniteWitness_=false;residentBlockNodes_=0;
    }
