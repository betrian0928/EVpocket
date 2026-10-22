extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_handyevent_DagrGraphNative_runResidentSpatialNetwork(JNIEnv* env,jobject,jlong handle,jint blockSlot,
    jintArray slotIds,jintArray poolInts,jfloatArray poolFloats,jfloatArray biases,
    jfloatArray c1,jfloatArray r1,jfloatArray o1,jfloatArray c2,jfloatArray r2,jfloatArray o2,jlongArray ledgerArray) {
    std::lock_guard<std::mutex> engineLock(g_mutex);
    std::lock_guard<std::mutex> stateLock(dagr_spatial::registryMutex());
    ++g_engineMutationEpoch;ownedBlockProof={};g_lastError.clear();
    try {
        if(!g_engine || blockSlot<0)throw std::invalid_argument("resident requires warmed slots");
        const auto cpuBegin=threadCpuNanosForPoolProfile();
        const auto wallBegin=std::chrono::steady_clock::now();
        auto& state=dagr_spatial::resolve(handle);
        const auto& input=state.prepare(false);
        if(!input.nodes)throw std::invalid_argument("resident empty input handled by caller");
        const std::array<const float*,4> features{state.feature(1),state.feature(2),state.feature(3),state.feature(4)};
        requireArrayLength(env,slotIds,16,"resident slots");requireArrayLength(env,poolInts,24,"resident pool ints");
        requireArrayLength(env,poolFloats,28,"resident pool scales");requireArrayLength(env,biases,14,"resident biases");
        if(!ledgerArray || env->GetArrayLength(ledgerArray)!=16)throw std::invalid_argument("resident ledger length");
        const std::array<jfloatArray,6> arrays{c1,r1,o1,c2,r2,o2};
        const uint32_t lengths[6]={280,560,140,70,140,35};
        for(size_t i=0;i<6;++i) {
            requireArrayLength(env,arrays[i],lengths[i],"resident dense output");
            for(size_t j=0;j<i;++j)if(env->IsSameObject(arrays[i],arrays[j]))throw std::invalid_argument("resident outputs alias");
            if(env->IsSameObject(arrays[i],biases)||env->IsSameObject(arrays[i],poolFloats))
                throw std::invalid_argument("resident output aliases input");
        }
        ScopedIntArray ids(env,slotIds),ints(env,poolInts);
        ScopedFloatArray scales(env,poolFloats),bias(env,biases);
        for(int i=0;i<16;++i) {
            if(ids.get()[i]<0 || ids.get()[i]==blockSlot)throw std::invalid_argument("resident invalid slot");
            for(int j=0;j<i;++j)if(ids.get()[i]==ids.get()[j])throw std::invalid_argument("resident duplicate slot");
        }
        for(int i=0;i<24;++i)if(ints.get()[i]<0)throw std::invalid_argument("resident negative pool configuration");
        for(int i=0;i<28;++i)if(!(scales.get()[i]>0.f)||!std::isfinite(scales.get()[i]))
            throw std::invalid_argument("resident invalid pool scale");
        if(!dagrAllFiniteVectorized(bias.get(),14))throw std::invalid_argument("resident nonfinite bias");
        std::array<std::vector<float>,6> values;std::array<float*,6> outputs{};
        for(size_t i=0;i<6;++i){values[i].resize(lengths[i]);outputs[i]=values[i].data();}
        int64_t stats[29]{},ledger[16]{};
        const auto callCpu=threadCpuNanosForPoolProfile();
        g_engine->runResidentNetwork(blockSlot,ids.get(),input.integers.data(),input.packed.data(),input.positions.data(),
            input.nodes,features,ints.get(),scales.get(),bias.get(),outputs,stats,ledger);
        ledger[4]+=callCpu-cpuBegin; // includes state.prepare and boundary validation.
        // Allocate the return object before publishing any caller-owned output.
        // A Java write failure is propagated immediately; no more JNI calls are
        // made with a pending exception and no cache proof is committed.
        auto result=env->NewLongArray(29);
        if(!result || env->ExceptionCheck())return nullptr;
        for(size_t i=0;i<6;++i) {
            env->SetFloatArrayRegion(arrays[i],0,lengths[i],values[i].data());
            if(env->ExceptionCheck())return nullptr;
        }
        ledger[9]=elapsedNanos(wallBegin,std::chrono::steady_clock::now());
        ledger[10]=threadCpuNanosForPoolProfile()-cpuBegin;stats[27]=ledger[10];
        env->SetLongArrayRegion(ledgerArray,0,16,ledger);
        if(env->ExceptionCheck())return nullptr;
        env->SetLongArrayRegion(result,0,29,stats);
        if(env->ExceptionCheck())return nullptr;
        return result;
    } catch(const std::exception& e) {
        if(g_engine){g_engine->setOwnedGraphQueue(false);g_engine->invalidateNativeTailState();}
        g_lastError=e.what();
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),e.what());
        return nullptr;
    }
}
