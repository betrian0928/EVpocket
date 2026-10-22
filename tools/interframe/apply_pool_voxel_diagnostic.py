"""Read-only stable-voxel diagnostics, used only by correctness observers."""
from pathlib import Path
import argparse
import shutil


def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True)
    d=Path(p.parse_args().destination)
    assert (d/'interframe-pool-image-prefix-applied.txt').exists()
    flag=d/'interframe-voxel-diagnostic-applied.txt';assert not flag.exists()
    native=d/'app/src/main/cpp/dagr_engine.cpp'
    kotlin=d/'app/src/main/java/com/example/handyevent/DagrGraphNative.kt'
    for f in [native,kotlin]:shutil.copy2(f,d/'interframe-original'/('before-voxel-diagnostic-'+f.name))
    s=native.read_text(encoding='utf-8')
    anchor='    void setPoolImagePrefix(bool enabled)'
    assert s.count(anchor)==1
    index=s.index(anchor)
    s=s[:index]+'''    std::vector<int32_t> copyPoolVoxelKeys(uint32_t nodes, uint32_t clusters) {
        if (!poolConfigured_ || nodes==0 || nodes>maxPoolNodes_ || clusters==0 || clusters>maxClusters_)
            throw std::runtime_error("voxel diagnostic outside pool capacity");
        invalidate(scanTotal_);invalidate(clusterRaw_);invalidate(inv_);
        const auto* totals=static_cast<const uint32_t*>(scanTotal_.mapped);
        if(totals[0]!=clusters || totals[1]!=nodes) throw std::runtime_error("voxel diagnostic mismatched pool result");
        const auto* raw=static_cast<const uint32_t*>(clusterRaw_.mapped);
        const auto* inv=static_cast<const uint32_t*>(inv_.mapped);
        std::vector<int32_t> keys(clusters,-1);
        for(uint32_t i=0;i<nodes;++i) {
            if(inv[i]>=clusters || raw[i]>INT32_MAX) throw std::runtime_error("invalid voxel mapping");
            auto& key=keys[inv[i]];
            if(key!=-1 && key!=static_cast<int32_t>(raw[i])) throw std::runtime_error("inconsistent voxel identity");
            key=static_cast<int32_t>(raw[i]);
        }
        for(uint32_t i=0;i<clusters;++i)
            if(keys[i]<0 || (i>0 && keys[i]<=keys[i-1])) throw std::runtime_error("voxel keys not strictly ordered");
        return keys;
    }
'''+s[index:]
    s+='''
extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_handyevent_DagrGraphNative_poolVoxelKeys(JNIEnv* env,jobject,jint nodes,jint clusters) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        if(!g_engine || nodes<=0 || clusters<=0) throw std::runtime_error("invalid voxel diagnostic request");
        const auto keys=g_engine->copyPoolVoxelKeys(nodes,clusters);
        jintArray out=env->NewIntArray(clusters);if(out)env->SetIntArrayRegion(out,0,clusters,keys.data());return out;
    } catch(const std::exception& e) {env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());return nullptr;}
}
'''
    native.write_text(s,encoding='utf-8')
    s=kotlin.read_text(encoding='utf-8')
    anchor='    external fun poolImagePrefixStats(): LongArray'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'\n    /** Read-only diagnostic after a completed pool; never called on the timed path. */\n    external fun poolVoxelKeys(nodes: Int, clusters: Int): IntArray')
    kotlin.write_text(s,encoding='utf-8')
    flag.write_text('Read-only pool raw-voxel to compact-id diagnostic.\n')
    print('Installed read-only voxel identity diagnostic')


if __name__=='__main__':main()
