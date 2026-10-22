package com.example.handyevent

/** Owned CPU event membership. Snapshot is an explicitly full oracle/compatibility API. */
internal object DagrSpatialNative {
    init {System.loadLibrary("ssla_lite")}
    external fun create(capacity:Int):Long
    external fun close(handle:Long)
    external fun advance(handle:Long,startUs:Long,cutoffUs:Long,xyPol:FloatArray,times:LongArray)
    external fun rgb(handle:Long,epoch:Long)
    external fun stats(handle:Long):LongArray
    external fun dirty(handle:Long):IntArray
    external fun acknowledge(handle:Long,revision:Long)
    external fun snapshot(handle:Long,positions:FloatArray,polarity:FloatArray,ids:LongArray)
    external fun audit(handle:Long)
    external fun feature0(handle:Long,epoch:Long,feature:FloatArray)
    external fun features(handle:Long,epoch:Long,f0:FloatArray,f1:FloatArray,f2:FloatArray,f3:FloatArray,f4:FloatArray)
    external fun prepare(handle:Long):LongArray
    external fun preparedSnapshot(handle:Long,packed:FloatArray,integers:IntArray)
}
