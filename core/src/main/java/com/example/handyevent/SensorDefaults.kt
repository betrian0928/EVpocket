package com.example.handyevent

/**
 * Native size of the phone camera's sensor, 1280 x 720: the default geometry of the layer core when no RAW header says
 * otherwise. It lives in :core so the pure-JVM layer code needs nothing from the Android renderer;
 * `EventRenderer.CAM_W` and `EventRenderer.CAM_H` in :app are aliases of these constants.
 */
object SensorDefaults {
    const val CAM_W = 1280
    const val CAM_H = 720
}
