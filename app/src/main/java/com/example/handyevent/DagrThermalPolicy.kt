package com.example.handyevent

/** Reduce inference frequency while retaining complete event windows and fresh results. */
internal object DagrThermalPolicy {
    @Volatile var status: Int = 0
    fun restNs(processingNs: Long, level: Int = status): Long = when {
        level >= 3 -> 1_000_000_000L
        level == 2 -> maxOf(350_000_000L, processingNs)
        level == 1 -> maxOf(50_000_000L, processingNs / 2)
        else -> 0L
    }.coerceAtMost(1_000_000_000L)
    // Explicitly restore the vote after cooling; null would keep the previous idle vote.
    fun qnnPostRunMode(level: Int = status): String =
        if (level >= 2) "power_saver" else "sustained_high_performance"
    fun label(level: Int = status) = when {
        level >= 4 -> "临界高温冷却"
        level == 3 -> "高温低频检测 · 约每秒一次"
        level == 2 -> "温控降载"
        level == 1 -> "温控轻载"
        else -> "温度正常"
    }
}
