package com.example.handyevent

/** Identical validation order/messages, with an independently gated native implementation. */
internal object DagrEventInputValidation {
    fun validate(positions: FloatArray, polarity: FloatArray, native: Boolean): Int {
        require(positions.size % 3 == 0)
        val n = positions.size / 3
        require(polarity.size == n)
        if (native) {
            val status = DagrImageNative.validateEventInput(positions, polarity)
            require(status != -2)
            require(status != -3)
            check(status == -1 || status in 0 until n) { "Invalid event validation status" }
            require(status == -1) { "Event $status is outside the frozen model domain" }
        } else {
            require(polarity.all { it == -1f || it == 1f })
            require(DagrImageNative.allFinite(positions))
            for (i in 0 until n) require(positions[3*i]>=0f && positions[3*i]<1f &&
                positions[3*i+1]>=0f && positions[3*i+1]<1f && positions[3*i+2] in 0f..1f) {
                "Event $i is outside the frozen model domain"
            }
        }
        return n
    }
}
