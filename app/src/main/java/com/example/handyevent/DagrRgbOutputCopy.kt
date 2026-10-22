package com.example.handyevent

import java.nio.FloatBuffer

/** Output extraction; [REFERENCE] keeps the extra copy for parity/ABBA. Both modes own their arrays. */
internal enum class DagrRgbOutputCopy {
    REFERENCE, OWNED_ARRAY;

    /**
     * Only call with the fresh copy returned by OnnxTensor.getFloatBuffer() for a FLOAT tensor.
     * ORT 1.20.0 creates an independent heap FloatBuffer for that getter. It is therefore safe
     * to transfer its entire backing array to the result; an ORT-backed direct view is not safe.
     * Any different layout takes the ordinary copy path, including partial slices and read-only views.
     */
    fun takeOwnedArrayOrNull(buffer: FloatBuffer, expectedSize: Int): FloatArray? {
        if (this != OWNED_ARRAY || buffer.isDirect || !buffer.hasArray() ||
            buffer.position() != 0 || buffer.arrayOffset() != 0 ||
            buffer.limit() != buffer.capacity() || buffer.capacity() != expectedSize) return null
        val array = buffer.array()
        return if (array.size == expectedSize) array else null
    }
}
