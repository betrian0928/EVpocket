package com.example.handyevent

/**
 * Colour slots for drawing events by layer.
 *
 * The renderer does not know layers. It knows a 4-bit colour slot that travels in the spare high
 * bits of the decoder-packed event int ([pack], bits 22..25; x keeps bits 11..21) and, on the
 * GPU, sits in the pixel state next to the polarity. Slot 0 means "colour by polarity as usual";
 * slots 1..15 index [colors]. A palette is built from a [LayerSet]: each layer gets the slot of
 * its own chip colour, distinct colours get distinct slots in layer order, and beyond 15
 * distinct colours the slots wrap. The assignment pass already gives every presented event its
 * layer id, so colouring costs one table lookup per event on the producer thread.
 */
class LayerPalette private constructor(
    /** Slot per layer id (index = layer id); ids outside the array are slot 0. */
    private val slotOfLayer: IntArray,
    /** ARGB per slot; index 0 is unused. */
    val colors: IntArray
) {
    val slotCount: Int get() = colors.size

    fun slotOf(layerId: Int): Int =
        if (layerId >= 0 && layerId < slotOfLayer.size) slotOfLayer[layerId] else 0

    /** OFF events of a layer: the colour pulled towards the background so polarity stays legible. */
    fun offColor(slot: Int, background: Int): Int = blend(background, colors[slot], OFF_ALPHA)

    /** RGBA floats for a `vec4[MAX_SLOTS]` uniform; slot 0 and unused slots are zero. */
    fun rgba(): FloatArray {
        val out = FloatArray(MAX_SLOTS * 4)
        for (slot in 1 until minOf(colors.size, MAX_SLOTS)) {
            val c = colors[slot]
            out[slot * 4] = ((c ushr 16) and 0xFF) / 255f
            out[slot * 4 + 1] = ((c ushr 8) and 0xFF) / 255f
            out[slot * 4 + 2] = (c and 0xFF) / 255f
            out[slot * 4 + 3] = 1f
        }
        return out
    }

    companion object {
        const val SLOT_SHIFT = 22
        const val SLOT_BITS = 4
        const val SLOT_MASK = (1 shl SLOT_BITS) - 1
        /** 16 slots: 0 = polarity colours, 1..15 = layer colours. */
        const val MAX_SLOTS = 1 shl SLOT_BITS
        const val X_MASK = 0x7FF
        const val Y_MASK = 0x3FF
        /** Alpha of a layer colour over the background for OFF events (the GPU uses the same 120/255). */
        const val OFF_ALPHA = 120
        private const val WHITE = 0xFFFFFFFF.toInt()

        val EMPTY = LayerPalette(IntArray(0), IntArray(1))

        /** Packs [slot] into bits 22..25 of a decoder-packed event, replacing any slot already there. */
        fun pack(packedXyp: Int, slot: Int): Int =
            (packedXyp and (SLOT_MASK shl SLOT_SHIFT).inv()) or ((slot and SLOT_MASK) shl SLOT_SHIFT)

        fun slotOf(packed: Int): Int = (packed ushr SLOT_SHIFT) and SLOT_MASK
        fun xOf(packed: Int): Int = (packed ushr 11) and X_MASK
        fun yOf(packed: Int): Int = (packed ushr 1) and Y_MASK
        fun polarityOf(packed: Int): Int = packed and 1

        fun of(set: LayerSet): LayerPalette {
            if (set.layers.isEmpty()) return EMPTY
            val slotOfLayer = IntArray(set.layers.maxOf { it.id }.coerceAtLeast(0) + 1)
            val colors = ArrayList<Int>()
            colors += 0
            val slotOfColor = HashMap<Int, Int>()
            for (layer in set.layers) {
                if (layer.id < 0) continue
                val slot = slotOfColor.getOrPut(layer.colorArgb) {
                    val distinct = slotOfColor.size
                    if (distinct < MAX_SLOTS - 1) {
                        colors += layer.colorArgb
                        distinct + 1
                    } else {
                        distinct % (MAX_SLOTS - 1) + 1
                    }
                }
                slotOfLayer[layer.id] = slot
            }
            return LayerPalette(slotOfLayer, colors.toIntArray())
        }

        /** [foreground] over [background] with [alpha] in 0..255, opaque result. */
        fun blend(background: Int, foreground: Int, alpha: Int): Int {
            val inverse = 255 - alpha
            val r = (((foreground ushr 16) and 0xFF) * alpha + ((background ushr 16) and 0xFF) * inverse) / 255
            val g = (((foreground ushr 8) and 0xFF) * alpha + ((background ushr 8) and 0xFF) * inverse) / 255
            val b = ((foreground and 0xFF) * alpha + (background and 0xFF) * inverse) / 255
            return 0xFF000000.toInt() or (r shl 16) or (g shl 8) or b
        }

        /** Time-surface shade: [color] at [intensity] 255, white at 0, as the polarity shades do. */
        fun towardsWhite(color: Int, intensity: Int): Int {
            if (intensity <= 0) return WHITE
            val a = intensity.coerceAtMost(255)
            val r = 255 - ((255 - ((color ushr 16) and 0xFF)) * a) / 255
            val g = 255 - ((255 - ((color ushr 8) and 0xFF)) * a) / 255
            val b = 255 - ((255 - (color and 0xFF)) * a) / 255
            return 0xFF000000.toInt() or (r shl 16) or (g shl 8) or b
        }
    }
}
