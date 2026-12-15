package com.example.handyevent

import android.content.Context
import android.util.AttributeSet
import androidx.appcompat.widget.AppCompatTextView

/**
 * A TextView that wraps at the visible width even inside a HorizontalScrollView.
 *
 * A HorizontalScrollView measures its content with an UNSPECIFIED width, so a plain TextView in it is
 * laid out on a single line and runs past the edge of the screen. For apps targeting API 23 or later
 * the UNSPECIFIED spec still carries the visible width (minus padding) as its size, and this view
 * takes that size as an upper bound. Any other spec is passed through unchanged.
 *
 * Used for the "no pose captured yet" hint in the calibration pages' thumbnail strips: the fragments
 * add the hint to the strip while it is empty and remove it when the first thumbnail arrives, so the
 * hint has to stay a child of the strip.
 */
class ViewportWrapTextView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = android.R.attr.textViewStyle
) : AppCompatTextView(context, attrs, defStyleAttr) {

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val size = MeasureSpec.getSize(widthMeasureSpec)
        val bounded = if (MeasureSpec.getMode(widthMeasureSpec) == MeasureSpec.UNSPECIFIED && size > 0) {
            MeasureSpec.makeMeasureSpec(size, MeasureSpec.AT_MOST)
        } else {
            widthMeasureSpec
        }
        super.onMeasure(bounded, heightMeasureSpec)
    }
}
