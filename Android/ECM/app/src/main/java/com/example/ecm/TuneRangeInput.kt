package com.example.ecm

import android.content.Context
import android.text.InputType
import android.util.AttributeSet
import android.view.LayoutInflater
import android.widget.LinearLayout
import android.widget.TextView
import androidx.annotation.StringRes
import androidx.core.widget.doAfterTextChanged
import com.google.android.material.slider.RangeSlider
import com.google.android.material.textfield.TextInputEditText
import kotlin.math.log2
import kotlin.math.pow
import kotlin.math.roundToInt

class TuneRangeInput @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : LinearLayout(context, attrs) {
    private val first: TextInputEditText
    private val last: TextInputEditText
    private val slider: RangeSlider
    private lateinit var limits: IntRange
    private var logarithmic = false
    private var allowK = false
    private var syncing = false
    private var sliderPositions = emptyList<Float>()

    init {
        orientation = VERTICAL
        LayoutInflater.from(context).inflate(R.layout.view_tune_range, this)
        first = findViewById(R.id.tune_range_first)
        last = findViewById(R.id.tune_range_last)
        slider = findViewById(R.id.tune_range_slider)
        // The four controls use the same internal IDs. The form saves their state by range.
        first.isSaveEnabled = false
        last.isSaveEnabled = false
        slider.isSaveEnabled = false
    }

    fun bind(@StringRes label: Int, limits: IntRange, initial: IntRange,
        saved: Array<String>?, logarithmic: Boolean = false, allowK: Boolean = false, onChange: () -> Unit) {
        this.limits = limits
        this.logarithmic = logarithmic
        this.allowK = allowK
        val caption = context.getString(label)
        findViewById<TextView>(R.id.tune_range_label).text = caption
        slider.contentDescription = caption
        if (allowK) {
            val lengthInput = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            first.inputType = lengthInput
            last.inputType = lengthInput
        }

        slider.valueFrom = position(limits.first)
        slider.valueTo = position(limits.last)
        if (!logarithmic) slider.stepSize = 1f
        slider.setLabelFormatter { value(it).toString() }
        updateSlider(initial)
        first.setText(saved?.getOrNull(0) ?: initial.first.toString())
        last.setText(saved?.getOrNull(1) ?: initial.last.toString())
        read()?.let(::updateSlider)

        slider.addOnChangeListener { control, _, fromUser ->
            if (!fromUser) return@addOnChangeListener
            val positions = control.values
            val current = read()
            val lo = if (current != null && positions[0] == sliderPositions[0]) current.first else value(positions[0])
            val hi = if (current != null && positions[1] == sliderPositions[1]) current.last else value(positions[1])
            sliderPositions = positions
            syncing = true
            setValue(first, lo.coerceAtMost(hi))
            setValue(last, hi)
            syncing = false
            onChange()
        }
        for (field in listOf(first, last)) field.doAfterTextChanged {
            if (!syncing) {
                first.error = null
                last.error = null
                read()?.let(::updateSlider)
                onChange()
            }
        }
    }

    fun read(showErrors: Boolean = false): IntRange? {
        val lo = number(first)
        val hi = number(last)
        if (showErrors) {
            first.error = if (lo == null) rangeError() else null
            last.error = when {
                hi == null -> rangeError()
                lo != null && hi < lo -> context.getString(R.string.tune_range_reversed)
                else -> null
            }
        }
        return if (lo != null && hi != null && lo <= hi) lo..hi else null
    }

    fun save() = arrayOf(first.text.toString(), last.text.toString())

    fun setInputsEnabled(enabled: Boolean) {
        slider.isEnabled = enabled
        first.isEnabled = enabled
        last.isEnabled = enabled
    }

    private fun position(value: Int) = if (logarithmic) log2(value.toDouble()).toFloat() else value.toFloat()
    private fun value(position: Float) =
        (if (logarithmic) 2.0.pow(position.toDouble()) else position.toDouble())
            .roundToInt().coerceIn(limits)

    private fun number(field: TextInputEditText): Int? {
        val input = field.text.toString().trim()
        val scaled = allowK && input.endsWith("k", ignoreCase = true)
        val amount = (if (scaled) input.dropLast(1) else input).toIntOrNull() ?: return null
        val points = amount.toLong() * if (scaled) 1024 else 1
        return if (points in limits.first.toLong()..limits.last.toLong()) points.toInt() else null
    }

    private fun updateSlider(range: IntRange) {
        slider.values = listOf(position(range.first), position(range.last))
        sliderPositions = slider.values
    }

    private fun setValue(field: TextInputEditText, value: Int) {
        if (number(field) != value) field.setText(value.toString())
        field.error = null
    }

    private fun rangeError() = context.getString(R.string.tune_in_range, limits.first, limits.last)
}
