package com.example.ecm

import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.ListView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.widget.ListPopupWindow
import androidx.core.view.isVisible
import androidx.core.widget.doAfterTextChanged
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.checkbox.MaterialCheckBox
import com.google.android.material.textfield.TextInputEditText
import kotlin.math.floor

internal class TunePanel(root: View, saved: Bundle?) {
    data class Request(val spec: String, val b1: Long, val device: Int) {
        val command get() = "-tune \"$spec\" $b1"
    }

    private val context = root.context
    private val types = listOf(0, 1, 20, 71, 74)
    private val selectedTypes = (saved?.getIntegerArrayList("types") ?: types).toMutableSet()
    private val typeButton = root.findViewById<MaterialButton>(R.id.input_tune_type)
    private val mode = root.findViewById<MaterialButtonToggleGroup>(R.id.tune_size_mode)
    private val exp = root.findViewById<TuneRangeInput>(R.id.tune_range_exp)
    private val length = root.findViewById<TuneRangeInput>(R.id.tune_range_length)
    private val naf = root.findViewById<TuneRangeInput>(R.id.tune_range_naf)
    private val batch = root.findViewById<TuneRangeInput>(R.id.tune_range_batch)
    private val autoNaf = root.findViewById<MaterialCheckBox>(R.id.chk_tune_naf_auto)
    private val force = root.findViewById<MaterialCheckBox>(R.id.chk_tune_force)
    private val b1 = root.findViewById<TextInputEditText>(R.id.input_tune_bound)
    private val time = root.findViewById<TextInputEditText>(R.id.input_tune_time)
    private val coarse = root.findViewById<TextInputEditText>(R.id.input_tune_coarse)
    private val fine = root.findViewById<TextInputEditText>(R.id.input_tune_fine)
    private val find = root.findViewById<TextInputEditText>(R.id.input_tune_find)
    private val device = root.findViewById<TextInputEditText>(R.id.input_tune_device)
    private val fields = listOf(b1, time, coarse, fine, find, device)
    private val advanced = root.findViewById<View>(R.id.tune_advanced_panel)
    private val preview = root.findViewById<TextView>(R.id.tune_command_preview)

    private val options = NttBatchOptions(root.findViewById(R.id.tune_batch_options),
        saved?.getBundle("batchOptions"), ::updatePreview)

    init {
        exp.bind(R.string.tune_param_exp, 32..20_971_520, 521..521, saved?.getStringArray("exp"),
            logarithmic = true, onChange = ::updatePreview)
        length.bind(R.string.tune_param_length, 2..1_048_576, 128..1024, saved?.getStringArray("length"),
            logarithmic = true, allowK = true, onChange = ::updatePreview)
        naf.bind(R.string.tune_param_naf, 2..12, 6..6, saved?.getStringArray("naf"), onChange = ::updatePreview)
        batch.bind(R.string.tune_param_batch, 1..512, 1..4, saved?.getStringArray("batch"),
            logarithmic = true, onChange = ::updatePreview)

        mode.isSaveEnabled = false
        mode.check(if (saved?.getBoolean("byLength") == true) R.id.tune_mode_length else R.id.tune_mode_exp)
        autoNaf.isChecked = saved?.getBoolean("autoNaf", true) ?: true
        force.isChecked = saved?.getBoolean("force") ?: false
        advanced.isVisible = saved?.getBoolean("advanced") ?: false
        val savedFields = saved?.getStringArrayList("fields")
        for ((index, field) in fields.withIndex()) {
            field.isSaveEnabled = false
            savedFields?.getOrNull(index)?.let(field::setText)
            field.doAfterTextChanged {
                field.error = null
                updatePreview()
            }
        }
        typeButton.setOnClickListener { showTypes() }
        root.findViewById<View>(R.id.btn_tune_advanced).setOnClickListener {
            advanced.isVisible = !advanced.isVisible
        }
        mode.addOnButtonCheckedListener { _, _, checked -> if (checked) updateRanges() }
        autoNaf.setOnCheckedChangeListener { _, _ -> updateRanges() }
        force.setOnCheckedChangeListener { _, _ -> updatePreview() }
        updateTypeButton()
        updateRanges()
    }

    fun saveState() = Bundle().apply {
        putIntegerArrayList("types", ArrayList(selectedTypes))
        putBundle("batchOptions", options.saveState())
        putBoolean("byLength", byLength())
        putBoolean("autoNaf", autoNaf.isChecked)
        putBoolean("force", force.isChecked)
        putBoolean("advanced", advanced.isVisible)
        putStringArray("exp", exp.save())
        putStringArray("length", length.save())
        putStringArray("naf", naf.save())
        putStringArray("batch", batch.save())
        putStringArrayList("fields", ArrayList(fields.map { it.text.toString() }))
    }

    fun setEnabled(enabled: Boolean) {
        options.setEnabled(enabled)
        typeButton.isEnabled = enabled
        mode.isEnabled = enabled
        autoNaf.isEnabled = enabled
        force.isEnabled = enabled
        fields.forEach { it.isEnabled = enabled }
        listOf(exp, length, naf, batch).forEach { it.setInputsEnabled(enabled) }
    }

    fun request(showErrors: Boolean = false): Request? {
        if (selectedTypes.isEmpty()) {
            if (showErrors) Toast.makeText(context, R.string.tune_no_types, Toast.LENGTH_SHORT).show()
            return null
        }
        val lengthMode = byLength()
        val sizes = (if (lengthMode) length else exp).read(showErrors) ?: return null
        val windows = if (autoNaf.isChecked) null else naf.read(showErrors) ?: return null
        val batches = batch.read(showErrors) ?: return null
        val bound = b1.text.toString().trim().toLongOrNull()?.takeIf { it in 2..5_000_000_000 }
        if (bound == null) {
            if (showErrors) b1.error = context.getString(R.string.tune_invalid_bound)
            return null
        }
        val groupTime = time.text.toString().trim()
        val groupMs = groupTime.toDoubleOrNull()?.let { floor(it * 100 + 0.5) }
        if (!decimal.matches(groupTime) || groupMs == null || groupMs !in 1.0..4_294_967_295.0) {
            if (showErrors) time.error = context.getString(R.string.tune_invalid_time)
            return null
        }
        val coarseRepeats = integer(coarse, 1..20, showErrors) ?: return null
        val fineRepeats = integer(fine, 1..20, showErrors) ?: return null
        val threshold = integer(find, 1..99, showErrors) ?: return invalidAdvanced(showErrors)
        val deviceIndex = integer(device, 0..Int.MAX_VALUE, showErrors) ?: return invalidAdvanced(showErrors)
        val selection = options.arguments(showErrors) ?: return invalidAdvanced(showErrors)
        val spec = buildString {
            append("ntt,type=").append(types.filter(selectedTypes::contains).joinToString(":"))
            append(if (lengthMode) ",length=" else ",exp=").append(sizes.asArgument())
            if (windows != null) append(",naf=").append(windows.asArgument())
            append(",batch=").append(batches.asArgument())
            append(",time=").append(groupTime)
            append(",repeat=").append(coarseRepeats).append(':').append(fineRepeats)
            append(",find=").append(threshold)
            if (selection.isNotEmpty()) append(",").append(selection)
            if (force.isChecked) append(",force")
        }
        return Request(spec, bound, deviceIndex)
    }

    private fun showTypes() {
        val labels = listOf(context.getString(R.string.tune_all_types)) + types.map(Int::toString)
        val popup = ListPopupWindow(context).apply {
            anchorView = typeButton
            width = typeButton.width
            isModal = true
            setAdapter(ArrayAdapter(context, android.R.layout.simple_list_item_multiple_choice, labels))
        }
        popup.show()
        val list = popup.listView ?: return
        list.choiceMode = ListView.CHOICE_MODE_MULTIPLE
        fun syncChecks() {
            list.setItemChecked(0, selectedTypes.size == types.size)
            types.forEachIndexed { i, type -> list.setItemChecked(i + 1, type in selectedTypes) }
        }
        list.setOnItemClickListener { _, _, position, _ ->
            if (position == 0) {
                val clear = selectedTypes.size == types.size
                selectedTypes.clear()
                if (!clear) selectedTypes.addAll(types)
            } else {
                val type = types[position - 1]
                if (!selectedTypes.remove(type)) selectedTypes.add(type)
            }
            syncChecks()
            updateTypeButton()
            updatePreview()
        }
        syncChecks()
    }

    private fun updateTypeButton() {
        val selection = when (selectedTypes.size) {
            0 -> context.getString(R.string.tune_no_types)
            types.size -> context.getString(R.string.tune_all_types)
            else -> types.filter(selectedTypes::contains).joinToString(" : ")
        }
        typeButton.text = context.getString(R.string.tune_type_summary, selection)
    }

    private fun byLength() = mode.checkedButtonId == R.id.tune_mode_length

    private fun updateRanges() {
        exp.isVisible = !byLength()
        length.isVisible = byLength()
        naf.isVisible = !autoNaf.isChecked
        updatePreview()
    }

    private fun updatePreview() {
        preview.text = request()?.command ?: context.getString(R.string.tune_preview_invalid)
    }

    private fun integer(field: TextInputEditText, range: IntRange, showErrors: Boolean): Int? {
        val number = field.text.toString().trim().toIntOrNull()?.takeIf { it in range }
        if (showErrors) field.error = if (number == null) {
            context.getString(R.string.tune_in_range, range.first, range.last)
        } else null
        return number
    }

    private fun invalidAdvanced(showErrors: Boolean): Request? {
        if (showErrors) advanced.isVisible = true
        return null
    }

    private fun IntRange.asArgument() = if (first == last) first.toString() else "$first-$last"

    private companion object {
        val decimal = Regex("(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)")
    }
}
