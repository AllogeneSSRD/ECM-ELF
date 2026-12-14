package com.example.ecm

import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import androidx.core.view.isVisible
import androidx.core.widget.doAfterTextChanged
import com.google.android.material.textfield.TextInputEditText

/** Each panel owns its settings. A tune preview never changes the production worker. */
internal class NttBatchOptions(root: View, saved: Bundle?, changed: () -> Unit = {}) {
    private val names = listOf("target", "throughput", "balanced", "latency")
    private val mode = root.findViewById<AutoCompleteTextView>(R.id.batch_policy)
    private val penalty = root.findViewById<TextInputEditText>(R.id.batch_penalty)
    private val limit = root.findViewById<TextInputEditText>(R.id.batch_limit)
    private var index = saved?.getInt("mode")?.takeIf { it in names.indices } ?: 0

    init {
        val labels = root.resources.getStringArray(R.array.ntt_batch_modes)
        val weight = root.findViewById<View>(R.id.batch_penalty_layout)
        mode.setAdapter(ArrayAdapter(root.context, android.R.layout.simple_list_item_1, labels))
        mode.setText(labels[index], false)
        weight.isVisible = names[index] == "balanced"
        mode.setOnItemClickListener { _, _, i, _ ->
            index = i
            weight.isVisible = names[index] == "balanced"
            changed()
        }
        penalty.setText(saved?.getString("penalty") ?: "0.1")
        limit.setText(saved?.getString("limit") ?: "0")
        for (input in listOf(penalty, limit)) input.doAfterTextChanged {
            input.error = null
            changed()
        }
    }

    fun saveState() = Bundle().apply {
        putInt("mode", index)
        putString("penalty", penalty.text.toString())
        putString("limit", limit.text.toString())
    }

    fun setEnabled(enabled: Boolean) {
        mode.isEnabled = enabled
        penalty.isEnabled = enabled
        limit.isEnabled = enabled
    }

    fun arguments(showErrors: Boolean): String? {
        val cap = limit.text.toString().toDoubleOrNull()
        if (cap == null || !cap.isFinite() || (cap != 0.0 && cap < 1)) {
            if (showErrors) limit.error = limit.context.getString(R.string.ntt_batch_limit)
            return null
        }
        val policy = names[index]
        val fields = mutableListOf<String>()
        if (policy != "target") fields.add("policy=$policy")
        if (policy == "balanced") {
            val value = penalty.text.toString().toDoubleOrNull()
            if (value == null || value !in 0.0..1.0) {
                if (showErrors) penalty.error = penalty.context.getString(R.string.ntt_batch_penalty)
                return null
            }
            fields.add("penalty=$value")
        }
        if (cap > 0) fields.add("latency=$cap")
        return fields.joinToString(",")
    }
}
