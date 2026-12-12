package com.example.ecm

import android.util.AtomicFile
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.ConcurrentHashMap

internal class WorktodoDocument(val text: String) {
    data class Task(val line: Int, val command: String, val expected: String?) {
        val desktop get() = !command.startsWith("echo")
        fun sameAssignment(other: Task?) = other != null && command == other.command && expected == other.expected
    }

    private val lines = text.split('\n')
    val header = lines.firstOrNull { it.isNotBlank() }?.trim()?.removePrefix("\uFEFF").orEmpty()
    val selftest = header.startsWith('#') && header.contains("selftest", ignoreCase = true)
    val benchmark = header.startsWith('#') && header.contains("benchmark", ignoreCase = true)
    val tasks = buildList {
        var worker = 1
        for ((index, raw) in lines.withIndex()) {
            val line = raw.trim().removePrefix("\uFEFF")
            val section = workerHeader.matchEntire(line)
            if (section != null) worker = section.groupValues[1].toIntOrNull() ?: 0
            if (worker != 1 || taskPrefixes.none { line.startsWith(it) }) continue
            val expected = if (selftest && line.startsWith("echo")) {
                lines.getOrNull(index + 1)?.trim()?.takeIf { factorComment.matches(it) }
            } else null
            add(Task(index, line, expected))
        }
    }

    fun advance(task: Task, rejected: Boolean): String {
        val next = tasks.firstOrNull()
        check(task.sameAssignment(next)) { "当前任务已被改动，队列已保留" }
        val index = checkNotNull(next).line
        val updated = lines.toMutableList()
        if (rejected) {
            updated[index] = "# ERROR " + updated[index].removePrefix("\uFEFF").trimStart()
        } else {
            if (next.expected != null) updated.removeAt(index + 1)
            updated.removeAt(index)
        }
        return updated.joinToString("\n")
    }

    private companion object {
        val workerHeader = Regex("""\[\s*Worker\s*#\s*(\d+)\s*\]""", RegexOption.IGNORE_CASE)
        val taskPrefixes = listOf("ECM=", "ECM2=", "ECMSTAGE1=", "echo")
        val factorComment = Regex("""#\s*\d+""")
    }
}

internal class WorktodoQueue private constructor(file: File) {
    data class Snapshot(val document: WorktodoDocument, val active: WorktodoDocument.Task?)

    private val file = AtomicFile(file)
    private var active: WorktodoDocument.Task? = null

    @Synchronized
    fun snapshot() = Snapshot(read(), active)

    @Synchronized
    fun save(original: String, text: String) {
        check(read().text == original) { "队列已更新，请重新打开编辑器" }
        val task = active
        check(task == null || task.sameAssignment(WorktodoDocument(text).tasks.firstOrNull())) {
            "请先停止运行，再修改当前任务或在它前面插入任务"
        }
        write(text)
    }

    @Synchronized
    fun append(text: String) {
        if (text.isBlank()) return
        val current = read().text
        // An import begins in the default worker's section even if this file ends in another one.
        val divider = if (current.isBlank()) "" else "\n[Worker #1]\n"
        write(current + divider + text.removePrefix("\uFEFF"))
    }

    @Synchronized
    fun claim(): WorktodoDocument.Task? {
        check(active == null) { "已有队列任务在运行" }
        return read().tasks.firstOrNull().also { active = it }
    }

    @Synchronized
    fun finish(task: WorktodoDocument.Task, advance: Boolean, rejected: Boolean = false) {
        check(active === task)
        try {
            if (advance) write(read().advance(task, rejected))
        } finally {
            active = null
        }
    }

    private fun read(): WorktodoDocument {
        val text = try {
            file.openRead().bufferedReader().use { it.readText() }
        } catch (error: FileNotFoundException) {
            if (file.baseFile.exists()) throw error
            ""
        }
        return WorktodoDocument(text)
    }

    private fun write(text: String) {
        val output = file.startWrite()
        try {
            output.write(text.toByteArray(Charsets.UTF_8))
            file.finishWrite(output)
        } catch (error: Exception) {
            file.failWrite(output)
            throw error
        }
    }

    companion object {
        private val queues = ConcurrentHashMap<File, WorktodoQueue>()
        fun open(file: File): WorktodoQueue = queues.computeIfAbsent(file.absoluteFile, ::WorktodoQueue)
    }
}
