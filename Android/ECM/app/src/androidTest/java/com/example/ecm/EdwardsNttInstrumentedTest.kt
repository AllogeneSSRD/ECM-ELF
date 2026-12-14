package com.example.ecm

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import android.util.Log
import java.io.File
import java.lang.reflect.InvocationTargetException
import kotlin.io.path.createTempDirectory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class EdwardsNttInstrumentedTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private lateinit var activity: MainActivity
    private val context = instrumentation.targetContext
    private val init = MainActivity::class.java.getDeclaredMethod(
        "nativeInitAssets", android.content.res.AssetManager::class.java, String::class.java,
    ).apply { isAccessible = true }
    private val setStop = MainActivity::class.java.getDeclaredMethod(
        "nativeSetStop", Boolean::class.javaPrimitiveType,
    ).apply { isAccessible = true }
    private val run = MainActivity::class.java.declaredMethods.single { it.name == "nativeRunEcm" }
        .apply { isAccessible = true }
    private val tune = MainActivity::class.java.declaredMethods.single { it.name == "nativeRunTune" }
        .apply { isAccessible = true }
    private val profile = MainActivity::class.java.getDeclaredMethod("nativeTuneProfile", String::class.java)
        .apply { isAccessible = true }

    private fun workspace(): File {
        val root = requireNotNull(context.getExternalFilesDir("stage1-test"))
        val dir = createTempDirectory(root.toPath(), "run-").toFile()
        instrumentation.runOnMainSync { activity = MainActivity() }
        init.invoke(activity, context.assets, dir.absolutePath)
        return dir
    }

    private fun stage1(
        type: Int,
        save: String = "",
        worktodo: String = "",
        p: Int = 521,
        b1: Double = 16.0,
        b2: Double = 0.0,
        curves: Int = 2,
        stopAfterSetup: Boolean = false,
        batchOptions: String = "",
    ): String {
        val output = StringBuilder()
        val callback = EcmLogCallback {
            output.append(it)
            Log.i("ECM-NttTest", it.trim())
            if (stopAfterSetup && it.contains("stage1_ntt_progress:")) setStop.invoke(activity, true)
        }
        setStop.invoke(activity, false)
        output.append(run.invoke(
            activity, "2^$p-1", b1, b2, curves, 0, false, 0.0, "26",
            "", "", "", "", "", save, false, true, type, batchOptions, worktodo, callback,
        ))
        return output.toString()
    }

    private fun endpoints(file: File): List<String> = file.readLines().map { row ->
        assertTrue(row, row.contains("METHOD=ECM-EDWARDS-AM") && row.contains("SCALAR=48LCM"))
        row.split(';').map { it.trim() }.filter {
            it.startsWith("SIGMA=") || it.startsWith("X=") || it.startsWith("CHECKSUM=")
        }.joinToString(";")
    }

    @Test fun nativeTypesProduceSameDesktopSave() {
        val root = workspace()
        listOf(0, 1).forEach { type ->
            val log = stage1(type, save = "type$type.save", b2 = 64.0)
            assertTrue(log, log.contains("RESULT: OK"))
        }
        val expected = endpoints(File(root, "type0.save"))
        assertEquals(2, expected.size)
        val reference = listOf(
            "X=0x1475facd031ccab267de173ec824d93b506b7aede85822951e75156e8e4ee9f0133f858b3ed6f0b2f801020115490f49edc50ea34ff1857922ca5241635784c9f4c",
            "X=0x11b3b033727f4cc6b21bee4d93aa2b09a7e48e00d4b3f0372503fac790d15a2ab9927134fbe549abccd5be4b62d5f0e4b65e1292273e2972c315523cd03afb23574",
        )
        val crt = stage1(20, save = "type20.save")
        assertTrue(crt, crt.contains("RESULT: OK"))
        assertEquals(expected, endpoints(File(root, "type20.save")))
        assertEquals(reference, expected.map { row -> row.split(';').single { it.startsWith("X=") } })
        assertEquals(expected, endpoints(File(root, "type1.save")))
        val queueLog = stage1(1, worktodo = "ECM2=1,2,521,-1,16,0,2,26")
        assertTrue(queueLog, queueLog.contains("RESULT: OK"))
        val saveLog = stage1(1, worktodo = "ECMSTAGE1=1,2,521,-1,e_fixture_16.save,0,0,2")
        assertTrue(saveLog, saveLog.contains("RESULT: OK"))
        assertEquals(expected, endpoints(root.listFiles()!!.single {
            it.name.startsWith("e_m521_") && it.name.endsWith(".save")
        }))
        assertTrue(File(root, "worktodo.stage2.txt").readText().contains("ECMSTAGE2N=\"type0.save\",64,0,2"))
        for (type in listOf(0, 1, 20)) {
            val factor = stage1(type, p = 251, b1 = 50.0, curves = 1, save = "factor$type.save")
            assertTrue(factor, factor.contains("factor[0]=27271151"))
        }
    }

    @Test fun tuneAndRestoreAcrossNttTypes() {
        val root = workspace()
        setStop.invoke(activity, false)
        val log = StringBuilder()
        val spec = "ntt,type=1,exp=521,naf=6,batch=2"
        log.append(tune.invoke(activity, "$spec,force", 16.0, 0,
            EcmLogCallback { log.append(it) }))
        assertTrue(log.toString(), log.contains("RESULT: OK"))
        assertTrue(log.toString(), log.contains("target_batch=2"))
        val matrix = File(root, "tune.toml").readText()
        assertTrue(matrix.contains("[ntt.opencl]") && matrix.contains("matrix = ["))
        assertTrue((profile.invoke(activity, null) as Long) > 0)
        log.setLength(0)
        log.append(tune.invoke(activity, "$spec,penalty=0.15,latency=1.5", 16.0, 0,
            EcmLogCallback { log.append(it) }))
        assertTrue(log.toString(), log.contains("RESULT: OK"))
        assertTrue(log.toString(), log.contains("policy=balanced reason=missing_single"))
        assertEquals(matrix, File(root, "tune.toml").readText())
        val limited = stage1(1, batchOptions = "policy=throughput,latency=1.5")
        assertTrue(limited, limited.contains("policy=throughput reason=missing_single"))
        assertTrue(limited, limited.contains("RESULT: OK"))
        val queued = stage1(-1, worktodo = "ECM2=1,2,521,-1,16,0,2,26")
        assertTrue(queued, queued.contains("OpenCL NTT plan: p=521 type=1") && queued.contains("source=cache"))
        assertTrue(queued, queued.contains("RESULT: OK"))
        assertTrue(stage1(-1, worktodo = "ECM2=broken").contains("RESULT: INVALID WORKTODO"))
        val interrupted = stage1(0, save = "restored.save", stopAfterSetup = true)
        assertTrue(interrupted, interrupted.contains("RESULT: STOPPED"))
        assertTrue(File(root, ".e_s1_m521_16.ckpt").isFile)
        val resumed = stage1(1, save = "restored.save")
        assertTrue(resumed, resumed.contains("RESULT: OK"))
        val reference = stage1(1, save = "reference.save")
        assertTrue(reference, reference.contains("RESULT: OK"))
        assertEquals(endpoints(File(root, "reference.save")), endpoints(File(root, "restored.save")))
    }

    @Test fun managedWorktodoKeepsStoppedTasksAndAppliesPendingEdits() {
        val queueFile = File(workspace(), "worktodo.txt")
        val queue = WorktodoQueue.open(queueFile)
        val running = "ECM2=1,2,521,-1,16,0,2,26"
        val next = "ECM2=1,2,607,-1,16,0,3,27"
        val original = "$running\nECM2=broken\n"
        queue.save("", original)
        val task = requireNotNull(queue.claim())
        assertThrows(IllegalStateException::class.java) { queue.save(original, "$next\n") }
        val edited = "$running\n$next\n"
        queue.save(original, edited)
        queue.finish(task, advance = false)
        assertEquals(edited, queueFile.readText())
        val resumed = requireNotNull(queue.claim())
        assertEquals(running, resumed.command)
        queue.finish(resumed, advance = true)
        assertEquals("$next\n", queueFile.readText())
        assertEquals(next, queue.snapshot().document.tasks.single().command)
        assertThrows(IllegalStateException::class.java) { queue.save(edited, "") }
    }

    @Test fun tuneCommandSupportsLengthTypeListAndLiveProgress() {
        val root = workspace()
        setStop.invoke(activity, false)
        val lines = mutableListOf<String>()
        val command = "ntt,type=0:1,length=32,naf=6,batch=1-2,time=0.01,repeat=1:2,find=90,force"
        val status = tune.invoke(activity, command, 16.0, 0, EcmLogCallback { lines.add(it) })
        assertEquals(lines.joinToString(""), "RESULT: OK\n", status)
        assertTrue(lines.first().contains("-tune \"$command\" 16"))
        val progress = lines.filter { it.startsWith('\r') }
        val batchResults = lines.filter { it.startsWith("p=") && " batch=" in it }
        val summaries = lines.filter { it.startsWith("p=") && " best_batch=" in it }
        assertEquals(lines.joinToString(""), 4, batchResults.size)
        assertEquals(lines.joinToString(""), 2, summaries.size)
        for (type in listOf(0, 1)) {
            for (batch in 1..2) {
                assertTrue(progress.any { "type=$type length=32 naf=6 batch=$batch  coarse" in it })
                val result = batchResults.single { "type=$type length=32 naf=6 batch=$batch " in it }
                assertTrue(result, "bpw=" in result && "tile=" in result && "wg=" in result && result.endsWith(" iter/s\n"))
            }
            assertTrue(summaries.any { "type=$type length=32" in it && "iter/s target_percent=90" in it })
        }
        assertTrue(progress.any { "fine 1/1" in it })
        assertTrue(lines.none { "source=candidate" in it || "budget" in it })
        val file = File(root, "tune.toml")
        val original = file.readText()
        val invalid = "ntt,type=1,length=32,exp=521"
        lines.clear()
        assertEquals("RESULT: ERROR\n", tune.invoke(activity, invalid, 16.0, 0,
            EcmLogCallback { lines.add(it) }))
        assertTrue(lines.any { it.contains("tune conflict: exp and length") })
        assertEquals(original, file.readText())
    }

    @Test fun importsDesktopTuneProfileWithoutChangingOtherSections() {
        val root = workspace()
        val columns = listOf(
            "device_key", "reference_bits", "b1", "chain", "naf_window", "batch",
            "ntt_type", "length", "bpw", "tile", "work_group", "split_multiply", "radix4",
            "tight_weighted_bound", "fused_pack", "fused_carry", "fused_product", "grouped_global",
            "fused_edwards", "fused_edwards_point", "crt_double_shared", "point_tile",
            "radix5_pfa", "prpll_double_group", "plan_variant", "repeats", "sample_target_ms",
            "ntt_memory_bytes", "iter_per_s",
        ).joinToString(prefix = "[", postfix = "],") { "\"$it\"" }
        val row = """["a1", 521, 16, "edwards_naf_2xy", 6, 2, 1, 32, 17, 5, 32, 0, 0, 0,
            |0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "", 2, 100, 1024, 1234.5],""".trimMargin().replace('\n', ' ')
        val header = "[profile]\r\nformat = 26\r\n\r\n[ntt]\r\nmatrix = []\r\n\r\n" +
            "[ntt.opencl]\r\nformat = 1\r\nmatrix = [\r\n$columns\r\n"
        val original = "$header$row\r\n]\r\n"
        val incoming = File(root, "desktop.toml")
        val active = File(root, "tune.toml")
        assertEquals(-1L, profile.invoke(activity, null))
        incoming.writeText(original)
        assertEquals(1L, profile.invoke(activity, incoming.absolutePath))
        assertEquals(original, active.readText())
        assertEquals(1L, profile.invoke(activity, null))

        incoming.writeText("$header$row\r\n$row\r\n]\r\n")
        val failure = assertThrows(InvocationTargetException::class.java) {
            profile.invoke(activity, incoming.absolutePath)
        }
        assertTrue(failure.targetException is IllegalArgumentException)
        assertEquals(original, active.readText())
    }
}
