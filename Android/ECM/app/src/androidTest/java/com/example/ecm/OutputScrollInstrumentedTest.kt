package com.example.ecm

import android.os.SystemClock
import android.view.View
import androidx.core.widget.NestedScrollView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.material.bottomnavigation.BottomNavigationView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class OutputScrollInstrumentedTest {
    @Test fun outputUpdatesOnlyFollowTheInnerScrollView() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val appendOutput = MainActivity::class.java.declaredMethods.single { it.name == "appendOutput" }
            .apply { isAccessible = true }
        val tabs = requireNotNull(appendOutput.parameterTypes.first().enumConstants)
            .associateBy { it.toString() }
        val sample = (1..50).joinToString("\n", postfix = "\n") { "Log line $it" }

        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val deadline = SystemClock.uptimeMillis() + 10_000
            var ready = false
            while (!ready && SystemClock.uptimeMillis() < deadline) {
                scenario.onActivity { ready = it.findViewById<View>(R.id.btn_probe).isEnabled }
                if (!ready) Thread.sleep(100)
            }
            assertTrue("OpenCL startup probe did not finish", ready)
            val pages = listOf(
                Triple("ECM", R.id.nav_ecm, R.id.output_scroll_ecm),
                Triple("TUNE", R.id.nav_tune, R.id.output_scroll_tune),
            )
            for ((name, navId, outputId) in pages) {
                val tab = tabs.getValue(name)
                scenario.onActivity {
                    it.findViewById<BottomNavigationView>(R.id.bottom_nav).selectedItemId = navId
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity { appendOutput.invoke(it, tab, sample, null) }
                instrumentation.waitForIdleSync()
                var outerY = 0
                var innerY = 0
                var height = 0
                scenario.onActivity {
                    val outer = it.findViewById<NestedScrollView>(R.id.nestedScrollView)
                    val inner = it.findViewById<NestedScrollView>(outputId)
                    outer.scrollTo(0, 100)
                    outerY = outer.scrollY
                    assertTrue(outerY > 0)
                    inner.scrollTo(0, 0)
                    assertTrue(inner.canScrollVertically(1))
                    height = inner.height
                    appendOutput.invoke(it, tab, sample, if (name == "TUNE") "Candidate progress" else null)
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    val outer = it.findViewById<NestedScrollView>(R.id.nestedScrollView)
                    val inner = it.findViewById<NestedScrollView>(outputId)
                    assertEquals(outerY, outer.scrollY)
                    assertEquals(0, inner.scrollY)
                    assertEquals(height, inner.height)
                    inner.scrollTo(0, inner.getChildAt(0).bottom)
                    innerY = inner.scrollY
                    appendOutput.invoke(it, tab, sample, null)
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    val outer = it.findViewById<NestedScrollView>(R.id.nestedScrollView)
                    val inner = it.findViewById<NestedScrollView>(outputId)
                    assertEquals(outerY, outer.scrollY)
                    assertEquals(height, inner.height)
                    assertTrue(inner.scrollY > innerY)
                    assertFalse(inner.canScrollVertically(1))
                }
            }
        }
    }
}
