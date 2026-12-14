package com.example.ecm

import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.FileObserver
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.view.View
import android.view.inputmethod.InputMethodManager
import androidx.activity.result.contract.ActivityResultContracts
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AlertDialog
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.view.doOnLayout
import androidx.core.view.updatePadding
import androidx.core.widget.NestedScrollView
import com.google.android.material.appbar.AppBarLayout
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.google.android.material.button.MaterialButton
import com.google.android.material.checkbox.MaterialCheckBox
import com.google.android.material.textfield.TextInputEditText
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var outputTextEcm: TextView
    private lateinit var outputTextTune: TextView
    private lateinit var outputScrollEcm: NestedScrollView
    private lateinit var outputScrollTune: NestedScrollView
    private lateinit var tuneLiveProgress: TextView
    private lateinit var logPathEcm: TextView
    private lateinit var logPathTune: TextView
    private lateinit var perfText: TextView
    private lateinit var perfUpdated: TextView
    private lateinit var progressEcm: ProgressBar
    private lateinit var progressTune: ProgressBar
    private lateinit var scroll: NestedScrollView
    private lateinit var inputNExpr: TextInputEditText
    private lateinit var inputNPreset: AutoCompleteTextView
    private lateinit var inputB1: TextInputEditText
    private lateinit var inputB2: TextInputEditText
    private lateinit var inputGpuCurves: TextInputEditText
    private lateinit var inputDeviceIndex: TextInputEditText
    private lateinit var inputGpuCkpt: TextInputEditText
    private lateinit var inputSaveFile: TextInputEditText
    private lateinit var chkSaveAppend: MaterialCheckBox
    private lateinit var inputSigma: TextInputEditText
    private lateinit var inputEngine: AutoCompleteTextView
    private lateinit var batchOptions: NttBatchOptions
    private lateinit var inputNttType: AutoCompleteTextView
    private var edwardsNtt = false
    private var nttType = -1
    @Volatile private var stage1StopRequested = false
    private var activeStage1: Tab? = null
    private var queueRunning = false
    private var queueProgress = ""
    private var visibleTab = Tab.ECM
    private var exportFile: File? = null
    private lateinit var inputMulPath: AutoCompleteTextView
    private lateinit var inputSqrPath: AutoCompleteTextView
    private lateinit var inputAddPath: AutoCompleteTextView
    private lateinit var inputSubPath: AutoCompleteTextView
    private lateinit var inputSpecialMultPath: AutoCompleteTextView
    private lateinit var chkVerbose: MaterialCheckBox
    private lateinit var ecmAdvancedPanel: LinearLayout
    private lateinit var panelEcm: View
    private lateinit var panelTune: View
    private lateinit var tunePanel: TunePanel
    private lateinit var tuneProfileStatus: TextView
    private var busy = false
    private val stage1StopLock = Any()
    private lateinit var toolbar: MaterialToolbar
    private lateinit var logStore: RunLogStore
    private val perfExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val timeFormat = SimpleDateFormat("HH:mm:ss", Locale.getDefault())
    @Volatile
    private var perfSampleRunning = false

    private val perfRefreshRunnable = object : Runnable {
        override fun run() {
            refreshPerfStats()
            mainHandler.postDelayed(this, PERF_REFRESH_MS)
        }
    }

    private val settingsLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        refreshLogUi()
        if (result.resultCode == RESULT_OK) {
            recreate()
        }
    }

    private val worktodoFilePicker = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        worktodoFileAction {
            val text = requireNotNull(contentResolver.openInputStream(uri)).bufferedReader().use { it.readText() }
            worktodoQueue.append(text)
        }
    }

    private val exportWorktodo = registerForActivityResult(
        ActivityResultContracts.CreateDocument("text/plain"),
    ) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        worktodoFileAction {
            val text = worktodoQueue.snapshot().document.text
            requireNotNull(contentResolver.openOutputStream(uri, "wt")).bufferedWriter().use { it.write(text) }
        }
    }

    private val importStage1File = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@registerForActivityResult
        transferStage1File {
            val name = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { if (it.moveToFirst()) it.getString(0) else null }
            require(name != null && name == File(name).name && '\\' !in name && isStage1Data(name)) {
                "Choose a Stage 1 checkpoint, save or Stage 2 worktodo file"
            }
            val root = AppStoragePaths.openClCacheRoot(this)
            val destination = File(root, name)
            require(!destination.exists()) { "A file named $name already exists" }
            val partial = File.createTempFile("import-", ".tmp", root)
            try {
                contentResolver.openInputStream(uri)?.use { input ->
                    partial.outputStream().use { input.copyTo(it) }
                } ?: error("Cannot open $name")
                require(partial.renameTo(destination)) { "Cannot import $name" }
            } finally {
                partial.delete()
            }
            name
        }
    }

    private val exportStage1File = registerForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
        val file = exportFile.also { exportFile = null } ?: return@registerForActivityResult
        if (uri == null) return@registerForActivityResult
        transferStage1File {
            contentResolver.openOutputStream(uri)?.use { output ->
                file.inputStream().use { it.copyTo(output) }
            } ?: error("Cannot export ${file.name}")
            file.name
        }
    }

    private fun transferStage1File(tab: Tab = Tab.ECM, copy: () -> String) {
        setBusy(true, tab)
        workerExecutor.execute {
            val result = runCatching(copy)
            mainHandler.post {
                if (isDestroyed) return@post
                setBusy(false, tab)
                if (tab == Tab.TUNE) refreshTuneProfile()
                val message = result.fold(
                    { getString(R.string.stage1_file_copied, it) },
                    { it.message ?: it.javaClass.simpleName },
                )
                Toast.makeText(this, message, Toast.LENGTH_LONG).show()
            }
        }
    }

    private val tuneFile get() = File(AppStoragePaths.openClCacheRoot(this), "tune.toml")
    private val worktodoQueue by lazy {
        WorktodoQueue.open(File(AppStoragePaths.openClCacheRoot(this), "worktodo.txt"))
    }
    private val worktodoWatcher by lazy {
        object : FileObserver(
            AppStoragePaths.openClCacheRoot(this),
            CLOSE_WRITE or MOVED_TO or MOVED_FROM or DELETE,
        ) {
            override fun onEvent(event: Int, path: String?) {
                if (path == "worktodo.txt") mainHandler.post {
                    if (!isDestroyed) renderWorktodo()
                }
            }
        }
    }

    private val importTuneFile = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@registerForActivityResult
        if (tuneFile.exists()) {
            AlertDialog.Builder(this)
                .setTitle(R.string.tune_replace_title)
                .setMessage(R.string.tune_replace_message)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.tune_replace) { _, _ -> importTuneProfile(uri) }
                .show()
        } else {
            importTuneProfile(uri)
        }
    }

    private val exportTuneFile = registerForActivityResult(ActivityResultContracts.CreateDocument("application/toml")) { uri ->
        if (uri == null) return@registerForActivityResult
        transferStage1File(Tab.TUNE) {
            contentResolver.openOutputStream(uri)?.use { output ->
                tuneFile.inputStream().use { it.copyTo(output) }
            } ?: error(getString(R.string.tune_cannot_open))
            tuneFile.name
        }
    }

    private fun importTuneProfile(uri: Uri) {
        transferStage1File(Tab.TUNE) {
            val staging = File.createTempFile("tune-import-", ".toml", cacheDir)
            try {
                contentResolver.openInputStream(uri)?.use { input ->
                    staging.outputStream().use { output ->
                        val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
                        var total = 0L
                        while (true) {
                            val size = input.read(buffer)
                            if (size < 0) break
                            total += size
                            require(total <= 64L * 1024 * 1024) { getString(R.string.tune_profile_too_large) }
                            output.write(buffer, 0, size)
                        }
                    }
                } ?: error(getString(R.string.tune_cannot_open))
                nativeTuneProfile(staging.absolutePath)
                tuneFile.name
            } finally {
                staging.delete()
            }
        }
    }

    private fun isStage1Data(name: String) =
        name == "worktodo.stage2.txt" || name.endsWith(".save", true) ||
            (name.startsWith(".") && name.contains(".ckpt") && !name.endsWith(".lock"))

    private fun showStage1Files() {
        val actions = arrayOf(getString(R.string.stage1_import), getString(R.string.stage1_export))
        AlertDialog.Builder(this).setItems(actions) { _, action ->
            if (action == 0) {
                importStage1File.launch(arrayOf("*/*"))
            } else {
                val files = AppStoragePaths.openClCacheRoot(this).listFiles()
                    ?.filter { it.isFile && isStage1Data(it.name) }.orEmpty().sortedBy { it.name }
                if (files.isEmpty()) {
                    Toast.makeText(this, R.string.stage1_no_files, Toast.LENGTH_SHORT).show()
                } else {
                    AlertDialog.Builder(this).setItems(files.map { it.name }.toTypedArray()) { _, index ->
                        exportFile = files[index]
                        exportStage1File.launch(files[index].name)
                    }.show()
                }
            }
        }.show()
    }

    /**
     * Copy worktodo templates from APK assets to externalFilesDir on first launch.
     * Users can then modify these files via file manager or adb pull/push.
     */
    private fun ensureWorktodoTemplates() {
        val dir = getExternalFilesDir(null) ?: return
        val templates = listOf("worktodo_selftest.txt", "worktodo_benchmark.txt")
        for (name in templates) {
            val dest = File(dir, name)
            if (dest.exists()) continue
            try {
                assets.open(name).use { input ->
                    dest.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }
            } catch (_: Exception) {
                // Template file missing from assets — skip silently
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)
        setupWindowInsets()

        toolbar = findViewById(R.id.toolbar)
        setupToolbarMenu()
        panelEcm = findViewById(R.id.panel_ecm)
        panelTune = findViewById(R.id.panel_tune)

        logStore = RunLogStore(applicationContext)
        outputTextEcm = findViewById(R.id.output_ecm)
        outputTextTune = findViewById(R.id.output_tune)
        outputScrollEcm = findViewById(R.id.output_scroll_ecm)
        outputScrollTune = findViewById(R.id.output_scroll_tune)
        logPathEcm = findViewById(R.id.log_path_ecm)
        logPathTune = findViewById(R.id.log_path_tune)
        refreshLogUi()
        perfText = findViewById(R.id.perf_text)
        perfUpdated = findViewById(R.id.perf_updated)
        progressEcm = findViewById(R.id.progress_ecm)
        progressTune = findViewById(R.id.progress_tune)
        scroll = findViewById(R.id.nestedScrollView)
        inputNExpr = findViewById(R.id.input_n_expr)
        inputNPreset = findViewById(R.id.input_n_preset)
        inputB1 = findViewById(R.id.input_b1)
        inputB2 = findViewById(R.id.input_b2)
        inputGpuCurves = findViewById(R.id.input_gpu_curves)
        inputDeviceIndex = findViewById(R.id.input_device_index)
        inputGpuCkpt = findViewById(R.id.input_gpu_ckpt)
        inputSaveFile = findViewById(R.id.input_save_file)
        chkSaveAppend = findViewById(R.id.chk_save_append)
        inputSigma = findViewById(R.id.input_sigma)
        inputEngine = findViewById(R.id.input_ecm_engine)
        inputNttType = findViewById(R.id.input_ntt_type)
        batchOptions = NttBatchOptions(findViewById(R.id.ecm_batch_options), savedInstanceState?.getBundle("batchOptions"))
        inputMulPath = findViewById(R.id.input_mul_path)
        inputSqrPath = findViewById(R.id.input_sqr_path)
        inputAddPath = findViewById(R.id.input_add_path)
        inputSubPath = findViewById(R.id.input_sub_path)
        inputSpecialMultPath = findViewById(R.id.input_special_mult_path)
        chkVerbose = findViewById(R.id.chk_verbose)
        ecmAdvancedPanel = findViewById(R.id.ecm_advanced_panel)

        nativeInitAssets(assets, AppStoragePaths.openClCacheRoot(applicationContext).absolutePath)

        setupEcmPresets()
        setupEcmPathDropdowns()
        val engines = listOf(getString(R.string.engine_montgomery), getString(R.string.engine_edwards))
        val types = listOf(-1, 0, 1, 20, 71, 74)
        val typeLabels = types.map { if (it < 0) getString(R.string.ntt_type_automatic) else it.toString() }
        inputEngine.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, engines))
        inputNttType.setAdapter(ArrayAdapter(this, android.R.layout.simple_list_item_1, typeLabels))
        edwardsNtt = savedInstanceState?.getBoolean("edwardsNtt") ?: false
        nttType = savedInstanceState?.getInt("nttType", -1) ?: -1
        inputEngine.setText(engines[if (edwardsNtt) 1 else 0], false)
        inputNttType.setText(typeLabels[types.indexOf(nttType).coerceAtLeast(0)], false)
        showNttOptions()
        inputEngine.setOnItemClickListener { _, _, index, _ ->
            edwardsNtt = index == 1
            showNttOptions()
        }
        inputNttType.setOnItemClickListener { _, _, index, _ -> nttType = types[index] }
        findViewById<MaterialButton>(R.id.btn_stop_ecm).setOnClickListener {
            requestStage1Stop()
        }
        findViewById<MaterialButton>(R.id.btn_stage1_files).setOnClickListener { showStage1Files() }
        findViewById<MaterialButton>(R.id.btn_toggle_advanced).setOnClickListener {
            val show = ecmAdvancedPanel.visibility != View.VISIBLE
            ecmAdvancedPanel.visibility = if (show) View.VISIBLE else View.GONE
        }
        findViewById<View>(R.id.btn_worktodo).setOnClickListener { runWorktodo() }
        findViewById<View>(R.id.btn_stop_worktodo).setOnClickListener { requestStage1Stop() }
        findViewById<View>(R.id.btn_edit_worktodo).setOnClickListener { editWorktodo() }
        findViewById<View>(R.id.btn_import_worktodo).setOnClickListener {
            worktodoFilePicker.launch(arrayOf("*/*"))
        }
        findViewById<View>(R.id.btn_export_worktodo).setOnClickListener { exportWorktodo.launch("worktodo.txt") }
        findViewById<MaterialButton>(R.id.btn_run_ecm).setOnClickListener {
            runEcm()
        }

        findViewById<MaterialButton>(R.id.btn_probe).setOnClickListener {
            runNative(Tab.ECM, sessionHeader = "OpenCL probe") { nativeProbe(openClLoadError) }
        }
        findViewById<MaterialButton>(R.id.btn_short).setOnClickListener {
            runNative(Tab.ECM, sessionHeader = "OpenCL short test") { nativeShortTest() }
        }
        setupTunePanel(savedInstanceState?.getBundle("tunePanel"))
        setupBottomNav()
        val initialTab = if (savedInstanceState?.getBoolean("tuneTab") == true) Tab.TUNE else Tab.ECM
        if (initialTab == Tab.TUNE) findViewById<BottomNavigationView>(R.id.bottom_nav).selectedItemId = R.id.nav_tune
        showTab(initialTab)

        ensureWorktodoTemplates()
        scroll.post { preventInitialKeyboard() }
        runNative(Tab.ECM, sessionHeader = "OpenCL probe", showSavedToast = false) {
            nativeProbe(openClLoadError)
        }
    }

    private fun setupWindowInsets() {
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = true
        }

        val appBar = findViewById<AppBarLayout>(R.id.app_bar)
        val bottomNav = findViewById<BottomNavigationView>(R.id.bottom_nav)

        ViewCompat.setOnApplyWindowInsetsListener(appBar) { view, windowInsets ->
            val safeTop = windowInsets.getInsets(
                WindowInsetsCompat.Type.statusBars() or WindowInsetsCompat.Type.displayCutout(),
            ).top
            view.updatePadding(top = safeTop)
            windowInsets
        }

        ViewCompat.setOnApplyWindowInsetsListener(bottomNav) { view, windowInsets ->
            val safeBottom = windowInsets.getInsets(WindowInsetsCompat.Type.navigationBars()).bottom
            view.updatePadding(bottom = safeBottom)
            windowInsets
        }
    }

    private fun preventInitialKeyboard() {
        scroll.requestFocus()
        inputNExpr.clearFocus()
        inputNPreset.clearFocus()
        val imm = getSystemService(InputMethodManager::class.java)
        imm?.hideSoftInputFromWindow(scroll.windowToken, 0)
    }

    private fun outputFor(tab: Tab): TextView {
        return when (tab) {
            Tab.ECM -> outputTextEcm
            Tab.TUNE -> outputTextTune
        }
    }

    private fun outputScrollFor(tab: Tab): NestedScrollView =
        if (tab == Tab.ECM) outputScrollEcm else outputScrollTune

    private fun replaceOutput(tab: Tab, text: String) {
        outputFor(tab).text = text
        outputScrollFor(tab).scrollTo(0, 0)
    }

    private fun appendOutput(tab: Tab, text: String, tuneProgress: String? = null) {
        if (isDestroyed || (text.isEmpty() && tuneProgress == null)) return
        val viewport = outputScrollFor(tab)
        val follow = viewport.isShown && !viewport.canScrollVertically(1)
        val output = outputFor(tab)
        if (output.length() + text.length > 64 * 1024) {
            output.text = (output.text.toString() + text).takeLast(48 * 1024).substringAfter('\n')
        } else if (text.isNotEmpty()) {
            output.append(text)
        }
        if (tuneProgress != null) {
            tuneLiveProgress.text = tuneProgress
            tuneLiveProgress.visibility = if (tuneProgress.isEmpty()) View.GONE else View.VISIBLE
        }
        if (follow) viewport.doOnLayout { viewport.scrollTo(0, viewport.getChildAt(0).bottom) }
    }

    private fun channelFor(tab: Tab): RunLogStore.Channel {
        return when (tab) {
            Tab.ECM -> RunLogStore.Channel.ECM
            Tab.TUNE -> RunLogStore.Channel.TUNE
        }
    }

    private fun setupToolbarMenu() {
        toolbar.setOnMenuItemClickListener { item ->
            when (item.itemId) {
                R.id.action_settings -> {
                    settingsLauncher.launch(Intent(this, SettingsActivity::class.java))
                    true
                }
                R.id.action_about -> {
                    startActivity(Intent(this, AboutActivity::class.java))
                    true
                }
                else -> false
            }
        }
    }

    private fun refreshLogUi() {
        if (AppSettings.isLogToFileEnabled(this)) {
            logPathEcm.text = getString(
                R.string.log_path_label,
                logStore.displayPath(RunLogStore.Channel.ECM),
            )
            logPathTune.text = getString(
                R.string.log_path_label,
                logStore.displayPath(RunLogStore.Channel.TUNE),
            )
        } else {
            val disabled = getString(R.string.log_path_disabled)
            logPathEcm.text = disabled
            logPathTune.text = disabled
        }
    }

    private fun beginLoggedSession(tab: Tab, header: String? = null) {
        if (!AppSettings.isLogToFileEnabled(this)) {
            return
        }
        logStore.beginSession(channelFor(tab), header)
    }

    private fun appendToLog(tab: Tab, text: String) {
        if (text.isEmpty() || !AppSettings.isLogToFileEnabled(this)) {
            return
        }
        logStore.append(channelFor(tab), text)
    }

    private fun notifyLogSaved(tab: Tab) {
        if (!AppSettings.isLogSavedToastEnabled(this)) {
            return
        }
        val path = if (AppSettings.isLogToFileEnabled(this)) {
            logStore.displayPath(channelFor(tab))
        } else {
            getString(R.string.log_path_disabled)
        }
        Toast.makeText(this, getString(R.string.log_saved_toast, path), Toast.LENGTH_SHORT).show()
    }

    private enum class Tab {
        ECM,
        TUNE,
    }

    private fun setupBottomNav() {
        val bottomNav = findViewById<BottomNavigationView>(R.id.bottom_nav)
        bottomNav.setOnItemSelectedListener { item ->
            when (item.itemId) {
                R.id.nav_ecm -> {
                    showTab(Tab.ECM)
                    true
                }
                R.id.nav_tune -> {
                    showTab(Tab.TUNE)
                    true
                }
                else -> false
            }
        }
    }

    private fun showTab(tab: Tab) {
        visibleTab = tab
        when (tab) {
            Tab.ECM -> {
                panelEcm.visibility = View.VISIBLE
                panelTune.visibility = View.GONE
                toolbar.subtitle = getString(R.string.subtitle_ecm)
            }
            Tab.TUNE -> {
                panelEcm.visibility = View.GONE
                panelTune.visibility = View.VISIBLE
                toolbar.subtitle = getString(R.string.subtitle_tune)
            }
        }
        findViewById<View>(R.id.tune_actions).visibility = if (tab == Tab.TUNE) View.VISIBLE else View.GONE
        scroll.post { scroll.scrollTo(0, 0) }
    }

    override fun onResume() {
        super.onResume()
        worktodoWatcher.startWatching()
        renderWorktodo()
        mainHandler.removeCallbacks(perfRefreshRunnable)
        refreshPerfStats()
        mainHandler.postDelayed(perfRefreshRunnable, PERF_REFRESH_MS)
    }

    override fun onPause() {
        worktodoWatcher.stopWatching()
        mainHandler.removeCallbacks(perfRefreshRunnable)
        super.onPause()
    }

    private fun refreshPerfStats() {
        if (perfSampleRunning) {
            return
        }
        perfSampleRunning = true
        perfExecutor.execute {
            try {
                val snapshot = DevicePerfMonitor.sample(applicationContext)
                val body = DevicePerfMonitor.format(snapshot)
                val stamp = getString(R.string.perf_updated, timeFormat.format(Date()))
                runOnUiThread {
                    perfText.text = body
                    perfUpdated.text = stamp
                }
            } finally {
                perfSampleRunning = false
            }
        }
    }

    private fun setupEcmPathDropdowns() {
        bindJniPathDropdown(inputMulPath) { nativeListMulPaths() }
        bindJniPathDropdown(inputSqrPath) { nativeListSqrPaths() }
        bindJniPathDropdown(inputAddPath) { nativeListAddPaths() }
        bindJniPathDropdown(inputSubPath) { nativeListSubPaths() }
        bindJniPathDropdown(inputSpecialMultPath) { nativeListSpecialMultPaths() }
    }

    private fun bindJniPathDropdown(
        dropdown: AutoCompleteTextView,
        defaultIndex: Int = 0,
        listFn: () -> String,
    ) {
        val raw = listFn()
        val items = raw.split('\n').filter { it.isNotEmpty() }
        dropdown.setAdapter(
            ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, items),
        )
        dropdown.threshold = 0
        if (items.isNotEmpty()) {
            dropdown.setText(items[defaultIndex], false)
        }
        dropdown.setOnClickListener { dropdown.showDropDown() }
        dropdown.setOnFocusChangeListener { _, hasFocus ->
            if (hasFocus) {
                dropdown.showDropDown()
            }
        }
    }

    private fun selectedPathValue(dropdown: AutoCompleteTextView): String {
        val text = dropdown.text?.toString()?.trim().orEmpty()
        return if (text == "auto" || text.isEmpty()) "" else text
    }

    private fun pathArgForNative(value: String): String {
        return when (value) {
            "", "auto" -> ""
            else -> value
        }
    }

    private fun setupEcmPresets() {
        val presets = resources.getStringArray(R.array.ecm_n_presets)
        val adapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, presets)
        inputNPreset.setAdapter(adapter)
        inputNPreset.setText(presets[0], false)
        inputNPreset.setOnItemClickListener { _, _, position, _ ->
            if (position < presets.size - 1) {
                inputNExpr.setText(presets[position])
            }
        }
    }

    private fun parseNonNegativeInt(edit: TextInputEditText, fallback: Int): Int? {
        val raw = edit.text?.toString()?.trim().orEmpty()
        if (raw.isEmpty()) return fallback
        val value = raw.toIntOrNull() ?: return null
        return if (value >= 0) value else null
    }

    private fun parseDoubleField(edit: TextInputEditText, fallback: Double, allowZero: Boolean): Double? {
        val raw = edit.text?.toString()?.trim().orEmpty()
        if (raw.isEmpty()) return fallback
        val value = raw.toDoubleOrNull() ?: return null
        return if (value > 0.0 || (allowZero && value >= 0.0)) value else null
    }

    private fun beginStage1(tab: Tab = Tab.ECM) {
        synchronized(stage1StopLock) { stage1StopRequested = false }
        activeStage1 = tab
        setBusy(true, tab)
    }

    private fun syncStage1Stop() = synchronized(stage1StopLock) {
        nativeSetStop(stage1StopRequested)
    }

    private fun requestStage1Stop() {
        synchronized(stage1StopLock) {
            stage1StopRequested = true
            nativeSetStop(true)
        }
        updateStopButtons()
    }

    private fun updateStopButtons() {
        findViewById<View>(R.id.btn_run_tune).visibility =
            if (activeStage1 == Tab.TUNE) View.GONE else View.VISIBLE
        for ((id, tab) in listOf(R.id.btn_stop_ecm to Tab.ECM, R.id.btn_stop_tune to Tab.TUNE)) {
            val stop = findViewById<View>(id)
            stop.visibility = if (activeStage1 == tab && !(tab == Tab.ECM && queueRunning)) View.VISIBLE else View.GONE
            stop.isEnabled = activeStage1 == tab && !stage1StopRequested
        }
        findViewById<View>(R.id.btn_stop_worktodo).apply {
            visibility = if (queueRunning) View.VISIBLE else View.GONE
            isEnabled = queueRunning && !stage1StopRequested
        }
        if (queueRunning) renderWorktodo()
        findViewById<MaterialButton>(R.id.btn_stop_tune).setText(
            if (stage1StopRequested) R.string.tune_stop_pending else R.string.tune_stop,
        )
    }

    private fun setupTunePanel(saved: Bundle?) {
        tunePanel = TunePanel(panelTune, saved)
        tuneProfileStatus = findViewById(R.id.tune_profile_status)
        tuneLiveProgress = findViewById(R.id.tune_live_progress)
        findViewById<View>(R.id.btn_run_tune).setOnClickListener { runTune() }
        findViewById<View>(R.id.btn_stop_tune).setOnClickListener { requestStage1Stop() }
        findViewById<View>(R.id.btn_import_tune).setOnClickListener { importTuneFile.launch(arrayOf("*/*")) }
        findViewById<View>(R.id.btn_export_tune).setOnClickListener { exportTuneFile.launch(tuneFile.name) }
        refreshTuneProfile()
    }

    private fun updateTuneExportButton() {
        findViewById<View>(R.id.btn_export_tune).isEnabled = !busy && tuneFile.isFile
    }

    private fun refreshTuneProfile() {
        workerExecutor.execute {
            val message = try {
                val rows = nativeTuneProfile(null)
                when (rows) {
                    -1L -> getString(R.string.tune_profile_missing)
                    0L -> getString(R.string.tune_profile_empty)
                    else -> getString(R.string.tune_profile_rows, rows)
                }
            } catch (e: IllegalArgumentException) {
                getString(R.string.tune_profile_error, e.message.orEmpty())
            }
            mainHandler.post {
                if (isDestroyed) return@post
                tuneProfileStatus.text = message
                updateTuneExportButton()
            }
        }
    }

    private fun runTune() {
        val request = tunePanel.request(showErrors = true) ?: return
        beginStage1(Tab.TUNE)
        preventInitialKeyboard()
        replaceOutput(Tab.TUNE, "")
        val pending = StringBuilder()
        var pendingProgress: String? = null
        val flush = Runnable {
            val (text, progress) = synchronized(pending) {
                (pending.toString() to pendingProgress).also {
                    pending.setLength(0)
                    pendingProgress = null
                }
            }
            appendOutput(Tab.TUNE, text, progress)
        }
        val callback = EcmLogCallback { line ->
            // A carriage return marks progress that replaces the current status instead of entering the log.
            val isProgress = line.startsWith('\r')
            synchronized(pending) {
                if (pending.isEmpty() && pendingProgress == null) mainHandler.postDelayed(flush, 40)
                if (isProgress) pendingProgress = line.drop(1).trimEnd()
                else pending.append(line)
            }
            if (!isProgress) runCatching { appendToLog(Tab.TUNE, line) }
        }
        workerExecutor.execute {
            syncStage1Stop()
            runCatching { beginLoggedSession(Tab.TUNE) }
            val result = nativeRunTune(request.spec, request.b1.toDouble(), request.device, callback)
            runCatching { appendToLog(Tab.TUNE, result) }
            mainHandler.post {
                if (isDestroyed) return@post
                mainHandler.removeCallbacks(flush)
                flush.run()
                appendOutput(Tab.TUNE, result, tuneProgress = "")
                setBusy(false, Tab.TUNE)
                refreshTuneProfile()
            }
        }
    }

    private fun runEcm() {
        val nExpr = inputNExpr.text?.toString()?.trim().orEmpty()
        if (nExpr.isEmpty()) {
            Toast.makeText(this, R.string.toast_ecm_invalid, Toast.LENGTH_SHORT).show()
            return
        }
        val b1 = parseDoubleField(inputB1, 2000.0, allowZero = false) ?: run {
            toastInvalid()
            return
        }
        val b2 = parseDoubleField(inputB2, 0.0, allowZero = true) ?: run {
            toastInvalid()
            return
        }
        val gpuCurves = parsePositiveInt(inputGpuCurves, 64) ?: run {
            toastInvalid()
            return
        }
        val deviceIndex = parseNonNegativeInt(inputDeviceIndex, 0) ?: run {
            toastInvalid()
            return
        }
        val gpuCkpt = parseDoubleField(inputGpuCkpt, 600.0, allowZero = true) ?: run {
            toastInvalid()
            return
        }

        val batchArgs = if (edwardsNtt) batchOptions.arguments(true) ?: return else ""
        beginStage1()
        replaceOutput(Tab.ECM, "")
        val saveFile = inputSaveFile.text?.toString()?.trim().orEmpty()
        val sessionHeader = buildString {
            val engine = if (edwardsNtt) "Edwards NTT" else "Montgomery PARAM3"
            append("ECM $engine N=$nExpr B1=$b1 B2=$b2 gpucurves=$gpuCurves device=$deviceIndex")
            if (chkVerbose.isChecked) append(" -v")
            if (saveFile.isNotEmpty()) {
                append(if (chkSaveAppend.isChecked) " -savea " else " -save ")
                append(saveFile)
            }
        }
        val logCallback = EcmLogCallback { line ->
            appendToLog(Tab.ECM, line)
            mainHandler.post {
                appendOutput(Tab.ECM, line)
            }
        }
        workerExecutor.execute {
            syncStage1Stop()
            beginLoggedSession(Tab.ECM, sessionHeader)
            val tail = try {
                nativeRunEcm(
                    nExpr,
                    b1,
                    b2,
                    gpuCurves,
                    deviceIndex,
                    chkVerbose.isChecked,
                    gpuCkpt,
                    inputSigma.text?.toString()?.trim().orEmpty(),
                    pathArgForNative(selectedPathValue(inputMulPath)),
                    pathArgForNative(selectedPathValue(inputSqrPath)),
                    pathArgForNative(selectedPathValue(inputAddPath)),
                    pathArgForNative(selectedPathValue(inputSubPath)),
                    pathArgForNative(selectedPathValue(inputSpecialMultPath)),
                    saveFile,
                    chkSaveAppend.isChecked,
                    edwardsNtt, nttType, batchArgs, "",
                    logCallback,
                )
            } catch (e: Exception) {
                "Error: ${e.message}\n"
            }
            runOnUiThread {
                if (tail.isNotEmpty()) {
                    appendOutput(Tab.ECM, tail)
                    appendToLog(Tab.ECM, tail)
                }
                setBusy(false, Tab.ECM)
                if (AppSettings.isLogSavedToastEnabled(this)) {
                    notifyLogSaved(Tab.ECM)
                }
            }
        }
    }


    private fun worktodoError(error: Throwable) {
        Toast.makeText(this, getString(R.string.worktodo_error, error.message.orEmpty()), Toast.LENGTH_LONG).show()
    }

    private fun worktodoFileAction(action: () -> Unit) {
        worktodoFileExecutor.execute {
            val result = runCatching(action)
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                result.onFailure(::worktodoError)
                renderWorktodo()
            }
        }
    }

    private fun renderWorktodo() {
        val status = findViewById<TextView>(R.id.worktodo_status)
        val preview = findViewById<TextView>(R.id.worktodo_preview)
        val run = findViewById<View>(R.id.btn_worktodo)
        val snapshot = runCatching { worktodoQueue.snapshot() }.getOrElse {
            status.text = getString(R.string.worktodo_error, it.message.orEmpty())
            preview.text = ""
            run.isEnabled = false
            return
        }
        val tasks = snapshot.document.tasks
        val active = snapshot.active
        val pending = if (active?.sameAssignment(tasks.firstOrNull()) == true) tasks.drop(1) else tasks
        status.text = when {
            queueRunning && stage1StopRequested -> getString(R.string.worktodo_stopping)
            active != null -> getString(R.string.worktodo_active, pending.size)
            pending.isEmpty() -> getString(R.string.worktodo_empty)
            else -> getString(R.string.worktodo_pending, pending.size)
        }
        preview.text = buildString {
            if (active != null) {
                append("▶ ").appendLine(active.command)
                if (queueProgress.isNotEmpty()) appendLine(queueProgress)
            }
            for (task in pending.take(5)) append(' ').appendLine(task.command)
            if (pending.size > 5) append(getString(R.string.worktodo_more, pending.size - 5))
        }.trimEnd()
        run.visibility = if (queueRunning) View.GONE else View.VISIBLE
        run.isEnabled = !busy && active == null && pending.isNotEmpty()
        findViewById<View>(R.id.btn_export_worktodo).isEnabled = snapshot.document.text.isNotBlank()
    }

    private fun editWorktodo() {
        val original = runCatching { worktodoQueue.snapshot().document.text }.getOrElse {
            worktodoError(it)
            return
        }
        val editor = EditText(this).apply {
            setText(original)
            setHint(R.string.worktodo_edit_hint)
            gravity = android.view.Gravity.TOP or android.view.Gravity.START
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            typeface = android.graphics.Typeface.MONOSPACE
            minLines = 6
            maxLines = 14
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.worktodo_title)
            .setView(editor)
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.worktodo_save, null)
            .show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            runCatching { worktodoQueue.save(original, editor.text.toString()) }
                .onSuccess {
                    renderWorktodo()
                    dialog.dismiss()
                }
                .onFailure(::worktodoError)
        }
    }

    private fun runWorktodo() {
        val snapshot = runCatching { worktodoQueue.snapshot() }.getOrElse {
            worktodoError(it)
            return
        }
        if (snapshot.active != null || snapshot.document.tasks.isEmpty()) return
        val device = parseNonNegativeInt(inputDeviceIndex, 0) ?: return toastInvalid()
        val ckpt = parseDoubleField(inputGpuCkpt, 600.0, allowZero = true) ?: return toastInvalid()
        val selectedNttType = nttType
        val needsNtt = snapshot.document.tasks.any {
            it.desktop || WorktodoLine.parse(it.command, it.expected)?.edwards == true
        }
        val batchArgs = if (needsNtt) batchOptions.arguments(true) ?: return toastInvalid() else ""
        val verbose = chkVerbose.isChecked
        val selftest = snapshot.document.selftest
        val benchmark = snapshot.document.benchmark
        val channel = when {
            selftest -> RunLogStore.Channel.WORKTODO_SELFTEST
            benchmark -> RunLogStore.Channel.WORKTODO_BENCHMARK
            else -> RunLogStore.Channel.ECM
        }
        queueRunning = true
        beginStage1()
        replaceOutput(Tab.ECM, "")
        val pending = StringBuilder()
        var progress: String? = null
        val flush = Runnable {
            val (text, latest) = synchronized(pending) {
                (pending.toString() to progress).also {
                    pending.setLength(0)
                    progress = null
                }
            }
            if (!isDestroyed) {
                appendOutput(Tab.ECM, text)
                if (queueRunning && latest != null) {
                    queueProgress = latest
                    renderWorktodo()
                }
            }
        }
        fun publish(text: String, latest: String? = null) {
            synchronized(pending) {
                if (pending.isEmpty() && progress == null) mainHandler.postDelayed(flush, 100)
                pending.append(text)
                if (latest != null) progress = latest
            }
            if (text.isNotEmpty() && AppSettings.isLogToFileEnabled(this)) {
                runCatching { logStore.append(channel, text) }
            }
        }
        workerExecutor.execute {
            syncStage1Stop()
            if (AppSettings.isLogToFileEnabled(this)) {
                runCatching { logStore.beginSession(channel, "=== Worktodo: worktodo.txt · Worker #1 ===") }
            }
            var completed = 0
            var rejected = 0
            try {
                while (!stage1StopRequested) {
                    val task = worktodoQueue.claim() ?: break
                    var advance = false
                    var invalid = false
                    try {
                        runOnUiThread {
                            queueProgress = ""
                            renderWorktodo()
                        }
                        publish("START: ${task.command}\n")
                        val line = if (task.desktop) null else WorktodoLine.parse(task.command, task.expected)
                        if (!task.desktop && line == null) {
                            publish("# ERROR ${task.command}\n")
                            invalid = true
                            advance = true
                            rejected++
                            continue
                        }
                        var factor: String? = null
                        val callback = EcmLogCallback { output ->
                            if (selftest) {
                                val match = WORKTODO_FACTOR.find(output)
                                if (match != null) factor = match.groupValues[1]
                            }
                            val columns = output.substringAfter("stage1_ntt_progress:", "")
                            val latest = columns.takeIf(String::isNotBlank)?.trim()
                            val display = when {
                                !selftest && !benchmark -> output
                                "gputime=" in output || "ERROR" in output || (selftest && "factor[" in output) -> output
                                else -> ""
                            }
                            if (display.isNotEmpty() || latest != null) publish(display, latest)
                        }
                        val tail = nativeRunEcm(
                            line?.nExpr.orEmpty(), line?.b1 ?: 0.0, line?.b2 ?: 0.0, line?.gpuCurves ?: 0,
                            line?.deviceIndex ?: device, verbose || line?.verbose == true, ckpt, line?.sigma.orEmpty(),
                            line?.mulPath.orEmpty(), line?.sqrPath.orEmpty(), line?.addPath.orEmpty(),
                            line?.subPath.orEmpty(), line?.specialMultPath.orEmpty(),
                            line?.saveFile.orEmpty(), line?.saveAppend ?: false,
                            line?.edwards ?: true, selectedNttType, batchArgs, if (task.desktop) task.command else "", callback,
                        )
                        publish(tail)
                        when (tail.lineSequence().lastOrNull { it.startsWith("RESULT: ") }) {
                            "RESULT: INVALID WORKTODO" -> {
                                advance = true
                                invalid = true
                                rejected++
                            }
                            "RESULT: OK" -> {
                                val expected = line?.expectedFactor.orEmpty()
                                invalid = selftest && expected.isNotEmpty() && factor != expected
                                if (invalid) {
                                    publish("FAIL expected=$expected got=${factor ?: "(none)"}\n")
                                    rejected++
                                } else {
                                    if (selftest && expected.isNotEmpty()) publish("PASS\n")
                                    completed++
                                }
                                advance = true
                            }
                            else -> break
                        }
                    } finally {
                        worktodoQueue.finish(task, advance, invalid)
                        runOnUiThread {
                            queueProgress = ""
                            renderWorktodo()
                        }
                    }
                }
            } catch (error: Exception) {
                publish("ERROR: ${error.message}\n")
            }
            publish("Worktodo: $completed completed, $rejected rejected\n")
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                mainHandler.removeCallbacks(flush)
                flush.run()
                queueRunning = false
                queueProgress = ""
                setBusy(false, Tab.ECM)
            }
        }
    }

    private fun parsePositiveInt(edit: TextInputEditText, fallback: Int): Int? {
        val raw = edit.text?.toString()?.trim().orEmpty()
        if (raw.isEmpty()) return fallback
        val value = raw.toIntOrNull() ?: return null
        return if (value > 0) value else null
    }

    private fun toastInvalid() {
        Toast.makeText(this, R.string.invalid_params, Toast.LENGTH_SHORT).show()
    }

    private fun runNative(
        tab: Tab,
        sessionHeader: String? = null,
        showSavedToast: Boolean = true,
        block: () -> String,
    ) {
        setBusy(true, tab)
        workerExecutor.execute {
            beginLoggedSession(tab, sessionHeader)
            val result = try {
                block()
            } catch (e: Exception) {
                "Error: ${e.message}"
            }
            appendToLog(tab, result)
            if (!result.endsWith("\n")) {
                appendToLog(tab, "\n")
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                replaceOutput(tab, result)
                setBusy(false, tab)
                if (showSavedToast && AppSettings.isLogSavedToastEnabled(this)) {
                    notifyLogSaved(tab)
                }
            }
        }
    }

    private fun setBusy(busy: Boolean, tab: Tab) {
        this.busy = busy
        if (!busy) activeStage1 = null
        updateStopButtons()
        tunePanel.setEnabled(!busy)
        findViewById<View>(R.id.btn_run_tune).isEnabled = !busy
        findViewById<View>(R.id.btn_import_tune).isEnabled = !busy
        updateTuneExportButton()
        findViewById<View>(R.id.btn_stage1_files).isEnabled = !busy
        renderWorktodo()
        inputEngine.isEnabled = !busy
        batchOptions.setEnabled(!busy)
        inputNttType.isEnabled = !busy
        when (tab) {
            Tab.ECM -> progressEcm.visibility = if (busy) View.VISIBLE else View.INVISIBLE
            Tab.TUNE -> progressTune.visibility = if (busy) View.VISIBLE else View.INVISIBLE
        }
        findViewById<MaterialButton>(R.id.btn_probe).isEnabled = !busy
        findViewById<MaterialButton>(R.id.btn_short).isEnabled = !busy
        findViewById<MaterialButton>(R.id.btn_run_ecm).isEnabled = !busy
        inputNExpr.isEnabled = !busy
        inputNPreset.isEnabled = !busy
        inputB1.isEnabled = !busy
        inputB2.isEnabled = !busy
        inputGpuCurves.isEnabled = !busy
        inputDeviceIndex.isEnabled = !busy
        inputGpuCkpt.isEnabled = !busy
        inputSigma.isEnabled = !busy
        inputMulPath.isEnabled = !busy
        inputSqrPath.isEnabled = !busy
        inputAddPath.isEnabled = !busy
        inputSubPath.isEnabled = !busy
        inputSpecialMultPath.isEnabled = !busy
        chkVerbose.isEnabled = !busy
    }

    private fun showNttOptions() {
        val visibility = if (edwardsNtt) View.VISIBLE else View.GONE
        findViewById<View>(R.id.ecm_batch_options).visibility = visibility
        findViewById<View>(R.id.ntt_type_layout).visibility = visibility
    }

    override fun onSaveInstanceState(state: Bundle) {
        super.onSaveInstanceState(state)
        state.putBoolean("edwardsNtt", edwardsNtt)
        state.putBundle("batchOptions", batchOptions.saveState())
        state.putInt("nttType", nttType)
        state.putBoolean("tuneTab", visibleTab == Tab.TUNE)
        state.putBundle("tunePanel", tunePanel.saveState())
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(perfRefreshRunnable)
        if (activeStage1 != null) requestStage1Stop()
        perfExecutor.shutdownNow()
        super.onDestroy()
    }

    private external fun nativeInitAssets(
        assetManager: android.content.res.AssetManager,
        cacheDir: String,
    )
    private external fun nativeProbe(openClLoadError: String?): String
    private external fun nativeShortTest(): String
    private external fun nativeListMulPaths(): String
    private external fun nativeListSqrPaths(): String
    private external fun nativeListAddPaths(): String
    private external fun nativeListSubPaths(): String
    private external fun nativeListSpecialMultPaths(): String
    private external fun nativeRunEcm(
        nExpr: String,
        b1: Double,
        b2: Double,
        gpuCurves: Int,
        deviceIndex: Int,
        verbose: Boolean,
        gpuCkptSec: Double,
        sigma: String,
        mulPath: String,
        sqrPath: String,
        addPath: String,
        subPath: String,
        specialMultPath: String,
        saveFile: String,
        saveAppend: Boolean,
        edwardsNtt: Boolean,
        nttType: Int,
        batchOptions: String,
        worktodo: String,
        logCallback: EcmLogCallback?,
    ): String
    private external fun nativeSetStop(stop: Boolean)
    private external fun nativeRunTune(
        spec: String, b1: Double, device: Int, callback: EcmLogCallback?,
    ): String
    private external fun nativeTuneProfile(importPath: String?): Long

    companion object {
        private const val PERF_REFRESH_MS = 1500L
        private val workerExecutor = Executors.newSingleThreadExecutor()
        private val worktodoFileExecutor = Executors.newSingleThreadExecutor()
        private val WORKTODO_FACTOR = Regex("""factor\[\d+\]\s*=\s*(\d+)""")

        @JvmField
        var openClLoadError: String? = null

        init {
            try {
                System.loadLibrary("OpenCL")
            } catch (e: UnsatisfiedLinkError) {
                openClLoadError = e.message
            }
            System.loadLibrary("ecm")
        }
    }
}
