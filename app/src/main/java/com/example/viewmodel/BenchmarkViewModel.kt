package com.example.viewmodel

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.engine.AccuracyMetrics
import com.example.engine.DeviceHardwareInfo
import com.example.engine.DownloadableModelSpec
import com.example.engine.EnginePath
import com.example.engine.HardwareInspector
import com.example.engine.LlmBackendOption
import com.example.engine.ModelCatalog
import com.example.engine.NativeEngine
import com.example.engine.NativeHardwareCaps
import com.example.engine.QuantFormat
import com.example.engine.RealLlmRuntime
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong

enum class BenchmarkPhase(val label: String) {
    IDLE("READY"),
    DRAM_ROOFLINE("MEASURING DRAM ROOFLINE"),
    PREFILL("RUNNING 4x8 TILED PREFILL"),
    DECODE("STREAMING 4-ROW 4-BIT DECODE"),
    AB_COMPARE("RUNNING CUSTOM vs STOCK MNN A/B"),
    COMPLETE("PROOF COMPLETE")
}

data class AbComparisonResult(
    val customQ4DecodeTps: Double,
    val stockMnnDecodeTps: Double,
    val customQ8DecodeTps: Double,
    val customQ4PrefillTps: Double,
    val stockMnnPrefillTps: Double,
    val customQ8PrefillTps: Double,
    val customQ4BwGBs: Double,
    val stockMnnBwGBs: Double,
    val customQ4Gops: Double,
    val stockMnnGops: Double,
    val decodeSpeedupVsMnn: Double,
    val prefillSpeedupVsMnn: Double,
    val q4VsQ8DecodeGain: Double
)

data class ChatMessage(
    val id: Long,
    val isUser: Boolean,
    val text: String,
    val ttftMs: Double? = null,
    val decodeTps: Double? = null,
    val outputTokens: Int = 0,
    val isStreaming: Boolean = false,
    val backendLabel: String? = null
)

data class ModelDownloadState(
    val isDownloading: Boolean = false,
    val activeModelId: String? = null,
    val downloadedMb: Double = 0.0,
    val totalMb: Double = 0.0,
    val progress: Float = 0f,
    val statusText: String? = null
)

data class BenchmarkUiState(
    val hardware: DeviceHardwareInfo? = null,
    val nativeCaps: NativeHardwareCaps? = null,
    val accuracy: AccuracyMetrics? = null,
    // Native C++ benchmark config
    val selectedQuant: QuantFormat = QuantFormat.Q4_0,
    val selectedPath: EnginePath = EnginePath.CUSTOM_FUSED,
    val threadCount: Int = 4,
    val prefillBatchTokens: Int = 64,
    val usePrefetch: Boolean = true,
    val arenaMb: Int = 48,
    val phase: BenchmarkPhase = BenchmarkPhase.IDLE,
    val isRunning: Boolean = false,
    val progress: Float = 0f,
    // Native C++ live telemetry
    val dramRooflineGBs: Double = 0.0,
    val theoreticalQ4DecodeCapTps: Double = 0.0,
    val livePrefillTps: Double = 0.0,
    val livePrefillMs: Double = 0.0,
    val livePrefillGops: Double = 0.0,
    val livePrefillReuse: Double = 0.0,
    val liveDecodeTps: Double = 0.0,
    val avgDecodeTps: Double = 0.0,
    val peakDecodeTps: Double = 0.0,
    val liveDecodeMs: Double = 0.0,
    val liveDecodeBwGBs: Double = 0.0,
    val liveDecodeGops: Double = 0.0,
    val tokensGenerated: Int = 0,
    val totalTokensTarget: Int = 20,
    val decodeHistoryTps: List<Double> = emptyList(),
    val abResult: AbComparisonResult? = null,
    val consoleLines: List<String> = emptyList(),
    // REAL On-Device LiteRT-LM Chat State
    val selectedBackend: LlmBackendOption = LlmBackendOption.CPU,
    val downloadedFileNames: Set<String> = emptySet(),
    val loadedModelName: String? = null,
    val isInitializingModel: Boolean = false,
    val modelInitTimeMs: Long? = null,
    val modelError: String? = null,
    val downloadState: ModelDownloadState = ModelDownloadState(),
    val isChatGenerating: Boolean = false,
    val lastRealTtftMs: Double? = null,
    val lastRealDecodeTps: Double? = null,
    val chatMessages: List<ChatMessage> = emptyList()
)

class BenchmarkViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(BenchmarkUiState())
    val uiState: StateFlow<BenchmarkUiState> = _uiState.asStateFlow()

    private val realLlm = RealLlmRuntime(application)
    private val msgIdCounter = AtomicLong(1L)
    private var benchJob: Job? = null
    private var downloadJob: Job? = null
    private var chatJob: Job? = null

    init {
        initializeHardwareProbe()
        refreshDownloadedModels()
    }

    private fun initializeHardwareProbe() {
        viewModelScope.launch {
            val (hw, caps, acc) = withContext(Dispatchers.Default) {
                val h = HardwareInspector.inspect(getApplication())
                val c = NativeEngine.getHardwareCaps()
                val a = NativeEngine.verifyQuantAccuracy()
                Triple(h, c, a)
            }
            val recommendedThreads = hw.bigCoreCount.coerceIn(1, hw.totalCores)
            val bootLogs = buildList {
                add("================================================")
                add("qwen4-engine v2.0 | I8MM + SDOT + 4x8 Tile + Pool")
                add("================================================")
                add("SOC    : ${hw.socName} (${hw.deviceModel})")
                add("CPU    : ${hw.topologySummary} | ABI=${caps.arch}")
                add("KERNEL : ${caps.activeKernelName}")
                add("RAM    : ${hw.availRamMb} MiB free / ${hw.totalRamMb} MiB total")
                add("VERIFY : Q4_0 vs FP32 cosine=${"%.5f".format(acc.q4CosineSimilarity)} | maxErr=${"%.4f".format(acc.q4MaxAbsError)}")
                add("qwen4> Ready for real on-device Qwen chat & native silicon proofs.")
            }

            _uiState.update {
                it.copy(
                    hardware = hw,
                    nativeCaps = caps,
                    accuracy = acc,
                    threadCount = recommendedThreads,
                    consoleLines = bootLogs
                )
            }
        }
    }

    private fun refreshDownloadedModels() {
        viewModelScope.launch(Dispatchers.IO) {
            val files = realLlm.listDownloadedModels()
            _uiState.update {
                it.copy(downloadedFileNames = files.map { f -> f.name }.toSet())
            }
            // Auto-load Qwen3-0.6B 4-bit if already downloaded on device
            if (!realLlm.isReady() && files.isNotEmpty()) {
                val preferred = files.firstOrNull { it.name.contains("wi4", ignoreCase = true) } ?: files.first()
                loadModelFile(preferred, _uiState.value.selectedBackend)
            }
        }
    }

    fun selectBackend(backend: LlmBackendOption) {
        if (_uiState.value.isChatGenerating || _uiState.value.isInitializingModel) return
        _uiState.update { it.copy(selectedBackend = backend, modelError = null) }
        val currentPath = realLlm.loadedModelPath
        if (currentPath != null) {
            val file = File(currentPath)
            if (file.exists()) {
                viewModelScope.launch { loadModelFile(file, backend) }
            }
        }
    }

    fun downloadAndLoadModel(spec: DownloadableModelSpec) {
        if (_uiState.value.downloadState.isDownloading || _uiState.value.isInitializingModel) return
        val existing = realLlm.getDownloadedFile(spec)
        if (existing != null) {
            viewModelScope.launch { loadModelFile(existing, _uiState.value.selectedBackend) }
            return
        }

        downloadJob?.cancel()
        downloadJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    modelError = null,
                    downloadState = ModelDownloadState(
                        isDownloading = true,
                        activeModelId = spec.id,
                        totalMb = spec.approxSizeMb.toDouble(),
                        statusText = "Connecting to HuggingFace…"
                    )
                )
            }
            try {
                val downloaded = realLlm.downloadModel(spec) { doneBytes, totalBytes ->
                    val dMb = doneBytes / (1024.0 * 1024.0)
                    val tMb = totalBytes / (1024.0 * 1024.0)
                    val p = if (totalBytes > 0) (doneBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
                    _uiState.update { s ->
                        s.copy(
                            downloadState = s.downloadState.copy(
                                downloadedMb = dMb,
                                totalMb = tMb,
                                progress = p,
                                statusText = "Downloading ${spec.displayName}: ${"%.1f".format(dMb)} / ${"%.0f".format(tMb)} MB"
                            )
                        )
                    }
                }
                _uiState.update {
                    it.copy(
                        downloadState = ModelDownloadState(),
                        downloadedFileNames = it.downloadedFileNames + downloaded.name
                    )
                }
                loadModelFile(downloaded, _uiState.value.selectedBackend)
            } catch (e: kotlinx.coroutines.CancellationException) {
                _uiState.update { it.copy(downloadState = ModelDownloadState()) }
                throw e
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        downloadState = ModelDownloadState(),
                        modelError = "Download failed: ${t.message ?: "Check internet connection"}"
                    )
                }
            }
        }
    }

    fun cancelDownload() {
        downloadJob?.cancel()
        downloadJob = null
        _uiState.update { it.copy(downloadState = ModelDownloadState()) }
    }

    fun importLocalModel(uri: Uri) {
        if (_uiState.value.downloadState.isDownloading || _uiState.value.isInitializingModel) return
        downloadJob?.cancel()
        downloadJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    modelError = null,
                    downloadState = ModelDownloadState(
                        isDownloading = true,
                        activeModelId = "local",
                        statusText = "Importing local .litertlm model…"
                    )
                )
            }
            try {
                val file = realLlm.importLocalModelUri(uri) { copied, total ->
                    val cMb = copied / (1024.0 * 1024.0)
                    val tMb = total / (1024.0 * 1024.0)
                    val p = if (total > 0) (copied.toFloat() / total.toFloat()).coerceIn(0f, 1f) else 0f
                    _uiState.update { s ->
                        s.copy(
                            downloadState = s.downloadState.copy(
                                downloadedMb = cMb,
                                totalMb = tMb,
                                progress = p,
                                statusText = "Copying model: ${"%.1f".format(cMb)} MB"
                            )
                        )
                    }
                }
                _uiState.update {
                    it.copy(
                        downloadState = ModelDownloadState(),
                        downloadedFileNames = it.downloadedFileNames + file.name
                    )
                }
                loadModelFile(file, _uiState.value.selectedBackend)
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        downloadState = ModelDownloadState(),
                        modelError = t.message ?: "Failed to import model"
                    )
                }
            }
        }
    }

    private suspend fun loadModelFile(file: File, backend: LlmBackendOption) {
        _uiState.update {
            it.copy(
                isInitializingModel = true,
                modelError = null
            )
        }
        try {
            val initMs = realLlm.initializeModel(file, backend)
            _uiState.update {
                it.copy(
                    isInitializingModel = false,
                    loadedModelName = file.name,
                    modelInitTimeMs = initMs,
                    selectedBackend = backend,
                    modelError = null
                )
            }
            appendLog("[litert-lm] loaded REAL model ${file.name} on ${backend.label} in ${initMs} ms")
        } catch (t: Throwable) {
            // If GPU fails on an older budget GPU, tell user cleanly and let them switch to CPU
            _uiState.update {
                it.copy(
                    isInitializingModel = false,
                    loadedModelName = null,
                    modelError = "Failed to initialize ${file.name} on ${backend.label}: ${t.message}. Try switching to CPU (KleidiAI)."
                )
            }
        }
    }

    fun sendRealChatMessage(rawPrompt: String) {
        val prompt = rawPrompt.trim()
        if (prompt.isEmpty() || _uiState.value.isChatGenerating) return
        if (!realLlm.isReady()) {
            _uiState.update {
                it.copy(modelError = "Download or load a real .litertlm model above before chatting.")
            }
            return
        }

        val userMsgId = msgIdCounter.getAndIncrement()
        val assistantMsgId = msgIdCounter.getAndIncrement()
        val backendTag = _uiState.value.selectedBackend.label.substringBefore(" ")

        chatJob?.cancel()
        chatJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isChatGenerating = true,
                    modelError = null,
                    chatMessages = it.chatMessages + listOf(
                        ChatMessage(id = userMsgId, isUser = true, text = prompt),
                        ChatMessage(
                            id = assistantMsgId,
                            isUser = false,
                            text = "",
                            isStreaming = true,
                            backendLabel = backendTag
                        )
                    )
                )
            }

            try {
                realLlm.streamRealReply(prompt).collect { chunk ->
                    _uiState.update { state ->
                        state.copy(
                            lastRealTtftMs = chunk.ttftMs ?: state.lastRealTtftMs,
                            lastRealDecodeTps = chunk.decodeTokPerSec ?: state.lastRealDecodeTps,
                            chatMessages = state.chatMessages.map { msg ->
                                if (msg.id == assistantMsgId) {
                                    msg.copy(
                                        text = chunk.fullText,
                                        ttftMs = chunk.ttftMs,
                                        decodeTps = chunk.decodeTokPerSec,
                                        outputTokens = chunk.estOutputTokens,
                                        isStreaming = !chunk.isDone
                                    )
                                } else msg
                            }
                        )
                    }
                    if (chunk.isDone) {
                        appendLog(
                            "[real-chat] ${chunk.estOutputTokens} tok | TTFT=${"%.0f".format(chunk.ttftMs ?: 0.0)} ms | " +
                                "Decode=${"%.1f".format(chunk.decodeTokPerSec ?: 0.0)} tok/s ($backendTag)"
                        )
                    }
                }
                _uiState.update { it.copy(isChatGenerating = false) }
            } catch (e: kotlinx.coroutines.CancellationException) {
                _uiState.update { state ->
                    state.copy(
                        isChatGenerating = false,
                        chatMessages = state.chatMessages.map {
                            if (it.id == assistantMsgId) it.copy(isStreaming = false) else it
                        }
                    )
                }
                throw e
            } catch (t: Throwable) {
                _uiState.update { state ->
                    state.copy(
                        isChatGenerating = false,
                        modelError = "Generation error: ${t.message}",
                        chatMessages = state.chatMessages.map {
                            if (it.id == assistantMsgId) {
                                it.copy(
                                    isStreaming = false,
                                    text = if (it.text.isEmpty()) "Error: ${t.message}" else it.text
                                )
                            } else it
                        }
                    )
                }
            }
        }
    }

    fun stopRealChat() {
        chatJob?.cancel()
        chatJob = null
        _uiState.update { state ->
            state.copy(
                isChatGenerating = false,
                chatMessages = state.chatMessages.map { if (it.isStreaming) it.copy(isStreaming = false) else it }
            )
        }
    }

    fun resetRealChat() {
        if (_uiState.value.isChatGenerating) return
        viewModelScope.launch {
            realLlm.resetConversation()
            _uiState.update {
                it.copy(
                    chatMessages = emptyList(),
                    lastRealTtftMs = null,
                    lastRealDecodeTps = null
                )
            }
        }
    }

    // Native C++ Benchmark Controls
    fun selectQuant(quant: QuantFormat) {
        if (_uiState.value.isRunning) return
        _uiState.update { it.copy(selectedQuant = quant) }
    }

    fun selectPath(path: EnginePath) {
        if (_uiState.value.isRunning) return
        _uiState.update { it.copy(selectedPath = path) }
    }

    fun setThreads(count: Int) {
        if (_uiState.value.isRunning) return
        val maxC = _uiState.value.hardware?.totalCores ?: 8
        _uiState.update { it.copy(threadCount = count.coerceIn(1, maxC)) }
    }

    fun applyBigCorePreset() {
        if (_uiState.value.isRunning) return
        val big = _uiState.value.hardware?.bigCoreCount ?: 2
        _uiState.update { it.copy(threadCount = big.coerceAtLeast(1)) }
    }

    fun setPrefillBatch(tokens: Int) {
        if (_uiState.value.isRunning) return
        _uiState.update { it.copy(prefillBatchTokens = tokens) }
    }

    fun togglePrefetch(enabled: Boolean) {
        if (_uiState.value.isRunning) return
        _uiState.update { it.copy(usePrefetch = enabled) }
    }

    fun stopBenchmark() {
        benchJob?.cancel()
        benchJob = null
        _uiState.update {
            it.copy(
                isRunning = false,
                phase = BenchmarkPhase.IDLE,
                consoleLines = (it.consoleLines + "[qwen4] benchmark halted by user.").takeLast(80)
            )
        }
    }

    fun runLiveProof() {
        benchJob?.cancel()
        val cfg = _uiState.value
        val decodeSteps = cfg.totalTokensTarget

        benchJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    phase = BenchmarkPhase.DRAM_ROOFLINE,
                    progress = 0.05f,
                    tokensGenerated = 0,
                    decodeHistoryTps = emptyList(),
                    liveDecodeTps = 0.0,
                    avgDecodeTps = 0.0,
                    peakDecodeTps = 0.0,
                    livePrefillTps = 0.0,
                    consoleLines = (it.consoleLines + listOf(
                        "",
                        "qwen4> /bench --quant=${cfg.selectedQuant.shortName} --path=${cfg.selectedPath.shortName} -t ${cfg.threadCount} -b ${cfg.prefillBatchTokens}",
                        "[pool] persistent spin-wait pool pinned to top ${cfg.threadCount} big cores"
                    )).takeLast(80)
                )
            }

            try {
                val dramGBs = withContext(Dispatchers.Default) {
                    NativeEngine.measureDramRoofline(cfg.arenaMb, cfg.threadCount)
                }
                ensureActive()
                val q4Ceiling = if (dramGBs > 0.0) (dramGBs * 1000.0) / QuantFormat.Q4_0.activeWeightMb else 0.0
                appendLog("[roofline] DRAM = ${"%.2f".format(dramGBs)} GB/s | Q4_0 theoretical cap = ${"%.1f".format(q4Ceiling)} tok/s")
                _uiState.update {
                    it.copy(
                        dramRooflineGBs = dramGBs,
                        theoreticalQ4DecodeCapTps = q4Ceiling,
                        phase = BenchmarkPhase.PREFILL,
                        progress = 0.18f
                    )
                }

                val prefill = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(
                        quant = cfg.selectedQuant,
                        path = cfg.selectedPath,
                        threads = cfg.threadCount,
                        batchTokens = cfg.prefillBatchTokens,
                        arenaMb = cfg.arenaMb,
                        usePrefetch = cfg.usePrefetch
                    )
                }
                ensureActive()
                appendLog(
                    "[prefill] ${cfg.prefillBatchTokens}t in ${"%.1f".format(prefill.full24LayerMs)} ms " +
                        "(${"%.1f".format(prefill.prefillTokPerSec)} tok/s | ${"%.1f".format(prefill.gops)} GOPS | reuse=${"%.0f".format(prefill.weightReuseFactor)}x)"
                )
                _uiState.update {
                    it.copy(
                        livePrefillTps = prefill.prefillTokPerSec,
                        livePrefillMs = prefill.full24LayerMs,
                        livePrefillGops = prefill.gops,
                        livePrefillReuse = prefill.weightReuseFactor,
                        phase = BenchmarkPhase.DECODE,
                        progress = 0.30f
                    )
                }

                val samples = mutableListOf<Double>()
                var sumTps = 0.0
                var peakTps = 0.0

                for (step in 1..decodeSteps) {
                    ensureActive()
                    val m = withContext(Dispatchers.Default) {
                        NativeEngine.runDecodeStep(
                            quant = cfg.selectedQuant,
                            path = cfg.selectedPath,
                            threads = cfg.threadCount,
                            arenaMb = cfg.arenaMb,
                            usePrefetch = cfg.usePrefetch
                        )
                    }
                    samples.add(m.tokPerSec)
                    sumTps += m.tokPerSec
                    if (m.tokPerSec > peakTps) peakTps = m.tokPerSec
                    val avgTps = sumTps / samples.size

                    if (step == 1 || step % 4 == 0 || step == decodeSteps) {
                        appendLog(
                            "[decode] tok %02d/%02d | %5.1f ms | %5.1f tok/s | %5.2f GB/s | %5.1f GOPS"
                                .format(step, decodeSteps, m.elapsedMs, m.tokPerSec, m.effectiveBandwidthGBs, m.gops)
                        )
                    }

                    val prog = 0.30f + 0.70f * (step.toFloat() / decodeSteps.toFloat())
                    _uiState.update {
                        it.copy(
                            liveDecodeTps = m.tokPerSec,
                            avgDecodeTps = avgTps,
                            peakDecodeTps = peakTps,
                            liveDecodeMs = m.elapsedMs,
                            liveDecodeBwGBs = m.effectiveBandwidthGBs,
                            liveDecodeGops = m.gops,
                            tokensGenerated = step,
                            decodeHistoryTps = samples.toList(),
                            progress = prog
                        )
                    }
                }

                val finalAvg = if (samples.isNotEmpty()) sumTps / samples.size else 0.0
                appendLog("[summary] Prefill=${"%.1f".format(prefill.prefillTokPerSec)} tok/s | Decode Avg=${"%.1f".format(finalAvg)} tok/s")
                _uiState.update { it.copy(isRunning = false, phase = BenchmarkPhase.COMPLETE, progress = 1f) }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (t: Throwable) {
                appendLog("[error] ${t.message}")
                _uiState.update { it.copy(isRunning = false, phase = BenchmarkPhase.IDLE) }
            }
        }
    }

    fun runAbComparisonVsStockMnn() {
        benchJob?.cancel()
        val cfg = _uiState.value

        benchJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    phase = BenchmarkPhase.AB_COMPARE,
                    progress = 0.1f,
                    consoleLines = (it.consoleLines + "qwen4> /ab-compare -t ${cfg.threadCount}").takeLast(80)
                )
            }

            try {
                val dramGBs = withContext(Dispatchers.Default) {
                    NativeEngine.measureDramRoofline(cfg.arenaMb, cfg.threadCount)
                }
                _uiState.update {
                    it.copy(
                        dramRooflineGBs = dramGBs,
                        theoreticalQ4DecodeCapTps = (dramGBs * 1000.0) / QuantFormat.Q4_0.activeWeightMb,
                        progress = 0.22f
                    )
                }

                fun avgDecode(q: QuantFormat, p: EnginePath): Triple<Double, Double, Double> {
                    var tps = 0.0; var bw = 0.0; var gops = 0.0
                    repeat(3) {
                        val m = NativeEngine.runDecodeStep(q, p, cfg.threadCount, cfg.arenaMb, true)
                        tps += m.tokPerSec; bw += m.effectiveBandwidthGBs; gops += m.gops
                    }
                    return Triple(tps / 3.0, bw / 3.0, gops / 3.0)
                }

                val customQ4Dec = withContext(Dispatchers.Default) { avgDecode(QuantFormat.Q4_0, EnginePath.CUSTOM_FUSED) }
                _uiState.update { it.copy(progress = 0.44f) }
                val stockMnnDec = withContext(Dispatchers.Default) { avgDecode(QuantFormat.Q4_0, EnginePath.STOCK_MNN_STYLE) }
                _uiState.update { it.copy(progress = 0.64f) }
                val customQ8Dec = withContext(Dispatchers.Default) { avgDecode(QuantFormat.Q8_0, EnginePath.CUSTOM_FUSED) }
                _uiState.update { it.copy(progress = 0.78f) }
                val customQ4Pre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q4_0, EnginePath.CUSTOM_FUSED, cfg.threadCount, 64, cfg.arenaMb, true)
                }
                _uiState.update { it.copy(progress = 0.88f) }
                val stockMnnPre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q4_0, EnginePath.STOCK_MNN_STYLE, cfg.threadCount, 64, cfg.arenaMb, false)
                }
                val customQ8Pre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q8_0, EnginePath.CUSTOM_FUSED, cfg.threadCount, 64, cfg.arenaMb, true)
                }

                val result = AbComparisonResult(
                    customQ4DecodeTps = customQ4Dec.first,
                    stockMnnDecodeTps = stockMnnDec.first,
                    customQ8DecodeTps = customQ8Dec.first,
                    customQ4PrefillTps = customQ4Pre.prefillTokPerSec,
                    stockMnnPrefillTps = stockMnnPre.prefillTokPerSec,
                    customQ8PrefillTps = customQ8Pre.prefillTokPerSec,
                    customQ4BwGBs = customQ4Dec.second,
                    stockMnnBwGBs = stockMnnDec.second,
                    customQ4Gops = customQ4Pre.gops,
                    stockMnnGops = stockMnnPre.gops,
                    decodeSpeedupVsMnn = customQ4Dec.first / stockMnnDec.first.coerceAtLeast(0.01),
                    prefillSpeedupVsMnn = customQ4Pre.prefillTokPerSec / stockMnnPre.prefillTokPerSec.coerceAtLeast(0.01),
                    q4VsQ8DecodeGain = customQ4Dec.first / customQ8Dec.first.coerceAtLeast(0.01)
                )

                appendLog("[A/B] Decode: ${"%.1f".format(result.customQ4DecodeTps)} vs ${"%.1f".format(result.stockMnnDecodeTps)} t/s (${"%.2f".format(result.decodeSpeedupVsMnn)}x)")
                appendLog("[A/B] Prefill: ${"%.1f".format(result.customQ4PrefillTps)} vs ${"%.1f".format(result.stockMnnPrefillTps)} t/s (${"%.2f".format(result.prefillSpeedupVsMnn)}x)")

                _uiState.update {
                    it.copy(
                        abResult = result,
                        avgDecodeTps = result.customQ4DecodeTps,
                        liveDecodeTps = result.customQ4DecodeTps,
                        livePrefillTps = result.customQ4PrefillTps,
                        liveDecodeBwGBs = result.customQ4BwGBs,
                        livePrefillGops = result.customQ4Gops,
                        isRunning = false,
                        phase = BenchmarkPhase.COMPLETE,
                        progress = 1f
                    )
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (t: Throwable) {
                appendLog("[error] A/B compare failed: ${t.message}")
                _uiState.update { it.copy(isRunning = false, phase = BenchmarkPhase.IDLE) }
            }
        }
    }

    private fun appendLog(line: String) {
        _uiState.update { it.copy(consoleLines = (it.consoleLines + line).takeLast(80)) }
    }

    override fun onCleared() {
        super.onCleared()
        benchJob?.cancel()
        downloadJob?.cancel()
        chatJob?.cancel()
        realLlm.close()
        NativeEngine.releaseArena()
    }
}
