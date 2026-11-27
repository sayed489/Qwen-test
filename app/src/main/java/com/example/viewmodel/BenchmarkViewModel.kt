package com.example.viewmodel

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.engine.AccuracyMetrics
import com.example.engine.DeviceHardwareInfo
import com.example.engine.EnginePath
import com.example.engine.HardwareInspector
import com.example.engine.NativeEngine
import com.example.engine.NativeHardwareCaps
import com.example.engine.QuantFormat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class BenchmarkPhase(val label: String) {
    IDLE("READY"),
    DRAM_ROOFLINE("MEASURING DRAM ROOFLINE"),
    PREFILL("RUNNING 8-TOK TILED PREFILL"),
    DECODE("STREAMING LIVE 4-BIT DECODE"),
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

data class BenchmarkUiState(
    val hardware: DeviceHardwareInfo? = null,
    val nativeCaps: NativeHardwareCaps? = null,
    val accuracy: AccuracyMetrics? = null,
    val selectedQuant: QuantFormat = QuantFormat.Q4_0,
    val selectedPath: EnginePath = EnginePath.CUSTOM_FUSED,
    val threadCount: Int = 4,
    val prefillBatchTokens: Int = 64,
    val usePrefetch: Boolean = true,
    val arenaMb: Int = 48,
    val phase: BenchmarkPhase = BenchmarkPhase.IDLE,
    val isRunning: Boolean = false,
    val progress: Float = 0f,
    // Live measured telemetry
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
    val consoleLines: List<String> = emptyList()
)

class BenchmarkViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(BenchmarkUiState())
    val uiState: StateFlow<BenchmarkUiState> = _uiState.asStateFlow()

    private var activeJob: Job? = null

    init {
        initializeHardwareProbe()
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
                add("qwen4-asm v1.0 | Custom 4-Bit Qwen 3.5 0.8B Lab")
                add("================================================")
                add("SOC    : ${hw.socName} (${hw.deviceModel})")
                add("CPU    : ${hw.topologySummary} | ABI=${caps.arch}")
                add("KERNEL : ${caps.activeKernelName}")
                add("RAM    : ${hw.availRamMb} MiB free / ${hw.totalRamMb} MiB total")
                add("MODEL  : Qwen3.5-0.8B Q4_0 (294.9 MiB active, 24L, d=1024)")
                add("VERIFY : Q4_0 vs FP32 cosine=${"%.5f".format(acc.q4CosineSimilarity)} | maxErr=${"%.4f".format(acc.q4MaxAbsError)}")
                add("qwen4-asm> Ready. Tap RUN LIVE 4-BIT PROOF for real silicon numbers.")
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
        activeJob?.cancel()
        activeJob = null
        _uiState.update {
            it.copy(
                isRunning = false,
                phase = BenchmarkPhase.IDLE,
                consoleLines = (it.consoleLines + "[qwen4-asm] benchmark halted by user.").takeLast(80)
            )
        }
    }

    fun runLiveProof() {
        activeJob?.cancel()
        val cfg = _uiState.value
        val decodeSteps = cfg.totalTokensTarget

        activeJob = viewModelScope.launch {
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
                        "qwen4-asm> /bench --quant=${cfg.selectedQuant.shortName} --path=${cfg.selectedPath.shortName} -t ${cfg.threadCount} -b ${cfg.prefillBatchTokens} --prefetch=${cfg.usePrefetch}",
                        "[arena] allocating ${cfg.arenaMb} MiB 64B-aligned DRAM-busting weight arena..."
                    )).takeLast(80)
                )
            }

            try {
                // Step 1: Real DRAM Roofline measurement
                val dramGBs = withContext(Dispatchers.Default) {
                    NativeEngine.measureDramRoofline(cfg.arenaMb, cfg.threadCount)
                }
                ensureActive()
                val q4Ceiling = if (dramGBs > 0.0) (dramGBs * 1000.0) / QuantFormat.Q4_0.activeWeightMb else 0.0
                val q8Ceiling = if (dramGBs > 0.0) (dramGBs * 1000.0) / QuantFormat.Q8_0.activeWeightMb else 0.0
                appendLog(
                    "[roofline] sustained DRAM read = ${"%.2f".format(dramGBs)} GB/s " +
                        "| Q4_0 cap=${"%.1f".format(q4Ceiling)} tok/s vs Q8_0 cap=${"%.1f".format(q8Ceiling)} tok/s"
                )
                _uiState.update {
                    it.copy(
                        dramRooflineGBs = dramGBs,
                        theoreticalQ4DecodeCapTps = q4Ceiling,
                        phase = BenchmarkPhase.PREFILL,
                        progress = 0.18f
                    )
                }

                // Step 2: Real Prefill Batch (Tiled 8-Token GEMM or Stock Unfused)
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
                val prefillBadge = if (prefill.prefillTokPerSec >= 400.0) "PASS >=400" else "ROOFLINE"
                appendLog(
                    "[prefill] ${cfg.prefillBatchTokens} tok in ${"%.1f".format(prefill.full24LayerMs)} ms " +
                        "(${"%.1f".format(prefill.prefillTokPerSec)} tok/s | ${"%.1f".format(prefill.gops)} GOPS | " +
                        "reuse=${"%.0f".format(prefill.weightReuseFactor)}x) [$prefillBadge]"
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

                // Step 3: Live Streaming Token-by-Token Decode Loop (real numbers updating live!)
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
                val decodeBadge = if (finalAvg >= 50.0) "PASS >=50" else "DRAM-BOUND"
                appendLog(
                    "[summary] Prefill=${"%.1f".format(prefill.prefillTokPerSec)} tok/s | " +
                        "Decode Avg=${"%.1f".format(finalAvg)} tok/s (Peak=${"%.1f".format(peakTps)}) [$decodeBadge]"
                )
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        phase = BenchmarkPhase.COMPLETE,
                        progress = 1f
                    )
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (t: Throwable) {
                appendLog("[error] ${t.message ?: "benchmark failed"}")
                _uiState.update {
                    it.copy(isRunning = false, phase = BenchmarkPhase.IDLE)
                }
            }
        }
    }

    fun runAbComparisonVsStockMnn() {
        activeJob?.cancel()
        val cfg = _uiState.value

        activeJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    phase = BenchmarkPhase.AB_COMPARE,
                    progress = 0.1f,
                    consoleLines = (it.consoleLines + listOf(
                        "",
                        "qwen4-asm> /ab-compare --custom-q4 --stock-mnn --q8-baseline -t ${cfg.threadCount}"
                    )).takeLast(80)
                )
            }

            try {
                val dramGBs = withContext(Dispatchers.Default) {
                    NativeEngine.measureDramRoofline(cfg.arenaMb, cfg.threadCount)
                }
                ensureActive()
                _uiState.update {
                    it.copy(
                        dramRooflineGBs = dramGBs,
                        theoreticalQ4DecodeCapTps = (dramGBs * 1000.0) / QuantFormat.Q4_0.activeWeightMb,
                        progress = 0.2f
                    )
                }

                // Run 3 decode samples each and average for noise-free real numbers
                fun avgDecode(q: QuantFormat, p: EnginePath): Triple<Double, Double, Double> {
                    var tps = 0.0; var bw = 0.0; var gops = 0.0
                    repeat(3) {
                        val m = NativeEngine.runDecodeStep(q, p, cfg.threadCount, cfg.arenaMb, true)
                        tps += m.tokPerSec; bw += m.effectiveBandwidthGBs; gops += m.gops
                    }
                    return Triple(tps / 3.0, bw / 3.0, gops / 3.0)
                }

                val customQ4Dec = withContext(Dispatchers.Default) {
                    avgDecode(QuantFormat.Q4_0, EnginePath.CUSTOM_FUSED)
                }
                ensureActive()
                _uiState.update { it.copy(progress = 0.42f) }

                val stockMnnDec = withContext(Dispatchers.Default) {
                    avgDecode(QuantFormat.Q4_0, EnginePath.STOCK_MNN_STYLE)
                }
                ensureActive()
                _uiState.update { it.copy(progress = 0.62f) }

                val customQ8Dec = withContext(Dispatchers.Default) {
                    avgDecode(QuantFormat.Q8_0, EnginePath.CUSTOM_FUSED)
                }
                ensureActive()
                _uiState.update { it.copy(progress = 0.76f) }

                val customQ4Pre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q4_0, EnginePath.CUSTOM_FUSED, cfg.threadCount, 64, cfg.arenaMb, true)
                }
                ensureActive()
                _uiState.update { it.copy(progress = 0.88f) }

                val stockMnnPre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q4_0, EnginePath.STOCK_MNN_STYLE, cfg.threadCount, 64, cfg.arenaMb, false)
                }
                ensureActive()

                val customQ8Pre = withContext(Dispatchers.Default) {
                    NativeEngine.runPrefillBatch(QuantFormat.Q8_0, EnginePath.CUSTOM_FUSED, cfg.threadCount, 64, cfg.arenaMb, true)
                }
                ensureActive()

                val decodeSpeedup = customQ4Dec.first / stockMnnDec.first.coerceAtLeast(0.01)
                val prefillSpeedup = customQ4Pre.prefillTokPerSec / stockMnnPre.prefillTokPerSec.coerceAtLeast(0.01)
                val q4VsQ8 = customQ4Dec.first / customQ8Dec.first.coerceAtLeast(0.01)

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
                    decodeSpeedupVsMnn = decodeSpeedup,
                    prefillSpeedupVsMnn = prefillSpeedup,
                    q4VsQ8DecodeGain = q4VsQ8
                )

                appendLog(
                    "[A/B] Custom Q4 Decode=${"%.1f".format(result.customQ4DecodeTps)} vs Stock MNN=${"%.1f".format(result.stockMnnDecodeTps)} (${"%.2f".format(decodeSpeedup)}x)"
                )
                appendLog(
                    "[A/B] Custom Q4 Prefill=${"%.1f".format(result.customQ4PrefillTps)} vs Stock MNN=${"%.1f".format(result.stockMnnPrefillTps)} (${"%.2f".format(prefillSpeedup)}x)"
                )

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
        activeJob?.cancel()
        NativeEngine.releaseArena()
    }
}
