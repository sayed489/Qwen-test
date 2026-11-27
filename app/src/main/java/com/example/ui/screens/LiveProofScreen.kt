package com.example.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Terminal
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Verified
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.EnginePath
import com.example.engine.QuantFormat
import com.example.ui.components.LiveDecodeSparkline
import com.example.ui.theme.BoneWhite
import com.example.ui.theme.CarbonElevated
import com.example.ui.theme.CarbonHairline
import com.example.ui.theme.CarbonSurface
import com.example.ui.theme.ElectricCyan
import com.example.ui.theme.ElectricCyanContainer
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.PhosphorGreen
import com.example.ui.theme.PhosphorGreenContainer
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonBright
import com.example.ui.theme.SignalCrimsonContainer
import com.example.ui.theme.SlateDim
import com.example.ui.theme.SlateMuted
import com.example.ui.theme.TelemetryAmber
import com.example.ui.theme.TelemetryAmberContainer
import com.example.viewmodel.BenchmarkUiState
import kotlin.math.roundToInt

@Composable
fun LiveProofScreen(
    state: BenchmarkUiState,
    onSelectQuant: (QuantFormat) -> Unit,
    onSelectPath: (EnginePath) -> Unit,
    onSetThreads: (Int) -> Unit,
    onApplyBigCorePreset: () -> Unit,
    onSetPrefillBatch: (Int) -> Unit,
    onTogglePrefetch: (Boolean) -> Unit,
    onRunProof: () -> Unit,
    onStop: () -> Unit,
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // 1. Swiss Bare-Metal Hero Banner (evoking the 24 KB AI OS PDF cover)
        item {
            SiliconHeroHeader(state = state)
        }

        // 2. Dual Target Proof Cards: 400 tok/s Prefill & 50 tok/s Decode
        item {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                TargetGaugeCard(
                    title = "PREFILL",
                    targetLabel = "GOAL 400 TOK/S",
                    measuredValue = state.livePrefillTps,
                    targetValue = 400.0,
                    subMetric = if (state.livePrefillMs > 0.0) {
                        "${"%.1f".format(state.livePrefillMs)} ms • ${"%.0f".format(state.livePrefillGops)} GOPS"
                    } else {
                        "Batch ${state.prefillBatchTokens}t • 8x tile reuse"
                    },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("prefill_gauge_card")
                )
                TargetGaugeCard(
                    title = "DECODE",
                    targetLabel = "GOAL 50 TOK/S",
                    measuredValue = if (state.avgDecodeTps > 0.0) state.avgDecodeTps else state.liveDecodeTps,
                    targetValue = 50.0,
                    subMetric = if (state.liveDecodeMs > 0.0) {
                        "${"%.1f".format(state.liveDecodeMs)} ms/t • ${"%.1f".format(state.liveDecodeBwGBs)} GB/s"
                    } else {
                        "${"%.0f".format(state.selectedQuant.activeWeightMb)} MB/tok stream"
                    },
                    modifier = Modifier
                        .weight(1f)
                        .testTag("decode_gauge_card")
                )
            }
        }

        // 3. Live DRAM Roofline & 4-Bit Accuracy Strip
        item {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                MiniStatChip(
                    label = "DRAM ROOFLINE",
                    value = if (state.dramRooflineGBs > 0.0) "${"%.2f".format(state.dramRooflineGBs)} GB/s" else "Run proof",
                    caption = if (state.theoreticalQ4DecodeCapTps > 0.0) {
                        "Q4 cap: ${"%.1f".format(state.theoreticalQ4DecodeCapTps)} t/s"
                    } else {
                        "Raw LPDDR bandwidth"
                    },
                    accent = ElectricCyan,
                    modifier = Modifier.weight(1f)
                )
                MiniStatChip(
                    label = "4-BIT FIDELITY",
                    value = state.accuracy?.let { "${"%.4f".format(it.q4CosineSimilarity)} cos" } ?: "Verifying...",
                    caption = state.accuracy?.let { "3.56x vs BF16 • err ${"%.3f".format(it.q4MaxAbsError)}" } ?: "FP32 ref check",
                    accent = PhosphorGreen,
                    modifier = Modifier.weight(1f)
                )
            }
        }

        // 4. Primary Run / Stop CTA + Progress Indicator
        item {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.isRunning) {
                    Button(
                        onClick = onStop,
                        colors = ButtonDefaults.buttonColors(containerColor = TelemetryAmber, contentColor = ObsidianBg),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 54.dp)
                            .testTag("stop_benchmark_button")
                    ) {
                        Icon(Icons.Filled.Stop, contentDescription = "Stop benchmark", modifier = Modifier.size(20.dp))
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "${stringResource(R.string.action_stop_proof)} (${state.phase.label})",
                            style = MaterialTheme.typography.labelLarge
                        )
                    }
                    LinearProgressIndicator(
                        progress = { state.progress.coerceIn(0f, 1f) },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(RoundedCornerShape(3.dp)),
                        color = SignalCrimsonBright,
                        trackColor = CarbonHairline
                    )
                } else {
                    Button(
                        onClick = onRunProof,
                        colors = ButtonDefaults.buttonColors(containerColor = SignalCrimson, contentColor = BoneWhite),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 54.dp)
                            .testTag("run_live_proof_button")
                    ) {
                        Icon(Icons.Filled.PlayArrow, contentDescription = "Run 4-bit proof", modifier = Modifier.size(22.dp))
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = stringResource(R.string.action_run_proof),
                            style = MaterialTheme.typography.labelLarge
                        )
                    }
                }
            }
        }

        // 5. Real-Time Streaming Token Waveform Sparkline
        item {
            LiveDecodeSparkline(
                samples = state.decodeHistoryTps,
                targetTps = 50.0,
                modifier = Modifier.testTag("live_decode_sparkline")
            )
        }

        // 6. Custom Kernel Tuning Controls (4-bit vs 8-bit, Custom vs Stock MNN, Big Cores, Prefetch)
        item {
            KernelConfigPanel(
                state = state,
                onSelectQuant = onSelectQuant,
                onSelectPath = onSelectPath,
                onSetThreads = onSetThreads,
                onApplyBigCorePreset = onApplyBigCorePreset,
                onSetPrefillBatch = onSetPrefillBatch,
                onTogglePrefetch = onTogglePrefetch
            )
        }

        // 7. Bare-Metal Terminal Output (styled after Page 6 `asm-llm>` console)
        item {
            BareMetalTerminalCard(lines = state.consoleLines)
        }

        item { Spacer(modifier = Modifier.height(12.dp)) }
    }
}

@Composable
private fun SiliconHeroHeader(state: BenchmarkUiState) {
    val hw = state.hardware
    val caps = state.nativeCaps

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .background(
                Brush.linearGradient(
                    colors = listOf(Color(0xFF991B1B), SignalCrimson, Color(0xFF5A0B0E))
                )
            )
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Icon(
                        imageVector = Icons.Filled.Memory,
                        contentDescription = "Silicon chip",
                        tint = BoneWhite,
                        modifier = Modifier.size(18.dp)
                    )
                    Text(
                        text = "QWEN 3.5 0.8B • CUSTOM 4-BIT",
                        style = MaterialTheme.typography.labelLarge,
                        color = BoneWhite
                    )
                }
                Box(
                    modifier = Modifier
                        .background(ObsidianBg.copy(alpha = 0.72f), RoundedCornerShape(999.dp))
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text(
                        text = if (caps?.isNativeLoaded == true) "NATIVE C++ METAL" else "JVM FALLBACK",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (caps?.isNativeLoaded == true) PhosphorGreen else TelemetryAmber
                    )
                }
            }

            Text(
                text = hw?.socName ?: "Probing Android SoC...",
                style = MaterialTheme.typography.headlineMedium,
                color = BoneWhite
            )

            Text(
                text = buildString {
                    append(hw?.topologySummary ?: "Detecting cores...")
                    append(" • ")
                    append(caps?.activeKernelName ?: "Init")
                },
                style = MaterialTheme.typography.bodySmall,
                color = BoneWhite.copy(alpha = 0.90f)
            )

            // Live ISA Extension Badges
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                IsaBadge("ABI: ${caps?.arch ?: "..." }", active = true)
                IsaBadge("4-BIT Q4_0", active = true)
                if (caps?.hasNeon == true) IsaBadge("NEON", active = true)
                if (caps?.hasSdot == true) IsaBadge("SDOT", active = true)
                if (caps?.hasI8mm == true) IsaBadge("I8MM", active = true)
                if (caps?.hasFp16 == true) IsaBadge("FP16", active = true)
                if (caps?.hasAvx2 == true) IsaBadge("AVX2", active = true)
                if (caps?.hasFma == true) IsaBadge("FMA", active = true)
                hw?.let {
                    IsaBadge("RAM: ${it.availRamMb}M free", active = it.availRamMb >= 600)
                }
            }
        }
    }
}

@Composable
private fun IsaBadge(text: String, active: Boolean) {
    Box(
        modifier = Modifier
            .background(
                color = if (active) ObsidianBg.copy(alpha = 0.55f) else ObsidianBg.copy(alpha = 0.25f),
                shape = RoundedCornerShape(6.dp)
            )
            .border(
                width = 1.dp,
                color = if (active) BoneWhite.copy(alpha = 0.35f) else BoneWhite.copy(alpha = 0.15f),
                shape = RoundedCornerShape(6.dp)
            )
            .padding(horizontal = 8.dp, vertical = 3.dp)
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = BoneWhite
        )
    }
}

@Composable
private fun TargetGaugeCard(
    title: String,
    targetLabel: String,
    measuredValue: Double,
    targetValue: Double,
    subMetric: String,
    modifier: Modifier = Modifier
) {
    val hasResult = measuredValue > 0.01
    val passed = measuredValue >= targetValue
    val statusColor = when {
        !hasResult -> SlateMuted
        passed -> PhosphorGreen
        measuredValue >= targetValue * 0.7 -> TelemetryAmber
        else -> SignalCrimsonBright
    }
    val ratio = (measuredValue / targetValue).toFloat().coerceIn(0f, 1f)

    Column(
        modifier = modifier
            .background(CarbonSurface, RoundedCornerShape(16.dp))
            .border(
                width = 1.dp,
                color = if (hasResult && passed) PhosphorGreen.copy(alpha = 0.6f) else CarbonHairline,
                shape = RoundedCornerShape(16.dp)
            )
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = title, style = MaterialTheme.typography.labelLarge, color = SlateMuted)
            Icon(
                imageVector = when {
                    !hasResult -> Icons.Filled.Speed
                    passed -> Icons.Filled.CheckCircle
                    else -> Icons.Filled.Warning
                },
                contentDescription = if (passed) "Target achieved" else "Target status",
                tint = statusColor,
                modifier = Modifier.size(16.dp)
            )
        }

        Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(
                text = if (hasResult) "${"%.1f".format(measuredValue)}" else "--.-",
                style = MaterialTheme.typography.displaySmall,
                color = if (hasResult) statusColor else BoneWhite
            )
            Text(
                text = "t/s",
                style = MaterialTheme.typography.labelMedium,
                color = SlateMuted,
                modifier = Modifier.padding(bottom = 5.dp)
            )
        }

        LinearProgressIndicator(
            progress = { ratio },
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(3.dp)),
            color = statusColor,
            trackColor = CarbonHairline
        )

        Text(
            text = if (hasResult) {
                if (passed) "PROVEN >= ${targetValue.toInt()} tok/s" else "${(ratio * 100).roundToInt()}% of ${targetValue.toInt()} target"
            } else {
                targetLabel
            },
            style = MaterialTheme.typography.labelSmall,
            color = statusColor
        )
        Text(
            text = subMetric,
            style = MaterialTheme.typography.bodySmall,
            color = SlateMuted,
            maxLines = 1
        )
    }
}

@Composable
private fun MiniStatChip(
    label: String,
    value: String,
    caption: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .background(CarbonSurface, RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = SlateMuted)
        Text(text = value, style = MaterialTheme.typography.titleMedium, color = accent)
        Text(text = caption, style = MaterialTheme.typography.labelSmall, color = SlateDim, maxLines = 1)
    }
}

@Composable
private fun KernelConfigPanel(
    state: BenchmarkUiState,
    onSelectQuant: (QuantFormat) -> Unit,
    onSelectPath: (EnginePath) -> Unit,
    onSetThreads: (Int) -> Unit,
    onApplyBigCorePreset: () -> Unit,
    onSetPrefillBatch: (Int) -> Unit,
    onTogglePrefetch: (Boolean) -> Unit
) {
    val maxCores = (state.hardware?.totalCores ?: 8).coerceAtLeast(2)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(CarbonSurface, RoundedCornerShape(16.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(16.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Icon(Icons.Filled.Tune, contentDescription = "Kernel controls", tint = SignalCrimson, modifier = Modifier.size(18.dp))
            Text(text = "CUSTOM ENGINE PARAMETERS", style = MaterialTheme.typography.labelLarge, color = BoneWhite)
        }

        // Quantization selector (4-bit Q4_0 vs Q4_K vs 8-bit Q8_0)
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(text = "WEIGHT QUANTIZATION (4-BIT REQUIRED FOR 50 TOK/S)", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                QuantFormat.entries.forEach { q ->
                    val selected = state.selectedQuant == q
                    FilterChip(
                        selected = selected,
                        onClick = { onSelectQuant(q) },
                        enabled = !state.isRunning,
                        label = {
                            Text(
                                text = q.shortName.substringBefore(" "),
                                style = MaterialTheme.typography.labelMedium
                            )
                        },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = SignalCrimsonContainer,
                            selectedLabelColor = BoneWhite,
                            containerColor = CarbonElevated,
                            labelColor = SlateMuted
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .testTag("quant_chip_${q.name.lowercase()}")
                    )
                }
            }
            Text(
                text = "${state.selectedQuant.shortName}: ${state.selectedQuant.subtitle} (${"%.1f".format(state.selectedQuant.activeWeightMb)} MB active / ${"%.0f".format(state.selectedQuant.totalModelMb)} MB file)",
                style = MaterialTheme.typography.bodySmall,
                color = ElectricCyan
            )
        }

        // Engine Path Toggle (Custom Fused vs Stock MNN-Style)
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(text = "EXECUTION ENGINE PATH", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                EnginePath.entries.forEach { path ->
                    val selected = state.selectedPath == path
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(if (selected) SignalCrimsonContainer else CarbonElevated)
                            .border(
                                width = 1.dp,
                                color = if (selected) SignalCrimson else CarbonHairline,
                                shape = RoundedCornerShape(10.dp)
                            )
                            .clickable(enabled = !state.isRunning) { onSelectPath(path) }
                            .padding(horizontal = 10.dp, vertical = 8.dp)
                            .testTag("engine_path_${path.name.lowercase()}"),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = path.shortName,
                            style = MaterialTheme.typography.labelMedium,
                            color = if (selected) BoneWhite else SlateMuted
                        )
                    }
                }
            }
            Text(
                text = state.selectedPath.detail,
                style = MaterialTheme.typography.bodySmall,
                color = SlateMuted
            )
        }

        // Thread count slider + Big-Core Affinity preset
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "WORKER THREADS: ${state.threadCount} / $maxCores",
                    style = MaterialTheme.typography.labelMedium,
                    color = BoneWhite
                )
                OutlinedButton(
                    onClick = onApplyBigCorePreset,
                    enabled = !state.isRunning,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    modifier = Modifier
                        .heightIn(min = 36.dp)
                        .testTag("big_core_preset_button")
                ) {
                    Icon(Icons.Filled.Bolt, contentDescription = "Big cores", tint = TelemetryAmber, modifier = Modifier.size(14.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(
                        text = "Big Cores (${state.hardware?.bigCoreCount ?: 2})",
                        style = MaterialTheme.typography.labelSmall,
                        color = TelemetryAmber
                    )
                }
            }
            Slider(
                value = state.threadCount.toFloat(),
                onValueChange = { onSetThreads(it.roundToInt()) },
                valueRange = 1f..maxCores.toFloat(),
                steps = (maxCores - 2).coerceAtLeast(0),
                enabled = !state.isRunning,
                colors = SliderDefaults.colors(
                    thumbColor = SignalCrimson,
                    activeTrackColor = SignalCrimson,
                    inactiveTrackColor = CarbonHairline
                ),
                modifier = Modifier.testTag("threads_slider")
            )
        }

        // Prefill Batch Size + Prefetch Toggle
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("PREFILL BATCH (TOKENS)", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
                Spacer(modifier = Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(32, 64, 128, 256).forEach { b ->
                        val selected = state.prefillBatchTokens == b
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (selected) ElectricCyanContainer else CarbonElevated)
                                .border(1.dp, if (selected) ElectricCyan else CarbonHairline, RoundedCornerShape(8.dp))
                                .clickable(enabled = !state.isRunning) { onSetPrefillBatch(b) }
                                .padding(horizontal = 10.dp, vertical = 8.dp)
                                .testTag("batch_chip_$b")
                        ) {
                            Text(
                                text = "$b",
                                style = MaterialTheme.typography.labelMedium,
                                color = if (selected) ElectricCyan else SlateMuted
                            )
                        }
                    }
                }
            }

            Column(horizontalAlignment = Alignment.End) {
                Text("PREFETCH", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
                Switch(
                    checked = state.usePrefetch,
                    onCheckedChange = onTogglePrefetch,
                    enabled = !state.isRunning,
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = BoneWhite,
                        checkedTrackColor = PhosphorGreen
                    ),
                    modifier = Modifier.testTag("prefetch_switch")
                )
            }
        }
    }
}

@Composable
private fun BareMetalTerminalCard(lines: List<String>) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xFF050608), RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Icon(Icons.Filled.Terminal, contentDescription = "Console", tint = PhosphorGreen, modifier = Modifier.size(16.dp))
                Text(
                    text = stringResource(R.string.label_live_console),
                    style = MaterialTheme.typography.labelMedium,
                    color = PhosphorGreen
                )
            }
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .background(PhosphorGreen, CircleShape)
            )
        }
        Spacer(modifier = Modifier.height(4.dp))
        lines.takeLast(14).forEach { line ->
            val color = when {
                line.startsWith("===") || line.startsWith("qwen4-asm>") -> SignalCrimsonBright
                line.contains("PASS") || line.startsWith("VERIFY") -> PhosphorGreen
                line.startsWith("[roofline]") || line.startsWith("KERNEL") -> ElectricCyan
                line.startsWith("[prefill]") || line.startsWith("[A/B]") -> TelemetryAmber
                line.startsWith("[error]") -> SignalCrimsonBright
                else -> BoneWhite.copy(alpha = 0.88f)
            }
            Text(
                text = line,
                style = MaterialTheme.typography.labelSmall,
                color = color
            )
        }
    }
}
