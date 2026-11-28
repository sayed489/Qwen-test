package com.example.ui.screens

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
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.EnginePath
import com.example.engine.QuantFormat
import com.example.ui.components.LiveDecodeSparkline
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CobaltAccent
import com.example.ui.theme.CobaltDark
import com.example.ui.theme.CobaltSoft
import com.example.ui.theme.CobaltTint
import com.example.ui.theme.CyanSoft
import com.example.ui.theme.CyanTech
import com.example.ui.theme.EmeraldPass
import com.example.ui.theme.HairlineLight
import com.example.ui.theme.InkMuted
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.PaperWhite
import com.example.ui.theme.PureWhite
import com.example.ui.theme.TerminalAmber
import com.example.ui.theme.TerminalBg
import com.example.ui.theme.TerminalBlue
import com.example.ui.theme.TerminalCyan
import com.example.ui.theme.TerminalGreen
import com.example.ui.theme.TerminalText
import com.example.ui.theme.WarmSurface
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
        modifier = modifier
            .fillMaxSize()
            .background(PaperWhite),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item { SiliconHeroHeader(state = state) }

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
                        "Batch ${state.prefillBatchTokens}t • 4x8 tile (32x reuse)"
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
                    accent = CyanTech,
                    modifier = Modifier.weight(1f)
                )
                MiniStatChip(
                    label = "4-BIT FIDELITY",
                    value = state.accuracy?.let { "${"%.4f".format(it.q4CosineSimilarity)} cos" } ?: "Verifying...",
                    caption = state.accuracy?.let { "3.56x vs BF16 • err ${"%.3f".format(it.q4MaxAbsError)}" } ?: "FP32 ref check",
                    accent = EmeraldPass,
                    modifier = Modifier.weight(1f)
                )
            }
        }

        item {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.isRunning) {
                    Button(
                        onClick = onStop,
                        colors = ButtonDefaults.buttonColors(containerColor = AmberWarn, contentColor = PureWhite),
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
                        color = CobaltAccent,
                        trackColor = HairlineLight
                    )
                } else {
                    Button(
                        onClick = onRunProof,
                        colors = ButtonDefaults.buttonColors(containerColor = CobaltAccent, contentColor = PureWhite),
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

        item {
            LiveDecodeSparkline(
                samples = state.decodeHistoryTps,
                targetTps = 50.0,
                modifier = Modifier.testTag("live_decode_sparkline")
            )
        }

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

        item { BareMetalTerminalCard(lines = state.consoleLines) }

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
                    colors = listOf(PureWhite, CobaltTint)
                )
            )
            .border(1.dp, HairlineLight, RoundedCornerShape(18.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Icon(Icons.Filled.Memory, contentDescription = "Silicon chip", tint = CobaltAccent, modifier = Modifier.size(18.dp))
                    Text("QWEN 3.5 0.8B • CUSTOM 4-BIT", style = MaterialTheme.typography.labelLarge, color = CobaltDark)
                }
                Box(
                    modifier = Modifier
                        .background(PureWhite, RoundedCornerShape(999.dp))
                        .border(1.dp, HairlineLight, RoundedCornerShape(999.dp))
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                ) {
                    Text(
                        text = if (caps?.isNativeLoaded == true) "NATIVE C++ METAL" else "JVM FALLBACK",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (caps?.isNativeLoaded == true) EmeraldPass else AmberWarn
                    )
                }
            }

            Text(
                text = hw?.socName ?: "Probing Android SoC...",
                style = MaterialTheme.typography.headlineMedium,
                color = InkPrimary
            )

            Text(
                text = "${hw?.topologySummary ?: "Detecting cores..."} • ${caps?.activeKernelName ?: "Init"}",
                style = MaterialTheme.typography.bodySmall,
                color = InkSecondary
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                IsaBadge("ABI: ${caps?.arch ?: "..."}")
                IsaBadge("4-BIT Q4_0")
                IsaBadge("PINNED POOL")
                if (caps?.hasNeon == true) IsaBadge("NEON")
                if (caps?.hasSdot == true) IsaBadge("SDOT")
                if (caps?.hasI8mm == true) IsaBadge("I8MM")
                if (caps?.hasFp16 == true) IsaBadge("FP16")
                if (caps?.hasAvx2 == true) IsaBadge("AVX2")
                if (caps?.hasFma == true) IsaBadge("FMA")
                hw?.let { IsaBadge("RAM: ${it.availRamMb}M free") }
            }
        }
    }
}

@Composable
private fun IsaBadge(text: String) {
    Box(
        modifier = Modifier
            .background(PureWhite, RoundedCornerShape(6.dp))
            .border(1.dp, CobaltAccent.copy(alpha = 0.28f), RoundedCornerShape(6.dp))
            .padding(horizontal = 8.dp, vertical = 3.dp)
    ) {
        Text(text = text, style = MaterialTheme.typography.labelSmall, color = CobaltDark)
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
        !hasResult -> InkMuted
        passed -> EmeraldPass
        measuredValue >= targetValue * 0.7 -> AmberWarn
        else -> CobaltAccent
    }
    val ratio = (measuredValue / targetValue).toFloat().coerceIn(0f, 1f)

    Column(
        modifier = modifier
            .background(PureWhite, RoundedCornerShape(16.dp))
            .border(
                width = 1.dp,
                color = if (hasResult && passed) EmeraldPass.copy(alpha = 0.6f) else HairlineLight,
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
            Text(text = title, style = MaterialTheme.typography.labelLarge, color = InkSecondary)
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
                color = if (hasResult) statusColor else InkPrimary
            )
            Text(
                text = "t/s",
                style = MaterialTheme.typography.labelMedium,
                color = InkMuted,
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
            trackColor = WarmSurface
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
            color = InkSecondary,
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
            .background(PureWhite, RoundedCornerShape(14.dp))
            .border(1.dp, HairlineLight, RoundedCornerShape(14.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = InkMuted)
        Text(text = value, style = MaterialTheme.typography.titleMedium, color = accent)
        Text(text = caption, style = MaterialTheme.typography.labelSmall, color = InkSecondary, maxLines = 1)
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
            .background(PureWhite, RoundedCornerShape(16.dp))
            .border(1.dp, HairlineLight, RoundedCornerShape(16.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Icon(Icons.Filled.Tune, contentDescription = "Kernel controls", tint = CobaltAccent, modifier = Modifier.size(18.dp))
            Text(text = "CUSTOM ENGINE PARAMETERS", style = MaterialTheme.typography.labelLarge, color = InkPrimary)
        }

        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("WEIGHT QUANTIZATION (4-BIT REQUIRED FOR 50 TOK/S)", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                QuantFormat.entries.forEach { q ->
                    val selected = state.selectedQuant == q
                    FilterChip(
                        selected = selected,
                        onClick = { onSelectQuant(q) },
                        enabled = !state.isRunning,
                        label = { Text(q.shortName.substringBefore(" "), style = MaterialTheme.typography.labelMedium) },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = CobaltSoft,
                            selectedLabelColor = CobaltDark,
                            containerColor = WarmSurface,
                            labelColor = InkSecondary
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .testTag("quant_chip_${q.name.lowercase()}")
                    )
                }
            }
            Text(
                text = "${state.selectedQuant.shortName}: ${state.selectedQuant.subtitle} (${"%.1f".format(state.selectedQuant.activeWeightMb)} MB active)",
                style = MaterialTheme.typography.bodySmall,
                color = CyanTech
            )
        }

        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("EXECUTION ENGINE PATH", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                EnginePath.entries.forEach { path ->
                    val selected = state.selectedPath == path
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(if (selected) CobaltTint else WarmSurface)
                            .border(
                                width = 1.dp,
                                color = if (selected) CobaltAccent else HairlineLight,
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
                            color = if (selected) CobaltDark else InkSecondary
                        )
                    }
                }
            }
            Text(text = state.selectedPath.detail, style = MaterialTheme.typography.bodySmall, color = InkSecondary)
        }

        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("WORKER THREADS: ${state.threadCount} / $maxCores", style = MaterialTheme.typography.labelMedium, color = InkPrimary)
                OutlinedButton(
                    onClick = onApplyBigCorePreset,
                    enabled = !state.isRunning,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    modifier = Modifier
                        .heightIn(min = 36.dp)
                        .testTag("big_core_preset_button")
                ) {
                    Icon(Icons.Filled.Bolt, contentDescription = "Big cores", tint = AmberWarn, modifier = Modifier.size(14.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("Big Cores (${state.hardware?.bigCoreCount ?: 2})", style = MaterialTheme.typography.labelSmall, color = AmberWarn)
                }
            }
            Slider(
                value = state.threadCount.toFloat(),
                onValueChange = { onSetThreads(it.roundToInt()) },
                valueRange = 1f..maxCores.toFloat(),
                steps = (maxCores - 2).coerceAtLeast(0),
                enabled = !state.isRunning,
                colors = SliderDefaults.colors(
                    thumbColor = CobaltAccent,
                    activeTrackColor = CobaltAccent,
                    inactiveTrackColor = HairlineLight
                ),
                modifier = Modifier.testTag("threads_slider")
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("PREFILL BATCH (TOKENS)", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
                Spacer(modifier = Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(32, 64, 128, 256).forEach { b ->
                        val selected = state.prefillBatchTokens == b
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (selected) CyanSoft else WarmSurface)
                                .border(1.dp, if (selected) CyanTech else HairlineLight, RoundedCornerShape(8.dp))
                                .clickable(enabled = !state.isRunning) { onSetPrefillBatch(b) }
                                .padding(horizontal = 10.dp, vertical = 8.dp)
                                .testTag("batch_chip_$b")
                        ) {
                            Text("$b", style = MaterialTheme.typography.labelMedium, color = if (selected) CyanTech else InkSecondary)
                        }
                    }
                }
            }

            Column(horizontalAlignment = Alignment.End) {
                Text("PREFETCH", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
                Switch(
                    checked = state.usePrefetch,
                    onCheckedChange = onTogglePrefetch,
                    enabled = !state.isRunning,
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = PureWhite,
                        checkedTrackColor = EmeraldPass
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
            .background(TerminalBg, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Icon(Icons.Filled.Terminal, contentDescription = "Console", tint = TerminalGreen, modifier = Modifier.size(16.dp))
                Text(stringResource(R.string.label_live_console), style = MaterialTheme.typography.labelMedium, color = TerminalGreen)
            }
            Box(modifier = Modifier.size(8.dp).background(TerminalGreen, CircleShape))
        }
        Spacer(modifier = Modifier.height(4.dp))
        lines.takeLast(14).forEach { line ->
            val color = when {
                line.startsWith("===") || line.startsWith("qwen4-asm>") -> TerminalBlue
                line.contains("PASS") || line.startsWith("VERIFY") -> TerminalGreen
                line.startsWith("[roofline]") || line.startsWith("KERNEL") -> TerminalCyan
                line.startsWith("[prefill]") || line.startsWith("[A/B]") -> TerminalAmber
                line.startsWith("[error]") -> TerminalAmber
                else -> TerminalText.copy(alpha = 0.9f)
            }
            Text(text = line, style = MaterialTheme.typography.labelSmall, color = color)
        }
    }
}
