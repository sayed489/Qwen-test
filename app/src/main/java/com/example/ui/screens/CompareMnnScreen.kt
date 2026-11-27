package com.example.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CompareArrows
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.engine.LowBudgetSocProfile
import com.example.engine.SoCReferenceData
import com.example.ui.components.ComparisonBarEntry
import com.example.ui.components.HorizontalMetricBars
import com.example.ui.components.SiliconRooflinePlot
import com.example.ui.theme.BoneWhite
import com.example.ui.theme.CarbonElevated
import com.example.ui.theme.CarbonHairline
import com.example.ui.theme.CarbonSurface
import com.example.ui.theme.ElectricCyan
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.PhosphorGreen
import com.example.ui.theme.PhosphorGreenContainer
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonBright
import com.example.ui.theme.SignalCrimsonContainer
import com.example.ui.theme.SlateMuted
import com.example.ui.theme.TelemetryAmber
import com.example.ui.theme.TelemetryAmberContainer
import com.example.viewmodel.AbComparisonResult
import com.example.viewmodel.BenchmarkUiState

@Composable
fun CompareMnnScreen(
    state: BenchmarkUiState,
    onRunAbCompare: () -> Unit,
    onStop: () -> Unit,
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(CarbonSurface, RoundedCornerShape(16.dp))
                    .border(1.dp, CarbonHairline, RoundedCornerShape(16.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "CUSTOM FUSED 4-BIT vs STOCK MNN",
                    style = MaterialTheme.typography.titleLarge,
                    color = BoneWhite
                )
                Text(
                    text = "Runs the exact same Qwen 3.5 0.8B 24-layer tensors on YOUR phone across 3 paths: Custom Fused Q4_0, Stock MNN-Style Unfused Dequant, and Q8_0 (llm.asm PDF baseline).",
                    style = MaterialTheme.typography.bodySmall,
                    color = SlateMuted
                )
                Spacer(modifier = Modifier.height(4.dp))
                if (state.isRunning) {
                    Button(
                        onClick = onStop,
                        colors = ButtonDefaults.buttonColors(containerColor = TelemetryAmber, contentColor = ObsidianBg),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 50.dp)
                            .testTag("stop_ab_button")
                    ) {
                        Icon(Icons.Filled.Stop, contentDescription = "Stop A/B benchmark", modifier = Modifier.size(18.dp))
                        Spacer(modifier = Modifier.width(8.dp))
                        Text("STOP (${state.phase.label})", style = MaterialTheme.typography.labelLarge)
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
                        onClick = onRunAbCompare,
                        colors = ButtonDefaults.buttonColors(containerColor = SignalCrimson, contentColor = BoneWhite),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 50.dp)
                            .testTag("run_ab_compare_button")
                    ) {
                        Icon(Icons.Filled.CompareArrows, contentDescription = "Run A/B comparison", modifier = Modifier.size(20.dp))
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(stringResource(R.string.action_run_ab), style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }

        // Live A/B Result Cards
        val ab = state.abResult
        if (ab != null) {
            item {
                SpeedupHeadlineRow(ab = ab)
            }
            item {
                HorizontalMetricBars(
                    title = "DECODE THROUGHPUT (MEASURED LIVE)",
                    targetValue = 50.0,
                    targetLabel = "GOAL: 50 tok/s",
                    entries = listOf(
                        ComparisonBarEntry("Custom Fused Q4_0 (4-bit)", ab.customQ4DecodeTps, PhosphorGreen, "tok/s"),
                        ComparisonBarEntry("Custom Fused Q8_0 (PDF 8-bit)", ab.customQ8DecodeTps, ElectricCyan, "tok/s"),
                        ComparisonBarEntry("Stock MNN-Style Unfused Q4", ab.stockMnnDecodeTps, TelemetryAmber, "tok/s")
                    )
                )
            }
            item {
                HorizontalMetricBars(
                    title = "PREFILL THROUGHPUT (64-TOK BATCH)",
                    targetValue = 400.0,
                    targetLabel = "GOAL: 400 tok/s",
                    entries = listOf(
                        ComparisonBarEntry("Custom 8-Tok Tiled Q4_0", ab.customQ4PrefillTps, PhosphorGreen, "tok/s"),
                        ComparisonBarEntry("Custom Q8_0 (No 4-bit pack)", ab.customQ8PrefillTps, ElectricCyan, "tok/s"),
                        ComparisonBarEntry("Stock MNN-Style Unfused", ab.stockMnnPrefillTps, TelemetryAmber, "tok/s")
                    )
                )
            }
        } else {
            item {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(CarbonElevated, RoundedCornerShape(14.dp))
                        .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
                        .padding(18.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Icon(Icons.Filled.CompareArrows, contentDescription = null, tint = SignalCrimson, modifier = Modifier.size(28.dp))
                        Text(
                            text = "No A/B run yet on this device",
                            style = MaterialTheme.typography.titleMedium,
                            color = BoneWhite
                        )
                        Text(
                            text = "Tap RUN CUSTOM vs STOCK MNN above to execute real head-to-head Q4_0, Q8_0, and unfused dequant kernels on your CPU.",
                            style = MaterialTheme.typography.bodySmall,
                            color = SlateMuted
                        )
                    }
                }
            }
        }

        // Hardware Roofline Plot
        item {
            SiliconRooflinePlot(
                measuredDramGBs = state.dramRooflineGBs,
                measuredDecodeTps = state.abResult?.customQ4DecodeTps ?: state.avgDecodeTps
            )
        }

        // Low-Budget Android Chip Matrix
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "LOW-BUDGET ANDROID CHIP REALITY CHECK",
                    style = MaterialTheme.typography.titleMedium,
                    color = BoneWhite
                )
                Text(
                    text = "Hype-free physics (just like PDF Section 07): which $90–$190 Android chips can hit 400 tok/s prefill & 50 tok/s decode on Qwen 3.5 0.8B 4-bit.",
                    style = MaterialTheme.typography.bodySmall,
                    color = SlateMuted
                )
            }
        }

        items(SoCReferenceData.lowBudgetSocs, key = { it.name }) { soc ->
            BudgetSocCard(soc = soc)
        }

        item { Spacer(modifier = Modifier.height(12.dp)) }
    }
}

@Composable
private fun SpeedupHeadlineRow(ab: AbComparisonResult) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        SpeedupPill(
            label = "DECODE vs MNN",
            value = "${"%.2f".format(ab.decodeSpeedupVsMnn)}x",
            sub = "Fused Q4 gain",
            bg = PhosphorGreenContainer,
            fg = PhosphorGreen,
            modifier = Modifier.weight(1f)
        )
        SpeedupPill(
            label = "PREFILL vs MNN",
            value = "${"%.2f".format(ab.prefillSpeedupVsMnn)}x",
            sub = "8-tok tile gain",
            bg = SignalCrimsonContainer,
            fg = SignalCrimsonBright,
            modifier = Modifier.weight(1f)
        )
        SpeedupPill(
            label = "4-BIT vs 8-BIT",
            value = "${"%.2f".format(ab.q4VsQ8DecodeGain)}x",
            sub = "Q4_0 vs Q8_0",
            bg = TelemetryAmberContainer,
            fg = TelemetryAmber,
            modifier = Modifier.weight(1f)
        )
    }
}

@Composable
private fun SpeedupPill(
    label: String,
    value: String,
    sub: String,
    bg: androidx.compose.ui.graphics.Color,
    fg: androidx.compose.ui.graphics.Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .background(bg, RoundedCornerShape(14.dp))
            .border(1.dp, fg.copy(alpha = 0.45f), RoundedCornerShape(14.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = BoneWhite.copy(alpha = 0.8f))
        Text(text = value, style = MaterialTheme.typography.headlineSmall, color = fg)
        Text(text = sub, style = MaterialTheme.typography.labelSmall, color = SlateMuted)
    }
}

@Composable
private fun BudgetSocCard(soc: LowBudgetSocProfile) {
    val hitsGoal = soc.customQ4DecodeTps >= 50.0 && soc.customQ4PrefillTps >= 400.0
    val nearGoal = soc.customQ4DecodeTps >= 45.0

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(CarbonSurface, RoundedCornerShape(14.dp))
            .border(
                width = 1.dp,
                color = if (hitsGoal) PhosphorGreen.copy(alpha = 0.5f) else CarbonHairline,
                shape = RoundedCornerShape(14.dp)
            )
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Filled.Memory, contentDescription = null, tint = if (hitsGoal) PhosphorGreen else SignalCrimson, modifier = Modifier.size(18.dp))
                Column {
                    Text(text = soc.name, style = MaterialTheme.typography.titleMedium, color = BoneWhite)
                    Text(text = "${soc.tier} • ${soc.ramSpec}", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
                }
            }
            Box(
                modifier = Modifier
                    .background(
                        color = when {
                            hitsGoal -> PhosphorGreenContainer
                            nearGoal -> TelemetryAmberContainer
                            else -> SignalCrimsonContainer
                        },
                        shape = RoundedCornerShape(6.dp)
                    )
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            ) {
                Text(
                    text = when {
                        hitsGoal -> "400 / 50 PASS"
                        nearGoal -> "BORDERLINE"
                        else -> "DRAM WALL"
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = when {
                        hitsGoal -> PhosphorGreen
                        nearGoal -> TelemetryAmber
                        else -> SignalCrimsonBright
                    }
                )
            }
        }

        Text(
            text = "${soc.cpuCores} • ${soc.isaCaps} • ~${soc.sustainedDramGBs} GB/s real DRAM",
            style = MaterialTheme.typography.labelSmall,
            color = ElectricCyan
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .background(CarbonElevated, RoundedCornerShape(10.dp))
                    .padding(10.dp)
            ) {
                Text("DECODE (Q4 vs MNN)", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
                Text(
                    text = "${"%.0f".format(soc.customQ4DecodeTps)} vs ${"%.0f".format(soc.stockMnnDecodeTps)} t/s",
                    style = MaterialTheme.typography.titleSmall,
                    color = if (soc.customQ4DecodeTps >= 50.0) PhosphorGreen else TelemetryAmber
                )
            }
            Column(
                modifier = Modifier
                    .weight(1f)
                    .background(CarbonElevated, RoundedCornerShape(10.dp))
                    .padding(10.dp)
            ) {
                Text("PREFILL (Q4 vs MNN)", style = MaterialTheme.typography.labelSmall, color = SlateMuted)
                Text(
                    text = "${"%.0f".format(soc.customQ4PrefillTps)} vs ${"%.0f".format(soc.stockMnnPrefillTps)} t/s",
                    style = MaterialTheme.typography.titleSmall,
                    color = if (soc.customQ4PrefillTps >= 400.0) PhosphorGreen else TelemetryAmber
                )
            }
        }

        Text(
            text = soc.verdict,
            style = MaterialTheme.typography.bodySmall,
            color = SlateMuted
        )
    }
}
