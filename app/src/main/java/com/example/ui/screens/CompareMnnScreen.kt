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
import com.example.ui.theme.AmberSoft
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CyanTech
import com.example.ui.theme.EmeraldPass
import com.example.ui.theme.EmeraldSoft
import com.example.ui.theme.HairlineLight
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.PaperWhite
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonDark
import com.example.ui.theme.SignalCrimsonSoft
import com.example.ui.theme.WarmSurface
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
        modifier = modifier
            .fillMaxSize()
            .background(PaperWhite),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(PureWhite, RoundedCornerShape(16.dp))
                    .border(1.dp, HairlineLight, RoundedCornerShape(16.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "CUSTOM FUSED 4-BIT vs STOCK MNN",
                    style = MaterialTheme.typography.titleLarge,
                    color = InkPrimary
                )
                Text(
                    text = "Runs the exact same Qwen 3.5 0.8B 24-layer tensors on YOUR phone across 3 paths: Custom Fused Q4_0, Stock MNN-Style Unfused Dequant, and Q8_0 (llm.asm PDF baseline).",
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
                )
                Spacer(modifier = Modifier.height(4.dp))
                if (state.isRunning) {
                    Button(
                        onClick = onStop,
                        colors = ButtonDefaults.buttonColors(containerColor = AmberWarn, contentColor = PureWhite),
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
                        color = SignalCrimson,
                        trackColor = HairlineLight
                    )
                } else {
                    Button(
                        onClick = onRunAbCompare,
                        colors = ButtonDefaults.buttonColors(containerColor = SignalCrimson, contentColor = PureWhite),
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

        val ab = state.abResult
        if (ab != null) {
            item { SpeedupHeadlineRow(ab = ab) }
            item {
                HorizontalMetricBars(
                    title = "DECODE THROUGHPUT (MEASURED LIVE)",
                    targetValue = 50.0,
                    targetLabel = "GOAL: 50 tok/s",
                    entries = listOf(
                        ComparisonBarEntry("Custom Fused Q4_0 (4-bit)", ab.customQ4DecodeTps, EmeraldPass, "tok/s"),
                        ComparisonBarEntry("Custom Fused Q8_0 (PDF 8-bit)", ab.customQ8DecodeTps, CyanTech, "tok/s"),
                        ComparisonBarEntry("Stock MNN-Style Unfused Q4", ab.stockMnnDecodeTps, AmberWarn, "tok/s")
                    )
                )
            }
            item {
                HorizontalMetricBars(
                    title = "PREFILL THROUGHPUT (64-TOK BATCH)",
                    targetValue = 400.0,
                    targetLabel = "GOAL: 400 tok/s",
                    entries = listOf(
                        ComparisonBarEntry("Custom 8-Tok Tiled Q4_0", ab.customQ4PrefillTps, EmeraldPass, "tok/s"),
                        ComparisonBarEntry("Custom Q8_0 (No 4-bit pack)", ab.customQ8PrefillTps, CyanTech, "tok/s"),
                        ComparisonBarEntry("Stock MNN-Style Unfused", ab.stockMnnPrefillTps, AmberWarn, "tok/s")
                    )
                )
            }
        } else {
            item {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(PureWhite, RoundedCornerShape(14.dp))
                        .border(1.dp, HairlineLight, RoundedCornerShape(14.dp))
                        .padding(18.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Icon(Icons.Filled.CompareArrows, contentDescription = null, tint = SignalCrimson, modifier = Modifier.size(28.dp))
                        Text("No A/B run yet on this device", style = MaterialTheme.typography.titleMedium, color = InkPrimary)
                        Text(
                            text = "Tap RUN CUSTOM vs STOCK MNN above to execute real head-to-head Q4_0, Q8_0, and unfused dequant kernels on your CPU.",
                            style = MaterialTheme.typography.bodySmall,
                            color = InkSecondary
                        )
                    }
                }
            }
        }

        item {
            SiliconRooflinePlot(
                measuredDramGBs = state.dramRooflineGBs,
                measuredDecodeTps = state.abResult?.customQ4DecodeTps ?: state.avgDecodeTps
            )
        }

        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("LOW-BUDGET ANDROID CHIP REALITY CHECK", style = MaterialTheme.typography.titleMedium, color = InkPrimary)
                Text(
                    text = "Hype-free physics (just like PDF Section 07): which $90–$190 Android chips can hit 400 tok/s prefill & 50 tok/s decode on Qwen 3.5 0.8B 4-bit.",
                    style = MaterialTheme.typography.bodySmall,
                    color = InkSecondary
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
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SpeedupPill("DECODE vs MNN", "${"%.2f".format(ab.decodeSpeedupVsMnn)}x", "Fused Q4 gain", EmeraldSoft, EmeraldPass, Modifier.weight(1f))
        SpeedupPill("PREFILL vs MNN", "${"%.2f".format(ab.prefillSpeedupVsMnn)}x", "8-tok tile gain", SignalCrimsonSoft, SignalCrimsonDark, Modifier.weight(1f))
        SpeedupPill("4-BIT vs 8-BIT", "${"%.2f".format(ab.q4VsQ8DecodeGain)}x", "Q4_0 vs Q8_0", AmberSoft, AmberWarn, Modifier.weight(1f))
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
            .border(1.dp, fg.copy(alpha = 0.35f), RoundedCornerShape(14.dp))
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = InkPrimary)
        Text(text = value, style = MaterialTheme.typography.headlineSmall, color = fg)
        Text(text = sub, style = MaterialTheme.typography.labelSmall, color = InkSecondary)
    }
}

@Composable
private fun BudgetSocCard(soc: LowBudgetSocProfile) {
    val hitsGoal = soc.customQ4DecodeTps >= 50.0 && soc.customQ4PrefillTps >= 400.0
    val nearGoal = soc.customQ4DecodeTps >= 45.0

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(PureWhite, RoundedCornerShape(14.dp))
            .border(1.dp, if (hitsGoal) EmeraldPass.copy(alpha = 0.5f) else HairlineLight, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Filled.Memory, contentDescription = null, tint = if (hitsGoal) EmeraldPass else SignalCrimson, modifier = Modifier.size(18.dp))
                Column {
                    Text(text = soc.name, style = MaterialTheme.typography.titleMedium, color = InkPrimary)
                    Text(text = "${soc.tier} • ${soc.ramSpec}", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
                }
            }
            Box(
                modifier = Modifier
                    .background(
                        color = when {
                            hitsGoal -> EmeraldSoft
                            nearGoal -> AmberSoft
                            else -> SignalCrimsonSoft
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
                        hitsGoal -> EmeraldPass
                        nearGoal -> AmberWarn
                        else -> SignalCrimsonDark
                    }
                )
            }
        }

        Text(
            text = "${soc.cpuCores} • ${soc.isaCaps} • ~${soc.sustainedDramGBs} GB/s real DRAM",
            style = MaterialTheme.typography.labelSmall,
            color = CyanTech
        )

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .background(WarmSurface, RoundedCornerShape(10.dp))
                    .padding(10.dp)
            ) {
                Text("DECODE (Q4 vs MNN)", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
                Text(
                    text = "${"%.0f".format(soc.customQ4DecodeTps)} vs ${"%.0f".format(soc.stockMnnDecodeTps)} t/s",
                    style = MaterialTheme.typography.titleSmall,
                    color = if (soc.customQ4DecodeTps >= 50.0) EmeraldPass else AmberWarn
                )
            }
            Column(
                modifier = Modifier
                    .weight(1f)
                    .background(WarmSurface, RoundedCornerShape(10.dp))
                    .padding(10.dp)
            ) {
                Text("PREFILL (Q4 vs MNN)", style = MaterialTheme.typography.labelSmall, color = InkSecondary)
                Text(
                    text = "${"%.0f".format(soc.customQ4PrefillTps)} vs ${"%.0f".format(soc.stockMnnPrefillTps)} t/s",
                    style = MaterialTheme.typography.titleSmall,
                    color = if (soc.customQ4PrefillTps >= 400.0) EmeraldPass else AmberWarn
                )
            }
        }

        Text(text = soc.verdict, style = MaterialTheme.typography.bodySmall, color = InkSecondary)
    }
}
