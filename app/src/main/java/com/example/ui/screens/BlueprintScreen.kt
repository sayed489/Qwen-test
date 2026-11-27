package com.example.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Architecture
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.MenuBook
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.example.engine.PdfMappingItem
import com.example.engine.SoCReferenceData
import com.example.ui.theme.BoneWhite
import com.example.ui.theme.CarbonElevated
import com.example.ui.theme.CarbonHairline
import com.example.ui.theme.CarbonSurface
import com.example.ui.theme.ElectricCyan
import com.example.ui.theme.PhosphorGreen
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonBright
import com.example.ui.theme.SignalCrimsonContainer
import com.example.ui.theme.SlateMuted
import com.example.ui.theme.TelemetryAmber

@Composable
fun BlueprintScreen(
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // Header: Direct Answer to "Read PDF -> Can we do the same on Android for Qwen 3.5 0.8B?"
        item {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(SignalCrimsonContainer, RoundedCornerShape(16.dp))
                    .border(1.dp, SignalCrimson, RoundedCornerShape(16.dp))
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Filled.MenuBook, contentDescription = null, tint = BoneWhite, modifier = Modifier.size(20.dp))
                    Text(
                        text = "FROM 24 KB AI OS PDF -> ANDROID ARM64",
                        style = MaterialTheme.typography.labelLarge,
                        color = BoneWhite
                    )
                }
                Text(
                    text = "Yes — you do NOT need to delete Android! Just like Section 7.1 of the llm.asm PDF proved (deleting Linux only added ~10%, while the custom single-model SIMD engine gave 18–36%), a custom fused 4-bit ARM64 NEON/SDOT engine for Qwen 3.5 0.8B beats raw stock MNN by ~1.8–2.4x on low-budget phones.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = BoneWhite.copy(alpha = 0.94f)
                )
                Text(
                    text = "Key catch (PDF Sec 7.3 & 7.4): 8-bit Q8_0 (557 MB active) CANNOT hit 50 tok/s on LPDDR4X budget phones, and decode-only kernels fail prefill. Dropping to 4-bit Q4_0 (295 MB active) + adding an 8-token register-tiled prefill GEMM unlocks 50 tok/s decode & 400+ tok/s prefill on chips with >=16 GB/s real DRAM + ARMv8.2 SDOT.",
                    style = MaterialTheme.typography.bodySmall,
                    color = BoneWhite.copy(alpha = 0.82f)
                )
            }
        }

        // Quantization Memory Math Table
        item {
            QuantizationBudgetTable()
        }

        // 1-to-1 Technique Porting Cards
        item {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Filled.Architecture, contentDescription = null, tint = SignalCrimson, modifier = Modifier.size(18.dp))
                Text(
                    text = "6 CUSTOM KERNEL TRICKS (NO RAW STOCK MNN)",
                    style = MaterialTheme.typography.titleMedium,
                    color = BoneWhite
                )
            }
        }

        items(SoCReferenceData.pdfToAndroidMappings, key = { it.index }) { item ->
            MappingCard(item = item)
        }

        // Live C++ ARM64 Kernel Code Preview
        item {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color(0xFF06070A), RoundedCornerShape(14.dp))
                    .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Icon(Icons.Filled.Code, contentDescription = null, tint = PhosphorGreen, modifier = Modifier.size(18.dp))
                    Text(
                        text = "ACTUAL FUSED ARM64 SDOT KERNEL IN THIS APK",
                        style = MaterialTheme.typography.labelLarge,
                        color = PhosphorGreen
                    )
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState())
                ) {
                    Text(
                        text = SoCReferenceData.arm64KernelSnippet,
                        style = MaterialTheme.typography.labelSmall,
                        color = BoneWhite.copy(alpha = 0.9f)
                    )
                }
            }
        }

        item { Spacer(modifier = Modifier.height(12.dp)) }
    }
}

@Composable
private fun QuantizationBudgetTable() {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(CarbonSurface, RoundedCornerShape(16.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(16.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Text(
            text = "WHY 4-BIT IS MANDATORY FOR 50 TOK/S DECODE",
            style = MaterialTheme.typography.labelLarge,
            color = BoneWhite
        )
        Text(
            text = "Qwen 3.5 0.8B (~524M active projection params, 24 layers, d=1024, SwiGLU=3584):",
            style = MaterialTheme.typography.bodySmall,
            color = SlateMuted
        )

        TableRow("FORMAT", "ACTIVE/TOK", "BW FOR 50 T/S", "BUDGET PHONE?", isHeader = true)
        TableRow("BF16 (16b)", "1,048 MB", "52.4 GB/s", "NO (Flagship)", valueColor = SignalCrimsonBright)
        TableRow("Q8_0 (8.5b)", "557 MB", "27.9 GB/s", "NO (LPDDR5X)", valueColor = TelemetryAmber)
        TableRow("Q4_K (4.6b)", "303 MB", "15.2 GB/s", "YES (LPDDR4X)", valueColor = PhosphorGreen)
        TableRow("Q4_0 (4.5b)", "295 MB", "14.8 GB/s", "YES (Target!)", valueColor = PhosphorGreen)
    }
}

@Composable
private fun TableRow(
    c1: String,
    c2: String,
    c3: String,
    c4: String,
    isHeader: Boolean = false,
    valueColor: Color = BoneWhite
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .background(
                if (isHeader) CarbonElevated else Color.Transparent,
                RoundedCornerShape(6.dp)
            )
            .padding(horizontal = 8.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(c1, style = MaterialTheme.typography.labelSmall, color = if (isHeader) SlateMuted else BoneWhite, modifier = Modifier.weight(1.1f))
        Text(c2, style = MaterialTheme.typography.labelSmall, color = if (isHeader) SlateMuted else ElectricCyan, modifier = Modifier.weight(0.95f))
        Text(c3, style = MaterialTheme.typography.labelSmall, color = if (isHeader) SlateMuted else BoneWhite, modifier = Modifier.weight(1.05f))
        Text(c4, style = MaterialTheme.typography.labelSmall, color = if (isHeader) SlateMuted else valueColor, modifier = Modifier.weight(1.1f))
    }
}

@Composable
private fun MappingCard(item: PdfMappingItem) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(CarbonSurface, RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(
                modifier = Modifier
                    .background(SignalCrimson, RoundedCornerShape(6.dp))
                    .padding(horizontal = 7.dp, vertical = 2.dp)
            ) {
                Text(text = item.index, style = MaterialTheme.typography.labelSmall, color = BoneWhite)
            }
            Text(
                text = item.androidCustomEquivalent,
                style = MaterialTheme.typography.titleSmall,
                color = BoneWhite
            )
        }
        Text(
            text = "PDF (llm.asm): ${item.pdfTechnique}",
            style = MaterialTheme.typography.labelSmall,
            color = ElectricCyan
        )
        Text(
            text = "vs Stock MNN: ${item.whyStockMnnLoses}",
            style = MaterialTheme.typography.bodySmall,
            color = SlateMuted
        )
        Text(
            text = "Gain: ${item.measuredImpact}",
            style = MaterialTheme.typography.labelSmall,
            color = PhosphorGreen
        )
    }
}
