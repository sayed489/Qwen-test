package com.example.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import com.example.engine.SoCReferenceData
import com.example.ui.theme.BoneWhite
import com.example.ui.theme.CarbonElevated
import com.example.ui.theme.CarbonHairline
import com.example.ui.theme.ElectricCyan
import com.example.ui.theme.PhosphorGreen
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SlateMuted
import com.example.ui.theme.TelemetryAmber
import kotlin.math.max

@Composable
fun LiveDecodeSparkline(
    samples: List<Double>,
    targetTps: Double = 50.0,
    modifier: Modifier = Modifier
) {
    val maxVal = max(targetTps * 1.25, (samples.maxOrNull() ?: 60.0) * 1.15)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(CarbonElevated, RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "REAL-TIME DECODE STREAM (TOK/S)",
                style = MaterialTheme.typography.labelMedium,
                color = SlateMuted
            )
            Text(
                text = if (samples.isEmpty()) "AWAITING RUN" else "${samples.size} TOKENS MEASURED",
                style = MaterialTheme.typography.labelSmall,
                color = if (samples.isEmpty()) SlateMuted else PhosphorGreen
            )
        }
        Spacer(modifier = Modifier.height(10.dp))
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(110.dp)
        ) {
            val w = size.width
            val h = size.height
            val padTop = 8f
            val padBottom = 10f
            val chartH = h - padTop - padBottom

            // Grid lines
            for (g in 0..3) {
                val y = padTop + chartH * (g / 3f)
                drawLine(
                    color = CarbonHairline,
                    start = Offset(0f, y),
                    end = Offset(w, y),
                    strokeWidth = 1f
                )
            }

            // Target 50 tok/s dashed line
            val targetY = padTop + chartH * (1f - (targetTps / maxVal).toFloat().coerceIn(0f, 1f))
            drawLine(
                color = SignalCrimson.copy(alpha = 0.85f),
                start = Offset(0f, targetY),
                end = Offset(w, targetY),
                strokeWidth = 2.5f,
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 8f), 0f)
            )

            if (samples.isEmpty()) return@Canvas

            val stepX = if (samples.size <= 1) w else w / (samples.size - 1).coerceAtLeast(1)
            val linePath = Path()
            val fillPath = Path()

            samples.forEachIndexed { idx, value ->
                val x = if (samples.size == 1) w * 0.5f else idx * stepX
                val norm = (value / maxVal).toFloat().coerceIn(0f, 1f)
                val y = padTop + chartH * (1f - norm)
                if (idx == 0) {
                    linePath.moveTo(x, y)
                    fillPath.moveTo(x, h - padBottom)
                    fillPath.lineTo(x, y)
                } else {
                    linePath.lineTo(x, y)
                    fillPath.lineTo(x, y)
                }
            }

            val lastX = if (samples.size == 1) w * 0.5f else (samples.size - 1) * stepX
            fillPath.lineTo(lastX, h - padBottom)
            fillPath.close()

            val latestPass = samples.last() >= targetTps
            val strokeColor = if (latestPass) PhosphorGreen else TelemetryAmber

            drawPath(
                path = fillPath,
                brush = Brush.verticalGradient(
                    colors = listOf(strokeColor.copy(alpha = 0.28f), Color.Transparent),
                    startY = padTop,
                    endY = h
                )
            )
            drawPath(
                path = linePath,
                color = strokeColor,
                style = Stroke(width = 4f, cap = StrokeCap.Round)
            )

            // Live head dot
            val lastNorm = (samples.last() / maxVal).toFloat().coerceIn(0f, 1f)
            val lastY = padTop + chartH * (1f - lastNorm)
            drawCircle(color = strokeColor.copy(alpha = 0.35f), radius = 12f, center = Offset(lastX, lastY))
            drawCircle(color = BoneWhite, radius = 5f, center = Offset(lastX, lastY))
        }
        Spacer(modifier = Modifier.height(4.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "--- 50.0 tok/s Decode Target",
                style = MaterialTheme.typography.labelSmall,
                color = SignalCrimson
            )
            Text(
                text = "Scale: 0..${"%.0f".format(maxVal)} tok/s",
                style = MaterialTheme.typography.labelSmall,
                color = SlateMuted
            )
        }
    }
}

data class ComparisonBarEntry(
    val label: String,
    val value: Double,
    val color: Color,
    val unit: String
)

@Composable
fun HorizontalMetricBars(
    title: String,
    targetValue: Double,
    targetLabel: String,
    entries: List<ComparisonBarEntry>,
    modifier: Modifier = Modifier
) {
    val maxVal = max(targetValue * 1.15, (entries.maxOfOrNull { it.value } ?: 10.0) * 1.15)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(CarbonElevated, RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = title, style = MaterialTheme.typography.labelLarge, color = BoneWhite)
            Text(text = targetLabel, style = MaterialTheme.typography.labelSmall, color = SignalCrimson)
        }

        entries.forEach { entry ->
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(text = entry.label, style = MaterialTheme.typography.bodySmall, color = SlateMuted)
                    Text(
                        text = "${"%.1f".format(entry.value)} ${entry.unit}",
                        style = MaterialTheme.typography.labelLarge,
                        color = entry.color
                    )
                }
                Canvas(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(14.dp)
                ) {
                    // Track
                    drawRoundRect(
                        color = CarbonHairline,
                        size = size,
                        cornerRadius = CornerRadius(7f, 7f)
                    )
                    // Value bar
                    val frac = (entry.value / maxVal).toFloat().coerceIn(0.02f, 1f)
                    drawRoundRect(
                        color = entry.color,
                        size = Size(size.width * frac, size.height),
                        cornerRadius = CornerRadius(7f, 7f)
                    )
                    // Target marker line
                    val tFrac = (targetValue / maxVal).toFloat().coerceIn(0f, 1f)
                    val tx = size.width * tFrac
                    drawLine(
                        color = BoneWhite,
                        start = Offset(tx, -2f),
                        end = Offset(tx, size.height + 2f),
                        strokeWidth = 3f
                    )
                }
            }
        }
    }
}

@Composable
fun SiliconRooflinePlot(
    measuredDramGBs: Double,
    measuredDecodeTps: Double,
    modifier: Modifier = Modifier
) {
    // Plots DRAM Bandwidth (X: 5..30 GB/s) vs Qwen 3.5 0.8B Q4_0 Decode (Y: 0..85 tok/s)
    // Theoretical Roofline: tok/s = (DRAM_GBs * 1000) / 294.9 MB
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(CarbonElevated, RoundedCornerShape(14.dp))
            .border(1.dp, CarbonHairline, RoundedCornerShape(14.dp))
            .padding(14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "QWEN 3.5 0.8B 4-BIT DRAM ROOFLINE",
                style = MaterialTheme.typography.labelLarge,
                color = BoneWhite
            )
            Text(
                text = "294.9 MB/tok",
                style = MaterialTheme.typography.labelSmall,
                color = ElectricCyan
            )
        }
        Spacer(modifier = Modifier.height(6.dp))
        Text(
            text = "Decode physics: tok/s <= Effective DRAM GB/s / 0.295 GB. Custom 4-bit approaches the diagonal wall; Stock MNN sits ~45% below.",
            style = MaterialTheme.typography.bodySmall,
            color = SlateMuted
        )
        Spacer(modifier = Modifier.height(12.dp))
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(160.dp)
        ) {
            val padL = 16f
            val padR = 16f
            val padT = 12f
            val padB = 18f
            val cw = size.width - padL - padR
            val ch = size.height - padT - padB
            val maxBw = 26.0
            val maxTps = 85.0

            fun mapX(bw: Double): Float = padL + (bw / maxBw).toFloat().coerceIn(0f, 1f) * cw
            fun mapY(tps: Double): Float = padT + (1f - (tps / maxTps).toFloat().coerceIn(0f, 1f)) * ch

            // Grid
            listOf(25.0, 50.0, 75.0).forEach { yv ->
                val y = mapY(yv)
                drawLine(
                    color = if (yv == 50.0) SignalCrimson.copy(alpha = 0.7f) else CarbonHairline,
                    start = Offset(padL, y),
                    end = Offset(padL + cw, y),
                    strokeWidth = if (yv == 50.0) 2f else 1f,
                    pathEffect = if (yv == 50.0) PathEffect.dashPathEffect(floatArrayOf(10f, 8f), 0f) else null
                )
            }

            // Theoretical Q4_0 Roofline diagonal (y = bw / 0.2949)
            drawLine(
                color = ElectricCyan.copy(alpha = 0.85f),
                start = Offset(mapX(0.0), mapY(0.0)),
                end = Offset(mapX(25.0), mapY(25.0 / 0.2949)),
                strokeWidth = 3f
            )

            // Theoretical Q8_0 Roofline diagonal (y = bw / 0.5571)
            drawLine(
                color = SlateMuted.copy(alpha = 0.45f),
                start = Offset(mapX(0.0), mapY(0.0)),
                end = Offset(mapX(26.0), mapY(26.0 / 0.5571)),
                strokeWidth = 2f,
                pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f), 0f)
            )

            // Reference low-budget SoC points (Custom Q4 vs Stock MNN)
            SoCReferenceData.lowBudgetSocs.forEach { soc ->
                val cx = mapX(soc.sustainedDramGBs)
                val cyCustom = mapY(soc.customQ4DecodeTps)
                val cyMnn = mapY(soc.stockMnnDecodeTps)
                // Vertical gain connector
                drawLine(
                    color = PhosphorGreen.copy(alpha = 0.4f),
                    start = Offset(cx, cyMnn),
                    end = Offset(cx, cyCustom),
                    strokeWidth = 2f
                )
                drawCircle(color = TelemetryAmber, radius = 5f, center = Offset(cx, cyMnn))
                drawCircle(color = PhosphorGreen, radius = 6f, center = Offset(cx, cyCustom))
            }

            // Plot THIS DEVICE if measured!
            if (measuredDramGBs > 0.1 && measuredDecodeTps > 0.1) {
                val dx = mapX(measuredDramGBs.coerceAtMost(maxBw))
                val dy = mapY(measuredDecodeTps.coerceAtMost(maxTps))
                drawCircle(color = SignalCrimson.copy(alpha = 0.3f), radius = 16f, center = Offset(dx, dy))
                drawCircle(color = SignalCrimson, radius = 8f, center = Offset(dx, dy))
                drawCircle(color = BoneWhite, radius = 3.5f, center = Offset(dx, dy))
            }
        }
        Spacer(modifier = Modifier.height(6.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text("Cyan: Q4_0 Roofline | Gray: Q8_0", style = MaterialTheme.typography.labelSmall, color = ElectricCyan)
            Text(
                text = if (measuredDramGBs > 0.1) "Red Dot: THIS DEVICE" else "Run proof to plot THIS DEVICE",
                style = MaterialTheme.typography.labelSmall,
                color = SignalCrimson
            )
        }
    }
}
