package com.example.engine

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import java.io.File

data class DeviceHardwareInfo(
    val deviceModel: String,
    val socName: String,
    val primaryAbi: String,
    val totalCores: Int,
    val bigCoreCount: Int,
    val maxFreqMhz: Int,
    val minFreqMhz: Int,
    val topologySummary: String,
    val totalRamMb: Long,
    val availRamMb: Long,
    val cpuFlags: Set<String>,
    val thermalStatusLabel: String
)

object HardwareInspector {

    fun inspect(context: Context): DeviceHardwareInfo {
        val model = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val s = Build.SOC_MODEL
            if (s.isNotBlank() && s != Build.UNKNOWN) s else Build.HARDWARE
        } else {
            Build.HARDWARE
        }
        val primaryAbi = Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"
        val totalCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

        // Read per-core max frequencies from sysfs to detect big.LITTLE topology
        val coreMaxMhz = mutableListOf<Int>()
        for (i in 0 until totalCores) {
            val freqKHz = readSysfsInt("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
                ?: readSysfsInt("/sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq")
            if (freqKHz != null && freqKHz > 0) {
                coreMaxMhz += (freqKHz / 1000)
            }
        }

        val maxFreq = coreMaxMhz.maxOrNull() ?: 0
        val minFreq = coreMaxMhz.minOrNull() ?: 0
        val bigCores = if (coreMaxMhz.isNotEmpty() && maxFreq > 0) {
            // Cores within 85% of top clock are performance/big cores
            val threshold = (maxFreq * 0.85).toInt()
            coreMaxMhz.count { it >= threshold }.coerceAtLeast(1)
        } else {
            (totalCores / 2).coerceAtLeast(1).coerceAtMost(4)
        }

        val topologySummary = if (coreMaxMhz.isNotEmpty()) {
            val grouped = coreMaxMhz.groupingBy { (it / 50) * 50 }.eachCount()
                .entries.sortedByDescending { it.key }
            grouped.joinToString(" + ") { (mhz, count) ->
                "${count}x ${"%.2f".format(mhz / 1000.0)}GHz"
            }
        } else {
            "${totalCores} logical cores ($primaryAbi)"
        }

        // Parse /proc/cpuinfo for ISA flags (asimd, asimddp/sdot, i8mm, fphp, avx2, fma)
        val flags = parseCpuInfoFlags()

        // RAM info
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(memInfo)
        val totalRamMb = memInfo.totalMem / (1024L * 1024L)
        val availRamMb = memInfo.availMem / (1024L * 1024L)

        // Thermal status
        val thermalLabel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            when (pm?.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "COOL (Nominal)"
                PowerManager.THERMAL_STATUS_LIGHT -> "WARM (Light)"
                PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE (Throttling risk)"
                PowerManager.THERMAL_STATUS_SEVERE,
                PowerManager.THERMAL_STATUS_CRITICAL -> "HOT (Throttled)"
                else -> "NOMINAL"
            }
        } else {
            "N/A (API<29)"
        }

        return DeviceHardwareInfo(
            deviceModel = model,
            socName = soc,
            primaryAbi = primaryAbi,
            totalCores = totalCores,
            bigCoreCount = bigCores,
            maxFreqMhz = maxFreq,
            minFreqMhz = minFreq,
            topologySummary = topologySummary,
            totalRamMb = totalRamMb,
            availRamMb = availRamMb,
            cpuFlags = flags,
            thermalStatusLabel = thermalLabel
        )
    }

    private fun readSysfsInt(path: String): Int? {
        return try {
            File(path).takeIf { it.exists() && it.canRead() }
                ?.readText()?.trim()?.toIntOrNull()
        } catch (_: Throwable) {
            null
        }
    }

    private fun parseCpuInfoFlags(): Set<String> {
        val result = mutableSetOf<String>()
        try {
            val file = File("/proc/cpuinfo")
            if (file.exists() && file.canRead()) {
                file.forEachLine { line ->
                    val lower = line.lowercase()
                    if (lower.startsWith("features") || lower.startsWith("flags")) {
                        val parts = lower.substringAfter(":").trim().split(Regex("\\s+"))
                        result.addAll(parts.filter { it.isNotBlank() })
                    }
                }
            }
        } catch (_: Throwable) {
            // Ignore sandbox restrictions on newer kernels; JNI getauxval provides authoritative caps
        }
        return result
    }
}
