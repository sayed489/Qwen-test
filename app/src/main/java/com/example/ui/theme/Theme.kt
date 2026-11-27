package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val BareMetalDarkColorScheme = darkColorScheme(
    primary = SignalCrimson,
    onPrimary = BoneWhite,
    primaryContainer = SignalCrimsonContainer,
    onPrimaryContainer = OnCrimsonContainer,
    secondary = PhosphorGreen,
    onSecondary = ObsidianBg,
    secondaryContainer = PhosphorGreenContainer,
    onSecondaryContainer = PhosphorGreen,
    tertiary = TelemetryAmber,
    onTertiary = ObsidianBg,
    tertiaryContainer = TelemetryAmberContainer,
    onTertiaryContainer = TelemetryAmber,
    background = ObsidianBg,
    onBackground = BoneWhite,
    surface = CarbonSurface,
    onSurface = BoneWhite,
    surfaceVariant = CarbonElevated,
    onSurfaceVariant = SlateMuted,
    outline = CarbonHairline,
    outlineVariant = CarbonHairline,
    error = SignalCrimsonBright,
    onError = BoneWhite
)

@Composable
fun Qwen4BitTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = BareMetalDarkColorScheme,
        typography = AppTypography,
        content = content
    )
}
