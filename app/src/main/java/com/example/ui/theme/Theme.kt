package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable

private val EditorialWhiteColorScheme = lightColorScheme(
    primary = SignalCrimson,
    onPrimary = PureWhite,
    primaryContainer = SignalCrimsonSoft,
    onPrimaryContainer = SignalCrimsonDark,
    secondary = EmeraldPass,
    onSecondary = PureWhite,
    secondaryContainer = EmeraldSoft,
    onSecondaryContainer = EmeraldPass,
    tertiary = AmberWarn,
    onTertiary = PureWhite,
    tertiaryContainer = AmberSoft,
    onTertiaryContainer = AmberWarn,
    background = PaperWhite,
    onBackground = InkPrimary,
    surface = PureWhite,
    onSurface = InkPrimary,
    surfaceVariant = WarmSurface,
    onSurfaceVariant = InkSecondary,
    outline = HairlineLight,
    outlineVariant = HairlineLight,
    error = SignalCrimsonDark,
    onError = PureWhite
)

@Composable
fun Qwen4BitTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = EditorialWhiteColorScheme,
        typography = AppTypography,
        content = content
    )
}
