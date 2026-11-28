package com.example.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable

private val CleanWhiteColorScheme = lightColorScheme(
    primary = CobaltAccent,
    onPrimary = PureWhite,
    primaryContainer = CobaltSoft,
    onPrimaryContainer = CobaltDark,
    secondary = EmeraldPass,
    onSecondary = PureWhite,
    secondaryContainer = EmeraldSoft,
    onSecondaryContainer = EmeraldPass,
    tertiary = CyanTech,
    onTertiary = PureWhite,
    tertiaryContainer = CyanSoft,
    onTertiaryContainer = CyanTech,
    background = PaperWhite,
    onBackground = InkPrimary,
    surface = PureWhite,
    onSurface = InkPrimary,
    surfaceVariant = WarmSurface,
    onSurfaceVariant = InkSecondary,
    outline = HairlineLight,
    outlineVariant = HairlineLight,
    error = InkPrimary,
    onError = PureWhite
)

@Composable
fun Qwen4BitTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = CleanWhiteColorScheme,
        typography = AppTypography,
        content = content
    )
}
