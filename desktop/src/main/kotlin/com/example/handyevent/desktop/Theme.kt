package com.example.handyevent.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CutCornerShape
import androidx.compose.material.MaterialTheme
import androidx.compose.material.Text
import androidx.compose.material.darkColors
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.platform.Font
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** The phone's HUD palette (`app/src/main/res/values/colors.xml`), so the two ends look like one product. */
object Hud {
    val cyan = Color(0xFF2ADDF5)
    val cyanDim = Color(0xFF0B8198)
    val cyanFaint = Color(0x1F2ADDF5)
    val amber = Color(0xFFFFD166)
    val red = Color(0xFFFF5C70)
    val green = Color(0xFF38E69A)
    val surface0 = Color(0xFF04070D)
    val surface1 = Color(0xFF0A111D)
    val surface2 = Color(0xFF0F1828)
    val surface3 = Color(0xFF162338)
    val line = Color(0xFF22344D)
    val outlineStrong = Color(0xFF2E4766)
    val textPrimary = Color(0xFFFFFFFF)
    val textSecondary = Color(0xFFC2CDE0)
    val textTertiary = Color(0xFF8FA3BD)
    val textDisabled = Color(0xFF56657A)

    /** JetBrains Mono from the app's resources (copied in by processResources), else the platform monospace. */
    val mono: FontFamily by lazy {
        runCatching {
            FontFamily(
                fontFrom("fonts/jetbrains_mono_regular.ttf", FontWeight.Normal),
                fontFrom("fonts/jetbrains_mono_bold.ttf", FontWeight.Bold)
            )
        }.getOrElse { FontFamily.Monospace }
    }

    private fun fontFrom(resource: String, weight: FontWeight) = Font(
        identity = resource,
        data = Hud::class.java.classLoader.getResourceAsStream(resource)?.use { it.readBytes() }
            ?: error("missing font resource $resource"),
        weight = weight
    )

    val monoSmall: TextStyle get() = TextStyle(fontFamily = mono, fontSize = 12.sp, color = textSecondary)
}

@Composable
fun HudTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colors = darkColors(
            primary = Hud.cyan,
            primaryVariant = Hud.cyanDim,
            secondary = Hud.amber,
            background = Hud.surface0,
            surface = Hud.surface1,
            onPrimary = Hud.surface0,
            onSecondary = Hud.surface0,
            onBackground = Hud.textPrimary,
            onSurface = Hud.textPrimary,
            error = Hud.red
        ),
        content = content
    )
}

/** A chamfered chip, the desktop version of the phone's HUD chips: outlined, cyan when selected. */
@Composable
fun HudChip(
    text: String,
    selected: Boolean = false,
    enabled: Boolean = true,
    color: Color = if (selected) Hud.cyan else Hud.textSecondary,
    mono: Boolean = false,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val shape = CutCornerShape(topStart = 6.dp, bottomEnd = 6.dp)
    Box(
        modifier
            .alpha(if (enabled) 1f else 0.4f)
            .border(1.dp, if (selected) Hud.cyan else Hud.line, shape)
            .background(if (selected) Hud.cyanFaint else Hud.surface2, shape)
            .clickable(enabled = enabled, onClick = onClick)
            .defaultMinSize(minHeight = 28.dp)
            .padding(horizontal = 10.dp, vertical = 5.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text,
            color = color,
            fontSize = 13.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
            fontFamily = if (mono) Hud.mono else null,
            maxLines = 1
        )
    }
}

/** Section caption in the side panel. */
@Composable
fun HudCaption(text: String, modifier: Modifier = Modifier) {
    Text(text, color = Hud.textTertiary, fontSize = 12.sp, fontWeight = FontWeight.Bold, modifier = modifier)
}
