package com.example.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.AttachFile
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import com.example.R
import com.example.ui.theme.AmberSoft
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CyanSoft
import com.example.ui.theme.CyanTech
import com.example.ui.theme.EmeraldPass
import com.example.ui.theme.EmeraldSoft
import com.example.ui.theme.HairlineLight
import com.example.ui.theme.InkMuted
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.PaperWhite
import com.example.ui.theme.PureWhite
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonDark
import com.example.ui.theme.SignalCrimsonSoft
import com.example.ui.theme.SignalCrimsonTint
import com.example.ui.theme.WarmSurface
import com.example.viewmodel.BenchmarkUiState
import com.example.viewmodel.ChatMessage

@Composable
fun ChatScreen(
    state: BenchmarkUiState,
    onSendPrompt: (String) -> Unit,
    onStop: () -> Unit,
    onInspectLocalModel: (Uri) -> Unit,
    modifier: Modifier = Modifier
) {
    var draft by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()

    val modelPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            onInspectLocalModel(uri)
        }
    }

    LaunchedEffect(state.chatMessages.size, state.chatMessages.lastOrNull()?.text?.length) {
        if (state.chatMessages.isNotEmpty()) {
            listState.animateScrollToItem(state.chatMessages.lastIndex)
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(PaperWhite)
            .imePadding()
    ) {
        // Top White Editorial Header with Live Silicon Telemetry Pill
        Surface(
            color = PureWhite,
            shadowElevation = 1.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(34.dp)
                                .background(SignalCrimson, RoundedCornerShape(10.dp)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Memory,
                                contentDescription = "Qwen 4-bit silicon",
                                tint = PureWhite,
                                modifier = Modifier.size(19.dp)
                            )
                        }
                        Column {
                            Text(
                                text = "Qwen 3.5 0.8B • 4-Bit Chat",
                                style = MaterialTheme.typography.titleMedium,
                                color = InkPrimary
                            )
                            Text(
                                text = "${state.hardware?.socName ?: "Probing SoC"} • ${state.nativeCaps?.activeKernelName ?: "Init"}",
                                style = MaterialTheme.typography.labelSmall,
                                color = InkSecondary,
                                maxLines = 1
                            )
                        }
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        IconButton(
                            onClick = { modelPickerLauncher.launch(arrayOf("*/*")) },
                            enabled = !state.isRunning,
                            modifier = Modifier
                                .size(48.dp)
                                .testTag("load_local_model_button")
                        ) {
                            Icon(
                                imageVector = Icons.Filled.AttachFile,
                                contentDescription = "Inspect local GGUF or asmbin model",
                                tint = InkSecondary
                            )
                        }
                        IconButton(
                            onClick = { onSendPrompt("/clear") },
                            enabled = !state.isRunning,
                            modifier = Modifier
                                .size(48.dp)
                                .testTag("clear_chat_button")
                        ) {
                            Icon(
                                imageVector = Icons.Filled.DeleteSweep,
                                contentDescription = "Clear chat context",
                                tint = InkSecondary
                            )
                        }
                    }
                }

                // Live compact metrics bar
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    LivePill(
                        text = state.selectedQuant.shortName,
                        bg = SignalCrimsonTint,
                        fg = SignalCrimsonDark
                    )
                    LivePill(
                        text = if (state.livePrefillTps > 0.1) "Prefill ${"%.0f".format(state.livePrefillTps)} t/s" else "Prefill Goal 400 t/s",
                        bg = if (state.livePrefillTps >= 400.0) EmeraldSoft else CyanSoft,
                        fg = if (state.livePrefillTps >= 400.0) EmeraldPass else CyanTech
                    )
                    LivePill(
                        text = if (state.avgDecodeTps > 0.1) "Decode ${"%.1f".format(state.avgDecodeTps)} t/s" else "Decode Goal 50 t/s",
                        bg = if (state.avgDecodeTps >= 50.0) EmeraldSoft else AmberSoft,
                        fg = if (state.avgDecodeTps >= 50.0) EmeraldPass else AmberWarn
                    )
                    LivePill(
                        text = "Ctx ${state.chatContextTokens}/2048",
                        bg = WarmSurface,
                        fg = InkSecondary
                    )
                }
            }
        }

        // Messages Stream
        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            items(state.chatMessages, key = { it.id }) { msg ->
                ChatBubbleItem(message = msg)
            }
        }

        // Quick Action Command Chips (inspired by llm.asm PDF)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(PaperWhite)
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 14.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            listOf(
                "Run 64-tok 4-bit test" to "Explain how ARM64 SDOT 4-bit quantization speeds up Qwen 3.5 0.8B on low-budget phones.",
                "/bench" to "/bench",
                "/ab vs MNN" to "/ab",
                "/info" to "/info",
                Pair(
                    if (state.thinkMode) "/nothink" else "/think",
                    if (state.thinkMode) "/nothink" else "/think"
                )
            ).forEach { (label, cmd) ->
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .background(PureWhite)
                        .border(1.dp, HairlineLight, RoundedCornerShape(999.dp))
                        .clickable(enabled = !state.isRunning) { onSendPrompt(cmd) }
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                        .testTag("quick_chip_${label.lowercase().replace(" ", "_")}")
                ) {
                    Text(
                        text = label,
                        style = MaterialTheme.typography.labelMedium,
                        color = InkPrimary
                    )
                }
            }
        }

        // Bottom White Chat Composer
        Surface(
            color = PureWhite,
            shadowElevation = 4.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    placeholder = {
                        Text(
                            text = stringResource(R.string.chat_input_placeholder),
                            style = MaterialTheme.typography.bodyMedium,
                            color = InkMuted
                        )
                    },
                    singleLine = false,
                    maxLines = 3,
                    enabled = !state.isRunning,
                    shape = RoundedCornerShape(22.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = SignalCrimson,
                        unfocusedBorderColor = HairlineLight,
                        focusedContainerColor = PaperWhite,
                        unfocusedContainerColor = PaperWhite,
                        focusedTextColor = InkPrimary,
                        unfocusedTextColor = InkPrimary
                    ),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(
                        onSend = {
                            if (draft.isNotBlank() && !state.isRunning) {
                                onSendPrompt(draft)
                                draft = ""
                            }
                        }
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp)
                        .testTag("chat_prompt_input")
                )

                if (state.isRunning) {
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(AmberWarn)
                            .clickable { onStop() }
                            .testTag("chat_stop_button"),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Stop,
                            contentDescription = "Stop streaming",
                            tint = PureWhite
                        )
                    }
                } else {
                    val canSend = draft.isNotBlank()
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(if (canSend) SignalCrimson else WarmSurface)
                            .clickable(enabled = canSend) {
                                onSendPrompt(draft)
                                draft = ""
                            }
                            .testTag("chat_send_button"),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Filled.Send,
                            contentDescription = "Send prompt",
                            tint = if (canSend) PureWhite else InkMuted
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun LivePill(
    text: String,
    bg: androidx.compose.ui.graphics.Color,
    fg: androidx.compose.ui.graphics.Color
) {
    Box(
        modifier = Modifier
            .background(bg, RoundedCornerShape(999.dp))
            .padding(horizontal = 9.dp, vertical = 4.dp)
    ) {
        Text(text = text, style = MaterialTheme.typography.labelSmall, color = fg)
    }
}

@Composable
private fun ChatBubbleItem(message: ChatMessage) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (message.isUser) Arrangement.End else Arrangement.Start
    ) {
        if (message.isUser) {
            Column(
                modifier = Modifier
                    .widthIn(max = 310.dp)
                    .background(InkPrimary, RoundedCornerShape(18.dp, 18.dp, 4.dp, 18.dp))
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text(
                    text = message.text,
                    style = MaterialTheme.typography.bodyMedium,
                    color = PureWhite
                )
                if (message.promptTokens > 0) {
                    Text(
                        text = "${message.promptTokens} prompt tokens",
                        style = MaterialTheme.typography.labelSmall,
                        color = PureWhite.copy(alpha = 0.68f)
                    )
                }
            }
        } else {
            Column(
                modifier = Modifier
                    .fillMaxWidth(0.95f)
                    .background(PureWhite, RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp))
                    .border(
                        width = 1.dp,
                        color = if (message.isStreaming) SignalCrimson else HairlineLight,
                        shape = RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp)
                    )
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                // Header Badge
                if (!message.badgeLabel.isNullOrBlank()) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Filled.Bolt,
                            contentDescription = null,
                            tint = if (message.isStreaming) SignalCrimson else EmeraldPass,
                            modifier = Modifier.size(14.dp)
                        )
                        Text(
                            text = message.badgeLabel,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (message.isStreaming) SignalCrimsonDark else EmeraldPass
                        )
                    }
                }

                // Body text
                Text(
                    text = message.text,
                    style = MaterialTheme.typography.bodyMedium,
                    color = InkPrimary
                )

                // Real Live Hardware Telemetry Strip inside assistant bubble
                if (message.prefillTps != null || message.decodeTps != null) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        message.prefillTps?.let { pf ->
                            LivePill(
                                text = "Prefill ${"%.1f".format(pf)} t/s",
                                bg = if (pf >= 400.0) EmeraldSoft else CyanSoft,
                                fg = if (pf >= 400.0) EmeraldPass else CyanTech
                            )
                        }
                        message.decodeTps?.let { dc ->
                            LivePill(
                                text = "Decode ${"%.1f".format(dc)} t/s",
                                bg = if (dc >= 50.0) EmeraldSoft else AmberSoft,
                                fg = if (dc >= 50.0) EmeraldPass else AmberWarn
                            )
                        }
                        message.ttftMs?.let { ttft ->
                            LivePill(
                                text = "TTFT ${"%.0f".format(ttft)} ms",
                                bg = WarmSurface,
                                fg = InkSecondary
                            )
                        }
                        message.dramGBs?.let { bw ->
                            LivePill(
                                text = "${"%.2f".format(bw)} GB/s",
                                bg = SignalCrimsonTint,
                                fg = SignalCrimsonDark
                            )
                        }
                    }
                }
            }
        }
    }
}
