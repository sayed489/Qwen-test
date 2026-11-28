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
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import com.example.engine.DownloadableModelSpec
import com.example.engine.LlmBackendOption
import com.example.engine.ModelCatalog
import com.example.ui.theme.AmberSoft
import com.example.ui.theme.AmberWarn
import com.example.ui.theme.CobaltAccent
import com.example.ui.theme.CobaltDark
import com.example.ui.theme.CobaltSoft
import com.example.ui.theme.CobaltTint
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
import com.example.ui.theme.WarmSurface
import com.example.viewmodel.BenchmarkUiState
import com.example.viewmodel.ChatMessage

@Composable
fun ChatScreen(
    state: BenchmarkUiState,
    onSelectBackend: (LlmBackendOption) -> Unit,
    onDownloadModel: (DownloadableModelSpec) -> Unit,
    onCancelDownload: () -> Unit,
    onImportLocalModel: (Uri) -> Unit,
    onSendPrompt: (String) -> Unit,
    onStopChat: () -> Unit,
    onResetChat: () -> Unit,
    modifier: Modifier = Modifier
) {
    var draft by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()

    val modelPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) onImportLocalModel(uri)
    }

    LaunchedEffect(state.chatMessages.size, state.chatMessages.lastOrNull()?.text?.length) {
        if (state.chatMessages.isNotEmpty()) {
            listState.animateScrollToItem(state.chatMessages.lastIndex)
        }
    }

    val isModelLoaded = state.loadedModelName != null

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(PaperWhite)
            .imePadding()
    ) {
        // Pure White Top Header with Real Model Status & CPU/GPU Switcher
        Surface(
            color = PureWhite,
            shadowElevation = 1.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(36.dp)
                                .background(InkPrimary, RoundedCornerShape(10.dp)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Memory,
                                contentDescription = "On-device Qwen model",
                                tint = PureWhite,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                        Column {
                            Text(
                                text = state.loadedModelName?.removeSuffix(".litertlm") ?: "Qwen On-Device Chat",
                                style = MaterialTheme.typography.titleMedium,
                                color = InkPrimary,
                                maxLines = 1
                            )
                            Text(
                                text = if (isModelLoaded) {
                                    "Real weights loaded (${state.modelInitTimeMs ?: 0} ms) • ${state.selectedBackend.label.substringBefore(" ")}"
                                } else {
                                    "${state.hardware?.socName ?: "Android Silicon"} • Download real 4-bit Qwen below"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = if (isModelLoaded) EmeraldPass else InkSecondary,
                                maxLines = 1
                            )
                        }
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                        IconButton(
                            onClick = { modelPickerLauncher.launch(arrayOf("*/*")) },
                            enabled = !state.isChatGenerating && !state.downloadState.isDownloading,
                            modifier = Modifier
                                .size(48.dp)
                                .testTag("import_model_button")
                        ) {
                            Icon(Icons.Filled.FolderOpen, contentDescription = "Import local .litertlm model", tint = InkSecondary)
                        }
                        IconButton(
                            onClick = onResetChat,
                            enabled = !state.isChatGenerating && state.chatMessages.isNotEmpty(),
                            modifier = Modifier
                                .size(48.dp)
                                .testTag("clear_chat_button")
                        ) {
                            Icon(Icons.Filled.DeleteSweep, contentDescription = "New chat", tint = InkSecondary)
                        }
                    }
                }

                // CPU (KleidiAI/XNNPACK) vs GPU (OpenCL/Vulkan) Hardware Backend Selector + Live Numbers
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    LlmBackendOption.entries.forEach { option ->
                        val active = state.selectedBackend == option
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(999.dp))
                                .background(if (active) CobaltAccent else WarmSurface)
                                .clickable(enabled = !state.isChatGenerating && !state.isInitializingModel) {
                                    onSelectBackend(option)
                                }
                                .padding(horizontal = 12.dp, vertical = 6.dp)
                                .testTag("backend_chip_${option.name.lowercase()}")
                        ) {
                            Text(
                                text = option.label.substringBefore(" ") + if (option == LlmBackendOption.CPU) " KleidiAI" else " OpenCL",
                                style = MaterialTheme.typography.labelSmall,
                                color = if (active) PureWhite else InkSecondary
                            )
                        }
                    }

                    state.lastRealDecodeTps?.let { tps ->
                        MetricPill("Real Decode ${"%.1f".format(tps)} t/s", EmeraldSoft, EmeraldPass)
                    }
                    state.lastRealTtftMs?.let { ttft ->
                        MetricPill("TTFT ${"%.0f".format(ttft)} ms", CobaltTint, CobaltDark)
                    }
                }
            }
        }

        // Real Model Download / Init Banner or Error Banner
        if (state.modelError != null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 8.dp)
                    .background(AmberSoft, RoundedCornerShape(12.dp))
                    .border(1.dp, AmberWarn.copy(alpha = 0.4f), RoundedCornerShape(12.dp))
                    .padding(12.dp)
            ) {
                Text(
                    text = state.modelError,
                    style = MaterialTheme.typography.bodySmall,
                    color = InkPrimary
                )
            }
        }

        if (state.isInitializingModel) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp)
                    .background(PureWhite, RoundedCornerShape(14.dp))
                    .border(1.dp, HairlineLight, RoundedCornerShape(14.dp))
                    .padding(14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.5.dp, color = CobaltAccent)
                Column {
                    Text("Initializing real model weights into RAM…", style = MaterialTheme.typography.titleSmall, color = InkPrimary)
                    Text("Preparing ${state.selectedBackend.label}", style = MaterialTheme.typography.bodySmall, color = InkSecondary)
                }
            }
        }

        // Main Content Area: Either Real Model Setup Card (when no model downloaded/loaded yet) OR Real Chat Messages
        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (!isModelLoaded) {
                item {
                    RealModelDownloadPanel(
                        state = state,
                        onDownloadModel = onDownloadModel,
                        onCancelDownload = onCancelDownload,
                        onPickLocal = { modelPickerLauncher.launch(arrayOf("*/*")) }
                    )
                }
            } else if (state.chatMessages.isEmpty()) {
                item {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(PureWhite, RoundedCornerShape(16.dp))
                            .border(1.dp, HairlineLight, RoundedCornerShape(16.dp))
                            .padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Filled.CheckCircle, contentDescription = null, tint = EmeraldPass, modifier = Modifier.size(20.dp))
                            Text("Real On-Device Model Ready", style = MaterialTheme.typography.titleMedium, color = InkPrimary)
                        }
                        Text(
                            text = "Running real weights (${state.loadedModelName}) locally on ${state.selectedBackend.label}. Every response is genuinely generated on your phone with live wall-clock TTFT and decode tok/s.",
                            style = MaterialTheme.typography.bodySmall,
                            color = InkSecondary
                        )
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            listOf(
                                "Explain CPU cache in 3 short sentences.",
                                "Write a Python binary search function.",
                                "What is 17 * 24? Show steps."
                            ).forEach { suggestion ->
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(10.dp))
                                        .background(WarmSurface)
                                        .border(1.dp, HairlineLight, RoundedCornerShape(10.dp))
                                        .clickable { onSendPrompt(suggestion) }
                                        .padding(horizontal = 12.dp, vertical = 8.dp)
                                ) {
                                    Text(suggestion, style = MaterialTheme.typography.labelSmall, color = InkPrimary)
                                }
                            }
                        }
                    }
                }
            }

            items(state.chatMessages, key = { it.id }) { msg ->
                ChatBubbleItem(message = msg)
            }
        }

        // Clean White Message Composer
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
                            text = if (isModelLoaded) "Ask Qwen anything (100% on-device)…" else "Download Qwen 4-bit above to start chatting…",
                            style = MaterialTheme.typography.bodyMedium,
                            color = InkMuted
                        )
                    },
                    singleLine = false,
                    maxLines = 4,
                    enabled = isModelLoaded && !state.isChatGenerating,
                    shape = RoundedCornerShape(22.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = CobaltAccent,
                        unfocusedBorderColor = HairlineLight,
                        focusedContainerColor = PaperWhite,
                        unfocusedContainerColor = PaperWhite,
                        focusedTextColor = InkPrimary,
                        unfocusedTextColor = InkPrimary
                    ),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(
                        onSend = {
                            if (draft.isNotBlank() && isModelLoaded && !state.isChatGenerating) {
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

                if (state.isChatGenerating) {
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(InkPrimary)
                            .clickable { onStopChat() }
                            .testTag("chat_stop_button"),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(Icons.Filled.Stop, contentDescription = "Stop generation", tint = PureWhite)
                    }
                } else {
                    val canSend = isModelLoaded && draft.isNotBlank()
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(if (canSend) CobaltAccent else WarmSurface)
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
private fun RealModelDownloadPanel(
    state: BenchmarkUiState,
    onDownloadModel: (DownloadableModelSpec) -> Unit,
    onCancelDownload: () -> Unit,
    onPickLocal: () -> Unit
) {
    val dl = state.downloadState

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(PureWhite, RoundedCornerShape(16.dp))
            .border(1.dp, HairlineLight, RoundedCornerShape(16.dp))
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(
            text = "Download Real On-Device Qwen Weights",
            style = MaterialTheme.typography.titleLarge,
            color = InkPrimary
        )
        Text(
            text = "No fake replies. Download official LiteRT-LM Qwen quantized weights directly from HuggingFace to run real inference on your phone's CPU (ARM KleidiAI I8MM/SDOT) or GPU.",
            style = MaterialTheme.typography.bodySmall,
            color = InkSecondary
        )

        if (dl.isDownloading) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(CobaltTint, RoundedCornerShape(12.dp))
                    .border(1.dp, CobaltSoft, RoundedCornerShape(12.dp))
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = dl.statusText ?: "Downloading…",
                    style = MaterialTheme.typography.labelMedium,
                    color = CobaltDark
                )
                LinearProgressIndicator(
                    progress = { dl.progress.coerceIn(0f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(7.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = CobaltAccent,
                    trackColor = CobaltSoft
                )
                OutlinedButton(
                    onClick = onCancelDownload,
                    modifier = Modifier.heightIn(min = 40.dp)
                ) {
                    Text("Cancel Download", color = InkPrimary, style = MaterialTheme.typography.labelMedium)
                }
            }
        }

        ModelCatalog.models.forEach { spec ->
            val alreadyDownloaded = state.downloadedFileNames.contains(spec.fileName)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(PaperWhite, RoundedCornerShape(14.dp))
                    .border(1.dp, HairlineLight, RoundedCornerShape(14.dp))
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(spec.displayName, style = MaterialTheme.typography.titleMedium, color = InkPrimary)
                    MetricPill(
                        text = "${spec.approxSizeMb} MB",
                        bg = if (spec.quantLabel.contains("4")) EmeraldSoft else WarmSurface,
                        fg = if (spec.quantLabel.contains("4")) EmeraldPass else InkSecondary
                    )
                }
                Text(spec.description, style = MaterialTheme.typography.bodySmall, color = InkSecondary)
                Spacer(modifier = Modifier.height(2.dp))
                Button(
                    onClick = { onDownloadModel(spec) },
                    enabled = !dl.isDownloading && !state.isInitializingModel,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (spec.quantLabel.contains("4")) CobaltAccent else InkPrimary,
                        contentColor = PureWhite
                    ),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .testTag("download_${spec.id}")
                ) {
                    Icon(
                        imageVector = if (alreadyDownloaded) Icons.Filled.CheckCircle else Icons.Filled.CloudDownload,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = if (alreadyDownloaded) "Load ${spec.displayName}" else "Download & Run (${spec.approxSizeMb} MB)",
                        style = MaterialTheme.typography.labelLarge
                    )
                }
            }
        }

        OutlinedButton(
            onClick = onPickLocal,
            enabled = !dl.isDownloading && !state.isInitializingModel,
            shape = RoundedCornerShape(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .testTag("pick_local_litertlm_button")
        ) {
            Icon(Icons.Filled.FolderOpen, contentDescription = null, tint = InkPrimary, modifier = Modifier.size(18.dp))
            Spacer(modifier = Modifier.width(8.dp))
            Text("Load Any Local .litertlm File from Storage", color = InkPrimary, style = MaterialTheme.typography.labelMedium)
        }
    }
}

@Composable
private fun MetricPill(text: String, bg: Color, fg: Color) {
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
                    .padding(horizontal = 14.dp, vertical = 10.dp)
            ) {
                Text(
                    text = message.text,
                    style = MaterialTheme.typography.bodyMedium,
                    color = PureWhite
                )
            }
        } else {
            Column(
                modifier = Modifier
                    .fillMaxWidth(0.95f)
                    .background(PureWhite, RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp))
                    .border(
                        width = 1.dp,
                        color = if (message.isStreaming) CobaltAccent else HairlineLight,
                        shape = RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp)
                    )
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = if (message.text.isEmpty() && message.isStreaming) "Prefilling prompt on ${message.backendLabel ?: "device"}…" else message.text,
                    style = MaterialTheme.typography.bodyMedium,
                    color = if (message.text.isEmpty()) InkMuted else InkPrimary
                )

                if (message.ttftMs != null || message.decodeTps != null) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        message.decodeTps?.let { tps ->
                            MetricPill(
                                text = "${"%.1f".format(tps)} tok/s",
                                bg = if (tps >= 50.0) EmeraldSoft else CobaltTint,
                                fg = if (tps >= 50.0) EmeraldPass else CobaltDark
                            )
                        }
                        message.ttftMs?.let { ttft ->
                            MetricPill("TTFT ${"%.0f".format(ttft)} ms", WarmSurface, InkSecondary)
                        }
                        if (message.outputTokens > 0) {
                            MetricPill("${message.outputTokens} tok", CyanSoft, CyanTech)
                        }
                        message.backendLabel?.let { b ->
                            MetricPill(b, WarmSurface, InkSecondary)
                        }
                    }
                }
            }
        }
    }
}
