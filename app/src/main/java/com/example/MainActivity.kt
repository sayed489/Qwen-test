package com.example

import android.graphics.Color as AndroidColor
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Chat
import androidx.compose.material.icons.automirrored.outlined.Chat
import androidx.compose.material.icons.filled.Architecture
import androidx.compose.material.icons.filled.CompareArrows
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.outlined.Architecture
import androidx.compose.material.icons.outlined.CompareArrows
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.ui.screens.BlueprintScreen
import com.example.ui.screens.ChatScreen
import com.example.ui.screens.CompareMnnScreen
import com.example.ui.screens.LiveProofScreen
import com.example.ui.theme.CobaltAccent
import com.example.ui.theme.CobaltSoft
import com.example.ui.theme.HairlineLight
import com.example.ui.theme.InkPrimary
import com.example.ui.theme.InkSecondary
import com.example.ui.theme.PaperWhite
import com.example.ui.theme.PureWhite
import com.example.ui.theme.Qwen4BitTheme
import com.example.viewmodel.BenchmarkViewModel

private enum class LabTab(
    val labelRes: Int,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector,
    val tag: String
) {
    CHAT(R.string.tab_chat, Icons.AutoMirrored.Filled.Chat, Icons.AutoMirrored.Outlined.Chat, "nav_chat"),
    LIVE_PROOF(R.string.tab_live_proof, Icons.Filled.Speed, Icons.Outlined.Speed, "nav_live_proof"),
    COMPARE_MNN(R.string.tab_compare_mnn, Icons.Filled.CompareArrows, Icons.Outlined.CompareArrows, "nav_compare_mnn"),
    BLUEPRINT(R.string.tab_blueprint, Icons.Filled.Architecture, Icons.Outlined.Architecture, "nav_blueprint")
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
        )
        setContent {
            Qwen4BitTheme {
                Qwen4BitApp()
            }
        }
    }
}

@Composable
private fun Qwen4BitApp(
    viewModel: BenchmarkViewModel = viewModel()
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    var currentTab by rememberSaveable { mutableStateOf(LabTab.CHAT) }

    BackHandler(enabled = currentTab != LabTab.CHAT) {
        currentTab = LabTab.CHAT
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(PaperWhite)
    ) {
        val useNavRail = maxWidth >= 600.dp

        Scaffold(
            modifier = Modifier.fillMaxSize(),
            containerColor = PaperWhite,
            contentWindowInsets = WindowInsets.safeDrawing,
            bottomBar = {
                if (!useNavRail) {
                    androidx.compose.foundation.layout.Column {
                        HorizontalDivider(color = HairlineLight, thickness = 1.dp)
                        NavigationBar(
                            containerColor = PureWhite,
                            contentColor = InkPrimary
                        ) {
                            LabTab.entries.forEach { tab ->
                                val selected = currentTab == tab
                                val label = stringResource(tab.labelRes)
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = { currentTab = tab },
                                    icon = {
                                        Icon(
                                            imageVector = if (selected) tab.selectedIcon else tab.unselectedIcon,
                                            contentDescription = label
                                        )
                                    },
                                    label = {
                                        Text(
                                            text = label,
                                            style = MaterialTheme.typography.labelSmall
                                        )
                                    },
                                    colors = NavigationBarItemDefaults.colors(
                                        selectedIconColor = CobaltAccent,
                                        selectedTextColor = CobaltAccent,
                                        indicatorColor = CobaltSoft,
                                        unselectedIconColor = InkSecondary,
                                        unselectedTextColor = InkSecondary
                                    ),
                                    modifier = Modifier.testTag(tab.tag)
                                )
                            }
                        }
                    }
                }
            }
        ) { innerPadding ->
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            ) {
                if (useNavRail) {
                    NavigationRail(
                        containerColor = PureWhite,
                        contentColor = InkPrimary,
                        modifier = Modifier.fillMaxHeight()
                    ) {
                        LabTab.entries.forEach { tab ->
                            val selected = currentTab == tab
                            val label = stringResource(tab.labelRes)
                            NavigationRailItem(
                                selected = selected,
                                onClick = { currentTab = tab },
                                icon = {
                                    Icon(
                                        imageVector = if (selected) tab.selectedIcon else tab.unselectedIcon,
                                        contentDescription = label
                                    )
                                },
                                label = { Text(label, style = MaterialTheme.typography.labelSmall) },
                                colors = NavigationRailItemDefaults.colors(
                                    selectedIconColor = CobaltAccent,
                                    selectedTextColor = CobaltAccent,
                                    indicatorColor = CobaltSoft,
                                    unselectedIconColor = InkSecondary,
                                    unselectedTextColor = InkSecondary
                                ),
                                modifier = Modifier.testTag(tab.tag)
                            )
                        }
                    }
                }

                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.TopCenter
                ) {
                    val contentModifier = Modifier
                        .fillMaxSize()
                        .widthIn(max = 760.dp)

                    when (currentTab) {
                        LabTab.CHAT -> ChatScreen(
                            state = state,
                            onSelectBackend = viewModel::selectBackend,
                            onDownloadModel = viewModel::downloadAndLoadModel,
                            onCancelDownload = viewModel::cancelDownload,
                            onImportLocalModel = viewModel::importLocalModel,
                            onSendPrompt = viewModel::sendRealChatMessage,
                            onStopChat = viewModel::stopRealChat,
                            onResetChat = viewModel::resetRealChat,
                            modifier = contentModifier
                        )
                        LabTab.LIVE_PROOF -> LiveProofScreen(
                            state = state,
                            onSelectQuant = viewModel::selectQuant,
                            onSelectPath = viewModel::selectPath,
                            onSetThreads = viewModel::setThreads,
                            onApplyBigCorePreset = viewModel::applyBigCorePreset,
                            onSetPrefillBatch = viewModel::setPrefillBatch,
                            onTogglePrefetch = viewModel::togglePrefetch,
                            onRunProof = viewModel::runLiveProof,
                            onStop = viewModel::stopBenchmark,
                            modifier = contentModifier
                        )
                        LabTab.COMPARE_MNN -> CompareMnnScreen(
                            state = state,
                            onRunAbCompare = viewModel::runAbComparisonVsStockMnn,
                            onStop = viewModel::stopBenchmark,
                            modifier = contentModifier
                        )
                        LabTab.BLUEPRINT -> BlueprintScreen(
                            modifier = contentModifier
                        )
                    }
                }
            }
        }
    }
}
