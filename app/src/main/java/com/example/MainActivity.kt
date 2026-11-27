package com.example

import android.os.Bundle
import androidx.activity.ComponentActivity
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
import androidx.compose.material.icons.filled.Architecture
import androidx.compose.material.icons.filled.CompareArrows
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.outlined.Architecture
import androidx.compose.material.icons.outlined.CompareArrows
import androidx.compose.material.icons.outlined.Speed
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
import com.example.ui.screens.CompareMnnScreen
import com.example.ui.screens.LiveProofScreen
import com.example.ui.theme.BoneWhite
import com.example.ui.theme.CarbonSurface
import com.example.ui.theme.ObsidianBg
import com.example.ui.theme.Qwen4BitTheme
import com.example.ui.theme.SignalCrimson
import com.example.ui.theme.SignalCrimsonContainer
import com.example.ui.theme.SlateMuted
import com.example.viewmodel.BenchmarkViewModel

private enum class LabTab(
    val labelRes: Int,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector,
    val tag: String
) {
    LIVE_PROOF(R.string.tab_live_proof, Icons.Filled.Speed, Icons.Outlined.Speed, "nav_live_proof"),
    COMPARE_MNN(R.string.tab_compare_mnn, Icons.Filled.CompareArrows, Icons.Outlined.CompareArrows, "nav_compare_mnn"),
    BLUEPRINT(R.string.tab_blueprint, Icons.Filled.Architecture, Icons.Outlined.Architecture, "nav_blueprint")
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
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
    var currentTab by rememberSaveable { mutableStateOf(LabTab.LIVE_PROOF) }

    // Return to primary Live Proof screen when pressing Back on secondary tabs
    BackHandler(enabled = currentTab != LabTab.LIVE_PROOF) {
        currentTab = LabTab.LIVE_PROOF
    }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(ObsidianBg)
    ) {
        val useNavRail = maxWidth >= 600.dp

        Scaffold(
            modifier = Modifier.fillMaxSize(),
            containerColor = ObsidianBg,
            contentWindowInsets = WindowInsets.safeDrawing,
            bottomBar = {
                if (!useNavRail) {
                    NavigationBar(
                        containerColor = CarbonSurface,
                        contentColor = BoneWhite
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
                                    selectedIconColor = BoneWhite,
                                    selectedTextColor = BoneWhite,
                                    indicatorColor = SignalCrimson,
                                    unselectedIconColor = SlateMuted,
                                    unselectedTextColor = SlateMuted
                                ),
                                modifier = Modifier.testTag(tab.tag)
                            )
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
                        containerColor = CarbonSurface,
                        contentColor = BoneWhite,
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
                                    selectedIconColor = BoneWhite,
                                    selectedTextColor = BoneWhite,
                                    indicatorColor = SignalCrimsonContainer,
                                    unselectedIconColor = SlateMuted,
                                    unselectedTextColor = SlateMuted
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
