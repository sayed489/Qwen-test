package com.example.engine

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

enum class LlmBackendOption(val label: String, val detail: String) {
    CPU("CPU (KleidiAI / XNNPACK)", "ARM64 I8MM + SDOT + NEON 4-bit kernels"),
    GPU("GPU (OpenCL / Vulkan)", "Adreno / Mali mobile GPU acceleration")
}

data class DownloadableModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val downloadUrl: String,
    val approxSizeMb: Int,
    val quantLabel: String,
    val description: String
)

data class RealStreamChunk(
    val deltaText: String,
    val fullText: String,
    val ttftMs: Double?,
    val decodeTokPerSec: Double?,
    val estOutputTokens: Int,
    val isDone: Boolean
)

object ModelCatalog {
    val models: List<DownloadableModelSpec> = listOf(
        DownloadableModelSpec(
            id = "qwen3_06b_int4",
            displayName = "Qwen3-0.6B (4-Bit INT4)",
            fileName = "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm",
            downloadUrl = "https://huggingface.co/litert-community/Qwen3-0.6B/resolve/main/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm",
            approxSizeMb = 328,
            quantLabel = "INT4 Block-32",
            description = "Real Qwen3 0.6B weights • 4-bit block-32 • CPU KleidiAI + GPU ready • 4K context"
        ),
        DownloadableModelSpec(
            id = "qwen3_06b_int8",
            displayName = "Qwen3-0.6B (8-Bit INT8)",
            fileName = "Qwen3-0.6B.litertlm",
            downloadUrl = "https://huggingface.co/litert-community/Qwen3-0.6B/resolve/main/Qwen3-0.6B.litertlm",
            approxSizeMb = 586,
            quantLabel = "INT8 Dynamic",
            description = "Higher precision 8-bit baseline to compare directly against 4-bit on your phone"
        )
    )
}

class RealLlmRuntime(private val context: Context) {

    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    var loadedModelPath: String? = null
        private set
    var loadedModelName: String? = null
        private set
    var activeBackend: LlmBackendOption = LlmBackendOption.CPU
        private set

    fun modelsDir(): File = File(context.filesDir, "litertlm_models").apply { mkdirs() }

    fun getDownloadedFile(spec: DownloadableModelSpec): File? {
        val f = File(modelsDir(), spec.fileName)
        return if (f.exists() && f.length() > 10L * 1024L * 1024L) f else null
    }

    fun listDownloadedModels(): List<File> {
        return modelsDir().listFiles()
            ?.filter { it.isFile && it.name.endsWith(".litertlm", ignoreCase = true) && it.length() > 10L * 1024L * 1024L }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()
    }

    suspend fun downloadModel(
        spec: DownloadableModelSpec,
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit
    ): File = withContext(Dispatchers.IO) {
        val destFile = File(modelsDir(), spec.fileName)
        val tmpFile = File(modelsDir(), "${spec.fileName}.part")
        if (tmpFile.exists()) tmpFile.delete()

        val request = Request.Builder()
            .url(spec.downloadUrl)
            .header("User-Agent", "Qwen4BitLab-Android/1.0")
            .build()

        httpClient.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IllegalStateException("HTTP ${response.code}: Failed to download ${spec.displayName}")
            }
            val body = response.body ?: throw IllegalStateException("Empty download response")
            val total = body.contentLength().takeIf { it > 0 } ?: (spec.approxSizeMb.toLong() * 1024L * 1024L)

            body.byteStream().use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buffer = ByteArray(128 * 1024)
                    var downloaded = 0L
                    var lastEmit = 0L
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buffer)
                        if (read == -1) break
                        output.write(buffer, 0, read)
                        downloaded += read
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 150L) {
                            lastEmit = now
                            onProgress(downloaded, total)
                        }
                    }
                    output.flush()
                    onProgress(downloaded, total)
                }
            }
        }

        if (destFile.exists()) destFile.delete()
        if (!tmpFile.renameTo(destFile)) {
            tmpFile.copyTo(destFile, overwrite = true)
            tmpFile.delete()
        }
        destFile
    }

    suspend fun importLocalModelUri(
        uri: Uri,
        onProgress: (copiedBytes: Long, totalBytes: Long) -> Unit
    ): File = withContext(Dispatchers.IO) {
        val cr = context.contentResolver
        var fileName = "custom_model.litertlm"
        var totalBytes = 0L
        cr.query(uri, null, null, null, null)?.use { cursor ->
            val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
            if (cursor.moveToFirst()) {
                if (nameIdx >= 0) fileName = cursor.getString(nameIdx) ?: fileName
                if (sizeIdx >= 0) totalBytes = cursor.getLong(sizeIdx)
            }
        }
        if (!fileName.endsWith(".litertlm", ignoreCase = true)) {
            throw IllegalArgumentException(
                "Selected '$fileName'. Real on-device chat requires a .litertlm model file (or tap Download Qwen3-0.6B 4-Bit above)."
            )
        }
        val destFile = File(modelsDir(), fileName)
        cr.openInputStream(uri)?.use { input ->
            FileOutputStream(destFile).use { output ->
                val buffer = ByteArray(128 * 1024)
                var copied = 0L
                var lastEmit = 0L
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val read = input.read(buffer)
                    if (read == -1) break
                    output.write(buffer, 0, read)
                    copied += read
                    val now = System.currentTimeMillis()
                    if (now - lastEmit >= 150L) {
                        lastEmit = now
                        onProgress(copied, if (totalBytes > 0) totalBytes else copied)
                    }
                }
                output.flush()
                onProgress(copied, if (totalBytes > 0) totalBytes else copied)
            }
        } ?: throw IllegalStateException("Unable to read selected file.")
        destFile
    }

    suspend fun initializeModel(
        modelFile: File,
        backendOption: LlmBackendOption
    ): Long = withContext(Dispatchers.IO) {
        close()
        val cacheDir = File(context.cacheDir, "litertlm_cache").apply { mkdirs() }
        val t0 = System.nanoTime()

        val selectedBackend = when (backendOption) {
            LlmBackendOption.CPU -> Backend.CPU()
            LlmBackendOption.GPU -> Backend.GPU()
        }

        val config = EngineConfig(
            modelPath = modelFile.absolutePath,
            backend = selectedBackend,
            cacheDir = cacheDir.absolutePath
        )

        val newEngine = Engine(config)
        newEngine.initialize()
        val newConversation = newEngine.createConversation()

        engine = newEngine
        conversation = newConversation
        loadedModelPath = modelFile.absolutePath
        loadedModelName = modelFile.name
        activeBackend = backendOption

        (System.nanoTime() - t0) / 1_000_000L
    }

    suspend fun resetConversation() = withContext(Dispatchers.IO) {
        val activeEngine = engine ?: return@withContext
        try {
            conversation?.close()
        } catch (_: Throwable) {
        }
        conversation = activeEngine.createConversation()
    }

    fun isReady(): Boolean = engine != null && conversation != null

    fun streamRealReply(prompt: String): Flow<RealStreamChunk> = flow {
        val activeConversation = conversation
            ?: throw IllegalStateException("No real model loaded. Download Qwen3-0.6B 4-Bit first.")

        val startNs = System.nanoTime()
        var firstTokenNs = 0L
        var chunkCount = 0
        val sb = StringBuilder()

        activeConversation.sendMessageAsync(prompt).collect { message ->
            currentCoroutineContext().ensureActive()
            val delta = message.toString()
            if (delta.isNotEmpty()) {
                val nowNs = System.nanoTime()
                if (firstTokenNs == 0L) {
                    firstTokenNs = nowNs
                }
                chunkCount++
                sb.append(delta)

                val ttftMs = (firstTokenNs - startNs) / 1_000_000.0
                val decodeSec = (nowNs - firstTokenNs) / 1_000_000_000.0
                // LiteRT-LM streams 1 token per emitted Message chunk; also cross-check with word/char count
                val tps = if (decodeSec > 0.02 && chunkCount > 1) {
                    (chunkCount - 1).toDouble() / decodeSec
                } else null

                emit(
                    RealStreamChunk(
                        deltaText = delta,
                        fullText = sb.toString(),
                        ttftMs = ttftMs,
                        decodeTokPerSec = tps,
                        estOutputTokens = chunkCount,
                        isDone = false
                    )
                )
            }
        }

        val endNs = System.nanoTime()
        val finalTtftMs = if (firstTokenNs > 0L) (firstTokenNs - startNs) / 1_000_000.0 else (endNs - startNs) / 1_000_000.0
        val finalDecodeSec = if (firstTokenNs > 0L) (endNs - firstTokenNs) / 1_000_000_000.0 else 0.0
        val finalTps = if (finalDecodeSec > 0.01 && chunkCount > 1) {
            (chunkCount - 1).toDouble() / finalDecodeSec
        } else null

        emit(
            RealStreamChunk(
                deltaText = "",
                fullText = sb.toString(),
                ttftMs = finalTtftMs,
                decodeTokPerSec = finalTps,
                estOutputTokens = chunkCount,
                isDone = true
            )
        )
    }.flowOn(Dispatchers.IO)

    fun close() {
        try {
            conversation?.close()
        } catch (_: Throwable) {
        }
        try {
            engine?.close()
        } catch (_: Throwable) {
        }
        conversation = null
        engine = null
        loadedModelPath = null
        loadedModelName = null
    }
}
