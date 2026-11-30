package com.mobilervc.engine

import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.io.IOException
import java.util.concurrent.Executors

/**
 * The RMVPE pitch model, downloaded when the user asks for it (it is not in the APK): RVC's
 * original rmvpe.pt (181 MB) from public ModelScope mirrors, which mainland China reaches
 * without a VPN, with HuggingFace as the last resort. Interrupted downloads resume; the file
 * must have the official size and SHA-256. The native side then writes the app's weight file
 * from it (filesDir/rmvpe, see cpp/engine/f0_models.hpp) and the download is deleted.
 */
object RmvpeInstaller {
    private const val TAG = "RmvpeInstaller"
    private const val SHA256 = "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"
    const val SIZE = 181184272L

    /** Same file (same SHA-256) everywhere; tried in this order. */
    private val SOURCES = listOf(
        "魔搭社区" to "https://www.modelscope.cn/models/NaClNeZn/RVC-Basic-Model/resolve/master/assets/rmvpe/rmvpe.pt",
        "魔搭社区（镜像 2）" to "https://www.modelscope.cn/models/weizuo/rvc-model/resolve/master/assets/rmvpe/rmvpe.pt",
        "魔搭社区（镜像 3）" to "https://www.modelscope.cn/models/AIDub/RVC/resolve/master/assets/rmvpe/rmvpe.pt",
        "魔搭社区（镜像 4）" to "https://www.modelscope.cn/models/jaman21/rmvpe/resolve/master/rmvpe.pt",
        "HuggingFace" to "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
    )

    sealed class State {
        /** Not usable; [reason] says why (not downloaded, outdated, damaged). [partial]: bytes of an interrupted download. */
        data class Absent(val reason: String, val partial: Long = 0) : State()
        data class Downloading(val done: Long, val total: Long, val source: String) : State()
        object Verifying : State()
        object Installing : State()
        object Ready : State()
    }

    private lateinit var app: Context
    private val io = Executors.newSingleThreadExecutor()
    @Volatile private var cancel = false

    var state by mutableStateOf<State>(State.Absent("RMVPE 模型还没有下载"))
        private set

    fun dir(ctx: Context) = File(ctx.filesDir, "rmvpe")
    private fun part() = File(app.filesDir, "rmvpe.pt.part")

    fun init(ctx: Context) {
        if (::app.isInitialized) return
        app = ctx.applicationContext
    }

    val ready get() = state == State.Ready
    /** The graph template it is installed with is there (also before a lite APK's base weights are). */
    val canInstall get() = ::app.isInitialized && File(AssetInstaller.baseDir(app), "rmvpe/manifest.json").isFile
    val busy get() = state is State.Downloading || state == State.Verifying || state == State.Installing

    /** Re-reads what is installed (after the base models are ready, or an app update). */
    fun refresh() = io.execute { if (!busy) state = check() }

    private fun check(): State {
        val why = Native.rmvpeStatus(AssetInstaller.baseDir(app).absolutePath, dir(app).absolutePath)
        return if (why.isEmpty()) State.Ready else State.Absent(why, part().takeIf { it.isFile }?.length() ?: 0L)
    }

    fun download() {
        if (busy) return
        cancel = false
        state = State.Downloading(part().takeIf { it.isFile }?.length() ?: 0L, SIZE, SOURCES.first().first)
        io.execute {
            try {
                MirrorDownload(SOURCES, SIZE, SHA256, part()).run({ cancel }, { done, src -> state = State.Downloading(done, SIZE, src) }) {
                    state = State.Verifying
                }
                state = State.Installing
                val r = org.json.JSONObject(Native.installRmvpe(AssetInstaller.baseDir(app).absolutePath, part().absolutePath, dir(app).absolutePath))
                if (r.has("error")) throw IOException(r.getString("error"))
                part().delete()
                state = check()
                RvcController.message = if (state == State.Ready) "RMVPE 已安装" else (state as? State.Absent)?.reason
            } catch (t: Throwable) {
                Log.e(TAG, "download", t)
                state = check()
                RvcController.message = MirrorDownload.describe("RMVPE", t)
            }
        }
    }

    fun cancel() {
        cancel = true
    }

    /** Frees the space (181 MB); the method can be downloaded again later. */
    fun delete() = io.execute {
        if (busy) return@execute
        dir(app).deleteRecursively()
        part().delete()
        state = check()
    }
}
