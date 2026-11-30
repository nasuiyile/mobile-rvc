package com.mobilervc.engine

import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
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
                fetch()
                state = State.Verifying
                if (sha256(part()) != SHA256) {
                    part().delete()
                    throw IOException("文件校验失败，请重新下载")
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
                RvcController.message = when (t) {
                    is ModelDownloader.Cancelled -> "已暂停下载 RMVPE（已下载的部分会保留，下次接着下）"
                    is java.net.UnknownHostException, is java.net.ConnectException -> "RMVPE 下载失败：无法连接服务器，请检查网络"
                    is java.net.SocketTimeoutException -> "RMVPE 下载失败：连接超时，请稍后重试"
                    else -> "RMVPE 下载失败：${t.message ?: t}"
                }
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

    /** Fills part() up to SIZE, resuming what is there; tries the next source when one fails. */
    private fun fetch() {
        var last: Throwable? = null
        for (round in 0 until 2) {
            for ((name, url) in SOURCES) {
                val f = part()
                if (f.length() == SIZE) return
                if (f.length() > SIZE) f.delete()
                try {
                    fetchFrom(name, url, f)
                    if (f.length() == SIZE) return
                } catch (c: ModelDownloader.Cancelled) {
                    throw c
                } catch (t: Throwable) {
                    Log.w(TAG, "$name: ${t.message}")
                    last = t
                }
            }
        }
        throw last ?: IOException("下载不完整")
    }

    private fun fetchFrom(name: String, url: String, f: File) {
        var have = f.length()
        state = State.Downloading(have, SIZE, name)
        val conn = ModelDownloader.open(url, from = have)
        try {
            val resumed = conn.responseCode == 206
            if (!resumed) have = 0  // whole file from the start
            val total = if (conn.contentLengthLong > 0) conn.contentLengthLong + have else -1L
            if (total > 0 && total != SIZE) throw IOException("$name 上的文件大小不对（$total 字节）")
            conn.inputStream.use { input ->
                FileOutputStream(f, resumed).use { out ->
                    val buf = ByteArray(1 shl 16)
                    var lastReport = 0L
                    while (true) {
                        if (cancel) throw ModelDownloader.Cancelled()
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        have += n
                        if (have - lastReport >= (1 shl 20)) {
                            lastReport = have
                            state = State.Downloading(have, SIZE, name)
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
