package com.mobilervc.engine

import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest

/**
 * One file that several mirrors serve byte for byte: downloaded into [part] (resuming what is
 * there, trying the next mirror when one fails), then checked against [size] and [sha256].
 * [sources]: display name to URL, tried in order.
 */
class MirrorDownload(
    private val sources: List<Pair<String, String>>,
    val size: Long,
    private val sha256: String,
    val part: File,
) {
    /** Bytes already on disk (an interrupted download). */
    val partial get() = part.takeIf { it.isFile }?.length()?.takeIf { it <= size } ?: 0L

    /** Fills [part] and checks it; throws ModelDownloader.Cancelled or an IOException. */
    fun run(cancelled: () -> Boolean, progress: (done: Long, source: String) -> Unit, verifying: () -> Unit = {}) {
        fetch(cancelled, progress)
        verifying()
        if (sha256(part) != sha256) {
            part.delete()
            throw IOException("文件校验失败，请重新下载")
        }
    }

    private fun fetch(cancelled: () -> Boolean, progress: (Long, String) -> Unit) {
        var last: Throwable? = null
        for (round in 0 until 2) {
            for ((i, src) in sources.withIndex()) {
                val (name, url) = src
                if (part.length() == size) return
                if (part.length() > size) part.delete()
                try {
                    // first round: leave a mirror that crawls for the next one (the bytes are kept)
                    fetchFrom(name, url, cancelled, progress, leaveIfSlow = round == 0 && i < sources.size - 1)
                    if (part.length() == size) return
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

    private fun fetchFrom(name: String, url: String, cancelled: () -> Boolean, progress: (Long, String) -> Unit, leaveIfSlow: Boolean) {
        var have = part.length()
        progress(have, name)
        val conn = ModelDownloader.open(url, from = have)
        try {
            val resumed = conn.responseCode == 206
            if (!resumed) have = 0  // whole file from the start
            val total = if (conn.contentLengthLong > 0) conn.contentLengthLong + have else -1L
            if (total > 0 && total != size) throw IOException("$name 上的文件大小不对（$total 字节）")
            part.parentFile?.mkdirs()
            conn.inputStream.use { input ->
                FileOutputStream(part, resumed).use { out ->
                    val buf = ByteArray(1 shl 16)
                    var lastReport = 0L
                    var windowStart = System.nanoTime()
                    var windowBytes = 0L
                    while (true) {
                        if (cancelled()) throw ModelDownloader.Cancelled()
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        have += n
                        windowBytes += n
                        val secs = (System.nanoTime() - windowStart) / 1e9
                        if (secs >= SLOW_WINDOW_S) {
                            if (leaveIfSlow && windowBytes / secs < SLOW_BYTES_PER_S) throw IOException("$name 太慢，换下一个")
                            windowStart = System.nanoTime()
                            windowBytes = 0
                        }
                        if (have - lastReport >= (1 shl 20)) {
                            lastReport = have
                            progress(have, name)
                        }
                    }
                }
            }
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        private const val TAG = "MirrorDownload"
        private const val SLOW_WINDOW_S = 15.0
        private const val SLOW_BYTES_PER_S = 100_000.0

        fun sha256(f: File): String {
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

        /** User-facing reason for a failed download of [what] ("RMVPE", "基础模型"). */
        fun describe(what: String, t: Throwable): String {
            val w = if (what.first().code < 128) " $what " else what  // spaces around Latin names only
            return when (t) {
                is ModelDownloader.Cancelled -> "已暂停下载${w.trimEnd()}（已下载的部分会保留，下次接着下）"
                is java.net.UnknownHostException, is java.net.ConnectException -> "${w.trimStart()}下载失败：无法连接服务器，请检查网络"
                is java.net.SocketTimeoutException -> "${w.trimStart()}下载失败：连接超时，请稍后重试"
                else -> "${w.trimStart()}下载失败：${t.message ?: t}"
            }
        }
    }
}
