package com.mobilervc.engine

import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.concurrent.Executors
import java.util.zip.ZipFile

/**
 * The lite APKs' one-click download of the base weights (HuBERT 189 MB, FCPE 43 MB). They are
 * not hosted by us: the original checkpoints the exports were made from have public copies on
 * ModelScope (and FCPE's inside the torchfcpe package on Chinese PyPI mirrors), reachable
 * without a VPN. The files download at the same time, each from its own mirrors (resumable,
 * SHA-256 checked); each weight file is written natively from its checkpoint as soon as that
 * one is complete (assets/weights.json says which tensor goes where) and checked against the
 * SHA-256 of the one in the full APKs, then the checkpoint is deleted.
 */
object BaseModelInstaller {
    private const val TAG = "BaseModelInstaller"

    /** Where one weight file stands while [running]. */
    sealed class Item {
        data class Downloading(val done: Long, val total: Long, val source: String) : Item()
        object Building : Item()
        object Done : Item()
        data class Failed(val reason: String) : Item()
    }

    private lateinit var app: Context
    private val coordinator = Executors.newSingleThreadExecutor()
    @Volatile private var cancel = false
    private val lock = Any()

    var running by mutableStateOf(false)
        private set
    /** Per weight file (label: "HuBERT", "FCPE"), in weights.json order. */
    var items by mutableStateOf<Map<String, Item>>(emptyMap())
        private set

    fun init(ctx: Context) {
        if (::app.isInitialized) return
        app = ctx.applicationContext
    }

    val busy get() = running
    private val dlDir get() = File(app.filesDir, "base_download")

    private fun set(label: String, item: Item) = synchronized(lock) {
        items = LinkedHashMap(items).apply { put(label, item) }
    }

    /** The weight files still to build, with the checkpoint bytes still to download and already there. */
    data class Need(val labels: List<String>, val total: Long, val partial: Long)

    fun need(): Need? {
        val missing = AssetInstaller.missingWeights(app)
        if (missing.isEmpty()) return null
        return Need(missing.map { it.getString("label") }, missing.sumOf { it.getJSONObject("checkpoint").getLong("size") },
            missing.sumOf { partialOf(it) })
    }

    private fun partialOf(e: JSONObject): Long {
        val ck = e.getJSONObject("checkpoint")
        val size = ck.getLong("size")
        return maxOf(File(dlDir, ck.getString("name")).length(), File(dlDir, ck.getString("name") + ".part").length()).coerceAtMost(size)
    }

    fun download() {
        if (running) return
        val missing = AssetInstaller.missingWeights(app)
        if (missing.isEmpty()) return
        cancel = false
        running = true
        items = LinkedHashMap<String, Item>().apply {
            for (e in missing) put(e.getString("label"), Item.Downloading(partialOf(e), e.getJSONObject("checkpoint").getLong("size"), ""))
        }
        coordinator.execute {
            // one thread per file: they download, build and fail independently
            val pool = Executors.newFixedThreadPool(missing.size)
            val errors = missing.map { e ->
                pool.submit<Throwable?> {
                    val label = e.getString("label")
                    try {
                        install(e)
                        set(label, Item.Done)
                        null
                    } catch (t: Throwable) {
                        Log.e(TAG, label, t)
                        set(label, Item.Failed(MirrorDownload.describe(label, t)))
                        t
                    }
                }
            }.mapNotNull { it.get() }
            pool.shutdown()
            if (errors.isEmpty()) dlDir.deleteRecursively()
            running = false
            items = emptyMap()
            if (errors.isEmpty()) {
                RvcController.baseModelsInstalled()
            } else {
                val first = errors.firstOrNull { it is ModelDownloader.Cancelled } ?: errors.first()
                RvcController.message = MirrorDownload.describe("基础模型", first) +
                    if (errors.size < missing.size && first !is ModelDownloader.Cancelled) "\n（其余的已下载好）" else ""
            }
        }
    }

    /** Pauses every download (what is there is kept). */
    fun cancel() {
        cancel = true
    }

    private fun install(e: JSONObject) {
        val label = e.getString("label")
        val ck = e.getJSONObject("checkpoint")
        val ckFile = File(dlDir, ck.getString("name"))
        dlDir.mkdirs()
        if (!(ckFile.length() == ck.getLong("size") && MirrorDownload.sha256(ckFile) == ck.getString("sha256"))) {
            ckFile.delete()
            fetchCheckpoint(label, ck, e.getJSONArray("sources"), ckFile)
        }
        set(label, Item.Building)
        val out = File(AssetInstaller.baseDir(app), e.getString("path"))
        out.parentFile?.mkdirs()
        val r = JSONObject(Native.buildWeights(e.toString(), ckFile.absolutePath, out.absolutePath))
        if (r.has("error")) throw IOException(r.getString("error"))
        val sha = e.getString("sha256")
        if (out.length() != e.getLong("size") || MirrorDownload.sha256(out) != sha) {
            out.delete()
            throw IOException("$label 生成的文件校验失败")
        }
        AssetInstaller.markBuilt(out, sha)
        ckFile.delete()
    }

    /** Into [dst]: from the first source that works (a file on mirrors, or an entry of a zip on mirrors). */
    private fun fetchCheckpoint(label: String, ck: JSONObject, sources: JSONArray, dst: File) {
        val size = ck.getLong("size")
        var last: Throwable? = null
        for (i in 0 until sources.length()) {
            val s = sources.getJSONObject(i)
            val mirrors = s.getJSONArray("mirrors").let { a -> (0 until a.length()).map { a.getJSONArray(it).let { m -> m.getString(0) to m.getString(1) } } }
            try {
                if (s.getString("kind") == "zip") {
                    val zipSize = s.getLong("size")
                    val zip = MirrorDownload(mirrors, zipSize, s.getString("sha256"), File(dlDir, s.getString("name") + ".part"))
                    zip.run({ cancel }, { done, src -> set(label, Item.Downloading(done, zipSize, src)) }) { set(label, Item.Building) }
                    ZipFile(zip.part).use { z ->
                        val entry = z.getEntry(s.getString("entry")) ?: throw IOException("安装包里没有 ${s.getString("entry")}")
                        z.getInputStream(entry).use { input -> dst.outputStream().use { input.copyTo(it, 1 shl 20) } }
                    }
                    zip.part.delete()
                    if (dst.length() != size || MirrorDownload.sha256(dst) != ck.getString("sha256")) {
                        dst.delete()
                        throw IOException("$label：安装包里的文件校验失败")
                    }
                } else {
                    val d = MirrorDownload(mirrors, size, ck.getString("sha256"), File(dlDir, dst.name + ".part"))
                    d.run({ cancel }, { done, src -> set(label, Item.Downloading(done, size, src)) }) { set(label, Item.Building) }
                    if (!d.part.renameTo(dst)) throw IOException("无法保存 ${dst.name}")
                }
                return
            } catch (c: ModelDownloader.Cancelled) {
                throw c
            } catch (t: Throwable) {
                Log.w(TAG, "$label source ${i + 1}: ${t.message}")
                last = t
            }
        }
        throw last ?: IOException("$label 下载失败")
    }
}
