package com.mobilervc.engine

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.util.zip.ZipInputStream

/**
 * Base models (HuBERT/ContentVec, FCPE, synthesizer templates) ship in the APK under
 * assets/rvc/ and are copied to filesDir/rvc once per app version, because ONNX Runtime
 * resolves external weight files by path. The lite APKs ship everything but the two large
 * weight files listed in weights.json; [BaseModelInstaller] builds those from public
 * checkpoints. A "base pack" zip with the same layout can be imported instead.
 */
object AssetInstaller {
    const val DIR = "rvc"
    const val WEIGHTS = "weights.json"

    fun baseDir(ctx: Context) = File(ctx.filesDir, DIR)

    fun isReady(ctx: Context): Boolean {
        val d = baseDir(ctx)
        return File(d, "hubert/manifest.json").isFile && File(d, "fcpe/manifest.json").isFile &&
            (File(d, "synth").listFiles()?.isNotEmpty() == true) && missingWeights(ctx).isEmpty()
    }

    /** Entries of weights.json whose file is not (completely) there: what a lite APK still has to build. */
    fun missingWeights(ctx: Context): List<JSONObject> {
        val d = baseDir(ctx)
        val spec = File(d, WEIGHTS).takeIf { it.isFile } ?: return emptyList()
        val files = runCatching { JSONObject(spec.readText()).getJSONArray("files") }.getOrNull() ?: return emptyList()
        return (0 until files.length()).map { files.getJSONObject(it) }
            .filter { File(d, it.getString("path")).length() != it.getLong("size") }
    }

    /** Records that [f] was built and checked (its SHA-256), so that app updates can keep it. */
    fun markBuilt(f: File, sha256: String) = File(f.path + ".sha256").writeText(sha256)

    private fun versionStamp(ctx: Context): String {
        val pi = if (Build.VERSION.SDK_INT >= 33) {
            ctx.packageManager.getPackageInfo(ctx.packageName, PackageManager.PackageInfoFlags.of(0))
        } else {
            @Suppress("DEPRECATION") ctx.packageManager.getPackageInfo(ctx.packageName, 0)
        }
        return "${pi.longVersionCode}-${pi.lastUpdateTime}"
    }

    /** Full APKs carry the weight files too; lite ones only graphs, templates and weights.json. */
    fun apkHasWeights(ctx: Context): Boolean =
        runCatching { ctx.assets.list("$DIR/hubert")?.contains("contentvec.bin") == true }.getOrDefault(false)

    fun apkHasAssets(ctx: Context): Boolean =
        runCatching { ctx.assets.list(DIR)?.contains("hubert") == true }.getOrDefault(false)

    /** Copies bundled assets if needed. progress(copiedBytes, totalBytes). */
    fun ensure(ctx: Context, progress: (Long, Long) -> Unit = { _, _ -> }): Boolean {
        val dest = baseDir(ctx)
        val stamp = File(dest, ".stamp")
        if (!apkHasAssets(ctx)) return isReady(ctx)
        val want = versionStamp(ctx)
        if (stamp.isFile && stamp.readText() == want) {
            if (isReady(ctx)) return true
            // a lite APK's files are in place and only its weights are missing: those are built
            // separately ([BaseModelInstaller]), copying again would not bring them
            if (!apkHasWeights(ctx) && File(dest, "hubert/manifest.json").isFile && File(dest, "fcpe/manifest.json").isFile) return false
        }
        val files = mutableListOf<String>()
        fun walk(path: String) {
            val children = ctx.assets.list(path) ?: emptyArray()
            if (children.isEmpty()) files += path else children.forEach { walk("$path/$it") }
        }
        walk(DIR)
        val total = files.sumOf { f -> runCatching { ctx.assets.openFd(f).use { it.length } }.getOrDefault(0L) }
        var done = 0L
        val tmp = File(ctx.filesDir, "$DIR.tmp")
        tmp.deleteRecursively()
        for (f in files) {
            val out = File(tmp, f.removePrefix("$DIR/"))
            out.parentFile?.mkdirs()
            ctx.assets.open(f).use { input -> done = copy(input, out, done, total, progress) }
        }
        File(tmp, ".stamp").writeText(want)
        keepBuiltWeights(dest, tmp)
        dest.deleteRecursively()
        if (!tmp.renameTo(dest)) throw IllegalStateException("cannot install base models")
        return isReady(ctx)
    }

    /**
     * A lite APK's new version brings new graphs but no weight files: keep the ones built for the
     * previous version when the new weights.json wants the very same bytes (by SHA-256).
     */
    private fun keepBuiltWeights(old: File, fresh: File) {
        val spec = File(fresh, WEIGHTS).takeIf { it.isFile } ?: return
        val files = runCatching { JSONObject(spec.readText()).getJSONArray("files") }.getOrNull() ?: return
        for (i in 0 until files.length()) {
            val e = files.getJSONObject(i)
            val rel = e.getString("path")
            val src = File(old, rel)
            val dst = File(fresh, rel)
            if (dst.isFile || src.length() != e.getLong("size")) continue
            val sha = e.getString("sha256")
            val recorded = File(src.path + ".sha256").takeIf { it.isFile }?.readText()?.trim()
            if ((recorded ?: MirrorDownload.sha256(src)) != sha) continue
            dst.parentFile?.mkdirs()
            if (src.renameTo(dst)) markBuilt(dst, sha)
        }
    }

    /** Installs a base pack zip (entries hubert/..., fcpe/..., synth/... optionally under rvc/). */
    fun installZip(ctx: Context, input: InputStream) {
        val tmp = File(ctx.filesDir, "$DIR.tmp")
        tmp.deleteRecursively()
        ZipInputStream(input.buffered()).use { zip ->
            while (true) {
                val e = zip.nextEntry ?: break
                val name = e.name.removePrefix("$DIR/")
                if (e.isDirectory || name.contains("..")) continue
                val out = File(tmp, name)
                out.parentFile?.mkdirs()
                out.outputStream().use { zip.copyTo(it, 1 shl 20) }
            }
        }
        if (!File(tmp, "hubert/manifest.json").isFile) {
            tmp.deleteRecursively()
            throw IllegalArgumentException("not a base pack (missing hubert/manifest.json)")
        }
        baseDir(ctx).deleteRecursively()
        tmp.renameTo(baseDir(ctx))
    }

    private fun copy(input: InputStream, out: File, start: Long, total: Long, progress: (Long, Long) -> Unit): Long {
        var done = start
        val buf = ByteArray(1 shl 20)
        out.outputStream().use { o ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                o.write(buf, 0, n)
                done += n
                progress(done, total)
            }
        }
        return done
    }
}
