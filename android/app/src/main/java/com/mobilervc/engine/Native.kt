package com.mobilervc.engine

/** JNI surface of librvc.so. Every String result is JSON; failures carry an "error" key. */
object Native {
    init {
        System.loadLibrary("rvc")
    }

    @JvmStatic external fun create(assetsDir: String): Long
    @JvmStatic external fun destroy(handle: Long)
    @JvmStatic external fun importModel(assetsDir: String, pth: String, index: String, outDir: String, name: String): String
    @JvmStatic external fun inspectModel(assetsDir: String, pth: String): String
    @JvmStatic external fun attachIndex(modelDir: String, index: String): String
    /** Builds the RMVPE pitch model in [dir] from RVC's rmvpe.pt (checked beforehand): "{}" or {"error"}. */
    @JvmStatic external fun installRmvpe(assetsDir: String, pt: String, dir: String): String
    /** Writes [out] (contentvec.bin / fcpe.bin) from its public checkpoint; [specJson]: its weights.json entry. */
    @JvmStatic external fun buildWeights(specJson: String, checkpoint: String, out: String): String
    /** "" when [dir] holds a usable RMVPE model, else the reason (shown to the user). */
    @JvmStatic external fun rmvpeStatus(assetsDir: String, dir: String): String
    @JvmStatic external fun load(handle: Long, modelDir: String, configJson: String): String
    @JvmStatic external fun start(handle: Long, optionsJson: String, captureFd: Int, playbackFd: Int): String
    @JvmStatic external fun stop(handle: Long)
    /** Virtual-mic mode (decided by the shell service): 0 idle, 1 capture here, 2 shell captures. */
    @JvmStatic external fun setCaptureMode(handle: Long, mode: Int)
    @JvmStatic external fun setParams(
        handle: Long, pitch: Float, formant: Float, indexRate: Float, rmsMix: Float, threshold: Float,
        inputNoiseReduce: Boolean, outputNoiseReduce: Boolean,
    )
    @JvmStatic external fun status(handle: Long): String
    @JvmStatic external fun bench(handle: Long, iters: Int): String
    @JvmStatic external fun deviceInfo(): String
    // ---- offline conversion of media files (RVC 模型推理); see cpp/engine/offline.hpp
    /** {"duration_s","sample_rate","channels","mime"} of the file's first audio track, or {"error"}. */
    @JvmStatic external fun probeAudio(path: String): String
    /**
     * Converts [input] into [output] ("wav" or "m4a"); blocks until done, cancelled ({"error":"cancelled"})
     * or failed. cfg: {"threads","affinity","fp16","sid","rmvpe_dir"}; params: pitch, index_rate, rms_mix_rate,
     * protect, f0_method ("fcpe" | "pm" | "harvest" | "rmvpe").
     * Unloads the realtime models: [load] them again before starting realtime conversion.
     */
    @JvmStatic external fun convertFile(
        handle: Long, modelDir: String, cfgJson: String, paramsJson: String, input: String, output: String, format: String,
    ): String
    @JvmStatic external fun offlineProgress(handle: Long): Float
    @JvmStatic external fun cancelOffline(handle: Long)
    /** Frees the offline models (no-op while converting). */
    @JvmStatic external fun releaseOffline(handle: Long)
    /** Returns [readFd, writeFd] of a pipe with a 1 MiB kernel buffer. */
    @JvmStatic external fun createPipe(): IntArray?
}
