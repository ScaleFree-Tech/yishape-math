package com.yishape.lab.math.compute.gpu;

import java.lang.reflect.Method;

import com.yishape.lab.util.YishapeLogger;

/**
 * Reflective bridge to the optional GPU module ({@code yishape-math-gpu}).
 * If the JAR is absent, all methods return null / false.
 * Analogous to {@link com.yishape.lab.math.compute.hpc.HpcOptionalRuntime}.
 *
 * <p><b>Scope (2026-10-06 migration):</b> whole-graph surface only — YSGP graph
 * execution, cached steps, and lifecycle queries. The per-op compute try* methods
 * (matMul/elementwise/activation/reduce/norm/conv/…) were removed: per-op GPU
 * interaction was a bug factory with no payoff (see
 * {@code private_docs/2026-10-05-gpu-per-op-to-whole-graph-assessment.md}).</p>
 */
public final class GpuOptionalRuntime {

    private static final YishapeLogger log = YishapeLogger.getLogger(GpuOptionalRuntime.class);
    private static final String GPU_CLASS = "com.yishape.lab.gpu.YishapeGpu";

    /** Track whether we've already warned about GPU unavailability (once per JVM). */
    private static volatile boolean GPU_UNAVAILABLE_WARNED = false;
    /** Track whether we've warned about isolated worker failure (once per JVM). */
    private static volatile boolean GPU_ISOLATED_FAIL_WARNED = false;

    private static final Class<?> GPU;
    private static final Method M_IS_AVAILABLE;
    private static final Method M_DEVICE_NAME;
    /** True when YishapeGpu.executeGraphBinaryIsolated is available. */
    private static final boolean HAS_ISOLATED_WORKER;

    static {
        Class<?> c = null;
        try {
            c = Class.forName(GPU_CLASS);
        } catch (ReflectiveOperationException | LinkageError e) {
            // GPU module not on classpath
        }
        GPU = c;

        if (c != null) {
            M_IS_AVAILABLE = probe(c, "isAvailable");
            M_DEVICE_NAME = probe(c, "deviceName");
        } else {
            M_IS_AVAILABLE = null;
            M_DEVICE_NAME = null;
        }

        // Detect whether the process-isolated worker subprocess is available.
        // When available, GPU graph execution runs in a separate process, avoiding
        // wgpu Device creation in the JVM (which triggers Storage::remove abort).
        boolean hasWorker = false;
        if (GPU != null) {
            try {
                hasWorker = GPU.getMethod("executeGraphBinaryIsolated", byte[].class) != null;
            } catch (NoSuchMethodException e) {
                // Worker method not available in this version of yishape-math-gpu
            }
        }
        HAS_ISOLATED_WORKER = hasWorker;
    }

    private GpuOptionalRuntime() {}

    /**
     * 一次检测结果缓存，整个 JVM 运行周期内不重复检测。
     */
    private static volatile Boolean gpuAvailable = null;

    public static boolean isExtensionPresent() { return GPU != null; }

    /**
     * Returns true if the process-isolated GPU worker subprocess is available.
     * When true, GPU graph execution avoids creating a wgpu Device in the JVM
     * (circumventing the wgpu 29.0.3 Storage::remove race condition).
     */
    public static boolean hasIsolatedWorker() { return HAS_ISOLATED_WORKER; }

    /**
     * 检测 GPU 是否可用（首次调用检测并缓存，后续直接返回缓存结果）。
     */
    public static boolean isGpuAvailable() {
        // Respect GpuSwitch — when disabled, GPU is never available
        if (!GpuSwitch.isEnabled()) {
            return false;
        }
        if (gpuAvailable != null) {
            return gpuAvailable;
        }
        if (M_IS_AVAILABLE == null) {
            gpuAvailable = false;
            return false;
        }
        try {
            gpuAvailable = (Boolean) M_IS_AVAILABLE.invoke(null);
        } catch (Exception e) {
            gpuAvailable = false;
        }
        if (gpuAvailable) {
            String deviceName = tryDeviceName();
            log.info("GPU detected and available: {}", deviceName != null ? deviceName : "unknown device");
        }
        return gpuAvailable;
    }

    public static String tryDeviceName() {
        if (M_DEVICE_NAME == null) return null;
        try { return (String) M_DEVICE_NAME.invoke(null); }
        catch (Exception e) { return null; }
    }

    /** Lifecycle: shut down GPU workers/contexts. Safe no-op when GPU is absent. */
    public static void tryShutdown() {
        if (GPU == null) return;
        try {
            Method m = GPU.getMethod("shutdown");
            m.invoke(null);
        } catch (Exception e) {
            log.debug("GPU shutdown failed", e);
        }
    }

    // ==================== Whole-graph execution ====================

    public static String tryExecuteGraph(String json) {
        if (GPU == null || !isGpuAvailable()) return null;
        try {
            Method m = GPU.getMethod("executeGraph", String.class);
            Object out = m.invoke(null, json);
            return (out instanceof String s) ? s : null;
        } catch (NoSuchMethodException e) {
            return null;
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryExecuteGraph", e);
            return null;
        }
    }

    /**
     * Binary graph execution via YSGP protocol. Returns raw result bytes, or null.
     *
     * <p>Tries the process-isolated worker subprocess first ({@code executeGraphBinaryIsolated}),
     * which avoids creating a wgpu GPU context in the current process (circumventing the
     * wgpu 29.0.3 Storage::remove race condition). If the isolated worker is available but
     * fails, returns null immediately — does NOT fall back to in-process execution (which
     * would create a wgpu Device in the JVM and trigger the Storage::remove abort).</p>
     */
    public static byte[] tryExecuteGraphBinary(byte[] data) {
        if (GPU == null || !isGpuAvailable()) {
            if (!GPU_UNAVAILABLE_WARNED) {
                GPU_UNAVAILABLE_WARNED = true;
                log.warn("GPU binary execution unavailable (GPU class={}, available={}) — using CPU",
                    GPU != null ? "loaded" : "not found", isGpuAvailable());
            }
            return null;
        }
        // Priority 1: Try process-isolated worker subprocess (no GPU context created)
        try {
            Method isolatedM = GPU.getMethod("executeGraphBinaryIsolated", byte[].class);
            byte[] isolatedResult = (byte[]) isolatedM.invoke(null, (Object) data);
            if (isolatedResult != null && isolatedResult.length > 0) {
                return isolatedResult;
            }
            // Isolated worker exists but failed (worker crashed with Storage::remove).
            // Do NOT fall back to in-process — that would create a wgpu Device in the
            // JVM and trigger the same Storage::remove non-unwinding abort.
            // Returning null lets callers fall back to CPU/HPC safely.
            if (!GPU_ISOLATED_FAIL_WARNED) {
                GPU_ISOLATED_FAIL_WARNED = true;
                log.warn("GPU isolated worker returned null (daemon may have crashed or GPU unavailable) — using CPU. "
                    + "Subsequent isolated worker failures suppressed.");
            } else if (log.isDebugEnabled()) {
                log.debug("GPU isolated worker returned null — using CPU fallback");
            }
            return null;
        } catch (NoSuchMethodException e) {
            // executeGraphBinaryIsolated not available (older yishape-math-gpu) — fall through
            // to the legacy in-process path below. This is the ONLY case that falls through.
        } catch (ReflectiveOperationException | LinkageError e) {
            // M13: the isolated worker method EXISTS but the call failed (e.g. worker
            // subprocess crashed with wgpu Storage::remove). Do NOT fall back to
            // in-process execution — that would create a wgpu Device in the JVM and
            // trigger the same non-unwinding abort. Return null so callers fall back
            // to CPU/HPC safely.
            logError("tryExecuteGraphBinary (isolated)", e);
            return null;
        }
        // Priority 2: Legacy in-process execution (creates GPU context in JVM)
        // Only reached when executeGraphBinaryIsolated does NOT exist (old yishape-math-gpu).
        // M14: the process-isolated worker binary is built for Windows only. On non-Windows
        // the worker can never be extracted, so isolation is unavailable and in-process
        // execution would create a wgpu Device in the JVM — exposing the wgpu 29.0.3
        // Storage::remove non-unwinding abort. Skip in-process on non-Windows and let
        // callers fall back to CPU/HPC. (Documented platform limitation: GPU graph
        // execution is Windows-only until a non-Windows worker is built.)
        if (!isWindows()) {
            if (!GPU_UNAVAILABLE_WARNED) {
                GPU_UNAVAILABLE_WARNED = true;
                log.warn("GPU binary execution not available on non-Windows platform — using CPU");
            }
            return null;
        }
        try {
            Method m = GPU.getMethod("executeGraphBinary", byte[].class);
            Object out = m.invoke(null, (Object) data);
            return (out instanceof byte[] b) ? b : null;
        } catch (NoSuchMethodException e) {
            return null;
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryExecuteGraphBinary", e);
            return null;
        }
    }

    /**
     * Execute a cached graph step with externally-provided input leaf data.
     * Bypasses full graph serialization and parsing — Java passes only the input leaf
     * data (f64 array). Requires the GPU cache to be warm from a prior
     * {@link #tryExecuteGraphBinary(byte[])} call.
     *
     * @param inputLeafData f64 input leaf values
     * @param forwardOnly   true = skip backward
     * @return result bytes, or null if cache is cold or error
     */
    public static byte[] tryExecuteCachedStep(float[] inputLeafData, boolean forwardOnly) {
        if (GPU == null || !isGpuAvailable()) return null;
        try {
            // M37: YishapeGpu exposes double[] overloads — reflecting float[] always threw
            // NoSuchMethodException, silently disabling the whole cached-step path.
            Method m = GPU.getMethod("executeCachedStep", double[].class, boolean.class);
            return (byte[]) m.invoke(null, toDouble(inputLeafData), forwardOnly);
        } catch (NoSuchMethodException e) {
            // Old yishape-math-gpu without cached step support — fall through to null
            return null;
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryExecuteCachedStep", e);
            return null;
        }
    }

    /** M37: convert float leaf data to the double[] the YishapeGpu bridge expects. */
    private static double[] toDouble(float[] src) {
        double[] d = new double[src.length];
        for (int i = 0; i < src.length; i++) d[i] = src[i];
        return d;
    }

    /**
     * Execute cached step with GPU-side Adam optimizer.
     * Returns byte[] containing: [loss(8 bytes)] [leaf0_count(4 bytes)] [leaf0_data...] ...
     * Returns null on error.
     */
    public static byte[] tryExecuteCachedStepWithAdamRaw(float[] inputLeafData, float lr, float beta1, float beta2, float eps) {
        if (GPU == null || !isGpuAvailable()) return null;
        try {
            // M37: match the double[]/double YishapeGpu overloads.
            Method m = GPU.getMethod("executeCachedStepWithAdamRaw", double[].class, double.class, double.class, double.class, double.class);
            return (byte[]) m.invoke(null, toDouble(inputLeafData), (double) lr, (double) beta1, (double) beta2, (double) eps);
        } catch (NoSuchMethodException e) {
            // Old yishape-math-gpu without Adam support
            return null;
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryExecuteCachedStepWithAdamRaw", e);
            return null;
        }
    }

    /**
     * Execute cached step with GPU-side Adam optimizer (loss-only mode).
     * When lossOnly=true, skips weight download — Java only needs loss during training.
     * Eliminates the expensive f32→f64 conversion + PCIe transfer per step.
     *
     * @return byte[] containing [loss(8 bytes)] only when lossOnly=true,
     *         or full [loss][weights...] when lossOnly=false. null on error.
     */
    public static byte[] tryExecuteCachedStepWithAdamRaw(float[] inputLeafData, float lr, float beta1, float beta2, float eps, boolean lossOnly) {
        if (GPU == null || !isGpuAvailable()) return null;
        try {
            // M37: match the double[]/double YishapeGpu overloads.
            Method m = GPU.getMethod("executeCachedStepWithAdamRaw", double[].class, double.class, double.class, double.class, double.class, boolean.class);
            return (byte[]) m.invoke(null, toDouble(inputLeafData), (double) lr, (double) beta1, (double) beta2, (double) eps, lossOnly);
        } catch (NoSuchMethodException e) {
            // Old yishape-math-gpu without lossOnly support — fall back to full download
            return tryExecuteCachedStepWithAdamRaw(inputLeafData, lr, beta1, beta2, eps);
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryExecuteCachedStepWithAdamRaw(lossOnly)", e);
            return null;
        }
    }

    /**
     * Download current weight leaf data from GPU cache (for checkpointing in loss_only mode).
     *
     * @return byte[] containing: [loss(8 bytes=NaN)] [leaf0_count(4 bytes)] [leaf0_data...] ...
     *         Returns null on error or if not supported.
     */
    public static byte[] tryDownloadAdamWeightsRaw() {
        if (GPU == null || !isGpuAvailable()) return null;
        try {
            Method m = GPU.getMethod("downloadAdamWeightsRaw");
            return (byte[]) m.invoke(null);
        } catch (NoSuchMethodException e) {
            return null;
        } catch (ReflectiveOperationException | LinkageError e) {
            logError("tryDownloadAdamWeightsRaw", e);
            return null;
        }
    }

    /**
     * Check if the GPU cached graph execution state is warm.
     * @return true if cache is warm
     */
    public static boolean isGpuCacheWarm() {
        if (GPU == null || !isGpuAvailable()) return false;
        try {
            Method m = GPU.getMethod("isCacheWarm");
            return (boolean) m.invoke(null);
        } catch (ReflectiveOperationException | LinkageError e) {
            return false;
        }
    }

    // ==================== Helpers ====================

    private static Method probe(Class<?> c, String name, Class<?>... paramTypes) {
        try {
            return c.getMethod(name, paramTypes);
        } catch (NoSuchMethodException e) {
            return null;
        }
    }

    private static void logError(String op, Throwable e) {
        log.debug("GPU op failed: {}", op, e);
    }

    private static boolean isWindows() {
        return System.getProperty("os.name", "").toLowerCase().contains("win");
    }
}
