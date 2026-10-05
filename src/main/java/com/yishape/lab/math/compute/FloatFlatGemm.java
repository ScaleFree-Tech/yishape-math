package com.yishape.lab.math.compute;

import com.yishape.lab.math.compute.gpu.GpuConfig;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.hpc.HpcGemm;
import com.yishape.lab.math.compute.hpc.HpcConfig;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import com.yishape.lab.util.YishapeLogger;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.Future;

/**
 * 单精度 Flat GEMM 调度：SIMD → scalar fallback.
 * <p>
 * 镜像 {@link FlatGemm}，但操作 {@code float[]} 数组，
 * 专为推理路径设计。
 */
public final class FloatFlatGemm {

    private static final YishapeLogger log = YishapeLogger.getLogger(FloatFlatGemm.class);

    // HPC f32 GEMM tried unconditionally (matching DoubleFlatGemm — no FLOPS gate)

    private FloatFlatGemm() {}

    /** Cached MethodHandle for SIMDFloatComputer.flatMmul — null if unavailable */
    private static final MethodHandle MH_FLAT_MMUL;
    /** Cached MethodHandle for SIMDFloatComputer.flatMmulBatched — null if unavailable */
    private static final MethodHandle MH_FLAT_MMUL_BATCHED;
    /** Cached MethodHandle for SIMDFloatComputer.flatTranspose — null if unavailable */
    private static final MethodHandle MH_FLAT_TRANSPOSE;
    /** Cached MethodHandle for SIMDFloatComputer.fusedDaxpyInPlace — null if unavailable */
    private static final MethodHandle MH_FUSED_DAXPY;

    static {
        MethodHandle mmul = null;
        MethodHandle batched = null;
        MethodHandle transpose = null;
        MethodHandle daxpy = null;
        if (ComputerConfig.checkIfSIMDSupported()) {
            try {
                Class<?> cls = Class.forName("com.yishape.lab.math.compute.SIMDFloatComputer");
                MethodHandles.Lookup lookup = MethodHandles.lookup();

                Method m1 = cls.getMethod("flatMmul", float[].class, int.class, int.class, float[].class, int.class);
                mmul = lookup.unreflect(m1);

                try {
                    Method m2 = cls.getMethod("flatMmulBatched", float[].class, float[].class, int.class, int.class, int.class, int.class);
                    batched = lookup.unreflect(m2);
                } catch (NoSuchMethodException e) { batched = null; }

                Method m3 = cls.getMethod("flatTranspose", float[].class, int.class, int.class);
                transpose = lookup.unreflect(m3);

                Method m4 = cls.getMethod("fusedDaxpyInPlace", float.class, float[].class, float.class, float[].class);
                daxpy = lookup.unreflect(m4);
            } catch (Throwable t) {
                log.warn("FloatFlatGemm SIMD init failed, using scalar fallback", t);
                mmul = null;
                batched = null;
                transpose = null;
                daxpy = null;
            }
        }
        MH_FLAT_MMUL = mmul;
        MH_FLAT_MMUL_BATCHED = batched;
        MH_FLAT_TRANSPOSE = transpose;
        MH_FUSED_DAXPY = daxpy;
    }

    /**
     * ╔══════════════════════════════════════════════════════════════════╗
     * ║  PERF-CRITICAL: 5-tier dispatch (GPU f32→HPC f32→HPC f64→SIMD). ║
     * ║  DO NOT REPLACE with hand-written Java loops.                   ║
     * ║  This is the SINGLE entry point for ALL f32 GEMM in inference.  ║
     * ╚══════════════════════════════════════════════════════════════════╝
     * C[m×n] = A[m×k] @ B[k×n], all row-major flat float[] arrays.
     * Dispatch: GPU f32 → HPC f32 sgemm → HPC f64 dgemm → SIMD → scalar.
     */
    public static float[] flatMmul(float[] a, int m, int k, float[] b, int n) {
        boolean logFine = log.isDebugEnabled();
        float[] c = new float[m * n];
        // 0. Try GPU f32 directly (check buffer size first — wgpu panics if exceeded)
        long maxBufferElems = GpuConfig.maxBufferElements();
        long maxElems = Math.max(Math.max((long)m*k, (long)k*n), (long)m*n);
        if (GpuConfig.allowAttempts() && GpuOptionalRuntime.isGpuAvailable()
                && maxElems <= maxBufferElems) {
            float[] gpuResult = GpuOptionalRuntime.tryFloatFlatMatMul(a, b, m, k, n);
            if (gpuResult != null) {
                if (logFine) log.debug("flatMmul GPU f32 [{},{}]@[{},{}]", m, k, k, n);
                return gpuResult;
            }
        }
        // 1. Try HPC native f32 sgemm (unconditional, matching DoubleFlatGemm).
        if (HpcGemm.tryFlatSgemm(m, n, k, a, b, c)) {
            if (logFine) log.debug("flatMmul HPC f32 [{},{}]@[{},{}]", m, k, k, n);
            return c;
        }
        // 2. Try HPC native via double bridge (check availability first to avoid wasteful allocations)
        if (HpcConfig.allowAttempts() && HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            double[] aD = toDouble(a);
            double[] bD = toDouble(b);
            double[] cD = new double[m * n];
            if (HpcGemm.tryFlatDgemm(m, n, k, aD, bD, cD)) {
                toFloatInPlace(cD, c);
                if (logFine) log.debug("flatMmul HPC f64 [{},{}]@[{},{}]", m, k, k, n);
                return c;
            }
        }
        // 3. Try SIMD via reflection
        if (MH_FLAT_MMUL != null) {
            try {
                float[] simdResult = (float[]) MH_FLAT_MMUL.invoke(a, m, k, b, n);
                if (logFine) log.debug("flatMmul SIMD [{},{}]@[{},{}]", m, k, k, n);
                return simdResult;
            } catch (Throwable t) {
                // SIMD invoke failed — fall through to scalar
            }
        }
        // 4. Scalar fallback — HPC may have partially written c before failing;
        // scalar path accumulates with +=, so stale elements would double-count.
        if (logFine) log.debug("flatMmul SCALAR [{},{}]@[{},{}]", m, k, k, n);
        java.util.Arrays.fill(c, 0, m * n, 0.0f);
        flatMmulScalar(a, 0, m, k, b, 0, n, c, 0);
        return c;
    }

    /**
     * Float flat GEMM with transpose: C[m×n] = op(A)[m×k] @ op(B)[k×n].
     * transp: 0=NN, 1=TN, 2=NT, 3=TT.
     */
    public static float[] flatMmulTransp(float[] a, int m, int k, float[] b, int n, int transp) {
        boolean logFine = log.isDebugEnabled();
        float[] c = new float[m * n];
        // 0. Try GPU via double bridge (no native f32 transpose path yet)
        if (GpuConfig.allowAttempts() && GpuOptionalRuntime.isGpuAvailable()) {
            double[] da = toDouble(a);
            double[] db = toDouble(b);
            double[] dc = GpuOptionalRuntime.tryFlatMatMulTransp(da, db, m, k, n, transp);
            if (dc != null) {
                toFloatInPlace(dc, c);
                if (logFine) log.debug("flatMmulTransp GPU f64 bridge [{},{}]@[{},{}] transp={}", m, k, k, n, transp);
                return c;
            }
        }
        // 1. Try HPC native f32 sgemm with transpose
        if (HpcGemm.tryFlatSgemmTransp(m, n, k, a, b, c, transp & 1, (transp >> 1) & 1)) {
            return c;
        }
        // 2. If no transpose needed, use full dispatch
        if (transp == 0) return flatMmul(a, m, k, b, n);
        // 3. Transpose inputs as needed, then use fast dispatch
        boolean ta = (transp & 1) != 0;
        boolean tb = (transp & 2) != 0;
        float[] aEff = ta ? flatTranspose(a, k, m) : a;
        int aRows = m, aCols = k;
        float[] bEff = tb ? flatTranspose(b, n, k) : b;
        int bCols = n;
        if (logFine) log.debug("flatMmulTransp HPC/SIMD via transpose f32 [{},{}]@[{},{}] transp={}", m, k, k, n, transp);
        float[] result = flatMmul(aEff, aRows, aCols, bEff, bCols);
        System.arraycopy(result, 0, c, 0, c.length);
        return c;
    }

    private static void flatMmulTranspScalar(float[] a, int m, int k, float[] b, int n, float[] c, int transp) {
        boolean ta = (transp & 1) != 0;
        boolean tb = (transp & 2) != 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0;
                for (int kk = 0; kk < k; kk++) {
                    float av = ta ? a[kk * m + i] : a[i * k + kk];
                    float bv = tb ? b[j * k + kk] : b[kk * n + j];
                    sum += av * bv;
                }
                c[i * n + j] = sum;
            }
        }
    }

    /**
     * Offset-aware flat GEMM for batched use.
     * Skips array copy when offset is 0 (common case in batch loops).
     */
    public static float[] flatMmul(float[] a, int aOff, int m, int k,
                                   float[] b, int bOff, int n) {
        if (aOff == 0 && bOff == 0) {
            return flatMmul(a, m, k, b, n);
        }
        float[] c = new float[m * n];
        // Copy slices for HPC/SIMD dispatch (zero-copy scalar path exists below)
        float[] aSlice = java.util.Arrays.copyOfRange(a, aOff, aOff + m * k);
        float[] bSlice = java.util.Arrays.copyOfRange(b, bOff, bOff + k * n);
        // 1. Try HPC native f32 sgemm
        if (HpcGemm.tryFlatSgemm(m, n, k, aSlice, bSlice, c)) {
            return c;
        }
        // 2. Try SIMD via reflection
        if (MH_FLAT_MMUL != null) {
            try {
                float[] simdResult = (float[]) MH_FLAT_MMUL.invoke(aSlice, m, k, bSlice, n);
                return simdResult;
            } catch (Throwable t) {
                // fall through to scalar
            }
        }
        // 3. Scalar fallback with offsets (zero-copy). HPC may have partially
        // written c before failing; the scalar path accumulates with +=, so
        // stale elements would double-count — zero first (same discipline as
        // the other three flatMmul call sites).
        java.util.Arrays.fill(c, 0, m * n, 0.0f);
        flatMmulScalar(a, aOff, m, k, b, bOff, n, c, 0);
        return c;
    }

    /**
     * C[m×n] = A[m×k] @ B[k×n] writing into a pre-allocated output buffer.
     * <p>Use this to avoid allocation when the caller owns a pooled buffer.
     * Dispatches directly into {@code c} at {@code cOff} &mdash; no temp array.</p>
     */
    public static void flatMmul(float[] a, int m, int k, float[] b, int n,
                                 float[] c, int cOff) {
        boolean logFine = log.isDebugEnabled();
        int mn = m * n;
        // 0. Try GPU f32 directly (write into c at cOff)
        if (cOff == 0 && GpuConfig.allowAttempts() && GpuOptionalRuntime.isGpuAvailable()) {
            long maxBufferElems = GpuConfig.maxBufferElements();
            long maxElems = Math.max(Math.max((long) m * k, (long) k * n), (long) m * n);
            if (maxElems <= maxBufferElems) {
                float[] gpuResult = GpuOptionalRuntime.tryFloatFlatMatMul(a, b, m, k, n);
                if (gpuResult != null) {
                    System.arraycopy(gpuResult, 0, c, 0, mn);
                    if (logFine) log.debug("flatMmul(out) GPU f32 [{},{}]@[{},{}]", m, k, k, n);
                    return;
                }
            }
        }
        // 1. Try HPC native f32 sgemm directly into c
        if (cOff == 0 && HpcGemm.tryFlatSgemm(m, n, k, a, b, c)) {
            if (logFine) log.debug("flatMmul(out) HPC f32 [{},{}]@[{},{}]", m, k, k, n);
            return;
        }
        // 2. Try HPC native via double bridge
        if (cOff == 0 && HpcConfig.allowAttempts() && HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            double[] aD = toDouble(a);
            double[] bD = toDouble(b);
            double[] cD = new double[mn];
            if (HpcGemm.tryFlatDgemm(m, n, k, aD, bD, cD)) {
                toFloatInPlace(cD, c);
                if (logFine) log.debug("flatMmul(out) HPC f64 [{},{}]@[{},{}]", m, k, k, n);
                return;
            }
        }
        // 3. Try SIMD via reflection
        if (MH_FLAT_MMUL != null) {
            try {
                float[] simdResult = (float[]) MH_FLAT_MMUL.invoke(a, m, k, b, n);
                System.arraycopy(simdResult, 0, c, cOff, mn);
                if (logFine) log.debug("flatMmul(out) SIMD [{},{}]@[{},{}]", m, k, k, n);
                return;
            } catch (Throwable t) {
                // fall through to scalar
            }
        }
        // 4. Scalar fallback — GPU/HPC may have partially written c[cOff..] before
        // failing; scalar path accumulates with +=, so stale elements would double-count.
        if (logFine) log.debug("flatMmul(out) SCALAR [{},{}]@[{},{}]", m, k, k, n);
        java.util.Arrays.fill(c, cOff, cOff + mn, 0.0f);
        flatMmulScalar(a, 0, m, k, b, 0, n, c, cOff);
    }

    /**
     * Batch flat GEMM: for each b, C_b[m×n] = A_b[m×k] @ B_b[k×n].
     * Dispatch: GPU per-batch → SIMD batch → per-batch scalar.
     */
    public static float[] flatMmulBatched(float[] a, float[] b,
                                          int batch, int m, int k, int n) {
        float[] c = new float[batch * m * n];
        int mk = m * k;
        int kn = k * n;
        int mn = m * n;
        // 0. Try GPU per-batch (fastest when available)
        if (GpuConfig.allowAttempts() && GpuOptionalRuntime.isGpuAvailable()) {
            boolean allGpu = true;
            for (int bi = 0; bi < batch; bi++) {
                float[] aSlice = (bi == 0 && mk == a.length) ? a :
                    java.util.Arrays.copyOfRange(a, bi * mk, bi * mk + mk);
                float[] bSlice = (bi == 0 && kn == b.length) ? b :
                    java.util.Arrays.copyOfRange(b, bi * kn, bi * kn + kn);
                float[] gpuResult = GpuOptionalRuntime.tryFloatFlatMatMul(aSlice, bSlice, m, k, n);
                if (gpuResult != null) {
                    System.arraycopy(gpuResult, 0, c, bi * mn, mn);
                } else {
                    allGpu = false;
                    break;
                }
            }
            if (allGpu) return c;
            // GPU failed mid-batch — reset and fall through
            java.util.Arrays.fill(c, 0.0f);
        }
        // 1. Try HPC native f32 batch sgemm
        if (HpcGemm.tryFlatSgemmBatch(batch, m, n, k, a, b, c)) {
            return c;
        }
        // 2. Try SIMD batch via reflection
        if (MH_FLAT_MMUL_BATCHED != null) {
            try {
                return (float[]) MH_FLAT_MMUL_BATCHED.invoke(a, b, batch, m, k, n);
            } catch (Throwable t) {
                // fall through to scalar
            }
        }
        // 3. Scalar fallback: per-batch — HPC batch may have partially written c
        java.util.Arrays.fill(c, 0, c.length, 0.0f);
        for (int bi = 0; bi < batch; bi++) {
            flatMmulScalar(a, bi * mk, m, k, b, bi * kn, n, c, bi * mn);
        }
        return c;
    }

    /**
     * Cache-blocked transpose of a row-major flat matrix.
     * dst[j*m+i] = src[i*n+j].
     */
    public static float[] flatTranspose(float[] src, int m, int n) {
        // 1. Try SIMD via reflection
        if (MH_FLAT_TRANSPOSE != null) {
            try {
                return (float[]) MH_FLAT_TRANSPOSE.invoke(src, m, n);
            } catch (Throwable t) {
                // fall through to scalar
            }
        }
        // 2. Scalar fallback
        float[] dst = new float[n * m];
        int blockSize = Math.min(64, Math.min(m, n));
        for (int i = 0; i < m; i += blockSize) {
            int iEnd = Math.min(i + blockSize, m);
            for (int j = 0; j < n; j += blockSize) {
                int jEnd = Math.min(j + blockSize, n);
                for (int ii = i; ii < iEnd; ii++) {
                    for (int jj = j; jj < jEnd; jj++) {
                        dst[jj * m + ii] = src[ii * n + jj];
                    }
                }
            }
        }
        return dst;
    }

    /** 并行标量 GEMM 复杂度阈值（提高：50K 会让训练热路径大量小 GEMM 付线程池开销） */
    private static final long SCALAR_GEMM_PARALLEL_THRESHOLD = 2_000_000L;
    /** 并行标量 GEMM 最小行数 */
    private static final int SCALAR_GEMM_PARALLEL_MIN_ROWS = 4;

    /**
     * Scalar flat GEMM — no SIMD dependency.
     * i-k-j loop with zero-skip optimization.
     * Multi-threaded for large matrices (m*k*n >= 50K and m >= 4).
     */
    private static void flatMmulScalar(float[] a, int aOff, int m, int k,
                                       float[] b, int bOff, int n,
                                       float[] c, int cOff) {
        long complexity = (long) m * k * n;
        // Skip parallel when already inside a ForkJoinPool worker: submitting to the
        // shared DECOMPOSITION_POOL and blocking on Future.get() can starve/deadlock it.
        if (complexity >= SCALAR_GEMM_PARALLEL_THRESHOLD && m >= SCALAR_GEMM_PARALLEL_MIN_ROWS
                && !java.util.concurrent.ForkJoinTask.inForkJoinPool()) {
            ForkJoinPool pool = com.yishape.lab.math.linalg.RereDoubleMatrix.getThreadPool();
            if (pool != null && !pool.isShutdown() && pool.getParallelism() > 1) {
                flatMmulScalarParallel(a, aOff, m, k, b, bOff, n, c, cOff, pool);
                return;
            }
        }
        flatMmulScalarRange(a, aOff, m, k, b, bOff, n, c, cOff, 0, m);
    }

    /**
     * Parallel scalar GEMM: split M dimension across threads.
     */
    private static void flatMmulScalarParallel(float[] a, int aOff, int m, int k,
                                                float[] b, int bOff, int n,
                                                float[] c, int cOff, ForkJoinPool pool) {
        int nThreads = Math.min(pool.getParallelism(), m);
        if (nThreads <= 1) {
            flatMmulScalarRange(a, aOff, m, k, b, bOff, n, c, cOff, 0, m);
            return;
        }
        int rowsPerTask = (m + nThreads - 1) / nThreads;
        List<Future<?>> futures = new ArrayList<>(nThreads);
        for (int t = 0; t < nThreads; t++) {
            final int rowStart = t * rowsPerTask;
            final int rowEnd = Math.min(rowStart + rowsPerTask, m);
            if (rowStart >= rowEnd) break;
            futures.add(pool.submit(() -> {
                flatMmulScalarRange(a, aOff, m, k, b, bOff, n, c, cOff, rowStart, rowEnd);
            }));
        }
        for (Future<?> f : futures) {
            try { f.get(); } catch (Exception e) {
                // CRITICAL: zero out c before fallback to avoid double-counting
                // rows that were already successfully computed by parallel tasks.
                log.warn("Parallel flatMmulScalar failed, falling back to single-threaded: {}", e.toString());
                java.util.Arrays.fill(c, cOff, cOff + m * n, 0.0f);
                flatMmulScalarRange(a, aOff, m, k, b, bOff, n, c, cOff, 0, m);
                return;
            }
        }
    }

    /**
     * Scalar GEMM for row range [rowStart, rowEnd).
     */
    private static void flatMmulScalarRange(float[] a, int aOff, int m, int k,
                                             float[] b, int bOff, int n,
                                             float[] c, int cOff,
                                             int rowStart, int rowEnd) {
        for (int i = rowStart; i < rowEnd; i++) {
            int cRow = cOff + i * n;
            int aRow = aOff + i * k;
            for (int kk = 0; kk < k; kk++) {
                float aik = a[aRow + kk];
                if (aik == 0.0f) continue;
                int bRow = bOff + kk * n;
                for (int j = 0; j < n; j++) {
                    c[cRow + j] += aik * b[bRow + j];
                }
            }
        }
    }

    /** Convert float[] to double[] for HPC bridge. */
    private static double[] toDouble(float[] f) {
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return d;
    }

    /** Convert double[] to float[] in-place (HPC bridge output). */
    private static void toFloatInPlace(double[] d, float[] f) {
        for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
    }

    // ======================== Element-wise fused ops ========================

    /**
     * Fused in-place DAXPY: {@code y[i] = a * x[i] + b * y[i]}.
     * Used by EMA shadow updates and other linear combinations.
     *
     * @param a coefficient for x
     * @param x source array
     * @param b coefficient for y (the scaling factor)
     * @param y target array (modified in-place)
     */
    public static void fusedDaxpyInPlace(float a, float[] x, float b, float[] y) {
        int len = y.length;
        if (x.length != len) {
            throw new IllegalArgumentException("x.length=" + x.length + " != y.length=" + len);
        }
        // 0. Try SIMD via reflection
        if (MH_FUSED_DAXPY != null) {
            try {
                MH_FUSED_DAXPY.invoke(a, x, b, y);
                return;
            } catch (Throwable t) {
                // fall through to scalar
            }
        }
        // 1. Scalar fallback
        if (b == 0.0f) {
            if (a == 1.0f) {
                System.arraycopy(x, 0, y, 0, len);
            } else {
                for (int i = 0; i < len; i++) y[i] = a * x[i];
            }
        } else {
            for (int i = 0; i < len; i++) {
                y[i] = a * x[i] + b * y[i];
            }
        }
    }

    // ── Fused GEMM + activation (mirrors DoubleFlatGemm) ──────────

    /** Fused GEMM+ReLU: C = relu(A × B). */
    public static void flatMmulRelu(float[] a, float[] b, float[] cOut, int m, int n, int k) {
        if (HpcGemm.tryFlatSgemmRelu(m, n, k, a, b, cOut)) return;
        flatMmul(a, m, k, b, n, cOut, 0);
        for (int i = 0; i < cOut.length; i++) {
            if (cOut[i] < 0) cOut[i] = 0;
        }
    }

    /** Fused GEMM+GELU: C = gelu(A × B). */
    public static void flatMmulGelu(float[] a, float[] b, float[] cOut, int m, int n, int k) {
        if (HpcGemm.tryFlatSgemmGelu(m, n, k, a, b, cOut)) return;
        flatMmul(a, m, k, b, n, cOut, 0);
        for (int i = 0; i < cOut.length; i++) {
            float x = cOut[i];
            float cbrt = 0.044715f * x * x * x;
            cOut[i] = 0.5f * x * (1.0f + (float)Math.tanh(0.7978845608028654 * (x + cbrt)));
        }
    }

    /** Fused GEMM+SiLU: C = silu(A × B) = (A×B) * sigmoid(A×B). */
    public static void flatMmulSilu(float[] a, float[] b, float[] cOut, int m, int n, int k) {
        if (HpcGemm.tryFlatSgemmSilu(m, n, k, a, b, cOut)) return;
        flatMmul(a, m, k, b, n, cOut, 0);
        for (int i = 0; i < cOut.length; i++) {
            float x = cOut[i];
            cOut[i] = x / (1.0f + (float)Math.exp(-x)); // x * sigmoid(x)
        }
    }
}
