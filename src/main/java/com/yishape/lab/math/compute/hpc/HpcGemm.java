package com.yishape.lab.math.compute.hpc;

/**
 * 大块双精度矩阵乘可选委托扩展库中的 faer / 原生实现；失败或未达阈值时返回 {@code null}。
 */
public final class HpcGemm {

    private HpcGemm() {
    }

    /**
     * @param a m×n
     * @param b n×p
     * @return 新的 m×p，或 {@code null} 表示应回退 Java
     */
    public static double[][] tryMatMul(double[][] a, double[][] b) {
        if (a == null || b == null || a.length == 0 || b.length == 0) {
            return null;
        }
        int m = a.length;
        int n = a[0].length;
        int p = b[0].length;
        if (b.length != n) {
            return null;
        }
        for (int i = 0; i < m; i++) {
            if (a[i] == null || a[i].length != n) {
                return null;
            }
        }
        for (int i = 0; i < n; i++) {
            if (b[i] == null || b[i].length != p) {
                return null;
            }
        }
        long flops = (long) m * n * p;
        if (flops < HpcConfig.gemmMinFlops()) {
            return null;
        }
        if (!HpcConfig.allowAttempts()) {
            return null;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return null;
        }
        try {
            return HpcOptionalRuntime.tryMatMul(a, b);
        } catch (Throwable t) {
            return null;
        }
    }

    // ==================== Flat GEMM primitives (moved from HpcIm2col, 2026-10-01) ====================
    // HPC DL 裁撤（hpc-dl-ad-removal-plan.md）：这些是无图语义的线性代数原语，
    // 被 DoubleFlatGemm/FloatFlatGemm/SIMD 计算层调用（大矩阵乘法的 HPC 加速链），
    // 属保留面。原宿主 HpcIm2col（DL 算子类）随裁撤删除。

    public static boolean tryFlatSgemm(int m, int n, int k, float[] a, float[] b, float[] cOut) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemm(m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatSgemmTransp(int m, int n, int k, float[] a, float[] b, float[] cOut,
                                              int transpA, int transpB) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isFlatSgemmTranspAvailable()) {
                return false;
            }
        } catch (LinkageError | RuntimeException e) {
            // HPC jar optional: availability probe must degrade like the call itself.
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemmTransp(m, n, k, a, b, cOut, transpA, transpB); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatSgemmBatch(int batch, int m, int n, int k, float[] a, float[] b, float[] cOut) {
        if (a == null || b == null || cOut == null || batch <= 0) {
            return false;
        }
        long flops = (long) batch * m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isFlatSgemmBatchAvailable()) {
                return false;
            }
        } catch (LinkageError | RuntimeException e) {
            // HPC jar optional: availability probe must degrade like the call itself.
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemmBatch(batch, m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean isFusedGemmReluAvailable() {
        // Public probe (called before any try in the fused paths): the optional
        // HPC jar may be absent at runtime — degrade to "not available" instead
        // of letting NoClassDefFoundError escape.
        try {
            return com.yishape.lab.math.hpc.YishapeHpc.isFusedGemmReluAvailable();
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean isFusedGemmGeluAvailable() {
        try {
            return com.yishape.lab.math.hpc.YishapeHpc.isFusedGemmGeluAvailable();
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean isFusedGemmSiluAvailable() {
        try {
            return com.yishape.lab.math.hpc.YishapeHpc.isFusedGemmSiluAvailable();
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatSgemmRelu(int m, int n, int k, float[] a, float[] b, float[] cOut) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!isFusedGemmReluAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemmRelu(m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatSgemmGelu(int m, int n, int k, float[] a, float[] b, float[] cOut) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!isFusedGemmGeluAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemmGelu(m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatSgemmSilu(int m, int n, int k, float[] a, float[] b, float[] cOut) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!isFusedGemmSiluAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatSgemmSilu(m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatDgemm(int m, int n, int k, double[] a, double[] b, double[] cOut) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatDgemm(m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatDgemmBatch(int batch, int m, int n, int k,
                                             double[] a, double[] b, double[] cOut) {
        if (a == null || b == null || cOut == null || batch <= 0) {
            return false;
        }
        long flops = (long) batch * m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatDgemmBatch(batch, m, n, k, a, b, cOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    public static boolean tryFlatDgemmTransp(int m, int n, int k,
                                              double[] a, double[] b, double[] cOut,
                                              int transp) {
        if (a == null || b == null || cOut == null) {
            return false;
        }
        long flops = (long) m * n * k;
        if (flops < HpcConfig.flatGemmMinFlops()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try {
            try { int rc = com.yishape.lab.math.hpc.YishapeHpc.flatDgemmTransp(m, n, k, a, b, cOut, transp); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return false; }
        } catch (LinkageError | RuntimeException e) {
            return false;
        }
    }

    /**
     * Fused BLAS daxpy primitive: y = a*x + b*y (in-place on y). Moved from
     * HpcNormStats during the HPC DL 裁撤 (2026-10-01) — this is a linear-algebra
     * primitive (used by DoubleFlatGemm / GradScaler), not a DL-graph op.
     */
    public static boolean tryFusedDaxpyInPlace(double a, double[] x, double b, double[] y) {
        if (x == null || y == null || x.length != y.length) return false;
        if (x.length < 4096) return false; // too small for FFI overhead
        if (!HpcConfig.allowAttempts()) return false;
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) return false;
        try {
            int rc = com.yishape.lab.math.hpc.YishapeHpc.fusedDaxpyF64(a, x, b, y);
            return rc == 0;
        } catch (Throwable t) {
            return false;
        }
    }
}
