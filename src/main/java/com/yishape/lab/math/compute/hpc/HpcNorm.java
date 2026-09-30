package com.yishape.lab.math.compute.hpc;

/**
 * HPC-accelerated normalization operations (instanceNorm, rmsNorm).
 */
public final class HpcNorm {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(HpcNorm.class);

    /** M28: never fail silently — every native fallback logs a warning with the cause. */
    private static boolean nativeFailed(Throwable t) {
        log.warn("HPC norm native call failed — falling back to CPU/SISD", t);
        return false;
    }


    private HpcNorm() {
    }

    // ==================== instanceNorm ====================

    /**
     * Attempt HPC instanceNorm forward.
     *
     * @param x       [N*C*spatial] input (row-major flat)
     * @param gamma   [C] per-channel scale
     * @param beta    [C] per-channel shift (nullable)
     * @param spatial number of elements per (N,C) slice (H*W for 2D)
     * @param out     [N*C*spatial] output (pre-allocated)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryInstanceNormForward(double[] x, double[] gamma, double[] beta,
                                                  int N, int C, int spatial, double eps,
                                                  double[] out) {
        if (x == null || gamma == null || out == null) {
            return false;
        }
        long total = (long) N * C * spatial;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.instanceNormForward(
                x, gamma, beta, N, C, spatial, eps, out); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC instanceNorm backward.
     *
     * @param x          [N*C*spatial] forward input
     * @param gamma      [C] forward gamma
     * @param gradOutput [N*C*spatial] upstream gradient
     * @param dx         [N*C*spatial] (pre-allocated)
     * @param dgamma     [C] (pre-allocated, pre-zeroed)
     * @param dbeta      [C] (pre-allocated, pre-zeroed)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryInstanceNormBackward(double[] x, double[] gamma, double[] gradOutput,
                                                   int N, int C, int spatial, double eps,
                                                   double[] dx, double[] dgamma, double[] dbeta) {
        if (x == null || gamma == null || gradOutput == null
                || dx == null || dgamma == null || dbeta == null) {
            return false;
        }
        long total = (long) N * C * spatial;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.instanceNormBackward(
                x, gamma, gradOutput, N, C, spatial, eps, dx, dgamma, dbeta); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    // ==================== rmsNorm ====================

    /**
     * Attempt HPC rmsNorm forward.
     *
     * @param x      [rows*dim] input (row-major flat)
     * @param gamma  [dim] per-element scale
     * @param out    [rows*dim] output (pre-allocated)
     * @param rmsOut [rows] RMS values (pre-allocated, saved for backward)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryRMSNormForward(double[] x, double[] gamma, int rows, int dim,
                                             double eps, double[] out, double[] rmsOut) {
        if (x == null || gamma == null || out == null || rmsOut == null) {
            return false;
        }
        long total = (long) rows * dim;
        if (total < HpcConfig.rmsNormMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.rmsNormForward(
                x, gamma, rows, dim, eps, out, rmsOut); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC rmsNorm backward.
     *
     * @param x          [rows*dim] forward input
     * @param gamma      [dim] forward gamma
     * @param gradOutput [rows*dim] upstream gradient
     * @param rms        [rows] RMS values saved from forward
     * @param dx         [rows*dim] (pre-allocated)
     * @param dgamma     [dim] (pre-allocated, pre-zeroed)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryRMSNormBackward(double[] x, double[] gamma, double[] gradOutput,
                                              double[] rms, int rows, int dim, double eps,
                                              double[] dx, double[] dgamma) {
        if (x == null || gamma == null || gradOutput == null || rms == null
                || dx == null || dgamma == null) {
            return false;
        }
        long total = (long) rows * dim;
        if (total < HpcConfig.rmsNormMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.rmsNormBackward(
                x, gamma, gradOutput, rms, rows, dim, eps, dx, dgamma); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    // ==================== f32 normalization ====================

    /**
     * Attempt HPC instanceNorm forward in float32.
     *
     * @param x       [N*C*spatial] input (row-major flat f32)
     * @param gamma   [C] per-channel scale (f32)
     * @param beta    [C] per-channel shift (f32, nullable)
     * @param spatial number of elements per (N,C) slice (H*W for 2D)
     * @param out     [N*C*spatial] output (pre-allocated f32)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryInstanceNormForwardF32(float[] x, float[] gamma, float[] beta,
                                                     int N, int C, int spatial, float eps,
                                                     float[] out) {
        if (x == null || gamma == null || out == null) {
            return false;
        }
        long total = (long) N * C * spatial;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isInstanceNormF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.instanceNormForwardF32(
                x, gamma, beta, N, C, spatial, eps, out); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC rmsNorm forward in float32.
     *
     * @param x      [rows*dim] input (row-major flat f32)
     * @param weight [dim] per-element scale (f32)
     * @param out    [rows*dim] output (pre-allocated f32)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryRMSNormForwardF32(float[] x, float[] weight, int rows, int dim,
                                                float eps, float[] out) {
        if (x == null || weight == null || out == null) {
            return false;
        }
        long total = (long) rows * dim;
        if (total < HpcConfig.rmsNormMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isRmsNormF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.rmsNormForwardF32(
                x, weight, rows, dim, eps, out); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC groupNorm forward in float32.
     *
     * @param x        [N*C*spatial] input (row-major flat f32)
     * @param gamma    [C] per-channel scale (f32)
     * @param beta     [C] per-channel shift (f32, nullable)
     * @param spatial  number of elements per (N,C) slice (H*W for 2D)
     * @param numGroups number of normalization groups
     * @param out      [N*C*spatial] output (pre-allocated f32)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryGroupNormForwardF32(float[] x, float[] gamma, float[] beta,
                                                  int N, int C, int spatial, int numGroups,
                                                  float eps, float[] out) {
        if (x == null || out == null) {
            return false;
        }
        long total = (long) N * C * spatial;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isGroupNormF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.groupNormForwardF32(
                x, gamma, beta, N, C, spatial, numGroups, eps, out); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    // ==================== f32 backward normalization ====================

    /**
     * Attempt HPC instanceNorm backward in float32.
     *
     * @param x          [N*C*spatial] forward input (f32)
     * @param gamma      [C] forward gamma (f32)
     * @param gradOutput [N*C*spatial] upstream gradient (f32)
     * @param dx         [N*C*spatial] (pre-allocated f32)
     * @param dgamma     [C] (pre-allocated f32, pre-zeroed)
     * @param dbeta      [C] (pre-allocated f32, pre-zeroed)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryInstanceNormBackwardF32(float[] x, float[] gamma, float[] gradOutput,
                                                      int N, int C, int spatial, float eps,
                                                      float[] dx, float[] dgamma, float[] dbeta) {
        if (x == null || gamma == null || gradOutput == null
                || dx == null || dgamma == null || dbeta == null) {
            return false;
        }
        long total = (long) N * C * spatial;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isInstanceNormBackwardF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.instanceNormBackwardF32(
                x, gamma, gradOutput, N, C, spatial, eps, dx, dgamma, dbeta); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC rmsNorm backward in float32.
     *
     * @param x          [rows*dim] forward input (f32)
     * @param gamma      [dim] forward gamma (f32)
     * @param gradOutput [rows*dim] upstream gradient (f32)
     * @param rms        [rows] RMS values saved from forward (f32)
     * @param dx         [rows*dim] (pre-allocated f32)
     * @param dgamma     [dim] (pre-allocated f32, pre-zeroed)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryRMSNormBackwardF32(float[] x, float[] gamma, float[] gradOutput,
                                                 float[] rms, int rows, int dim, float eps,
                                                 float[] dx, float[] dgamma) {
        if (x == null || gamma == null || gradOutput == null || rms == null
                || dx == null || dgamma == null) {
            return false;
        }
        long total = (long) rows * dim;
        if (total < HpcConfig.rmsNormMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isRmsNormBackwardF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.rmsNormBackwardF32(
                x, gamma, gradOutput, rms, rows, dim, eps, dx, dgamma); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }

    /**
     * Attempt HPC groupNorm backward in float32.
     *
     * @param x          [N*C*spatial] forward input (f32)
     * @param gamma      [C] forward gamma (f32)
     * @param gradOutput [N*C*spatial] upstream gradient (f32)
     * @param dx         [N*C*spatial] (pre-allocated f32)
     * @param dgamma     [C] (pre-allocated f32, pre-zeroed)
     * @param dbeta      [C] (pre-allocated f32, pre-zeroed)
     * @return true if HPC succeeded, false to fall back to Java
     */
    public static boolean tryGroupNormBackwardF32(float[] x, float[] gamma, float[] gradOutput,
                                                   int numChannels, int numGroups, int H, int W,
                                                   float eps, float[] dx, float[] dgamma, float[] dbeta) {
        if (x == null || gamma == null || gradOutput == null
                || dx == null || dgamma == null || dbeta == null) {
            return false;
        }
        long total = (long) numChannels * H * W;
        if (total < HpcConfig.normMinElements()) {
            return false;
        }
        if (!HpcConfig.allowAttempts()) {
            return false;
        }
        if (!com.yishape.lab.math.hpc.internal.YishapeMathRust.isGroupNormBackwardF32Available()) {
            return false;
        }
        try { int rc = com.yishape.lab.math.hpc.YishapeHpc.groupNormBackwardF32(
                x, gamma, gradOutput, numChannels, numGroups, H, W, eps, dx, dgamma, dbeta); return rc == com.yishape.lab.math.hpc.YishapeHpcStatus.OK; } catch (Throwable t) { return nativeFailed(t); }
    }
}
