package com.yishape.lab.math.autodiff.vmap;

import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.gpu.GpuConfig;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.gpu.GpuReduce;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import static com.yishape.lab.math.compute.ops.BinaryOperation.ADD;
import static com.yishape.lab.math.compute.ops.BinaryOperation.DIVIDE;
import static com.yishape.lab.math.compute.ops.BinaryOperation.MULTIPLY;
import static com.yishape.lab.math.compute.ops.BinaryOperation.SUBTRACT;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MAX;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MEAN;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MIN;
import static com.yishape.lab.math.compute.ops.ReduceOperation.PROD;
import static com.yishape.lab.math.compute.ops.ReduceOperation.SUM;
import static com.yishape.lab.math.compute.ops.ReduceOperation.VARIANCE;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import static com.yishape.lab.math.compute.ops.UniversalOperation.ABS;
import static com.yishape.lab.math.compute.ops.UniversalOperation.COS;
import static com.yishape.lab.math.compute.ops.UniversalOperation.EXP;
import static com.yishape.lab.math.compute.ops.UniversalOperation.GELU;
import static com.yishape.lab.math.compute.ops.UniversalOperation.LOG;
import static com.yishape.lab.math.compute.ops.UniversalOperation.RELU;
import static com.yishape.lab.math.compute.ops.UniversalOperation.SIGMOID;
import static com.yishape.lab.math.compute.ops.UniversalOperation.SIN;
import static com.yishape.lab.math.compute.ops.UniversalOperation.SQRT;
import static com.yishape.lab.math.compute.ops.UniversalOperation.TANH;
import com.yishape.lab.util.YishapeLogger;

/**
 * GPU vmap backend. Wraps a delegate (HpcVMap, SimdVMap, or SisdVMap).
 * Tries GPU native for all operations; falls through to the delegate on failure.
 *
 * <p>GPU provides native batched reduction ({@code outer/inner} semantics),
 * element-wise ops, GEMM, softmax, layer norm, and im2col.
 *
 * @author lteb2
 */
final class GpuVMap implements IVMap {

    private static final YishapeLogger log = YishapeLogger.getLogger(GpuVMap.class);

    private final IVMap delegate;

    GpuVMap(IVMap delegate) {
        this.delegate = delegate;
    }

    private boolean gpuAvailable() {
        return GpuConfig.allowAttempts() && GpuOptionalRuntime.isGpuAvailable();
    }

    // ---- stack / unstack (pure memory) ----

    @Override
    public float[] stack(float[][] arrays) {
        return delegate.stack(arrays);
    }

    @Override
    public float[][] unstack(float[] flat, int n, int d) {
        return delegate.unstack(flat, n, d);
    }

    // ---- batchReduce: GPU native outer/inner reduce ----

    @Override
    public float[] batchReduce(float[] flat, int n, int d, ReduceOperation op) {
        if (gpuAvailable()) {
            float[] result = tryGpuReduce(flat, n, d, op);
            if (result != null) {
                return result;
            }
            if (log.isDebugEnabled()) {
                log.debug("GPU batched reduce failed for op={}, falling to delegate", op);
            }
        }
        return delegate.batchReduce(flat, n, d, op);
    }

    private static float[] tryGpuReduce(float[] flat, int n, int d,
                                          ReduceOperation op) {
        if (op == ReduceOperation.STANDARD_DEVIATION) {
            float[] var = GpuOptionalRuntime.tryFloatReduce(GpuReduce.VARIANCE, flat, n, d);
            if (var != null) {
                float[] out = new float[var.length];
                for (int i = 0; i < var.length; i++) {
                    out[i] = (float) Math.sqrt(var[i]);
                }
                return out;
            }
            return null;
        }
        int gpuOp = switch (op) {
            case SUM -> GpuReduce.SUM;
            case MEAN -> GpuReduce.MEAN;
            case MAX -> GpuReduce.MAX;
            case MIN -> GpuReduce.MIN;
            case PROD -> GpuReduce.PROD;
            case VARIANCE -> GpuReduce.VARIANCE;
            default -> -1;
        };
        if (gpuOp == -1) return null;
        return GpuOptionalRuntime.tryFloatReduce(gpuOp, flat, n, d);
    }

    // ---- element-wise: GPU first, fallback to delegate ----

    @Override
    public float[] binaryOperate(float[] a, float[] b, BinaryOperation op) {
        if (gpuAvailable() && a.length >= GpuConfig.elementwiseMinElements()) {
            float[] result = tryGpuBinaryOp(a, b, op);
            if (result != null) {
                return result;
            }
        }
        return delegate.binaryOperate(a, b, op);
    }

    @Override
    public float[] unaryOp(float[] a, UniversalOperation op, float param) {
        if (gpuAvailable() && a.length >= GpuConfig.activationMinElements()) {
            float[] result = tryGpuActivation(a, op);
            if (result != null) {
                return result;
            }
        }
        return delegate.unaryOp(a, op, param);
    }

    private static float[] tryGpuBinaryOp(float[] a, float[] b, BinaryOperation op) {
        try {
            return switch (op) {
                case ADD -> GpuOptionalRuntime.tryFloatAdd(a, b);
                case SUBTRACT -> GpuOptionalRuntime.tryFloatSub(a, b);
                case MULTIPLY -> GpuOptionalRuntime.tryFloatMul(a, b);
                case DIVIDE -> GpuOptionalRuntime.tryFloatDiv(a, b);
                default -> null;
            };
        } catch (Throwable t) {
            return null;
        }
    }

    private static float[] tryGpuActivation(float[] a, UniversalOperation op) {
        try {
            return switch (op) {
                case RELU -> GpuOptionalRuntime.tryFloatRelu(a);
                case GELU -> GpuOptionalRuntime.tryFloatGelu(a);
                case SIGMOID -> GpuOptionalRuntime.tryFloatSigmoid(a);
                case TANH -> GpuOptionalRuntime.tryFloatTanh(a);
                case EXP -> GpuOptionalRuntime.tryFloatExp(a);
                case LOG -> GpuOptionalRuntime.tryFloatLog(a);
                case ABS -> GpuOptionalRuntime.tryFloatAbs(a);
                case SQRT -> GpuOptionalRuntime.tryFloatSqrt(a);
                case SIN -> GpuOptionalRuntime.tryFloatSin(a);
                case COS -> GpuOptionalRuntime.tryFloatCos(a);
                default -> null;
            };
        } catch (Throwable t) {
            return null;
        }
    }

    // ---- batchMatmul via FloatFlatGemm (internal GPU dispatch) ----

    @Override
    public float[] batchMatmul(float[] a, float[] b, int batch, int m, int k, int n) {
        return FloatFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
    }

    // ---- DL ops ----

    @Override
    public float[] batchSoftmax(float[] flat, int batch, int dim) {
        // GPU has no float softmax — delegate to SIMD/SISD
        return delegate.batchSoftmax(flat, batch, dim);
    }

    @Override
    public float[] batchLayerNorm(float[] x, float[] gamma, float[] beta, int batch, int dim, float eps) {
        // GPU has no float layer norm — delegate to SIMD/SISD
        return delegate.batchLayerNorm(x, gamma, beta, batch, dim, eps);
    }

    @Override
    public float[] im2col(float[] input, int C, int H, int W, int kH, int kW, int stride, int pad) {
        // GPU has no float im2col — delegate to SIMD/SISD
        return delegate.im2col(input, C, H, W, kH, kW, stride, pad);
    }

    @Override
    public float[] batchDropout(float[] flat, float p, long seed) {
        return delegate.batchDropout(flat, p, seed);
    }
}