package com.yishape.lab.math.autodiff.vmap;

import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.hpc.HpcConfig;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import static com.yishape.lab.math.compute.ops.BinaryOperation.ADD;
import static com.yishape.lab.math.compute.ops.BinaryOperation.DIVIDE;
import static com.yishape.lab.math.compute.ops.BinaryOperation.MULTIPLY;
import static com.yishape.lab.math.compute.ops.BinaryOperation.SUBTRACT;
import com.yishape.lab.math.compute.ops.ReduceOperation;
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
 * HPC (Rust native) vmap backend. Uses HPC for element-wise ops, batched
 * GEMM, and im2col. No native batched reduction — delegates reduction,
 * softmax, layer norm, and dropout to SIMD or SISD.
 *
 * @author lteb2
 */
final class HpcVMap implements IVMap {

    private static final YishapeLogger log = YishapeLogger.getLogger(HpcVMap.class);

    private final IVMap delegate;

    HpcVMap(IVMap delegate) {
        this.delegate = delegate;
    }

    private boolean hpcAvailable() {
        return HpcConfig.allowAttempts() && HpcOptionalRuntime.isNativeRuntimeAvailable();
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

    // ---- batchReduce: no native HPC batched reduce, delegate ----

    @Override
    public float[] batchReduce(float[] flat, int n, int d, ReduceOperation op) {
        return delegate.batchReduce(flat, n, d, op);
    }

    // ---- element-wise: try HPC first, fallback to delegate ----

    @Override
    public float[] binaryOperate(float[] a, float[] b, BinaryOperation op) {
        if (hpcAvailable() && a.length >= VMapConfig.hpcElementwiseThreshold()) {
            float[] result = tryHpcBinaryOp(a, b, op);
            if (result != null) {
                return result;
            }
        }
        return delegate.binaryOperate(a, b, op);
    }

    @Override
    public float[] unaryOp(float[] a, UniversalOperation op, float param) {
        if (hpcAvailable() && a.length >= VMapConfig.hpcElementwiseThreshold()) {
            float[] result = tryHpcUnaryOp(a, op);
            if (result != null) {
                return result;
            }
        }
        return delegate.unaryOp(a, op, param);
    }

    private static float[] tryHpcBinaryOp(float[] a, float[] b, BinaryOperation op) {
        String name = switch (op) {
            case ADD -> "addF32";
            case SUBTRACT -> "subF32";
            case MULTIPLY -> "mulF32";
            case DIVIDE -> "divF32";
            default -> null;
        };
        if (name == null) return null;
        return HpcOptionalRuntime.tryFloatElementwise(name, a, b);
    }

    private static float[] tryHpcUnaryOp(float[] a, UniversalOperation op) {
        String name = switch (op) {
            case RELU -> "reluF32";
            case SIGMOID -> "sigmoidF32";
            case TANH -> "tanhF32";
            case GELU -> "geluF32";
            case EXP -> "expF32";
            case LOG -> "logF32";
            case ABS -> "absF32";
            case SQRT -> "sqrtF32";
            case SIN -> "sinF32";
            case COS -> "cosF32";
            default -> null;
        };
        if (name == null) return null;
        return HpcOptionalRuntime.tryFloatActivation(name, a);
    }

    // ---- batchMatmul via FloatFlatGemm (internal HPC dispatch) ----

    @Override
    public float[] batchMatmul(float[] a, float[] b, int batch, int m, int k, int n) {
        return FloatFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
    }

    // ---- DL ops ----

    @Override
    public float[] batchSoftmax(float[] flat, int batch, int dim) {
        return delegate.batchSoftmax(flat, batch, dim);
    }

    @Override
    public float[] batchLayerNorm(float[] x, float[] gamma, float[] beta, int batch, int dim, float eps) {
        return delegate.batchLayerNorm(x, gamma, beta, batch, dim, eps);
    }

    @Override
    public float[] im2col(float[] input, int C, int H, int W, int kH, int kW, int stride, int pad) {
        // HpcIm2col only supports double[] — delegate to SIMD/SISD for float[]
        return delegate.im2col(input, C, H, W, kH, kW, stride, pad);
    }

    @Override
    public float[] batchDropout(float[] flat, float p, long seed) {
        return delegate.batchDropout(flat, p, seed);
    }
}