package com.yishape.lab.math.autodiff.vmap;

import java.util.Arrays;

import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.IFloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.util.YishapeLogger;

/**
 * SIMD (Vector API) vmap backend. Reflectively loads {@code SIMDFloatComputer}
 * so this class compiles even without {@code --add-modules jdk.incubator.vector}.
 * Falls back to {@link SisdVMap} when SIMD is unavailable.
 *
 * <p>DL operations ({@code batchSoftmax}, {@code batchLayerNorm}, {@code im2col},
 * {@code batchDropout}) delegate to the SISD fallback — the multi-pass per-row
 * reduction logic in these ops does not benefit meaningfully from SIMD over scalar.
 *
 * @author lteb2
 */
final class SimdVMap implements IVMap {

    private static final YishapeLogger log = YishapeLogger.getLogger(SimdVMap.class);

    private final SisdVMap sisd;
    private final IFloatVectorComputer simdComputer;

    SimdVMap(SisdVMap sisdFallback) {
        this.sisd = sisdFallback;
        this.simdComputer = loadSimdComputer();
    }

    private static IFloatVectorComputer loadSimdComputer() {
        try {
            Class<?> cls = Class.forName("com.yishape.lab.math.compute.SIMDFloatComputer");
            return (IFloatVectorComputer) cls.getDeclaredConstructor().newInstance();
        } catch (Throwable t) {
            return null;
        }
    }

    private boolean simdAvailable() {
        return simdComputer != null;
    }

    // ---- stack / unstack (pure memory) ----

    @Override
    public float[] stack(float[][] arrays) {
        return sisd.stack(arrays);
    }

    @Override
    public float[][] unstack(float[] flat, int n, int d) {
        return sisd.unstack(flat, n, d);
    }

    // ---- batchReduce: per-row SIMD reduce, fallback SISD ----

    @Override
    public float[] batchReduce(float[] flat, int n, int d, ReduceOperation op) {
        if (!simdAvailable()) {
            return sisd.batchReduce(flat, n, d, op);
        }
        float[] result = new float[n];
        for (int i = 0; i < n; i++) {
            int off = i * d;
            float[] row = Arrays.copyOfRange(flat, off, off + d);
            result[i] = simdComputer.reduceOperate(row, op);
        }
        return result;
    }

    // ---- element-wise: delegate to SIMD, fallback SISD ----

    @Override
    public float[] binaryOperate(float[] a, float[] b, BinaryOperation op) {
        if (simdAvailable()) {
            return simdComputer.binaryOperate(a, b, op);
        }
        return sisd.binaryOperate(a, b, op);
    }

    @Override
    public float[] unaryOp(float[] a, UniversalOperation op, float param) {
        if (simdAvailable()) {
            return simdComputer.universalOperate(a, op, param);
        }
        return sisd.unaryOp(a, op, param);
    }

    // ---- batchMatmul via FloatFlatGemm ----

    @Override
    public float[] batchMatmul(float[] a, float[] b, int batch, int m, int k, int n) {
        return FloatFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
    }

    // ---- DL ops: delegate to SISD ----

    @Override
    public float[] batchSoftmax(float[] flat, int batch, int dim) {
        return sisd.batchSoftmax(flat, batch, dim);
    }

    @Override
    public float[] batchLayerNorm(float[] x, float[] gamma, float[] beta, int batch, int dim, float eps) {
        return sisd.batchLayerNorm(x, gamma, beta, batch, dim, eps);
    }

    @Override
    public float[] im2col(float[] input, int C, int H, int W, int kH, int kW, int stride, int pad) {
        return sisd.im2col(input, C, H, W, kH, kW, stride, pad);
    }

    @Override
    public float[] batchDropout(float[] flat, float p, long seed) {
        return sisd.batchDropout(flat, p, seed);
    }
}