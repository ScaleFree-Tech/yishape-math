package com.yishape.lab.math.autodiff.vmap;

import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.Future;

import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.SISDFloatComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MAX;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MEAN;
import static com.yishape.lab.math.compute.ops.ReduceOperation.MIN;
import static com.yishape.lab.math.compute.ops.ReduceOperation.PROD;
import static com.yishape.lab.math.compute.ops.ReduceOperation.STANDARD_DEVIATION;
import static com.yishape.lab.math.compute.ops.ReduceOperation.SUM;
import static com.yishape.lab.math.compute.ops.ReduceOperation.VARIANCE;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.RereDoubleMatrix;
import com.yishape.lab.util.YishapeLogger;

/**
 * Pure Java vmap backend. Always available — the final fallback.
 * Uses ForkJoin for large batches in reductions and delegates element-wise
 * operations to {@link SISDFloatComputer}.
 *
 * @author lteb2
 */
final class SisdVMap implements IVMap {

    private static final YishapeLogger log = YishapeLogger.getLogger(SisdVMap.class);

    private static final int PARALLEL_REDUCE_THRESHOLD = 256;
    private static final long PARALLEL_ELEMENT_THRESHOLD = 100_000L;

    private static final SISDFloatComputer SISD = new SISDFloatComputer();

    SisdVMap() {}

    // ---- stack / unstack ----

    @Override
    public float[] stack(float[][] arrays) {
        if (arrays == null || arrays.length == 0) {
            throw new IllegalArgumentException("stack requires non-empty input");
        }
        int n = arrays.length;
        int d = arrays[0].length;
        float[] result = new float[n * d];
        for (int i = 0; i < n; i++) {
            if (arrays[i].length != d) {
                throw new IllegalArgumentException(
                    "Dimension mismatch in stack: expected " + d + ", got " + arrays[i].length);
            }
            System.arraycopy(arrays[i], 0, result, i * d, d);
        }
        return result;
    }

    @Override
    public float[][] unstack(float[] flat, int n, int d) {
        if (flat == null) {
            throw new IllegalArgumentException("unstack requires non-null input");
        }
        float[][] result = new float[n][d];
        for (int i = 0; i < n; i++) {
            System.arraycopy(flat, i * d, result[i], 0, d);
        }
        return result;
    }

    // ---- batchReduce ----

    @Override
    public float[] batchReduce(float[] flat, int n, int d, ReduceOperation op) {
        if (flat == null || n <= 0 || d <= 0) {
            throw new IllegalArgumentException("batchReduce: invalid dimensions n=" + n + " d=" + d);
        }
        float[] result = new float[n];
        long total = (long) n * d;

        if (total >= PARALLEL_ELEMENT_THRESHOLD && n >= PARALLEL_REDUCE_THRESHOLD) {
            reduceRowsParallel(flat, n, d, op, result);
        } else {
            reduceRowsSequential(flat, 0, n, d, op, result);
        }
        return result;
    }

    /**
     * F-CRIT-6: rowOffset lets parallel chunks reduce their own row block.
     * The old 5-arg signature always started at row 0, so every parallel chunk
     * reduced rows [0, chunkLen) and wrote that result into out[from..to).
     */
    private static void reduceRowsSequential(float[] flat, int rowOffset, int n, int d,
                                              ReduceOperation op, float[] out) {
        switch (op) {
            case SUM -> {
                for (int i = 0; i < n; i++) out[i] = (float) kahanSum(flat, (rowOffset + i) * d, d);
            }
            case MEAN -> {
                for (int i = 0; i < n; i++) out[i] = (float) (kahanSum(flat, (rowOffset + i) * d, d) / d);
            }
            case MIN -> {
                for (int i = 0; i < n; i++) {
                    int off = (rowOffset + i) * d;
                    float v = flat[off];
                    for (int j = 1; j < d; j++) if (flat[off + j] < v) v = flat[off + j];
                    out[i] = v;
                }
            }
            case MAX -> {
                for (int i = 0; i < n; i++) {
                    int off = (rowOffset + i) * d;
                    float v = flat[off];
                    for (int j = 1; j < d; j++) if (flat[off + j] > v) v = flat[off + j];
                    out[i] = v;
                }
            }
            case VARIANCE -> {
                for (int i = 0; i < n; i++) {
                    int off = (rowOffset + i) * d;
                    double mean = kahanSum(flat, off, d) / d;
                    out[i] = (float) (kahanSsd(flat, off, d, mean) / (d - 1));
                }
            }
            case STANDARD_DEVIATION -> {
                for (int i = 0; i < n; i++) {
                    int off = (rowOffset + i) * d;
                    double mean = kahanSum(flat, off, d) / d;
                    out[i] = (float) Math.sqrt(kahanSsd(flat, off, d, mean) / (d - 1));
                }
            }
            case PROD -> {
                for (int i = 0; i < n; i++) {
                    int off = (rowOffset + i) * d;
                    float p = 1.0f;
                    for (int j = 0; j < d; j++) p *= flat[off + j];
                    out[i] = p;
                }
            }
        }
    }

    private static double kahanSum(float[] arr, int off, int len) {
        double sum = 0.0, c = 0.0;
        for (int j = 0; j < len; j++) {
            double y = (double) arr[off + j] - c;
            double t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
        return sum;
    }

    private static double kahanSsd(float[] arr, int off, int len, double mean) {
        double ssd = 0.0, c = 0.0;
        for (int j = 0; j < len; j++) {
            double diff = (double) arr[off + j] - mean;
            double t = diff * diff - c;
            double y = ssd + t;
            c = (y - ssd) - t;
            ssd = y;
        }
        return ssd;
    }

    private static void reduceRowsParallel(float[] flat, int n, int d,
                                            ReduceOperation op, float[] out) {
        ForkJoinPool pool = RereDoubleMatrix.getThreadPool();
        int numTasks = Math.min(pool.getParallelism(), (n + 63) / 64);
        int chunkSize = (n + numTasks - 1) / numTasks;
        @SuppressWarnings("unchecked")
        Future<?>[] futures = new Future[numTasks];
        for (int t = 0; t < numTasks; t++) {
            final int from = t * chunkSize;
            final int to = Math.min(from + chunkSize, n);
            if (from >= to) break;
            futures[t] = pool.submit(() -> {
                float[] local = new float[to - from];
                // F-CRIT-6: pass the row offset — the old call reduced rows
                // [0, to-from) of the FULL array for EVERY chunk, so rows
                // [chunk_start..n) all received chunk-0's result.
                reduceRowsSequential(flat, from, to - from, d, op, local);
                System.arraycopy(local, 0, out, from, local.length);
            });
        }
        for (Future<?> f : futures) {
            if (f != null) { try { f.get(); } catch (Exception e) { throw new RuntimeException(e); } }
        }
    }

    // ---- binaryOperate / unaryOp ----

    @Override
    public float[] binaryOperate(float[] a, float[] b, BinaryOperation op) {
        return SISD.binaryOperate(a, b, op);
    }

    @Override
    public float[] unaryOp(float[] a, UniversalOperation op, float param) {
        return SISD.universalOperate(a, op, param);
    }

    // ---- batchMatmul ----

    @Override
    public float[] batchMatmul(float[] a, float[] b, int batch, int m, int k, int n) {
        return FloatFlatGemm.flatMmulBatched(a, b, batch, m, k, n);
    }

    // ---- DL ops ----

    @Override
    public float[] batchSoftmax(float[] flat, int batch, int dim) {
        float[] out = new float[flat.length];
        for (int i = 0; i < batch; i++) {
            int off = i * dim;
            float max = flat[off];
            for (int j = 1; j < dim; j++) {
                if (flat[off + j] > max) max = flat[off + j];
            }
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = (float) Math.exp(flat[off + j] - max);
                out[off + j] = v;
                sum += v;
            }
            for (int j = 0; j < dim; j++) {
                out[off + j] /= sum;
            }
        }
        return out;
    }

    @Override
    public float[] batchLayerNorm(float[] x, float[] gamma, float[] beta, int batch, int dim, float eps) {
        float[] out = new float[x.length];
        for (int i = 0; i < batch; i++) {
            int off = i * dim;
            double mean = kahanSum(x, off, dim) / dim;
            double var = kahanSsd(x, off, dim, mean) / dim;
            double invStd = 1.0 / Math.sqrt(var + eps);
            for (int j = 0; j < dim; j++) {
                out[off + j] = (float) (((double) x[off + j] - mean) * invStd * gamma[j] + beta[j]);
            }
        }
        return out;
    }

    @Override
    public float[] im2col(float[] input, int C, int H, int W, int kH, int kW, int stride, int pad) {
        int outH = (H + 2 * pad - kH) / stride + 1;
        int outW = (W + 2 * pad - kW) / stride + 1;
        int cols = outH * outW;
        int rows = C * kH * kW;
        float[] out = new float[rows * cols];

        for (int c = 0; c < C; c++) {
            for (int kh = 0; kh < kH; kh++) {
                for (int kw = 0; kw < kW; kw++) {
                    int row = (c * kH + kh) * kW + kw;
                    for (int oh = 0; oh < outH; oh++) {
                        for (int ow = 0; ow < outW; ow++) {
                            int hIn = oh * stride + kh - pad;
                            int wIn = ow * stride + kw - pad;
                            float v = 0.0f;
                            if (hIn >= 0 && hIn < H && wIn >= 0 && wIn < W) {
                                v = input[(c * H + hIn) * W + wIn];
                            }
                            out[row * cols + oh * outW + ow] = v;
                        }
                    }
                }
            }
        }
        return out;
    }

    @Override
    public float[] batchDropout(float[] flat, float p, long seed) {
        if (p <= 0.0f) {
            return flat.clone();
        }
        float[] out = new float[flat.length];
        float scale = 1.0f / (1.0f - p);
        Random rng = new Random(seed);
        // Generate mask in chunks to balance speed vs memory
        int len = flat.length;
        int chunk = Math.min(len, 4096);
        float[] maskChunk = new float[chunk];
        for (int off = 0; off < len; off += chunk) {
            int cur = Math.min(chunk, len - off);
            for (int j = 0; j < cur; j++) {
                maskChunk[j] = rng.nextFloat();
            }
            for (int j = 0; j < cur; j++) {
                out[off + j] = (maskChunk[j] < p) ? 0.0f : flat[off + j] * scale;
            }
        }
        return out;
    }
}