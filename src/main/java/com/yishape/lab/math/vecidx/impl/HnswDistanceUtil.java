package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.BinaryReduceOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;

/**
 * HNSW 距离计算工具 — SIMD 加速 + 零分配。
 *
 * <p>使用 ThreadLocal 缓冲区消除距离计算中的临时数组分配。
 * SIMD 不可用时自动回退到标量路径（FloatVectorComputer 内部处理）。</p>
 */
final class HnswDistanceUtil {

    private static final ThreadLocal<FloatVectorComputer> FVC =
            ThreadLocal.withInitial(FloatVectorComputer::new);

    static final int[] EMPTY_NEIGHBORS = new int[0];

    /** SIMD 加速的最小维度阈值（低于此值标量更快，避免 SIMD 调度开销） */
    private static final int SIMD_THRESHOLD = 128;

    /** ThreadLocal 缓冲区，避免每次距离计算分配临时数组 */
    private static final ThreadLocal<float[]> BUF_A = ThreadLocal.withInitial(() -> new float[0]);
    private static final ThreadLocal<float[]> BUF_B = ThreadLocal.withInitial(() -> new float[0]);
    private static final ThreadLocal<float[]> BUF_DIFF = ThreadLocal.withInitial(() -> new float[0]);

    private HnswDistanceUtil() {}

    private static float[] ensureBuf(ThreadLocal<float[]> tl, int size) {
        float[] buf = tl.get();
        if (buf.length < size) {
            buf = new float[size];
            tl.set(buf);
        }
        return buf;
    }

    /**
     * query[0..dim) 与 vectors[nodeId*dim .. (nodeId+1)*dim) 的 squared Euclidean 距离。
     * 高维度（≥SIMD_THRESHOLD）使用 FloatVectorComputer SIMD 加速。
     */
    static float distToFlat(float[] query, float[] vectors, int nodeId, int dim) {
        int base = nodeId * dim;
        if (dim < SIMD_THRESHOLD) {
            // 标量路径：JIT 可内联，无分配
            float sum = 0;
            for (int i = 0; i < dim; i++) {
                float d = query[i] - vectors[base + i];
                sum += d * d;
            }
            return sum;
        }
        // SIMD 路径
        FloatVectorComputer fvc = FVC.get();
        float[] bufB = ensureBuf(BUF_B, dim);
        System.arraycopy(vectors, base, bufB, 0, dim);
        float[] diff = fvc.binaryOperate(query, bufB, BinaryOperation.SUBTRACT);
        float[] sq = fvc.binaryOperate(diff, diff, BinaryOperation.MULTIPLY);
        return fvc.reduceOperate(sq, ReduceOperation.SUM);
    }

    /**
     * 两个节点之间的 squared 距离（利用 normSq 缓存 + DOT）。
     */
    static float distById(float[] vectors, float[] normSq, int a, int b, int dim) {
        if (dim < SIMD_THRESHOLD) {
            float sum = 0;
            int offA = a * dim, offB = b * dim;
            for (int i = 0; i < dim; i++) {
                float d = vectors[offA + i] - vectors[offB + i];
                sum += d * d;
            }
            return sum;
        }
        float[] va = ensureBuf(BUF_A, dim);
        float[] vb = ensureBuf(BUF_B, dim);
        System.arraycopy(vectors, a * dim, va, 0, dim);
        System.arraycopy(vectors, b * dim, vb, 0, dim);
        FloatVectorComputer fvc = FVC.get();
        float dot = fvc.binaryReduceOperate(va, vb, BinaryReduceOperation.DOT);
        return Math.max(0, normSq[a] + normSq[b] - 2 * dot);
    }

    /**
     * 两个独立 float[] 之间的 squared 距离（用于 mmap 场景）。
     */
    static float distArrays(float[] a, float[] b, int dim) {
        if (dim < SIMD_THRESHOLD) {
            float sum = 0;
            for (int i = 0; i < dim; i++) {
                float d = a[i] - b[i];
                sum += d * d;
            }
            return sum;
        }
        FloatVectorComputer fvc = FVC.get();
        float[] diff = fvc.binaryOperate(a, b, BinaryOperation.SUBTRACT);
        float[] sq = fvc.binaryOperate(diff, diff, BinaryOperation.MULTIPLY);
        return fvc.reduceOperate(sq, ReduceOperation.SUM);
    }

    /**
     * 归一化向量。
     */
    static float[] normalize(float[] v, int dim) {
        float ns = computeNormSq(v, dim);
        if (ns < 1e-12f) return v.clone();
        float inv = 1.0f / (float) Math.sqrt(ns);
        float[] out = new float[dim];
        for (int i = 0; i < dim; i++) out[i] = v[i] * inv;
        return out;
    }

    /**
     * 计算单个向量的 L2 范数平方。
     */
    static float computeNormSq(float[] v, int dim) {
        if (dim < SIMD_THRESHOLD) {
            float ns = 0;
            for (int i = 0; i < dim; i++) ns += v[i] * v[i];
            return ns;
        }
        FloatVectorComputer fvc = FVC.get();
        float[] sq = fvc.binaryOperate(v, v, BinaryOperation.MULTIPLY);
        return fvc.reduceOperate(sq, ReduceOperation.SUM);
    }

    /**
     * 批量计算 flat 数组中所有向量的 normSq。
     */
    static void computeAllNormSq(float[] vectors, float[] normSq, int N, int dim) {
        for (int i = 0; i < N; i++) {
            int base = i * dim;
            float[] slice = new float[dim];
            System.arraycopy(vectors, base, slice, 0, dim);
            normSq[i] = computeNormSq(slice, dim);
        }
    }
}