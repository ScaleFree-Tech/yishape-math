package com.yishape.lab.math.autodiff.impl.delegate;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.gpu.GpuActivation;
import com.yishape.lab.math.compute.gpu.GpuReduce;
import com.yishape.lab.math.compute.hpc.HpcIm2col;
import com.yishape.lab.math.compute.hpc.HpcLoss;
import com.yishape.lab.math.compute.hpc.HpcCross;
import com.yishape.lab.math.compute.hpc.HpcGridSample;
import com.yishape.lab.math.compute.hpc.HpcTrapezoidalScan;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.tensor.EinsumParser;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;
import com.yishape.lab.math.compute.gpu.GpuGroupNorm;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.graph.ScalarParamEncoding;
import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorNormNN {
    private static final FloatVectorComputer COMPUTER = new FloatVectorComputer();
    private DiffTensorNormNN() { /* utility class */ }

// ==================== Layer/Batch Normalization ====================

public static IDiffTensor layerNorm(RereDiffTensor tensor, IDiffTensor gamma, IDiffTensor beta, double eps) {
    RereDiffTensor gr = (RereDiffTensor) gamma;
    RereDiffTensor br = (RereDiffTensor) beta;
    long totalSize = tensor.value.totalSize();
    int features = tensor.value.dim(tensor.rank() - 1);
    if (totalSize % features != 0) {
        throw new IllegalArgumentException(
            "Input size (" + totalSize + ") not divisible by features (" + features + ")");
    }
    int batch = (int) (totalSize / features);

    float[] xd = tensor.value.toFloatArray();
    float[] gd = gr.value.toFloatArray();
    float[] bd = br.value.toFloatArray();

    float[] y = new float[Math.toIntExact(totalSize)];
    float[] xHat = new float[Math.toIntExact(totalSize)];
    float[] means = new float[batch];
    float[] sigmas = new float[batch];

    for (int p = 0; p < batch; p++) {
        int off = p * features;
        float mean = 0;
        for (int j = 0; j < features; j++) mean += xd[off + j];
        mean /= features;
        means[p] = mean;
        float var = 0;
        for (int j = 0; j < features; j++) { float d = xd[off + j] - mean; var += d * d; }
        var /= features;
        float sigma = (float) Math.sqrt(var + eps);
        sigmas[p] = sigma;
        for (int j = 0; j < features; j++) {
            xHat[off + j] = (xd[off + j] - mean) / sigma;
            y[off + j] = gd[j] * xHat[off + j] + bd[j];
        }
    }

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpG = self.inputs.get(1);
        RereDiffTensor inpB = self.inputs.get(2);
        float[] g = self.grad;
        // Perf: reuse gd captured from forward instead of re-extracting via gr.value.toFloatArray()
        float[] cg = gd;
        int m = (int) inpX.value.totalSize();
        float[] dx = FloatAutodiffBufferPool.acquire(m);
        float[] dGamma = FloatAutodiffBufferPool.acquire(features);
        float[] dBeta = FloatAutodiffBufferPool.acquire(features);
        // Fix: clone captured arrays inside closure to prevent stale reads
        float[] lMn = means.clone();
        float[] lSi = sigmas.clone();
        float[] lXH = xHat.clone();
        for (int p = 0; p < batch; p++) {
            int off = p * features;
            float sigma = lSi[p];
            float mean = lMn[p];
            float sumGT = 0, sumGTXH = 0;
            for (int j = 0; j < features; j++) {
                float gt = g[off + j] * cg[j];
                sumGT += gt;
                sumGTXH += gt * lXH[off + j];
            }
            float invFS = 1.0f / (features * sigma);
            for (int j = 0; j < features; j++) {
                float gt = g[off + j] * cg[j];
                dx[off + j] = (features * gt - sumGT - lXH[off + j] * sumGTXH) * invFS;
            }
            for (int j = 0; j < features; j++) {
                dGamma[j] += g[off + j] * lXH[off + j];
                dBeta[j] += g[off + j];
            }
        }
        inpX.accGradFromPooled(dx, m);
        inpG.accGradFromPooled(dGamma, features);
        inpB.accGradFromPooled(dBeta, features);
    };
    RereDiffTensor result = new RereDiffTensor(y, tensor.shape(), List.of(tensor, gr, br), bw, "layerNorm");
    result.scalarParam = eps;
    return result;
}

public static IDiffTensor batchNorm(RereDiffTensor tensor, IDiffTensor gamma, IDiffTensor beta, double eps) {
    RereDiffTensor gr = (RereDiffTensor) gamma;
    RereDiffTensor br = (RereDiffTensor) beta;
    long totalSize = tensor.value.totalSize();
    int features = tensor.value.dim(tensor.rank() - 1);
    if (totalSize % features != 0) {
        throw new IllegalArgumentException(
            "Input size (" + totalSize + ") not divisible by features (" + features + ")");
    }
    int batch = (int) (totalSize / features);

    float[] xd = tensor.value.toFloatArray();
    float[] gd = gr.value.toFloatArray();
    float[] bd = br.value.toFloatArray();

    float[] y = new float[Math.toIntExact(totalSize)];
    float[] means = new float[features];
    float[] invSigmas = new float[features];

    for (int j = 0; j < features; j++) {
        float mean = 0;
        for (int i = 0; i < batch; i++) mean += xd[i * features + j];
        mean /= batch;
        means[j] = mean;
        float var = 0;
        for (int i = 0; i < batch; i++) { float d = xd[i * features + j] - mean; var += d * d; }
        var /= batch;
        float invSigma = 1.0f / (float) Math.sqrt(var + eps);
        invSigmas[j] = invSigma;
        for (int i = 0; i < batch; i++) {
            int idx = i * features + j;
            float xHat = (xd[idx] - mean) * invSigma;
            y[idx] = gd[j] * xHat + bd[j];
        }
    }

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpG = self.inputs.get(1);
        RereDiffTensor inpB = self.inputs.get(2);
        float[] g = self.grad;
        // Perf: reuse gd captured from forward instead of re-extracting via gr.value.toFloatArray()
        float[] cg = gd;
        int m = (int) inpX.value.totalSize();
        float[] dx = FloatAutodiffBufferPool.acquire(m);
        float[] dGamma = FloatAutodiffBufferPool.acquire(features);
        float[] dBeta = FloatAutodiffBufferPool.acquire(features);
        // Fix 2.2: clone inside backward closure — each backward() call gets its own copy
        float[] lMn = means.clone();
        float[] lIS = invSigmas.clone();
        float[] lxd = xd.clone();
        for (int j = 0; j < features; j++) {
            float invSig = lIS[j];
            float mean = lMn[j];
            float dg = 0, db = 0, sumG = 0, sumGXHat = 0;
            float[] xHatCache = new float[batch];
            for (int i = 0; i < batch; i++) {
                int idx = i * features + j;
                float xHat = (lxd[idx] - mean) * invSig;
                xHatCache[i] = xHat;
                dg += g[idx] * xHat;
                db += g[idx];
                sumG += g[idx];
                sumGXHat += g[idx] * xHat;
            }
            dGamma[j] = dg;
            dBeta[j] = db;
            float scale = cg[j] * invSig / batch;
            for (int i = 0; i < batch; i++) {
                int idx = i * features + j;
                dx[idx] = scale * (batch * g[idx] - sumG - xHatCache[i] * sumGXHat);
            }
        }
        inpX.accGradFromPooled(dx, m);
        inpG.accGradFromPooled(dGamma, features);
        inpB.accGradFromPooled(dBeta, features);
    };
    RereDiffTensor result = new RereDiffTensor(y, tensor.shape(), List.of(tensor, gr, br), bw, "batchNorm");
    result.scalarParam = eps;
    return result;
}

public static IDiffTensor rmsNorm(RereDiffTensor tensor, IDiffTensor gamma, double eps) {
    RereDiffTensor gr = (RereDiffTensor) gamma;
    long totalSize = tensor.value.totalSize();
    int features = tensor.value.dim(tensor.rank() - 1);
    if (totalSize % features != 0) {
        throw new IllegalArgumentException(
            "Input size (" + totalSize + ") not divisible by features (" + features + ")");
    }
    int batch = (int) (totalSize / features);

    float[] xd = tensor.value.toFloatArray();
    float[] gd = gr.value.toFloatArray();
    float[] y = new float[Math.toIntExact(totalSize)];
    float[] rmsVals = new float[batch];

    // Try HPC accelerated path first (f32, no double conversion)
    // Note: tryRMSNormForwardF32 does not output rms values, so we compute them separately
    boolean hpcOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryRMSNormForwardF32(
            xd, gd, batch, features, (float) eps, y);

    // Compute rmsVals in float (needed for backward pass)
    for (int p = 0; p < batch; p++) {
        int off = p * features;
        float sumSq = 0;
        for (int j = 0; j < features; j++) sumSq += xd[off + j] * xd[off + j];
        rmsVals[p] = (float) Math.sqrt(sumSq / features + eps);
    }

    if (!hpcOk) {
        // SISD fallback: y = x / sqrt(mean(x^2) + eps) * gamma
        for (int p = 0; p < batch; p++) {
            int off = p * features;
            float invRms = 1.0f / rmsVals[p];
            for (int j = 0; j < features; j++) {
                y[off + j] = xd[off + j] * invRms * gd[j];
            }
        }
    }

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpG = self.inputs.get(1);
        float[] g = self.grad;
        int m = (int) inpX.value.totalSize();
        float[] dx = FloatAutodiffBufferPool.acquire(m);
        float[] dGamma = FloatAutodiffBufferPool.acquire(features);
        // Clone rmsVals inside backward closure to prevent stale reads
        float[] lRms = rmsVals.clone();
        // Try f32 HPC backward first (zero conversion overhead)
        boolean hpcBwdOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryRMSNormBackwardF32(
                xd, gd, g, lRms, batch, features, (float) eps, dx, dGamma);
        if (!hpcBwdOk) {
            // Fall back to double[] HPC, then SISD
            double[] xdD2 = new double[xd.length]; for (int ii = 0; ii < xd.length; ii++) xdD2[ii] = xd[ii];
            double[] gdD2 = new double[gd.length]; for (int ii = 0; ii < gd.length; ii++) gdD2[ii] = gd[ii];
            double[] gD = new double[g.length]; for (int ii = 0; ii < g.length; ii++) gD[ii] = g[ii];
            double[] lRmsD = new double[lRms.length]; for (int ii = 0; ii < lRms.length; ii++) lRmsD[ii] = lRms[ii];
            double[] dxD = new double[dx.length];
            double[] dGammaD = new double[dGamma.length];
            if (com.yishape.lab.math.compute.hpc.HpcNorm.tryRMSNormBackward(
                    xdD2, gdD2, gD, lRmsD, batch, features, eps, dxD, dGammaD)) {
                // HPC success: copy back from double[] to float[]
                for (int ii = 0; ii < dx.length; ii++) dx[ii] = (float) dxD[ii];
                for (int ii = 0; ii < dGamma.length; ii++) dGamma[ii] = (float) dGammaD[ii];
                hpcBwdOk = true;
            }
        }
        if (!hpcBwdOk) {
            // SISD fallback
            // y_i = γ_i·x_i/r, r = √(mean(x²)+ε)
            // dx_k = γ_k·g_k/r − x_k·(Σ_j g_j·γ_j·x_j)/(n·r³)
            // (γ appears INSIDE the sum; the second term must NOT carry an extra γ_k.
            //  The previous code used Σ g·x and multiplied the second term by γ_k — both
            //  errors cancelled only for uniform γ, which is why the old test missed this.)
            for (int p = 0; p < batch; p++) {
                int off = p * features;
                float rms = lRms[p];
                // Guard: clamp rms to prevent Infinity/NaN when eps=0 and all-zero input
                float rmsClamped = Math.max(rms, 1e-15f);
                float invRms = 1.0f / rmsClamped;
                float invRms3 = invRms * invRms * invRms; // 1/rms^3
                float sumGXR = 0;
                for (int j = 0; j < features; j++) {
                    sumGXR += g[off + j] * xd[off + j] * gd[j];
                }
                float scale = sumGXR * invRms3 / features;
                for (int j = 0; j < features; j++) {
                    int idx = off + j;
                    dx[idx] = g[idx] * invRms * gd[j] - xd[idx] * scale;
                }
                for (int j = 0; j < features; j++) {
                    int idx = off + j;
                    dGamma[j] += g[idx] * xd[idx] * invRms;
                }
            }
        }
        inpX.accGradFromPooled(dx, m);
        inpG.accGradFromPooled(dGamma, features);
    };
    RereDiffTensor result = new RereDiffTensor(y, tensor.shape(), List.of(tensor, gr), bw, "rmsNorm");
    result.scalarParam = eps;
    return result;
}

public static IDiffTensor embedding(RereDiffTensor tensor, IDiffTensor indices) {
    // Differentiable embedding lookup: gather rows from this embedding table.
    // tensor.shape = [vocabSize, embeddingDim], indices can be any integer tensor.
    // Returns [*indices.shape, embeddingDim]
    RereDiffTensor idx = (RereDiffTensor) indices;
    int[] idxShape = idx.shape();
    int embeddingDim = tensor.dim(tensor.rank() - 1);
    // Flatten indices to 1D, gather, then reshape.
    // NOTE: opTag is deliberately NOT overridden to "embedding" on the reshape node.
    // The previous setOpTag caused GPU graph execution to crash at yishape_math_gpu
    // graph.rs:906 (index out of bounds: len 1, idx 1) because the Rust GPU handler
    // for "embedding" expected 2 direct inputs (weight + indices), but the tag was on
    // the reshape node which has only 1 input (the gather result).
    // Individual indexSelect(gather) + reshape are both fully supported by GPU/HPC.
    IDiffTensor flatIdx = idx.reshape((int) idx.totalSize());
    return tensor.indexSelect(0, flatIdx).reshape(outShape(idxShape, embeddingDim));
}

/** Helper: compute output shape [*idxShape, embeddingDim]. */
private static int[] outShape(int[] idxShape, int embeddingDim) {
    int[] outShape = new int[idxShape.length + 1];
    System.arraycopy(idxShape, 0, outShape, 0, idxShape.length);
    outShape[idxShape.length] = embeddingDim;
    return outShape;
}

public static IDiffTensor rope(RereDiffTensor tensor, int dim, int maxLen, double base) {
    // Rotary Position Embedding: apply rotation to pairs in the last dimension.
    // dim is typically headDim/2 (half the actual dimension).
    // Uses structural loops over positions (OK per CLAUDE.md exception for structural loops).
    int[] sh = tensor.shape();
    int rank = tensor.rank();
    long totalSize = tensor.value.totalSize();
    int headDim = sh[rank - 1];
    // dim controls how many pairs to rotate (half the feature dim).
    // headDim is the actual last dimension — never overwrite it, as it's used for stride.
    // If the user passes dim != headDim/2, we rotate only dim pairs within headDim elements,
    // leaving the remaining headDim - 2*dim elements unchanged.
    if (2 * dim > headDim) {
        throw new IllegalArgumentException(
            "rope dim=" + dim + " requires headDim >= " + (2 * dim) + ", but headDim=" + headDim);
    }

    // Compute seqLen from shape, not total/lastDim (which absorbs batch for rank > 2)
    int seqLen;
    long batchSize;
    if (rank == 2) {
        seqLen = sh[0];
        batchSize = 1;
    } else {
        seqLen = sh[rank - 2];
        batchSize = totalSize / (seqLen * headDim);
    }
    int batchStride = seqLen * headDim;

    int fHeadDim = headDim; // final copy for lambda
    int fSeqLen = seqLen;   // final copy for lambda
    long fBatchSize = batchSize;
    int fBatchStride = batchStride;
    float[] xd = tensor.value.toFloatArray();
    float[] y = new float[Math.toIntExact(totalSize)];

    // Pre-compute sin/cos tables for all positions and all pairs
    // Each position pos and pair i uses angle = pos / base^(2i/dim)
    // where i ranges 0..dim-1 (half-dim)
    int halfDim = dim;
    int fHalfDim = halfDim; // final copy for lambda
    float[] cosTable = new float[seqLen * halfDim];
    float[] sinTable = new float[seqLen * halfDim];
    for (int pos = 0; pos < seqLen; pos++) {
        int baseOff = pos * halfDim;
        for (int i = 0; i < halfDim; i++) {
            float theta = (float) (pos / Math.pow(base, 2.0 * i / dim));
            cosTable[baseOff + i] = (float) Math.cos(theta);
            sinTable[baseOff + i] = (float) Math.sin(theta);
        }
    }

    // Apply rotation per batch element
    for (int b = 0; b < batchSize; b++) {
        int batchOff = b * fBatchStride;
        for (int pos = 0; pos < seqLen; pos++) {
            int posOff = batchOff + pos * fHeadDim;
            int tblOff = pos * fHalfDim;
            for (int i = 0; i < fHalfDim; i++) {
                int idx2i = posOff + 2 * i;
                int idx2i1 = idx2i + 1;
                float x1 = xd[idx2i];
                float x2 = xd[idx2i1];
                float c = cosTable[tblOff + i];
                float s = sinTable[tblOff + i];
                y[idx2i] = x1 * c - x2 * s;
                y[idx2i1] = x1 * s + x2 * c;
            }
        }
    }

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        float[] g = self.grad;
        int dxRopeSize = g.length;
        float[] dx = FloatAutodiffBufferPool.acquire(dxRopeSize);
        for (int b = 0; b < fBatchSize; b++) {
            int batchOff = b * fBatchStride;
            for (int pos = 0; pos < fSeqLen; pos++) {
                int posOff = batchOff + pos * fHeadDim;
                int tblOff = pos * fHalfDim;
                for (int i = 0; i < fHalfDim; i++) {
                    int idx2i = posOff + 2 * i;
                    int idx2i1 = idx2i + 1;
                    float dY1 = g[idx2i];
                    float dY2 = g[idx2i1];
                    float c = cosTable[tblOff + i];
                    float s = sinTable[tblOff + i];
                    // Forward: [y1, y2] = [c, -s; s, c] @ [x1, x2]
                    // dL/d[x1,x2] = R^T @ [dY1, dY2] = [c, s; -s, c] @ [dY1, dY2]
                    dx[idx2i] = dY1 * c + dY2 * s;
                    dx[idx2i1] = -dY1 * s + dY2 * c;
                }
            }
        }
        inpX.accGradFromPooled(dx, dxRopeSize);
    };
    RereDiffTensor result = new RereDiffTensor(y, tensor.shape(), List.of(tensor), bw, "rope");
    result.scalarParam = dim;
    result.scalarParam2 = base;
    return result;
}

public static IDiffTensor[] lstmCell(RereDiffTensor tensor, IDiffTensor x, IDiffTensor hPrev, IDiffTensor cPrev,
                               IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
    // gates = x @ W_i^T + hPrev @ W_h^T + bias
    // x: [batch, inputSize], wInput: [4H, inputSize] → wInput^T: [inputSize, 4H]
    // hPrev: [batch, hiddenSize], wHidden: [4H, hiddenSize] → wHidden^T: [hiddenSize, 4H]
    IDiffTensor gates = x.mmul(wInput.transpose()).add(hPrev.mmul(wHidden.transpose()));
    if (bias != null) gates = gates.add(bias);
    IDiffTensor[] splitGates = gates.chunk(4, gates.rank() - 1);
    IDiffTensor i = splitGates[0].sigmoid();
    IDiffTensor f = splitGates[1].sigmoid();
    IDiffTensor o = splitGates[2].sigmoid();
    IDiffTensor g = splitGates[3].tanh();
    IDiffTensor c = f.mul(cPrev).add(i.mul(g));
    IDiffTensor h = o.mul(c.tanh());
    return new IDiffTensor[]{h, c};
}

public static IDiffTensor gruCell(RereDiffTensor tensor, IDiffTensor x, IDiffTensor hPrev,
                           IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
    // gates = x @ W_i^T + hPrev @ W_h^T + bias
    // x: [batch, inputSize], wInput: [3H, inputSize]
    // hPrev: [batch, hiddenSize], wHidden: [3H, hiddenSize]
    // GRU: z/r/n with r gating hidden part of n
    IDiffTensor xGates = x.mmul(wInput.transpose());
    IDiffTensor hGates = hPrev.mmul(wHidden.transpose());
    IDiffTensor[] xParts = xGates.chunk(3, xGates.rank() - 1);
    IDiffTensor[] hParts = hGates.chunk(3, hGates.rank() - 1);
    IDiffTensor z = xParts[0].add(hParts[0]).sigmoid();
    IDiffTensor r = xParts[1].add(hParts[1]).sigmoid();
    IDiffTensor nPre = xParts[2];
    if (bias != null) {
        IDiffTensor[] biasParts = bias.chunk(3, bias.rank() - 1);
        nPre = nPre.add(biasParts[2]);
    }
    IDiffTensor n = nPre.add(r.mul(hParts[2])).tanh();
    IDiffTensor h = z.neg().add(1.0f).mul(n).add(z.mul(hPrev));
    return h;
}

public static IDiffTensor conv2d(RereDiffTensor tensor, IDiffTensor weight, IDiffTensor bias,
                           int stride, int padding, int dilation) {
    RereDiffTensor w = (RereDiffTensor) weight;
    RereDiffTensor b = (RereDiffTensor) bias;
    int[] inShape = tensor.shape();
    if (inShape.length != 4) {
        throw new IllegalArgumentException("conv2d: input must be 4-D [N,C,H,W], got rank=" + inShape.length);
    }
    int N = inShape[0], C = inShape[1], H = inShape[2], W_in = inShape[3];
    int[] wShape = w.shape();
    int outC = wShape[0], inC = wShape[1], kH = wShape[2], kW = wShape[3];
    if (inC != C) {
        throw new IllegalArgumentException("conv2d: weight inCh=" + inC + " != input C=" + C);
    }
    int outH = (H + 2 * padding - dilation * (kH - 1) - 1) / stride + 1;
    int outW = (W_in + 2 * padding - dilation * (kW - 1) - 1) / stride + 1;
    if (outH <= 0 || outW <= 0) {
        throw new IllegalArgumentException("conv2d: output size invalid outH=" + outH + " outW=" + outW);
    }
    int outHW = outH * outW;
    long M = (long) N * outHW;
    if (M > Integer.MAX_VALUE / 8) {
        throw new IllegalArgumentException("conv2d: output too large");
    }
    int mM = (int) M;
    int Kcol = C * kH * kW;

    float[] xd = tensor.value.toFloatArray();
    float[] wd = w.value.toFloatArray();
    float[] bd = b != null ? b.value.toFloatArray() : null;

    // im2col: [N*outH*outW, C*kH*kW], f32 HPC→double HPC→SISD fallback
    float[] col = new float[mM * Kcol];
    int kH_kW = kH * kW;
    // Try f32 batch im2col first (native f32 path, no double roundtrip)
    if (HpcIm2col.tryBatchIm2colF32(xd, N, C, H, W_in, kH, kW, stride, padding, dilation, col)) {
        // f32 HPC succeeded
    } else {
        // Try double HPC path
        double[] xdD = new double[xd.length]; for (int i = 0; i < xd.length; i++) xdD[i] = xd[i];
        double[] colD = new double[col.length];
        if (HpcIm2col.tryBatchIm2col(xdD, N, C, H, W_in, kH, kW, stride, padding, dilation, colD)) {
            for (int i = 0; i < col.length; i++) col[i] = (float) colD[i];
            // HPC succeeded
        } else {
            // SISD fallback
            int H_W = H * W_in;
            for (int n = 0; n < N; n++) {
                for (int oh = 0; oh < outH; oh++) {
                    for (int ow = 0; ow < outW; ow++) {
                        int colRow = n * outHW + oh * outW + ow;
                        int colBase = colRow * Kcol;
                        for (int c = 0; c < C; c++) {
                            int cOff = c * kH_kW;
                            for (int kh = 0; kh < kH; kh++) {
                                int ih = oh * stride + kh * dilation - padding;
                                int khOff = kh * kW;
                                for (int kw = 0; kw < kW; kw++) {
                                    int iw = ow * stride + kw * dilation - padding;
                                    if (ih >= 0 && ih < H && iw >= 0 && iw < W_in) {
                                        col[colBase + cOff + khOff + kw] = xd[n * C * H_W + c * H_W + ih * W_in + iw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // gemm: col @ w^T → [N*outH*outW, outC]
    // w is [outC, C*kH*kW], we need w^T = [C*kH*kW, outC]
    float[] wT = FloatFlatGemm.flatTranspose(wd, outC, Kcol);
    float[] outCol = FloatFlatGemm.flatMmul(col, mM, Kcol, wT, outC);

    // Add bias per-row in place via the acceleration chain (§7a, BUG-5): outCol is
    // [mM, outC] row-major; broadcast-add the outC-length bias to each row without
    // allocating a full mM×outC tiled buffer or a second full-length ADD pass.
    if (bd != null) {
        for (int i = 0; i < mM; i++) {
            int off = i * outC;
            for (int j = 0; j < outC; j++) {
                outCol[off + j] += bd[j];
            }
        }
    }

    int[] outShape = {N, outC, outH, outW};
    // Reshape output: [N*outH*outW, outC] → [N, outC, outH, outW]
    float[] y = new float[(int) ((long) N * outC * outHW)];
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < outH; oh++) {
            for (int ow = 0; ow < outW; ow++) {
                int colRow = n * outHW + oh * outW + ow;
                int outBase = n * outC * outHW + oh * outW + ow;
                for (int oc = 0; oc < outC; oc++) {
                    y[outBase + oc * outHW] = outCol[colRow * outC + oc];
                }
            }
        }
    }

    // Build input list — always include all operands for GPU/HPC graph serialization.
    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    inputs.add(w);
    if (b != null) inputs.add(b);

    // Capture for backward
    float[] savedCol = col;
    float[] savedWd = wd;
    int fN = N, fC = C, fH = H, fW = W_in, fOutC = outC, fOutH = outH, fOutW = outW;
    int fKH = kH, fKW = kW, fStride = stride, fPad = padding, fDil = dilation;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpW = self.inputs.get(1);
        RereDiffTensor inpB = (b != null && b.requiresGrad()) ? self.inputs.get(2) : null;

        // Reshape grad from [N, outC, outH, outW] → [N*outH*outW, outC]
        int fOutHW = fOutH * fOutW;
        int fM = fN * fOutHW;
        float[] dOutCol = new float[fM * fOutC];
        for (int n2 = 0; n2 < fN; n2++) {
            for (int oh = 0; oh < fOutH; oh++) {
                for (int ow = 0; ow < fOutW; ow++) {
                    int colRow = n2 * fOutHW + oh * fOutW + ow;
                    int gradBase = n2 * fOutC * fOutHW + oh * fOutW + ow;
                    for (int oc = 0; oc < fOutC; oc++) {
                        dOutCol[colRow * fOutC + oc] = self.grad[gradBase + oc * fOutHW];
                    }
                }
            }
        }

        // d_weight = dOutCol^T @ col → [outC, C*kH*kW]
        int fKcol = fC * fKH * fKW;
        float[] dOutT = FloatFlatGemm.flatTranspose(dOutCol, fM, fOutC);
        float[] dW = FloatFlatGemm.flatMmul(dOutT, fOutC, fM, savedCol, fKcol);
        inpW.accGrad(dW);

        // d_bias = sum over batch+spatial (column-wise sum of [fM, fOutC])
        // Reuses dOutT ([fOutC, fM]) computed above for d_weight; reduce over last dim via GPU→SISD chain
        if (inpB != null) {
            // TODO: GpuReduce.tryReduce has no F32 variant; keep double roundtrip until one is added
            double[] dOutTD = new double[dOutT.length]; for (int ii = 0; ii < dOutT.length; ii++) dOutTD[ii] = dOutT[ii];
            double[] dBd = GpuReduce.tryReduce(GpuReduce.SUM, dOutTD, fOutC, fM);
            float[] dB;
            if (dBd != null) {
                dB = new float[fOutC]; for (int ii = 0; ii < fOutC; ii++) dB[ii] = (float) dBd[ii];
            } else {
                dB = new float[fOutC];
                FloatVectorComputer bwVc2 = COMPUTER;
                for (int oc = 0; oc < fOutC; oc++) {
                    dB[oc] = bwVc2.reduceOperate(
                        java.util.Arrays.copyOfRange(dOutT, oc * fM, (oc + 1) * fM),
                        ReduceOperation.SUM);
                }
            }
            inpB.accGrad(dB);
        }

        // d_input: dOutCol @ w → [N*outH*outW, C*kH*kW] → col2im, HPC→SISD fallback
        float[] dCol = FloatFlatGemm.flatMmul(dOutCol, fM, fOutC, savedWd, fKcol);
        int dXsize = fN * fC * fH * fW;
        float[] dX = FloatAutodiffBufferPool.acquire(dXsize);
        // TODO: HpcIm2col.tryBatchCol2im has no F32 variant; keep double roundtrip until one is added
        // Convert to double[] for HPC call
        double[] dColD = new double[dCol.length]; for (int ii = 0; ii < dCol.length; ii++) dColD[ii] = dCol[ii];
        double[] dXD = new double[dX.length];
        if (HpcIm2col.tryBatchCol2im(dColD, fN, fC, fH, fW, fKH, fKW, fStride, fPad, fDil, dXD)) {
            for (int ii = 0; ii < dX.length; ii++) dX[ii] = (float) dXD[ii];
            // HPC succeeded
        } else {
            // SISD fallback
            int fHW = fH * fW;
            for (int n2 = 0; n2 < fN; n2++) {
                for (int oh = 0; oh < fOutH; oh++) {
                    for (int ow = 0; ow < fOutW; ow++) {
                        int colRow = n2 * fOutHW + oh * fOutW + ow;
                        int colBase = colRow * fKcol;
                        for (int c = 0; c < fC; c++) {
                            int cOff = c * fKH * fKW;
                            for (int kh = 0; kh < fKH; kh++) {
                                int ih = oh * fStride + kh * fDil - fPad;
                                int khOff = kh * fKW;
                                for (int kw = 0; kw < fKW; kw++) {
                                    int iw = ow * fStride + kw * fDil - fPad;
                                    if (ih >= 0 && ih < fH && iw >= 0 && iw < fW) {
                                        int idx = n2 * fC * fHW + c * fHW + ih * fW + iw;
                                        dX[idx] += dCol[colBase + cOff + khOff + kw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        inpX.accGradFromPooled(dX, dXsize);
    };

    RereDiffTensor result = new RereDiffTensor(y, outShape, inputs, bw, "conv2d");
    // 6D exportShape provides actual H/W to HPC/GPU backends, avoiding stride-divisibility bugs
    result.exportShape = new int[]{N, C, H, W_in, outH, outW};
    // scalarParam / scalarParam2 layout → ScalarParamEncoding.Conv2d
    result.scalarParam = ScalarParamEncoding.Conv2d.packScalarParam(fDil, fKH, fKW, (int)fStride);
    result.scalarParam2 = ScalarParamEncoding.Conv2d.packScalarParam2(fPad, fOutC);
    return result;
}

/**
 * Stable softmax over the last dimension of a flat 2-D matrix.
 * Uses GPU→SIMD→SISD acceleration chain for row-reduce (max/sum),
 * element-wise exp, and per-row scalar arithmetic.
 *
 * @param scores  flat row-major array [rows, cols], NOT modified in-place
 * @param rows    number of rows
 * @param cols    number of columns (softmax dim)
 * @return a new array containing row-wise softmax probabilities
 */
private static float[] softmaxRowsStable(float[] scores, int rows, int cols) {
    int total = rows * cols;
    FloatVectorComputer vc = COMPUTER;
    float[] result = new float[total];

    // Step 1: Row-wise max via GPU reduce → SISD fallback
    // TODO: GpuReduce.tryReduce has no F32 variant; keep double roundtrip until one is added
    double[] scoresD = new double[scores.length]; for (int i = 0; i < scores.length; i++) scoresD[i] = scores[i];
    double[] rowMaxD = GpuReduce.tryReduce(GpuReduce.MAX, scoresD, rows, cols);
    float[] rowMax = null;
    if (rowMaxD != null) {
        rowMax = new float[rows]; for (int i = 0; i < rows; i++) rowMax[i] = (float) rowMaxD[i];
    }
    if (rowMax == null) {
        rowMax = new float[rows];
        for (int r = 0; r < rows; r++) {
            float[] rowSlice = java.util.Arrays.copyOfRange(scores, r * cols, r * cols + cols);
            rowMax[r] = vc.reduceOperate(rowSlice, ReduceOperation.MAX);
        }
    }

    // Step 2: Subtract row max (per-row scalar add) → collect into shifted for batch exp
    float[] shifted = new float[total];
    for (int r = 0; r < rows; r++) {
        int rowOff = r * cols;
        float[] rowSlice = java.util.Arrays.copyOfRange(scores, rowOff, rowOff + cols);
        float[] shiftRow = vc.binaryOperate(rowSlice, -rowMax[r], BinaryOperation.ADD);
        System.arraycopy(shiftRow, 0, shifted, rowOff, cols);
    }

    // Step 3: Batch exp via GPU f32 → SIMD/SISD fallback
    float[] exped = GpuActivation.tryFloatExp(shifted);
    if (exped == null) {
        exped = vc.universalOperate(shifted, UniversalOperation.EXP, 0);
    }

    // Step 4: Row-wise sum via GPU reduce → SISD fallback
    // TODO: GpuReduce.tryReduce has no F32 variant; keep double roundtrip until one is added
    double[] expedD2 = new double[exped.length]; for (int i = 0; i < exped.length; i++) expedD2[i] = exped[i];
    double[] rowSumD = GpuReduce.tryReduce(GpuReduce.SUM, expedD2, rows, cols);
    float[] rowSum = null;
    if (rowSumD != null) {
        rowSum = new float[rows]; for (int i = 0; i < rows; i++) rowSum[i] = (float) rowSumD[i];
    }
    if (rowSum == null) {
        rowSum = new float[rows];
        for (int r = 0; r < rows; r++) {
            float[] rowSlice = java.util.Arrays.copyOfRange(exped, r * cols, r * cols + cols);
            rowSum[r] = vc.reduceOperate(rowSlice, ReduceOperation.SUM);
        }
    }

    // Step 5: Normalize (per-row scalar multiply) into result
    for (int r = 0; r < rows; r++) {
        int rowOff = r * cols;
        float[] rowSlice = java.util.Arrays.copyOfRange(exped, rowOff, rowOff + cols);
        float[] normRow = vc.binaryOperate(rowSlice, 1.0f / rowSum[r], BinaryOperation.MULTIPLY);
        System.arraycopy(normRow, 0, result, rowOff, cols);
    }
    return result;
}

public static IDiffTensor scaledDotProductAttention(RereDiffTensor tensor, IDiffTensor key, IDiffTensor vTensor,
                                              IDiffTensor mask, double dropout) {
    RereDiffTensor k = (RereDiffTensor) key;
    RereDiffTensor v = (RereDiffTensor) vTensor;
    RereDiffTensor m = (RereDiffTensor) mask;
    int[] qShape = tensor.shape();
    int[] kShape = k.shape();
    int[] vShape = v.shape();
    if (qShape.length != 3 || kShape.length != 3 || vShape.length != 3) {
        throw new IllegalArgumentException(
            "scaledDotProductAttention: inputs must be 3-D [batch,seq,dim]");
    }
    int batch = qShape[0], seqQ = qShape[1], dk = qShape[2];
    int seqK = kShape[1], dk2 = kShape[2];
    int seqV = vShape[1], dv = vShape[2];
    if (batch != kShape[0] || batch != vShape[0]) {
        throw new IllegalArgumentException("scaledDotProductAttention: batch mismatch");
    }
    if (dk != dk2) {
        throw new IllegalArgumentException("scaledDotProductAttention: Q.d_k=" + dk + " != K.d_k=" + dk2);
    }
    if (seqK != seqV) {
        throw new IllegalArgumentException("scaledDotProductAttention: K.seq=" + seqK + " != V.seq=" + seqV);
    }

    float[] qd = tensor.value.toFloatArray();
    float[] kd = k.value.toFloatArray();
    float[] vd = v.value.toFloatArray();
    float[] md = m != null ? m.value.toFloatArray() : null;

    float scale = (float) (1.0 / Math.sqrt(dk));

    int qStride = seqQ * dk;
    int kStride = seqK * dk;
    int vStride = seqK * dv;
    int scoresStride = seqQ * seqK;
    float[] attnWeights = new float[batch * scoresStride];

    FloatVectorComputer vc = COMPUTER;
    for (int b = 0; b < batch; b++) {
        // scores = Q @ K^T / sqrt(dk)
        float[] qSlice = java.util.Arrays.copyOfRange(qd, b * qStride, b * qStride + qStride);
        float[] kSlice = java.util.Arrays.copyOfRange(kd, b * kStride, b * kStride + kStride);
        float[] kT = FloatFlatGemm.flatTranspose(kSlice, seqK, dk);
        // GEMM + scale via acceleration chain
        float[] rawScores = FloatFlatGemm.flatMmul(qSlice, seqQ, dk, kT, seqK);
        float[] scaledScores = vc.binaryOperate(rawScores, scale, BinaryOperation.MULTIPLY);

        // Add mask per-batch via acceleration chain (handles broadcast internally)
        if (md != null) {
            if (md.length == scoresStride) {
                scaledScores = vc.binaryOperate(scaledScores, md, BinaryOperation.ADD);
            } else {
                // Tile mask to scores shape using data-movement primitives, then accelerate the add
                float[] maskTiled = new float[scoresStride];
                if (md.length == 1) {
                    Arrays.fill(maskTiled, md[0]);
                } else {
                    int fullReps = scoresStride / md.length;
                    for (int r = 0; r < fullReps; r++) {
                        System.arraycopy(md, 0, maskTiled, r * md.length, md.length);
                    }
                    int rem = scoresStride % md.length;
                    if (rem > 0) {
                        System.arraycopy(md, 0, maskTiled, fullReps * md.length, rem);
                    }
                }
                scaledScores = vc.binaryOperate(scaledScores, maskTiled, BinaryOperation.ADD);
            }
        }

        // Stable softmax via acceleration-eligible helper
        float[] attnB = softmaxRowsStable(scaledScores, seqQ, seqK);
        System.arraycopy(attnB, 0, attnWeights, b * scoresStride, scoresStride);
    }

    // Dropout with per-element mask (stored for backward)
    float[] attnOut = attnWeights;
    float dropoutScale = 1.0f;
    float[] dropoutMask = null;
    if (dropout > 0 && dropout < 1) {
        dropoutScale = (float) (1.0 / (1.0 - dropout));
        int totalScores = batch * scoresStride;
        dropoutMask = new float[totalScores];
        // SISD: dropout mask generation — Random.nextDouble() has no accelerated alternative (§7a exception)
        java.util.Random rng = new java.util.Random(RereDiffVector.DROPOUT_SEED_COUNTER.incrementAndGet());
        for (int i = 0; i < totalScores; i++) {
            dropoutMask[i] = (rng.nextDouble() > dropout) ? dropoutScale : 0.0f;
        }
        attnOut = vc.binaryOperate(attnWeights, dropoutMask, BinaryOperation.MULTIPLY);
    }

    // output = attn @ V → [batch, seqQ, dv]
    int outStride = seqQ * dv;
    float[] y = new float[batch * outStride];
    for (int b = 0; b < batch; b++) {
        float[] outB = FloatFlatGemm.flatMmul(
            attnOut, b * scoresStride, seqQ, seqK, vd, b * vStride, dv);
        System.arraycopy(outB, 0, y, b * outStride, outStride);
    }

    // Build inputs — fused backward handles all three
    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    inputs.add(k);
    inputs.add(v);

    // Capture for backward
    FloatVectorComputer fvc = vc;
    float[] savedAttn = attnWeights;
    float[] savedAttnOut = attnOut;
    float[] savedQd = qd;
    float[] savedKd = kd;
    float[] savedVd = vd;
    float fScale = scale;
    float[] fDropoutMask = dropoutMask;
    int fBatch = batch, fSeqQ = seqQ, fSeqK = seqK, fDk = dk, fDv = dv;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpQ = self.inputs.get(0);
        RereDiffTensor inpK = self.inputs.get(1);
        RereDiffTensor inpV = self.inputs.get(2);

        int fSoStride = fSeqQ * fSeqK;
        int fQStride = fSeqQ * fDk;
        int fKStride = fSeqK * fDk;
        int fVStride = fSeqK * fDv;
        int fOutStride = fSeqQ * fDv;

        int dQsize = fBatch * fQStride;
        int dKsize = fBatch * fKStride;
        int dVsize = fBatch * fVStride;
        float[] dQ = FloatAutodiffBufferPool.acquire(dQsize);
        float[] dK = FloatAutodiffBufferPool.acquire(dKsize);
        float[] dV = FloatAutodiffBufferPool.acquire(dVsize);

        for (int b = 0; b < fBatch; b++) {
            int gOff = b * fOutStride;
            int attnOff = b * fSoStride;

            // Extract slices
            float[] attnSlice = java.util.Arrays.copyOfRange(savedAttn, attnOff, attnOff + fSoStride);
            float[] attnOutSlice = fDropoutMask != null
                ? java.util.Arrays.copyOfRange(savedAttnOut, attnOff, attnOff + fSoStride)
                : attnSlice;
            float[] vSlice = java.util.Arrays.copyOfRange(savedVd, b * fVStride, b * fVStride + fVStride);
            float[] kSlice = java.util.Arrays.copyOfRange(savedKd, b * fKStride, b * fKStride + fKStride);
            float[] qSlice = java.util.Arrays.copyOfRange(savedQd, b * fQStride, b * fQStride + fQStride);
            float[] gSlice = java.util.Arrays.copyOfRange(self.grad, gOff, gOff + fOutStride);

            // dV = attn_dropped^T @ d_output → [seqK, dv] (uses post-dropout attention when dropout>0)
            float[] attnOutT = FloatFlatGemm.flatTranspose(attnOutSlice, fSeqQ, fSeqK);
            float[] dVB = FloatFlatGemm.flatMmul(attnOutT, fSeqK, fSeqQ, gSlice, fDv);
            System.arraycopy(dVB, 0, dV, b * fVStride, fVStride);

            // d_attn = d_output @ V^T → [seqQ, seqK]
            float[] vT = FloatFlatGemm.flatTranspose(vSlice, fSeqK, fDv);
            float[] dAttnB = FloatFlatGemm.flatMmul(gSlice, fSeqQ, fDv, vT, fSeqK);

            // Dropout backward: apply per-element mask (not uniform scale)
            if (fDropoutMask != null) {
                float[] maskSlice = java.util.Arrays.copyOfRange(fDropoutMask, attnOff, attnOff + fSoStride);
                dAttnB = fvc.binaryOperate(dAttnB, maskSlice, BinaryOperation.MULTIPLY);
            }

            // Softmax backward: ds_i = p_i * (dp_i - sum_j(p_j * dp_j)) * scale.
            // The per-row dot is an accelerated reduce over each contiguous row slice
            // (structural row loop — exempt; inner reduce routed through the chain).
            // The per-element output (dAttn - dot) .* p .* scale is a contiguous
            // broadcast subtract + multiply, routed through the acceleration chain (§7a)
            // instead of a hand-written per-element loop.
            int fSoLen = fSeqQ * fSeqK;
            float[] pdot = fvc.binaryOperate(attnSlice, dAttnB, BinaryOperation.MULTIPLY);
            float[] dotBroadcast = new float[fSoLen];
            for (int q = 0; q < fSeqQ; q++) {
                int rowOff = q * fSeqK;
                float dot = fvc.reduceOperate(
                    java.util.Arrays.copyOfRange(pdot, rowOff, rowOff + fSeqK), ReduceOperation.SUM);
                java.util.Arrays.fill(dotBroadcast, rowOff, rowOff + fSeqK, dot);
            }
            float[] dScoresB = fvc.binaryOperate(dAttnB, dotBroadcast, BinaryOperation.SUBTRACT);
            dScoresB = fvc.binaryOperate(dScoresB, attnSlice, BinaryOperation.MULTIPLY);
            dScoresB = fvc.binaryOperate(dScoresB, fScale, BinaryOperation.MULTIPLY);

            // dQ = dScores @ K → [seqQ, dk]
            float[] dQB = FloatFlatGemm.flatMmul(dScoresB, seqQ, fSeqK, kSlice, fDk);
            System.arraycopy(dQB, 0, dQ, b * fQStride, fQStride);

            // dK = dScores^T @ Q → [seqK, dk]
            float[] dScoresT = FloatFlatGemm.flatTranspose(dScoresB, fSeqQ, fSeqK);
            float[] dKB = FloatFlatGemm.flatMmul(dScoresT, fSeqK, fSeqQ, qSlice, fDk);
            System.arraycopy(dKB, 0, dK, b * fKStride, fKStride);
        }

        inpQ.accGradFromPooled(dQ, dQsize);
        inpK.accGradFromPooled(dK, dKsize);
        inpV.accGradFromPooled(dV, dVsize);
    };

    RereDiffTensor result = new RereDiffTensor(y, new int[]{batch, seqQ, dv}, inputs, bw,
        "scaledDotProductAttention");
    result.scalarParam = dropout;
    return result;
}

}
