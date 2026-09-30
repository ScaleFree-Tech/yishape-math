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
import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorTransform {
    private DiffTensorTransform() { /* utility class */ }

// ==================== Phase 2: flip, roll, repeatInterleave ====================

public static IDiffTensor flip(RereDiffTensor tensor, int... dims) {
    if (!tensor.requiresGrad) {
        // Inline flip for constant tensors (RereFloatTensor has no flip method)
        int[] s = tensor.shape();
        float[] xd = tensor.value.toFloatArray();
        float[] y = new float[xd.length];
        int[] fDims = new int[dims.length];
        for (int i = 0; i < dims.length; i++) fDims[i] = (dims[i] < 0 ? dims[i] + tensor.rank() : dims[i]);
        long n = tensor.value.totalSize();
        for (long flatIdx = 0; flatIdx < n; flatIdx++) {
            long dstIdx = 0;
            long srcIdx2 = flatIdx;
            long stride = 1;
            for (int d = tensor.rank() - 1; d >= 0; d--) {
                long coord = srcIdx2 % s[d];
                srcIdx2 /= s[d];
                boolean match = false;
                for (int fd : fDims) { if (fd == d) { match = true; break; } }
                if (match) coord = s[d] - 1 - coord;
                dstIdx += coord * stride;
                stride *= s[d];
            }
            y[(int) dstIdx] = xd[(int) flatIdx];
        }
        return tensor.toNonDiff(new RereFloatTensor(y, s));
    }
    int[] s = tensor.shape();
    float[] xd = tensor.value.toFloatArray();
    float[] y = new float[xd.length];
    int[] flippedDims = new int[dims.length];
    for (int i = 0; i < dims.length; i++) flippedDims[i] = (dims[i] < 0 ? dims[i] + tensor.rank() : dims[i]);
    // Forward: copy data flipping along each dim
    long n = tensor.value.totalSize();
    for (long flatIdx = 0; flatIdx < n; flatIdx++) {
        long srcIdx = flatIdx;
        long dstIdx = 0;
        long stride = 1;
        for (int d = tensor.rank() - 1; d >= 0; d--) {
            long coord = srcIdx % s[d];
            srcIdx /= s[d];
            boolean flipDim = false;
            for (int fd : flippedDims) { if (fd == d) { flipDim = true; break; } }
            if (flipDim) coord = s[d] - 1 - coord;
            dstIdx += coord * stride;
            stride *= s[d];
        }
        y[(int) dstIdx] = xd[(int) flatIdx];
    }
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[g.length];
        // flip is self-inverse: apply same coordinate mapping to gradient
        for (long flatIdx = 0; flatIdx < n; flatIdx++) {
            long dstIdx2 = 0;
            long srcIdx2 = flatIdx;
            long stride2 = 1;
            for (int d = tensor.rank() - 1; d >= 0; d--) {
                long coord = srcIdx2 % s[d];
                srcIdx2 /= s[d];
                boolean flipDim2 = false;
                for (int fd : flippedDims) { if (fd == d) { flipDim2 = true; break; } }
                if (flipDim2) coord = s[d] - 1 - coord;
                dstIdx2 += coord * stride2;
                stride2 *= s[d];
            }
            dx[(int) flatIdx] = g[(int) dstIdx2];
        }
        inp.accGrad(dx);
    };
    return new RereDiffTensor(y, s, List.of(tensor), bw, "flip");
}

public static IDiffTensor roll(RereDiffTensor tensor, int[] shifts, int[] dims) {
    if (!tensor.requiresGrad) {
        // Use split+cat for constant tensors
        IDiffTensor result = tensor;
        for (int i = 0; i < shifts.length; i++) {
            int d = (dims[i] < 0 ? dims[i] + tensor.rank() : dims[i]);
            int dimSize = tensor.dim(d);
            int shift = ((shifts[i] % dimSize) + dimSize) % dimSize;
            if (shift == 0) continue;
            IDiffTensor[] parts = { result.narrow(d, dimSize - shift, shift),
                                    result.narrow(d, 0, dimSize - shift) };
            result = parts[0].cat(d, parts[1]);
        }
        return result;
    }
    // For differentiable tensors, also use composition (each sub-op is differentiable)
    IDiffTensor result = tensor;
    for (int i = 0; i < shifts.length; i++) {
        int d = (dims[i] < 0 ? dims[i] + tensor.rank() : dims[i]);
        int dimSize = tensor.dim(d);
        int shift = ((shifts[i] % dimSize) + dimSize) % dimSize;
        if (shift == 0) continue;
        IDiffTensor[] parts = { result.narrow(d, dimSize - shift, shift),
                                result.narrow(d, 0, dimSize - shift) };
        result = parts[0].cat(d, parts[1]);
    }
    return result;
}

public static IDiffTensor repeatInterleave(RereDiffTensor tensor, int repeats, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    int dimSize = tensor.dim(d);
    // Build index array: [0,0,...,0, 1,1,...,1, ...] each repeated `repeats` times
    float[] idxData = new float[dimSize * repeats];
    for (int i = 0; i < dimSize; i++) {
        for (int r = 0; r < repeats; r++) {
            idxData[i * repeats + r] = i;
        }
    }
    IDiffTensor indices = new RereDiffTensor(idxData, new int[]{dimSize * repeats});
    indices.setRequiresGrad(false);
    IDiffTensor result = tensor.indexSelect(d, indices);
    if (result instanceof RereDiffTensor rt && tensor.requiresGrad) {
        rt.setOpTag("repeatInterleave");
    }
    return result;
}

// ==================== Phase 2: groupNorm ====================

public static IDiffTensor groupNorm(RereDiffTensor tensor, int numGroups, IDiffTensor gamma, IDiffTensor beta, double eps) {
    RereDiffTensor gr = (RereDiffTensor) gamma;
    long totalSize = tensor.value.totalSize();
    int[] s = tensor.shape();
    int rank = tensor.rank();
    if (rank < 2) throw new IllegalArgumentException("groupNorm requires rank >= 2, got " + rank);
    int C = s[rank - 2]; // channels — second to last dim for [N,C,H,W] or [N,C,L]
    if (C % numGroups != 0) throw new IllegalArgumentException("Channels (" + C + ") must be divisible by numGroups (" + numGroups + ")");
    int groupCh = C / numGroups; // channels per group
    // Compute outer dims product (batch or batch*spatial prefix) and spatial dims product
    int outer = 1;
    for (int i = 0; i < rank - 2; i++) outer *= s[i];
    // spatialPerSample = product of all dims after C; use division for arbitrary-rank correctness
    int spatialPerSample = (int) tensor.value.totalSize() / (outer * C);
    int N = outer;

    float[] xd = tensor.value.toFloatArray();
    float[] gd = gr.value.toFloatArray();
    float[] bd = (beta != null) ? beta.toFloatArray() : null;
    float[] y = new float[(int) totalSize];

    // Saved for backward
    float[] means = new float[N * numGroups];
    float[] sigmas = new float[N * numGroups];
    float[] xHat = new float[(int) totalSize];

    // Forward: normalize within each group
    int groupSize = groupCh * spatialPerSample;
    // Try HPC f32 forward (no double conversion needed)
    boolean hpcFwdOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryGroupNormForwardF32(
            xd, gd, bd, outer, C, spatialPerSample, numGroups, (float) eps, y);

    // Always compute SISD to populate means/sigmas/xHat (needed for CPU backward fallback).
    // When HPC forward succeeded, skip writing to y (HPC output is already in y).
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < numGroups; g++) {
            int groupIdx = n * numGroups + g;
            float mean = 0f;
            int count = 0;
            for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                for (int sp = 0; sp < spatialPerSample; sp++) {
                    int idx = n * C * spatialPerSample + c * spatialPerSample + sp;
                    mean += xd[idx];
                    count++;
                }
            }
            mean /= count;
            means[groupIdx] = mean;
            float var = 0f;
            for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                for (int sp = 0; sp < spatialPerSample; sp++) {
                    int idx = n * C * spatialPerSample + c * spatialPerSample + sp;
                    float d = xd[idx] - mean;
                    var += d * d;
                }
            }
            var /= count;
            float sigma = (float) Math.sqrt(var + eps);
            sigmas[groupIdx] = sigma;
            float invSigma = 1.0f / sigma;
            for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                for (int sp = 0; sp < spatialPerSample; sp++) {
                    int idx = n * C * spatialPerSample + c * spatialPerSample + sp;
                    float xh = (xd[idx] - mean) * invSigma;
                    xHat[idx] = xh;
                    if (!hpcFwdOk) {
                        y[idx] = xh * gd[c] + (bd != null ? bd[c] : 0.0f);
                    }
                }
            }
        }
    }

    // Try GPU backward first
    final int fGroupCh = groupCh;
    final int fHW = spatialPerSample;
    final int fN = N;
    final int fC = C;
    final int fNumGroups = numGroups;
    final double fEps = eps;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpG = self.inputs.get(1);
        RereDiffTensor inpB = (beta != null) ? self.inputs.get(2) : null;
        float[] g = self.grad;
        long m = inpX.value.totalSize();

        // Try GPU accelerated backward. Double conversion required: no f32 GPU/HPC backward API exists yet.
        double[][] gpuResult = GpuGroupNorm.tryGroupNormBackward(
            toDouble(xd), toDouble(gd), toDouble(g), fNumGroups, fGroupCh, fHW, fEps);
        if (gpuResult != null) {
            inpX.accGrad(toFloat(gpuResult[0]));
            inpG.accGrad(toFloat(gpuResult[1]));
            if (inpB != null) inpB.accGrad(toFloat(gpuResult[2]));
            return;
        }

        // Try f32 HPC backward first (zero conversion overhead)
        float[] dxHpcF = new float[(int) m];
        float[] dGammaHpcF = new float[fC];
        float[] dBetaHpcF = new float[fC];
        if (com.yishape.lab.math.compute.hpc.HpcNorm.tryGroupNormBackwardF32(
                xd, gd, g, fC, fNumGroups, fHW, 1, (float) fEps, dxHpcF, dGammaHpcF, dBetaHpcF)) {
            inpX.accGrad(dxHpcF);
            inpG.accGrad(dGammaHpcF);
            if (inpB != null) inpB.accGrad(bd != null ? dBetaHpcF : new float[fC]);
            return;
        }

        // Fall back to double[] HPC
        double[] dxHpcD = new double[(int) m];
        double[] dGammaHpcD = new double[fC];
        double[] dBetaHpcD = new double[fC];
        if (com.yishape.lab.math.compute.hpc.HpcGroupNorm.tryBackward(
                toDouble(xd), toDouble(gd), toDouble(g), fC, fNumGroups, fHW, 1, fEps, dxHpcD, dGammaHpcD, dBetaHpcD)) {
            inpX.accGrad(toFloat(dxHpcD));
            inpG.accGrad(toFloat(dGammaHpcD));
            if (inpB != null) inpB.accGrad(bd != null ? toFloat(dBetaHpcD) : new float[fC]);
            return;
        }

        // CPU fallback
        float[] dx = FloatAutodiffBufferPool.acquire((int) m);
        float[] dGamma = new float[fC];
        float[] dBeta = (bd != null) ? new float[fC] : null;
        int grpSize = fGroupCh * fHW;

        for (int n = 0; n < fN; n++) {
            for (int gIdx = 0; gIdx < fNumGroups; gIdx++) {
                int groupIdx = n * fNumGroups + gIdx;
                float sigma = sigmas[groupIdx];
                float invSigma = 1.0f / sigma;
                float invSigma2 = invSigma * invSigma;

                // Compute sumG and sumGXH for this group
                float sumG = 0f, sumGXH = 0f;
                for (int c = gIdx * fGroupCh; c < (gIdx + 1) * fGroupCh; c++) {
                    for (int sp = 0; sp < fHW; sp++) {
                        int idx = n * fC * fHW + c * fHW + sp;
                        float gScaled = g[idx] * gd[c];
                        sumG += gScaled;
                        sumGXH += gScaled * xHat[idx];
                    }
                }
                float invGS = 1.0f / groupSize;

                for (int c = gIdx * fGroupCh; c < (gIdx + 1) * fGroupCh; c++) {
                    for (int sp = 0; sp < fHW; sp++) {
                        int idx = n * fC * fHW + c * fHW + sp;
                        float gScaled = g[idx] * gd[c];
                        // Standard GroupNorm backward
                        dx[idx] = (gScaled - sumG * invGS - xHat[idx] * sumGXH * invGS) * invSigma;
                        dGamma[c] += g[idx] * xHat[idx];
                        if (dBeta != null) dBeta[c] += g[idx];
                    }
                }
            }
        }
        inpX.accGradFromPooled(dx, (int) m);
        inpG.accGrad(dGamma);
        if (inpB != null && dBeta != null) inpB.accGrad(dBeta);
    };

    List<RereDiffTensor> inputs = (beta != null)
        ? List.of(tensor, gr, (RereDiffTensor) beta)
        : List.of(tensor, gr);
    RereDiffTensor result = new RereDiffTensor(y, s, inputs, bw, "groupNorm");
    result.scalarParam = eps;
    result.scalarParam2 = numGroups;
    return result;
}

    private static double[] toDouble(float[] f) {
        if (f == null) return null;
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return d;
    }

    private static float[] toFloat(double[] d) {
        if (d == null) return null;
        float[] f = new float[d.length];
        for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
        return f;
    }

}
