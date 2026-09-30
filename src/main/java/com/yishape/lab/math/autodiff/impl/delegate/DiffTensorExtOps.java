package com.yishape.lab.math.autodiff.impl.delegate;

import com.yishape.lab.math.autodiff.impl.DiffTensorUtil;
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
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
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
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorExtOps {
    private DiffTensorExtOps() { /* utility class */ }

// ==================== Phase 5: instanceNorm ====================

public static IDiffTensor instanceNorm(RereDiffTensor tensor, IDiffTensor gamma, IDiffTensor beta, double eps) {
    RereDiffTensor gr = (RereDiffTensor) gamma;
    int[] s = tensor.shape();
    int rank = tensor.rank();
    if (rank < 2) throw new IllegalArgumentException("instanceNorm requires rank >= 2, got " + rank);
    // instanceNorm currently supports rank-4 [N, C, H, W].
    // rank-3 [N, C, L] and rank-5+ [N, C, D, H, W] need generalized spatial computation.
    if (rank != 4) {
        throw new IllegalArgumentException(
            "instanceNorm requires rank=4 [N,C,H,W], got rank=" + rank
            + ", shape=" + java.util.Arrays.toString(s));
    }
    int N = s[0], C = s[1], H = s[2], W = s[3];
    int spatial = H * W;

    float[] xd = tensor.value.toFloatArray();
    float[] gd = gr.value.toFloatArray();
    float[] bd = (beta != null) ? beta.toFloatArray() : null;
    float[] y = new float[xd.length];
    float[] means = new float[N * C];
    float[] sigmas = new float[N * C];

    // Try HPC accelerated path (f32 native, no double roundtrip)
    boolean hpcOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryInstanceNormForwardF32(
            xd, gd, bd, N, C, spatial, (float) eps, y);

    // Always compute per-instance stats for the backward pass — the HPC forward writes
    // only y, leaving means/sigmas zero; the SISD backward would then divide by sigma=0
    // (Inf/NaN gradients) whenever the native backward is unavailable.
    // §7a: reductions go through FloatVectorComputer (no hand-written accumulation loops).
    FloatVectorComputer statsVc = new FloatVectorComputer();
    float[] instSlice = new float[spatial];
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            int instIdx = n * C + c;
            System.arraycopy(xd, instIdx * spatial, instSlice, 0, spatial);
            float mean = statsVc.reduceOperate(instSlice, ReduceOperation.SUM) / spatial;
            means[instIdx] = mean;
            float[] centered = statsVc.binaryOperate(instSlice, mean, BinaryOperation.SUBTRACT);
            float[] sq = statsVc.binaryOperate(centered, centered, BinaryOperation.MULTIPLY);
            float var = statsVc.reduceOperate(sq, ReduceOperation.SUM) / spatial;
            sigmas[instIdx] = (float) Math.sqrt(var + eps);
        }
    }

    if (!hpcOk) {
        // SISD fallback forward using the stats above
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                int instIdx = n * C + c;
                float inv = 1.0f / sigmas[instIdx];
                for (int sp = 0; sp < spatial; sp++) {
                    int idx = (n * C + c) * spatial + sp;
                    y[idx] = (xd[idx] - means[instIdx]) * inv * gd[c] + (bd != null ? bd[c] : 0f);
                }
            }
        }
    }

    final int fN = N, fC = C, fSpatial = spatial;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpG = self.inputs.get(1);
        RereDiffTensor inpB = (beta != null) ? self.inputs.get(2) : null;
        float[] g = self.grad;
        float[] dx = new float[(int) inpX.value.totalSize()];
        float[] dGamma = new float[fC];
        float[] dBeta = (bd != null) ? new float[fC] : null;
        // Clone captured arrays inside backward closure to prevent stale reads
        // on backward re-entry (HPC fail → SISD retry or multi-thread graph exec)
        float[] lMeans = means.clone();
        float[] lSigmas = sigmas.clone();
        float[] lXd = xd.clone();
        float[] lGd = gd.clone();

        // Try f32 HPC backward first (zero conversion overhead)
        boolean hpcBwdOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryInstanceNormBackwardF32(
                lXd, lGd, g, fN, fC, fSpatial, (float) eps, dx, dGamma, dBeta != null ? dBeta : new float[fC]);
        if (!hpcBwdOk) {
            // Fall back to double[] HPC, then SISD
            double[] lXdD = new double[lXd.length]; for (int i = 0; i < lXd.length; i++) lXdD[i] = lXd[i];
            double[] lGdD = new double[lGd.length]; for (int i = 0; i < lGd.length; i++) lGdD[i] = lGd[i];
            double[] gD = new double[g.length]; for (int i = 0; i < g.length; i++) gD[i] = g[i];
            double[] dxD = new double[dx.length];
            double[] dGammaD = new double[dGamma.length];
            double[] dBetaD = (dBeta != null) ? new double[dBeta.length] : new double[fC];
            boolean hpcDblOk = com.yishape.lab.math.compute.hpc.HpcNorm.tryInstanceNormBackward(
                    lXdD, lGdD, gD, fN, fC, fSpatial, eps, dxD, dGammaD, dBetaD);
            if (hpcDblOk) {
                for (int i = 0; i < dx.length; i++) dx[i] = (float) dxD[i];
                for (int i = 0; i < dGamma.length; i++) dGamma[i] = (float) dGammaD[i];
                if (dBeta != null) for (int i = 0; i < dBeta.length; i++) dBeta[i] = (float) dBetaD[i];
                hpcBwdOk = true;
            }
        }
        if (!hpcBwdOk) {
            // SISD fallback - compute in float directly
            for (int n2 = 0; n2 < fN; n2++) {
                for (int c2 = 0; c2 < fC; c2++) {
                    int instIdx = n2 * fC + c2;
                    float sigma = lSigmas[instIdx];
                    float invSigma = 1.0f / sigma;
                    float sumG = 0f, sumGXH = 0f;
                    for (int sp2 = 0; sp2 < fSpatial; sp2++) {
                        int idx2 = (n2 * fC + c2) * fSpatial + sp2;
                        float gScaled = g[idx2] * lGd[c2];
                        sumG += gScaled;
                        sumGXH += gScaled * (lXd[idx2] - lMeans[instIdx]) / sigma;
                    }
                    for (int sp2 = 0; sp2 < fSpatial; sp2++) {
                        int idx2 = (n2 * fC + c2) * fSpatial + sp2;
                        dx[idx2] = (g[idx2] * lGd[c2] - sumG / fSpatial - (lXd[idx2] - lMeans[instIdx]) / sigma * sumGXH / fSpatial) * invSigma;
                        dGamma[c2] += g[idx2] * (lXd[idx2] - lMeans[instIdx]) / sigma;
                        if (dBeta != null) dBeta[c2] += g[idx2];
                    }
                }
            }
        }
        inpX.accGrad(dx);
        inpG.accGrad(dGamma);
        if (inpB != null && dBeta != null) inpB.accGrad(dBeta);
    };

    List<RereDiffTensor> inputs = (beta != null)
        ? List.of(tensor, gr, (RereDiffTensor) beta)
        : List.of(tensor, gr);
    RereDiffTensor result = new RereDiffTensor(y, s, inputs, bw, "instanceNorm");
    result.scalarParam = eps;
    return result;
}

// ==================== Phase 5: diagEmbed ====================

	public static IDiffTensor diagEmbed(RereDiffTensor tensor, int offset, int dim1, int dim2) {
	    // Input: [..., D] where D = s[rank-1] are the diagonal elements.
	    // Output: batch prefix with D inserted at dim1 and dim2 positions.
	    int[] s = tensor.shape();
	    int rank = s.length;
	    int D = s[rank - 1];
	    int batchRank = rank - 1;

	    int outRank = rank + 1;
	    int fDim1 = (dim1 < 0) ? dim1 + outRank : dim1;
	    int fDim2 = (dim2 < 0) ? dim2 + outRank : dim2;
	    if (fDim1 < 0 || fDim1 >= outRank || fDim2 < 0 || fDim2 >= outRank || fDim1 == fDim2) {
	        throw new IllegalArgumentException(
	            "diagEmbed: dim1=" + dim1 + " dim2=" + dim2 + " invalid for input rank " + rank);
	    }

	    int[] outShape = new int[outRank];
	    int[] prefixShape = new int[batchRank];
	    System.arraycopy(s, 0, prefixShape, 0, batchRank);
	    for (int i = 0, pi = 0; i < outRank; i++) {
	        outShape[i] = (i == fDim1 || i == fDim2) ? D : prefixShape[pi++];
	    }

	    long outer = tensor.value.totalSize() / D;
	    float[] xd = tensor.value.toFloatArray();
	    float[] y = new float[(int)(outer * D * D)];

	    for (int o = 0; o < outer; o++) {
	        int[] batchCoord = DiffTensorUtil.decomposeFlatIndex(o, prefixShape);
	        for (int k = 0; k < D; k++) {
	            int row = (offset >= 0) ? k : k - offset;
	            int col = (offset >= 0) ? k + offset : k;
	            if (row < 0 || row >= D || col < 0 || col >= D) continue;
	            y[DiffTensorUtil.buildDiagEmbedOutputIndex(batchCoord, row, col, fDim1, fDim2, outShape)] = xd[o * D + k];
	        }
	    }

	    if (!tensor.requiresGrad) return tensor.toNonDiff(new RereFloatTensor(y, outShape));

	    final int fD = D, fOffset = offset;
	    final int ffDim1 = fDim1, ffDim2 = fDim2;
	    final long fOuter = outer;
	    final int[] fPrefixShape = prefixShape.clone();
	    final int[] fOutShape = outShape.clone();

	    Consumer<RereDiffTensor> bw = self -> {
	        RereDiffTensor inp = self.inputs.get(0);
	        float[] g = self.gradData();
	        float[] dx = new float[(int)(fOuter * fD)];
	        for (int o = 0; o < fOuter; o++) {
	            int[] batchCoord = DiffTensorUtil.decomposeFlatIndex(o, fPrefixShape);
	            for (int k = 0; k < fD; k++) {
	                int row = (fOffset >= 0) ? k : k - fOffset;
	                int col = (fOffset >= 0) ? k + fOffset : k;
	                if (row < 0 || row >= fD || col < 0 || col >= fD) continue;
	                dx[o * fD + k] += g[DiffTensorUtil.buildDiagEmbedOutputIndex(batchCoord, row, col, ffDim1, ffDim2, fOutShape)];
	            }
	        }
	        inp.accGrad(dx);
	    };
	    return new RereDiffTensor(y, outShape, List.of(tensor), bw, "diagEmbed");
	}



// ==================== Phase 5: dropout2d ====================

public static IDiffTensor dropout2d(RereDiffTensor tensor, double p) {
    if (p <= 0) return tensor;
    if (!tensor.requiresGrad) return tensor;
    int[] s = tensor.shape();
    if (s.length < 3) throw new IllegalArgumentException("dropout2d requires rank >= 3, got " + s.length);
    int rankLocal = s.length;
    int nn = 1;
    for (int i = 0; i < rankLocal - 2; i++) nn *= s[i];
    final int N = nn;
    final int C = s[rankLocal - 2];

    float[] xd = tensor.value.toFloatArray();
    final int total = xd.length;
    float[] y = new float[total];
    // Create channel-wise mask: same for all spatial positions
    float scale = (float) (1.0 / (1.0 - p));
    float[] chMask = new float[N * C];
    java.util.Random rng = new java.util.Random();
    for (int i = 0; i < N * C; i++) {
        chMask[i] = (rng.nextDouble() >= p) ? scale : 0;
    }

    final int spatial = total / (N * C);
    for (int nc = 0; nc < N * C; nc++) {
        float m = chMask[nc];
        for (int sp = 0; sp < spatial; sp++) {
            y[nc * spatial + sp] = xd[nc * spatial + sp] * m;
        }
    }

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[total];
        for (int nc2 = 0; nc2 < N * C; nc2++) {
            float m = chMask[nc2];
            for (int sp2 = 0; sp2 < spatial; sp2++) {
                dx[nc2 * spatial + sp2] = g[nc2 * spatial + sp2] * m;
            }
        }
        inp.accGrad(dx);
    };
    RereDiffTensor out = new RereDiffTensor(y, s, List.of(tensor), bw, "dropout2d");
    out.dropoutMask = chMask; // expose mask for TangentDiffTensor JVP
    return out;
}

// ==================== Phase 5: depthwiseConv1d ====================

public static IDiffTensor depthwiseConv1d(RereDiffTensor tensor, IDiffTensor weight, int stride, int padding) {
    RereDiffTensor w = (RereDiffTensor) weight;
    int[] s = tensor.shape();
    if (s.length != 3) throw new IllegalArgumentException("depthwiseConv1d requires 3D input [N,C,L], got rank " + s.length);
    int N = s[0], C = s[1], L = s[2];
    int kSize = w.dim(w.rank() - 1);
    int effStride = (stride <= 0) ? 1 : stride;
    int outL = (L + 2 * padding - kSize) / effStride + 1;

    float[] xd = tensor.value.toFloatArray();
    float[] wd = w.value.toFloatArray();
    float[] y = new float[N * C * outL];

    // Try f32 HPC forward first (zero conversion overhead)
    boolean hpcFwdOk = com.yishape.lab.math.compute.hpc.HpcIm2col.tryDepthwiseConv1dForwardF32(
            xd, wd, null, L, C, kSize, y);
    if (!hpcFwdOk) {
        // Fall back to double[] HPC, then SISD
        double[] xdD = new double[xd.length]; for (int i = 0; i < xd.length; i++) xdD[i] = xd[i];
        double[] wdD = new double[wd.length]; for (int i = 0; i < wd.length; i++) wdD[i] = wd[i];
        double[] yd = new double[y.length];
        if (!com.yishape.lab.math.compute.hpc.HpcDepthwiseConv1d.tryForward(
                xdD, wdD, null, L, C, kSize, yd)) {
            for (int n = 0; n < N; n++) {
                for (int c = 0; c < C; c++) {
                    for (int ol = 0; ol < outL; ol++) {
                        float sum = 0f;
                        for (int k = 0; k < kSize; k++) {
                            int inIdx = ol * effStride + k - padding;
                            if (inIdx >= 0 && inIdx < L) {
                                sum += xd[(n * C + c) * L + inIdx] * wd[c * kSize + k];
                            }
                        }
                        y[(n * C + c) * outL + ol] = sum;
                    }
                }
            }
        } else {
            for (int i = 0; i < y.length; i++) y[i] = (float) yd[i];
        }
    }

    int[] outShape = new int[]{N, C, outL};
    final int fN = N, fC = C, fL = L, fOutL = outL, fK = kSize, fStride = effStride, fPad = padding;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpX = self.inputs.get(0);
        RereDiffTensor inpW = self.inputs.get(1);
        float[] g = self.grad;
        float[] dx = new float[(int) inpX.value.totalSize()];
        float[] dw = new float[(int) inpW.value.totalSize()];

        // Try HPC backward first (the HPC forward is causal-only, so forward stays SISD)
        int perSampleIn = fC * fL;
        int perSampleOut = fC * fOutL;
        for (int n2 = 0; n2 < fN; n2++) {
            float[] xSlice = new float[perSampleIn];
            float[] gSlice = new float[perSampleOut];
            float[] dxSlice = new float[perSampleIn];
            float[] dwSlice = new float[(int) fC * fK];
            System.arraycopy(xd, n2 * perSampleIn, xSlice, 0, perSampleIn);
            System.arraycopy(g, n2 * perSampleOut, gSlice, 0, perSampleOut);

            // Try f32 HPC backward first (zero conversion overhead)
            if (!com.yishape.lab.math.compute.hpc.HpcIm2col.tryDepthwiseConv1dBackwardF32(
                    xSlice, wd, gSlice, fL, fC, fK, fStride, fPad, dxSlice, dwSlice)) {
                // Fall back to double[] HPC, then SISD
                double[] xSliceD = new double[xSlice.length]; for (int ii = 0; ii < xSlice.length; ii++) xSliceD[ii] = xSlice[ii];
                double[] wdD2 = new double[wd.length]; for (int ii = 0; ii < wd.length; ii++) wdD2[ii] = wd[ii];
                double[] gSliceD = new double[gSlice.length]; for (int ii = 0; ii < gSlice.length; ii++) gSliceD[ii] = gSlice[ii];
                double[] dxSliceD = new double[dxSlice.length];
                double[] dwSliceD = new double[dwSlice.length];
                if (!com.yishape.lab.math.compute.hpc.HpcDepthwiseConv1d.tryBackward(
                        xSliceD, wdD2, gSliceD, fL, fC, fK, fStride, fPad, dxSliceD, dwSliceD)) {
                    // SISD fallback for this sample
                    for (int c2 = 0; c2 < fC; c2++) {
                        for (int ol2 = 0; ol2 < fOutL; ol2++) {
                            float gradVal = gSlice[(c2) * fOutL + ol2];
                            for (int k2 = 0; k2 < fK; k2++) {
                                int inIdx2 = ol2 * fStride + k2 - fPad;
                                if (inIdx2 >= 0 && inIdx2 < fL) {
                                    int xIdx = c2 * fL + inIdx2;
                                    dxSlice[xIdx] += gradVal * wd[c2 * fK + k2];
                                    dwSlice[c2 * fK + k2] += gradVal * xSlice[xIdx];
                                }
                            }
                        }
                    }
                } else {
                    // HPC success: copy back from double[] to float[]
                    for (int i = 0; i < dxSlice.length; i++) dxSlice[i] = (float) dxSliceD[i];
                    for (int i = 0; i < dwSlice.length; i++) dwSlice[i] = (float) dwSliceD[i];
                }
            }
            // Accumulate back
            for (int i = 0; i < perSampleIn; i++) dx[n2 * perSampleIn + i] += dxSlice[i];
            for (int i = 0; i < fC * fK; i++) dw[i] += dwSlice[i];
        }
        inpX.accGrad(dx);
        inpW.accGrad(dw);
    };
    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor, w), bw, "depthwiseConv1d");
    result.scalarParam = ScalarParamEncoding.DepthwiseConv1d.packScalarParam(L, kSize);
    result.scalarParam2 = C;
    return result;
}

// ==================== Phase 5: interpolate ====================

	public static IDiffTensor interpolate(RereDiffTensor tensor, double scaleFactor, String mode) {
	    int[] s = tensor.shape();
	    if (s.length < 3) throw new IllegalArgumentException("interpolate requires rank >= 3, got " + s.length);
	    int N, C, H, W;
	    if (s.length == 3) { N = 1; C = s[0]; H = s[1]; W = s[2]; }
	    else if (s.length == 4) { N = s[0]; C = s[1]; H = s[2]; W = s[3]; }
	    else { N = 1; for (int i = 0; i < s.length - 3; i++) N *= s[i]; C = s[s.length - 3]; H = s[s.length - 2]; W = s[s.length - 1]; }

	    int outH = (int) Math.floor(H * scaleFactor);
	    int outW = (int) Math.floor(W * scaleFactor);
	    boolean bilinear = "bilinear".equals(mode);
	    int totalOut = N * C * outH * outW;

	    float[] xd = tensor.value.toFloatArray();
	    float[] y = new float[totalOut];

	    // Flat arrays for backward SISD fallback — allocated only when HPC fails
	    final float[] savedWeightsFlat;
	    final int[] savedIndicesFlat;
	    final int savedStride; // 4 for bilinear, 1 for nearest

    // Try f32 HPC forward first (zero conversion overhead)
	    boolean hpcFwdOk = false;
	    if (bilinear) {
	        hpcFwdOk = com.yishape.lab.math.compute.hpc.HpcIm2col.tryInterpolateBilinearForwardF32(
	                xd, N, C, H, W, outH, outW, y);
	    } else {
	        hpcFwdOk = com.yishape.lab.math.compute.hpc.HpcIm2col.tryInterpolateNearestForwardF32(
	                xd, N, C, H, W, outH, outW, y);
	    }
	    if (!hpcFwdOk) {
	        // Fall back to double[] HPC, then SISD
	        double[] xdD = new double[xd.length]; for (int i = 0; i < xd.length; i++) xdD[i] = xd[i];
	        double[] yd = new double[y.length];
	        boolean hpcDblOk = false;
	        if (bilinear) {
	            hpcDblOk = com.yishape.lab.math.compute.hpc.HpcInterpolate.tryBilinearForward(
	                    xdD, N, C, H, W, outH, outW, yd);
	        } else {
	            hpcDblOk = com.yishape.lab.math.compute.hpc.HpcInterpolate.tryNearestForward(
	                    xdD, N, C, H, W, outH, outW, yd);
	        }
	        if (hpcDblOk) {
	            for (int i = 0; i < y.length; i++) y[i] = (float) yd[i];
	            hpcFwdOk = true;
	        }
	    }

	    if (!hpcFwdOk) {
	        // SISD fallback — allocate flat arrays (single allocation, no per-pixel objects)
	        savedStride = bilinear ? 4 : 1;
	        savedWeightsFlat = bilinear ? new float[totalOut * 4] : null;
	        savedIndicesFlat = new int[totalOut * savedStride];

	        // Structural loops: per-pixel coordinate transform + index computation — not element-wise arithmetic
	        for (int n = 0; n < N; n++) {
	            for (int c = 0; c < C; c++) {
	                for (int oh = 0; oh < outH; oh++) {
	                    float srcH = (float) ((oh + 0.5) / scaleFactor - 0.5);
	                    int h0 = (int) Math.floor(srcH);
	                    int h1 = Math.min(h0 + 1, H - 1);
	                    h0 = Math.max(h0, 0);
	                    float dh = srcH - h0;
	                    for (int ow = 0; ow < outW; ow++) {
	                        float srcW = (float) ((ow + 0.5) / scaleFactor - 0.5);
	                        int w0 = (int) Math.floor(srcW);
	                        int w1 = Math.min(w0 + 1, W - 1);
	                        w0 = Math.max(w0, 0);
	                        float dw = srcW - w0;
	                        int outIdx = ((n * C + c) * outH + oh) * outW + ow;

	                        if (bilinear) {
	                            float v00 = xd[((n * C + c) * H + h0) * W + w0];
	                            float v01 = xd[((n * C + c) * H + h0) * W + w1];
	                            float v10 = xd[((n * C + c) * H + h1) * W + w0];
	                            float v11 = xd[((n * C + c) * H + h1) * W + w1];
								y[outIdx] = (1f - dh) * (1f - dw) * v00 + (1f - dh) * dw * v01
											   + dh * (1f - dw) * v10 + dh * dw * v11;
	                            int base = outIdx * 4;
	                            savedWeightsFlat[base]     = (1f - dh) * (1f - dw);
	                            savedWeightsFlat[base + 1] = (1f - dh) * dw;
	                            savedWeightsFlat[base + 2] = dh * (1f - dw);
	                            savedWeightsFlat[base + 3] = dh * dw;
	                            savedIndicesFlat[base]     = h0 * W + w0;
	                            savedIndicesFlat[base + 1] = h0 * W + w1;
	                            savedIndicesFlat[base + 2] = h1 * W + w0;
	                            savedIndicesFlat[base + 3] = h1 * W + w1;
	                        } else {
	                            int hNear = (int) Math.round(srcH);
	                            int wNear = (int) Math.round(srcW);
	                            hNear = Math.max(0, Math.min(H - 1, hNear));
	                            wNear = Math.max(0, Math.min(W - 1, wNear));
	                            y[outIdx] = xd[((n * C + c) * H + hNear) * W + wNear];
	                            savedIndicesFlat[outIdx] = hNear * W + wNear;
	                        }
	                    }
	                }
	            }
	        }
	    } else {
	        savedWeightsFlat = null;
	        savedIndicesFlat = null;
	        savedStride = 0;
	    }

	    int[] outShape = (s.length == 4) ? new int[]{N, C, outH, outW}
	        : (s.length == 3) ? new int[]{C, outH, outW} : RereDiffTensor.buildOutShape(s, N, C, outH, outW);
	    final int fH = H, fW = W, fOutH = outH, fOutW = outW, fN = N, fC = C;
	    final boolean fBilinear = bilinear;
	    Consumer<RereDiffTensor> bw = self -> {
	        RereDiffTensor inp = self.inputs.get(0);
	        float[] g = self.grad;
	        float[] dx = new float[(int) inp.value.totalSize()];

	        // Try f32 HPC backward first (zero conversion overhead)
	        boolean hpcBwdOk = false;
	        if (fBilinear) {
	            hpcBwdOk = com.yishape.lab.math.compute.hpc.HpcIm2col.tryInterpolateBilinearBackwardF32(
	                    g, fN, fC, fH, fW, fOutH, fOutW, dx);
	        } else {
	            hpcBwdOk = com.yishape.lab.math.compute.hpc.HpcIm2col.tryInterpolateNearestBackwardF32(
	                    g, fN, fC, fH, fW, fOutH, fOutW, dx);
	        }
	        if (!hpcBwdOk) {
	            // Fall back to double[] HPC, then SISD
	            double[] gD = new double[g.length]; for (int i = 0; i < g.length; i++) gD[i] = g[i];
	            double[] dxD = new double[dx.length];
	            boolean hpcDblOk = false;
	            if (fBilinear) {
	                hpcDblOk = com.yishape.lab.math.compute.hpc.HpcInterpolate.tryBilinearBackward(
	                        gD, fN, fC, fH, fW, fOutH, fOutW, dxD);
	            } else {
	                hpcDblOk = com.yishape.lab.math.compute.hpc.HpcInterpolate.tryNearestBackward(
	                        gD, fN, fC, fH, fW, fOutH, fOutW, dxD);
	            }
	            if (hpcDblOk) {
	                for (int i = 0; i < dx.length; i++) dx[i] = (float) dxD[i];
	                hpcBwdOk = true;
	            }
	        }

	        if (!hpcBwdOk) {
	            // SISD fallback — structural loops reading from flat arrays
	            final float[] swf = savedWeightsFlat;
	            final int[] sif = savedIndicesFlat;
	            for (int n2 = 0; n2 < fN; n2++) {
	                for (int c2 = 0; c2 < fC; c2++) {
	                    for (int oh2 = 0; oh2 < fOutH; oh2++) {
	                        for (int ow2 = 0; ow2 < fOutW; ow2++) {
	                            int outIdx2 = ((n2 * fC + c2) * fOutH + oh2) * fOutW + ow2;
	                            float gradVal = g[outIdx2];
	                            int baseIn = ((n2 * fC + c2) * fH);
	                            if (fBilinear && swf != null) {
	                                int base = outIdx2 * 4;
	                                dx[baseIn * fW + sif[base]]     += gradVal * swf[base];
	                                dx[baseIn * fW + sif[base + 1]] += gradVal * swf[base + 1];
	                                dx[baseIn * fW + sif[base + 2]] += gradVal * swf[base + 2];
	                                dx[baseIn * fW + sif[base + 3]] += gradVal * swf[base + 3];
	                            } else {
	                                dx[baseIn * fW + sif[outIdx2]] += gradVal;
	                            }
	                        }
	                    }
	                }
	            }
	        }
	        inp.accGrad(dx);
	    };
	    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor), bw, "interpolate");
	    result.scalarParam = ScalarParamEncoding.Interpolate.packScalarParam(H, W);
	    result.scalarParam2 = ScalarParamEncoding.Interpolate.packScalarParam2(bilinear);
	    return result;
	}

}
