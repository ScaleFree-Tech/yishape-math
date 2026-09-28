package com.yishape.lab.math.autodiff.impl.delegate;

import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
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
public final class DiffTensorSpatial {
    private DiffTensorSpatial() { /* utility class */ }

// ==================== cross — 3D vector cross product ====================

public static IDiffTensor cross(RereDiffTensor tensor, IDiffTensor other) {
    RereDiffTensor o = (RereDiffTensor) other;
    int[] sA = tensor.shape();
    int[] sB = o.shape();
    if (sA[sA.length - 1] != 3 || sB[sB.length - 1] != 3) {
        throw new IllegalArgumentException("cross requires last dim = 3, got " +
            Arrays.toString(sA) + " and " + Arrays.toString(sB));
    }
    int[] bcShape = TensorShape.broadcastShape(sA, sB);
    long outSize = 1;
    for (int d : bcShape) outSize *= d;
    float[] aData = tensor.value.toFloatArray();
    float[] bData = o.value.toFloatArray();
    float[] y = new float[(int) outSize];
    long numTriplets = outSize / 3;
    final long fOutSize = outSize;    // effectively-final capture for lambda
    final long fNumTriplets = numTriplets;
    final int[] fBcShape = bcShape;

    // Pre-broadcast data to common shape for HPC / SIMD path
    float[] aBC = new float[(int) outSize];
    float[] bBC = new float[(int) outSize];
    DiffTensorUtil.broadcastTo(aData, sA, aBC, bcShape);
    DiffTensorUtil.broadcastTo(bData, sB, bBC, bcShape);

    // Try HPC first, fall back to SISD
    double[] aBC_d = new double[aBC.length]; for (int i = 0; i < aBC.length; i++) aBC_d[i] = aBC[i];
    double[] bBC_d = new double[bBC.length]; for (int i = 0; i < bBC.length; i++) bBC_d[i] = bBC[i];
    double[] y_d = new double[y.length];
    boolean hpcUsed = HpcCross.tryCrossForward(aBC_d, bBC_d, (int) numTriplets, y_d);
    if (hpcUsed) { for (int i = 0; i < y.length; i++) y[i] = (float) y_d[i]; }

    if (!hpcUsed) {
        // SISD fallback: element-wise cross product with broadcast indexing
        for (long t = 0; t < numTriplets; t++) {
            long flatIdx = t * 3;
            int[] bcIdx = DiffTensorUtil.unlinearizeInt((int) flatIdx, bcShape);
            int ai = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, sA, bcShape);
            int bi = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, sB, bcShape);
            int aBase = (ai / 3) * 3, bBase = (bi / 3) * 3;
            y[(int) flatIdx]     = aData[aBase + 1] * bData[bBase + 2] - aData[aBase + 2] * bData[bBase + 1];
            y[(int) flatIdx + 1] = aData[aBase + 2] * bData[bBase + 0] - aData[aBase + 0] * bData[bBase + 2];
            y[(int) flatIdx + 2] = aData[aBase + 0] * bData[bBase + 1] - aData[aBase + 1] * bData[bBase + 0];
        }
    }
    final int[] fSA = sA, fSB = sB;
    final boolean fHpcUsed = hpcUsed;
    final float[] fABC = aBC, fBBC = bBC;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpA = self.inputs.get(0);
        RereDiffTensor inpB = self.inputs.get(1);
        float[] g = self.grad;
        int daSize = (int) inpA.value.totalSize();
        int dbSize = (int) inpB.value.totalSize();
        float[] da = FloatAutodiffBufferPool.acquire(daSize);
        float[] db = FloatAutodiffBufferPool.acquire(dbSize);

        if (fHpcUsed) {
            // HPC backward on broadcasted shapes, then un-broadcast
            float[] daBC = FloatAutodiffBufferPool.acquire((int) fOutSize);
            float[] dbBC = FloatAutodiffBufferPool.acquire((int) fOutSize);
            double[] gD = new double[g.length]; for (int i = 0; i < g.length; i++) gD[i] = g[i];
            double[] fAD = new double[fABC.length]; for (int i = 0; i < fABC.length; i++) fAD[i] = fABC[i];
            double[] fBD = new double[fBBC.length]; for (int i = 0; i < fBBC.length; i++) fBD[i] = fBBC[i];
            double[] daBCd = new double[(int) fOutSize];
            double[] dbBCd = new double[(int) fOutSize];
            if (HpcCross.tryCrossBackward(gD, fAD, fBD, (int) fNumTriplets, daBCd, dbBCd)) {
                for (int i = 0; i < daBC.length; i++) daBC[i] = (float) daBCd[i];
                for (int i = 0; i < dbBC.length; i++) dbBC[i] = (float) dbBCd[i];
                DiffTensorUtil.unbroadcastSum(daBC, fBcShape, da, fSA);
                DiffTensorUtil.unbroadcastSum(dbBC, fBcShape, db, fSB);
                FloatAutodiffBufferPool.release(dbBC);
                FloatAutodiffBufferPool.release(daBC);
                inpA.accGradFromPooled(da, daSize);
                inpB.accGradFromPooled(db, dbSize);
                return;
            }
            FloatAutodiffBufferPool.release(dbBC);
            FloatAutodiffBufferPool.release(daBC);
            // If HPC backward fails, fall through to SISD
        }

        // Perf: reuse data extracted during forward instead of re-extracting via toDoubleArray()
        float[] bd = bData;
        float[] ad = aData;
        for (long t = 0; t < fNumTriplets; t++) {
            long flatIdx = t * 3;
            int[] bcIdx = DiffTensorUtil.unlinearizeInt((int) flatIdx, fBcShape);
            int ai = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, fSA, fBcShape);
            int bi = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, fSB, fBcShape);
            int aBase = (ai / 3) * 3, bBase = (bi / 3) * 3;
            float g0 = g[(int) flatIdx];
            float g1 = g[(int) flatIdx + 1];
            float g2 = g[(int) flatIdx + 2];
            float b0v = bd[bBase], b1v = bd[bBase + 1], b2v = bd[bBase + 2];
            float a0v = ad[aBase], a1v = ad[aBase + 1], a2v = ad[aBase + 2];
            da[aBase]     += b1v * g2 - b2v * g1;
            da[aBase + 1] += b2v * g0 - b0v * g2;
            da[aBase + 2] += b0v * g1 - b1v * g0;
            db[bBase]     += g1 * a2v - g2 * a1v;
            db[bBase + 1] += g2 * a0v - g0 * a2v;
            db[bBase + 2] += g0 * a1v - g1 * a0v;
        }
        inpA.accGradFromPooled(da, daSize);
        inpB.accGradFromPooled(db, dbSize);
    };

    int[] outShape = bcShape.clone();
    return new RereDiffTensor(y, outShape, List.of(tensor, o), bw, "cross");
}

// ==================== gridSample — differentiable image warp ====================

public static IDiffTensor gridSample(RereDiffTensor tensor, IDiffTensor grid, String mode, String paddingMode) {
    int[] s = tensor.shape();
    if (tensor.rank() != 4) throw new IllegalArgumentException("gridSample input must be [N,C,H,W], got " + Arrays.toString(s));
    int N = s[0], C = s[1], H = s[2], W = s[3];
    int[] gs = grid.shape();
    int outH = gs[1], outW = gs[2];
    float[] xd = tensor.value.toFloatArray();
    float[] gd = grid.toFloatArray();
    float[] y = new float[N * C * outH * outW];
    boolean bilinear = "bilinear".equals(mode);
    int padModeIdx = switch (paddingMode) {
        case "border" -> 1;
        case "reflection" -> 2;
        default -> 0;
    };
    int modeIdx = bilinear ? 0 : 1;

    // Try HPC first, fall back to SISD
    double[] xdD = new double[xd.length]; for (int i = 0; i < xd.length; i++) xdD[i] = xd[i];
    double[] gdD = new double[gd.length]; for (int i = 0; i < gd.length; i++) gdD[i] = gd[i];
    double[] yD = new double[y.length];
    boolean hpcUsed = HpcGridSample.tryGridSampleForward(
            xdD, gdD, N, C, H, W, outH, outW, modeIdx, padModeIdx, yD);
    if (hpcUsed) { for (int i = 0; i < y.length; i++) y[i] = (float) yD[i]; }

    if (!hpcUsed) {
        // SISD fallback
        float[][] savedWeights = bilinear ? new float[N * C * outH * outW][] : null;
        int[][] savedIndices = new int[N * C * outH * outW][];
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    float gx = gd[((n * outH + oh) * outW + ow) * 2];
                    float gy = gd[((n * outH + oh) * outW + ow) * 2 + 1];
                    float px = (gx + 1.0f) * 0.5f * (W - 1);
                    float py = (gy + 1.0f) * 0.5f * (H - 1);

                    if (bilinear) {
                        int ix0 = (int) Math.floor(px), iy0 = (int) Math.floor(py);
                        int ix1 = ix0 + 1, iy1 = iy0 + 1;
                        float wx1 = px - ix0, wy1 = py - iy0;
                        float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
                        int[][] corners = {{iy0, ix0}, {iy0, ix1}, {iy1, ix0}, {iy1, ix1}};
                        float[] weights = {(float)(wx0 * wy0), (float)(wx1 * wy0), (float)(wx0 * wy1), (float)(wx1 * wy1)};
                        for (int c = 0; c < C; c++) {
                            int outIdx = ((n * C + c) * outH + oh) * outW + ow;
                            float val = 0;
                            int[] idxs = new int[4];
                            float[] wts = new float[4];
                            for (int k = 0; k < 4; k++) {
                                int sy = clampCoord(corners[k][0], H, paddingMode);
                                int sx = clampCoord(corners[k][1], W, paddingMode);
                                idxs[k] = sy * W + sx;
                                wts[k] = weights[k];
                                if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                                    val += wts[k] * xd[((n * C + c) * H + sy) * W + sx];
                                }
                            }
                            y[outIdx] = val;
                            savedWeights[outIdx] = wts;
                            savedIndices[outIdx] = idxs;
                        }
                    } else {
                        int ix = (int) Math.round(px), iy = (int) Math.round(py);
                        ix = clampCoord(ix, W, paddingMode);
                        iy = clampCoord(iy, H, paddingMode);
                        for (int c = 0; c < C; c++) {
                            int outIdx = ((n * C + c) * outH + oh) * outW + ow;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                y[outIdx] = xd[((n * C + c) * H + iy) * W + ix];
                            }
                            savedIndices[outIdx] = new int[]{iy * W + ix};
                        }
                    }
                }
            }
        }
        // Capture saved indices/weights for Java backward
        final float[][] fWeights = savedWeights;
        final int[][] fIndices = savedIndices;
        final boolean fBilinear = bilinear;
        final int fN2 = N, fC2 = C, fH2 = H, fW2 = W, fOutH2 = outH, fOutW2 = outW;

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inp = self.inputs.get(0);
            float[] g = self.grad;
            int dxSize = (int) inp.value.totalSize();
            float[] dx = FloatAutodiffBufferPool.acquire(dxSize);
            for (int n2 = 0; n2 < fN2; n2++) {
                for (int c2 = 0; c2 < fC2; c2++) {
                    for (int oh2 = 0; oh2 < fOutH2; oh2++) {
                        for (int ow2 = 0; ow2 < fOutW2; ow2++) {
                            int outIdx = ((n2 * fC2 + c2) * fOutH2 + oh2) * fOutW2 + ow2;
                            float gv = g[outIdx];
                            if (gv == 0) continue;
                            int[] idxs = fIndices[outIdx];
                            int inBase = ((n2 * fC2 + c2) * fH2) * fW2;
                            if (fBilinear && fWeights != null && fWeights[outIdx] != null) {
                                float[] wts = fWeights[outIdx];
                                for (int k = 0; k < 4; k++) {
                                    int flat = idxs[k];
                                    if (flat >= 0 && flat < fH2 * fW2)
                                        dx[inBase + flat] += gv * wts[k];
                                }
                            } else {
                                int flat = idxs[0];
                                if (flat >= 0 && flat < fH2 * fW2)
                                    dx[inBase + flat] += gv;
                            }
                        }
                    }
                }
            }
            inp.accGradFromPooled(dx, dxSize);
        };

        RereDiffTensor result = new RereDiffTensor(y, new int[]{N, C, outH, outW},
            List.of(tensor, (RereDiffTensor) grid), bw, "gridSample");
        result.scalarParam = ScalarParamEncoding.GridSample.packScalarParam(H, W);
        result.scalarParam2 = ScalarParamEncoding.GridSample.packScalarParam2(padModeIdx, modeIdx);
        return result;
    }

    // HPC path: backward recomputes sampling positions from input+grid
    final int fN = N, fC = C, fH = H, fW = W, fOutH = outH, fOutW = outW;
    final int fModeIdx = modeIdx, fPadModeIdx = padModeIdx;
    final float[] fInputData = xd;
    final float[] fGridData = gd;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        int dxSizeHpc = (int) inp.value.totalSize();
        float[] dx = FloatAutodiffBufferPool.acquire(dxSizeHpc);
        double[] gD = new double[g.length]; for (int i = 0; i < g.length; i++) gD[i] = g[i];
        double[] inD = new double[fInputData.length]; for (int i = 0; i < fInputData.length; i++) inD[i] = fInputData[i];
        double[] grD = new double[fGridData.length]; for (int i = 0; i < fGridData.length; i++) grD[i] = fGridData[i];
        double[] dxD = new double[dxSizeHpc];
        if (HpcGridSample.tryGridSampleBackward(gD, inD, grD,
                fN, fC, fH, fW, fOutH, fOutW, fModeIdx, fPadModeIdx, dxD)) {
            for (int i = 0; i < dx.length; i++) dx[i] = (float) dxD[i];
            inp.accGradFromPooled(dx, dxSizeHpc);
            return;
        }
        // Should not happen: if HPC forward succeeded, HPC backward should too.
        // Fallback: release unused buffer (rare edge case).
        FloatAutodiffBufferPool.release(dx);
    };

    RereDiffTensor result = new RereDiffTensor(y, new int[]{N, C, outH, outW},
        List.of(tensor, (RereDiffTensor) grid), bw, "gridSample");
    result.scalarParam = ScalarParamEncoding.GridSample.packScalarParam(H, W);
    result.scalarParam2 = ScalarParamEncoding.GridSample.packScalarParam2(padModeIdx, modeIdx);
    return result;
}

private static int clampCoord(int coord, int limit, String paddingMode) {
    return switch (paddingMode) {
        case "border" -> Math.clamp(coord, 0, limit - 1);
        case "reflection" -> {
            int r = Math.abs(coord) % (2 * limit);
            yield r >= limit ? 2 * limit - 1 - r : r;
        }
        default -> coord; // "zeros": return out-of-bounds as-is (handled as 0 in sampling)
    };
}

// ==================== trapezoidalScan — Mamba SSM ====================

public static IDiffTensor trapezoidalScan(RereDiffTensor tensor, IDiffTensor delta, IDiffTensor A, IDiffTensor B,
                                    IDiffTensor C, IDiffTensor D) {
    int[] s = tensor.shape(); // U: [B, L, D]
    if (tensor.rank() != 3) throw new IllegalArgumentException(
        "trapezoidalScan: U must be [B,L,D], got " + Arrays.toString(s));
    int bSize = s[0], seqLen = s[1], dim = s[2];

    float[] uData = tensor.value.toFloatArray();
    float[] deltaData = delta.toFloatArray();
    float[] aData = A.toFloatArray();
    float[] bData = B.toFloatArray();
    float[] cData = C.toFloatArray();
    float[] dData = D.toFloatArray();

    boolean aIsVec = A.rank() == 1;
    boolean dIsScalar = D.totalSize() == 1;
    boolean deltaBroadcast = delta.shape()[delta.rank() - 2] == 1; // [B,1,D]
    int fAIsVec = aIsVec ? 1 : 0;
    int fDIsScalar = dIsScalar ? 1 : 0;
    int fDeltaBroadcast = deltaBroadcast ? 1 : 0;

    float[] y = new float[bSize * seqLen * dim];
    float[] savedH = new float[bSize * seqLen * dim];
    float[] savedABar = new float[bSize * seqLen * dim];
    float[] savedBBarU = new float[bSize * seqLen * dim];

    // Try HPC first, fall back to SISD
    double[] uDataD = new double[uData.length]; for (int i = 0; i < uData.length; i++) uDataD[i] = uData[i];
    double[] deltaDataD = new double[deltaData.length]; for (int i = 0; i < deltaData.length; i++) deltaDataD[i] = deltaData[i];
    double[] aDataD = new double[aData.length]; for (int i = 0; i < aData.length; i++) aDataD[i] = aData[i];
    double[] bDataD = new double[bData.length]; for (int i = 0; i < bData.length; i++) bDataD[i] = bData[i];
    double[] cDataD = new double[cData.length]; for (int i = 0; i < cData.length; i++) cDataD[i] = cData[i];
    double[] dDataD = new double[dData.length]; for (int i = 0; i < dData.length; i++) dDataD[i] = dData[i];
    int arrLen = bSize * seqLen * dim;
    double[] yD = new double[arrLen];
    double[] savedHD = new double[arrLen];
    double[] savedABarD = new double[arrLen];
    double[] savedBBarUD = new double[arrLen];
    boolean hpcUsed = HpcTrapezoidalScan.tryTrapezoidalScanForward(
            uDataD, deltaDataD, aDataD, bDataD, cDataD, dDataD,
            bSize, seqLen, dim, fAIsVec, fDIsScalar, fDeltaBroadcast,
            yD, savedHD, savedABarD, savedBBarUD);
    if (hpcUsed) {
        for (int i = 0; i < arrLen; i++) {
            y[i] = (float) yD[i];
            savedH[i] = (float) savedHD[i];
            savedABar[i] = (float) savedABarD[i];
            savedBBarU[i] = (float) savedBBarUD[i];
        }
    }

    if (!hpcUsed) {
        // SISD fallback
        for (int b = 0; b < bSize; b++) {
            float[] h = new float[dim]; // current hidden state (init = 0)
            for (int t = 0; t < seqLen; t++) {
                float[] hNext = new float[dim];
                for (int d = 0; d < dim; d++) {
                    float dt = deltaBroadcast
                        ? deltaData[(b * 1 + 0) * dim + d]
                        : deltaData[(b * seqLen + t) * dim + d];
                    float aVal = aIsVec ? aData[d] : aData[b * dim + d];
                    float ut = uData[(b * seqLen + t) * dim + d];
                    float bt = bData[(b * seqLen + t) * dim + d];

                    float aBar = (float) Math.exp(dt * aVal);
                    float bBar = dt * bt;
                    hNext[d] = aBar * h[d] + bBar * ut;

                    int flatT = (b * seqLen + t) * dim + d;
                    savedABar[flatT] = aBar;
                    savedBBarU[flatT] = bBar * ut;
                }
                for (int d = 0; d < dim; d++) {
                    float ct = cData[(b * seqLen + t) * dim + d];
                    float dtScalar = dIsScalar ? dData[0] : dData[d];
                    float ut = uData[(b * seqLen + t) * dim + d];
                    int flatT = (b * seqLen + t) * dim + d;
                    y[flatT] = ct * hNext[d] + dtScalar * ut;
                    savedH[flatT] = hNext[d];
                }
                h = hNext;
            }
        }

        final int fB2 = bSize, fL2 = seqLen, fD2 = dim;
        final float[] fDeltaData2 = deltaData, fUData2 = uData;
        final float[] fAData2 = aData, fBData2 = bData, fCData2 = cData, fDData2 = dData;
        final boolean fAIsVec2 = aIsVec, fDIsScalar2 = dIsScalar, fDeltaBroadcast2 = deltaBroadcast;

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpU = self.inputs.get(0);
            RereDiffTensor inpDelta = self.inputs.get(1);
            RereDiffTensor inpA = self.inputs.get(2);
            RereDiffTensor inpB = self.inputs.get(3);
            RereDiffTensor inpC = self.inputs.get(4);
            RereDiffTensor inpD = self.inputs.get(5);
            float[] gy = self.grad;

            int dUSize = (int) inpU.value.totalSize();
            int dDeltaSize = (int) inpDelta.value.totalSize();
            int dASize = (int) inpA.value.totalSize();
            int dBSize = (int) inpB.value.totalSize();
            int dCSize = (int) inpC.value.totalSize();
            int dDSize = (int) inpD.value.totalSize();
            float[] dU = FloatAutodiffBufferPool.acquire(dUSize);
            float[] dDelta = FloatAutodiffBufferPool.acquire(dDeltaSize);
            float[] dA = FloatAutodiffBufferPool.acquire(dASize);
            float[] dB = FloatAutodiffBufferPool.acquire(dBSize);
            float[] dC = FloatAutodiffBufferPool.acquire(dCSize);
            float[] dD = FloatAutodiffBufferPool.acquire(dDSize);

            for (int b = 0; b < fB2; b++) {
                float[] dh = new float[fD2];
                for (int t = fL2 - 1; t >= 0; t--) {
                    for (int d = 0; d < fD2; d++) {
                        int flatT = (b * fL2 + t) * fD2 + d;
                        float ct = fCData2[(b * fL2 + t) * fD2 + d];
                        float dt = fDeltaBroadcast2
                            ? fDeltaData2[(b * 1 + 0) * fD2 + d]
                            : fDeltaData2[(b * fL2 + t) * fD2 + d];
                        float aVal = fAIsVec2 ? fAData2[d] : fAData2[b * fD2 + d];
                        float aBar = savedABar[flatT];
                        float ut = fUData2[(b * fL2 + t) * fD2 + d];
                        float bt = fBData2[(b * fL2 + t) * fD2 + d];

                        float gy_t = gy[flatT];
                        dC[flatT] += gy_t * savedH[flatT];
                        if (fDIsScalar2) dD[0] += gy_t * ut;
                        else dD[d] += gy_t * ut;

                        dh[d] += gy_t * ct;
                        float bBar = dt * bt;
                        dU[flatT] += dh[d] * bBar;
                        if (fDIsScalar2) dU[flatT] += gy_t * fDData2[0];
                        else dU[flatT] += gy_t * fDData2[d];

                        dB[flatT] += dh[d] * dt * ut;
                        dDelta[fDeltaBroadcast2 ? (b * 1 + 0) * fD2 + d : flatT] +=
                            dh[d] * bt * ut;
                        dDelta[fDeltaBroadcast2 ? (b * 1 + 0) * fD2 + d : flatT] +=
                            dh[d] * aBar * ((t > 0) ? savedH[flatT - fD2] : 0) * aVal;

                        float hPrev = (t > 0) ? savedH[flatT - fD2] : 0;
                        int aOff = fAIsVec2 ? d : (b * fD2 + d);
                        dA[aOff] += dh[d] * aBar * hPrev * dt;
                        dh[d] = dh[d] * aBar;
                    }
                }
            }
            inpU.accGradFromPooled(dU, dUSize);
            inpDelta.accGradFromPooled(dDelta, dDeltaSize);
            inpA.accGradFromPooled(dA, dASize);
            inpB.accGradFromPooled(dB, dBSize);
            inpC.accGradFromPooled(dC, dCSize);
            inpD.accGradFromPooled(dD, dDSize);
        };

        return new RereDiffTensor(y, s, List.of(tensor, (RereDiffTensor) delta,
            (RereDiffTensor) A, (RereDiffTensor) B, (RereDiffTensor) C, (RereDiffTensor) D),
            bw, "trapezoidalScan");
    }

    // HPC path: backward uses HPC backward with saved state arrays
    final int fB = bSize, fL = seqLen, fD = dim;
    final int fAIsVecI = fAIsVec, fDIsScalarI = fDIsScalar, fDeltaBroadcastI = fDeltaBroadcast;
    final float[] fUData = uData, fDeltaData = deltaData;
    final float[] fAData = aData, fBData = bData, fCData = cData, fDData = dData;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpU = self.inputs.get(0);
        RereDiffTensor inpDelta = self.inputs.get(1);
        RereDiffTensor inpA = self.inputs.get(2);
        RereDiffTensor inpB = self.inputs.get(3);
        RereDiffTensor inpC = self.inputs.get(4);
        RereDiffTensor inpD = self.inputs.get(5);
        float[] gy = self.grad;

        int dUSizeHpc = (int) inpU.value.totalSize();
        int dDeltaSizeHpc = (int) inpDelta.value.totalSize();
        int dASizeHpc = (int) inpA.value.totalSize();
        int dBSizeHpc = (int) inpB.value.totalSize();
        int dCSizeHpc = (int) inpC.value.totalSize();
        int dDSizeHpc = (int) inpD.value.totalSize();
        float[] dU = FloatAutodiffBufferPool.acquire(dUSizeHpc);
        float[] dDelta = FloatAutodiffBufferPool.acquire(dDeltaSizeHpc);
        float[] dA = FloatAutodiffBufferPool.acquire(dASizeHpc);
        float[] dB = FloatAutodiffBufferPool.acquire(dBSizeHpc);
        float[] dC = FloatAutodiffBufferPool.acquire(dCSizeHpc);
        float[] dD = FloatAutodiffBufferPool.acquire(dDSizeHpc);

        // Convert float[] to double[] for HPC
        double[] gyD = new double[gy.length]; for (int i = 0; i < gy.length; i++) gyD[i] = gy[i];
        double[] uD = new double[fUData.length]; for (int i = 0; i < fUData.length; i++) uD[i] = fUData[i];
        double[] ddD = new double[fDeltaData.length]; for (int i = 0; i < fDeltaData.length; i++) ddD[i] = fDeltaData[i];
        double[] aD = new double[fAData.length]; for (int i = 0; i < fAData.length; i++) aD[i] = fAData[i];
        double[] bD = new double[fBData.length]; for (int i = 0; i < fBData.length; i++) bD[i] = fBData[i];
        double[] cD = new double[fCData.length]; for (int i = 0; i < fCData.length; i++) cD[i] = fCData[i];
        double[] dD2 = new double[fDData.length]; for (int i = 0; i < fDData.length; i++) dD2[i] = fDData[i];
        double[] sHD = new double[savedH.length]; for (int i = 0; i < savedH.length; i++) sHD[i] = savedH[i];
        double[] sABD = new double[savedABar.length]; for (int i = 0; i < savedABar.length; i++) sABD[i] = savedABar[i];
        double[] sBBD = new double[savedBBarU.length]; for (int i = 0; i < savedBBarU.length; i++) sBBD[i] = savedBBarU[i];
        double[] dUD = new double[dUSizeHpc];
        double[] dDeltaD = new double[dDeltaSizeHpc];
        double[] dAD = new double[dASizeHpc];
        double[] dBD = new double[dBSizeHpc];
        double[] dCD = new double[dCSizeHpc];
        double[] dDD = new double[dDSizeHpc];
        if (HpcTrapezoidalScan.tryTrapezoidalScanBackward(
                gyD, uD, ddD, aD, bD, cD, dD2,
                sHD, sABD, sBBD,
                fB, fL, fD, fAIsVecI, fDIsScalarI, fDeltaBroadcastI,
                dUD, dDeltaD, dAD, dBD, dCD, dDD)) {
            for (int i = 0; i < dUSizeHpc; i++) dU[i] = (float) dUD[i];
            for (int i = 0; i < dDeltaSizeHpc; i++) dDelta[i] = (float) dDeltaD[i];
            for (int i = 0; i < dASizeHpc; i++) dA[i] = (float) dAD[i];
            for (int i = 0; i < dBSizeHpc; i++) dB[i] = (float) dBD[i];
            for (int i = 0; i < dCSizeHpc; i++) dC[i] = (float) dCD[i];
            for (int i = 0; i < dDSizeHpc; i++) dD[i] = (float) dDD[i];
            inpU.accGradFromPooled(dU, dUSizeHpc);
            inpDelta.accGradFromPooled(dDelta, dDeltaSizeHpc);
            inpA.accGradFromPooled(dA, dASizeHpc);
            inpB.accGradFromPooled(dB, dBSizeHpc);
            inpC.accGradFromPooled(dC, dCSizeHpc);
            inpD.accGradFromPooled(dD, dDSizeHpc);
            return;
        }
        // Should not happen: if HPC forward succeeded, HPC backward should too.
        // Fallback: release unused buffers.
        FloatAutodiffBufferPool.release(dD);
        FloatAutodiffBufferPool.release(dC);
        FloatAutodiffBufferPool.release(dB);
        FloatAutodiffBufferPool.release(dA);
        FloatAutodiffBufferPool.release(dDelta);
        FloatAutodiffBufferPool.release(dU);
    };

    RereDiffTensor result = new RereDiffTensor(y, s, List.of(tensor, (RereDiffTensor) delta,
        (RereDiffTensor) A, (RereDiffTensor) B, (RereDiffTensor) C, (RereDiffTensor) D),
        bw, "trapezoidalScan");
    result.scalarParam = ScalarParamEncoding.TrapezoidalScan.packScalarParam(fAIsVec != 0, fDIsScalar != 0, fDeltaBroadcast != 0);
    return result;
}

}
