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
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.tensor.EinsumParser;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;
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

    {
        // SISD: element-wise cross product with broadcast indexing (HPC DL 裁撤 2026-10-01)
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

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inpA = self.inputs.get(0);
        RereDiffTensor inpB = self.inputs.get(1);
        float[] g = self.grad;
        int daSize = (int) inpA.value.totalSize();
        int dbSize = (int) inpB.value.totalSize();
        float[] da = FloatAutodiffBufferPool.acquire(daSize);
        float[] db = FloatAutodiffBufferPool.acquire(dbSize);

        // Perf: reuse data extracted during forward instead of re-extracting via toDoubleArray() (SISD only, HPC DL 裁撤)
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
    if (tensor.rank() != 4) throw new IllegalArgumentException("gridSample input must be [N,H,W,C] (NHWC), got " + Arrays.toString(s));
    // NHWC-native: input [N, H, W, C], output [N, outH, outW, C], channel axis LAST.
    // The grid keeps its existing convention: [N, outH, outW, 2] with (x, y) normalized
    // coordinates in [-1, 1]; border/bilinear sampling semantics are unchanged — only
    // the axis handling of the input/output tensor moved to channel-last.
    // No layout conversion happens anywhere in this op.
    int N = s[0], H = s[1], W = s[2], C = s[3];
    int[] gs = grid.shape();
    int outH = gs[1], outW = gs[2];
    float[] xd = tensor.value.toFloatArray();
    float[] gd = grid.toFloatArray();
    float[] y = new float[N * outH * outW * C];
    boolean bilinear = "bilinear".equals(mode);
    int padModeIdx = switch (paddingMode) {
        case "border" -> 1;
        case "reflection" -> 2;
        default -> 0;
    };
    int modeIdx = bilinear ? 0 : 1;

    { // SISD only (HPC DL 裁撤 2026-10-01：HpcGridSample 后端已移除)
        float[][] savedWeights = bilinear ? new float[N * outH * outW * C][] : null;
        int[][] savedIndices = new int[N * outH * outW * C][];
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    float gx = gd[((n * outH + oh) * outW + ow) * 2];
                    float gy = gd[((n * outH + oh) * outW + ow) * 2 + 1];
                    float px = (gx + 1.0f) * 0.5f * (W - 1);
                    float py = (gy + 1.0f) * 0.5f * (H - 1);
                    int outSpatial = (n * outH * outW + oh * outW + ow) * C;
                    int inSpatial = n * H * W; // input sample spatial offset

                    if (bilinear) {
                        int ix0 = (int) Math.floor(px), iy0 = (int) Math.floor(py);
                        int ix1 = ix0 + 1, iy1 = iy0 + 1;
                        float wx1 = px - ix0, wy1 = py - iy0;
                        float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
                        int[][] corners = {{iy0, ix0}, {iy0, ix1}, {iy1, ix0}, {iy1, ix1}};
                        float[] weights = {(float)(wx0 * wy0), (float)(wx1 * wy0), (float)(wx0 * wy1), (float)(wx1 * wy1)};
                        for (int c = 0; c < C; c++) {
                            int outIdx = outSpatial + c;
                            float val = 0;
                            int[] idxs = new int[4];
                            float[] wts = new float[4];
                            for (int k = 0; k < 4; k++) {
                                int sy = clampCoord(corners[k][0], H, paddingMode);
                                int sx = clampCoord(corners[k][1], W, paddingMode);
                                idxs[k] = sy * W + sx;
                                wts[k] = weights[k];
                                if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
                                    val += wts[k] * xd[(inSpatial + sy * W + sx) * C + c];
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
                            int outIdx = outSpatial + c;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                y[outIdx] = xd[(inSpatial + iy * W + ix) * C + c];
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
        final float[] fXd = xd;   // corner fetch in backward (consistent with forward values)
        final float[] fGd = gd;   // grid values at forward time
        final int fPadModeIdx = padModeIdx;

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inp = self.inputs.get(0);
            float[] g = self.grad;
            int dxSize = (int) inp.value.totalSize();
            float[] dx = FloatAutodiffBufferPool.acquire(dxSize);
            // AD-HIGH-4: also accumulate dGrid — Spatial Transformer / learnable flow
            // previously received no grid gradient at all (silent no-op training).
            RereDiffTensor gridCarrier = self.inputs.get(1);
            boolean gridNeedsGrad = gridCarrier != null && gridCarrier.requiresGrad();
            float[] dGrid = gridNeedsGrad ? new float[fN2 * fOutH2 * fOutW2 * 2] : null;

            for (int n2 = 0; n2 < fN2; n2++) {
                for (int oh2 = 0; oh2 < fOutH2; oh2++) {
                    for (int ow2 = 0; ow2 < fOutW2; ow2++) {
                        int gBase = ((n2 * fOutH2 + oh2) * fOutW2 + ow2) * 2;
                        int outSpatial = (n2 * fOutH2 * fOutW2 + oh2 * fOutW2 + ow2) * fC2;
                        int inSpatial = n2 * fH2 * fW2;
                        // Recompute sampling position from forward-time grid values
                        float gx = fGd[gBase];
                        float gy = fGd[gBase + 1];
                        float px = (gx + 1.0f) * 0.5f * (fW2 - 1);
                        float py = (gy + 1.0f) * 0.5f * (fH2 - 1);
                        // dpx/dgx = (W-1)/2 ; dpy/dgy = (H-1)/2
                        float dPxPerGx = 0.5f * (fW2 - 1);
                        float dPyPerGy = 0.5f * (fH2 - 1);

                        if (fBilinear) {
                            int ix0 = (int) Math.floor(px), iy0 = (int) Math.floor(py);
                            int ix1 = ix0 + 1, iy1 = iy0 + 1;
                            float wx1 = px - ix0, wy1 = py - iy0;
                            float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
                            // raw corners → clamped exactly like forward
                            int[] rawY = {iy0, iy0, iy1, iy1};
                            int[] rawX = {ix0, ix1, ix0, ix1};
                            int[] sy = new int[4], sx = new int[4];
                            for (int k = 0; k < 4; k++) {
                                sy[k] = clampCoord(rawY[k], fH2, padModeName(fPadModeIdx));
                                sx[k] = clampCoord(rawX[k], fW2, padModeName(fPadModeIdx));
                            }
                            // dw/dpx = [-wy0, wy0, -wy1, wy1] ; dw/dpy = [-wx0, -wx1, wx0, wx1]
                            float[] dwdPx = {-wy0, wy0, -wy1, wy1};
                            float[] dwdPy = {-wx0, -wx1, wx0, wx1};
                            for (int c2 = 0; c2 < fC2; c2++) {
                                int outIdx = outSpatial + c2;
                                float gv = g[outIdx];
                                if (gv == 0) continue;
                                float[] xk = new float[4];
                                for (int k = 0; k < 4; k++) {
                                    int yy = sy[k], xx = sx[k];
                                    if (yy >= 0 && yy < fH2 && xx >= 0 && xx < fW2) {
                                        int inIdx = (inSpatial + yy * fW2 + xx) * fC2 + c2;
                                        xk[k] = fXd[inIdx];
                                        dx[inIdx] += gv * fWeights[outIdx][k];
                                    }
                                    // OOB (zeros padding): xk[k] stays 0 — matches both the
                                    // forward skip and the dval/dp formula (see audit A.6).
                                }
                                // dval/dpx = Σ_k dwdPx[k]·xk[k]  (OOB as 0)
                                if (gridNeedsGrad) {
                                    float dValDpx = 0, dValDpy = 0;
                                    for (int k = 0; k < 4; k++) {
                                        dValDpx += dwdPx[k] * xk[k];
                                        dValDpy += dwdPy[k] * xk[k];
                                    }
                                    dGrid[gBase]     += gv * dValDpx * dPxPerGx;
                                    dGrid[gBase + 1] += gv * dValDpy * dPyPerGy;
                                }
                            }
                        } else {
                            // nearest: forward is piecewise-constant in grid → dGrid = 0 a.e.
                            for (int c2 = 0; c2 < fC2; c2++) {
                                int outIdx = outSpatial + c2;
                                float gv = g[outIdx];
                                if (gv == 0) continue;
                                int[] idxs = fIndices[outIdx];
                                int flat = idxs[0];
                                if (flat >= 0 && flat < fH2 * fW2)
                                    dx[(inSpatial + flat) * fC2 + c2] += gv;
                            }
                            // dGrid entries remain 0 — written below for graph consistency
                        }
                    }
                }
            }
            inp.accGradFromPooled(dx, dxSize);
            if (gridNeedsGrad) {
                gridCarrier.accGrad(dGrid);
            }
        };

        // Resolve grid to a gradient carrier (grid may be BatchedDiffTensor/constant).
        RereDiffTensor gridCarrier;
        if (grid instanceof RereDiffTensor grt) {
            gridCarrier = grt;
        } else if (grid instanceof IDiffTensor gidt && gidt.requiresGrad()) {
            RereDiffTensor resolved =
                com.yishape.lab.math.autodiff.impl.DiffTensorUtil.resolveGradCarrier(gidt);
            if (resolved == null) {
                throw new IllegalArgumentException(
                    "gridSample: trainable grid of type " + gidt.getClass().getName()
                    + " has no RereDiffTensor carrier");
            }
            gridCarrier = resolved;
        } else {
            // non-diff grid: placeholder for graph serialization; backward never accGrads it
            gridCarrier = new RereDiffTensor(gd.clone(), gs.clone());
            gridCarrier.setRequiresGrad(false);
        }

        RereDiffTensor result = new RereDiffTensor(y, new int[]{N, outH, outW, C},
            List.of(tensor, gridCarrier), bw, "gridSample");
        result.scalarParam = ScalarParamEncoding.GridSample.packScalarParam(H, W);
        result.scalarParam2 = ScalarParamEncoding.GridSample.packScalarParam2(padModeIdx, modeIdx);
        return result;
    }
    } // end gridSample SISD block

    private static String padModeName(int idx) {
        return switch (idx) {
            case 1 -> "border";
            case 2 -> "reflection";
            default -> "zeros";
        };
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

    { // SISD only (HPC DL 裁撤 2026-10-01：HpcTrapezoidalScan 后端已移除)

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


}
}
