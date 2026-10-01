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
import com.yishape.lab.math.autodiff.graph.ScalarParamEncoding;
import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.gpu.GpuActivation;
import com.yishape.lab.math.compute.gpu.GpuReduce;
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
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorPooling {
    private DiffTensorPooling() { /* utility class */ }

// ==================== Phase 3: Pooling ====================

public static IDiffTensor maxPool2d(RereDiffTensor tensor, int kH, int kW, int stride, int padding) {
    int[] s = tensor.shape();
    if (s.length != 4) throw new IllegalArgumentException("maxPool2d requires 4D input [N,C,H,W], got rank " + s.length);
    int N = s[0], C = s[1], H = s[2], W = s[3];
    int effStride = (stride <= 0) ? kH : stride;
    int outH = (H + 2 * padding - kH) / effStride + 1;
    int outW = (W + 2 * padding - kW) / effStride + 1;
    long outElements = (long) N * C * outH * outW;
    int inElements = (int) tensor.value.totalSize();

    float[] xd = tensor.value.toFloatArray();
    float[] y = new float[(int) outElements];
    int[] argmax = new int[(int) outElements];

    { // SISD only (HPC DL 裁撤 2026-10-01：HpcPool 后端已移除)
        // SISD fallback: im2col-style pooling
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                for (int oh = 0; oh < outH; oh++) {
                    for (int ow = 0; ow < outW; ow++) {
                        int outIdx = ((n * C + c) * outH + oh) * outW + ow;
                        float maxVal = Float.NEGATIVE_INFINITY;
                        int maxPos = -1;
                        for (int kh = 0; kh < kH; kh++) {
                            int hIdx = oh * effStride + kh - padding;
                            if (hIdx < 0 || hIdx >= H) continue;
                            for (int kw = 0; kw < kW; kw++) {
                                int wIdx = ow * effStride + kw - padding;
                                if (wIdx < 0 || wIdx >= W) continue;
                                int inIdx = ((n * C + c) * H + hIdx) * W + wIdx;
                                if (xd[inIdx] > maxVal) {
                                    maxVal = xd[inIdx];
                                    // L12: channel-INNER index (iy*W+ix), matching the Rust
                                    // HPC forward/backward. The previous global flat index
                                    // made mixed fwd/bwd backend pairs misroute or drop
                                    // pooling gradients.
                                    maxPos = hIdx * W + wIdx;
                                }
                            }
                        }
                        y[outIdx] = maxVal;
                        argmax[outIdx] = maxPos;
                    }
                }
            }
        }
    }

    int[] outShape = new int[]{N, C, outH, outW};
    int[] savedArgmax = argmax;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[inElements];
        {
            // SISD fallback — argmax is channel-inner (L12), map back to the global offset.
            int outLen = (int) outElements;
            int hw = H * W;
            for (int i = 0; i < outLen; i++) {
                int maxIdx = savedArgmax[i];
                if (maxIdx >= 0) {
                    int nc = i / (outH * outW); // (n*C+c)
                    dx[nc * hw + maxIdx] += g[i];
                }
            }
        }
        inp.accGrad(dx);
    };
    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor), bw, "maxpool2d");
    // D8: scalarParam / scalarParam2 layout → ScalarParamEncoding.Pooling
    result.scalarParam = ScalarParamEncoding.Pooling.packScalarParam(kH, kW, stride);
    result.scalarParam2 = ScalarParamEncoding.Pooling.packScalarParam2(padding);
    // 6D exportShape lets HPC/GPU backends use actual input dims directly,
    // avoiding incorrect derivation when stride does not divide evenly.
    result.exportShape = new int[]{N, C, H, W, outH, outW};
    return result;
}

/**
 * NHWC max pooling: input [B, H, W, C], output [B, H', W', C].
 * Channels are contiguous — inner loop over C is cache-friendly.
 * Preserves AD graph connection (gradient flows to argmax positions).
 */
public static IDiffTensor maxPool2dNhwc(RereDiffTensor tensor, int kH, int kW, int stride, int padding) {
    int[] s = tensor.shape();
    if (s.length != 4) throw new IllegalArgumentException("maxPool2dNhwc requires 4D [B,H,W,C], got rank " + s.length);
    int B = s[0], H = s[1], W = s[2], C = s[3];
    int effStride = (stride <= 0) ? kH : stride;
    int outH = (H + 2 * padding - kH) / effStride + 1;
    int outW = (W + 2 * padding - kW) / effStride + 1;
    int inElements = (int) tensor.value.totalSize();

    float[] xd = tensor.value.toFloatArray();
    float[] y = new float[B * outH * outW * C];
    int[] argmax = new int[B * outH * outW * C];
    int inWc = W * C; // NHWC row stride

    // SISD NHWC pooling: channels contiguous, inner loop over C
    for (int b = 0; b < B; b++) {
        int inOff = b * H * W * C;
        int outOff = b * outH * outW * C;
        for (int oh = 0; oh < outH; oh++) {
            int inRowStart = oh * effStride - padding;
            for (int ow = 0; ow < outW; ow++) {
                int inColStart = ow * effStride - padding;
                int outSpatial = (oh * outW + ow) * C;
                for (int c = 0; c < C; c++) {
                    float maxVal = Float.NEGATIVE_INFINITY;
                    int maxPos = -1;
                    for (int kh = 0; kh < kH; kh++) {
                        int inRow = inRowStart + kh;
                        if (inRow < 0 || inRow >= H) continue;
                        int inRowOff = inOff + inRow * inWc;
                        for (int kw = 0; kw < kW; kw++) {
                            int inCol = inColStart + kw;
                            if (inCol < 0 || inCol >= W) continue;
                            int flatIdx = inRowOff + inCol * C + c;
                            if (xd[flatIdx] > maxVal) {
                                maxVal = xd[flatIdx];
                                maxPos = flatIdx;
                            }
                        }
                    }
                    y[outOff + outSpatial + c] = maxVal;
                    argmax[outOff + outSpatial + c] = maxPos;
                }
            }
        }
    }

    int[] outShape = new int[]{B, outH, outW, C};
    int[] savedArgmax = argmax;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[inElements];
        int outLen = B * outH * outW * C;
        for (int i = 0; i < outLen; i++) {
            int maxIdx = savedArgmax[i];
            if (maxIdx >= 0) {
                dx[maxIdx] += g[i];
            }
        }
        inp.accGrad(dx);
    };
    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor), bw, "maxpool2d_nhwc");
    result.scalarParam = ScalarParamEncoding.Pooling.packScalarParam(kH, kW, stride);
    result.scalarParam2 = ScalarParamEncoding.Pooling.packScalarParam2(padding);
    result.exportShape = new int[]{B, H, W, C, outH, outW};
    return result;
}

	public static IDiffTensor avgPool2d(RereDiffTensor tensor, int kH, int kW, int stride, int padding) {
	    int[] s = tensor.shape();
	    if (s.length != 4) throw new IllegalArgumentException("avgPool2d requires 4D input [N,C,H,W], got rank " + s.length);
	    int N = s[0], C = s[1], H = s[2], W = s[3];
	    int effStride = (stride <= 0) ? kH : stride;
	    int outH = (H + 2 * padding - kH) / effStride + 1;
	    int outW = (W + 2 * padding - kW) / effStride + 1;
	    long outElements = (long) N * C * outH * outW;
	    int inElements = (int) tensor.value.totalSize();
	    int outLen = (int) outElements;

	    float[] xd = tensor.value.toFloatArray();
	    float[] y = new float[outLen];

	    // Saved for backward SISD fallback. The coordinate ranges are cheap to
	    // fill (O(outLen), no sums), so they are ALWAYS populated: HPC forward
	    // succeeding does not guarantee HPC backward will run later — their size
	    // thresholds differ (forward gates on B*C*H*W, backward on
	    // B*C*outH*outW), and stride>1 pooling can land in the gap, leaving the
	    // SISD backward fallback with null arrays (NPE).
	    final int[] savedCounts = new int[outLen];
	    final int[] savedHStarts = new int[outLen];
	    final int[] savedHEnds = new int[outLen];
	    final int[] savedWStarts = new int[outLen];
	    final int[] savedWEnds = new int[outLen];

    { // SISD only (HPC DL 裁撤 2026-10-01：HpcPool 后端已移除)
	        // SISD forward fallback - compute sums alongside the coordinate ranges
	        for (int n = 0; n < N; n++) {
	            for (int c = 0; c < C; c++) {
	                for (int oh = 0; oh < outH; oh++) {
	                    for (int ow = 0; ow < outW; ow++) {
	                        int outIdx = ((n * C + c) * outH + oh) * outW + ow;
	                        // Compute valid input coordinate ranges (avoids per-element bounds checks)
	                        int hStart = Math.max(oh * effStride - padding, 0);
	                        int hEnd = Math.min(oh * effStride + kH - padding, H);
	                        int wStart = Math.max(ow * effStride - padding, 0);
	                        int wEnd = Math.min(ow * effStride + kW - padding, W);
	                        savedHStarts[outIdx] = hStart;
	                        savedHEnds[outIdx] = hEnd;
	                        savedWStarts[outIdx] = wStart;
	                        savedWEnds[outIdx] = wEnd;
	                        int count = (hEnd - hStart) * (wEnd - wStart);
	                        savedCounts[outIdx] = count;

	                        if (count == 0) { y[outIdx] = 0; continue; }
	                        float sum = 0f;
	                        int base = ((n * C + c) * H);
	                        for (int hi = hStart; hi < hEnd; hi++) {
	                            int rowOff = (base + hi) * W;
	                            for (int wi = wStart; wi < wEnd; wi++) {
	                                sum += xd[rowOff + wi];
	                            }
	                        }
	                        y[outIdx] = sum / count;
	                    }
	                }
	            }
	        }
	    }

	    int[] outShape = new int[]{N, C, outH, outW};
	    Consumer<RereDiffTensor> bw = self -> {
	        RereDiffTensor inp = self.inputs.get(0);
	        float[] g = self.grad;
	        float[] dx = new float[inElements];
        {
	            // SISD fallback — use saved coordinate ranges, no per-element bounds checks
	            final int[] cnts = savedCounts;
	            final int[] hSt = savedHStarts, hEd = savedHEnds;
	            final int[] wSt = savedWStarts, wEd = savedWEnds;
	            for (int n2 = 0; n2 < N; n2++) {
	                for (int c2 = 0; c2 < C; c2++) {
	                    int base = ((n2 * C + c2) * H) * W;
	                    for (int oh2 = 0; oh2 < outH; oh2++) {
	                        for (int ow2 = 0; ow2 < outW; ow2++) {
	                            int outIdx2 = ((n2 * C + c2) * outH + oh2) * outW + ow2;
	                            int cnt = cnts[outIdx2];
	                            if (cnt == 0) continue;
	                            float gradPer = g[outIdx2] / cnt;
	                            int hi0 = hSt[outIdx2], hiE = hEd[outIdx2];
	                            int wi0 = wSt[outIdx2], wiE = wEd[outIdx2];
	                            for (int hi = hi0; hi < hiE; hi++) {
	                                int rowOff = base + hi * W;
	                                for (int wi = wi0; wi < wiE; wi++) {
	                                    dx[rowOff + wi] += gradPer;
	                                }
	                            }
	                        }
	                    }
	                }
	            }
        }
	        inp.accGrad(dx);
	    };
	    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor), bw, "avgpool2d");
	    // scalarParam / scalarParam2 layout → ScalarParamEncoding.Pooling
	    result.scalarParam = ScalarParamEncoding.Pooling.packScalarParam(kH, kW, stride);
	    result.scalarParam2 = ScalarParamEncoding.Pooling.packScalarParam2(padding);
	    // 6D exportShape lets HPC/GPU backends use actual input dims directly,
	    // avoiding incorrect derivation when stride does not divide evenly.
	    result.exportShape = new int[]{N, C, H, W, outH, outW};
	    return result;
	}

public static IDiffTensor adaptiveAvgPool2d(RereDiffTensor tensor, int outH, int outW) {
    int[] s = tensor.shape();
    if (s.length < 3) throw new IllegalArgumentException("adaptiveAvgPool2d requires rank >= 3, got " + s.length);
    int N, C, H, W;
    if (s.length == 3) { N = 1; C = s[0]; H = s[1]; W = s[2]; }
    else if (s.length == 4) { N = s[0]; C = s[1]; H = s[2]; W = s[3]; }
    else { N = 1; for (int i = 0; i < s.length - 3; i++) N *= s[i]; C = s[s.length - 3]; H = s[s.length - 2]; W = s[s.length - 1]; }

    // Each output position (oh, ow) maps to a contiguous block in input space
    float[] xd = tensor.value.toFloatArray();
    float[] y = new float[N * C * outH * outW];
    // Save start/end indices for backward (SISD fallback).
    // L13: PyTorch/Rust adaptive-pool windows are floor(start) .. ceil(end) — the previous
    // floor/floor pair dropped tail pixels and disagreed with the HPC backend on any
    // H/outH that does not divide evenly (ResNet tails etc.).
    int[] startH = new int[outH];
    int[] endH = new int[outH];
    int[] startW = new int[outW];
    int[] endW = new int[outW];
    for (int oh = 0; oh < outH; oh++) {
        startH[oh] = (int) Math.floor((double) oh * H / outH);
        endH[oh] = (int) Math.ceil((double) (oh + 1) * H / outH);
    }
    for (int ow = 0; ow < outW; ow++) {
        startW[ow] = (int) Math.floor((double) ow * W / outW);
        endW[ow] = (int) Math.ceil((double) (ow + 1) * W / outW);
    }

    { // SISD only (HPC DL 裁撤 2026-10-01：HpcPool 后端已移除)
        // SISD fallback
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                for (int oh = 0; oh < outH; oh++) {
                    int hStart = startH[oh], hEnd = endH[oh];
                    for (int ow = 0; ow < outW; ow++) {
                        int wStart = startW[ow], wEnd = endW[ow];
                        float sum = 0f;
                        int cnt = 0;
                        for (int h = hStart; h < hEnd; h++) {
                            for (int w = wStart; w < wEnd; w++) {
                                sum += xd[((n * C + c) * H + h) * W + w];
                                cnt++;
                            }
                        }
                        y[((n * C + c) * outH + oh) * outW + ow] = (cnt > 0) ? sum / cnt : 0f;
                    }
                }
            }
        }
    }

    int[] outShape = (s.length == 4) ? new int[]{N, C, outH, outW}
        : (s.length == 3) ? new int[]{C, outH, outW} : buildOutShape(s, N, C, outH, outW);
    int[] savedStartH = startH, savedEndH = endH, savedStartW = startW, savedEndW = endW;
    int fH = H, fW = W, fOutH = outH, fOutW = outW, fN = N, fC = C;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[(int) inp.value.totalSize()];
        {
            // SISD fallback
            for (int n2 = 0; n2 < fN; n2++) {
                for (int c2 = 0; c2 < fC; c2++) {
                    for (int oh2 = 0; oh2 < fOutH; oh2++) {
                        int hStart2 = savedStartH[oh2], hEnd2 = savedEndH[oh2];
                        for (int ow2 = 0; ow2 < fOutW; ow2++) {
                            int wStart2 = savedStartW[ow2], wEnd2 = savedEndW[ow2];
                            float gradVal = g[((n2 * fC + c2) * fOutH + oh2) * fOutW + ow2];
                            float pixelCnt = (hEnd2 - hStart2) * (wEnd2 - wStart2);
                            if (pixelCnt == 0) continue;
                            float perPixel = gradVal / pixelCnt;
                            for (int h2 = hStart2; h2 < hEnd2; h2++) {
                                for (int w2 = wStart2; w2 < wEnd2; w2++) {
                                    dx[((n2 * fC + c2) * fH + h2) * fW + w2] += perPixel;
                                }
                            }
                        }
                    }
                }
            }
        }
        inp.accGrad(dx);
    };
    RereDiffTensor result = new RereDiffTensor(y, outShape, List.of(tensor), bw, "adaptiveAvgPool2d");
    result.scalarParam = H;
    result.scalarParam2 = W;
    return result;
}

public static IDiffTensor oneHot(RereDiffTensor tensor, int numClasses) {
    // Decompose into scatter: create zero tensor, scatter 1 at class indices
    int[] s = tensor.shape();
    long n = tensor.value.totalSize();
    int[] outShape = new int[s.length + 1];
    System.arraycopy(s, 0, outShape, 0, s.length);
    outShape[s.length] = numClasses;
    // Create zero tensor of output shape
    float[] y = new float[(int) (n * numClasses)];
    float[] xd = tensor.value.toFloatArray();
    int classStride = 1;
    for (int i = 0; i < n; i++) {
        int cls = (int) Math.round(xd[i]);
        if (cls >= 0 && cls < numClasses) {
            y[i * numClasses + cls] = 1.0f;
        }
    }
    if (!tensor.requiresGrad) return tensor.toNonDiff(new RereFloatTensor(y, outShape));
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float[] g = self.grad;
        float[] dx = new float[(int) inp.value.totalSize()];
        for (int i = 0; i < n; i++) {
            int cls = (int) Math.round(xd[i]);
            if (cls >= 0 && cls < numClasses) {
                dx[i] = g[i * numClasses + cls];
            }
        }
        inp.accGrad(dx);
    };
    return new RereDiffTensor(y, outShape, List.of(tensor), bw, "oneHot");
}

/** Build output shape for adaptiveAvgPool2d with non-standard input rank. */
private static int[] buildOutShape(int[] inShape, int N, int C, int outH, int outW) {
    if (inShape.length <= 3) return new int[]{C, outH, outW};
    int prefixRank = inShape.length - 3;
    int prefix = 1;
    for (int i = 0; i < prefixRank; i++) prefix *= inShape[i];
    if (prefix != N) throw new IllegalStateException("Shape mismatch");
    int[] out = new int[inShape.length];
    for (int i = 0; i < prefixRank; i++) out[i] = inShape[i];
    out[prefixRank] = C;
    out[prefixRank + 1] = outH;
    out[prefixRank + 2] = outW;
    return out;
}

}
