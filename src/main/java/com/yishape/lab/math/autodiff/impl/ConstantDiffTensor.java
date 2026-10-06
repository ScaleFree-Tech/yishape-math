package com.yishape.lab.math.autodiff.impl;

import java.util.List;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.tensor.IDoubleTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;

/**
 * Zero-overhead non-differentiable tensor wrapping a {@link RereFloatTensor}.
 * All ops delegate to the underlying value; {@link #backward()} is a no-op.
 * Used by {@link RereDiffTensor#toNonDiff} to avoid allocating full graph nodes
 * during eval/inference.
 */

public final class ConstantDiffTensor implements IDiffTensor {
    final RereFloatTensor value;

    public ConstantDiffTensor(RereFloatTensor value) { this.value = value; }

    // Shape delegation
    @Override public int rank() { return value.rank(); }
    @Override public int[] shape() { return value.shape(); }
    @Override public int dim(int axis) { return value.dim(axis); }
    @Override public long totalSize() { return value.totalSize(); }
    @Override public int[] strides() { return value.strides(); }
    @Override public int stride(int axis) { return value.stride(axis); }
    @Override public int offset() { return value.offset(); }
    @Override public boolean isContiguous() { return value.isContiguous(); }
    @Override public float item() { return value.item(); }
    @Override public float get(int... indices) { return value.get(indices); }
    @Override public IFloatTensor set(float val, int... indices) { value.set(val, indices); return this; }
    @Override public IFloatTensor fill(float val) { value.fill(val); return this; }
    @Override public IFloatTensor copy() { return new RereFloatTensor(value.toFloatArray(), shape()); }
    @Override public float[] toFloatArray() { return value.toFloatArray(); }
    @Override public IDoubleTensor toDoubleTensor() { return value.toDoubleTensor(); }
    @Override public IFloatMatrix toMatrix() { return value.toMatrix(); }
    @Override public IFloatVector toVector() { return value.toVector(); }
    @Override public IFloatVector toVectorCopy() { return value.toVectorCopy(); }

    // Non-diff ops delegate to value, wrap result.
    // H8: when the OTHER operand requires gradients, do NOT detach it — delegate through
    // a non-diff carrier so the diff path builds backward edges to that operand.
    @Override public IDiffTensor add(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().add(other);
        return wrap(value.add(detachOther(other)));
    }
    @Override public IDiffTensor sub(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().sub(other);
        return wrap(value.sub(detachOther(other)));
    }
    @Override public IDiffTensor mul(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().mul(other);
        return wrap(value.mul(detachOther(other)));
    }
    @Override public IDiffTensor div(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().div(other);
        return wrap(value.div(detachOther(other)));
    }
    @Override public IDiffTensor add(float scalar) { return wrap(value.add(scalar)); }
    @Override public IDiffTensor sub(float scalar) { return wrap(value.sub(scalar)); }
    @Override public IDiffTensor mul(float scalar) { return wrap(value.mul(scalar)); }
    @Override public IDiffTensor div(float scalar) { return wrap(value.div(scalar)); }
    @Override public IDiffTensor neg() { return wrap(value.neg()); }
    @Override public IDiffTensor abs() { return wrap(value.abs()); }
    @Override public IDiffTensor sign() { return wrap(value.sign()); }
    @Override public IDiffTensor ceil() { return wrap(value.ceil()); }
    @Override public IDiffTensor floor() { return wrap(value.floor()); }
    @Override public IDiffTensor round() { return wrap(value.round()); }
    @Override public IDiffTensor erf() { return wrap(value.erf()); }
    @Override public IDiffTensor sqrt() { return wrap(value.sqrt()); }
    @Override public IDiffTensor exp() { return wrap(value.exp()); }
    @Override public IDiffTensor log() { return wrap(value.log()); }
    @Override public IDiffTensor sigmoid() { return wrap(value.sigmoid()); }
    @Override public IDiffTensor relu() { return wrap(value.relu()); }
    @Override public IDiffTensor square() { return wrap(value.square()); }
    @Override public IDiffTensor pow(float n) { return wrap(value.pow(n)); }
    @Override public IDiffTensor clamp(float min, float max) { return wrap(value.clamp(min, max)); }
    @Override public IDiffTensor sin() { return wrap(value.sin()); }
    @Override public IDiffTensor cos() { return wrap(value.cos()); }
    @Override public IDiffTensor tan() { return wrap(value.tan()); }
    @Override public IDiffTensor tanh() { return wrap(value.tanh()); }
    @Override public IDiffTensor silu() { return wrap(value.silu()); }
    @Override public IDiffTensor gelu() { return wrap(value.gelu()); }
    @Override public IDiffTensor softplus(float beta) { return wrap(value.softplus(beta)); }
    @Override public IDiffTensor mish() { return wrap(value.mish()); }
    @Override public IDiffTensor elu(float alpha) { return wrap(value.elu(alpha)); }
    @Override public IDiffTensor leakyRelu(float alpha) { return wrap(value.leakyRelu(alpha)); }
    @Override public IDiffTensor selu() { return wrap(value.selu()); }
    @Override public IDiffTensor hardtanh(float minVal, float maxVal) { return wrap(value.hardtanh(minVal, maxVal)); }
    @Override public IDiffTensor rsub(float scalar) { return wrap(value.neg().add(scalar)); }
    @Override public IDiffTensor rdiv(float scalar) { return wrap(value.pow(-1).mul(scalar)); }
    @Override public IDiffTensor reciprocal() { return wrap(value.pow(-1)); }
    @Override public IDiffTensor dropout(float p) { return this; }
    @Override public IDiffTensor sum(int dim, boolean keepdim) { return wrap(value.sum(dim, keepdim)); }
    @Override public IDiffTensor mean(int dim, boolean keepdim) { return wrap(value.mean(dim, keepdim)); }
    @Override public IDiffTensor max(int dim, boolean keepdim) { return wrap(value.max(dim, keepdim)); }
    @Override public IDiffTensor min(int dim, boolean keepdim) { return wrap(value.min(dim, keepdim)); }
    @Override public IDiffTensor prod(int dim, boolean keepdim) { return wrap(value.prod(dim, keepdim)); }
    @Override public IDiffTensor cumsum(int dim) { return wrap(value.cumsum(dim)); }
    @Override public IDiffTensor cumprod(int dim) { return wrap(value.cumprod(dim)); }
    @Override public IDiffTensor argmax(int dim) { return wrap(value.argmax(dim)); }
    @Override public IDiffTensor argmin(int dim) { return wrap(value.argmin(dim)); }
    @Override public IDiffTensor std(int dim, boolean keepdim) { return wrap(value.std(dim, keepdim)); }
    @Override public IDiffTensor var(int dim, boolean keepdim) { return wrap(value.var(dim, keepdim)); }
    @Override public IDiffTensor logSumExp(int dim, boolean keepdim) {
        int d = (dim < 0 ? dim + value.rank() : dim);
        float[] vals = value.toFloatArray();
        int[] s = shape();
        int outer = 1;
        for (int i = 0; i < d; i++) outer *= s[i];
        int reduce = s[d];
        int inner = 1;
        for (int i = d + 1; i < rank(); i++) inner *= s[i];
        float[] result = new float[outer * inner];
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                float max = vals[o * reduce * inner + i];
                for (int r = 1; r < reduce; r++) {
                    float v = vals[(o * reduce + r) * inner + i];
                    if (v > max) max = v;
                }
                float sumExp = 0;
                for (int r = 0; r < reduce; r++) {
                    sumExp += Math.exp(vals[(o * reduce + r) * inner + i] - max);
                }
                result[o * inner + i] = (float)(Math.log(sumExp + 1e-15) + max);
            }
        }
        int[] reducedShape = new int[s.length];
        System.arraycopy(s, 0, reducedShape, 0, s.length);
        reducedShape[d] = keepdim ? 1 : 0;
        if (!keepdim) {
            int[] trimmed = new int[s.length - 1];
            int pos = 0;
            for (int j = 0; j < s.length; j++) if (j != d) trimmed[pos++] = reducedShape[j];
            reducedShape = trimmed;
        } else {
            reducedShape[d] = 1;
        }
        return wrap(new RereFloatTensor(result, reducedShape));
    }
    @Override public IDiffTensor softmax(int dim) { return wrap(value.softmax(dim)); }
    @Override public IDiffTensor logSoftmax(int dim) { return wrap(value.logSoftmax(dim)); }
    @Override public IDiffTensor softmaxCrossEntropy(IFloatTensor labels, int dim) {
        int d = (dim < 0 ? dim + value.rank() : dim);
        IFloatTensor sm = value.softmax(d);
        float[] smData = sm.toFloatArray();
        float[] lbData = labels.toFloatArray();
        float totalLoss = 0;
        for (int i = 0; i < smData.length; i++) totalLoss += -lbData[i] * (float)Math.log(smData[i]);
        int totalSamples = smData.length / value.dim(d);
        return wrap(new RereFloatTensor(new float[]{totalLoss / totalSamples}, new int[]{1}));
    }
    @Override public IDiffTensor softmaxCrossEntropySparse(int[] labels, int dim) {
        int d = (dim < 0 ? dim + value.rank() : dim);
        IFloatTensor sm = value.softmax(d);
        float[] smData = sm.toFloatArray();
        int outer = 1;
        for (int i = 0; i < d; i++) outer *= value.dim(i);
        int C = value.dim(d);
        int inner = 1;
        for (int i = d + 1; i < value.rank(); i++) inner *= value.dim(i);
        float totalLoss = 0;
        for (int o = 0; o < outer; o++) {
            for (int in = 0; in < inner; in++) {
                int t = labels[o * inner + in];
                int idx = (o * C + t) * inner + in;
                totalLoss += -(float)Math.log(Math.max(smData[idx], 1e-30f));
            }
        }
        int totalSamples = outer * inner;
        return wrap(new RereFloatTensor(new float[]{totalLoss / totalSamples}, new int[]{1}));
    }
    @Override public IDiffTensor conv2d(IDiffTensor weight, IDiffTensor bias,
            int stride, int padding, int dilation) {
        throw new UnsupportedOperationException("conv2d is not available on constant tensors");
    }
    @Override public IDiffTensor[] lstmCell(IDiffTensor x, IDiffTensor hPrev, IDiffTensor cPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        throw new UnsupportedOperationException("lstmCell not available on constant tensors");
    }
    @Override public IDiffTensor gruCell(IDiffTensor x, IDiffTensor hPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        throw new UnsupportedOperationException("gruCell not available on constant tensors");
    }
    @Override public IDiffTensor groupNorm(int numGroups, IDiffTensor gamma, IDiffTensor beta, float eps) {
        return computeGroupNorm(numGroups, gamma, beta, eps);
    }
    @Override public IDiffTensor flip(int... dims) {
        int[] s = shape();
        float[] xd = value.toFloatArray();
        float[] y = new float[xd.length];
        int[] fd = new int[dims.length];
        for (int i = 0; i < dims.length; i++) fd[i] = (dims[i] < 0 ? dims[i] + value.rank() : dims[i]);
        long n = value.totalSize();
        for (long flatIdx = 0; flatIdx < n; flatIdx++) {
            long dstIdx = 0, srcIdx = flatIdx, stride = 1;
            for (int d2 = value.rank() - 1; d2 >= 0; d2--) {
                long coord = srcIdx % s[d2]; srcIdx /= s[d2];
                boolean match = false;
                for (int f : fd) { if (f == d2) { match = true; break; } }
                if (match) coord = s[d2] - 1 - coord;
                dstIdx += coord * stride;
                stride *= s[d2];
            }
            y[(int) dstIdx] = xd[(int) flatIdx];
        }
        return wrap(new RereFloatTensor(y, s));
    }
    @Override public IDiffTensor roll(int[] shifts, int[] dims) {
        IFloatTensor result = value;
        for (int i = 0; i < shifts.length; i++) {
            int d = (dims[i] < 0 ? dims[i] + value.rank() : dims[i]);
            int dimSize = value.dim(d);
            int shift = ((shifts[i] % dimSize) + dimSize) % dimSize;
            if (shift == 0) continue;
            IFloatTensor[] parts = { result.narrow(d, dimSize - shift, shift),
                                      result.narrow(d, 0, dimSize - shift) };
            result = parts[0].cat(d, parts[1]);
        }
        return wrap(result);
    }
    @Override public IDiffTensor repeatInterleave(int repeats, int dim) {
        int d = (dim < 0 ? dim + value.rank() : dim);
        int dimSize = value.dim(d);
        float[] idxData = new float[dimSize * repeats];
        for (int i = 0; i < dimSize; i++) {
            for (int r = 0; r < repeats; r++) idxData[i * repeats + r] = i;
        }
        return wrap(value.indexSelect(d, new RereFloatTensor(idxData, new int[]{dimSize * repeats})));
    }
    @Override public IDiffTensor smoothL1Loss(IDiffTensor target, float beta) {
        float[] xd = value.toFloatArray();
        float[] td = target.toFloatArray();
        float total = 0;
        float halfBeta = 0.5f * beta;
        for (int i = 0; i < xd.length; i++) {
            float d = Math.abs(xd[i] - td[i]);
            total += (d <= beta) ? 0.5f * d * d / beta : d - halfBeta;
        }
        return wrap(new RereFloatTensor(new float[]{total / xd.length}, new int[]{1}));
    }
    @Override public IDiffTensor bceLoss(IDiffTensor target) {
        float[] xd = value.toFloatArray();
        float[] td = target.toFloatArray();
        float total = 0;
        final float eps = 1e-7f;
        for (int i = 0; i < xd.length; i++) {
            float p = Math.max(eps, Math.min(1.0f - eps, xd[i]));
            float y = td[i];
            total += -y * (float)Math.log(p) - (1.0f - y) * (float)Math.log(1.0f - p);
        }
        return wrap(new RereFloatTensor(new float[]{total / xd.length}, new int[]{1}));
    }
    @Override public IDiffTensor focalLoss(IDiffTensor target, float alpha, float gamma) {
        float[] xd = value.toFloatArray();
        float[] td = target.toFloatArray();
        float total = 0;
        final float eps = 1e-7f;
        float oma = 1.0f - alpha;
        for (int i = 0; i < xd.length; i++) {
            float p = Math.max(eps, Math.min(1.0f - eps, xd[i]));
            float y = td[i];
            float pT = (y > 0.5f) ? p : 1.0f - p;
            float aT = (y > 0.5f) ? alpha : oma;
            total += aT * (float)Math.pow(1.0f - pT, gamma) * (-(float)Math.log(pT));
        }
        return wrap(new RereFloatTensor(new float[]{total / xd.length}, new int[]{1}));
    }
    @Override public IDiffTensor diceLoss(IDiffTensor target, float smooth) {
        float[] xd = value.toFloatArray();
        float[] td = target.toFloatArray();
        float I = 0, Sp = 0, St = 0;
        for (int i = 0; i < xd.length; i++) {
            I += xd[i] * td[i];
            Sp += xd[i];
            St += td[i];
        }
        float denom = Sp + St + smooth;
        float dice = (2.0f * I + smooth) / denom;
        return wrap(new RereFloatTensor(new float[]{1.0f - dice}, new int[]{1}));
    }
    @Override public IDiffTensor nllLoss(IDiffTensor target, int classDim) {
        int d = (classDim < 0 ? classDim + value.rank() : classDim);
        IFloatTensor gathered = value.gather(d, target);
        float total = 0;
        float[] gd = gathered.toFloatArray();
        for (float v : gd) total += v;
        return wrap(new RereFloatTensor(new float[]{-total / gd.length}, new int[]{1}));
    }
    @Override public IDiffTensor maxPool2d(int kH, int kW, int stride, int padding) {
        throw new UnsupportedOperationException("maxPool2d is not available on constant tensors");
    }
    /**
     * @deprecated {@link #maxPool2d} is NHWC-native now; kept as an alias.
     */
    @Deprecated
    @Override public IDiffTensor maxPool2dNhwc(int kH, int kW, int stride, int padding) {
        throw new UnsupportedOperationException("maxPool2dNhwc is not available on constant tensors");
    }
    @Override public IDiffTensor avgPool2d(int kH, int kW, int stride, int padding) {
        throw new UnsupportedOperationException("avgPool2d is not available on constant tensors");
    }
    /** NHWC-native: input [N,H,W,C] (or [H,W,C], or [B1,...,H,W,C]) → [N,outH,outW,C]. */
    @Override public IDiffTensor adaptiveAvgPool2d(int outH, int outW) {
        int[] s = shape();
        int rank = value.rank();
        int N, H, W, C;
        if (rank == 3) { N = 1; H = s[0]; W = s[1]; C = s[2]; }
        else if (rank == 4) { N = s[0]; H = s[1]; W = s[2]; C = s[3]; }
        else { N = 1; for (int i = 0; i < rank - 3; i++) N *= s[i]; H = s[rank - 3]; W = s[rank - 2]; C = s[rank - 1]; }
        float[] xd = value.toFloatArray();
        float[] y = new float[N * outH * outW * C];
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < outH; oh++) {
                // L13 window math aligned with DiffTensorPooling: floor(start)..ceil(end)
                int hStart = (int) Math.floor((double) oh * H / outH);
                int hEnd = (int) Math.ceil((double) (oh + 1) * H / outH);
                for (int ow = 0; ow < outW; ow++) {
                    int wStart = (int) Math.floor((double) ow * W / outW);
                    int wEnd = (int) Math.ceil((double) (ow + 1) * W / outW);
                    int outSpatial = ((n * outH + oh) * outW + ow) * C;
                    int cnt = (hEnd - hStart) * (wEnd - wStart);
                    for (int c = 0; c < C; c++) {
                        float sum = 0;
                        for (int h = hStart; h < hEnd; h++) {
                            int rowOff = (n * H + h) * W * C;
                            for (int w = wStart; w < wEnd; w++) sum += xd[rowOff + w * C + c];
                        }
                        y[outSpatial + c] = (cnt > 0) ? sum / cnt : 0f;
                    }
                }
            }
        }
        // Build output shape preserving all leading batch dimensions (NHWC)
        int[] outShape;
        if (rank == 4) {
            outShape = new int[]{N, outH, outW, C};
        } else if (rank == 3) {
            outShape = new int[]{outH, outW, C};
        } else {
            // rank > 4: preserve leading dims [B1,...,Bn, outH, outW, C]
            int leadingDims = rank - 3;
            outShape = new int[rank];
            System.arraycopy(s, 0, outShape, 0, leadingDims);
            outShape[leadingDims] = outH;
            outShape[leadingDims + 1] = outW;
            outShape[leadingDims + 2] = C;
        }
        return wrap(new RereFloatTensor(y, outShape));
    }
    @Override public IDiffTensor oneHot(int numClasses) {
        int[] s = shape();
        int[] outShape = new int[s.length + 1];
        System.arraycopy(s, 0, outShape, 0, s.length);
        outShape[s.length] = numClasses;
        long n = value.totalSize();
        float[] y = new float[(int) (n * numClasses)];
        float[] xd = value.toFloatArray();
        for (int i = 0; i < n; i++) {
            int cls = (int) Math.round(xd[i]);
            if (cls >= 0 && cls < numClasses) y[i * numClasses + cls] = 1.0f;
        }
        return wrap(new RereFloatTensor(y, outShape));
    }
    @Override public IDiffTensor instanceNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        return computeInstanceNorm(gamma, beta, eps);
    }
    @Override public IDiffTensor diagEmbed(int offset, int dim1, int dim2) {
        int[] s = shape();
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

        long outer = value.totalSize() / D;
        float[] xd = value.toFloatArray();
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
        return wrap(new RereFloatTensor(y, outShape));
    }

    @Override public IDiffTensor dropout2d(float p) {
        if (p <= 0) return this;
        int[] s = shape();
        int rank = value.rank();
        // NHWC semantics (mirrors DiffTensorExtOps.dropout2d): one Bernoulli draw per
        // (batch, channel) covering ALL spatial cells of that channel. Channel axis is
        // the LAST dim; batch is the first dim; middle dims are spatial.
        int N = (rank >= 2) ? s[0] : 1;
        int C = s[rank - 1];
        float[] xd = value.toFloatArray();
        float[] y = new float[xd.length];
        float scale = 1.0f / (1.0f - p);
        int spatial = xd.length / (N * C);
        java.util.Random rng = new java.util.Random();
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                float m = (rng.nextFloat() >= p) ? scale : 0;
                for (int sp = 0; sp < spatial; sp++) {
                    int idx = (n * spatial + sp) * C + c;
                    y[idx] = xd[idx] * m;
                }
            }
        }
        return wrap(new RereFloatTensor(y, s));
    }
    @Override public IDiffTensor depthwiseConv1d(IDiffTensor weight, int stride, int padding) {
        throw new UnsupportedOperationException("depthwiseConv1d is not available on constant tensors");
    }
    @Override public IDiffTensor interpolate(float scaleFactor, String mode) {
        throw new UnsupportedOperationException("interpolate is not available on constant tensors");
    }
    @Override public IDiffTensor logDet() {
        int[] s = shape();
        if (s.length != 2 || s[0] != s[1])
            throw new UnsupportedOperationException("logDet on constant tensor requires square 2D");
        float[] xd = value.toFloatArray();
        int n = s[0];
        double logDet;
        try {
            IFloatMatrix A = Linalg.fromArray(xd, n, n);
            double det = A.det();
            logDet = Math.log(Math.abs(det));
        } catch (Exception e) {
            logDet = Double.NEGATIVE_INFINITY;
        }
        return wrap(new RereFloatTensor(new float[]{(float) logDet}, 1));
    }
    @Override public IDiffTensor[] slogDet() {
        int[] s = shape();
        if (s.length != 2 || s[0] != s[1])
            throw new UnsupportedOperationException("slogDet on constant tensor requires square 2D");
        float[] xd = value.toFloatArray();
        int n = s[0];
        IFloatMatrix A = Linalg.fromArray(xd, n, n);
        var slogResult = A.slogdet();
        IDiffTensor signT = wrap(new RereFloatTensor(new float[]{(float) slogResult.getFirst().doubleValue()}, 1));
        IDiffTensor ldT = wrap(new RereFloatTensor(new float[]{(float) slogResult.getSecond().doubleValue()}, 1));
        return new IDiffTensor[]{signT, ldT};
    }
    @Override public IDiffTensor nuclearNorm() {
        // Constant tensor path: SVD is expensive, just compute Frobenius-like bound
        float[] xd = value.toFloatArray();
        if (value.rank() == 2) {
            IFloatMatrix A = Linalg.fromArray(xd, value.dim(0), value.dim(1));
            var svdResult = A.svd();
            var sVec = svdResult.getSecond();
            float sum = 0;
            for (int i = 0; i < sVec.length(); i++) sum += sVec.get(i);
            return wrap(new RereFloatTensor(new float[]{sum}, 1));
        }
        throw new UnsupportedOperationException("nuclearNorm on constant tensor requires 2D matrix");
    }
    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths) {
        throw new UnsupportedOperationException("ctcLoss is not available on constant tensors");
    }
    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths, int blank) {
        throw new UnsupportedOperationException("ctcLoss is not available on constant tensors");
    }
    @Override public IDiffTensor cross(IDiffTensor other) {
        // SISD: constant-tensor cross product
        int[] sA = shape();
        int[] sB = other.shape();
        if (sA[sA.length - 1] != 3 || sB[sB.length - 1] != 3) {
            throw new IllegalArgumentException("cross requires last dim = 3");
        }
        int[] bcShape = TensorShape.broadcastShape(sA, sB);
        long outSize = 1;
        for (int d : bcShape) outSize *= d;
        float[] aData = value.toFloatArray();
        float[] bData = other.toFloatArray();
        float[] y = new float[(int) outSize];
        long numTriplets = outSize / 3;
        for (long t = 0; t < numTriplets; t++) {
            long flatIdx = t * 3;
            int[] bcIdx = DiffTensorUtil.unlinearizeInt((int) flatIdx, bcShape);
            int ai = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, sA, bcShape);
            int bi = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, sB, bcShape);
            int aBase = (ai / 3) * 3, bBase = (bi / 3) * 3;
            float a0 = aData[aBase], a1 = aData[aBase + 1], a2 = aData[aBase + 2];
            float b0 = bData[bBase], b1 = bData[bBase + 1], b2 = bData[bBase + 2];
            y[(int) flatIdx]     = a1 * b2 - a2 * b1;
            y[(int) flatIdx + 1] = a2 * b0 - a0 * b2;
            y[(int) flatIdx + 2] = a0 * b1 - a1 * b0;
        }
        return wrap(new RereFloatTensor(y, bcShape));
    }
    @Override public IDiffTensor gridSample(IDiffTensor grid, String mode, String paddingMode) {
        // SISD fallback for constant grid_sample — NHWC-native (mirrors
        // DiffTensorSpatial.gridSample): input/output [N, H, W, C], channel axis LAST;
        // grid keeps [N, outH, outW, 2] with the (x, y) convention. No layout conversion.
        int[] s = shape();
        int N = s[0], H = s[1], W = s[2], C = s[3];
        int[] gs = grid.shape();
        int outH = gs[1], outW = gs[2];
        float[] xd = value.toFloatArray();
        float[] gd = grid.toFloatArray();
        float[] y = new float[N * outH * outW * C];
        boolean bilinear = "bilinear".equals(mode);
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    float gx = gd[((n * outH + oh) * outW + ow) * 2];
                    float gy = gd[((n * outH + oh) * outW + ow) * 2 + 1];
                    float px = (gx + 1.0f) * 0.5f * (W - 1);
                    float py = (gy + 1.0f) * 0.5f * (H - 1);
                    int outSpatial = (n * outH * outW + oh * outW + ow) * C;
                    int inSpatial = n * H * W;
                    if (bilinear) {
                        int ix0 = (int) Math.floor(px), iy0 = (int) Math.floor(py);
                        int ix1 = ix0 + 1, iy1 = iy0 + 1;
                        float wx1 = px - ix0, wy1 = py - iy0;
                        float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
                        for (int c = 0; c < C; c++) {
                            float val = 0;
                            val += sampleBorder(xd, inSpatial, C, c, H, W, iy0, ix0, paddingMode) * wx0 * wy0;
                            val += sampleBorder(xd, inSpatial, C, c, H, W, iy0, ix1, paddingMode) * wx1 * wy0;
                            val += sampleBorder(xd, inSpatial, C, c, H, W, iy1, ix0, paddingMode) * wx0 * wy1;
                            val += sampleBorder(xd, inSpatial, C, c, H, W, iy1, ix1, paddingMode) * wx1 * wy1;
                            y[outSpatial + c] = val;
                        }
                    } else {
                        int ix = (int) Math.round(px), iy = (int) Math.round(py);
                        for (int c = 0; c < C; c++) {
                            y[outSpatial + c] =
                                sampleBorder(xd, inSpatial, C, c, H, W, iy, ix, paddingMode);
                        }
                    }
                }
            }
        }
        return wrap(new RereFloatTensor(y, new int[]{N, outH, outW, C}));
    }
    private static float sampleBorder(float[] data, int inSpatial, int C, int c, int H, int W, int y, int x, String pad) {
        int cy = switch (pad) {
            case "border" -> Math.clamp(y, 0, H - 1);
            case "reflection" -> { int r = Math.abs(y) % (2 * H); yield r >= H ? 2 * H - 1 - r : r; }
            default -> y;
        };
        int cx = switch (pad) {
            case "border" -> Math.clamp(x, 0, W - 1);
            case "reflection" -> { int r = Math.abs(x) % (2 * W); yield r >= W ? 2 * W - 1 - r : r; }
            default -> x;
        };
        if (cy < 0 || cy >= H || cx < 0 || cx >= W) return 0;
        // NHWC: channel-c cell = (sampleSpatial + cy*W + cx)*C + c
        return data[(inSpatial + cy * W + cx) * C + c];
    }
    @Override public IDiffTensor trapezoidalScan(IDiffTensor delta, IDiffTensor A, IDiffTensor B,
                                                  IDiffTensor C, IDiffTensor D) {
        throw new UnsupportedOperationException("trapezoidalScan is not available on constant tensors");
    }
    @Override public IDiffTensor embedding(IDiffTensor indices) {
        int[] idxShape = indices.shape();
        int embeddingDim = value.dim(value.rank() - 1);
        IFloatTensor flatIdx = indices.reshape((int) indices.totalSize());
        IFloatTensor gathered = value.indexSelect(0, flatIdx);
        int[] outShape = new int[idxShape.length + 1];
        System.arraycopy(idxShape, 0, outShape, 0, idxShape.length);
        outShape[idxShape.length] = embeddingDim;
        return wrap(gathered.reshape(outShape));
    }
    @Override public IDiffTensor rope(int dim, int maxLen, float base) {
        float[] xd = value.toFloatArray();
        int headDim = value.dim(value.rank() - 1);
        long totalSize = value.totalSize();
        int seqLen = (int) (totalSize / headDim);
        int numPairs = headDim / 2;
        float[] y = new float[xd.length];
        for (int pos = 0; pos < seqLen; pos++) {
            int baseOff = pos * headDim;
            for (int i = 0; i < numPairs; i++) {
                float theta = pos / (float)Math.pow(base, 2.0 * i / dim);
                float c = (float)Math.cos(theta), s = (float)Math.sin(theta);
                int idx2i = baseOff + 2 * i, idx2i1 = idx2i + 1;
                float x1 = xd[idx2i], x2 = xd[idx2i1];
                y[idx2i] = x1 * c - x2 * s;
                y[idx2i1] = x1 * s + x2 * c;
            }
        }
        return wrap(new RereFloatTensor(y, shape()));
    }
    @Override public IDiffTensor scaledDotProductAttention(IDiffTensor key, IDiffTensor vTensor,
            IDiffTensor mask, float dropout) {
        throw new UnsupportedOperationException("scaledDotProductAttention is not available on constant tensors");
    }
    @Override public IDiffTensor layerNorm(IDiffTensor gamma, IDiffTensor beta, float eps) { return computeNorm(gamma, beta, eps, true); }
    @Override public IDiffTensor batchNorm(IDiffTensor gamma, IDiffTensor beta, float eps) { return computeNorm(gamma, beta, eps, false); }
    @Override public IDiffTensor rmsNorm(IDiffTensor gamma, float eps) {
        int features = value.dim(value.rank() - 1);
        long totalSize = value.totalSize();
        int batch = (int) (totalSize / features);
        float[] xd = value.toFloatArray();
        float[] gd = gamma.toFloatArray();
        float[] y = new float[(int) totalSize];
        for (int p = 0; p < batch; p++) {
            int off = p * features;
            float sumSq = 0;
            for (int j = 0; j < features; j++) sumSq += xd[off + j] * xd[off + j];
            float invRms = 1.0f / (float)Math.sqrt(sumSq / features + eps);
            for (int j = 0; j < features; j++) {
                y[off + j] = xd[off + j] * invRms * gd[j];
            }
        }
        return wrap(new RereFloatTensor(y, shape()));
    }
    private IDiffTensor computeNorm(IDiffTensor gamma, IDiffTensor beta, float eps, boolean overLastDim) {
        long totalSize = value.totalSize();
        // overLastDim=true: layerNorm-style, normalize over last dim
        // overLastDim=false: batchNorm-style, normalize over all dims EXCEPT last
        int features = overLastDim ? value.dim(value.rank() - 1) : (int)(totalSize / value.dim(value.rank() - 1));
        int batch = (int) (totalSize / features);
        float[] xd = value.toFloatArray();
        float[] gd = gamma.toFloatArray();
        float[] bd = beta.toFloatArray();
        float[] y = new float[(int) totalSize];
        for (int p = 0; p < batch; p++) {
            int off = p * features;
            float mean = 0;
            for (int j = 0; j < features; j++) mean += xd[off + j];
            mean /= features;
            float var = 0;
            for (int j = 0; j < features; j++) { float d = xd[off + j] - mean; var += d * d; }
            var /= features;
            float inv = 1.0f / (float)Math.sqrt(var + eps);
            for (int j = 0; j < features; j++) {
                y[off + j] = gd[j] * (xd[off + j] - mean) * inv + bd[j];
            }
        }
        return wrap(new RereFloatTensor(y, shape()));
    }
    private IDiffTensor computeGroupNorm(int numGroups, IDiffTensor gamma, IDiffTensor beta, float eps) {
        int[] s = shape();
        int rank = value.rank();
        // NHWC (mirrors DiffTensorTransform.groupNorm): channel = LAST dim, batch =
        // first dim, spatial = middle dims; cell index = (n*spatial + sp)*C + c.
        int C = s[rank - 1];
        int groupCh = C / numGroups;
        int N = s[0];
        int spatial = (int) (value.totalSize() / ((long) N * C));
        float[] xd = value.toFloatArray();
        float[] gd = gamma.toFloatArray();
        float[] bd = (beta != null) ? beta.toFloatArray() : null;
        float[] y = new float[xd.length];
        for (int n = 0; n < N; n++) {
            for (int g = 0; g < numGroups; g++) {
                int count = 0;
                float mean = 0;
                for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                    for (int sp = 0; sp < spatial; sp++) {
                        mean += xd[(n * spatial + sp) * C + c];
                        count++;
                    }
                }
                mean /= count;
                float var = 0;
                for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                    for (int sp = 0; sp < spatial; sp++) {
                        float d = xd[(n * spatial + sp) * C + c] - mean;
                        var += d * d;
                    }
                }
                var /= count;
                float inv = 1.0f / (float)Math.sqrt(var + eps);
                for (int c = g * groupCh; c < (g + 1) * groupCh; c++) {
                    for (int sp = 0; sp < spatial; sp++) {
                        int idx = (n * spatial + sp) * C + c;
                        y[idx] = (xd[idx] - mean) * inv * gd[c] + (bd != null ? bd[c] : 0);
                    }
                }
            }
        }
        return wrap(new RereFloatTensor(y, s));
    }
    private IDiffTensor computeInstanceNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        int[] s = shape();
        int rank = value.rank();
        // NHWC (mirrors DiffTensorExtOps.instanceNorm): channel = LAST dim, batch =
        // first dim; spatial via division for arbitrary-rank correctness.
        int N = s[0];
        int C = s[rank - 1];
        int spatial = (int) (value.totalSize() / ((long) N * C));
        float[] xd = value.toFloatArray();
        float[] gd = gamma.toFloatArray();
        float[] bd = (beta != null) ? beta.toFloatArray() : null;
        float[] y = new float[xd.length];
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                float mean = 0;
                for (int sp = 0; sp < spatial; sp++) mean += xd[(n * spatial + sp) * C + c];
                mean /= spatial;
                float var = 0;
                for (int sp = 0; sp < spatial; sp++) { float d = xd[(n * spatial + sp) * C + c] - mean; var += d * d; }
                var /= spatial;
                float inv = 1.0f / (float)Math.sqrt(var + eps);
                for (int sp = 0; sp < spatial; sp++) {
                    int idx = (n * spatial + sp) * C + c;
                    y[idx] = (xd[idx] - mean) * inv * gd[c] + (bd != null ? bd[c] : 0);
                }
            }
        }
        return wrap(new RereFloatTensor(y, s));
    }
    @Override public IDiffTensor mmul(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().mmul(other);
        return wrap(value.mmul(detachOther(other)));
    }
    @Override public IDiffTensor bmm(IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().bmm(other);
        return wrap(value.bmm(detachOther(other)));
    }
    @Override public IDiffTensor einsum(String subscript, IFloatTensor... others) {
        IFloatTensor[] detOthers = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            detOthers[i] = others[i] instanceof IDiffTensor dt ? dt.detach() : others[i];
        }
        return wrap(value.einsum(subscript, detOthers));
    }
    @Override public IDiffTensor reshape(int... newShape) { return wrap(value.reshape(newShape)); }
    @Override public IDiffTensor permute(int... dims) { return wrap(value.permute(dims)); }
    @Override public IDiffTensor transpose(int dim0, int dim1) { return wrap(value.transpose(dim0, dim1)); }
    @Override public IDiffTensor transpose() { return wrap(value.transpose()); }
    @Override public IDiffTensor squeeze(int... dims) { return wrap(value.squeeze(dims)); }
    @Override public IDiffTensor unsqueeze(int dim) { return wrap(value.unsqueeze(dim)); }
    @Override public IDiffTensor select(int dim, long index) { return wrap(value.select(dim, index)); }
    @Override public IDiffTensor flatten(int startDim, int endDim) { return wrap(value.flatten(startDim, endDim)); }
    @Override public IDiffTensor slice(int dim, long start, long end) { return wrap(value.slice(dim, start, end)); }
    @Override public IDiffTensor narrow(int dim, long start, long length) { return wrap(value.narrow(dim, start, length)); }
    @Override public IDiffTensor expand(int... shape) { return wrap(value.expand(shape)); }
    @Override public IDiffTensor contiguous() { return wrap(value.contiguous()); }
    @Override public IDiffTensor tile(int... repeats) { return wrap(value.tile(repeats)); }
    @Override public IDiffTensor broadcastTo(int... shape) { return wrap(value.broadcastTo(shape)); }
    @Override public IDiffTensor clone() { return new ConstantDiffTensor(new RereFloatTensor(value.toFloatArray(), shape())); }
    @Override public IDiffTensor gather(int dim, IFloatTensor index) { return wrap(value.gather(dim, detachOther(index))); }
    @Override public IDiffTensor indexSelect(int dim, IFloatTensor index) { return wrap(value.indexSelect(dim, detachOther(index))); }
    @Override public IDiffTensor argsort(int dim, boolean descending) { return wrap(value.argsort(dim, descending)); }
    @Override public IDiffTensor scatter(int dim, IFloatTensor index, IFloatTensor source) {
        if (requiresGradOf(source)) return diffCarrier().scatter(dim, index, source);
        return wrap(value.scatter(dim, detachOther(index), detachOther(source)));
    }
    @Override public IDiffTensor scatterAdd(int dim, IFloatTensor index, IFloatTensor source) {
        if (requiresGradOf(source)) return diffCarrier().scatterAdd(dim, index, source);
        return wrap(value.scatterAdd(dim, detachOther(index), detachOther(source)));
    }
    @Override public IDiffTensor where(IFloatTensor condition, IFloatTensor other) {
        if (requiresGradOf(other)) return diffCarrier().where(condition, other);
        return wrap(value.where(detachOther(condition), detachOther(other)));
    }
    @Override public IDiffTensor topk(int k, int dim, boolean largest) { return wrap(value.topk(k, dim, largest)); }
    @Override public IDiffTensor pad(int[][] padding, String mode, float padValue) { return wrap(value.pad(padding, mode, padValue)); }
    @Override public IDiffTensor tril(int diagonal) { return wrap(value.tril(diagonal)); }
    @Override public IDiffTensor triu(int diagonal) {
        // Manual triu: clone and zero lower triangle
        float[] d = value.toFloatArray().clone();
        int r = rank();
        int M = value.dim(r - 2);
        int N = value.dim(r - 1);
        int batchStride = M * N;
        int batchCount = d.length / batchStride;
        for (int b = 0; b < batchCount; b++) {
            int base = b * batchStride;
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    if (j < i + diagonal) d[base + i * N + j] = 0.0f;
                }
            }
        }
        return wrap(new RereFloatTensor(d, shape()));
    }
    @Override public IDiffTensor diag() {
        int r = rank();
        int[] s = shape();
        int M = (r >= 2) ? value.dim(r - 2) : 1;
        int N = (r >= 2) ? value.dim(r - 1) : 1;
        if (r < 2) return this;
        if (M != N) throw new IllegalArgumentException("diag() requires square matrix, got " + M + "x" + N);
        int batchDim = 1;
        for (int i = 0; i < r - 2; i++) batchDim *= s[i];
        float[] vals = value.toFloatArray();
        float[] resultData = new float[batchDim * M];
        for (int b = 0; b < batchDim; b++) {
            int base = b * M * N;
            for (int i = 0; i < M; i++) resultData[b * M + i] = vals[base + i * N + i];
        }
        int[] resultShape = (r == 2) ? new int[]{M} : java.util.Arrays.copyOf(s, r - 1);
        if (r > 2) resultShape[r - 2] = M;
        return wrap(new RereFloatTensor(resultData, resultShape));
    }
    @Override public IDiffTensor diagonal(int offset, int dim1, int dim2) {
        // For constant tensors, just compute via diag path
        int r = rank();
        int[] s = shape();
        if (dim1 < 0) dim1 += r;
        if (dim2 < 0) dim2 += r;
        int size = (int) Math.min(s[dim1], s[dim2]);
        int effSize = offset >= 0
            ? Math.max(0, Math.min(s[dim1] - offset, s[dim2]))
            : Math.max(0, Math.min(s[dim1], s[dim2] + offset));
        float[] vals = value.toFloatArray();
        int outer = 1;
        for (int i = 0; i < Math.min(dim1, dim2); i++) outer *= s[i];
        int inner = 1;
        for (int i = Math.max(dim1, dim2) + 1; i < r; i++) inner *= s[i];
        float[] resultData = new float[outer * effSize * inner];
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < effSize; k++) {
                for (int i = 0; i < inner; i++) {
                    int[] idx = new int[r];
                    int remaining = o;
                    for (int j = Math.min(dim1, dim2) - 1; j >= 0; j--) {
                        idx[j] = remaining % s[j]; remaining /= s[j];
                    }
                    idx[dim1] = offset >= 0 ? k : k - offset;
                    idx[dim2] = offset >= 0 ? k + offset : k;
                    remaining = i;
                    for (int j = r - 1; j > Math.max(dim1, dim2); j--) {
                        idx[j] = remaining % s[j]; remaining /= s[j];
                    }
                    resultData[(o * effSize + k) * inner + i] = vals[DiffTensorUtil.flatIndex(idx, s)];
                }
            }
        }
        int[] resultShape;
        if (r == 2) { resultShape = new int[]{effSize}; }
        else {
            resultShape = new int[r - 1];
            int pos = 0;
            for (int j = 0; j < dim1; j++) resultShape[pos++] = s[j];
            for (int j = dim1 + 1; j < dim2; j++) resultShape[pos++] = s[j];
            for (int j = dim2 + 1; j < r; j++) resultShape[pos++] = s[j];
            resultShape[Math.min(dim1, dim2)] = effSize;
        }
        return wrap(new RereFloatTensor(resultData, resultShape));
    }
    @Override public IDiffTensor trace() { return diag().sum(); }
    @Override public IDiffTensor unfold(int dim, int size, int stride, int dilation) { return wrap(value.unfold(dim, size, stride, dilation)); }
    @Override public IDiffTensor nonzero() { return wrap(value.nonzero()); }
    @Override public IDiffTensor maskedSelect(IFloatTensor mask) { return wrap(value.maskedSelect(detachOther(mask))); }
    @Override public IDiffTensor maskedFill(IFloatTensor mask, float fillValue) { return wrap(value.maskedFill(detachOther(mask), fillValue)); }
    @Override public IDiffTensor cat(int dim, IFloatTensor... others) {
        if (anyRequiresGrad(others)) return diffCarrier().cat(dim, others);
        IFloatTensor[] d = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) d[i] = detachOther(others[i]);
        return wrap(value.cat(dim, d));
    }
    @Override public IDiffTensor stack(int dim, IFloatTensor... others) {
        if (anyRequiresGrad(others)) return diffCarrier().stack(dim, others);
        IFloatTensor[] d = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) d[i] = detachOther(others[i]);
        return wrap(value.stack(dim, d));
    }
    @Override public List<IFloatTensor> unstack(int dim) { return value.unstack(dim); }
    @Override public IDiffTensor normalize(float p, int dim) { return wrap(value.normalize(p, dim)); }

    @Override public IDiffTensor[] split(int splitSize, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        java.util.ArrayList<Integer> sizes = new java.util.ArrayList<>();
        int remaining = dimSize;
        while (remaining > 0) { sizes.add(Math.min(splitSize, remaining)); remaining -= splitSize; }
        int[] sizeArray = new int[sizes.size()];
        for (int i = 0; i < sizes.size(); i++) sizeArray[i] = sizes.get(i);
        return split(sizeArray, d);
    }
    @Override public IDiffTensor[] split(int[] splitSizes, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int n = splitSizes.length;
        IDiffTensor[] result = new IDiffTensor[n];
        int offset = 0;
        for (int i = 0; i < n; i++) {
            result[i] = narrow(d, offset, splitSizes[i]);
            offset += splitSizes[i];
        }
        return result;
    }
    @Override public IDiffTensor[] chunk(int chunks, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        int chunkSize = (dimSize + chunks - 1) / chunks;
        java.util.ArrayList<Integer> sizes = new java.util.ArrayList<>();
        int remaining = dimSize;
        for (int i = 0; i < chunks && remaining > 0; i++) {
            sizes.add(Math.min(chunkSize, remaining));
            remaining -= chunkSize;
        }
        int[] sizeArray = new int[sizes.size()];
        for (int i = 0; i < sizes.size(); i++) sizeArray[i] = sizes.get(i);
        return split(sizeArray, d);
    }
    @Override public IDiffTensor[] unbind(int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        IDiffTensor[] result = new IDiffTensor[dimSize];
        for (int i = 0; i < dimSize; i++) {
            result[i] = narrow(d, i, 1).squeeze(d);
        }
        return result;
    }

    // In-place ops
    @Override public IDiffTensor add_(IFloatTensor other) { value.add_(detachOther(other)); return this; }
    @Override public IDiffTensor sub_(IFloatTensor other) { value.sub_(detachOther(other)); return this; }
    @Override public IDiffTensor mul_(IFloatTensor other) { value.mul_(detachOther(other)); return this; }
    @Override public IDiffTensor div_(IFloatTensor other) { value.div_(detachOther(other)); return this; }
    @Override public IDiffTensor fill_(float val) { value.fill(val); return this; }
    @Override public IDiffTensor copy_(IFloatTensor src) { value.copy_(detachOther(src)); return this; }
    @Override public IFloatTensor neg_() { return wrap(value.neg()); }
    @Override public IFloatTensor abs_() { return wrap(value.abs()); }
    @Override public IFloatTensor relu_() { return wrap(value.relu()); }
    @Override public IFloatTensor sigmoid_() { return wrap(value.sigmoid()); }
    @Override public IFloatTensor tanh_() { return wrap(value.tanh()); }

    // Non-diff -- full reductions
    @Override public float sumAll() { return value.sumAll(); }
    @Override public float meanAll() { return value.meanAll(); }
    @Override public float maxAll() { return value.maxAll(); }
    @Override public float minAll() { return value.minAll(); }
    @Override public float prodAll() { return value.prodAll(); }

    // Gradient ops: all no-ops
    @Override public void backward() {}
    @Override public void backward(IFloatTensor gradient) {}
    @Override public void zeroGradient() {}
    @Override public void clipGradNorm(float maxNorm) {}
    @Override public void clipGradValue(float maxValue) {}
    @Override public IDiffVector flattenGrad() { return null; }
    @Override public IDiffVector flattenValue() {
        float[] arr = value.toFloatArray();
        return new RereDiffVector(arr);
    }
    @Override public IDiffTensor detach() { return this; } // already detached: requiresGrad=false, no graph
    @Override public boolean requiresGrad() { return false; }
    @Override public IDiffTensor setRequiresGrad(boolean rg) { return this; }
    @Override public IFloatTensor grad() { return null; }

    @Override
    public IDiffTensor sum() {
        float total = value.sumAll();
        return new ConstantDiffTensor(new RereFloatTensor(new float[]{total}, new int[]{1}));
    }

    private static IDiffTensor wrap(IFloatTensor t) {
        if (t instanceof RereFloatTensor rft) return new ConstantDiffTensor(rft);
        return new ConstantDiffTensor(new RereFloatTensor(t.toFloatArray(), t.shape()));
    }

    /** H8 helper: true when the operand requires gradients. */
    private static boolean requiresGradOf(IFloatTensor t) {
        return t instanceof IDiffTensor dt && dt.requiresGrad();
    }

    /** H8 helper: true when any operand requires gradients. */
    private static boolean anyRequiresGrad(IFloatTensor... tensors) {
        for (IFloatTensor t : tensors) {
            if (requiresGradOf(t)) return true;
        }
        return false;
    }

    /**
     * H8: non-diff {@link RereDiffTensor} carrying this constant's value. Used to delegate
     * to diff-path ops when another operand requires gradients — gradients then flow to
     * that operand; this constant correctly receives none.
     */
    RereDiffTensor diffCarrier() {
        RereDiffTensor carrier = new RereDiffTensor(value.toFloatArray(), shape());
        carrier.setRequiresGrad(false);
        return carrier;
    }

    private static IFloatTensor detachOther(IFloatTensor t) {
        if (!(t instanceof IDiffTensor dt)) return t;
        IDiffTensor detached = dt.detach();
        // Extract underlying RereFloatTensor for delegation to value.xxx() methods
        // which internally cast to RereFloatTensor for performance
        if (detached instanceof RereDiffTensor rt) return rt.value();
        if (detached instanceof ConstantDiffTensor ct) return ct.value;
        return new RereFloatTensor(detached.toFloatArray(), detached.shape());
    }
}
