package com.yishape.lab.math.autodiff;

import java.util.ArrayList;
import java.util.List;

import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.tensor.IDoubleTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;

/**
 * Batch-aware differentiable tensor for single-graph vmap execution over
 * the leading dimension. JAX-style: wraps a tensor of shape {@code [B, D1, D2, ...]}
 * and intercepts dimension-aware and structural operations so that the batch
 * dimension (index 0) is transparent to the vmapped function.
 *
 * <h3>Dimension-shift rule</h3>
 * The batch dimension occupies index 0. All dimension-indexed operations
 * ({@code sum(dim, ...)}, {@code select(dim, ...)}, {@code softmax(dim)},
 * {@code permute(dims)}, {@code transpose(dim0, dim1)}, {@code gather(dim, ...)},
 * etc.) have their {@code dim} parameter shifted by +1 so the user writes
 * them as if the batch dimension doesn't exist.
 *
 * <h3>Structural ops</h3>
 * View operations ({@code reshape}, {@code permute}, {@code transpose},
 * {@code flatten}, {@code contiguous}, {@code tile}, {@code broadcastTo},
 * {@code squeeze}, {@code unsqueeze}, {@code expand}) are intercepted,
 * dim-shifted where needed, and re-wrapped so batch context flows through.
 *
 * <h3>Matrix ops inside vmap</h3>
 * {@code mmul} on {@code [B, M, K] @ [B, K, N]} is executed as bmm.
 * {@code mmul} on {@code [B, M, K] @ [K, N]} broadcasts the weight
 * across the batch dimension. {@code bmm} delegates directly.
 *
 * <h3>Advanced ops</h3>
 * {@code gather}, {@code scatter}, {@code scatterAdd}, {@code indexSelect},
 * {@code where}, {@code pad}, {@code unfold}, {@code cat}, {@code stack},
 * {@code normalize}, {@code argsort}, {@code topk} are all supported with
 * proper dim-shifting.
 *
 * @author lteb2
 */
public final class BatchedDiffTensor implements IDiffTensor {

    private final IDiffTensor data;
    /** Number of leading batch dimensions. Default 1. Nesting increments this. */
    private final int nestingDepth;

    public BatchedDiffTensor(IDiffTensor data) {
        this(data, 1);
    }

    /** Package-private: create with explicit nesting depth (for nested vmap). */
    BatchedDiffTensor(IDiffTensor data, int nestingDepth) {
        // Flat model: unwrap any inner BatchedDiffTensor to avoid double-shifting
        this.data = (data instanceof BatchedDiffTensor bdt) ? bdt.data : data;
        this.nestingDepth = nestingDepth;
    }

    public IDiffTensor unwrap() {
        return data;
    }

    /** @return number of leading batch dimensions (≥1) */
    public int nestingDepth() {
        return nestingDepth;
    }

    /**
     * Wrap an IFloatTensor as a non-differentiable IDiffTensor, avoiding
     * unnecessary copies. When {@code other} is already an IDiffTensor without
     * gradient requirement, it is returned directly (zero-copy). When it is a
     * {@link RereFloatTensor}, it's wrapped via {@link ConstantDiffTensor}
     * (zero-copy). Only falls back to {@link IDiffTensor#constantTensor} copy
     * for other implementations.
     */
    private static IDiffTensor asConstant(IFloatTensor other) {
        if (other instanceof IDiffTensor dt && !dt.requiresGrad()) {
            return dt;
        }
        return IDiffTensor.constantTensor(other.toFloatArray(), other.shape());
    }

    private IDiffTensor wrap(IDiffTensor result) {
        if (result == data) return this;
        // Flat model: unwrap any BatchedDiffTensor to preserve single-layer delegation
        IDiffTensor raw = (result instanceof BatchedDiffTensor bdt) ? bdt.data : result;
        return new BatchedDiffTensor(raw, nestingDepth);
    }

    /** Re-wrap every element of a split/chunk/unbind result so batch context flows through. */
    private IDiffTensor[] wrapAll(IDiffTensor[] arr) {
        IDiffTensor[] out = new IDiffTensor[arr.length];
        for (int i = 0; i < arr.length; i++) out[i] = wrap(arr[i]);
        return out;
    }

    /** Re-wrap every element of an unstack result (parent-typed list) preserving batch context. */
    private List<IFloatTensor> wrapAllList(List<IFloatTensor> list) {
        List<IFloatTensor> out = new java.util.ArrayList<>(list.size());
        for (IFloatTensor t : list) {
            if (t instanceof IDiffTensor dt) {
                out.add(wrap(dt));
            } else {
                // Non-diff view (e.g. RereFloatTensor from the parent unstack): wrap as a
                // batched constant so batch context (shape + dim-shift) is preserved.
                out.add(new BatchedDiffTensor(asConstant(t), nestingDepth));
            }
        }
        return out;
    }

    // ---- helpers ----

    private int shift(int dim) {
        return dim + nestingDepth;
    }

    /**
     * Dynamic read of {@code -Dyishape.batch.assert} (default false). NOT baked into a
     * static final — baking would freeze the value at class-init and make runtime
     * {@code System.setProperty} ineffective (the init-order footgun that broke
     * GPU/HPC/SIMD thresholds). Debug-only: every structural exit pays a check when on.
     */
    static boolean batchAssertEnabled() {
        return Boolean.parseBoolean(System.getProperty("yishape.batch.assert", "false"));
    }

    /**
     * Debug hook (IC8, §10 item 2): assert a tensor that should still carry batch context
     * actually does — it is batched ({@link #isBatched()}), at the expected nesting depth,
     * and its physical rank has not collapsed below the batch-axis count (a reduction that
     * dropped the batch dim would otherwise silently mis-shift dims downstream).
     *
     * <p>Gated by {@code -Dyishape.batch.assert=true} (off by default — zero hot-path cost
     * otherwise). Intended as the math-side callback for dl's
     * {@code DimensionIntegrityChecker}: after any split/chunk/unbind/unstack/detach or
     * a backward/syncGradients step, call this on each tensor that must still be batched.
     * A violation here is exactly the "BatchedDiffTensor exit leaked a degenerate parent
     * type" failure mode that drops the batch axis without any exception.</p>
     *
     * @param t the tensor to inspect (null is a no-op)
     * @param expectedNestingDepth the batch nesting depth that must be preserved
     */
    public static void assertBatchedContext(IDiffTensor t, int expectedNestingDepth) {
        if (!batchAssertEnabled() || t == null) return;
        if (!t.isBatched() || t.batchDimCount() != expectedNestingDepth) {
            throw new IllegalStateException(
                "BatchedDiffTensor batch-context lost: expected isBatched=true nestingDepth="
                + expectedNestingDepth + " but got isBatched=" + t.isBatched()
                + " batchDimCount=" + t.batchDimCount()
                + " (type=" + t.getClass().getSimpleName()
                + " shape=" + java.util.Arrays.toString(t.shape())
                + ") — an exit op leaked a degenerate parent type and dropped the batch axis");
        }
        if (t.rank() < expectedNestingDepth) {
            throw new IllegalStateException(
                "BatchedDiffTensor batch axis collapsed: physical rank=" + t.rank()
                + " < nestingDepth=" + expectedNestingDepth
                + " (type=" + t.getClass().getSimpleName()
                + " shape=" + java.util.Arrays.toString(t.shape())
                + ") — a reduction likely dropped the batch dimension");
        }
    }

    /** Assert every element of a split/chunk/unbind result preserved batch context. */
    private IDiffTensor[] assertAllBatched(IDiffTensor[] arr) {
        if (batchAssertEnabled()) {
            for (IDiffTensor t : arr) assertBatchedContext(t, nestingDepth);
        }
        return arr;
    }

    /**
     * Shift all dimension indices in a permute array by nestingDepth and prepend
     * nestingDepth zeros for batch dimensions. E.g., depth=2: user permute(1,0)
     * on [B2,B1,M,N] → we execute permute(0,1,3,2).
     */
    private int[] shiftPermute(int... dims) {
        int[] shifted = new int[dims.length + nestingDepth];
        for (int i = 0; i < nestingDepth; i++) shifted[i] = i; // batch dims keep order
        for (int i = 0; i < dims.length; i++) {
            shifted[i + nestingDepth] = shift(dims[i]);
        }
        return shifted;
    }

    /** Detach if IDiffTensor, return as-is otherwise. */
    private static IFloatTensor detachOther(IFloatTensor t) {
        return (t instanceof IDiffTensor dt) ? dt.detach() : t;
    }

    /** Unwrap nested BatchedDiffTensor for per-sample RNN ops inside vmap. */
    private static IDiffTensor unwrapDiff(IDiffTensor t) {
        return (t instanceof BatchedDiffTensor bdt) ? bdt.data : t;
    }

    /** Get batch size from leading dimension. */
    private int batchSize() {
        return data.shape()[0];
    }

    /** Get sizes of all nesting batch dimensions (for structural ops). */
    int[] batchSizes() {
        int[] sizes = new int[nestingDepth];
        for (int i = 0; i < nestingDepth; i++) sizes[i] = data.shape()[i];
        return sizes;
    }

    /**
     * True iff {@code shape} is long enough to contain the batch dimensions and
     * its leading {@code nestingDepth} entries exactly match the current batch
     * sizes — i.e. the caller already passed a full (batch-inclusive) shape.
     */
    private boolean startsWithBatchPrefix(int[] shape, int[] batchSizes) {
        if (shape.length < nestingDepth) return false;
        for (int i = 0; i < nestingDepth; i++) {
            if (shape[i] != batchSizes[i]) return false;
        }
        return true;
    }

    private static UnsupportedOperationException unsupported(String op) {
        return new UnsupportedOperationException(
            op + " is not supported on BatchedDiffTensor. "
            + "Only element-wise ops, reductions, matrix ops, and structural ops "
            + "are allowed inside vmapped functions.");
    }

    // ==================== batch-aware reductions ====================

    @Override
    public IDiffTensor sum() {
        int ndim = data.shape().length;
        IDiffTensor result = data;
        for (int d = ndim - 1; d >= nestingDepth; d--) {
            result = result.sum(d, false);
        }
        // H4/§10.2: reductions over non-batch dims keep the batch axis — re-wrap so the
        // result stays a BatchedDiffTensor instead of leaking the parent type.
        return wrap(result);
    }

    @Override
    public IDiffTensor mean() {
        // H4: the IDiffTensor default (sum().div(totalSize())) divides by the PHYSICAL
        // total size, which includes the batch axis — gradients end up B× too small.
        // Average only over the non-batch dims (user-view semantics) and re-wrap.
        int ndim = data.shape().length;
        IDiffTensor result = data;
        for (int d = ndim - 1; d >= nestingDepth; d--) {
            result = result.mean(d, false);
        }
        return wrap(result);
    }

    @Override
    public IDiffTensor sum(int dim, boolean keepdim) {
        return wrap(data.sum(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor mean(int dim, boolean keepdim) {
        return wrap(data.mean(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor max(int dim, boolean keepdim) {
        return wrap(data.max(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor min(int dim, boolean keepdim) {
        return wrap(data.min(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor prod(int dim, boolean keepdim) {
        return wrap(data.prod(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor std(int dim, boolean keepdim) {
        return wrap(data.std(shift(dim), keepdim));
    }

    @Override
    public IDiffTensor var(int dim, boolean keepdim) {
        return wrap(data.var(shift(dim), keepdim));
    }

    // ==================== element-wise arithmetic ====================

    @Override public IDiffTensor add(IFloatTensor other) { return wrap(data.add(other)); }
    @Override public IDiffTensor sub(IFloatTensor other) { return wrap(data.sub(other)); }
    @Override public IDiffTensor mul(IFloatTensor other) { return wrap(data.mul(other)); }
    @Override public IDiffTensor div(IFloatTensor other) { return wrap(data.div(other)); }
    @Override public IDiffTensor add(float scalar) { return wrap(data.add(scalar)); }
    @Override public IDiffTensor sub(float scalar) { return wrap(data.sub(scalar)); }
    @Override public IDiffTensor mul(float scalar) { return wrap(data.mul(scalar)); }
    @Override public IDiffTensor div(float scalar) { return wrap(data.div(scalar)); }

    // ==================== element-wise unary ====================
    @Override public IDiffTensor round() { return wrap(data.round()); }
    @Override public IDiffTensor erf() { return wrap(data.erf()); }
    @Override public IDiffTensor floor() { return wrap(data.floor()); }
    @Override public IDiffTensor ceil() { return wrap(data.ceil()); }
    @Override public IDiffTensor sign() { return wrap(data.sign()); }
    @Override public IDiffTensor neg() { return wrap(data.neg()); }
    @Override public IDiffTensor abs() { return wrap(data.abs()); }
    @Override public IDiffTensor sqrt() { return wrap(data.sqrt()); }
    @Override public IDiffTensor exp() { return wrap(data.exp()); }
    @Override public IDiffTensor log() { return wrap(data.log()); }
    @Override public IDiffTensor sigmoid() { return wrap(data.sigmoid()); }
    @Override public IDiffTensor relu() { return wrap(data.relu()); }
    @Override public IDiffTensor square() { return wrap(data.square()); }
    @Override public IDiffTensor pow(float n) { return wrap(data.pow(n)); }
    @Override public IDiffTensor clamp(float min, float max) { return wrap(data.clamp(min, max)); }
    @Override public IDiffTensor sin() { return wrap(data.sin()); }
    @Override public IDiffTensor cos() { return wrap(data.cos()); }
    @Override public IDiffTensor tan() { return wrap(data.tan()); }
    @Override public IDiffTensor arcsin() { return wrap(data.arcsin()); }
    @Override public IDiffTensor arccos() { return wrap(data.arccos()); }
    @Override public IDiffTensor arctan() { return wrap(data.arctan()); }
    @Override public IDiffTensor sinh() { return wrap(data.sinh()); }
    @Override public IDiffTensor cosh() { return wrap(data.cosh()); }
    @Override public IDiffTensor remainder(float value) { return wrap(data.remainder(value)); }
    @Override public IDiffTensor tanh() { return wrap(data.tanh()); }
    @Override public IDiffTensor silu() { return wrap(data.silu()); }
    @Override public IDiffTensor gelu() { return wrap(data.gelu()); }
    @Override public IDiffTensor softplus(float beta) { return wrap(data.softplus(beta)); }
    @Override public IDiffTensor mish() { return wrap(data.mish()); }
    @Override public IDiffTensor elu(float alpha) { return wrap(data.elu(alpha)); }
    @Override public IDiffTensor leakyRelu(float alpha) { return wrap(data.leakyRelu(alpha)); }
    @Override public IDiffTensor selu() { return wrap(data.selu()); }
    @Override public IDiffTensor hardtanh(float minVal, float maxVal) { return wrap(data.hardtanh(minVal, maxVal)); }
    @Override public IDiffTensor dropout(float p) { return wrap(data.dropout(p)); }

    // ==================== reverse ops / norm ====================

    @Override public IDiffTensor rsub(float scalar) { return wrap(data.rsub(scalar)); }
    @Override public IDiffTensor rdiv(float scalar) { return wrap(data.rdiv(scalar)); }
    @Override public IDiffTensor reciprocal() { return wrap(data.reciprocal()); }
    @Override public IDiffTensor conv2d(IDiffTensor weight, IDiffTensor bias,
            int stride, int padding, int dilation) {
        return wrap(data.conv2d(weight, bias, stride, padding, dilation));
    }
    @Override public IDiffTensor scaledDotProductAttention(IDiffTensor key, IDiffTensor vTensor,
            IDiffTensor mask, float dropout) {
        return wrap(data.scaledDotProductAttention(key, vTensor, mask, dropout));
    }
    @Override public IDiffTensor layerNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        return wrap(data.layerNorm(gamma, beta, eps));
    }
    @Override public IDiffTensor batchNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        return wrap(data.batchNorm(gamma, beta, eps));
    }
    @Override public IDiffTensor rmsNorm(IDiffTensor gamma, float eps) {
        return wrap(data.rmsNorm(gamma, eps));
    }
    @Override public IDiffTensor embedding(IDiffTensor indices) {
        return wrap(data.embedding(indices));
    }
    @Override public IDiffTensor rope(int dim, int maxLen, float base) {
        return wrap(data.rope(dim, maxLen, base));
    }
    @Override public IDiffTensor[] lstmCell(IDiffTensor x, IDiffTensor hPrev, IDiffTensor cPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        IDiffTensor[] result = data.lstmCell(unwrapDiff(x), unwrapDiff(hPrev), unwrapDiff(cPrev),
            unwrapDiff(wInput), unwrapDiff(wHidden), bias != null ? unwrapDiff(bias) : null);
        return new IDiffTensor[]{wrap(result[0]), wrap(result[1])};
    }
    @Override public IDiffTensor gruCell(IDiffTensor x, IDiffTensor hPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        return wrap(data.gruCell(unwrapDiff(x), unwrapDiff(hPrev), unwrapDiff(wInput), unwrapDiff(wHidden),
            bias != null ? unwrapDiff(bias) : null));
    }
    @Override public IDiffTensor groupNorm(int numGroups, IDiffTensor gamma, IDiffTensor beta, float eps) {
        return wrap(data.groupNorm(numGroups, gamma, beta, eps));
    }
    @Override public IDiffTensor flip(int... dims) { return wrap(data.flip(dims)); }
    @Override public IDiffTensor roll(int[] shifts, int[] dims) { return wrap(data.roll(shifts, dims)); }
    @Override public IDiffTensor repeatInterleave(int repeats, int dim) { return wrap(data.repeatInterleave(repeats, shift(dim))); }
    @Override public IDiffTensor smoothL1Loss(IDiffTensor target, float beta) { return wrap(data.smoothL1Loss(target, beta)); }
    @Override public IDiffTensor bceLoss(IDiffTensor target) { return wrap(data.bceLoss(target)); }
    @Override public IDiffTensor focalLoss(IDiffTensor target, float alpha, float gamma) { return wrap(data.focalLoss(target, alpha, gamma)); }
    @Override public IDiffTensor diceLoss(IDiffTensor target, float smooth) { return wrap(data.diceLoss(target, smooth)); }
    @Override public IDiffTensor nllLoss(IDiffTensor target, int classDim) { return wrap(data.nllLoss(target, shift(classDim))); }
    @Override public IDiffTensor maxPool2d(int kH, int kW, int stride, int padding) { return wrap(data.maxPool2d(kH, kW, stride, padding)); }
    /** @deprecated {@link #maxPool2d} is NHWC-native now; alias delegates. */
    @Deprecated @Override public IDiffTensor maxPool2dNhwc(int kH, int kW, int stride, int padding) { return wrap(data.maxPool2dNhwc(kH, kW, stride, padding)); }
    @Override public IDiffTensor avgPool2d(int kH, int kW, int stride, int padding) { return wrap(data.avgPool2d(kH, kW, stride, padding)); }
    @Override public IDiffTensor adaptiveAvgPool2d(int outH, int outW) { return wrap(data.adaptiveAvgPool2d(outH, outW)); }
    @Override public IDiffTensor oneHot(int numClasses) { return wrap(data.oneHot(numClasses)); }
    @Override public IDiffTensor instanceNorm(IDiffTensor gamma, IDiffTensor beta, float eps) { return wrap(data.instanceNorm(gamma, beta, eps)); }
    @Override public IDiffTensor diagEmbed(int offset, int dim1, int dim2) { return wrap(data.diagEmbed(offset, dim1, dim2)); }
    @Override public IDiffTensor dropout2d(float p) { return wrap(data.dropout2d(p)); }
    @Override public IDiffTensor depthwiseConv1d(IDiffTensor weight, int stride, int padding) { return wrap(data.depthwiseConv1d(weight, stride, padding)); }
    @Override public IDiffTensor interpolate(float scaleFactor, String mode) { return wrap(data.interpolate(scaleFactor, mode)); }
    @Override public IDiffTensor logDet() { return wrap(data.logDet()); }
    @Override public IDiffTensor[] slogDet() {
        IDiffTensor[] res = data.slogDet();
        return new IDiffTensor[]{wrap(res[0]), wrap(res[1])};
    }
    @Override public IDiffTensor nuclearNorm() { return wrap(data.nuclearNorm()); }
    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths) {
        return wrap(data.ctcLoss(targets, inputLengths, targetLengths));
    }
    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths, int blank) {
        return wrap(data.ctcLoss(targets, inputLengths, targetLengths, blank));
    }
    @Override public IDiffTensor cross(IDiffTensor other) { return wrap(data.cross(other)); }
    @Override public IDiffTensor gridSample(IDiffTensor grid, String mode, String paddingMode) {
        return wrap(data.gridSample(grid, mode, paddingMode));
    }
    @Override public IDiffTensor trapezoidalScan(IDiffTensor delta, IDiffTensor A, IDiffTensor B,
                                                  IDiffTensor C, IDiffTensor D) {
        return wrap(data.trapezoidalScan(delta, A, B, C, D));
    }

    // ==================== structural with dim (shift) ====================

    @Override
    public IDiffTensor select(int dim, long index) {
        return wrap(data.select(shift(dim), index));
    }

    @Override
    public IDiffTensor slice(int dim, long start, long end) {
        return wrap(data.slice(shift(dim), start, end));
    }

    @Override
    public IDiffTensor narrow(int dim, long start, long length) {
        return wrap(data.narrow(shift(dim), start, length));
    }

    @Override
    public IDiffTensor argmax(int dim) {
        return wrap(data.argmax(shift(dim)));
    }

    @Override
    public IDiffTensor argmin(int dim) {
        return wrap(data.argmin(shift(dim)));
    }

    @Override
    public IDiffTensor softmax(int dim) {
        return wrap(data.softmax(shift(dim)));
    }

    @Override
    public IDiffTensor logSoftmax(int dim) {
        return wrap(data.logSoftmax(shift(dim)));
    }

    @Override
    public IDiffTensor softmaxCrossEntropy(IFloatTensor labels, int dim) {
        if (labels instanceof BatchedDiffTensor bl) {
            return wrap(data.softmaxCrossEntropy(bl.data, shift(dim)));
        }
        return wrap(data.softmaxCrossEntropy(labels, shift(dim)));
    }

    @Override
    public IDiffTensor softmaxCrossEntropySparse(int[] labels, int dim) {
        return wrap(data.softmaxCrossEntropySparse(labels, shift(dim)));
    }

    @Override
    public IDiffTensor cumsum(int dim) {
        return wrap(data.cumsum(shift(dim)));
    }

    @Override
    public IDiffTensor cumprod(int dim) {
        return wrap(data.cumprod(shift(dim)));
    }

    // ==================== structural: delegate WITH wrapping (batch context preserved) ====================

    @Override
    public IDiffTensor reshape(int... newShape) {
        // User provides shape without batch dims; prepend all nesting batch dims.
        // However, some Module.forward() implementations (e.g. Linear) read
        // input.shape() — which already includes the batch dim(s) — and feed that
        // shape straight back into reshape(). When the caller's newShape already
        // starts with the batch sizes, treat it as a full shape and use it verbatim
        // instead of prepending another copy of the batch dims (which would double-
        // count them and overflow: e.g. [3,1] → [3,3,1] = "Cannot reshape 3 to 9").
        int[] batchSizes = batchSizes();
        if (startsWithBatchPrefix(newShape, batchSizes)) {
            return wrap(data.reshape(newShape));
        }
        int[] fullShape = new int[newShape.length + nestingDepth];
        System.arraycopy(batchSizes, 0, fullShape, 0, nestingDepth);
        System.arraycopy(newShape, 0, fullShape, nestingDepth, newShape.length);
        return wrap(data.reshape(fullShape));
    }

    @Override
    public IDiffTensor permute(int... dims) {
        // Shift all user dims by +1, keep batch at 0
        return wrap(data.permute(shiftPermute(dims)));
    }

    @Override
    public IDiffTensor transpose(int dim0, int dim1) {
        return wrap(data.transpose(shift(dim0), shift(dim1)));
    }

    @Override
    public IDiffTensor transpose() {
        // Transpose the last two non-batch dims: data has [B, ..., D_{n-1}, D_n]
        int ndim = data.rank();
        return wrap(data.transpose(ndim - 2, ndim - 1));
    }

    @Override
    public IDiffTensor squeeze(int... dims) {
        if (dims.length == 0) return wrap(data.squeeze());
        int[] shifted = new int[dims.length];
        for (int i = 0; i < dims.length; i++) shifted[i] = shift(dims[i]);
        return wrap(data.squeeze(shifted));
    }

    @Override
    public IDiffTensor unsqueeze(int dim) {
        return wrap(data.unsqueeze(shift(dim)));
    }

    @Override
    public IDiffTensor flatten(int startDim, int endDim) {
        return wrap(data.flatten(shift(startDim), shift(endDim)));
    }

    @Override
    public IDiffTensor expand(int... shape) {
        int[] batchSizes = batchSizes();
        int[] fullShape = new int[shape.length + nestingDepth];
        System.arraycopy(batchSizes, 0, fullShape, 0, nestingDepth);
        System.arraycopy(shape, 0, fullShape, nestingDepth, shape.length);
        return wrap(data.expand(fullShape));
    }

    @Override
    public IDiffTensor contiguous() {
        return wrap(data.contiguous());
    }

    @Override
    public IDiffTensor tile(int... repeats) {
        int[] fullRepeats = new int[repeats.length + nestingDepth];
        for (int i = 0; i < nestingDepth; i++) fullRepeats[i] = 1; // don't tile batch dims
        System.arraycopy(repeats, 0, fullRepeats, nestingDepth, repeats.length);
        return wrap(data.tile(fullRepeats));
    }

    @Override
    public IDiffTensor broadcastTo(int... shape) {
        int[] batchSizes = batchSizes();
        int[] fullShape = new int[shape.length + nestingDepth];
        System.arraycopy(batchSizes, 0, fullShape, 0, nestingDepth);
        System.arraycopy(shape, 0, fullShape, nestingDepth, shape.length);
        return wrap(data.broadcastTo(fullShape));
    }

    @Override
    public IDiffTensor clone() {
        return wrap(data.clone());
    }

    // ==================== in-place ops (delegate, maintain wrapper) ====================

    @Override public IDiffTensor add_(IFloatTensor other) { data.add_(other); return this; }
    @Override public IDiffTensor sub_(IFloatTensor other) { data.sub_(other); return this; }
    @Override public IDiffTensor mul_(IFloatTensor other) { data.mul_(other); return this; }
    @Override public IDiffTensor div_(IFloatTensor other) { data.div_(other); return this; }
    @Override public IDiffTensor fill_(float value) { data.fill_(value); return this; }
    @Override public IDiffTensor copy_(IFloatTensor src) { data.copy_(src); return this; }
    @Override public IDiffTensor neg_() { data.neg_(); return this; }
    @Override public IDiffTensor abs_() { data.abs_(); return this; }
    @Override public IDiffTensor relu_() { data.relu_(); return this; }
    @Override public IDiffTensor sigmoid_() { data.sigmoid_(); return this; }
    @Override public IDiffTensor tanh_() { data.tanh_(); return this; }

    // ==================== matrix ops ====================

    @Override
    public IDiffTensor mmul(IFloatTensor other) {
        // Case 1: both are BatchedDiffTensor → bmm
        // Case 2: this BatchedDiffTensor [B, M, K], other plain [K, N] → per-sample mmul via batch-expand
        // Case 3: this plain (shouldn't happen inside vmap) → delegate
        IDiffTensor unwrappedThis = this.data;
        IFloatTensor otherData;

        if (other instanceof BatchedDiffTensor bo) {
            // Both batched: do bmm on the underlying tensors [B, M, K] @ [B, K, N]
            IDiffTensor result = unwrappedThis.bmm(bo.data);
            return wrap(result);
        }

        // This is batched [B, M, K], other is plain [K, N] (or [N] for vector)
        // Expand other to [B, K, N] and do bmm.
        // Do NOT detach trainable operands — detach cuts the gradient edge so
        // shared weights would silently stop learning inside vmap.
        if (other instanceof IDiffTensor od && od.requiresGrad()) {
            otherData = od;
        } else {
            otherData = detachOther(other);
        }
        int B = batchSize();
        int thisRank = unwrappedThis.rank();
        int otherRank = otherData.rank();

        if (thisRank == 3 && otherRank == 2) {
            // [B, M, K] @ [K, N] → expand other to [B, K, N], do bmm → [B, M, N]
            int M = unwrappedThis.dim(1), K = unwrappedThis.dim(2), N = otherData.dim(1);
            IDiffTensor expandedOther;
            if (otherData instanceof IDiffTensor od) {
                // Expand to [B, K, N] by unsqueezing and broadcasting
                expandedOther = od.unsqueeze(0).expand(B, K, N);
            } else {
                expandedOther = asConstant(otherData)
                    .unsqueeze(0).expand(B, K, N);
            }
            IDiffTensor result = unwrappedThis.bmm(expandedOther);
            return wrap(result);
        }

        if (thisRank == 2 && otherRank == 1) {
            // [B, K] @ [K] = [B] — per-sample dot product
            // Unsqueeze to [B, 1, K] @ [1, K, 1] → [B, 1, 1] → squeeze
            IDiffTensor this3d = unwrappedThis.unsqueeze(1); // [B, 1, K]
            IDiffTensor other3d;
            if (otherData instanceof IDiffTensor od) {
                other3d = od.reshape(1, otherData.dim(0), 1).expand(B, otherData.dim(0), 1); // [B, K, 1]
            } else {
                other3d = asConstant(otherData)
                    .reshape(1, otherData.dim(0), 1).expand(B, otherData.dim(0), 1);
            }
            IDiffTensor result3d = this3d.bmm(other3d); // [B, 1, 1]
            return wrap(result3d.squeeze(1, 2)); // [B]
        }

        if (thisRank == 2 && otherRank == 2) {
            // [B, M] @ [M, N] → [B, N] broadcast matmul (common inside vmap)
            int M = unwrappedThis.dim(1);
            if (M == otherData.dim(0)) {
                int N = otherData.dim(1);
                IDiffTensor otherExpanded;
                if (otherData instanceof IDiffTensor od) {
                    otherExpanded = od.unsqueeze(0).expand(B, M, N);
                } else {
                    otherExpanded = asConstant(otherData)
                        .unsqueeze(0).expand(B, M, N);
                }
                IDiffTensor this3d = unwrappedThis.unsqueeze(1); // [B, 1, M]
                IDiffTensor result = this3d.bmm(otherExpanded);   // [B, 1, N]
                return wrap(result.squeeze(1));                    // [B, N]
            }
            // [B, K] @ [M, K]^T style — less common, unsqueeze to 3D
            int K1 = unwrappedThis.dim(1), K2 = otherData.dim(1);
            if (K1 != K2) throw new IllegalArgumentException(
                "mmul inside vmap: shape mismatch [" + B + "," + K1 + "] @ [" + M + "," + K2 + "]");
            // Treat as [B, 1, K] @ [B, K, M] → [B, 1, M] → squeeze
            IDiffTensor this3d = unwrappedThis.unsqueeze(1); // [B, 1, K]
            IDiffTensor otherT;
            if (otherData instanceof IDiffTensor od) {
                otherT = od.transpose(0, 1).unsqueeze(0).expand(B, K2, M);
            } else {
                otherT = asConstant(otherData)
                    .transpose(0, 1).unsqueeze(0).expand(B, K2, M);
            }
            IDiffTensor result = this3d.bmm(otherT); // [B, 1, M]
            return wrap(result.squeeze(1)); // [B, M]
        }

        // Fallback: delegate directly (may fail if shapes don't align)
        return wrap(unwrappedThis.mmul(otherData));
    }

    @Override
    public IDiffTensor bmm(IFloatTensor other) {
        // Keep trainable non-batched operands attached — asConstant would cut their gradient.
        IDiffTensor otherData;
        if (other instanceof BatchedDiffTensor bo) {
            otherData = bo.data;
        } else if (other instanceof IDiffTensor od && od.requiresGrad()) {
            otherData = od;
        } else {
            otherData = asConstant(other);
        }
        return wrap(data.bmm(otherData));
    }

    @Override
    public IDiffTensor einsum(String subscript, IFloatTensor... others) {
        // JAX-style vmap: the user writes subscripts in user space (no batch dim),
        // but `data` and batched operands physically carry nestingDepth leading
        // batch dims. Rewrite the subscript by prepending `nestingDepth` fresh
        // batch labels to every input and the output, broadcast shared (non-batched)
        // operands up to the batch shape, then delegate to the underlying einsum
        // which already handles explicit batch labels (batch axis = label present
        // in all inputs + output).
        //
        // Example (nestingDepth=1): x=[B,M,K] (batched), w=[K,N] (shared weight),
        // user "mk,kn->mn" → physical "bmk,bkn->bmn" with w broadcast to [B,K,N].
        if (nestingDepth == 0) {
            return wrap(data.einsum(subscript, unwrapOthers(others)));
        }

        // Split "in0,in1,...->out"
        String[] arrow = subscript.split("->");
        if (arrow.length != 2) {
            throw new IllegalArgumentException(
                "einsum requires explicit output arrow (->): " + subscript);
        }
        String[] inputStrs = arrow[0].split(",");
        if (inputStrs.length != others.length + 1) {
            throw new IllegalArgumentException(
                "einsum input count mismatch: " + inputStrs.length
                + " subscripts, " + (others.length + 1) + " tensors (including receiver)");
        }
        String outputStr = arrow[1];

        String batchLabels = pickBatchLabels(subscript, nestingDepth);

        // Build physical operands: input 0 is `this` (always batched); each other
        // is either batched (unwrap) or shared (broadcast to batch shape).
        IDiffTensor[] operands = new IDiffTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            if (others[i] instanceof BatchedDiffTensor bo) {
                operands[i] = bo.data;
            } else {
                operands[i] = broadcastShared(others[i]);
            }
        }

        // Rewrite subscript: prepend batch labels to every input and the output.
        StringBuilder sb = new StringBuilder();
        sb.append(batchLabels).append(inputStrs[0]);
        for (int i = 0; i < others.length; i++) {
            sb.append(',').append(batchLabels).append(inputStrs[i + 1]);
        }
        sb.append("->").append(batchLabels).append(outputStr);
        String physSubscript = sb.toString();

        return wrap(data.einsum(physSubscript, operands));
    }

    /** Unwrap BatchedDiffTensor operands to their data tensors (no broadcasting). */
    private IDiffTensor[] unwrapOthers(IFloatTensor[] others) {
        IDiffTensor[] unwrapped = new IDiffTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            if (others[i] instanceof BatchedDiffTensor bo) {
                unwrapped[i] = bo.data;
            } else if (others[i] instanceof IDiffTensor dt) {
                unwrapped[i] = dt;
            } else {
                unwrapped[i] = IDiffTensor.constantTensor(
                    others[i].toFloatArray(), others[i].shape());
            }
        }
        return unwrapped;
    }

    /**
     * Pick {@code n} lowercase axis labels not used anywhere in {@code subscript}.
     * EinsumParser restricts labels to a-z; batch labels must not collide with the
     * user's labels.
     */
    private static String pickBatchLabels(String subscript, int n) {
        boolean[] used = new boolean[26];
        for (int i = 0; i < subscript.length(); i++) {
            char c = subscript.charAt(i);
            if (c >= 'a' && c <= 'z') used[c - 'a'] = true;
        }
        StringBuilder labels = new StringBuilder(n);
        for (char c = 'a'; c <= 'z' && labels.length() < n; c++) {
            if (!used[c - 'a']) labels.append(c);
        }
        if (labels.length() < n) {
            throw new UnsupportedOperationException(
                "einsum batch-shift needs " + n + " free axis labels (a-z) but the "
                + "subscript already uses too many: \"" + subscript + "\"");
        }
        return labels.toString();
    }

    /**
     * Broadcast a shared (non-batched) operand up to the batch shape by prepending
     * {@code nestingDepth} size-1 dims (unsqueeze) then expanding them to the batch
     * sizes. Preserves differentiability: an {@link IDiffTensor} operand keeps its
     * graph so gradients flow back to shared weights (expand's backward sum-reduces
     * over the broadcast dims); a plain {@link IFloatTensor} is wrapped as a
     * constant first.
     */
    private IDiffTensor broadcastShared(IFloatTensor t) {
        int[] bs = batchSizes();
        int[] origShape = t.shape();
        IDiffTensor base = (t instanceof IDiffTensor dt) ? dt : asConstant(t);
        IDiffTensor expanded = base;
        for (int i = 0; i < nestingDepth; i++) {
            expanded = expanded.unsqueeze(0);
        }
        int[] target = new int[nestingDepth + origShape.length];
        System.arraycopy(bs, 0, target, 0, nestingDepth);
        System.arraycopy(origShape, 0, target, nestingDepth, origShape.length);
        return expanded.expand(target);
    }

    // ==================== advanced ops ====================

    @Override
    public IDiffTensor gather(int dim, IFloatTensor index) {
        IFloatTensor idx = (index instanceof BatchedDiffTensor bi) ? bi.data
            : detachOther(index);
        return wrap(data.gather(shift(dim), idx));
    }

    @Override
    public IDiffTensor indexSelect(int dim, IFloatTensor index) {
        IFloatTensor idx = (index instanceof BatchedDiffTensor bi) ? bi.data
            : detachOther(index);
        return wrap(data.indexSelect(shift(dim), idx));
    }

    @Override
    public IDiffTensor argsort(int dim, boolean descending) {
        return wrap(data.argsort(shift(dim), descending));
    }

    @Override
    public IDiffTensor scatter(int dim, IFloatTensor index, IFloatTensor source) {
        IFloatTensor idx = (index instanceof BatchedDiffTensor bi) ? bi.data
            : detachOther(index);
        IFloatTensor src = (source instanceof BatchedDiffTensor bs) ? bs.data
            : detachOther(source);
        return wrap(data.scatter(shift(dim), idx, src));
    }

    @Override
    public IDiffTensor scatterAdd(int dim, IFloatTensor index, IFloatTensor source) {
        IFloatTensor idx = (index instanceof BatchedDiffTensor bi) ? bi.data
            : detachOther(index);
        IFloatTensor src = (source instanceof BatchedDiffTensor bs) ? bs.data
            : detachOther(source);
        return wrap(data.scatterAdd(shift(dim), idx, src));
    }

    @Override
    public IDiffTensor where(IFloatTensor condition, IFloatTensor other) {
        IFloatTensor cond = (condition instanceof BatchedDiffTensor bc) ? bc.data
            : detachOther(condition);
        IFloatTensor oth = (other instanceof BatchedDiffTensor bo) ? bo.data
            : detachOther(other);
        return wrap(data.where(cond, oth));
    }

    @Override
    public IDiffTensor topk(int k, int dim, boolean largest) {
        return wrap(data.topk(k, shift(dim), largest));
    }

    @Override
    public IDiffTensor pad(int[][] padding, String mode, float value) {
        // Pad spec is [dim0_l, dim0_r], [dim1_l, dim1_r], ...
        // Add [0,0] for each batch dimension
        int[][] fullPad = new int[padding.length + nestingDepth][];
        for (int i = 0; i < nestingDepth; i++) fullPad[i] = new int[]{0, 0};
        System.arraycopy(padding, 0, fullPad, nestingDepth, padding.length);
        return wrap(data.pad(fullPad, mode, value));
    }

    @Override
    public IDiffTensor tril(int diagonal) {
        return wrap(data.tril(diagonal));
    }

    @Override
    public IDiffTensor unfold(int dim, int size, int stride, int dilation) {
        return wrap(data.unfold(shift(dim), size, stride, dilation));
    }

    @Override
    public IDiffTensor nonzero() {
        // nonzero returns variable-length results per sample — delegate but warn
        return wrap(data.nonzero());
    }

    @Override
    public IDiffTensor maskedSelect(IFloatTensor mask) {
        IFloatTensor m = (mask instanceof BatchedDiffTensor bm) ? bm.data
            : detachOther(mask);
        return wrap(data.maskedSelect(m));
    }

    @Override
    public IDiffTensor maskedFill(IFloatTensor mask, float value) {
        IFloatTensor m = (mask instanceof BatchedDiffTensor bm) ? bm.data
            : detachOther(mask);
        return wrap(data.maskedFill(m, value));
    }

    @Override
    public IDiffTensor cat(int dim, IFloatTensor... others) {
        IDiffTensor[] unwrapped = new IDiffTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            if (others[i] instanceof BatchedDiffTensor bo) {
                unwrapped[i] = bo.data;
            } else if (others[i] instanceof IDiffTensor dt) {
                unwrapped[i] = dt;
            } else {
                unwrapped[i] = IDiffTensor.constantTensor(
                    others[i].toFloatArray(), others[i].shape());
            }
        }
        return wrap(data.cat(shift(dim), unwrapped));
    }

    @Override
    public IDiffTensor stack(int dim, IFloatTensor... others) {
        IDiffTensor[] unwrapped = new IDiffTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            if (others[i] instanceof BatchedDiffTensor bo) {
                unwrapped[i] = bo.data;
            } else if (others[i] instanceof IDiffTensor dt) {
                unwrapped[i] = dt;
            } else {
                unwrapped[i] = IDiffTensor.constantTensor(
                    others[i].toFloatArray(), others[i].shape());
            }
        }
        return wrap(data.stack(shift(dim), unwrapped));
    }

    @Override
    public IDiffTensor normalize(float p, int dim) {
        return wrap(data.normalize(p, shift(dim)));
    }

    // ==================== Phase 0 new ops ====================

    @Override public IDiffTensor triu(int diagonal) { return wrap(data.triu(diagonal)); }
    @Override public IDiffTensor diag() { return wrap(data.diag()); }
    @Override public IDiffTensor diagonal(int offset, int dim1, int dim2) {
        return wrap(data.diagonal(offset, shift(dim1), shift(dim2)));
    }
    @Override public IDiffTensor trace() { return wrap(data.trace()); }
    @Override public IDiffTensor logSumExp(int dim, boolean keepdim) { return wrap(data.logSumExp(shift(dim), keepdim)); }
    @Override public IDiffTensor[] split(int splitSize, int dim) { return assertAllBatched(wrapAll(data.split(splitSize, shift(dim)))); }
    @Override public IDiffTensor[] split(int[] splitSizes, int dim) { return assertAllBatched(wrapAll(data.split(splitSizes, shift(dim)))); }
    @Override public IDiffTensor[] chunk(int chunks, int dim) { return assertAllBatched(wrapAll(data.chunk(chunks, shift(dim)))); }
    @Override public IDiffTensor[] unbind(int dim) { return assertAllBatched(wrapAll(data.unbind(shift(dim)))); }

    // ==================== accessors ====================

    @Override public boolean isBatched() { return true; }
    @Override public int batchDimCount() { return nestingDepth; }

    @Override public int[] shape() { return data.shape(); }
    @Override public int rank() { return data.rank(); }
    @Override public int dim(int axis) { return data.dim(axis); }
    @Override public long totalSize() { return data.totalSize(); }
    @Override public int[] strides() { return data.strides(); }
    @Override public int stride(int axis) { return data.stride(axis); }
    @Override public int offset() { return data.offset(); }
    @Override public boolean isContiguous() { return data.isContiguous(); }
    @Override public float item() { return data.item(); }
    @Override public float get(int... indices) { return data.get(indices); }
    @Override public IDiffTensor set(float value, int... indices) { data.set(value, indices); return this; }
    @Override public IDiffTensor fill(float value) { data.fill(value); return this; }
    @Override public IDiffTensor copy() { return new BatchedDiffTensor(data.clone(), nestingDepth); }
    @Override public float[] toFloatArray() { return data.toFloatArray(); }
    @Override public IDoubleTensor toDoubleTensor() { return data.toDoubleTensor(); }
    @Override public IFloatMatrix toMatrix() { return data.toMatrix(); }
    @Override public IFloatVector toVector() { return data.toVector(); }
    @Override public IFloatVector toVectorCopy() { return data.toVectorCopy(); }
    @Override public List<IFloatTensor> unstack(int dim) { return wrapAllList(data.unstack(shift(dim))); }
    @Override public IDiffVector flattenValue() { return data.flattenValue(); }
    @Override public IDiffVector flattenGrad() { return data.flattenGrad(); }
    @Override public IDiffTensor detach() {
        IDiffTensor r = wrap(data.detach());
        assertBatchedContext(r, nestingDepth);
        return r;
    }
    @Override public boolean requiresGrad() { return data.requiresGrad(); }
    @Override public IDiffTensor setRequiresGrad(boolean requiresGrad) { return wrap(data.setRequiresGrad(requiresGrad)); }
    @Override public IFloatTensor grad() { return data.grad(); }

    // ==================== scalar reductions ====================

    @Override public float sumAll() { return data.sumAll(); }
    @Override public float meanAll() { return data.meanAll(); }
    @Override public float maxAll() { return data.maxAll(); }
    @Override public float minAll() { return data.minAll(); }
    @Override public float prodAll() { return data.prodAll(); }

    @Override public void backward() {
        // IC8: when the debug gate is on, confirm the batch axis is still physically
        // present on the root before backward — a collapsed batch dim would make the
        // computed gradients apply to the wrong axis downstream.
        assertBatchedContext(this, nestingDepth);
        data.backward();
    }
    @Override public void backward(IFloatTensor gradient) {
        assertBatchedContext(this, nestingDepth);
        data.backward(gradient);
    }
    @Override public void zeroGradient() { data.zeroGradient(); }
    @Override public void clipGradNorm(float maxNorm) { data.clipGradNorm(maxNorm); }
    @Override public void clipGradValue(float maxValue) { data.clipGradValue(maxValue); }
}
