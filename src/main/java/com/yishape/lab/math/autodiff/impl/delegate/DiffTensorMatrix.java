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
import com.yishape.lab.math.autodiff.impl.DiffTensorUtil;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorMatrix {
    private DiffTensorMatrix() { /* utility class */ }

// ==================== Matrix ops ====================

public static IDiffTensor mmul(RereDiffTensor tensor, IFloatTensor other) {
    boolean otherNeedsGrad = other instanceof IDiffTensor od && od.requiresGrad();
    if (!tensor.requiresGrad && !otherNeedsGrad) {
        IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
        return tensor.toNonDiff(tensor.value.mmul(detOther));
    }
    if (tensor.rank() != 2 || other.rank() != 2) {
        IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
        return tensor.toNonDiff(tensor.value.mmul(detOther));
    }
    int M = tensor.dim(0), K = tensor.dim(1), N = other.dim(1);
    if (K != other.dim(0)) {
        throw new IllegalArgumentException("mmul: shape mismatch " + M + "x" + K + " @ " + other.dim(0) + "x" + N);
    }
    float[] aData = tensor.value.toFloatArray();
    IFloatTensor bVal = (other instanceof RereDiffTensor rt) ? rt.value
        : (other instanceof IDiffTensor dt) ? dt.detach() : other;
    float[] bData = bVal.toFloatArray();
    float[] resultData = FloatFlatGemm.flatMmul(aData, M, K, bData, N);
    int[] resultShape = {M, N};

    // Defer both transposes to the backward closure (PERF-2): precomputing bT and aT
    // in the forward pass holds up to two full transposes (each ~8MB for 1024×1024)
    // simultaneously through to backward. Computing them lazily inside backward — one
    // at a time, released after each operand's gradient — halves peak memory, matching
    // the bmm strategy. Correctness is unchanged (the closure already had a lazy fallback).
    boolean aNeedsGrad = tensor.requiresGrad;
    boolean bNeedsGrad = other instanceof IDiffTensor od && od.requiresGrad();
    float[] bT = null;
    float[] aT = null;

    // Always include both operands in inputs for GPU/HPC graph serialization.
    // The backward closure uses fixed indices (0=A, 1=B) and checks needsGrad
    // before computing gradients. Excluding non-grad inputs broke GPU graph
    // execution (mmul node had fewer than2 inputs → "missing inputs" error).
    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    // other may be RereFloatTensor (via toDouble conversion) in vmap paths;
    // bNeedsGrad is only true when other instanceof IDiffTensor, so inputs[1] is
    // never accessed in backward when other is non-diff.
    // Resolve the real gradient owner: BatchedDiffTensor unwraps to its inner
    // RereDiffTensor so accGrad reaches the actual parameter. A detached copy
    // would silently swallow dB (previous CRITICAL FIX regression).
    if (other instanceof RereDiffTensor rdt) {
        inputs.add(rdt);
    } else if (other instanceof IDiffTensor odt) {
        RereDiffTensor carrier = DiffTensorUtil.resolveGradCarrier(odt);
        if (carrier != null) {
            inputs.add(carrier);
        } else if (odt.requiresGrad()) {
            throw new IllegalArgumentException(
                "mmul: trainable operand of type " + odt.getClass().getName()
                + " has no RereDiffTensor carrier — gradients cannot be accumulated");
        } else {
            // non-diff non-Rere operand (e.g. raw float tensor): placeholder for
            // GPU serialization only; bNeedsGrad is false so backward never reads it.
            RereDiffTensor placeholder = new RereDiffTensor(odt.toFloatArray(), odt.shape());
            placeholder.setRequiresGrad(false);
            inputs.add(placeholder);
        }
    } else {
        inputs.add(tensor);
    }

    int fM = M, fK = K, fN = N;
    Consumer<RereDiffTensor> bw = self -> {
        if (aNeedsGrad) {
            RereDiffTensor inpA = self.inputs.get(0);
            // Compute bT lazily on first backward if not pre-computed
            float[] bt = bT != null ? bT : FloatFlatGemm.flatTranspose(bData, fK, fN);
            float[] dA = FloatFlatGemm.flatMmul(self.grad, fM, fN, bt, fK);
            inpA.accGrad(dA);
        }
        if (bNeedsGrad) {
            RereDiffTensor inpB = self.inputs.get(1);
            // Compute aT lazily on first backward if not pre-computed
            float[] at = aT != null ? aT : FloatFlatGemm.flatTranspose(aData, fM, fK);
            float[] dB = FloatFlatGemm.flatMmul(at, fK, fM, self.grad, fN);
            inpB.accGrad(dB);
        }
    };
    RereDiffTensor resultMmul = new RereDiffTensor(resultData, resultShape, inputs, bw, "mmul");
    // Symbolic backward: dA = g @ B^T, dB = A^T @ g (tape-of-tape)
    // Always capture the other operand even if it doesn't need grad,
    // so the tape-of-tape graph can reference it.
    final IDiffTensor aRefSym = tensor;
    final IDiffTensor bRefSym = (other instanceof IDiffTensor dt) ? dt
        : IDiffTensor.constantTensor(bData, new int[]{fK, fN});
    resultMmul.symbolicBackwardFn = g -> {
        java.util.List<IDiffTensor> grads = new java.util.ArrayList<>(2);
        if (aNeedsGrad) grads.add(g.mmul(bRefSym.transpose()));
        if (bNeedsGrad) grads.add(aRefSym.transpose().mmul(g));
        return grads.toArray(new IDiffTensor[0]);
    };
    return resultMmul;
}

public static IDiffTensor bmm(RereDiffTensor tensor, IFloatTensor other) {
    boolean otherNeedsGrad = other instanceof IDiffTensor od && od.requiresGrad();
    if (!tensor.requiresGrad && !otherNeedsGrad) {
        IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
        return tensor.toNonDiff(tensor.value.bmm(detOther));
    }
    if (tensor.rank() != 3 || other.rank() != 3) {
        IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
        return tensor.toNonDiff(tensor.value.bmm(detOther));
    }
    int B = tensor.dim(0), M = tensor.dim(1), K = tensor.dim(2);
    int B2 = other.dim(0), K2 = other.dim(1), N = other.dim(2);
    if (B != B2 || K != K2) {
        throw new IllegalArgumentException("bmm: shape mismatch");
    }
    int[] resultShape = {B, M, N};
    float[] aData = tensor.value.toFloatArray();
    IFloatTensor bTensor = (other instanceof RereDiffTensor rt) ? rt.value
        : (other instanceof IDiffTensor dt) ? dt.detach() : other;
    float[] bData = bTensor.toFloatArray();
    float[] resultData = FloatFlatGemm.flatMmulBatched(aData, bData, B, M, K, N);

    // Lazy transpose: only pre-allocate slices for operands that need gradients;
    // compute each slice's transpose on-the-fly in the backward closure
    // to avoid storing all B transposes simultaneously in memory (PERF-3).
    boolean aNeedsGrad = tensor.requiresGrad;
    boolean bNeedsGrad = other instanceof IDiffTensor od && od.requiresGrad();

    // Always include both operands in inputs for GPU/HPC graph serialization.
    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    // other may be RereFloatTensor (via toDouble conversion) when called from vmap;
    // bNeedsGrad is only true when other instanceof IDiffTensor, so inputs[1] is
    // never accessed in backward when other is non-diff.
    // Same carrier resolution as mmul: unwrap BatchedDiffTensor, never ghost-copy.
    if (other instanceof RereDiffTensor rdt) {
        inputs.add(rdt);
    } else if (other instanceof IDiffTensor odt) {
        RereDiffTensor carrier = DiffTensorUtil.resolveGradCarrier(odt);
        if (carrier != null) {
            inputs.add(carrier);
        } else if (odt.requiresGrad()) {
            throw new IllegalArgumentException(
                "bmm: trainable operand of type " + odt.getClass().getName()
                + " has no RereDiffTensor carrier — gradients cannot be accumulated");
        } else {
            RereDiffTensor placeholder = new RereDiffTensor(odt.toFloatArray(), odt.shape());
            placeholder.setRequiresGrad(false);
            inputs.add(placeholder);
        }
    } else {
        inputs.add(tensor);
    }

    int fB = B, fM = M, fK = K, fN = N;
    Consumer<RereDiffTensor> bw = self -> {
        int aStride = fM * fK, bStride = fK * fN, gStride = fM * fN;
        if (aNeedsGrad) {
            RereDiffTensor inpA = self.inputs.get(0);
            float[] dA = new float[fB * aStride];
            float[] bSliceBuf = new float[bStride]; // C13: reuse buffer, avoid copyOfRange per batch
            for (int bi = 0; bi < fB; bi++) {
                int aOff = bi * aStride, bOff = bi * bStride, gOff = bi * gStride;
                System.arraycopy(bData, bOff, bSliceBuf, 0, bStride);
                float[] bT = FloatFlatGemm.flatTranspose(bSliceBuf, fK, fN);
                float[] dASlice = FloatFlatGemm.flatMmul(self.grad, gOff, fM, fN, bT, 0, fK);
                System.arraycopy(dASlice, 0, dA, aOff, aStride);
            }
            inpA.accGrad(dA);
        }
        if (bNeedsGrad) {
            RereDiffTensor inpB = self.inputs.get(1);
            float[] dB = new float[fB * bStride];
            float[] aSliceBuf = new float[aStride];
            for (int bi = 0; bi < fB; bi++) {
                int aOff = bi * aStride, bOff = bi * bStride, gOff = bi * gStride;
                System.arraycopy(aData, aOff, aSliceBuf, 0, aStride);
                float[] aT = FloatFlatGemm.flatTranspose(aSliceBuf, fM, fK);
                float[] dBSlice = FloatFlatGemm.flatMmul(aT, 0, fK, fM, self.grad, gOff, fN);
                System.arraycopy(dBSlice, 0, dB, bOff, bStride);
            }
            inpB.accGrad(dB);
        }
    };
    RereDiffTensor resultBmm = new RereDiffTensor(resultData, resultShape, inputs, bw, "bmm");
    // Symbolic backward: dA[b]=g[b]@B[b]^T, dB[b]=A[b]^T@g[b] (tape-of-tape)
    final IDiffTensor aRefSymB = tensor;
    final IDiffTensor bRefSym2 = (other instanceof IDiffTensor dt) ? dt
        : IDiffTensor.constantTensor(bData, new int[]{fB, fK, fN});
    resultBmm.symbolicBackwardFn = g -> {
        java.util.List<IDiffTensor> grads = new java.util.ArrayList<>(2);
        if (aNeedsGrad) grads.add(g.bmm(bRefSym2.transpose(1, 2)));
        if (bNeedsGrad) grads.add(aRefSymB.transpose(1, 2).bmm(g));
        return grads.toArray(new IDiffTensor[0]);
    };
    return resultBmm;
}

public static IDiffTensor einsum(RereDiffTensor tensor, String subscript, IFloatTensor... others) {
    if (others.length == 0) {
        return einsumSingle(tensor, subscript);
    }
    // Non-differentiable path: delegate to linalg einsum
    boolean otherNeedsGrad = others[0] instanceof IDiffTensor od && od.requiresGrad();
    if (!tensor.requiresGrad && !otherNeedsGrad) {
        IFloatTensor[] detOthers = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            detOthers[i] = (others[i] instanceof IDiffTensor dt) ? dt.detach() : others[i];
        }
        return tensor.toNonDiff(tensor.value.einsum(subscript, detOthers));
    }
    IDiffTensor other;
    if (others[0] instanceof IDiffTensor od) {
        other = od;
    } else {
        // Plain IFloatTensor — wrap as constant (no gradient flows to it)
        other = tensor.toNonDiff(others[0]);
    }
    if (others.length > 1) {
        throw new UnsupportedOperationException(
            "einsum with >2 inputs not yet supported: " + subscript);
    }
    return einsumPair(tensor, subscript, other);
}

static IDiffTensor einsumPair(RereDiffTensor tensor, String subscript, IDiffTensor other) {
    EinsumParser.EinsumSpec spec = EinsumParser.parse(subscript, tensor.shape(), other.shape());

    // H16: canonicalize operand layouts. The bmm core below slices flat data as
    // A=[batch|kept|contract] and B=[batch|contract|kept]; that assumption held only
    // for already-canonical subscripts. Non-canonical orders (e.g. "ji,jk->ik" where
    // A's contract axis j comes first) silently read the wrong slices — forward values
    // AND gradients were garbage with no error. permuteA/permuteB produce the
    // canonical orders; gradients are inverse-permuted back before accGrad.
    int[] pa = spec.permuteA();
    int[] pb = spec.permuteB();
    boolean aCanonical = isIdentityPerm(pa);
    boolean bCanonical = isIdentityPerm(pb);

    if (spec.contractAxes.isEmpty()) {
        // No contraction. If either operand's label order differs from the output
        // order (e.g. "ij,ji->ij"), permute to output order first, then multiply.
        // Labels that appear on an input but NOT in the output must be reduced —
        // that is not element-wise and is not supported here.
        for (int idx = 0; idx < 2; idx++) {
            String labels = spec.inputLabels[idx];
            for (int i = 0; i < labels.length(); i++) {
                if (spec.outputLabels.indexOf(labels.charAt(i)) < 0) {
                    throw new UnsupportedOperationException(
                        "einsum no-contraction path cannot reduce leftover label '"
                            + labels.charAt(i) + "' in subscript: " + subscript);
                }
            }
        }
        RereDiffTensor a2;
        RereDiffTensor b2;
        {
            // No-contraction elementwise path: align BOTH operands to the OUTPUT label
            // order directly. permuteA/permuteB classify every shared axis as "batch"
            // here (batchAxes = inputs∩output = everything), which yields identity
            // orders and left "ji" un-transposed ("ij,ji->ij" then tried to mul
            // [2,3]×[3,2]). Output-order perm is the correct alignment for elementwise.
            int[] outOrderA = permToOutputOrder(spec.inputLabels[0], spec.outputLabels);
            int[] outOrderB = permToOutputOrder(spec.inputLabels[1], spec.outputLabels);
            a2 = isIdentityPerm(outOrderA) ? tensor : permuteDiff(tensor, outOrderA);
            if (other instanceof RereDiffTensor rdt) {
                b2 = isIdentityPerm(outOrderB) ? rdt : permuteDiff(rdt, outOrderB);
            } else {
                RereDiffTensor carrier = asCarrier(other.detach());
                b2 = isIdentityPerm(outOrderB) ? carrier : permuteDiff(carrier, outOrderB);
            }
        }
        return a2.mul(b2);
    }

    // Empty (scalar) 2-input output (e.g. "ij,jk->"): rewrite to keep non-shared
    // labels as output (shared label contracts via matmul), then sum — forward and
    // backward stay correct via the differentiable sum(). Reject if no axis is shared.
    if (spec.outputLabels.isEmpty()) {
        java.util.Set<Character> shared = new java.util.HashSet<>(spec.perInputAxes.get(0));
        shared.retainAll(spec.perInputAxes.get(1));
        if (shared.isEmpty()) {
            throw new UnsupportedOperationException(
                "einsum with 2 inputs, empty output, and no shared contract axis is not supported: "
                + subscript);
        }
        StringBuilder kept = new StringBuilder();
        for (char c : spec.inputLabels[0].toCharArray()) {
            if (spec.batchAxes.contains(c)) kept.append(c);
        }
        for (char c : spec.inputLabels[0].toCharArray()) {
            if (!spec.batchAxes.contains(c) && !shared.contains(c)
                    && kept.indexOf(String.valueOf(c)) < 0) kept.append(c);
        }
        for (char c : spec.inputLabels[1].toCharArray()) {
            if (!spec.batchAxes.contains(c) && !shared.contains(c)
                    && kept.indexOf(String.valueOf(c)) < 0) kept.append(c);
        }
        if (kept.length() == 0) {
            throw new UnsupportedOperationException(
                "einsum 2-input scalar reduction has no non-shared labels to keep: " + subscript);
        }
        String fullSub = spec.inputLabels[0] + "," + spec.inputLabels[1] + "->" + kept;
        return einsumPair(tensor, fullSub, other).sum();
    }

    // Canonicalize operand data layouts for the bmm core.
    final RereDiffTensor aNode = aCanonical ? tensor : permuteDiff(tensor, pa);
    final RereDiffTensor bNode;
    final float[] bValueData;
    if (other instanceof RereDiffTensor rdt) {
        bNode = bCanonical ? rdt : permuteDiff(rdt, pb);
        bValueData = bNode.value.toFloatArray();
    } else {
        IFloatTensor bv = other.detach();
        RereDiffTensor carrier = asCarrier(bv);
        bNode = bCanonical ? carrier : permuteDiff(carrier, pb);
        bValueData = bNode.value.toFloatArray();
    }

    // Per-slice batch loop using FloatFlatGemm for forward, custom backward for autodiff.
    int B = 1, keptA = 1, K = 1;
    for (char c : spec.inputLabels[0].toCharArray()) {
        if (spec.batchAxes.contains(c)) B *= spec.axisSizes.get(c);
        else if (spec.contractAxes.contains(c)) { /* skip */ }
        else keptA *= spec.axisSizes.get(c);
    }
    for (char c : spec.inputLabels[1].toCharArray()) {
        if (spec.batchAxes.contains(c)) { /* already counted */ }
        else if (spec.contractAxes.contains(c)) { /* skip */ }
        else K *= spec.axisSizes.get(c);
    }
    int contractSize = 1;
    for (char c : spec.contractAxes) {
        contractSize *= spec.axisSizes.get(c);
    }

    float[] aData = aNode.value.toFloatArray();
    float[] bData = bValueData;

    int outTotal = B * keptA * K;
    float[] outData = new float[outTotal];

    for (int bi = 0; bi < B * keptA; bi++) {
        int bj = B > 1 ? bi / keptA : 0;
        float[] aSlice = java.util.Arrays.copyOfRange(aData, bi * contractSize, (bi + 1) * contractSize);
        float[] bSlice = java.util.Arrays.copyOfRange(bData, bj * contractSize * K, (bj + 1) * contractSize * K);
        float[] cSlice = com.yishape.lab.math.compute.FloatFlatGemm.flatMmul(
            aSlice, 0, 1, contractSize, bSlice, 0, K);
        System.arraycopy(cSlice, 0, outData, bi * K, K);
    }

    int[] outShape = spec.outputShape(tensor.shape(), other.shape());

    // Build custom backward — capture final copies for lambda
    final int fB = B, fKeptA = keptA, fK = K, fContractSize = contractSize;
    final int[] fInvPa = aCanonical ? null : inversePerm(pa);
    final int[] fInvPb = bCanonical ? null : inversePerm(pb);
    final int[] fAShape = tensor.shape();
    final int[] fBShape = other.shape();
    java.util.List<RereDiffTensor> inputs = new java.util.ArrayList<>();
    inputs.add(tensor);
    final RereDiffTensor fOtherNode = (other instanceof RereDiffTensor rdt) ? rdt : null;
    if (fOtherNode != null) inputs.add(fOtherNode);

    java.util.function.Consumer<RereDiffTensor> bw = self -> {
        float[] dC = self.grad;
        float[] dACan = new float[aData.length];
        float[] dBCan = new float[bData.length];

        for (int bi = 0; bi < fB * fKeptA; bi++) {
            int bj = fB > 1 ? bi / fKeptA : 0;
            float[] dCSlice = java.util.Arrays.copyOfRange(dC, bi * fK, (bi + 1) * fK);
            float[] bSlice = java.util.Arrays.copyOfRange(bData, bj * fContractSize * fK, (bj + 1) * fContractSize * fK);

            float[] bT = com.yishape.lab.math.compute.FloatFlatGemm.flatTranspose(bSlice, fContractSize, fK);
            // flatMmul(a, m, k, b, n): m MUST be 1 (one row), not 0 — m=0 yields an empty
            // product and ArrayIndexOutOfBounds in the arraycopy below.
            float[] dASlice = com.yishape.lab.math.compute.FloatFlatGemm.flatMmul(dCSlice, 1, fK, bT, fContractSize);
            System.arraycopy(dASlice, 0, dACan, bi * fContractSize, fContractSize);

            float[] aSlice = java.util.Arrays.copyOfRange(aData, bi * fContractSize, (bi + 1) * fContractSize);
            float[] aT = com.yishape.lab.math.compute.FloatFlatGemm.flatTranspose(aSlice, 1, fContractSize);
            float[] dBSlice = com.yishape.lab.math.compute.FloatFlatGemm.flatMmul(aT, fContractSize, 1, dCSlice, fK);
            int dBOff = bj * fContractSize * fK;
            for (int i = 0; i < fContractSize * fK; i++) {
                dBCan[dBOff + i] += dBSlice[i];
            }
        }

        // H16: inverse-permute canonical gradients back to the operands' original layouts.
        float[] dA = fInvPa == null ? dACan : permuteData(dACan, shapeOf(aNode, fAShape), fInvPa, fAShape);
        float[] dB = fInvPb == null ? dBCan : permuteData(dBCan, shapeOf(bNode, fBShape), fInvPb, fBShape);
        if (tensor.requiresGrad) tensor.accGrad(dA);
        if (fOtherNode != null && fOtherNode.requiresGrad) fOtherNode.accGrad(dB);
    };

    return new RereDiffTensor(outData, outShape, inputs, bw, "einsum");
}

/** H16: permutation aligning an input's axes to the output label order. */
private static int[] permToOutputOrder(String inputLabels, String outputLabels) {
    int[] order = new int[outputLabels.length()];
    for (int k = 0; k < outputLabels.length(); k++) {
        int pos = inputLabels.indexOf(outputLabels.charAt(k));
        if (pos < 0) {
            throw new UnsupportedOperationException(
                "einsum output label '" + outputLabels.charAt(k)
                + "' missing from input '" + inputLabels + "'");
        }
        order[k] = pos;
    }
    return order;
}

/** H16: true when the permutation is the identity. */
private static boolean isIdentityPerm(int[] perm) {
    for (int i = 0; i < perm.length; i++) {
        if (perm[i] != i) return false;
    }
    return true;
}

/** H16: inverse permutation — inv[perm[k]] = k. */
private static int[] inversePerm(int[] perm) {
    int[] inv = new int[perm.length];
    for (int k = 0; k < perm.length; k++) inv[perm[k]] = k;
    return inv;
}

/** H16: non-diff carrier from a detached IFloatTensor value. */
private static RereDiffTensor asCarrier(IFloatTensor t) {
    RereDiffTensor c = new RereDiffTensor(t.toFloatArray(), t.shape());
    c.setRequiresGrad(false);
    return c;
}

/** H16: differentiable permute node (identity-gradient via DiffTensorView permute). */
private static RereDiffTensor permuteDiff(RereDiffTensor t, int[] perm) {
    return (RereDiffTensor) t.permute(perm);
}

/** H16: static shape lookup (canonical node keeps the original logical shape). */
private static int[] shapeOf(RereDiffTensor t, int[] fallback) {
    int[] s = t.shape();
    return s != null ? s : fallback;
}

/**
 * H16: permute flat data from layout {@code srcShape} to layout
 * {@code srcShape[perm]} (axis k of the result = axis perm[k] of the source).
 */
private static float[] permuteData(float[] src, int[] srcShape, int[] perm, int[] unusedOriginal) {
    int[] dstShape = new int[perm.length];
    for (int k = 0; k < perm.length; k++) dstShape[k] = srcShape[perm[k]];
    int total = 1;
    for (int d : dstShape) total *= d;
    float[] dst = new float[total];
    int[] srcIdx = new int[perm.length];
    int[] dstIdx = new int[perm.length];
    for (int flat = 0; flat < total; flat++) {
        int rem = flat;
        for (int k = perm.length - 1; k >= 0; k--) {
            dstIdx[k] = rem % dstShape[k];
            rem /= dstShape[k];
        }
        for (int k = 0; k < perm.length; k++) srcIdx[perm[k]] = dstIdx[k];
        int srcFlat = 0;
        for (int k = 0; k < srcShape.length; k++) srcFlat = srcFlat * srcShape[k] + srcIdx[k];
        dst[flat] = src[srcFlat];
    }
    return dst;
}

static IDiffTensor einsumSingle(RereDiffTensor tensor, String subscript) {
    EinsumParser.EinsumSpec spec = EinsumParser.parse(subscript, tensor.shape());

    // Repeated labels within one input → diagonal/trace ("ii->i", "ii->").
    java.util.List<int[]> reps = EinsumParser.repeatedLabelPairs(spec.inputLabels[0]);
    if (!reps.isEmpty()) {
        return einsumDiagonal(tensor, spec, reps);
    }

    if (!spec.contractAxes.isEmpty()) {
        // Summation or trace: sum over contract dims
        IDiffTensor result = tensor;
        // Sum over contract axes (highest dim first to avoid index shifts)
        int[] sortedDims = spec.contractAxes.stream()
            .mapToInt(c -> spec.inputLabels[0].indexOf(c))
            .sorted().toArray();
        for (int i = sortedDims.length - 1; i >= 0; i--) {
            result = result.sum(sortedDims[i], spec.outputLabels.indexOf(spec.inputLabels[0].charAt(sortedDims[i])) >= 0);
        }
        // If output is scalar (empty), squeeze remaining dims
        if (spec.outputLabels.isEmpty()) {
            while (result.rank() > 1) result = result.sum(0, false);
        }
        return result;
    }

    // Pure permutation
    int[] perm = new int[spec.inputLabels[0].length()];
    for (int i = 0; i < spec.outputLabels.length(); i++) {
        char c = spec.outputLabels.charAt(i);
        perm[i] = spec.inputLabels[0].indexOf(c);
    }
    return tensor.permute(perm);
}

/**
 * Differentiable diagonal/trace einsum for a single input with a repeated label.
 * Supports {@code "ii->i"} (extract main diagonal → [N]) and {@code "ii->"} (trace
 * → scalar). Trace is implemented as diagonal-then-sum so gradient flows correctly
 * (each diagonal element receives the summed-out gradient).
 */
public static IDiffTensor einsumDiagonal(RereDiffTensor tensor,
                                         EinsumParser.EinsumSpec spec,
                                         java.util.List<int[]> reps) {
    if (reps.size() != 1 || spec.inputLabels[0].length() != 2) {
        throw new UnsupportedOperationException(
            "einsum repeated-label case only supports 2D diagonal/trace (\"ii->i\" / \"ii->\"), got: \""
            + spec.inputLabels[0] + "->" + spec.outputLabels + "\"");
    }
    char rep = spec.inputLabels[0].charAt(reps.get(0)[0]);
    int[] shape = tensor.shape();
    if (shape[0] != shape[1]) {
        throw new IllegalArgumentException(
            "einsum diagonal requires a square matrix, got [" + shape[0] + "," + shape[1] + "]");
    }
    for (char c : spec.outputLabels.toCharArray()) {
        if (c != rep) {
            throw new UnsupportedOperationException(
                "einsum diagonal output must be empty (trace) or the repeated label only, got: \""
                + spec.outputLabels + "\"");
        }
    }
    int n = shape[0];
    float[] inData = tensor.value.toFloatArray();
    // Forward: diag[k] = in[k*n + k]
    float[] diag = new float[n];
    for (int k = 0; k < n; k++) diag[k] = inData[k * n + k];

    // Differentiable diagonal node: backward scatters g[k] to dA[k*n+k].
    java.util.function.Consumer<RereDiffTensor> bw = self -> {
        float[] dA = new float[inData.length];
        float[] g = self.grad;
        for (int k = 0; k < n; k++) dA[k * n + k] = g[k];
        tensor.accGrad(dA);
    };
    RereDiffTensor diagNode = new RereDiffTensor(diag, new int[]{n},
            java.util.List.of(tensor), bw, "einsumDiag");

    if (spec.outputLabels.isEmpty()) {
        // trace = sum of diagonal
        return diagNode.sum();
    }
    return diagNode;
}

}
