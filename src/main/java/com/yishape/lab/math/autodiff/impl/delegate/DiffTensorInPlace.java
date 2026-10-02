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
public final class DiffTensorInPlace {
    private DiffTensorInPlace() { /* utility class */ }

// ==================== In-place ops ====================

public static IDiffTensor add_(RereDiffTensor tensor, IFloatTensor other) {
    return inPlaceBinaryOp(tensor, other, (a, b) -> a + b);
}

public static IDiffTensor sub_(RereDiffTensor tensor, IFloatTensor other) {
    return inPlaceBinaryOp(tensor, other, (a, b) -> a - b);
}

public static IDiffTensor mul_(RereDiffTensor tensor, IFloatTensor other) {
    return inPlaceBinaryOp(tensor, other, (a, b) -> a * b);
}

public static IDiffTensor div_(RereDiffTensor tensor, IFloatTensor other) {
    return inPlaceBinaryOp(tensor, other, (a, b) -> a / b);
}

static IDiffTensor inPlaceBinaryOp(RereDiffTensor tensor, IFloatTensor other, DoubleBinaryOperator op) {
    if (!tensor.isLeaf) throw new IllegalStateException("In-place ops only allowed on leaf tensors");
    IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
    if (Arrays.equals(tensor.shape(), other.shape())) {
        long n = tensor.value.totalSize();
        float[] oData = detOther.toFloatArray();
        for (long i = 0; i < n; i++) {
            tensor.value.linearSet(i, (float) op.applyAsDouble(tensor.value.linearGet(i), oData[(int) i]));
        }
    } else {
        // ── In-place broadcast semantics (PyTorch-aligned, 2026-10-02) ──────────────
        // Same contract as RereDiffTensor.inPlaceBinaryOp: broadcast(self, other)
        // must equal self.shape. Self can never grow in-place; when self has size-1
        // dims the old index-mapped loop applied the op multiple times per self
        // element (silent sum-reduce). Now throws, matching PyTorch.
        // Out-of-place alternative: tensor.broadcastTo(bc) then .add(other).
        // ─────────────────────────────────────────────────────────────────────────────
        int[] bc = TensorShape.broadcastShape(tensor.shape(), other.shape());
        if (!Arrays.equals(bc, tensor.shape())) {
            throw new IllegalArgumentException(
                "in-place op requires broadcast(self, other) == self.shape, but got self="
                + java.util.Arrays.toString(tensor.shape()) + ", other=" + java.util.Arrays.toString(other.shape())
                + ", broadcast=" + java.util.Arrays.toString(bc)
                + " — self would need to expand, which in-place ops cannot do (PyTorch-aligned)."
                + " Use out-of-place add/sub/mul/div with broadcastTo() if expansion is intended.");
        }
        long n = 1;
        for (int d : bc) n *= d;
        float[] oData = detOther.toFloatArray();
        for (long i = 0; i < n; i++) {
            int[] bcIdx = DiffTensorUtil.unlinearizeInt((int) i, bc);
            int flatSelf = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, tensor.shape(), bc);
            int flatOther = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, other.shape(), bc);
            tensor.value.linearSet(flatSelf, (float) op.applyAsDouble(tensor.value.linearGet(flatSelf), oData[flatOther]));
        }
    }
    tensor.grad = null;
    return tensor;
}

public static IDiffTensor fill_(RereDiffTensor tensor, double val) {
    if (!tensor.isLeaf) throw new IllegalStateException("fill_ only allowed on leaf tensors");
    tensor.value.fill((float) val);
    tensor.grad = null;
    return tensor;
}

public static IDiffTensor copy_(RereDiffTensor tensor, IFloatTensor src) {
    if (!tensor.isLeaf) throw new IllegalStateException("copy_ only allowed on leaf tensors");
    IFloatTensor detSrc = (src instanceof IDiffTensor dt) ? dt.detach() : src;
    float[] sData = detSrc.toFloatArray();
    long n = tensor.value.totalSize();
    // AD-MED-6 family: length mismatch must throw, not silently truncate.
    // (RereDiffTensor.copy_ already enforced this; this delegate lagged behind.)
    if (sData.length != n) {
        throw new IllegalArgumentException(
            "copy_ source length " + sData.length + " != target size " + n
            + " — copy_ requires exact element-count match (no broadcast; see in-place broadcast note)");
    }
    for (long i = 0; i < n; i++) tensor.value.linearSet(i, sData[(int) i]);
    tensor.grad = null;
    return tensor;
}

}
