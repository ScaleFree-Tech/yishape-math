package com.yishape.lab.math.autodiff.impl.delegate;

import com.yishape.lab.math.autodiff.impl.DiffTensorUtil;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.DoubleBinaryOperator;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.DiffTensorUtil.BinaryBackward;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.linalg.tensor.IDoubleTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;

/**
 * Element-wise binary operations extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorBinary {
    private static final double DIV_EPS = 1e-15;
    private DiffTensorBinary() { /* utility class */ }

// ==================== Element-wise binary ops — scalar ====================

public static IDiffTensor add(RereDiffTensor tensor, double scalar) { return scalarOp(tensor, scalar, (a, b) -> a + b, (g, v) -> g, "addScalar"); }
public static IDiffTensor sub(RereDiffTensor tensor, double scalar) { return scalarOp(tensor, scalar, (a, b) -> a - b, (g, v) -> g, "subScalar"); }
public static IDiffTensor mul(RereDiffTensor tensor, double scalar) { return scalarOp(tensor, scalar, (a, b) -> a * b, (g, v) -> g * scalar, "mulScalar"); }
public static IDiffTensor div(RereDiffTensor tensor, double scalar) { return scalarOp(tensor, scalar, (a, b) -> a / b, (g, v) -> g / scalar, "divScalar"); }

public static IDiffTensor rsub(RereDiffTensor tensor, double scalar) {
    if (!tensor.requiresGrad) {
        float[] data = tensor.value.toFloatArray();
        for (int i = 0; i < data.length; i++) data[i] = (float) (scalar - data[i]);
        return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
    }
    int n = (int) tensor.value.totalSize();
    float[] out = new float[n];
    for (int i = 0; i < n; i++) out[i] = (float) (scalar - tensor.value.linearGet(i));
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        float[] inGrad = FloatAutodiffBufferPool.acquire(n);
        for (int i = 0; i < n; i++) inGrad[i] = -self.grad[i];
        input.accGradFromPooled(inGrad, n);
    };
    RereDiffTensor r = new RereDiffTensor(out, tensor.shape(), List.of(tensor), bw, "rsubScalar", scalar);
    // tape-of-tape: d²(rsub)/dx² = 0. Connect to input via mul(0).
    RereDiffTensor xRefRsub = tensor;
    int[] rsubShape = tensor.shape().clone();
    float[] rsubFactor = new float[n];
    Arrays.fill(rsubFactor, -1.0f);
    r.symbolicBackwardFn = g -> new IDiffTensor[]{
        g.mul(xRefRsub.mul(0.0f).add(IDiffTensor.constantTensor(rsubFactor, rsubShape)))
    };
    return r;
}

public static IDiffTensor rdiv(RereDiffTensor tensor, double scalar) {
    if (!tensor.requiresGrad) {
        float[] data = tensor.value.toFloatArray();
        for (int i = 0; i < data.length; i++) data[i] = (float) (scalar / data[i]);
        return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
    }
    int n = (int) tensor.value.totalSize();
    float[] out = new float[n];
    float[] xd = tensor.value.toFloatArray();
    for (int i = 0; i < n; i++) {
        // Signed clamp: preserve the sign of the denominator, only bound |denom| away from 0.
        float denom = xd[i] >= 0.0f ? (float) Math.max(xd[i], DIV_EPS) : (float) Math.min(xd[i], -DIV_EPS);
        out[i] = (float) (scalar / denom);
    }
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int m = (int) input.value.totalSize();
        float[] inGrad = FloatAutodiffBufferPool.acquire(m);
        for (int i = 0; i < m; i++) { inGrad[i] = (float) (Math.abs(xd[i]) < DIV_EPS ? 0 : -self.grad[i] * scalar / (xd[i] * xd[i])); }
        input.accGradFromPooled(inGrad, m);
    };
    RereDiffTensor r = new RereDiffTensor(out, tensor.shape(), List.of(tensor), bw, "rdivScalar", scalar);
    // tape-of-tape: d²(scalar/x)/dx² = 2*scalar/x³ ≠ 0.
    // Use tensor ops on xRef so MixedMode.hvp() gradients flow back.
    RereDiffTensor xRefRdiv = tensor;
    float rdivScalar = (float) scalar;
    r.symbolicBackwardFn = g -> new IDiffTensor[]{
        g.mul(xRefRdiv.pow(2).reciprocal()).mul(-rdivScalar)
    };
    return r;
}

public static IDiffTensor reciprocal(RereDiffTensor tensor) {
    if (!tensor.requiresGrad) {
        float[] data = tensor.value.toFloatArray();
        for (int i = 0; i < data.length; i++) data[i] = (float) (1.0 / data[i]);
        return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
    }
    int n = (int) tensor.value.totalSize();
    float[] out = new float[n];
    float[] xd = tensor.value.toFloatArray();
    for (int i = 0; i < n; i++) {
        // Signed clamp: keep the sign of x, only bound |x| away from 0.
        float denom = xd[i] >= 0.0f ? (float) Math.max(xd[i], DIV_EPS) : (float) Math.min(xd[i], -DIV_EPS);
        out[i] = (float) (1.0 / denom);
    }
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int m = (int) input.value.totalSize();
        float[] inGrad = FloatAutodiffBufferPool.acquire(m);
        for (int i = 0; i < m; i++) { inGrad[i] = (float) (Math.abs(xd[i]) < DIV_EPS ? 0 : -self.grad[i] / (xd[i] * xd[i])); }
        input.accGradFromPooled(inGrad, m);
    };
    RereDiffTensor r = new RereDiffTensor(out, tensor.shape(), List.of(tensor), bw, "reciprocal");
    // tape-of-tape: d²(1/x)/dx² = 2/x³ ≠ 0.
    // Use tensor ops on xRef so MixedMode.hvp() gradients flow back.
    RereDiffTensor xRefRecip = tensor;
    r.symbolicBackwardFn = g -> new IDiffTensor[]{
        g.mul(xRefRecip.pow(2).reciprocal()).neg()
    };
    return r;
}

static IDiffTensor scalarOp(RereDiffTensor tensor, double scalar, DoubleBinaryOperator forward,
                              DoubleBinaryOperator backward, String tag) {
    FloatVectorComputer vc = new FloatVectorComputer();
    BinaryOperation fwdOp = switch (tag) {
        case "addScalar" -> BinaryOperation.ADD;
        case "subScalar" -> BinaryOperation.SUBTRACT;
        case "mulScalar" -> BinaryOperation.MULTIPLY;
        case "divScalar" -> BinaryOperation.DIVIDE;
        default          -> null;
    };
    if (!tensor.requiresGrad) {
        float[] data = tensor.value.toFloatArray();
        if (fwdOp != null) {
            data = vc.binaryOperate(data, (float) scalar, fwdOp);
        } else {
            for (int i = 0; i < data.length; i++) data[i] = (float) forward.applyAsDouble(data[i], scalar);
        }
        return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
    }
    int n = (int) tensor.value.totalSize();
    float[] out;
    if (fwdOp != null) {
        float[] srcData = tensor.value.toFloatArray();
        out = vc.binaryOperate(srcData, (float) scalar, fwdOp);
    } else {
        out = new float[n];
        for (int i = 0; i < n; i++) out[i] = (float) forward.applyAsDouble(tensor.value.linearGet(i), scalar);
    }
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        float[] inGrad = FloatAutodiffBufferPool.acquire(n);
        for (int i = 0; i < n; i++) {
            inGrad[i] = (float) backward.applyAsDouble(self.grad[i], input.value.linearGet(i));
        }
        input.accGradFromPooled(inGrad, n);
    };
    RereDiffTensor result = new RereDiffTensor(out, tensor.shape(), List.of(tensor), bw, tag, scalar);
    // tape-of-tape: d²(scalar_op)/dx² = 0 (scalar ops don't change curvature).
    // Connect factor to input via mul(0) so gradient can flow (as zero).
    RereDiffTensor xRefScalar = tensor;
    int[] scShape = tensor.shape().clone();
    result.symbolicBackwardFn = g -> {
        float[] f = new float[n];
        for (int i = 0; i < n; i++) f[i] = (float) backward.applyAsDouble(1.0, 0.0); // same for all x
        return new IDiffTensor[]{
            g.mul(xRefScalar.mul(0.0f).add(IDiffTensor.constantTensor(f, scShape)))
        };
    };
    return result;
}

// ==================== Element-wise binary ops — tensor ====================

public static IDiffTensor add(RereDiffTensor tensor, IFloatTensor other) { return binaryTensorOp(tensor, other, (a,b)->a+b, (g,a,b)->g, (g,a,b)->g, "add"); }
public static IDiffTensor sub(RereDiffTensor tensor, IFloatTensor other) { return binaryTensorOp(tensor, other, (a,b)->a-b, (g,a,b)->g, (g,a,b)->-g, "sub"); }
public static IDiffTensor mul(RereDiffTensor tensor, IFloatTensor other) { return binaryTensorOp(tensor, other, (a,b)->a*b, (g,a,b)->g*b, (g,a,b)->g*a, "mul"); }
public static IDiffTensor div(RereDiffTensor tensor, IFloatTensor other) { return binaryTensorOp(tensor, other, (a,b)->a/b, (g,a,b)->g/b, (g,a,b)->-g*a/(b*b), "div"); }

// ==================== IDoubleTensor overloads (bridge from legacy callers) ====================

public static IDiffTensor add(RereDiffTensor tensor, IDoubleTensor other) { return add(tensor, toFloatTensor(other)); }
public static IDiffTensor sub(RereDiffTensor tensor, IDoubleTensor other) { return sub(tensor, toFloatTensor(other)); }
public static IDiffTensor mul(RereDiffTensor tensor, IDoubleTensor other) { return mul(tensor, toFloatTensor(other)); }
public static IDiffTensor div(RereDiffTensor tensor, IDoubleTensor other) { return div(tensor, toFloatTensor(other)); }

private static IFloatTensor toFloatTensor(IDoubleTensor dt) {
    double[] d = dt.toDoubleArray();
    float[] f = new float[d.length];
    for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
    return new RereFloatTensor(f, dt.shape());
}

static IDiffTensor binaryTensorOp(RereDiffTensor tensor, IFloatTensor other,
                                    DoubleBinaryOperator forward,
                                    BinaryBackward gradA,
                                    BinaryBackward gradB,
                                    String tag) {
    // Detach if needed
    IFloatTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
    boolean otherDiff = other instanceof IDiffTensor && ((IDiffTensor) other).requiresGrad();

    if (Arrays.equals(tensor.shape(), other.shape())) {
        // Same shape
        float[] aData = tensor.value.toFloatArray();
        float[] bData = detOther.toFloatArray();
        // Forward via FloatVectorComputer for SIMD/GPU acceleration
        FloatVectorComputer vc = new FloatVectorComputer();
        BinaryOperation sameFwdOp = switch (tag) {
            case "add" -> BinaryOperation.ADD;
            case "sub" -> BinaryOperation.SUBTRACT;
            case "mul" -> BinaryOperation.MULTIPLY;
            case "div" -> BinaryOperation.DIVIDE;
            default   -> null;
        };
        if (!tensor.requiresGrad && !otherDiff) {
            float[] out = (sameFwdOp != null) ? vc.binaryOperate(aData, bData, sameFwdOp) : null;
            if (out == null) {
                out = new float[aData.length];
                for (int i = 0; i < out.length; i++) out[i] = (float) forward.applyAsDouble(aData[i], bData[i]);
            }
            return tensor.toNonDiff(new RereFloatTensor(out, tensor.shape()));
        }
        int n = (int) tensor.value.totalSize();
        float[] out = (sameFwdOp != null) ? vc.binaryOperate(aData, bData, sameFwdOp) : null;
        if (out == null) {
            out = new float[n];
            for (int i = 0; i < n; i++) out[i] = (float) forward.applyAsDouble(aData[i], bData[i]);
        }
        // savedA must be retained whenever the OTHER operand needs grad too:
        // mul/div gradB = g·a (needs the receiver's value a). Symmetric to savedB.
        // Fixes NPE when the receiver is requiresGrad=false (e.g. a detached
        // tensor used as a stop-gradient branch) but the other operand does
        // require grad — gradB then dereferenced a null savedA.
        float[] savedA = (tensor.requiresGrad || otherDiff) ? aData.clone() : null;
        float[] savedB = (tensor.requiresGrad || otherDiff) ? bData.clone() : null;

        // Always include both operands in inputs for GPU/HPC graph serialization.
        // The backward closure uses fixed indices (0=A, 1=B) and checks requiresGrad
        // before computing gradients.
        List<RereDiffTensor> inputs = new ArrayList<>();
        inputs.add(tensor);
        RereDiffTensor otherNode = (other instanceof RereDiffTensor rt && rt.requiresGrad) ? rt : null;
        if (other instanceof RereDiffTensor) inputs.add((RereDiffTensor) other);

        // SISD backward: FloatAutodiffBufferPool.acquire() reuses thread-local buffers,
        // which avoids allocation pressure across many backward passes. Migrating
        // to vc.binaryOperate() would create fresh arrays on every backward call,
        // negating the pool's benefit. The per-element fill is cheap for simple
        // arithmetic (add/sub/mul/div) and the pool amortizes the allocation cost.
        Consumer<RereDiffTensor> bw = self -> {
            if (tensor.requiresGrad) {
                RereDiffTensor inpA = self.inputs.get(0);
                float[] dA = FloatAutodiffBufferPool.acquire(n);
                for (int i = 0; i < n; i++) dA[i] = (float) gradA.apply(self.grad[i], savedA[i], savedB[i]);
                inpA.accGradFromPooled(dA, n);
            }
            if (otherNode != null) {
                RereDiffTensor inpB = self.inputs.get(1);
                float[] dB = FloatAutodiffBufferPool.acquire(n);
                for (int i = 0; i < n; i++) dB[i] = (float) gradB.apply(self.grad[i], savedA[i], savedB[i]);
                inpB.accGradFromPooled(dB, n);
            }
        };
        RereDiffTensor result = new RereDiffTensor(out, tensor.shape(), inputs, bw, tag);
        boolean hasA = tensor.requiresGrad;
        boolean hasB = otherNode != null;
        // Per-op symbolic backward: for mul/div, use original tensor references
        // so that tape-of-tape AD (MixedMode.hvp) can flow gradients back
        // to the primal variables. For add/sub, constant factors are fine.
        if ("mul".equals(tag)) {
            RereDiffTensor aRef = tensor;
            RereDiffTensor bRef = otherNode;
            result.symbolicBackwardFn = g -> {
                if (hasA && hasB) {
                    return new IDiffTensor[]{g.mul(bRef), g.mul(aRef)};
                }
                IDiffTensor gradAT = (bRef != null) ? g.mul(bRef)
                    : g.mul(IDiffTensor.constantTensor(bData, tensor.shape()));
                IDiffTensor gradBT = g.mul(aRef);
                return new IDiffTensor[]{hasA ? gradAT : gradBT};
            };
        } else if ("div".equals(tag)) {
            RereDiffTensor aRef = tensor;
            RereDiffTensor bRef = otherNode;
            result.symbolicBackwardFn = g -> {
                if (hasA && hasB) {
                    return new IDiffTensor[]{g.div(bRef),
                        g.neg().mul(aRef).div(bRef.mul(bRef))};
                } else if (hasA) {
                    IDiffTensor bDiv = (bRef != null) ? bRef
                        : IDiffTensor.constantTensor(bData, tensor.shape());
                    return new IDiffTensor[]{g.div(bDiv)};
                } else {
                    IDiffTensor aConst = IDiffTensor.constantTensor(aData, tensor.shape());
                    return new IDiffTensor[]{g.neg().mul(aConst).div(bRef.mul(bRef))};
                }
            };
        } else {
            result.symbolicBackwardFn = DiffTensorUtil.binarySameSymbolicFn(n, gradA, gradB, aData, bData, tensor.shape(),
                hasA, hasB, tensor, otherNode);
        }
        return result;
    }

    // Broadcast case
    int[] sA = tensor.shape();
    int[] sB = other.shape();
    int[] resultShape = TensorShape.broadcastShape(sA, sB);
    long total = 1;
    for (int d : resultShape) total *= d;
    int n = (int) total;

    float[] aData = tensor.value.toFloatArray();
    float[] bData = detOther.toFloatArray();
    float[] out = new float[n];
    // Fix 2.3: broadcast via DiffTensorUtil.broadcastTo (§7a exception: index mapping required)
    // then element-wise apply via FloatVectorComputer (no hand-written element-wise loop)
    float[] bcA = new float[n];
    float[] bcB = new float[n];
    DiffTensorUtil.broadcastTo(aData, sA, bcA, resultShape);
    DiffTensorUtil.broadcastTo(bData, sB, bcB, resultShape);
    FloatVectorComputer vc = new FloatVectorComputer();
    // Fix 2.3a: map tag to BinaryOperation for vectorized forward pass
    BinaryOperation fwdOp = switch (tag) {
        case "add"       -> BinaryOperation.ADD;
        case "sub"       -> BinaryOperation.SUBTRACT;
        case "mul"       -> BinaryOperation.MULTIPLY;
        case "div"       -> BinaryOperation.DIVIDE;
        case "addScalar" -> BinaryOperation.ADD;
        default          -> null;
    };
    if (fwdOp != null) {
        out = vc.binaryOperate(bcA, bcB, fwdOp);
    }

    if (!tensor.requiresGrad && !otherDiff) return tensor.toNonDiff(new RereFloatTensor(out, resultShape));

    // Always include both operands in inputs for GPU/HPC graph serialization.
    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    RereDiffTensor otherNode = (other instanceof RereDiffTensor rt && rt.requiresGrad) ? rt : null;
    if (other instanceof RereDiffTensor) inputs.add((RereDiffTensor) other);

    Consumer<RereDiffTensor> bw = self -> {
        if (tensor.requiresGrad) {
            RereDiffTensor inpA = self.inputs.get(0);
            int aTotal = (int) DiffTensorUtil.computeSize(sA);
            float[] dA = FloatAutodiffBufferPool.acquire(aTotal);
            java.util.Arrays.fill(dA, 0, aTotal, 0.0f);
            // Fix 2.3c: use unbroadcastSum (§7a exception) + FloatVectorComputer
            switch (tag) {
                case "add", "sub" ->
                    DiffTensorUtil.unbroadcastSum(self.grad, resultShape, dA, sA);
                case "mul" -> {
                    float[] ga = vc.binaryOperate(self.grad, bcB, BinaryOperation.MULTIPLY);
                    DiffTensorUtil.unbroadcastSum(ga, resultShape, dA, sA);
                }
                case "div" -> {
                    float[] ga = vc.binaryOperate(self.grad, bcB, BinaryOperation.DIVIDE);
                    DiffTensorUtil.unbroadcastSum(ga, resultShape, dA, sA);
                }
            }
            inpA.accGradFromPooled(dA, aTotal);
        }
        if (otherNode != null) {
            RereDiffTensor inpB = self.inputs.get(1);
            int bTotal = (int) DiffTensorUtil.computeSize(sB);
            float[] dB = FloatAutodiffBufferPool.acquire(bTotal);
            java.util.Arrays.fill(dB, 0, bTotal, 0.0f);
            switch (tag) {
                case "add" ->
                    DiffTensorUtil.unbroadcastSum(self.grad, resultShape, dB, sB);
                case "sub" -> {
                    float[] negGrad = vc.binaryOperate(self.grad, -1.0f, BinaryOperation.MULTIPLY);
                    DiffTensorUtil.unbroadcastSum(negGrad, resultShape, dB, sB);
                }
                case "mul" -> {
                    float[] gb = vc.binaryOperate(self.grad, bcA, BinaryOperation.MULTIPLY);
                    DiffTensorUtil.unbroadcastSum(gb, resultShape, dB, sB);
                }
                case "div" -> {
                    float[] negGrad = vc.binaryOperate(self.grad, -1.0f, BinaryOperation.MULTIPLY);
                    float[] gbMulA = vc.binaryOperate(negGrad, bcA, BinaryOperation.MULTIPLY);
                    float[] bSq = vc.binaryOperate(bcB, bcB, BinaryOperation.MULTIPLY);
                    float[] gb = vc.binaryOperate(gbMulA, bSq, BinaryOperation.DIVIDE);
                    DiffTensorUtil.unbroadcastSum(gb, resultShape, dB, sB);
                }
            }
            inpB.accGradFromPooled(dB, bTotal);
        }
    };
    RereDiffTensor result = new RereDiffTensor(out, resultShape, inputs, bw, tag);
    boolean bHasA = tensor.requiresGrad;
    boolean bHasB = otherNode != null;
    // Per-op symbolic backward for broadcast: use original tensor references
    // for mul/div to preserve tape-of-tape connections.
    if ("mul".equals(tag)) {
        RereDiffTensor bRefBc = otherNode;
        result.symbolicBackwardFn = g -> {
            if (bHasA && bHasB) {
                return new IDiffTensor[]{g.mul(bRefBc), g.mul(tensor)};
            }
            IDiffTensor gradAT = (bRefBc != null) ? g.mul(bRefBc)
                : g.mul(IDiffTensor.constantTensor(bData, sB));
            return new IDiffTensor[]{bHasA ? gradAT : g.mul(tensor)};
        };
    } else if ("div".equals(tag)) {
        RereDiffTensor bRefBc = otherNode;
        result.symbolicBackwardFn = g -> {
            if (bHasA && bHasB) {
                return new IDiffTensor[]{g.div(bRefBc),
                    g.neg().mul(tensor).div(bRefBc.mul(bRefBc))};
            } else if (bHasA) {
                IDiffTensor bDiv = (bRefBc != null) ? bRefBc
                    : IDiffTensor.constantTensor(bData, sB);
                return new IDiffTensor[]{g.div(bDiv)};
            } else {
                IDiffTensor aConst = IDiffTensor.constantTensor(aData, sA);
                return new IDiffTensor[]{g.neg().mul(aConst).div(bRefBc.mul(bRefBc))};
            }
        };
    } else {
        result.symbolicBackwardFn = DiffTensorUtil.binaryBroadcastSymbolicFn(
            n, gradA, gradB, bcA, bcB, sA, sB, resultShape, bHasA, bHasB,
            tensor, otherNode);
    }
    return result;
}

}
