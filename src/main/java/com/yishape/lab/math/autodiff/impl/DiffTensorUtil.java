package com.yishape.lab.math.autodiff.impl;

import java.util.Arrays;
import java.util.function.DoubleBinaryOperator;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.compute.ops.UniversalOperation;

/**
 * Shared utility methods and symbolic backward factories for differentiable tensor operations.
 *
 * <p>All methods are static and operate on raw arrays and shapes, independent of any
 * specific {@link RereDiffTensor} instance. This class consolidates helper functions
 * that were previously scattered across RereDiffTensor's utility section, eliminating
 * duplication across extracted operation classes.
 */
public final class DiffTensorUtil {

    private DiffTensorUtil() { /* utility class */ }

    // ==================== Gradient carrier resolution ====================

    /**
     * Resolve the {@link RereDiffTensor} that must receive gradient for the given operand.
     *
     * <p>Reverse-mode graph edges are typed as {@code List<RereDiffTensor>}. Non-Rere
     * trainable wrappers (notably {@code BatchedDiffTensor}) previously caused operators
     * to either mis-attribute gradients onto the wrong operand or silently drop them onto
     * a detached copy. This helper unwraps wrappers to the real gradient owner.</p>
     *
     * <ul>
     *   <li>{@code RereDiffTensor} → itself</li>
     *   <li>{@code BatchedDiffTensor} → unwrap() (flat model: never nested batched)</li>
     *   <li>{@code ConstantDiffTensor} → non-diff {@code diffCarrier()} copy (never accGrad'd)</li>
     *   <li>anything else → {@code null}</li>
     * </ul>
     *
     * <p>Callers that see {@code null} for a {@code requiresGrad()==true} operand MUST
     * throw — silently dropping gradient violates the no-silent-failure rule (CLAUDE.md §1).</p>
     */
    public static RereDiffTensor resolveGradCarrier(IDiffTensor t) {
        if (t instanceof RereDiffTensor rp) return rp;
        if (t instanceof com.yishape.lab.math.autodiff.BatchedDiffTensor bd) {
            IDiffTensor u = bd.unwrap();
            if (u instanceof RereDiffTensor rp) return rp;
            if (u instanceof ConstantDiffTensor cdt) return cdt.diffCarrier();
            return null;
        }
        if (t instanceof ConstantDiffTensor cdt) return cdt.diffCarrier();
        return null;
    }

    /**
     * Value-only carrier for loss targets. Accepts any {@link IDiffTensor}
     * (including {@code ConstantDiffTensor}) without a hard cast — the five
     * sibling losses previously CCE'd on constant targets (AD-HIGH-7).
     * Never mutates the caller's tensor (AD-MED-18).
     */
    public static RereDiffTensor unwrapTarget(IDiffTensor target) {
        if (target instanceof RereDiffTensor rt) return rt;
        RereDiffTensor carrier = new RereDiffTensor(target.toFloatArray(), target.shape());
        carrier.setRequiresGrad(false);
        return carrier;
    }

    // ==================== BinaryBackward interface ====================

    /** Functional interface for binary operation gradient computation. */
    @FunctionalInterface
    public interface BinaryBackward {
        double apply(double grad, double aVal, double bVal);
    }

    // ==================== Shape utilities ====================

    /**
     * Compute the reduced shape after reducing along a dimension.
     *
     * @param shape    original shape
     * @param dim      reduction dimension
     * @param keepdim  whether to keep the dimension as size 1
     * @return the shape after reduction
     */
    public static int[] reducedShape(int[] shape, int dim, boolean keepdim) {
        if (keepdim) {
            int[] r = shape.clone();
            r[dim] = 1;
            return r;
        }
        // Reducing a 1D tensor produces a scalar (shape [1]), not an empty shape.
        // Empty shape is invalid for TensorShape (throws "Shape cannot be null or empty").
        if (shape.length == 1) return new int[]{1};
        int[] r = new int[shape.length - 1];
        int idx = 0;
        for (int i = 0; i < shape.length; i++) if (i != dim) r[idx++] = shape[i];
        return r;
    }

    /** Compute total number of elements from a shape array. */
    public static long computeSize(int[] shape) {
        long size = 1;
        for (int d : shape) size *= d;
        return size;
    }

    // ==================== Index utilities ====================

    /** Convert a flat index to multi-dimensional indices. */
    public static int[] unlinearizeInt(int flat, int[] shape) {
        int[] idx = new int[shape.length];
        int remaining = flat;
        for (int j = shape.length - 1; j >= 0; j--) {
            idx[j] = remaining % shape[j];
            remaining /= shape[j];
        }
        return idx;
    }

    /** Convert multi-dimensional indices to a flat index (row-major). */
    public static int flatIndex(int[] indices, int[] shape) {
        int idx = 0;
        int stride = 1;
        for (int j = shape.length - 1; j >= 0; j--) {
            idx += indices[j] * stride;
            stride *= shape[j];
        }
        return idx;
    }

    // ==================== Broadcast utilities ====================

    /**
     * Read a value from a broadcasted source array at the given result index.
     * Standard NumPy broadcast semantics: dimensions of size 1 are stretched.
     */
    public static float broadcastGetFlat(int[] resultIdx, float[] srcData, int[] srcShape, int[] resultShape) {
        // H9/§7e: rank-1 sources always right-align to the LAST dim and TILE
        // ([C]+[B,C] reads bias[j%C]; [2]+[4,4] tiles [a,b,a,b]). The un-modulo'd
        // coord below read out of bounds for non-divisible last dims.
        if (srcShape.length == 1) {
            return srcData[resultIdx[resultShape.length - 1] % srcShape[0]];
        }
        int diff = resultShape.length - srcShape.length;
        int srcFlat = 0;
        int srcStride = 1;
        for (int j = srcShape.length - 1; j >= 0; j--) {
            int coord = (diff + j < resultShape.length) ? resultIdx[diff + j] : 0;
            int srcCoord = (srcShape[j] == 1) ? 0 : coord;
            srcFlat += srcCoord * srcStride;
            srcStride *= srcShape[j];
        }
        return srcData[srcFlat];
    }

    /**
     * Map a result index to a flat index in the source array under broadcast alignment.
     *
     * <p><b>§7e contract:</b> rank-1 sources ALWAYS right-align to the LAST dim of the
     * result and tile via modulo ({@code [C]+[B,C]} → index {@code j%C}; {@code [2]+[4,4]}
     * → {@code [a,b,a,b]}). This matches {@code TensorShape.broadcastShape} (rank-1 tiles
     * along the last axis), {@code RereFloatTensor.broadcastTo}, and
     * {@code broadcastGetFlat}. The previous first-dim-match left-align heuristic made
     * {@code [C]+[B,C]} broadcast by ROW whenever C matched dim 0 — AD learned a
     * different function than the non-AD path (self-consistent fwd/bwd, so gradient
     * checks passed while the model optimized the wrong broadcast).</p>
     */
    public static int flatIndexFromBroadcast(int[] resultIdx, int[] srcShape, int[] resultShape) {
        if (srcShape.length == 1) {
            return resultIdx[resultShape.length - 1] % srcShape[0];
        }
        int diff = resultShape.length - srcShape.length;
        int srcFlat = 0;
        int srcStride = 1;
        for (int j = srcShape.length - 1; j >= 0; j--) {
            int coord = (diff + j < resultShape.length) ? resultIdx[diff + j] : 0;
            int srcCoord = (srcShape[j] == 1) ? 0 : coord;
            srcFlat += srcCoord * srcStride;
            srcStride *= srcShape[j];
        }
        return srcFlat;
    }

    /**
     * Broadcast src data (in srcShape) to dst array (in dstShape).
     * Standard NumPy broadcast semantics: dimensions of size 1 are stretched.
     */
    public static void broadcastTo(float[] src, int[] srcShape, float[] dst, int[] dstShape) {
        int diff = dstShape.length - srcShape.length;
        long dstSize = 1;
        for (int d : dstShape) dstSize *= d;
        if (dstSize > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                "broadcastTo: tensor too large for int-indexed broadcast (" + dstSize + " elements)");
        }
        // §7a exception: broadcast requires per-element index mapping (non-contiguous access).
        // No accelerated alternative exists; FloatVectorComputer operates on contiguous arrays.
        for (long flat = 0; flat < dstSize; flat++) {
            int[] dstIdx = unlinearizeInt((int) flat, dstShape);
            int srcFlat = flatIndexFromBroadcast(dstIdx, srcShape, dstShape);
            dst[(int) flat] = src[srcFlat];
        }
    }

    /**
     * Sum-reduce a broadcasted gradient array back to the original (non-broadcasted) shape.
     * For each element in the broadcasted array, maps it to the corresponding original index
     * and accumulates the gradient.
     */
    public static void unbroadcastSum(float[] gradBC, int[] bcShape, float[] gradOrig, int[] origShape) {
        long bcSize = 1;
        for (int d : bcShape) bcSize *= d;
        // Guard: int-indexed broadcast cannot handle >2^31 elements (silent int overflow)
        if (bcSize > Integer.MAX_VALUE) {
            throw new IllegalArgumentException(
                "unbroadcastSum: tensor too large for int-indexed broadcast (" + bcSize + " elements)");
        }
        // §7a exception: unbroadcast requires per-element index mapping (non-contiguous access).
        // No accelerated alternative exists; FloatVectorComputer operates on contiguous arrays.
        for (long bcFlat = 0; bcFlat < bcSize; bcFlat++) {
            int[] bcIdx = unlinearizeInt((int) bcFlat, bcShape);
            int origFlat = flatIndexFromBroadcast(bcIdx, origShape, bcShape);
            gradOrig[origFlat] += gradBC[(int) bcFlat];
        }
    }

    // ==================== Op tag utilities ====================

    /** Map common element-wise op tags to {@link UniversalOperation} for SIMD forward acceleration. */
    public static UniversalOperation tagToUniversalOp(String tag) {
        return switch (tag) {
            case "exp"     -> UniversalOperation.EXP;
            case "log"     -> UniversalOperation.LOG;
            case "sqrt"    -> UniversalOperation.SQRT;
            case "relu"    -> UniversalOperation.RELU;
            case "sigmoid" -> UniversalOperation.SIGMOID;
            case "tanh"    -> UniversalOperation.TANH;
            case "abs"     -> UniversalOperation.ABS;
            case "sin"     -> UniversalOperation.SIN;
            case "cos"     -> UniversalOperation.COS;
            case "gelu"    -> UniversalOperation.GELU;
            case "tan"     -> UniversalOperation.TAN;
            // square, silu, mish, elu, leakyRelu, selu, softplus, hardtanh, clamp
            // have no corresponding UniversalOperation enum entry yet; fall back to scalar
            default        -> null;
        };
    }

    // ==================== Symbolic backward factories ====================

    /**
     * Creates a symbolic backward factor for unary ops, expressed as tensor operations
     * on {@code xRef} so that tape-of-tape AD (MixedMode.hvp) can propagate gradients
     * back to the primal variables.
     *
     * <p>For ops with non-zero second derivative (exp, log, sigmoid, etc.), returns a
     * proper tensor expression like {@code xRef.exp()}. For ops with zero second
     * derivative (relu, abs, etc.) or complex ops (gelu, mish), returns a tensor
     * that is numerically correct but connected to xRef via {@code xRef.mul(0).add(…)}
     * so backward() reaches xRef with zero gradient.</p>
     *
     * @return a differentiable tensor factor, never null
     */
    public static IDiffTensor symbolicUnaryFactor(String tag, RereDiffTensor xRef,
                                                   DoubleBinaryOperator backward,
                                                   float[] xData, double scalarParam) {
        int n = xData.length;
        int[] shape = xRef.shape();
        IDiffTensor factor = switch (tag) {
            case "exp"     -> xRef.exp();
            case "log"     -> xRef.reciprocal();
            case "sqrt"    -> xRef.pow(-0.5f).mul(0.5f);
            case "sin"     -> xRef.cos();
            case "cos"     -> xRef.sin().neg();
            case "tan"     -> { IDiffTensor c = xRef.cos(); yield c.pow(2).reciprocal(); }
            case "sigmoid" -> { IDiffTensor s = xRef.sigmoid(); yield s.mul(s.neg().add(1.0f)); }
            case "tanh"    -> { IDiffTensor t = xRef.tanh(); yield t.square().neg().add(1.0f); }
            case "square"  -> xRef.mul(2.0f);
            case "silu"    -> {
                IDiffTensor s = xRef.sigmoid();
                yield s.add(xRef.mul(s).mul(s.neg().add(1.0f)));
            }
            case "softplus" -> {
                float beta = Double.isNaN(scalarParam) ? 1.0f : (float) scalarParam;
                yield xRef.mul(beta).sigmoid();
            }
            // Ops where second derivative is zero or not practically expressible:
            // relu, leakyRelu, elu, selu, gelu, mish, abs, neg, clamp, hardtanh
            default        -> null;
        };
        if (factor != null) return factor;
        // Fallback: constant factor connected to xRef via mul(0) so gradient can flow
        // (as zero) back to xRef. Correct for ops with zero second derivative.
        float[] f = new float[n];
        for (int i = 0; i < n; i++) f[i] = (float) backward.applyAsDouble(1.0, xData[i]);
        return xRef.mul(0.0f).add(IDiffTensor.constantTensor(f, shape));
    }

    /** Add symbolicBackwardFn that broadcasts scalar g to inputShape. */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> sumGradFn(int[] inputShape) {
        int[] shapeCopy = inputShape.clone();
        long n = 1;
        for (int d : inputShape) n *= d;
        long totalN = n;
        return g -> {
            float[] ones = new float[Math.toIntExact(totalN)];
            java.util.Arrays.fill(ones, 1.0f);
            return new IDiffTensor[]{ g.mul(IDiffTensor.constantTensor(ones, shapeCopy)) };
        };
    }

    /** Add symbolicBackwardFn that broadcasts g to inputShape, multiplied by element-wise factor. */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> broadcastGradFn(int[] inputShape, float[] factor) {
        int[] shapeCopy = inputShape.clone();
        float[] factorCopy = factor.clone();
        return g -> new IDiffTensor[]{ g.mul(IDiffTensor.constantTensor(factorCopy, shapeCopy)) };
    }

    /** Add symbolicBackwardFn for sum along dim: unsqueeze scalar g and multiply by factor.
     *  Connects factor to xRef via mul(0) so tape-of-tape gradients can flow back. */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> dimSumGradFn(
            int[] inputShape, int dim, float[] factor, RereDiffTensor xRef) {
        int[] shapeCopy = inputShape.clone();
        float[] factorCopy = factor.clone();
        int dimCopy = dim;
        RereDiffTensor xRefCopy = xRef;
        return g -> {
            IDiffTensor expanded = g.unsqueeze(dimCopy);
            IDiffTensor factorTensor = xRefCopy.mul(0.0f)
                .add(IDiffTensor.constantTensor(factorCopy, shapeCopy));
            return new IDiffTensor[]{ expanded.mul(factorTensor) };
        };
    }

    /** Add symbolicBackwardFn for scalar op: g * backward(1, x). */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> scalarOpGradFn(
            DoubleBinaryOperator backward, float[] xData, int[] shape) {
        float[] xCopy = xData.clone();
        int[] shapeCopy = shape.clone();
        return g -> {
            int n = xCopy.length;
            float[] factor = new float[n];
            for (int i = 0; i < n; i++) factor[i] = (float) backward.applyAsDouble(1.0, xCopy[i]);
            return new IDiffTensor[]{ g.mul(IDiffTensor.constantTensor(factor, shapeCopy)) };
        };
    }

    /** Symbolic backward for same-shape binary ops: returns gradient for each requiresGrad input.
     *  Connects factors to tensor references via mul(0) so tape-of-tape gradients flow back. */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> binarySameSymbolicFn(
            int n, BinaryBackward gradA, BinaryBackward gradB,
            float[] aData, float[] bData, int[] shape,
            boolean hasA, boolean hasB,
            RereDiffTensor aRef, RereDiffTensor bRef) {
        float[] aCopy = aData.clone();
        float[] bCopy = bData.clone();
        int[] shapeCopy = shape.clone();
        RereDiffTensor aRefCopy = aRef;
        RereDiffTensor bRefCopy = bRef;
        return g -> {
            float[] factA = new float[n];
            float[] factB = new float[n];
            for (int i = 0; i < n; i++) {
                factA[i] = (float) gradA.apply(1.0, aCopy[i], bCopy[i]);
                factB[i] = (float) gradB.apply(1.0, aCopy[i], bCopy[i]);
            }
            // Connect to input tensors via mul(0) so gradient can flow (as zero for add/sub).
            IDiffTensor tA = hasA ? g.mul(aRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factA, shapeCopy))) : null;
            IDiffTensor tB = hasB ? g.mul(bRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factB, shapeCopy))) : null;
            if (hasA && hasB) return new IDiffTensor[]{ tA, tB };
            return new IDiffTensor[]{ hasA ? tA : tB };
        };
    }

    /** Symbolic backward for broadcast binary ops: scatter-reduce gradient factor to original shape.
     *  Connects factors to tensor references via mul(0) so tape-of-tape gradients flow back. */
    public static java.util.function.Function<IDiffTensor, IDiffTensor[]> binaryBroadcastSymbolicFn(
            int n, BinaryBackward gradA, BinaryBackward gradB,
            float[] bcA, float[] bcB,
            int[] sA, int[] sB, int[] resultShape,
            boolean hasA, boolean hasB,
            RereDiffTensor aRef, RereDiffTensor bRef) {
        float[] bcACopy = bcA.clone();
        float[] bcBCopy = bcB.clone();
        int[] sACopy = sA.clone();
        int[] sBCopy = sB.clone();
        int[] rShapeCopy = resultShape.clone();
        RereDiffTensor aRefCopy = aRef;
        RereDiffTensor bRefCopy = bRef;
        return g -> {
            if (hasA && hasB) {
                int aTotal = (int) computeSize(sACopy);
                int bTotal = (int) computeSize(sBCopy);
                float[] factA = new float[aTotal];
                float[] factB = new float[bTotal];
                for (int i = 0; i < n; i++) {
                    int[] idx = unlinearizeInt(i, rShapeCopy);
                    factA[flatIndexFromBroadcast(idx, sACopy, rShapeCopy)] += (float) gradA.apply(1.0, bcACopy[i], bcBCopy[i]);
                    factB[flatIndexFromBroadcast(idx, sBCopy, rShapeCopy)] += (float) gradB.apply(1.0, bcACopy[i], bcBCopy[i]);
                }
                return new IDiffTensor[]{
                    g.mul(aRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factA, sACopy))),
                    g.mul(bRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factB, sBCopy)))
                };
            } else if (hasA) {
                int aTotal = (int) computeSize(sACopy);
                float[] factA = new float[aTotal];
                for (int i = 0; i < n; i++) {
                    int[] idx = unlinearizeInt(i, rShapeCopy);
                    factA[flatIndexFromBroadcast(idx, sACopy, rShapeCopy)] += (float) gradA.apply(1.0, bcACopy[i], bcBCopy[i]);
                }
                return new IDiffTensor[]{
                    g.mul(aRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factA, sACopy)))
                };
            } else {
                int bTotal = (int) computeSize(sBCopy);
                float[] factB = new float[bTotal];
                for (int i = 0; i < n; i++) {
                    int[] idx = unlinearizeInt(i, rShapeCopy);
                    factB[flatIndexFromBroadcast(idx, sBCopy, rShapeCopy)] += (float) gradB.apply(1.0, bcACopy[i], bcBCopy[i]);
                }
                return new IDiffTensor[]{
                    g.mul(bRefCopy.mul(0.0f).add(IDiffTensor.constantTensor(factB, sBCopy)))
                };
            }
        };
    }
    // ==================== diagEmbed helpers ====================

    /** Decompose a flat row-major index into multi-dimensional coordinates. */
    public static int[] decomposeFlatIndex(long flat, int[] shape) {
        int[] coord = new int[shape.length];
        long rem = flat;
        for (int i = shape.length - 1; i >= 0; i--) {
            coord[i] = (int)(rem % shape[i]);
            rem /= shape[i];
        }
        return coord;
    }

    /** Build flat output index for diagEmbed: batchCoords with (row,col) at dim1/dim2. */
    public static int buildDiagEmbedOutputIndex(int[] batchCoord, int row, int col,
                                         int dim1, int dim2, int[] outShape) {
        int[] coord = new int[outShape.length];
        for (int i = 0, bi = 0; i < coord.length; i++) {
            if (i == dim1) coord[i] = row;
            else if (i == dim2) coord[i] = col;
            else coord[i] = batchCoord[bi++];
        }
        return flatIndex(coord, outShape);
    }
}
