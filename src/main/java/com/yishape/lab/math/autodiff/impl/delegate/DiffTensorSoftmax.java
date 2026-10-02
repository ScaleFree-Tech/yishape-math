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
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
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
import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.ConstantDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorSoftmax {
    private DiffTensorSoftmax() { /* utility class */ }

    private static final FloatVectorComputer COMPUTER = new FloatVectorComputer();

// ==================== Softmax / logSoftmax ====================

public static IDiffTensor softmax(RereDiffTensor tensor, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.softmax(d));
    int[] s = tensor.shape();
    int outer = 1;
    for (int i = 0; i < d; i++) outer *= s[i];
    int reduce = s[d];
    int inner = 1;
    for (int i = d + 1; i < tensor.rank(); i++) inner *= s[i];

    float[] inData = tensor.value.toFloatArray();
    // Compute softmax: out = exp(x - max) / sum(exp(x - max))
    float[] out = new float[inData.length];
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float maxVal = Float.NEGATIVE_INFINITY;
            for (int r = 0; r < reduce; r++) {
                float v = inData[(o * reduce + r) * inner + i];
                if (v > maxVal) maxVal = v;
            }
            float sumExp = 0;
            for (int r = 0; r < reduce; r++) {
                int idx = (o * reduce + r) * inner + i;
                float expVal = (float) Math.exp(inData[idx] - maxVal);
                out[idx] = expVal;
                sumExp += expVal;
            }
            for (int r = 0; r < reduce; r++) {
                int idx = (o * reduce + r) * inner + i;
                out[idx] /= sumExp;
            }
        }
    }
    int fOuter = outer, fReduce = reduce, fInner = inner;
    float[] sm = out.clone();
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int total = fOuter * fReduce * fInner;
        float[] inGrad = FloatAutodiffBufferPool.acquire(total);
        for (int o = 0; o < fOuter; o++) {
            for (int i = 0; i < fInner; i++) {
                float dot = 0;
                for (int r = 0; r < fReduce; r++) {
                    int idx = (o * fReduce + r) * fInner + i;
                    dot += self.grad[idx] * sm[idx];
                }
                for (int r = 0; r < fReduce; r++) {
                    int idx = (o * fReduce + r) * fInner + i;
                    inGrad[idx] = (float) (sm[idx] * (self.grad[idx] - dot));
                }
            }
        }
        input.accGradFromPooled(inGrad, total);
    };
    RereDiffTensor softmaxResult = new RereDiffTensor(out, s, List.of(tensor), bw, "softmax");
    // Symbolic backward: dx = y * (g - broadcast_sum_over_dim(y * g, dim)) (tape-of-tape)
    final float[] smSym = sm.clone();
    final int[] symShape = s.clone();
    final int symDim = d;
    softmaxResult.symbolicBackwardFn = g -> {
        IDiffTensor yRef = tensor.mul(0.0f).add(IDiffTensor.constantTensor(smSym, symShape));
        IDiffTensor weighted = yRef.mul(g);
        IDiffTensor weightedSum = weighted.sum(symDim, true);  // keepdim=true for broadcast
        return new IDiffTensor[]{ yRef.mul(g.sub(weightedSum)) };
    };
    return softmaxResult;
}

public static IDiffTensor logSoftmax(RereDiffTensor tensor, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.logSoftmax(d));
    IDiffTensor sm = DiffTensorSoftmax.softmax(tensor, d);
    if (!(sm instanceof RereDiffTensor rsm)) return tensor.toNonDiff(tensor.value.logSoftmax(d));

    int[] s = tensor.shape();
    int outer = 1;
    for (int i = 0; i < d; i++) outer *= s[i];
    int reduce = s[d];
    int inner = 1;
    for (int i = d + 1; i < tensor.rank(); i++) inner *= s[i];

    // M7: stable log-sum-exp forward — logsoftmax_i = x_i − max − logsumexp(x−max).
    // The previous exp→log(clamp(sm,1e-15)) floored small log-probs at ≈−34.5 while
    // backward used the unclamped softmax — forward/backward surfaces diverged on
    // large-logit inputs. §7a: arithmetic via FloatVectorComputer primitives; the
    // per-position loops below are memory gather/scatter of a contiguous row slice.
    FloatVectorComputer lvc = new FloatVectorComputer();
    float[] xData = tensor.value.toFloatArray();
    float[] smData = rsm.value.toFloatArray();
    float[] logData = new float[smData.length];
    float[] rowBuf = new float[reduce];
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int r = 0; r < reduce; r++) {
                rowBuf[r] = xData[(o * reduce + r) * inner + i];
            }
            float mx = lvc.reduceOperate(rowBuf, ReduceOperation.MAX);
            float[] shifted = lvc.binaryOperate(rowBuf, mx, BinaryOperation.SUBTRACT);
            float[] exps = lvc.universalOperate(shifted, UniversalOperation.EXP, 0f);
            float sumExp = lvc.reduceOperate(exps, ReduceOperation.SUM);
            float lse = mx + (float) Math.log(sumExp);
            float[] logRow = lvc.binaryOperate(rowBuf, lse, BinaryOperation.SUBTRACT);
            for (int r = 0; r < reduce; r++) {
                logData[(o * reduce + r) * inner + i] = logRow[r];
            }
        }
    }

    int fOuter = outer, fReduce = reduce, fInner = inner;
    float[] fSmData = smData;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int total = fOuter * fReduce * fInner;
        float[] inGrad = FloatAutodiffBufferPool.acquire(total);
        for (int o = 0; o < fOuter; o++) {
            for (int i = 0; i < fInner; i++) {
                float gSum = 0;
                for (int r = 0; r < fReduce; r++) {
                    int idx = (o * fReduce + r) * fInner + i;
                    gSum += self.grad[idx];
                }
                for (int r = 0; r < fReduce; r++) {
                    int idx = (o * fReduce + r) * fInner + i;
                    inGrad[idx] = (float) (self.grad[idx] - fSmData[idx] * gSum);
                }
            }
        }
        input.accGradFromPooled(inGrad, total);
    };
    RereDiffTensor logSmResult = new RereDiffTensor(logData, s, List.of(tensor), bw, "logSoftmax");
    // Symbolic backward: dx = g - sm * broadcast_sum(g, dim) (tape-of-tape)
    final float[] lsSmData = fSmData.clone();
    final int[] lsShape = s.clone();
    final int lsDim = d;
    logSmResult.symbolicBackwardFn = g -> {
        IDiffTensor smRef = tensor.mul(0.0f).add(IDiffTensor.constantTensor(lsSmData, lsShape));
        IDiffTensor gSum = g.sum(lsDim, true);
        return new IDiffTensor[]{ g.sub(smRef.mul(gSum)) };
    };
    return logSmResult;
}

public static IDiffTensor softmaxCrossEntropy(RereDiffTensor tensor, IFloatTensor labels, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    int[] s = tensor.shape();
    int r = tensor.rank();
    int outerSize = 1;
    for (int i = 0; i < d; i++) outerSize *= s[i];
    int classSize = s[d];
    int innerSize = 1;
    for (int i = d + 1; i < r; i++) innerSize *= s[i];
    int totalSamples = outerSize * innerSize;

    float[] logits = tensor.value.toFloatArray();
    float[] labelData = labels instanceof RereDiffTensor rl ? rl.value.toFloatArray() : labels.toFloatArray();

    float[] softmax = new float[logits.length];
    float totalLoss = 0;
    for (int o = 0; o < outerSize; o++) {
        for (int in = 0; in < innerSize; in++) {
            int base = (o * classSize) * innerSize + in;
            float mx = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < classSize; c++) {
                float v = logits[base + c * innerSize];
                if (v > mx) mx = v;
            }
            float sumExp = 0;
            for (int c = 0; c < classSize; c++) {
                float ex = (float) Math.exp(logits[base + c * innerSize] - mx);
                softmax[base + c * innerSize] = ex;
                sumExp += ex;
            }
            // AD-MED-11: dense forward now uses fused LSE like the sparse sibling —
            // -Σ y·log(max(p,1e-30)) clamped the loss to ~69 when true −log p was 200+.
            // Backward (softmax − label) is exactly the LSE gradient; unchanged below.
            float logSumExp = (float) Math.log(sumExp);
            float invSum = 1.0f / sumExp;
            for (int c = 0; c < classSize; c++) {
                softmax[base + c * innerSize] *= invSum;
                float y = labelData[base + c * innerSize];
                if (y != 0f) {
                    float logSoftmaxC = (logits[base + c * innerSize] - mx) - logSumExp;
                    totalLoss += -y * logSoftmaxC;
                }
            }
        }
    }
    float meanLoss = totalLoss / totalSamples;
    float[] resultData = new float[] { (float) meanLoss };
    int[] resultShape = new int[] { 1 };

    if (!tensor.requiresGrad) return new ConstantDiffTensor(new RereFloatTensor(resultData, resultShape));

    int fOuter = outerSize, fClassSize = classSize, fInner = innerSize, fTotal = totalSamples;
    float[] fSoftmax = softmax;
    float[] fLabelData = labelData;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        float gradScale = self.grad[0] / fTotal;
        int m = fSoftmax.length;
        float[] inGrad = FloatAutodiffBufferPool.acquire(m);
        // inGrad = gradScale * (softmax - label) — routed through the acceleration
        // chain (§7a) instead of a hand-written per-element loop. The arithmetic
        // runs on the tight input arrays (length m), NOT on the pooled inGrad
        // buffer: acquire(m) may return a slab-aligned buffer longer than m (see
        // accgradfrompooled-pooled-buffer-size-mismatch), which would break the
        // length-checked binary op. The result is then copied into the pooled
        // buffer for accGradFromPooled, which reads only [0, m).
        float[] labelSlice = fLabelData;
        if (fLabelData.length != m) {
            // M34: the previous copyOfRange silently zero-padded short labels, treating
            // missing samples as all-negative classes and biasing every gradient.
            throw new IllegalArgumentException(
                "softmaxCrossEntropy: label element count " + fLabelData.length
                + " != logits element count " + m);
        }
        float[] diff = COMPUTER.binaryOperate(fSoftmax, labelSlice, BinaryOperation.SUBTRACT);
        diff = COMPUTER.binaryOperate(diff, gradScale, BinaryOperation.MULTIPLY);
        System.arraycopy(diff, 0, inGrad, 0, m);
        input.accGradFromPooled(inGrad, m);
    };
    return new RereDiffTensor(resultData, resultShape, List.of(tensor), bw, "softmaxCrossEntropy");
}

/**
 * Fused softmax + cross-entropy with sparse integer labels (class indices).
 * Memory: O(B*C) for softmax probabilities (required for backward), but avoids
 * allocating a [B, C] one-hot tensor. Saves 5 intermediate graph nodes vs
 * the manual logSumExp→sub→gather→sum→div→neg chain.
 *
 * @param labels integer class indices, length = outerSize * innerSize, each in [0, classSize)
 * @param dim    the class dimension
 * @return scalar loss = mean(-log(softmax[target]))
 */
public static IDiffTensor softmaxCrossEntropySparse(RereDiffTensor tensor, int[] labels, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    int[] s = tensor.shape();
    int r = tensor.rank();
    int outerSize = 1;
    for (int i = 0; i < d; i++) outerSize *= s[i];
    int classSize = s[d];
    int innerSize = 1;
    for (int i = d + 1; i < r; i++) innerSize *= s[i];
    int totalSamples = outerSize * innerSize;
    if (labels.length != totalSamples) {
        throw new IllegalArgumentException(
            "labels length " + labels.length + " != totalSamples " + totalSamples);
    }

    float[] logits = tensor.value.toFloatArray();

    // Forward: fused log_softmax → -log_softmax[target] → mean
    // Numerically stable: log_softmax = (x - max) - log(sum(exp(x - max)))
    // Avoids: exp → divide → log roundtrip which loses precision when softmax[t] is small
    float[] softmax = new float[logits.length];
    float totalLoss = 0;
    for (int o = 0; o < outerSize; o++) {
        for (int in = 0; in < innerSize; in++) {
            int base = (o * classSize) * innerSize + in;
            float mx = Float.NEGATIVE_INFINITY;
            for (int c = 0; c < classSize; c++) {
                float v = logits[base + c * innerSize];
                if (v > mx) mx = v;
            }
            float sumExp = 0;
            for (int c = 0; c < classSize; c++) {
                float ex = (float) Math.exp(logits[base + c * innerSize] - mx);
                softmax[base + c * innerSize] = ex;
                sumExp += ex;
            }
            float logSumExp = (float) Math.log(sumExp);
            float invSum = 1.0f / sumExp;
            int t = labels[o * innerSize + in];
            if (t < 0 || t >= classSize) {
                throw new IllegalArgumentException(
                    "Label " + t + " out of range [0, " + classSize + ") at sample " + (o * innerSize + in));
            }
            for (int c = 0; c < classSize; c++) {
                softmax[base + c * innerSize] *= invSum;
            }
            // Fused log_softmax: (x[t] - max) - logSumExp
            // More stable than log(softmax[t]) when softmax[t] → 0
            float logSoftmaxT = (logits[base + t * innerSize] - mx) - logSumExp;
            totalLoss += -logSoftmaxT;
        }
    }
    float meanLoss = totalLoss / totalSamples;
    float[] resultData = new float[] { (float) meanLoss };
    int[] resultShape = new int[] { 1 };

    if (!tensor.requiresGrad) return new ConstantDiffTensor(new RereFloatTensor(resultData, resultShape));

    // Convert sparse int[] labels to a float[] tensor for GPU graph serialization.
    // GPU expects 2 inputs: (logits, labels). Labels are float(d) class indices.
    float[] labelsDouble = new float[labels.length];
    for (int i = 0; i < labels.length; i++) labelsDouble[i] = labels[i];
    RereDiffTensor labelsTensor = new RereDiffTensor(labelsDouble, new int[]{labels.length});
    // Labels are non-differentiable: detach ensures graph executor doesn't accumulate
    // gradient to them (Rust zeroes the labels grad buffer).
    labelsTensor.setRequiresGrad(false);

    int fOuter = outerSize, fClassSize = classSize, fInner = innerSize, fTotal = totalSamples;
    float[] fSoftmax = softmax;
    int[] fLabels = labels.clone();
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        float gradScale = self.grad[0] / fTotal;
        int m = fSoftmax.length;
        float[] inGrad = FloatAutodiffBufferPool.acquire(m);
        System.arraycopy(fSoftmax, 0, inGrad, 0, m);
        // Subtract 1 at target positions: grad = (softmax - oneHot) / totalSamples.
        // The scatter over sparse label positions is a structural index update (not a
        // vectorizable flat loop); the final contiguous scale is routed through the
        // acceleration chain (§7a).
        for (int o = 0; o < fOuter; o++) {
            for (int in = 0; in < fInner; in++) {
                int t = fLabels[o * fInner + in];
                int idx = (o * fClassSize + t) * fInner + in;
                inGrad[idx] -= 1.0f;
            }
        }
        inGrad = COMPUTER.binaryOperate(inGrad, gradScale, BinaryOperation.MULTIPLY);
        input.accGradFromPooled(inGrad, m);
    };
    return new RereDiffTensor(resultData, resultShape, List.of(tensor, labelsTensor), bw, "softmaxCrossEntropySparse");
}

// ==================== cumsum / cumprod ====================

public static IDiffTensor cumsum(RereDiffTensor tensor, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.cumsum(d));
    int[] s = tensor.shape();
    int outer = 1;
    for (int i = 0; i < d; i++) outer *= s[i];
    int reduce = s[d];
    int inner = 1;
    for (int i = d + 1; i < tensor.rank(); i++) inner *= s[i];

    float[] vals = tensor.value.toFloatArray();
    float[] result = new float[vals.length];
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float sum = 0;
            for (int r = 0; r < reduce; r++) {
                int idx = (o * reduce + r) * inner + i;
                sum += vals[idx];
                result[idx] = sum;
            }
        }
    }
    int fOuter = outer, fReduce = reduce, fInner = inner;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int total = fOuter * fReduce * fInner;
        float[] inGrad = FloatAutodiffBufferPool.acquire(total);
        for (int o = 0; o < fOuter; o++) {
            for (int i = 0; i < fInner; i++) {
                float cum = 0;
                for (int r = fReduce - 1; r >= 0; r--) {
                    int idx = (o * fReduce + r) * fInner + i;
                    cum += self.grad[idx];
                    inGrad[idx] = cum;
                }
            }
        }
        input.accGradFromPooled(inGrad, total);
    };
    return new RereDiffTensor(result, s, List.of(tensor), bw, "cumsum");
}

public static IDiffTensor cumprod(RereDiffTensor tensor, int dim) {
    int d = (dim < 0 ? dim + tensor.rank() : dim);
    if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.cumprod(d));
    int[] s = tensor.shape();
    int outer = 1;
    for (int i = 0; i < d; i++) outer *= s[i];
    int reduce = s[d];
    int inner = 1;
    for (int i = d + 1; i < tensor.rank(); i++) inner *= s[i];

    float[] vals = tensor.value.toFloatArray();
    float[] result = new float[vals.length];
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float prod = 1;
            for (int r = 0; r < reduce; r++) {
                int idx = (o * reduce + r) * inner + i;
                prod *= vals[idx];
                result[idx] = prod;
            }
        }
    }
    int fOuter = outer, fReduce = reduce, fInner = inner;
    float[] savedVals = vals;
    float[] savedResult = result;
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor input = self.inputs.get(0);
        int total = fOuter * fReduce * fInner;
        float[] inGrad = FloatAutodiffBufferPool.acquire(total);
        for (int o = 0; o < fOuter; o++) {
            for (int i = 0; i < fInner; i++) {
                // Correct formula for cumprod backward (handles zeros):
                // If fwd[r]!=0: dx[r] = totalFrom[r]/fwd[r]
                // If fwd[r]=0:   dx[r] = prefix + sum_{k>r, fwd[k]!=0} prefix * suffix(k)
                // totalFrom: backward cumulative sum of y (structural DP, sequential).
                float[] totalFrom = new float[fReduce];
                totalFrom[fReduce - 1] = savedResult[(o * fReduce + fReduce - 1) * fInner + i];
                for (int r = fReduce - 2; r >= 0; r--) {
                    totalFrom[r] = savedResult[(o * fReduce + r) * fInner + i] + totalFrom[r + 1];
                }
                float prefix = 1.0f;
                for (int r = 0; r < fReduce; r++) {
                    int idx = (o * fReduce + r) * fInner + i;
                    if (Math.abs(savedVals[idx]) > 1e-15f) {
                        inGrad[idx] = totalFrom[r] / savedVals[idx];
                    } else {
                        // fwd[r]=0: dx[r] = prefix * (1 + sum_{k>r} x[r+1]*...*x[k])
                        //   = x[0]*...*x[r-1] + sum_{k>r, x[k]!=0} x[0]*...*x[k-1]
                        inGrad[idx] = prefix; // k=r term
                        float suffix = 1.0f;
                        for (int k = r + 1; k < fReduce; k++) {
                            int kidx = (o * fReduce + k) * fInner + i;
                            if (Math.abs(savedVals[kidx]) > 1e-15f) {
                                suffix *= savedVals[kidx]; // suffix = x[r+1]*...*x[k] (inclusive)
                                inGrad[idx] += prefix * suffix;
                            }
                        }
                    }
                    prefix *= savedVals[idx];
                }
            }
        }
        input.accGradFromPooled(inGrad, total);
    };
    return new RereDiffTensor(result, s, List.of(tensor), bw, "cumprod");
}

// ==================== argmax / argmin ====================

public static IDiffTensor argmax(RereDiffTensor tensor, int dim) {
    IFloatTensor r = tensor.value.argmax(dim);
    return tensor.toNonDiff(r);
}

public static IDiffTensor argmin(RereDiffTensor tensor, int dim) {
    IFloatTensor r = tensor.value.argmin(dim);
    return tensor.toNonDiff(r);
}

}
