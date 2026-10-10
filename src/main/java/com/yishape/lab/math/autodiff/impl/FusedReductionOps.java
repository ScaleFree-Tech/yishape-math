package com.yishape.lab.math.autodiff.impl;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IFloatVector;

/**
 * Fused element-wise + reduction operator chain.
 * Applies a sequence of element-wise ops followed by a reduction terminator
 * (softmax, normalize, layerNorm, sum, mean) as a chained SIMD-interpreter
 * sequence over one buffer (not a JIT single kernel), avoiding intermediate tensor allocations.
 *
 * <p>Built via {@code AD.fuseReduce(x).exp().relu().softmax()} or accessed directly.
 * The element-wise ops reuse the same {@link FusedOps.OpType} kernel logic.
 * Reduction-specific intermediate values (softmax output, norm values, etc.)
 * are saved for the backward pass.</p>
 *
 * @deprecated Use {@link TensorFusedReductionOps} for tensor-native fused reduction operations.
 */
@Deprecated
public class FusedReductionOps {

    private static final FloatVectorComputer COMPUTER = new FloatVectorComputer();

    private final RereDiffVector x;
    private final List<FusedOps.FusedOp> elementOps = new ArrayList<>();

    /** Reduction terminator kind. */
    enum ReduceOp {
        SOFTMAX, LOG_SOFTMAX, NORMALIZE, LAYER_NORM, SUM, MEAN
    }

    private ReduceOp reduceOp;
    private double reduceParam = Double.NaN;
    private double reduceParam2 = Double.NaN;

    public FusedReductionOps(RereDiffVector x) {
        this.x = x;
    }

    // ---- Element-wise builder methods (delegate to same FusedOp types) ----

    public FusedReductionOps exp()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.EXP, 0)); return this; }
    public FusedReductionOps log()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.LOG, 0)); return this; }
    public FusedReductionOps sqrt()   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SQRT, 0)); return this; }
    public FusedReductionOps square() { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SQUARE, 0)); return this; }
    public FusedReductionOps sigmoid() { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SIGMOID, 0)); return this; }
    public FusedReductionOps tanh()   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.TANH, 0)); return this; }
    public FusedReductionOps relu()   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.RELU, 0)); return this; }
    public FusedReductionOps abs()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.ABS, 0)); return this; }
    public FusedReductionOps neg()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.NEG, 0)); return this; }
    public FusedReductionOps sin()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SIN, 0)); return this; }
    public FusedReductionOps cos()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.COS, 0)); return this; }
    public FusedReductionOps tan()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.TAN, 0)); return this; }
    public FusedReductionOps gelu()   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.GELU, 0)); return this; }
    public FusedReductionOps reciprocal() { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.RECIPROCAL, 0)); return this; }
    public FusedReductionOps pow(double n)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.POW, n)); return this; }
    public FusedReductionOps add(double c)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.ADD_C, c)); return this; }
    public FusedReductionOps sub(double c)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SUB_C, c)); return this; }
    public FusedReductionOps mul(double c)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.MUL_C, c)); return this; }
    public FusedReductionOps div(double c)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.DIV_C, c)); return this; }
    public FusedReductionOps leakyRelu(double a) { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.LEAKY_RELU, a)); return this; }
    public FusedReductionOps elu(double a)   { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.ELU, a)); return this; }
    public FusedReductionOps selu()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SELU, 0)); return this; }
    public FusedReductionOps silu()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SILU, 0)); return this; }
    public FusedReductionOps mish()    { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.MISH, 0)); return this; }
    public FusedReductionOps softplus(double b) { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.SOFTPLUS, b)); return this; }
    public FusedReductionOps clamp(double min, double max) { elementOps.add(new FusedOps.FusedOp(FusedOps.OpType.CLAMP, min, max, null)); return this; }

    // ---- Reduction terminators ----

    public IDiffVector softmax() {
        this.reduceOp = ReduceOp.SOFTMAX;
        return compute();
    }

    public IDiffVector logSoftmax() {
        this.reduceOp = ReduceOp.LOG_SOFTMAX;
        return compute();
    }

    public IDiffVector normalize(double p) {
        this.reduceOp = ReduceOp.NORMALIZE;
        this.reduceParam = p;
        return compute();
    }

    public IDiffVector sum() {
        this.reduceOp = ReduceOp.SUM;
        return compute();
    }

    public IDiffVector mean() {
        this.reduceOp = ReduceOp.MEAN;
        return compute();
    }

    public IDiffVector layerNorm(double eps) {
        this.reduceOp = ReduceOp.LAYER_NORM;
        this.reduceParam = eps;
        return compute();
    }

    // ---- Compute ----

    private IDiffVector compute() {
        if (reduceOp == null) {
            // No reduction — fall back to plain FusedOps
            if (elementOps.isEmpty()) return x;
            FusedOps fo = new FusedOps(x, elementOps);
            return fo.compute();
        }

        int n = x.getValue().size();
        float[] xData = x.getValue().getData();

        int numElem = elementOps.size();
        float[][] saved = null;
        float[] mid;
        final boolean midPooled;
        if (numElem > 0) {
            saved = new float[numElem][];
            for (int j = 0; j < numElem; j++) saved[j] = FloatAutodiffBufferPool.acquire(n);
            mid = forwardElementOpsWithSaved(xData, n, saved);
            midPooled = true;
        } else {
            mid = xData;
            midPooled = false;
        }

        // Apply reduction
        float[] result = null;
        float[] reduceSaved = null;

        switch (reduceOp) {
            case SOFTMAX -> {
                result = softmaxForward(mid, n);
                reduceSaved = result.clone(); // save softmax output for backward
            }
            case LOG_SOFTMAX -> {
                float[] sm = new float[n];
                result = logSoftmaxForward(mid, n, sm);
                reduceSaved = sm; // save softmax output for backward
            }
            case NORMALIZE -> {
                // F-CRIT-7: when numElem==0, mid aliases the LIVE input leaf storage
                // (x.getValue().getData()). normalizeForward writes the normalized
                // values back into x — silently corrupting the input tensor for every
                // other graph node. Clone before normalizing unless mid is already a
                // private pooled buffer.
                float[] target = midPooled ? mid : mid.clone();
                float norm = normalizeForward(target, n, reduceParam);
                result = target; // normalized copy (or private pooled buffer)
                reduceSaved = new float[]{norm};
            }
            case LAYER_NORM -> {
                float[] stats = new float[2]; // [mean, invStd]
                result = layerNormForward(mid, n, reduceParam, stats);
                reduceSaved = stats;
            }
            case SUM -> {
                float s = 0;
                for (int i = 0; i < n; i++) s += mid[i];
                result = new float[]{s};
            }
            case MEAN -> {
                float s = 0;
                for (int i = 0; i < n; i++) s += mid[i];
                result = new float[]{s / n};
            }
        }

        RereDiffVector self = this.x;

        // Capture for backward
        final int fn = n;
        final int fNumElem = numElem;
        final float[][] fSaved = saved;
        final float[] fReduceSaved = reduceSaved;
        final float[] fResult = result;
        final float[] fMid = (reduceOp == ReduceOp.NORMALIZE) ? mid.clone() : mid;
        final float[] fMidPooled = midPooled ? mid : null;
        final float[] fXData = (numElem > 0) ? xData : null;

        Consumer<IFloatVector> backwardFn = (gradOut) -> {
            float[] buf = FloatAutodiffBufferPool.acquire(fn);
            float[] gd = gradOut.getData();

            // Step 1: Reduction backward → produce gradient w.r.t. mid
            switch (reduceOp) {
                case SOFTMAX -> reductionBackwardSoftmax(gd, fReduceSaved, buf, fn);
                case LOG_SOFTMAX -> reductionBackwardLogSoftmax(gd, fReduceSaved, buf, fn);
                case NORMALIZE -> reductionBackwardNormalize(gd, fMid, fReduceSaved, buf, fn, reduceParam);
                case LAYER_NORM -> reductionBackwardLayerNorm(gd, fMid, fReduceSaved, buf, fn, reduceParam);
                case SUM -> {
                    float g = gd[0];
                    for (int i = 0; i < fn; i++) buf[i] = g;
                }
                case MEAN -> {
                    float g = gd[0] / fn;
                    for (int i = 0; i < fn; i++) buf[i] = g;
                }
            }

            // Step 2: Element-wise backward chain (reverse order)
            if (fNumElem > 0) {
                for (int j = fNumElem - 1; j >= 0; j--) {
                    FusedOps.FusedOp op = elementOps.get(j);
                    float[] inputVals = fSaved[j];
                    for (int i = 0; i < fn; i++) {
                        float inputV = inputVals[i];
                        buf[i] = (float) applyElementGradient(op, buf[i], inputV);
                    }
                }
            }

            self.accGradFromPooled(buf, fn);

            // Release pooled buffers
            if (fSaved != null) {
                for (int j = 0; j < fNumElem; j++) {
                    FloatAutodiffBufferPool.release(fSaved[j]);
                }
            }
            if (fMidPooled != null) {
                FloatAutodiffBufferPool.release(fMidPooled);
            }
        };

        List<RereDiffVector> inputs = new ArrayList<>();
        inputs.add(self);
        return RereDiffVector.createNonLeaf(result, inputs, backwardFn);
    }

    // ---- Element-wise forward helpers ----

    private float[] forwardElementOps(float[] xData, int n) {
        if (elementOps.isEmpty()) return xData;
        float[] cur = FloatAutodiffBufferPool.acquire(n);
        System.arraycopy(xData, 0, cur, 0, n);
        float[] next = FloatAutodiffBufferPool.acquire(n);
        for (FusedOps.FusedOp op : elementOps) {
            for (int i = 0; i < n; i++) {
                next[i] = (float) applyElementForward(op, cur[i]);
            }
            float[] tmp = cur; cur = next; next = tmp;
        }
        FloatAutodiffBufferPool.release(next);
        return cur;
    }

    private float[] forwardElementOpsWithSaved(float[] xData, int n, float[][] saved) {
        float[] cur = FloatAutodiffBufferPool.acquire(n);
        System.arraycopy(xData, 0, cur, 0, n);
        float[] next = FloatAutodiffBufferPool.acquire(n);
        for (int j = 0; j < elementOps.size(); j++) {
            System.arraycopy(cur, 0, saved[j], 0, n); // save input to this op
            FusedOps.FusedOp op = elementOps.get(j);
            for (int i = 0; i < n; i++) {
                next[i] = (float) applyElementForward(op, cur[i]);
            }
            float[] tmp = cur; cur = next; next = tmp;
        }
        FloatAutodiffBufferPool.release(next);
        return cur;
    }

    // ---- Reduction forward helpers ----

    static float[] softmaxForward(float[] x, int n) {
        FloatVectorComputer vc = COMPUTER;
        float maxVal = vc.reduceOperate(x, ReduceOperation.MAX);
        float[] shifted = vc.binaryOperate(x, maxVal, BinaryOperation.SUBTRACT);
        float[] expVals = vc.universalOperate(shifted, UniversalOperation.EXP, 0);
        float sumExp = vc.reduceOperate(expVals, ReduceOperation.SUM);
        return vc.binaryOperate(expVals, sumExp, BinaryOperation.DIVIDE);
    }

    static float[] logSoftmaxForward(float[] x, int n, float[] smOut) {
        FloatVectorComputer vc = COMPUTER;
        float maxVal = vc.reduceOperate(x, ReduceOperation.MAX);
        float[] shifted = vc.binaryOperate(x, maxVal, BinaryOperation.SUBTRACT);
        float[] expVals = vc.universalOperate(shifted, UniversalOperation.EXP, 0);
        float sumExp = vc.reduceOperate(expVals, ReduceOperation.SUM);
        float logSumExp = (float) (Math.log(sumExp) + maxVal);
        // smOut = expVals / sumExp (softmax probabilities)
        float[] sm = vc.binaryOperate(expVals, sumExp, BinaryOperation.DIVIDE);
        System.arraycopy(sm, 0, smOut, 0, n);
        // result = x - logSumExp
        return vc.binaryOperate(x, logSumExp, BinaryOperation.SUBTRACT);
    }

    static float normalizeForward(float[] x, int n, double p) {
        FloatVectorComputer vc = COMPUTER;
        float[] absVals = vc.universalOperate(x, UniversalOperation.ABS, 0);
        float[] powVals = vc.universalOperate(absVals, UniversalOperation.POW, (float) p);
        float normP = vc.reduceOperate(powVals, ReduceOperation.SUM);
        float norm = (float) Math.pow(normP, 1.0 / p);
        if (norm > 1e-12) {
            float[] normalized = vc.binaryOperate(x, norm, BinaryOperation.DIVIDE);
            System.arraycopy(normalized, 0, x, 0, n);
        }
        return norm;
    }

    static float[] layerNormForward(float[] x, int n, double eps, float[] stats) {
        FloatVectorComputer vc = COMPUTER;
        // mean = sum(x) / n
        float sum = vc.reduceOperate(x, ReduceOperation.SUM);
        float mean = sum / n;
        // var = sum((x - mean)^2) / n
        float[] centered = vc.binaryOperate(x, mean, BinaryOperation.SUBTRACT);
        float[] squared = vc.universalOperate(centered, UniversalOperation.POW, 2.0f);
        float varSum = vc.reduceOperate(squared, ReduceOperation.SUM);
        float var = varSum / n;
        float invStd = (float) (1.0 / Math.sqrt(var + eps));
        // result = (x - mean) * invStd
        float[] result = vc.binaryOperate(centered, invStd, BinaryOperation.MULTIPLY);
        stats[0] = mean;
        stats[1] = invStd;
        return result;
    }

    // ---- Reduction backward helpers ----

    static void reductionBackwardSoftmax(float[] grad, float[] y, float[] buf, int n) {
        float dot = 0;
        for (int i = 0; i < n; i++) dot += grad[i] * y[i];
        for (int i = 0; i < n; i++) buf[i] = y[i] * (grad[i] - dot);
    }

    static void reductionBackwardLogSoftmax(float[] grad, float[] sm, float[] buf, int n) {
        float sumGrad = 0;
        for (int i = 0; i < n; i++) sumGrad += grad[i];
        for (int i = 0; i < n; i++) buf[i] = grad[i] - sm[i] * sumGrad;
    }

    static void reductionBackwardNormalize(float[] grad, float[] y, float[] saved, float[] buf, int n, double p) {
        float norm = saved[0];
        if (norm < 1e-12) {
            for (int i = 0; i < n; i++) buf[i] = grad[i];
            return;
        }
        // y-based formula: dx_orig[i] = (grad[i] - sign(y[i]) * |y[i]|^(p-1) * sum_j(grad[j]*y[j])) / N
        float dot = 0;
        for (int i = 0; i < n; i++) dot += grad[i] * y[i];
        for (int i = 0; i < n; i++) {
            float yi = y[i];
            float signY = Math.signum(yi);
            buf[i] = (grad[i] - signY * (float) Math.pow(Math.abs(yi), p - 1) * dot) / norm;
        }
    }

    static void reductionBackwardLayerNorm(float[] grad, float[] x, float[] stats, float[] buf, int n, double eps) {
        float mean = stats[0];
        float invStd = stats[1];
        float sumGrad = 0;
        float sumGradXhat = 0;
        for (int i = 0; i < n; i++) {
            sumGrad += grad[i];
            sumGradXhat += grad[i] * (x[i] - mean) * invStd;
        }
        for (int i = 0; i < n; i++) {
            float xhat = (x[i] - mean) * invStd;
            buf[i] = invStd * (grad[i] - (sumGrad + xhat * sumGradXhat) / n);
        }
    }

    // ---- Element-wise kernel helpers ----

    static double applyElementForward(FusedOps.FusedOp op, double x) {
        return switch (op.type) {
            case EXP     -> Math.exp(x);
            case LOG     -> Math.log(x);
            case SQRT    -> Math.sqrt(x);
            case SQUARE  -> x * x;
            case SIGMOID -> 1.0f / (1.0f + (float) Math.exp(-x));
            case TANH    -> (float) Math.tanh(x);
            case RELU    -> Math.max(0, x);
            case ABS     -> Math.abs(x);
            case NEG     -> -x;
            case SIN     -> (float) Math.sin(x);
            case COS     -> (float) Math.cos(x);
            case TAN     -> (float) Math.tan(x);
            case GELU    -> x * 0.5f * (1.0f + (float) Math.tanh((float) Math.sqrt(2.0f / (float) Math.PI) * (x + 0.044715f * x * x * x)));
            case RECIPROCAL -> 1.0 / x;
            case POW     -> (float) Math.pow(x, op.param);
            case ADD_C   -> x + op.param;
            case SUB_C   -> x - op.param;
            case MUL_C   -> x * op.param;
            case DIV_C   -> x / op.param;
            case RSUB_C  -> op.param - x;
            case RDIV_C  -> op.param / x;
            case CLAMP   -> Math.max(op.param, Math.min(op.param2, x));
            case LEAKY_RELU -> x >= 0 ? x : op.param * x;
            case ELU     -> x >= 0 ? x : op.param * ((float) Math.exp(x) - 1);
            case SELU    -> { float a=1.6732632423543778f, s=1.0507009873554804f; yield s * (x >= 0 ? x : a * ((float) Math.exp(x) - 1)); }
            case SILU    -> x / (1.0f + (float) Math.exp(-x));
            case MISH    -> x * (float) Math.tanh((float) Math.log1p((float) Math.exp(x)));
            case SOFTPLUS -> {
                float bx = (float) (op.param * x);
                // Overflow guard (H10): exp(bx) overflows to Inf for bx ≳ 88 in float32,
                // making forward Inf and backward NaN. Matches DiffTensorUnary's bx>20 branch.
                yield bx > 20 ? x : (float) Math.log1p((float) Math.exp(bx)) / op.param;
            }
            case HARDTANH -> Math.max(op.param, Math.min(op.param2, x));
            default -> x;
        };
    }

    static double applyElementGradient(FusedOps.FusedOp op, double grad, double input) {
        return switch (op.type) {
            case EXP     -> grad * (float) Math.exp(input);
            case LOG     -> grad / input;
            case SQRT    -> grad / (2.0f * (float) Math.sqrt(input));
            case SQUARE  -> grad * 2.0 * input;
            case SIGMOID -> { float s = 1.0f/(1.0f+(float) Math.exp(-input)); yield grad * s * (1.0f - s); }
            case TANH    -> { float t = (float) Math.tanh(input); yield grad * (1.0f - t * t); }
            case RELU    -> input > 0 ? grad : 0;
            case ABS     -> input >= 0 ? grad : -grad;  // subgradient=1 at x=0, consistent with DiffTensorUnary/TensorFusedOps
            case NEG     -> -grad;
            case SIN     -> grad * (float) Math.cos(input);
            case COS     -> -grad * (float) Math.sin(input);
            case TAN     -> { float c = (float) Math.cos(input); yield grad / (c * c); }
            case GELU    -> {
                float c = (float) Math.sqrt(2.0f / (float) Math.PI);
                float t = (float) Math.tanh(c * (input + 0.044715f * input * input * input));
                float dt = 1.0f - t * t;
                float dx = (float) (c * (1.0f + 3.0f * 0.044715f * input * input));
                yield grad * (0.5f * (1.0f + t) + 0.5f * input * dt * dx);
            }
            case RECIPROCAL -> -grad / (input * input);
            case POW     -> grad * op.param * (float) Math.pow(input, op.param - 1);
            case ADD_C   -> grad;
            case SUB_C   -> grad;
            case MUL_C   -> grad * op.param;
            case DIV_C   -> grad / op.param;
            case RSUB_C  -> -grad;
            case RDIV_C  -> -grad * op.param / (input * input);
            case CLAMP   -> (input >= op.param && input <= op.param2) ? grad : 0;
            case LEAKY_RELU -> input >= 0 ? grad : grad * op.param;
            case ELU     -> input >= 0 ? grad : grad * op.param * (float) Math.exp(input);
            case SELU    -> {
                float a=1.6732632423543778f, s=1.0507009873554804f;
                yield s * (input >= 0 ? grad : grad * a * (float) Math.exp(input));
            }
            case SILU    -> {
                float s = 1.0f/(1.0f+(float) Math.exp(-input));
                yield grad * (s + input * s * (1.0f - s));
            }
            case MISH    -> {
                float sp = (float) Math.log1p((float) Math.exp(input));
                float t = (float) Math.tanh(sp);
                float sig = 1.0f/(1.0f+(float) Math.exp(-input));
                yield grad * (t + input * (1.0f - t*t) * sig);
            }
            case SOFTPLUS -> {
                // sigmoid form with overflow guard — e/(1+e) yields NaN once exp overflows
                float bx = (float) (op.param * input);
                float sig = bx > 20 ? 1.0f : (float) (1.0 / (1.0 + Math.exp(-bx)));
                yield grad * sig;
            }
            case HARDTANH -> (input >= op.param && input <= op.param2) ? grad : 0;
            default -> grad;
        };
    }
}
