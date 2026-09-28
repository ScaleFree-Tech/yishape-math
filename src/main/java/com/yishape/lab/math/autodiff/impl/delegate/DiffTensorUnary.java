package com.yishape.lab.math.autodiff.impl.delegate;

import com.yishape.lab.math.autodiff.impl.DiffTensorUtil;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.FloatAutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;

/**
 * Element-wise unary operations extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorUnary {
    private DiffTensorUnary() { /* utility class */ }

    // Float functional interfaces (Java stdlib has no FloatUnaryOperator/FloatBinaryOperator)
    @FunctionalInterface
    interface FloatUnaryOperator { float applyAsFloat(float operand); }
    @FunctionalInterface
    interface FloatBinaryOperator { float applyAsFloat(float left, float right); }

    // ==================== Simple delegations ====================

    public static IDiffTensor neg(RereDiffTensor tensor) { return unaryOp(tensor, x -> -x, (g, x) -> -g, "neg"); }
    public static IDiffTensor abs(RereDiffTensor tensor) { return unaryOp(tensor, Math::abs, (g, x) -> x >= 0 ? g : -g, "abs"); }
    private static final double SQRT_EPS = 1e-15;
    public static IDiffTensor sqrt(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.sqrt(x),
            (g, x) -> (float)(g / (2.0 * Math.sqrt(Math.max(x, SQRT_EPS)))),
            "sqrt");
    }
    public static IDiffTensor exp(RereDiffTensor tensor) { return unaryOpSelf(tensor, x -> (float) Math.exp(x), (g, y) -> g * y, "exp"); }
    private static final double LOG_EPS = 1e-15;
    public static IDiffTensor log(RereDiffTensor tensor) {
        // Forward runs via UniversalOperation.LOG (Math.log, unclamped) when the
        // value is a RereFloatTensor; the clamp in the lambda is only a fallback.
        // Backward divides by max(|x|, LOG_EPS): for |x| > LOG_EPS this is the exact
        // 1/x derivative (sign-correct since |x|==x for x>0, the valid domain); for
        // tiny |x| it clamps the gradient magnitude to 1/LOG_EPS to avoid explosion.
        return unaryOp(tensor,
            x -> (float) Math.log(Math.max(x, LOG_EPS)),
            (g, x) -> (float)(g / Math.max(Math.abs(x), LOG_EPS)),
            "log");
    }
    public static IDiffTensor sin(RereDiffTensor tensor) { return unaryOp(tensor, x -> (float) Math.sin(x), (g, x) -> (float)(g * Math.cos(x)), "sin"); }
    public static IDiffTensor cos(RereDiffTensor tensor) { return unaryOp(tensor, x -> (float) Math.cos(x), (g, x) -> (float)(-g * Math.sin(x)), "cos"); }
    public static IDiffTensor tan(RereDiffTensor tensor) { return unaryOp(tensor, x -> (float) Math.tan(x), (g, x) -> { float c = (float) Math.cos(x); return g / (c * c); }, "tan"); }

    // Math.sinh(710) overflows to Infinity in double — clamp the forward to stay finite.
    // In float32, cosh(~89) overflows Float.MAX_VALUE, so clamp at 88.
    private static final double SINH_COSH_MAX = 88.0;

    public static IDiffTensor arcsin(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> { if (x < -1.0f || x > 1.0f) throw new ArithmeticException("arcsin domain: |x| <= 1, got " + x); return (float) Math.asin(x); },
            (g, x) -> (float)(g / Math.sqrt(Math.max(1.0 - x * x, 1e-15))), "arcsin");
    }
    public static IDiffTensor arccos(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> { if (x < -1.0f || x > 1.0f) throw new ArithmeticException("arccos domain: |x| <= 1, got " + x); return (float) Math.acos(x); },
            (g, x) -> (float)(-g / Math.sqrt(Math.max(1.0 - x * x, 1e-15))), "arccos");
    }
    public static IDiffTensor arctan(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.atan(x), (g, x) -> (float)(g / (1.0 + x * x)), "arctan");
    }
    public static IDiffTensor sinh(RereDiffTensor tensor) {
        // Forward clamps x to [-709,709] to stay finite. Backward must use the SAME
        // clamped value — cosh(800)=Infinity would explode the gradient otherwise.
        return unaryOp(tensor, x -> (float) Math.sinh(Math.max(-SINH_COSH_MAX, Math.min(x, SINH_COSH_MAX))),
            (g, x) -> (float)(g * Math.cosh(Math.max(-SINH_COSH_MAX, Math.min(x, SINH_COSH_MAX)))), "sinh");
    }
    public static IDiffTensor cosh(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.cosh(Math.max(-SINH_COSH_MAX, Math.min(x, SINH_COSH_MAX))),
            (g, x) -> (float)(g * Math.sinh(Math.max(-SINH_COSH_MAX, Math.min(x, SINH_COSH_MAX)))), "cosh");
    }
    public static IDiffTensor remainder(RereDiffTensor tensor, double value) {
        // Straight-through estimator: remainder is piecewise-flat, so the analytic
        // derivative w.r.t. the dividend is 0 almost everywhere; pass gradient through.
        return unaryOp(tensor, x -> x % (float) value, (g, x) -> g, "remainder", value);
    }
    public static IDiffTensor sigmoid(RereDiffTensor tensor) { return unaryOpSelf(tensor, x -> (float)(1.0 / (1.0 + Math.exp(-x))), (g, y) -> g * y * (1.0f - y), "sigmoid"); }
    public static IDiffTensor relu(RereDiffTensor tensor) { return unaryOp(tensor, x -> x > 0 ? x : 0, (g, x) -> x > 0 ? g : 0, "relu"); }
    public static IDiffTensor square(RereDiffTensor tensor) { return unaryOp(tensor, x -> x * x, (g, x) -> g * 2.0f * x, "square"); }
    public static IDiffTensor tanh(RereDiffTensor tensor) { return unaryOpSelf(tensor, x -> (float) Math.tanh(x), (g, y) -> g * (1.0f - y * y), "tanh"); }

    public static IDiffTensor silu(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float)(x / (1.0 + Math.exp(-x))),
            (g, x) -> { float s = (float)(1.0 / (1.0 + Math.exp(-x))); return g * (s + x * s * (1.0f - s)); }, "silu");
    }

    public static IDiffTensor gelu(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> {
            float cdf = (float)(0.5 * (1.0 + Math.tanh(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x))));
            return x * cdf;
        }, (g, x) -> {
            float x3 = x * x * x;
            float inner = (float)(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x3));
            float tanhInner = (float) Math.tanh(inner);
            float sech2 = 1.0f - tanhInner * tanhInner;
            float cdf = 0.5f * (1.0f + tanhInner);
            float pdf = (float)(0.5 * Math.sqrt(2.0 / Math.PI) * (1.0 + 0.134145 * x * x)) * sech2;
            return g * (cdf + x * pdf);
        }, "gelu");
    }

    public static IDiffTensor softplus(RereDiffTensor tensor, double beta) {
        return unaryOp(tensor, x -> { float bx = (float)(beta * x); return bx > 20 ? x : (float)(Math.log(1.0 + Math.exp(bx)) / beta); },
            (g, x) -> { float bx = (float)(beta * x); return bx > 20 ? g : (float)(g / (1.0 + Math.exp(-bx))); }, "softplus", beta);
    }

    public static IDiffTensor mish(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float)(x * Math.tanh(Math.log(1.0 + Math.exp(x)))),
            (g, x) -> {
                float sp = (float) Math.log(1.0 + Math.exp(x));
                float th = (float) Math.tanh(sp);
                float sig = (float)(1.0 / (1.0 + Math.exp(-x)));
                return g * (th + x * sig * (1.0f - th * th));
            }, "mish");
    }

    public static IDiffTensor elu(RereDiffTensor tensor, double alpha) {
        return unaryOp(tensor, x -> x >= 0 ? x : (float)(alpha * (Math.exp(x) - 1)),
            (g, x) -> x >= 0 ? g : (float)(g * alpha * Math.exp(x)), "elu", alpha);
    }

    public static IDiffTensor leakyRelu(RereDiffTensor tensor, double alpha) {
        return unaryOp(tensor, x -> x >= 0 ? x : (float)(alpha * x), (g, x) -> x >= 0 ? g : (float)(g * alpha), "leakyRelu", alpha);
    }

    public static IDiffTensor selu(RereDiffTensor tensor) {
        double alpha = 1.6732632423543772, scale = 1.0507009873554804;
        return unaryOp(tensor, x -> (float)(scale * (x >= 0 ? x : alpha * (Math.exp(x) - 1))),
            (g, x) -> x >= 0 ? (float)(g * scale) : (float)(g * scale * alpha * Math.exp(x)), "selu");
    }

    private static final double ERF_SQRT_PI = Math.sqrt(Math.PI);
    private static final double ERF_TWO_OVER_SQRT_PI = 2.0 / ERF_SQRT_PI;
    public static IDiffTensor erf(RereDiffTensor tensor) {
        return unaryOp(tensor, DiffTensorUnary::erfApprox,
            (g, x) -> (float)(g * ERF_TWO_OVER_SQRT_PI * Math.exp(-x * x)), "erf");
    }
    private static float erfApprox(float x) {
        float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f;
        float a4 = -1.453152027f, a5 = 1.061405429f, p = 0.3275911f;
        int sign = x < 0 ? -1 : 1;
        x = Math.abs(x);
        float t = 1.0f / (1.0f + p * x);
        float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (float) Math.exp(-x * x);
        return sign * y;
    }

    public static IDiffTensor round(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.round(x), (g, x) -> 0.0f, "round");
    }
    public static IDiffTensor floor(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.floor(x), (g, x) -> 0.0f, "floor");
    }
    public static IDiffTensor ceil(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> (float) Math.ceil(x), (g, x) -> 0.0f, "ceil");
    }
    public static IDiffTensor sign(RereDiffTensor tensor) {
        return unaryOp(tensor, x -> x > 0 ? 1.0f : x < 0 ? -1.0f : 0.0f, (g, x) -> 0.0f, "sign");
    }
    public static IDiffTensor trunc(RereDiffTensor tensor) {
        // truncate toward zero: (float)(long)x; flat function, zero gradient.
        return unaryOp(tensor, x -> (float) (long) x, (g, x) -> 0.0f, "trunc");
    }

    public static IDiffTensor hardtanh(RereDiffTensor tensor, double minVal, double maxVal) {
        // Forward passes x through at x==minVal/x==maxVal (Math.max/Math.min are
        // inclusive), so backward must too — use >= / <=, not strict > / <.
        return unaryOp(tensor, x -> (float) Math.min(Math.max(x, minVal), maxVal),
            (g, x) -> (x >= minVal && x <= maxVal) ? g : 0, "hardtanh", minVal, maxVal);
    }

    // ==================== pow ====================

    public static IDiffTensor pow(RereDiffTensor tensor, double n) {
        if (!tensor.requiresGrad) {
            float[] out = (tensor.value instanceof RereFloatTensor rdt)
                ? rdt.universalOp(UniversalOperation.POW, (float) n)
                : null;
            if (out == null) {
                float[] data = tensor.value.toFloatArray();
                out = new float[data.length];
                for (int i = 0; i < data.length; i++) out[i] = (float) Math.pow(data[i], n);
            }
            return tensor.toNonDiff(new RereFloatTensor(out, tensor.shape()));
        }
        int total = (int) tensor.value.totalSize();
        float[] out = (tensor.value instanceof RereFloatTensor rdt)
            ? rdt.universalOp(UniversalOperation.POW, (float) n)
            : null;
        if (out == null) {
            out = new float[total];
            for (int i = 0; i < total; i++) out[i] = (float) Math.pow(tensor.value.linearGet(i), n);
        }
        // SISD backward with buffer pooling: FloatAutodiffBufferPool.acquire() reuses
        // thread-local buffers across backward calls, amortizing allocation cost.
        // The per-element formula g * n * x^(n-1) is simple arithmetic; migrating
        // to vc.binaryOperate() would create fresh arrays on each backward call,
        // negating the pool's benefit. Forward already uses UniversalOperation.POW.
        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            int m = (int) input.value.totalSize();
            float[] inGrad = FloatAutodiffBufferPool.acquire(m);
            for (int i = 0; i < total; i++) {
                float x = input.value.linearGet(i);
                inGrad[i] = (n == 0) ? 0 : (float) (self.grad[i] * n * Math.pow(x, n - 1));
            }
            input.accGradFromPooled(inGrad, m);
        };
        RereDiffTensor powResult = new RereDiffTensor(out, tensor.shape(), java.util.List.of(tensor), bw, "pow", n);
        RereDiffTensor xRef = tensor;
        double scalarN = n;
        powResult.symbolicBackwardFn = g -> {
            if (scalarN == 0.0) {
                return new IDiffTensor[]{
                    new RereDiffTensor(new float[(int)xRef.value.totalSize()], xRef.shape()).fill_(0)
                };
            } else if (scalarN == 1.0) {
                return new IDiffTensor[]{g};
            } else if (scalarN == 2.0) {
                return new IDiffTensor[]{g.mul(2.0f).mul(xRef)};
            } else if (scalarN == 3.0) {
                return new IDiffTensor[]{g.mul(3.0f).mul(xRef.pow(2))};
            } else {
                return new IDiffTensor[]{g.mul((float) scalarN).mul(xRef.pow((float)(scalarN - 1)))};
            }
        };
        return powResult;
    }

    // ==================== clamp ====================

    public static IDiffTensor clamp(RereDiffTensor tensor, double min, double max) {
        if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.clamp((float) min, (float) max));
        int total = (int) tensor.value.totalSize();
        float[] out = new float[total];
        for (int i = 0; i < total; i++) {
            float x = tensor.value.linearGet(i);
            out[i] = (float) (x < min ? min : x > max ? max : x);
        }
        // SISD backward with buffer pooling: the conditional (x > min && x < max)
        // cannot be cleanly vectorized via FloatVectorComputer. Pooling amortizes
        // allocation cost across backward calls. Forward already delegates to
        // tensor.value.clamp() which uses applyUnary().
        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            int m = (int) input.value.totalSize();
            float[] inGrad = FloatAutodiffBufferPool.acquire(m);
            for (int i = 0; i < total; i++) {
                float x = input.value.linearGet(i);
                inGrad[i] = (x >= min && x <= max) ? self.grad[i] : 0;
            }
            input.accGradFromPooled(inGrad, m);
        };
        return new RereDiffTensor(out, tensor.shape(), java.util.List.of(tensor), bw, "clamp", min, max);
    }

    // ==================== dropout ====================

    public static IDiffTensor dropout(RereDiffTensor tensor, double p) {
        if (!tensor.requiresGrad) return tensor.toNonDiff(tensor.value.clone());
        int total = (int) tensor.value.totalSize();
        long seed = RereDiffVector.DROPOUT_SEED_COUNTER.incrementAndGet();
        java.util.Random rng = new java.util.Random(seed);
        float[] mask = new float[total];
        float[] out = new float[total];
        float scale = (float) (1.0 / (1.0 - p));
        for (int i = 0; i < total; i++) {
            mask[i] = rng.nextDouble() > p ? scale : 0.0f;
            out[i] = tensor.value.linearGet(i) * mask[i];
        }
        // SISD backward with buffer pooling: dropout applies a mask to gradients.
        // The mask is pre-computed (random, per-sample) and cannot be vectorized
        // via FloatVectorComputer. Pooling amortizes allocation cost.
        // SISD forward: mask[i] = (rng.nextDouble() > p) ? scale : 0.0 (random per
        // element, no parallel equivalent).
        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            int m = (int) input.value.totalSize();
            float[] inGrad = FloatAutodiffBufferPool.acquire(m);
            for (int i = 0; i < m; i++) {
                inGrad[i] = self.grad[i] * mask[i];
            }
            input.accGradFromPooled(inGrad, m);
        };
        return new RereDiffTensor(out, tensor.shape(), java.util.List.of(tensor), bw, "dropout", p,
                Double.longBitsToDouble(seed));
    }

    // ==================== unaryOp helpers ====================

    static IDiffTensor unaryOp(RereDiffTensor tensor, FloatUnaryOperator forward,
                               FloatBinaryOperator backward,
                               String tag) {
        if (!tensor.requiresGrad) {
            com.yishape.lab.math.compute.ops.UniversalOperation uop = DiffTensorUtil.tagToUniversalOp(tag);
            if (uop != null && tensor.value instanceof RereFloatTensor rdt) {
                float[] result = rdt.universalOp(uop, 0.0f);
                return tensor.toNonDiff(new RereFloatTensor(result, tensor.shape()));
            }
            float[] data = tensor.value.toFloatArray();
            for (int i = 0; i < data.length; i++) data[i] = forward.applyAsFloat(data[i]);
            return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
        }
        int n = (int) tensor.value.totalSize();
        com.yishape.lab.math.compute.ops.UniversalOperation uop = DiffTensorUtil.tagToUniversalOp(tag);
        float[] out;
        if (uop != null && tensor.value instanceof RereFloatTensor rdt) {
            out = rdt.universalOp(uop, 0.0f);
        } else {
            out = new float[n];
            for (int i = 0; i < n; i++) out[i] = forward.applyAsFloat(tensor.value.linearGet(i));
        }
        // SISD backward with buffer pooling: the backward lambda formulas vary widely
        // per op (neg→-g, abs→±g, sin→g*cos(x), etc.) and are routed through a common
        // FloatBinaryOperator interface. Forward already uses UniversalOperation where
        // tagToUniversalOp maps the tag (exp, log, sqrt, relu, sigmoid, tanh, abs, sin,
        // cos, gelu, tan). Pooling amortizes allocation cost across diverse backward calls.
        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            float[] inGrad = FloatAutodiffBufferPool.acquire(n);
            for (int i = 0; i < n; i++) {
                inGrad[i] = backward.applyAsFloat(self.grad[i], input.value.linearGet(i));
            }
            input.accGradFromPooled(inGrad, n);
        };
        RereDiffTensor result = new RereDiffTensor(out, tensor.shape(), java.util.List.of(tensor), bw, tag);
        RereDiffTensor xRef = tensor;
        float[] xData = tensor.value.toFloatArray();
        result.symbolicBackwardFn = g -> new IDiffTensor[]{
            g.mul(DiffTensorUtil.symbolicUnaryFactor(tag, xRef,
                (a, b) -> backward.applyAsFloat((float) a, (float) b), xData, Double.NaN))
        };
        return result;
    }

    static IDiffTensor unaryOpSelf(RereDiffTensor tensor, FloatUnaryOperator forward,
                                   FloatBinaryOperator backwardUsingOutput,
                                   String tag) {
        if (!tensor.requiresGrad) {
            com.yishape.lab.math.compute.ops.UniversalOperation uop = DiffTensorUtil.tagToUniversalOp(tag);
            if (uop != null && tensor.value instanceof RereFloatTensor rdt) {
                float[] result = rdt.universalOp(uop, 0.0f);
                return tensor.toNonDiff(new RereFloatTensor(result, tensor.shape()));
            }
            float[] data = tensor.value.toFloatArray();
            for (int i = 0; i < data.length; i++) data[i] = forward.applyAsFloat(data[i]);
            return tensor.toNonDiff(new RereFloatTensor(data, tensor.shape()));
        }
        int n = (int) tensor.value.totalSize();
        com.yishape.lab.math.compute.ops.UniversalOperation uop = DiffTensorUtil.tagToUniversalOp(tag);
        float[] out;
        if (uop != null && tensor.value instanceof RereFloatTensor rdt) {
            out = rdt.universalOp(uop, 0.0f);
        } else {
            out = new float[n];
            for (int i = 0; i < n; i++) out[i] = forward.applyAsFloat(tensor.value.linearGet(i));
        }
        // SISD backward with buffer pooling: same rationale as unaryOp above.
        // unaryOpSelf backends (exp, sigmoid, tanh) use g * y (output-based gradient)
        // where y = forward(x). Forward already uses UniversalOperation. Pooling
        // amortizes allocation cost across backward calls.
        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            float[] inGrad = FloatAutodiffBufferPool.acquire(n);
            for (int i = 0; i < n; i++) {
                inGrad[i] = backwardUsingOutput.applyAsFloat(self.grad[i], out[i]);
            }
            input.accGradFromPooled(inGrad, n);
        };
        RereDiffTensor result = new RereDiffTensor(out, tensor.shape(), java.util.List.of(tensor), bw, tag);
        RereDiffTensor xRef = tensor;
        float[] xData = tensor.value.toFloatArray();
        result.symbolicBackwardFn = g -> new IDiffTensor[]{
            g.mul(DiffTensorUtil.symbolicUnaryFactor(tag, xRef,
                (a, b) -> backwardUsingOutput.applyAsFloat((float) a, (float) b), xData, Double.NaN))
        };
        return result;
    }

    static IDiffTensor unaryOp(RereDiffTensor tensor, FloatUnaryOperator forward,
                               FloatBinaryOperator backward,
                               String tag, double scalarParam) {
        IDiffTensor result = unaryOp(tensor, forward, backward, tag);
        if (result instanceof RereDiffTensor rt) rt.scalarParam = scalarParam;
        return result;
    }

    static IDiffTensor unaryOp(RereDiffTensor tensor, FloatUnaryOperator forward,
                               FloatBinaryOperator backward,
                               String tag, double scalarParam, double scalarParam2) {
        IDiffTensor result = unaryOp(tensor, forward, backward, tag);
        if (result instanceof RereDiffTensor rt) { rt.scalarParam = scalarParam; rt.scalarParam2 = scalarParam2; }
        return result;
    }
}
