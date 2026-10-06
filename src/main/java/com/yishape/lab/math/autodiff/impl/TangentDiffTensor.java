package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.ITensor;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.compute.FloatFlatGemm;
import java.util.List;
import java.util.Arrays;
import java.util.function.Function;

/**
 * Forward-mode (tangent) AD tensor: propagates JVP alongside primal in {@link #tangent}.
 * 正向模式（切向量）AD 张量：在 {@link #tangent} 中传播雅可比-向量积。
 *
 * <p>Each operation computes both the primal result (via {@link RereDiffTensor} graph)
 * and the tangent (JVP). The tangent has the same shape as the primal at each step.
 */
public class TangentDiffTensor implements IDiffTensor {
    private static final FloatVectorComputer COMPUTER = new FloatVectorComputer();

    private final RereDiffTensor primal;
    private final IFloatTensor tangent;
    private final List<TangentDiffTensor> tangentInputs;
    private final RereDiffTensor outputNode;

    private TangentDiffTensor(RereDiffTensor primal, IFloatTensor tangent,
                               List<TangentDiffTensor> tangentInputs, RereDiffTensor outputNode) {
        this.primal = primal;
        this.tangent = tangent;
        this.tangentInputs = tangentInputs;
        this.outputNode = outputNode;
    }

    /** Create a leaf tangent tensor with a seed tangent vector. */
    public static TangentDiffTensor seed(RereDiffTensor primal, IFloatTensor tangent) {
        return new TangentDiffTensor(primal, tangent, List.of(), null);
    }

    public IFloatTensor getTangent() { return tangent; }
    public RereDiffTensor getPrimal() { return primal; }

    // not on IDiffTensor: delegate
    public IFloatTensor getValue() { return primal.value(); }
    @Override public IFloatTensor grad() { return primal.grad(); }
    @Override public boolean requiresGrad() { return primal.requiresGrad(); }
    @Override public IDiffTensor setRequiresGrad(boolean b) { primal.setRequiresGrad(b); return this; }
    @Override public void backward() { primal.backward(); }
    @Override public void backward(IFloatTensor gradient) { primal.backward(gradient); }
    @Override public void zeroGradient() { primal.zeroGradient(); }
    @Override public void clipGradNorm(float maxNorm) { primal.clipGradNorm(maxNorm); }
    @Override public void clipGradValue(float maxValue) { primal.clipGradValue(maxValue); }
    @Override public IDiffVector flattenGrad() { return primal.flattenGrad(); }
    @Override public IDiffVector flattenValue() { return primal.flattenValue(); }
    @Override public IDiffTensor detach() { return primal.detach(); }

    // ---- delegate IFloatTensor value/shape methods ----
    @Override public int[] shape() { return primal.shape(); }
    @Override public int rank() { return primal.rank(); }
    @Override public long totalSize() { return primal.totalSize(); }
    @Override public float get(int... indices) { return primal.get(indices); }
    @Override public IDiffTensor fill_(float v) {
        primal.fill_(v);
        // F-CRIT-3: a constant has ZERO derivative — writing v into the tangent
        // planted a phantom JVP that polluted every subsequent forward-mode op.
        ((IFloatTensor) tangent).fill_(0f);
        return this;
    }
    @Override public IDiffTensor copy_(IFloatTensor src) {
        if (src instanceof TangentDiffTensor tdt) {
            primal.copy_(tdt.primal);
            ((IFloatTensor)tangent).copy_(tdt.tangent);
        } else {
            primal.copy_(src);
            ((IFloatTensor)tangent).fill_(0f);
        }
        return this;
    }
    @Override public boolean isContiguous() { return primal.isContiguous(); }
    @Override public float sumAll() { return primal.sumAll(); }
    @Override public float meanAll() { return primal.meanAll(); }
    @Override public float maxAll() { return primal.maxAll(); }
    @Override public float minAll() { return primal.minAll(); }
    @Override public float prodAll() { return primal.prodAll(); }
    @Override public int[] strides() { return primal.strides(); }
    @Override public int stride(int axis) { return primal.stride(axis); }
    @Override public int offset() { return primal.offset(); }
    @Override public float item() { return primal.item(); }

    // ---- helpers for RereFloatTensor ops on tangent ----
    private IFloatTensor tangentUnary(java.util.function.UnaryOperator<float[]> fn) {
        float[] d = tangent.toFloatArray();
        return new RereFloatTensor(fn.apply(d), tangent.shape());
    }
    private IFloatTensor tangentBinary(IFloatTensor other, java.util.function.BinaryOperator<float[]> fn) {
        float[] a = tangent.toFloatArray();
        float[] b = other.toFloatArray();
        return new RereFloatTensor(fn.apply(a, b), tangent.shape());
    }

    // ---- arithmetic with variables ----
    @Override public IDiffTensor add(IFloatTensor other) {
        RereDiffTensor p = (RereDiffTensor) primal.add(other);
        if (other instanceof TangentDiffTensor o) {
            float[] aT = this.tangent.toFloatArray();
            float[] bT = o.tangent.toFloatArray();
            IFloatTensor t = new RereFloatTensor(COMPUTER.binaryOperate(aT, bT, BinaryOperation.ADD), p.shape());
            return new TangentDiffTensor(p, t, List.of(this, o), p);
        }
        // other is a constant: ∂other = 0, JVP = tangent
        return new TangentDiffTensor(p, this.tangent.clone(), List.of(this), p);
    }

    @Override public IDiffTensor sub(IFloatTensor other) {
        RereDiffTensor p = (RereDiffTensor) primal.sub(other);
        if (other instanceof TangentDiffTensor o) {
            float[] aT = this.tangent.toFloatArray();
            float[] bT = o.tangent.toFloatArray();
            float[] negBT = COMPUTER.binaryOperate(bT, -1.0f, BinaryOperation.MULTIPLY);
            float[] sumT = COMPUTER.binaryOperate(aT, negBT, BinaryOperation.ADD);
            return new TangentDiffTensor(p, new RereFloatTensor(sumT, p.shape()), List.of(this, o), p);
        }
        // other is constant: ∂other = 0, JVP = tangent
        return new TangentDiffTensor(p, this.tangent.clone(), List.of(this), p);
    }

    @Override public IDiffTensor mul(IFloatTensor other) {
        RereDiffTensor p = (RereDiffTensor) primal.mul(other);
        if (other instanceof TangentDiffTensor o) {
            float[] aV = this.primal.value().toFloatArray();
            float[] bV = o.primal.value().toFloatArray();
            float[] aT = this.tangent.toFloatArray();
            float[] bT = o.tangent.toFloatArray();
            // JVP(a*b) = a'*b + a*b'
            float[] term1 = COMPUTER.binaryOperate(aT, bV, BinaryOperation.MULTIPLY);
            float[] term2 = COMPUTER.binaryOperate(aV, bT, BinaryOperation.MULTIPLY);
            float[] t = COMPUTER.binaryOperate(term1, term2, BinaryOperation.ADD);
            return new TangentDiffTensor(p, new RereFloatTensor(t, p.shape()), List.of(this, o), p);
        }
        // other is constant: JVP = tangent * other_value
        float[] aT = this.tangent.toFloatArray();
        float[] bV = other.toFloatArray();
        float[] t = COMPUTER.binaryOperate(aT, bV, BinaryOperation.MULTIPLY);
        return new TangentDiffTensor(p, new RereFloatTensor(t, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor div(IFloatTensor other) {
        RereDiffTensor p = (RereDiffTensor) primal.div(other);
        if (other instanceof TangentDiffTensor o) {
            float[] aV = this.primal.value().toFloatArray();
            float[] bV = o.primal.value().toFloatArray();
            float[] aT = this.tangent.toFloatArray();
            float[] bT = o.tangent.toFloatArray();
            // JVP(a/b) = (a'*b - a*b') / b²
            float[] term1 = COMPUTER.binaryOperate(aT, bV, BinaryOperation.MULTIPLY);
            float[] term2 = COMPUTER.binaryOperate(aV, bT, BinaryOperation.MULTIPLY);
            float[] numer = COMPUTER.binaryOperate(term1, term2, BinaryOperation.SUBTRACT);
            float[] denom = COMPUTER.binaryOperate(bV, bV, BinaryOperation.MULTIPLY);
            float[] t = COMPUTER.binaryOperate(numer, denom, BinaryOperation.DIVIDE);
            return new TangentDiffTensor(p, new RereFloatTensor(t, p.shape()), List.of(this, o), p);
        }
        // other is constant: JVP = tangent / other_value
        float[] aT = this.tangent.toFloatArray();
        float[] bV = other.toFloatArray();
        float[] t = COMPUTER.binaryOperate(aT, bV, BinaryOperation.DIVIDE);
        return new TangentDiffTensor(p, new RereFloatTensor(t, p.shape()), List.of(this), p);
    }

    // ---- scalar arithmetic ----
    @Override public IDiffTensor add(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.add(scalar);
        return new TangentDiffTensor(p, this.tangent.clone(), List.of(this), p);
    }
    @Override public IDiffTensor sub(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.sub(scalar);
        return new TangentDiffTensor(p, this.tangent.clone(), List.of(this), p);
    }
    @Override public IDiffTensor mul(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.mul(scalar);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), scalar, BinaryOperation.MULTIPLY), tangent.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor div(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.div(scalar);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), scalar, BinaryOperation.DIVIDE), tangent.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor rsub(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.rsub(scalar);
        float[] zero = new float[(int) tangent.totalSize()];
        float[] negT = COMPUTER.binaryOperate(zero, tangent.toFloatArray(), BinaryOperation.SUBTRACT);
        return new TangentDiffTensor(p, new RereFloatTensor(negT, p.shape()), List.of(this), p);
    }
    @Override public IDiffTensor rdiv(float scalar) {
        RereDiffTensor p = (RereDiffTensor) primal.rdiv(scalar);
        float[] tv = tangent.toFloatArray();
        float[] xv = primal.value().toFloatArray();
        // Guard: JVP = -tangent * scalar / x²; clamp near-zero x to prevent Infinity.
        // Compute via -scalar * exp(-log(x²+eps)): no accelerated reciprocal primitive exists.
        float[] xvSq = COMPUTER.binaryOperate(xv, xv, BinaryOperation.MULTIPLY);
        float[] denom = COMPUTER.binaryOperate(xvSq, 1e-15f, BinaryOperation.ADD);
        float[] logD = COMPUTER.universalOperate(denom, UniversalOperation.LOG, 0f);
        float[] zero = new float[logD.length];
        float[] negLogD = COMPUTER.binaryOperate(zero, logD, BinaryOperation.SUBTRACT);
        float[] invD = COMPUTER.universalOperate(negLogD, UniversalOperation.EXP, 0f);
        float[] scaledInv = COMPUTER.binaryOperate(invD, -scalar, BinaryOperation.MULTIPLY);
        float[] r = COMPUTER.binaryOperate(tv, scaledInv, BinaryOperation.MULTIPLY);
        // F-CRIT-2: scaledInv already carries the −scalar (JVP = −scalar·t/x²).
        // The old extra negation (rNeg = 0−r) double-flipped the sign, making rdiv's
        // JVP +scalar·t/x² — reciprocal() used the same pipeline without it and was correct.
        return new TangentDiffTensor(p, new RereFloatTensor(r, p.shape()), List.of(this), p);
    }
    @Override public IDiffTensor reciprocal() {
        RereDiffTensor p = (RereDiffTensor) primal.reciprocal();
        float[] tv = tangent.toFloatArray();
        float[] xv = primal.value().toFloatArray();
        // Guard: JVP = -tangent / x²; clamp near-zero x to prevent Infinity.
        // Compute via -exp(-log(x²+eps)): no accelerated reciprocal primitive exists.
        float[] xvSq = COMPUTER.binaryOperate(xv, xv, BinaryOperation.MULTIPLY);
        float[] denom = COMPUTER.binaryOperate(xvSq, 1e-15f, BinaryOperation.ADD);
        float[] logD = COMPUTER.universalOperate(denom, UniversalOperation.LOG, 0f);
        float[] zero = new float[logD.length];
        float[] negLogD = COMPUTER.binaryOperate(zero, logD, BinaryOperation.SUBTRACT);
        float[] invD = COMPUTER.universalOperate(negLogD, UniversalOperation.EXP, 0f);
        float[] r = COMPUTER.binaryOperate(tv, invD, BinaryOperation.MULTIPLY);
        // JVP of 1/x is -tangent/x²: negate the result
        float[] rNeg = COMPUTER.binaryOperate(zero, r, BinaryOperation.SUBTRACT);
        return new TangentDiffTensor(p, new RereFloatTensor(rNeg, p.shape()), List.of(this), p);
    }

    // ---- unary ops with JVP ----
    @Override public IDiffTensor neg() {
        RereDiffTensor p = (RereDiffTensor) primal.neg();
        float[] zero = new float[(int) tangent.totalSize()];
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(zero, tangent.toFloatArray(), BinaryOperation.SUBTRACT), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor abs() {
        RereDiffTensor p = (RereDiffTensor) primal.abs();
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> { float[] r = new float[d.length]; for (int i = 0; i < d.length; i++) r[i] = d[i] * (xv[i] >= 0 ? 1.0f : -1.0f); return r; });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor sqrt() {
        RereDiffTensor p = (RereDiffTensor) primal.sqrt();
        float[] sv = p.value().toFloatArray();
        float[] tv = tangent.toFloatArray();
        // Guard: JVP = tangent / (2*sv); clamp sv near zero to prevent Infinity.
        // JVP = tv / (2*sv + eps) = tv * exp(-log(2*sv + eps))
        float[] twoSv = COMPUTER.binaryOperate(sv, 2.0f, BinaryOperation.MULTIPLY);
        twoSv = COMPUTER.binaryOperate(twoSv, 1e-15f, BinaryOperation.ADD);
        float[] logD = COMPUTER.universalOperate(twoSv, UniversalOperation.LOG, 0f);
        float[] zero = new float[logD.length];
        float[] negLogD = COMPUTER.binaryOperate(zero, logD, BinaryOperation.SUBTRACT);
        float[] invD = COMPUTER.universalOperate(negLogD, UniversalOperation.EXP, 0f);
        float[] r = COMPUTER.binaryOperate(tv, invD, BinaryOperation.MULTIPLY);
        return new TangentDiffTensor(p, new RereFloatTensor(r, p.shape()), List.of(this), p);
    }
    @Override public IDiffTensor exp() {
        RereDiffTensor p = (RereDiffTensor) primal.exp();
        float[] ev = p.value().toFloatArray();
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), ev, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor log() {
        RereDiffTensor p = (RereDiffTensor) primal.log();
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), xv, BinaryOperation.DIVIDE), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor sin() {
        RereDiffTensor p = (RereDiffTensor) primal.sin();
        float[] cv = this.primal.value().cos().toFloatArray();
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), cv, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor cos() {
        RereDiffTensor p = (RereDiffTensor) primal.cos();
        float[] sv = this.primal.value().sin().toFloatArray();
        float[] negSv = COMPUTER.binaryOperate(sv, -1.0f, BinaryOperation.MULTIPLY);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), negSv, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor tan() {
        RereDiffTensor p = (RereDiffTensor) primal.tan();
        float[] tv = p.value().toFloatArray();
        float[] tvSq = COMPUTER.binaryOperate(tv, tv, BinaryOperation.MULTIPLY);
        float[] onePlus = COMPUTER.binaryOperate(tvSq, 1.0f, BinaryOperation.ADD);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), onePlus, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor square() {
        RereDiffTensor p = (RereDiffTensor) primal.square();
        float[] xv = this.primal.value().toFloatArray();
        float[] twoXv = COMPUTER.binaryOperate(xv, 2.0f, BinaryOperation.MULTIPLY);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), twoXv, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor erf() {
        RereDiffTensor p = (RereDiffTensor) primal.erf();
        float[] xv = this.primal.value().toFloatArray();
        // erf'(x) = 2/sqrt(pi) * exp(-x^2)
        float[] xSq = COMPUTER.binaryOperate(xv, xv, BinaryOperation.MULTIPLY);
        float[] negXSq = COMPUTER.binaryOperate(xSq, -1.0f, BinaryOperation.MULTIPLY);
        float[] expNegXSq = COMPUTER.universalOperate(negXSq, UniversalOperation.EXP, 0f);
        float[] factor = COMPUTER.binaryOperate(expNegXSq, (float)(2.0 / Math.sqrt(Math.PI)), BinaryOperation.MULTIPLY);
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), factor, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor sigmoid() {
        RereDiffTensor p = (RereDiffTensor) primal.sigmoid();
        float[] sv = p.value().toFloatArray();
        float[] oneMinusSv = COMPUTER.binaryOperate(sv, -1.0f, BinaryOperation.MULTIPLY);
        oneMinusSv = COMPUTER.binaryOperate(oneMinusSv, 1.0f, BinaryOperation.ADD); // 1 - sv
        float[] svFactor = COMPUTER.binaryOperate(sv, oneMinusSv, BinaryOperation.MULTIPLY); // sv * (1 - sv)
        IFloatTensor t = new RereFloatTensor(
            COMPUTER.binaryOperate(tangent.toFloatArray(), svFactor, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor relu() {
        RereDiffTensor p = (RereDiffTensor) primal.relu();
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> { float[] r = new float[d.length]; for (int i = 0; i < d.length; i++) r[i] = d[i] * (xv[i] > 0 ? 1.0f : 0.0f); return r; });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor sign() {
        RereDiffTensor p = (RereDiffTensor) primal.sign();
        IFloatTensor t = new RereFloatTensor(new float[(int) tangent.totalSize()], p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor round() {
        RereDiffTensor p = (RereDiffTensor) primal.round();
        IFloatTensor t = new RereFloatTensor(new float[(int) tangent.totalSize()], p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor ceil() {
        RereDiffTensor p = (RereDiffTensor) primal.ceil();
        IFloatTensor t = new RereFloatTensor(new float[(int) tangent.totalSize()], p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor floor() {
        RereDiffTensor p = (RereDiffTensor) primal.floor();
        IFloatTensor t = new RereFloatTensor(new float[(int) tangent.totalSize()], p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor tanh() {
        RereDiffTensor p = (RereDiffTensor) primal.tanh();
        float[] tv = p.value().toFloatArray();
        float[] tvSq = COMPUTER.binaryOperate(tv, tv, BinaryOperation.MULTIPLY);
        float[] oneMinusTvSq = COMPUTER.binaryOperate(tvSq, -1.0f, BinaryOperation.MULTIPLY);
        oneMinusTvSq = COMPUTER.binaryOperate(oneMinusTvSq, 1.0f, BinaryOperation.ADD);
        IFloatTensor t = new RereFloatTensor(COMPUTER.binaryOperate(tangent.toFloatArray(), oneMinusTvSq, BinaryOperation.MULTIPLY), p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor silu() {
        RereDiffTensor p = (RereDiffTensor) primal.silu();
        float[] xd = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                float xi = xd[i];
                float sig = (float)(1.0 / (1.0 + Math.exp(-xi)));
                r[i] = (float)(d[i] * (sig + xi * sig * (1.0f - sig)));
            }
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor gelu() {
        RereDiffTensor p = (RereDiffTensor) primal.gelu();
        float[] xd = this.primal.value().toFloatArray();
        float sqrt2OverPi = (float) Math.sqrt(2.0 / Math.PI);
        float g = 0.044715f;
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                float x = xd[i];
                float inner = sqrt2OverPi * (x + g * x * x * x);
                float tanhI = (float) Math.tanh(inner);
                float sechSq = 1.0f - tanhI * tanhI;
                float din_dx = sqrt2OverPi * (1.0f + 3.0f * g * x * x);
                r[i] = (float)(d[i] * (0.5f * (1.0f + tanhI) + 0.5f * x * sechSq * din_dx));
            }
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor softplus(float beta) {
        // softplus(x) = 1/beta * log(1 + exp(beta*x))
        // JVP: sigmoid(beta*x) * tangent
        RereDiffTensor p = (RereDiffTensor) primal.softplus(beta);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = (float) (d[i] / (1.0f + (float) Math.exp(-beta * xv[i])));
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor mish() {
        // mish(x) = x * tanh(softplus(x)), complex gradient — fallback to primal
        RereDiffTensor p = (RereDiffTensor) primal.mish();
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) {
                float x = xv[i];
                float sp = (float) Math.log(1.0f + (float) Math.exp(x)); // softplus
                float tanhSp = (float) Math.tanh(sp);
                float sig = (float)(1.0 / (1.0 + Math.exp(-x)));
                float dSp = sig;
                float dTanhSp = (1.0f - tanhSp * tanhSp) * dSp;
                r[i] = (float)(d[i] * (tanhSp + x * dTanhSp));
            }
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor elu(float alpha) {
        RereDiffTensor p = (RereDiffTensor) primal.elu(alpha);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = (float)(d[i] * (xv[i] >= 0 ? 1.0f : alpha * Math.exp(xv[i])));
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor leakyRelu(float alpha) {
        RereDiffTensor p = (RereDiffTensor) primal.leakyRelu(alpha);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = d[i] * (xv[i] >= 0 ? 1.0f : alpha);
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor selu() {
        RereDiffTensor p = (RereDiffTensor) primal.selu();
        float[] xv = this.primal.value().toFloatArray();
        float alpha = 1.6732632423543772848170429916717f;
        float scale = 1.0507009873554804934193349852946f;
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = (float)(d[i] * scale * (xv[i] >= 0 ? 1.0f : alpha * Math.exp(xv[i])));
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor hardtanh(float minVal, float maxVal) {
        RereDiffTensor p = (RereDiffTensor) primal.hardtanh(minVal, maxVal);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = d[i] * (xv[i] > minVal && xv[i] < maxVal ? 1.0f : 0.0f);
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor pow(float n) {
        RereDiffTensor p = (RereDiffTensor) primal.pow(n);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = (float)(d[i] * n * Math.pow(xv[i], n - 1));
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor clamp(float min, float max) {
        RereDiffTensor p = (RereDiffTensor) primal.clamp(min, max);
        float[] xv = this.primal.value().toFloatArray();
        IFloatTensor t = tangentUnary(d -> {
            float[] r = new float[d.length];
            for (int i = 0; i < d.length; i++) r[i] = d[i] * (xv[i] >= min && xv[i] <= max ? 1.0f : 0.0f);
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    @Override public IDiffTensor dropout(float p) {
        RereDiffTensor pr = (RereDiffTensor) primal.dropout(p);
        return new TangentDiffTensor(pr, this.tangent.clone(), List.of(this), pr);
    }

    // ---- softmax ----
    @Override public IDiffTensor softmax(int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.softmax(dim);
        float[] yd = p.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int n = (int) p.totalSize();
        int[] s = p.shape();
        int dimSize = s[dim];
        int outer = 1; for (int d = 0; d < dim; d++) outer *= s[d];
        int inner = 1; for (int d = dim + 1; d < s.length; d++) inner *= s[d];
        float[] jvp = new float[n];
        for (int b = 0; b < outer; b++) {
            for (int i = 0; i < inner; i++) {
                int base = b * dimSize * inner + i;
                float dot = 0;
                for (int j = 0; j < dimSize; j++) dot += yd[base + j * inner] * td[base + j * inner];
                for (int j = 0; j < dimSize; j++) {
                    int off = base + j * inner;
                    jvp[off] = yd[off] * (td[off] - dot);
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, s), List.of(this), p);
    }

    @Override public IDiffTensor logSoftmax(int dim) {
        RereDiffTensor smNode = (RereDiffTensor) primal.softmax(dim);
        float[] smd = smNode.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int n = (int) smNode.totalSize();
        int[] s = smNode.shape();
        int dimSize = s[dim];
        int outer = 1; for (int d = 0; d < dim; d++) outer *= s[d];
        int inner = 1; for (int d = dim + 1; d < s.length; d++) inner *= s[d];
        float[] jvp = new float[n];
        for (int b = 0; b < outer; b++) {
            for (int i = 0; i < inner; i++) {
                int base = b * dimSize * inner + i;
                float sumT = 0;
                for (int j = 0; j < dimSize; j++) sumT += td[base + j * inner];
                for (int j = 0; j < dimSize; j++) {
                    int off = base + j * inner;
                    jvp[off] = td[off] - smd[off] * sumT;
                }
            }
        }
        RereDiffTensor p = (RereDiffTensor) primal.logSoftmax(dim);
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, s), List.of(this), p);
    }

    @Override public IDiffTensor softmaxCrossEntropy(IFloatTensor labels, int dim) {
        // JVP of cross-entropy = -sum(labels * d(log_softmax))
        // Compute via backward mode: simpler and correct
        IDiffTensor lsm = logSoftmax(dim);
        IDiffTensor ce = lsm.mul(labels).mul(-1.0f).sum();
        return ce;
    }
    @Override public IDiffTensor softmaxCrossEntropySparse(int[] labels, int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.softmaxCrossEntropySparse(labels, dim);
        // JVP = dot(d(loss)/d(input), tangent_input)
        // Backprop through the fused SCE loss node to get input gradients, then dot with tangent.
        p.backward();
        IFloatTensor gx = primal.grad();
        float jvp = 0f;
        if (gx != null) {
            float[] gxd = gx.toFloatArray();
            float[] tx = this.tangent.toFloatArray();
            float[] prod = COMPUTER.binaryOperate(gxd, tx, BinaryOperation.MULTIPLY);
            jvp = COMPUTER.reduceOperate(prod, ReduceOperation.SUM);
        }
        RereFloatTensor tangentResult = new RereFloatTensor(new float[]{jvp}, new int[]{1});
        return new TangentDiffTensor(p, tangentResult, List.of(this), p);
    }

    // ---- reductions ----
    @Override public IDiffTensor sum(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.sum(dim, keepdim);
        IFloatTensor t = this.tangent.sum(dim, keepdim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor sum() {
        RereDiffTensor p = (RereDiffTensor) primal.sum();
        IFloatTensor t = new RereFloatTensor(new float[]{this.tangent.sumAll()}, new int[]{1});
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor mean(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.mean(dim, keepdim);
        IFloatTensor t = this.tangent.mean(dim, keepdim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }

    // ---- linear view ops: tangent undergoes same transformation ----
    @Override public IDiffTensor reshape(int... newShape) {
        RereDiffTensor p = (RereDiffTensor) primal.reshape(newShape);
        return new TangentDiffTensor(p, this.tangent.reshape(newShape), List.of(this), p);
    }
    @Override public IDiffTensor permute(int... dims) {
        RereDiffTensor p = (RereDiffTensor) primal.permute(dims);
        return new TangentDiffTensor(p, this.tangent.permute(dims), List.of(this), p);
    }
    @Override public IDiffTensor transpose(int dim0, int dim1) {
        RereDiffTensor p = (RereDiffTensor) primal.transpose(dim0, dim1);
        return new TangentDiffTensor(p, this.tangent.transpose(dim0, dim1), List.of(this), p);
    }
    @Override public IDiffTensor transpose() {
        RereDiffTensor p = (RereDiffTensor) primal.transpose();
        return new TangentDiffTensor(p, this.tangent.transpose(), List.of(this), p);
    }
    @Override public IDiffTensor squeeze(int... dims) {
        RereDiffTensor p = (RereDiffTensor) primal.squeeze(dims);
        return new TangentDiffTensor(p, this.tangent.squeeze(dims), List.of(this), p);
    }
    @Override public IDiffTensor unsqueeze(int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.unsqueeze(dim);
        return new TangentDiffTensor(p, this.tangent.unsqueeze(dim), List.of(this), p);
    }
    @Override public IDiffTensor flatten(int startDim, int endDim) {
        RereDiffTensor p = (RereDiffTensor) primal.flatten(startDim, endDim);
        return new TangentDiffTensor(p, this.tangent.flatten(startDim, endDim), List.of(this), p);
    }
    @Override public IDiffTensor select(int dim, long index) {
        RereDiffTensor p = (RereDiffTensor) primal.select(dim, index);
        return new TangentDiffTensor(p, this.tangent.select(dim, index), List.of(this), p);
    }
    @Override public IDiffTensor slice(int dim, long start, long end) {
        RereDiffTensor p = (RereDiffTensor) primal.slice(dim, start, end);
        return new TangentDiffTensor(p, this.tangent.slice(dim, start, end), List.of(this), p);
    }
    @Override public IDiffTensor narrow(int dim, long start, long length) {
        RereDiffTensor p = (RereDiffTensor) primal.narrow(dim, start, length);
        return new TangentDiffTensor(p, this.tangent.narrow(dim, start, length), List.of(this), p);
    }
    @Override public IDiffTensor expand(int... shape) {
        RereDiffTensor p = (RereDiffTensor) primal.expand(shape);
        return new TangentDiffTensor(p, this.tangent.expand(shape), List.of(this), p);
    }
    @Override public IDiffTensor tile(int... repeats) {
        RereDiffTensor p = (RereDiffTensor) primal.tile(repeats);
        return new TangentDiffTensor(p, this.tangent.tile(repeats), List.of(this), p);
    }
    @Override public IDiffTensor broadcastTo(int... shape) {
        RereDiffTensor p = (RereDiffTensor) primal.broadcastTo(shape);
        return new TangentDiffTensor(p, this.tangent.broadcastTo(shape), List.of(this), p);
    }
    @Override public IDiffTensor contiguous() {
        RereDiffTensor p = (RereDiffTensor) primal.contiguous();
        return new TangentDiffTensor(p, this.tangent.contiguous(), List.of(this), p);
    }
    @Override public IDiffTensor clone() {
        return new TangentDiffTensor((RereDiffTensor) primal.clone(), this.tangent.clone(), List.of(this), primal);
    }

    // ---- matrix ops ----
    @Override public IDiffTensor mmul(IFloatTensor other) {
        if (other instanceof TangentDiffTensor o) {
            RereDiffTensor p = (RereDiffTensor) primal.mmul(o.primal);
            // d(A*B) = dA*B + A*dB
            IFloatTensor dB = this.tangent.mmul(o.primal.value());
            IFloatTensor adB = this.primal.value().mmul(o.tangent);
            float[] dta = dB.toFloatArray();
            float[] adta = adB.toFloatArray();
            float[] t = COMPUTER.binaryOperate(dta, adta, BinaryOperation.ADD);
            return new TangentDiffTensor(p, new RereFloatTensor(t, p.shape()), List.of(this, o), p);
        }
        // other is constant: JVP = dA * B (∂other = 0). This is only valid when
        // other genuinely carries no tangent. A plain differentiable operand here
        // (a RereDiffTensor leaf with requiresGrad=true but no tangent) means the
        // user mixed a reverse-mode leaf into a forward-mode JVP — its derivative
        // w.r.t. the seed would be silently dropped (∂other=0). Refuse rather than
        // return a wrong JVP (M16).
        if (other instanceof IDiffTensor dt && dt.requiresGrad()) {
            throw new UnsupportedOperationException(
                "TangentDiffTensor.mmul: constant-branch operand requires grad but has no tangent; "
                + "wrap it in a TangentDiffTensor to track its derivative, or mark it requiresGrad=false");
        }
        RereDiffTensor p = (RereDiffTensor) primal.mmul(other);
        IFloatTensor t = this.tangent.mmul(other);
        return new TangentDiffTensor(p, (RereFloatTensor) (t instanceof RereFloatTensor rt ? rt : new RereFloatTensor(t.toFloatArray(), t.shape())), List.of(this), p);
    }
    @Override public IDiffTensor bmm(IFloatTensor other) { return mmul(other); }

    @Override public IDiffTensor einsum(String subscript, IFloatTensor... others) {
        // Primal: einsum(this.primal, primal_others, subscript)
        IFloatTensor[] primalOthers = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            primalOthers[i] = others[i] instanceof TangentDiffTensor tt ? tt.primal : others[i];
        }
        RereDiffTensor p = (RereDiffTensor) primal.einsum(subscript, primalOthers);

        // Tangent: einsum is multi-linear, so JVP = Σ einsum(..., tangent_i, ...)
        // Work with IFloatTensor to handle mixed IDiffTensor/IFloatTensor return types
        IFloatTensor t = this.tangent.einsum(subscript, primalOthers); // term 0

        // Terms 1..n: einsum(primal, primal_others_with_tangent_i, subscript)
        for (int i = 0; i < others.length; i++) {
            if (others[i] instanceof TangentDiffTensor oi) {
                IFloatTensor[] termInputs = new IFloatTensor[others.length];
                System.arraycopy(primalOthers, 0, termInputs, 0, others.length);
                termInputs[i] = oi.tangent;
                t = t.add(this.primal.value().einsum(subscript, termInputs));
            }
        }
        java.util.ArrayList<TangentDiffTensor> inputs = new java.util.ArrayList<>(others.length + 1);
        inputs.add(this);
        for (IFloatTensor o : others) {
            if (o instanceof TangentDiffTensor td) inputs.add(td);
        }
        // Ensure tangent is RereFloatTensor (t.add() may return other IFloatTensor impl)
        RereFloatTensor rt = t instanceof RereFloatTensor r ? r
            : new RereFloatTensor(t.toFloatArray(), t.shape());
        return new TangentDiffTensor(p, rt, inputs, p);
    }

    // ---- index ops (linear → same tangent transformation) ----
    @Override public IDiffTensor gather(int dim, IFloatTensor index) {
        RereDiffTensor p = (RereDiffTensor) primal.gather(dim, index);
        return new TangentDiffTensor(p, this.tangent.gather(dim, index), List.of(this), p);
    }
    @Override public IDiffTensor indexSelect(int dim, IFloatTensor index) {
        RereDiffTensor p = (RereDiffTensor) primal.indexSelect(dim, index);
        return new TangentDiffTensor(p, this.tangent.gather(dim, index), List.of(this), p);
    }
    /**
     * Non-differentiable terminal op (M16): returns the sort permutation of the
     * primal only. The tangent is NOT propagated — argsort's output is integer
     * indices with no meaningful derivative. Do not chain differentiable ops off
     * the result expecting a JVP.
     */
    @Override public IDiffTensor argsort(int dim, boolean descending) { return (IDiffTensor) primal.argsort(dim, descending); }
    @Override public IDiffTensor scatter(int dim, IFloatTensor index, IFloatTensor source) {
        RereDiffTensor p = (RereDiffTensor) primal.scatter(dim, index, source instanceof TangentDiffTensor s ? s.primal : source);
        IFloatTensor srcTan = source instanceof TangentDiffTensor s ? s.tangent : new RereFloatTensor(new float[(int)source.totalSize()], source.shape()).fill_(0f);
        return new TangentDiffTensor(p, this.tangent.scatter(dim, index, srcTan), List.of(this), p);
    }
    @Override public IDiffTensor scatterAdd(int dim, IFloatTensor index, IFloatTensor source) {
        RereDiffTensor p = (RereDiffTensor) primal.scatterAdd(dim, index, source instanceof TangentDiffTensor s ? s.primal : source);
        IFloatTensor srcTan = source instanceof TangentDiffTensor s ? s.tangent : new RereFloatTensor(new float[(int)source.totalSize()], source.shape()).fill_(0f);
        return new TangentDiffTensor(p, this.tangent.scatterAdd(dim, index, srcTan), List.of(this), p);
    }
    @Override public IDiffTensor where(IFloatTensor condition, IFloatTensor other) {
        if (!(other instanceof TangentDiffTensor)) {
            // F-CRIT-4: constant other must still apply the op — the old code returned
            // `this` untouched (value AND tangent unchanged). JVP: masked tangent passthrough.
            RereDiffTensor p = (RereDiffTensor) primal.where(condition, other);
            float[] cd = condition.toFloatArray();
            float[] tv = tangent.toFloatArray();
            float[] nt = new float[tv.length];
            for (int i = 0; i < tv.length; i++) nt[i] = (cd[i] != 0) ? tv[i] : 0f;
            return new TangentDiffTensor(p, new RereFloatTensor(nt, p.shape()), List.of(this), p);
        }
        TangentDiffTensor o = (TangentDiffTensor) other;
        RereDiffTensor p = (RereDiffTensor) primal.where(condition, o.primal);
        IFloatTensor t = tangentBinary(o.tangent, (a, b) -> {
            float[] cd = condition.toFloatArray();
            float[] r = new float[a.length];
            for (int i = 0; i < a.length; i++) r[i] = cd[i] != 0 ? a[i] : b[i];
            return r;
        });
        return new TangentDiffTensor(p, t, List.of(this, o), p);
    }
    @Override public IDiffTensor topk(int k, int dim, boolean largest) {
        RereDiffTensor p = (RereDiffTensor) primal.topk(k, dim, largest);
        IDiffTensor sortedIdx = primal.argsort(dim, largest);
        IFloatTensor indices = sortedIdx.narrow(dim, 0, k);
        return new TangentDiffTensor(p, this.tangent.gather(dim, indices), List.of(this), p);
    }
    @Override public IDiffTensor pad(int[][] padding, String mode, float value) {
        RereDiffTensor p = (RereDiffTensor) primal.pad(padding, mode, value);
        IFloatTensor t = this.tangent.pad(padding, mode, 0);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor tril(int diagonal) {
        RereDiffTensor p = (RereDiffTensor) primal.tril(diagonal);
        return new TangentDiffTensor(p, this.tangent.tril(diagonal), List.of(this), p);
    }
    @Override public IDiffTensor unfold(int dim, int size, int stride, int dilation) {
        RereDiffTensor p = (RereDiffTensor) primal.unfold(dim, size, stride, dilation);
        return new TangentDiffTensor(p, this.tangent.unfold(dim, size, stride, dilation), List.of(this), p);
    }
    /**
     * Non-differentiable terminal op (M16): returns the indices of nonzero
     * elements of the primal only. The tangent is NOT propagated — the output is
     * integer indices with no meaningful derivative. Do not chain differentiable
     * ops off the result expecting a JVP.
     */
    @Override public IDiffTensor nonzero() { return (IDiffTensor) primal.nonzero(); }
    @Override public IDiffTensor maskedSelect(IFloatTensor mask) {
        RereDiffTensor p = (RereDiffTensor) primal.maskedSelect(mask);
        return new TangentDiffTensor(p, this.tangent.maskedSelect(mask), List.of(this), p);
    }
    @Override public IDiffTensor maskedFill(IFloatTensor mask, float value) {
        RereDiffTensor p = (RereDiffTensor) primal.maskedFill(mask, value);
        return new TangentDiffTensor(p, this.tangent, List.of(this), p);
    }

    // ---- composite ops ----
    @Override public IDiffTensor cat(int dim, IFloatTensor... others) {
        TangentDiffTensor[] all = new TangentDiffTensor[1 + others.length];
        all[0] = this;
        IFloatTensor[] primals = new IFloatTensor[others.length];
        IFloatTensor[] tangents = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            TangentDiffTensor o = (TangentDiffTensor) others[i];
            all[i + 1] = o;
            primals[i] = o.primal;
            tangents[i] = o.tangent;
        }
        IFloatTensor p = this.primal.cat(dim, primals);
        IFloatTensor t = this.tangent.cat(dim, tangents);
        return new TangentDiffTensor((RereDiffTensor) p, t, List.of(all), (RereDiffTensor) p);
    }
    @Override public IDiffTensor stack(int dim, IFloatTensor... others) {
        TangentDiffTensor[] all = new TangentDiffTensor[1 + others.length];
        all[0] = this;
        IFloatTensor[] primals = new IFloatTensor[others.length];
        IFloatTensor[] tangents = new IFloatTensor[others.length];
        for (int i = 0; i < others.length; i++) {
            TangentDiffTensor o = (TangentDiffTensor) others[i];
            all[i + 1] = o;
            primals[i] = o.primal;
            tangents[i] = o.tangent;
        }
        IFloatTensor p = this.primal.stack(dim, primals);
        IFloatTensor t = this.tangent.stack(dim, tangents);
        return new TangentDiffTensor((RereDiffTensor) p, t, List.of(all), (RereDiffTensor) p);
    }
    @Override public IDiffTensor normalize(float pNorm, int dim) {
        RereDiffTensor pr = (RereDiffTensor) primal.normalize(pNorm, dim);
        return new TangentDiffTensor(pr, this.tangent, List.of(this), pr);
    }

    // ---- max/min with dim ----
    @Override public IDiffTensor max(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.max(dim, keepdim);
        IFloatTensor indices = primal.argmax(dim).unsqueeze(dim);
        IFloatTensor t = this.tangent.gather(dim, indices);
        if (!keepdim) t = t.squeeze(dim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor min(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.min(dim, keepdim);
        IFloatTensor indices = primal.argmin(dim).unsqueeze(dim);
        IFloatTensor t = this.tangent.gather(dim, indices);
        if (!keepdim) t = t.squeeze(dim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor prod(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.prod(dim, keepdim);
        // JVP: prod_over_dim / x[i] * tangent[i]
        float[] pv = p.value().toFloatArray();
        float[] xv = this.primal.value().toFloatArray();
        int[] s = this.primal.shape();
        int dimSize = s[dim];
        int outer = 1; for (int d = 0; d < dim; d++) outer *= s[d];
        int inner = 1; for (int d = dim + 1; d < s.length; d++) inner *= s[d];
        float[] td = this.tangent.toFloatArray();
        float[] jvp = new float[(int)p.totalSize()];
        for (int b = 0; b < outer; b++) {
            for (int i = 0; i < inner; i++) {
                for (int j = 0; j < dimSize; j++) {
                    int off = (b * dimSize + j) * inner + i;
                    // For each element, derivative = product / x[j] * t[j]
                    double prod = pv[b * inner + i];  // prod along dim for this batch
                    if (Math.abs(xv[off]) > 1e-30) {
                        jvp[b * inner + i] += prod / xv[off] * td[off];
                    }
                }
            }
        }
        int[] outShape = keepdim ? p.shape() : p.shape();
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, outShape), List.of(this), p);
    }
    @Override public IDiffTensor cumsum(int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.cumsum(dim);
        // cumsum is linear: JVP = cumsum(tangent)
        IFloatTensor t = this.tangent.cumsum(dim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor cumprod(int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.cumprod(dim);
        // JVP: d(cumprod(x))[k] = cumprod(x)[k] * Σ_{j=0}^{k} dx[j]/x[j]
        //     = p * cumsum(tangent / primal, dim)
        IFloatTensor ratio = this.tangent.div(primal.value());
        IFloatTensor cumsumRatio = ratio.cumsum(dim);
        RereFloatTensor t = (RereFloatTensor) p.value().mul(cumsumRatio);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor argmax(int dim) { return (IDiffTensor) primal.argmax(dim); }
    @Override public IDiffTensor argmin(int dim) { return (IDiffTensor) primal.argmin(dim); }
    @Override public IDiffTensor std(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.std(dim, keepdim);
        // std = sqrt(var). JVP = 1/(2*std) * JVP_var, then apply reduction along dim.
        // d(var)/dX_i = 2 * (X_i - mean(X)) / N * dX_i
        IFloatTensor x = primal.value();
        int rank = x.rank();
        int d = dim < 0 ? dim + rank : dim;
        long N = x.dim(d);
        IFloatTensor meanX = x.mean(d, true);
        IFloatTensor jvpVar = x.sub(meanX).mul(this.tangent).mul((float)(2.0 / N));
        // Reduce along dim: sum of JVP_var contributions along the reduction dimension
        IFloatTensor jvpVarReduced = jvpVar.sum(d, keepdim);
        // JVP_std = JVP_var / (2 * std)
        IFloatTensor jvp = jvpVarReduced.div(p.value().mul(2.0f));
        return new TangentDiffTensor(p, jvp, List.of(this), p);
    }
    @Override public IDiffTensor var(int dim, boolean keepdim) {
        RereDiffTensor p = (RereDiffTensor) primal.var(dim, keepdim);
        // var(X) = E[(X - E[X])^2]. JVP: d(var)/dX_i = 2 * (X_i - mean(X)) / N * dX_i
        IFloatTensor x = primal.value();
        int rank = x.rank();
        int d = dim < 0 ? dim + rank : dim;
        long N = x.dim(d);
        IFloatTensor meanX = x.mean(d, true);
        IFloatTensor jvp = x.sub(meanX).mul(this.tangent).mul((float)(2.0 / N));
        // Reduce along dim: sum of JVP contributions
        jvp = jvp.sum(d, keepdim);
        return new TangentDiffTensor(p, jvp, List.of(this), p);
    }

    // ---- normalization ----
    @Override public IDiffTensor layerNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        TangentDiffTensor g = (TangentDiffTensor) gamma;
        TangentDiffTensor b = (TangentDiffTensor) beta;
        RereDiffTensor p = (RereDiffTensor) primal.layerNorm(g.primal, b.primal, eps);
        float[] xd = primal.value().toFloatArray();
        float[] gd = g.primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int n = xd.length;
        int features = gd.length;
        int batch = n / features;
        float[] jvp = new float[n];
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int off = batchIdx * features;
            float mean = 0;
            for (int j = 0; j < features; j++) mean += xd[off + j];
            mean /= features;
            float var = 0;
            for (int j = 0; j < features; j++) { float dd = xd[off + j] - mean; var += dd * dd; }
            var /= features;
            float sigma = (float) Math.sqrt(var + eps);
            float invF = 1.0f / features;
            float[] xHat = new float[features];
            float meanT = 0, meanTXHat = 0;
            for (int j = 0; j < features; j++) {
                xHat[j] = (float) ((xd[off + j] - mean) / sigma);
                meanT += td[off + j];
                meanTXHat += td[off + j] * xHat[j];
            }
            meanT *= invF; meanTXHat *= invF;
            for (int j = 0; j < features; j++) {
                jvp[off + j] = (float) (gd[j] / sigma * (td[off + j] - meanT - xHat[j] * meanTXHat));
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this, g, b), p);
    }

    @Override public IDiffTensor batchNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        TangentDiffTensor g = (TangentDiffTensor) gamma;
        TangentDiffTensor b = (TangentDiffTensor) beta;
        RereDiffTensor p = (RereDiffTensor) primal.batchNorm(g.primal, b.primal, eps);
        // JVP via RereFloatTensor tensor ops (COMPUTER-accelerated internally).
        // batchNorm treats last dim as features, normalizes over all other dims.
        float[] xd = primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        float[] gd = g.primal.value().toFloatArray();
        int total = (int) primal.totalSize();
        int features = primal.shape()[primal.rank() - 1];
        int batch = total / features;
        int[] flatShape = new int[]{batch, features};
        RereFloatTensor xr = new RereFloatTensor(xd, flatShape);
        RereFloatTensor tr = new RereFloatTensor(td, flatShape);
        RereFloatTensor gr = new RereFloatTensor(gd, new int[]{1, features});
        // Per-feature statistics via dim-0 reduction (COMPUTER-accelerated reduce/sum)
        IFloatTensor mx = xr.mean(0, true);
        IFloatTensor centered = xr.sub(mx);
        IFloatTensor is = centered.pow(2).sum(0, true).div(batch).add(eps).sqrt().pow(-1.0f);
        IFloatTensor xh = centered.mul(is);  // x_hat
        IFloatTensor mt = tr.mean(0, true);
        IFloatTensor mxh = tr.mul(xh).mean(0, true);
        // jvp = gamma / sigma * (t - meanT - xH * meanTXH)
        float[] jvp = tr.sub(mt).sub(xh.mul(mxh)).mul(is).mul(gr).toFloatArray();
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this, g, b), p);
    }

    @Override public IDiffTensor rmsNorm(IDiffTensor gamma, float eps) {
        TangentDiffTensor g = (TangentDiffTensor) gamma;
        RereDiffTensor p = (RereDiffTensor) primal.rmsNorm(g.primal, eps);
        float[] xd = primal.value().toFloatArray();
        float[] gd = g.primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int n = xd.length;
        int features = gd.length;
        int batch = n / features;
        float[] jvp = new float[n];
        for (int batchIdx = 0; batchIdx < batch; batchIdx++) {
            int off = batchIdx * features;
            float sumSq = 0, sumXT = 0;
            for (int j = 0; j < features; j++) {
                sumSq += xd[off + j] * xd[off + j];
                sumXT += td[off + j] * xd[off + j];
            }
            float rms = (float) Math.sqrt(sumSq / features + eps);
            float invRms = 1.0f / rms;
            float scale = sumXT / (features * rms * rms); // sumXT / (N * rms^2)
            for (int j = 0; j < features; j++) {
                // jvp = gamma / rms * (td - x * sumXT / (N * rms^2)) + x / rms * gamma_tangent
                jvp[off + j] = (float) (gd[j] * invRms * (td[off + j] - xd[off + j] * scale));
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this, g), p);
    }

    @Override public IDiffTensor embedding(IDiffTensor indices) {
        TangentDiffTensor idx = (TangentDiffTensor) indices;
        RereDiffTensor p = (RereDiffTensor) primal.embedding(idx.primal);
        // JVP: gather tangent rows indexed by indices
        float[] tData = this.tangent.toFloatArray();
        float[] idxData = idx.primal.value().toFloatArray();
        int embeddingDim = primal.dim(primal.rank() - 1);
        int n = (int) idx.primal.totalSize();
        float[] jvp = new float[n * embeddingDim];
        for (int i = 0; i < n; i++) {
            int row = (int) idxData[i];
            System.arraycopy(tData, row * embeddingDim, jvp, i * embeddingDim, embeddingDim);
        }
        int[] idxShape = idx.primal.shape();
        int[] outShape = new int[idxShape.length + 1];
        System.arraycopy(idxShape, 0, outShape, 0, idxShape.length);
        outShape[idxShape.length] = embeddingDim;
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, outShape), List.of(this, idx), p);
    }

    @Override public IDiffTensor rope(int dim, int maxLen, float base) {
        RereDiffTensor p = (RereDiffTensor) primal.rope(dim, maxLen, base);
        // JVP: same rotation applied to tangents (linear operation)
        float[] td = this.tangent.toFloatArray();
        int headDim = p.dim(p.rank() - 1);
        long totalSize = primal.totalSize();
        int seqLen = (int) (totalSize / headDim);
        int numPairs = headDim / 2;
        float[] jvp = new float[td.length];
        for (int pos = 0; pos < seqLen; pos++) {
            int baseOff = pos * headDim;
            for (int i = 0; i < numPairs; i++) {
                float theta = (float) (pos / Math.pow(base, 2.0 * i / dim));
                float c = (float) Math.cos(theta), s = (float) Math.sin(theta);
                int idx2i = baseOff + 2 * i;
                int idx2i1 = idx2i + 1;
                float t1 = td[idx2i], t2 = td[idx2i1];
                jvp[idx2i] = (float) (t1 * c - t2 * s);
                jvp[idx2i1] = (float) (t1 * s + t2 * c);
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor[] lstmCell(IDiffTensor x, IDiffTensor hPrev, IDiffTensor cPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        TangentDiffTensor tx = (TangentDiffTensor) x;
        TangentDiffTensor th = (TangentDiffTensor) hPrev;
        TangentDiffTensor tc = (TangentDiffTensor) cPrev;
        TangentDiffTensor twi = (TangentDiffTensor) wInput;
        TangentDiffTensor twh = (TangentDiffTensor) wHidden;
        RereDiffTensor p = (RereDiffTensor) primal.lstmCell(tx.primal, th.primal, tc.primal,
            twi.primal, twh.primal, bias != null ? ((TangentDiffTensor)bias).primal : null)[0];
        return new IDiffTensor[]{
            new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
                List.of(this, tx, th, tc, twi, twh), p)
        };
    }

    @Override public IDiffTensor gruCell(IDiffTensor x, IDiffTensor hPrev,
            IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) {
        TangentDiffTensor tx = (TangentDiffTensor) x;
        TangentDiffTensor th = (TangentDiffTensor) hPrev;
        TangentDiffTensor twi = (TangentDiffTensor) wInput;
        TangentDiffTensor twh = (TangentDiffTensor) wHidden;
        RereDiffTensor p = (RereDiffTensor) primal.gruCell(tx.primal, th.primal,
            twi.primal, twh.primal, bias != null ? ((TangentDiffTensor)bias).primal : null);
        return new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
            List.of(this, tx, th, twi, twh), p);
    }

    @Override public IDiffTensor groupNorm(int numGroups, IDiffTensor gamma, IDiffTensor beta, float eps) {
        TangentDiffTensor g = (TangentDiffTensor) gamma;
        TangentDiffTensor b = (TangentDiffTensor) beta;
        RereDiffTensor p = (RereDiffTensor) primal.groupNorm(numGroups, g.primal,
            b != null ? b.primal : null, eps);
        // groupNorm JVP via tensor ops: normalize per (N, group) over (groupCh * spatial).
        // NHWC: channel = LAST dim (s[rank-1]), batch = first dim (s[0]), spatial =
        // middle dims. (The old code used C = s[rank-2] and spatial = s[rank-1] only,
        // which was wrong under both NCHW and NHWC conventions for rank-4.)
        int[] s = primal.shape();
        int rank = s.length;
        int C = s[rank - 1];
        int batch = s[0];
        int spatial = (int) (primal.totalSize() / ((long) batch * C));
        if (C % numGroups != 0) return new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
            b != null ? List.of(this, g, b) : List.of(this, g), p);
        int groupCh = C / numGroups;
        int groupSize = groupCh * spatial;
        float[] xd = primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int nGroups = batch * numGroups;
        // Under NHWC a group's elements are stride-C apart, so gather each
        // (batch, group) row into a contiguous [nGroups, groupSize] buffer before
        // running the tensor-op math; scatter the JVP back with the same mapping.
        float[] xg = new float[nGroups * groupSize];
        float[] tg = new float[nGroups * groupSize];
        for (int n = 0; n < batch; n++) {
            for (int gi = 0; gi < numGroups; gi++) {
                for (int gc = 0; gc < groupCh; gc++) {
                    int c = gi * groupCh + gc;
                    for (int sp = 0; sp < spatial; sp++) {
                        int src = (n * spatial + sp) * C + c;
                        int dst = (n * numGroups + gi) * groupSize + gc * spatial + sp;
                        xg[dst] = xd[src];
                        tg[dst] = td[src];
                    }
                }
            }
        }
        RereFloatTensor xr = new RereFloatTensor(xg, new int[]{nGroups, groupSize});
        RereFloatTensor tr = new RereFloatTensor(tg, new int[]{nGroups, groupSize});
        IFloatTensor mx = xr.mean(0, true);
        IFloatTensor centered = xr.sub(mx);
        IFloatTensor is = centered.pow(2).sum(0, true).div(groupSize).add(eps).sqrt().pow(-1.0f);
        IFloatTensor xh = centered.mul(is);
        IFloatTensor mt = tr.mean(0, true);
        IFloatTensor mxh = tr.mul(xh).mean(0, true);
        float[] jvpG = tr.sub(mt).sub(xh.mul(mxh)).mul(is).toFloatArray();
        float[] jvp = new float[jvpG.length];
        for (int n = 0; n < batch; n++) {
            for (int gi = 0; gi < numGroups; gi++) {
                for (int gc = 0; gc < groupCh; gc++) {
                    int c = gi * groupCh + gc;
                    for (int sp = 0; sp < spatial; sp++) {
                        int src = (n * spatial + sp) * C + c;
                        int dst = (n * numGroups + gi) * groupSize + gc * spatial + sp;
                        jvp[src] = jvpG[dst];
                    }
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()),
            b != null ? List.of(this, g, b) : List.of(this, g), p);
    }

    @Override public IDiffTensor flip(int... dims) {
        RereDiffTensor p = (RereDiffTensor) primal.flip(dims);
        float[] jvp = new float[(int) p.totalSize()];
        // flip is linear: apply same flip to tangents
        float[] td = this.tangent.toFloatArray();
        int[] s = p.shape();
        for (long flatIdx = 0; flatIdx < jvp.length; flatIdx++) {
            long dstIdx = 0;
            long srcIdx = flatIdx;
            long stride = 1;
            for (int d = p.rank() - 1; d >= 0; d--) {
                long coord = srcIdx % s[d];
                srcIdx /= s[d];
                for (int fd : dims) { if ((fd < 0 ? fd + p.rank() : fd) == d) { coord = s[d] - 1 - coord; break; } }
                dstIdx += coord * stride;
                stride *= s[d];
            }
            jvp[(int) dstIdx] = td[(int) flatIdx];
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor roll(int[] shifts, int[] dims) {
        // roll decomposes into split/cat — linear, so apply same roll to tangents
        IDiffTensor primalRolled = primal.roll(java.util.Arrays.copyOf(shifts, shifts.length),
            java.util.Arrays.copyOf(dims, dims.length));
        RereDiffTensor p = (RereDiffTensor) primalRolled;
        // Apply roll to tangents via decomposition
        IFloatTensor tResult = this.tangent;
        for (int i = 0; i < shifts.length; i++) {
            int d = (dims[i] < 0 ? dims[i] + tResult.rank() : dims[i]);
            int dimSize = tResult.dim(d);
            int shift = ((shifts[i] % dimSize) + dimSize) % dimSize;
            if (shift == 0) continue;
            IFloatTensor[] parts = { tResult.narrow(d, dimSize - shift, shift),
                                      tResult.narrow(d, 0, dimSize - shift) };
            tResult = parts[0].cat(d, parts[1]);
        }
        float[] jvp = tResult.toFloatArray();
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor repeatInterleave(int repeats, int dim) {
        RereDiffTensor p = (RereDiffTensor) primal.repeatInterleave(repeats, dim);
        // repeatInterleave on tangent: same index pattern
        int d = (dim < 0 ? dim + this.tangent.rank() : dim);
        int dimSize = this.tangent.dim(d);
        float[] td = this.tangent.toFloatArray();
        int[] ts = this.tangent.shape();
        int[] js = new int[ts.length];
        js[d] = dimSize * repeats;
        for (int i = 0; i < ts.length; i++) if (i != d) js[i] = ts[i];
        float[] jvp = new float[(int) p.totalSize()];
        int repeatStride = 1;
        for (int i = d + 1; i < ts.length; i++) repeatStride *= ts[i];
        int outerStride = repeatStride * dimSize;
        int outerCount = (int) this.tangent.totalSize() / (dimSize * repeatStride);
        for (int o = 0; o < outerCount; o++) {
            for (int i = 0; i < dimSize; i++) {
                for (int r = 0; r < repeats; r++) {
                    for (int s = 0; s < repeatStride; s++) {
                        int src = o * outerStride + i * repeatStride + s;
                        int dst = o * outerStride * repeats + (i * repeats + r) * repeatStride + s;
                        jvp[dst] = td[src];
                    }
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }


    /**
     * Compute scalar JVP for loss functions: JVP = dot(grad_input, tangent_input) + dot(grad_target, tangent_target).
     * Backpropagates through the loss node p, then computes dot product of input gradients with their tangents.
     */
    private static float[] lossJVP(RereDiffTensor lossNode, TangentDiffTensor input, TangentDiffTensor target) {
        lossNode.backward();
        FloatVectorComputer comp = COMPUTER;
        float jvp = 0f;
        IFloatTensor gx = input.primal.grad();
        if (gx != null) {
            float[] gxd = gx.toFloatArray();
            float[] tx = input.tangent.toFloatArray();
            float[] prod = comp.binaryOperate(gxd, tx, BinaryOperation.MULTIPLY);
            jvp += comp.reduceOperate(prod, ReduceOperation.SUM);
        }
        IFloatTensor gt = target.primal.grad();
        if (gt != null) {
            float[] gtd = gt.toFloatArray();
            float[] ty = target.tangent.toFloatArray();
            float[] prod = comp.binaryOperate(gtd, ty, BinaryOperation.MULTIPLY);
            jvp += comp.reduceOperate(prod, ReduceOperation.SUM);
        }
        return new float[]{jvp};
    }
    @Override public IDiffTensor smoothL1Loss(IDiffTensor target, float beta) {
        TangentDiffTensor t = (TangentDiffTensor) target;
        RereDiffTensor p = (RereDiffTensor) primal.smoothL1Loss(t.primal, beta);
        float[] jvpVal = lossJVP(p, this, t);
        return new TangentDiffTensor(p, new RereFloatTensor(jvpVal, 1), List.of(this, t), p);
    }
    @Override public IDiffTensor bceLoss(IDiffTensor target) {
        TangentDiffTensor t = (TangentDiffTensor) target;
        RereDiffTensor p = (RereDiffTensor) primal.bceLoss(t.primal);
        float[] jvpVal = lossJVP(p, this, t);
        return new TangentDiffTensor(p, new RereFloatTensor(jvpVal, 1), List.of(this, t), p);
    }
    @Override public IDiffTensor focalLoss(IDiffTensor target, float alpha, float gamma) {
        TangentDiffTensor t = (TangentDiffTensor) target;
        RereDiffTensor p = (RereDiffTensor) primal.focalLoss(t.primal, alpha, gamma);
        float[] jvpVal = lossJVP(p, this, t);
        return new TangentDiffTensor(p, new RereFloatTensor(jvpVal, 1), List.of(this, t), p);
    }
    @Override public IDiffTensor diceLoss(IDiffTensor target, float smooth) {
        TangentDiffTensor t = (TangentDiffTensor) target;
        RereDiffTensor p = (RereDiffTensor) primal.diceLoss(t.primal, smooth);
        float[] jvpVal = lossJVP(p, this, t);
        return new TangentDiffTensor(p, new RereFloatTensor(jvpVal, 1), List.of(this, t), p);
    }

    @Override public IDiffTensor nllLoss(IDiffTensor target, int classDim) {
        TangentDiffTensor t = (TangentDiffTensor) target;
        RereDiffTensor p = (RereDiffTensor) primal.nllLoss(t.primal, classDim);
        float[] jvpVal = lossJVP(p, this, t);
        return new TangentDiffTensor(p, new RereFloatTensor(jvpVal, 1), List.of(this, t), p);
    }

    @Override public IDiffTensor maxPool2d(int kH, int kW, int stride, int padding) {
        RereDiffTensor p = (RereDiffTensor) primal.maxPool2d(kH, kW, stride, padding);
        // maxPool2d JVP (NHWC): scatter tangent values using argmax indices from primal input
        float[] xd = primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        int[] s = primal.shape();
        int N = s[0], H = s[1], W = s[2], C = s[3];
        int effStride = (stride <= 0) ? kH : stride;
        int outH = (H + 2 * padding - kH) / effStride + 1;
        int outW = (W + 2 * padding - kW) / effStride + 1;
        float[] jvp = new float[N * outH * outW * C];
        int inWc = W * C; // NHWC row stride
        // Structural loop: window-based pooling (not element-wise, cannot use vector computer)
        for (int n = 0; n < N; n++) {
            int inOff = n * H * W * C;
            int outOff = n * outH * outW * C;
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
                                if (xd[flatIdx] > maxVal) { maxVal = xd[flatIdx]; maxPos = flatIdx; }
                            }
                        }
                        jvp[outOff + outSpatial + c] = (maxPos >= 0) ? td[maxPos] : 0;
                    }
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    /**
     * @deprecated {@link #maxPool2d} is NHWC-native now; this alias delegates to it.
     */
    @Deprecated
    @Override public IDiffTensor maxPool2dNhwc(int kH, int kW, int stride, int padding) {
        return maxPool2d(kH, kW, stride, padding);
    }

    @Override public IDiffTensor avgPool2d(int kH, int kW, int stride, int padding) {
        RereDiffTensor p = (RereDiffTensor) primal.avgPool2d(kH, kW, stride, padding);
        // avgPool2d is linear (NHWC): JVP = avgPool2d(tangent) — same averaging applied to tangent
        float[] td = this.tangent.toFloatArray();
        int[] s = primal.shape();
        int N = s[0], H = s[1], W = s[2], C = s[3];
        int effStride = (stride <= 0) ? kH : stride;
        int outH = (H + 2 * padding - kH) / effStride + 1;
        int outW = (W + 2 * padding - kW) / effStride + 1;
        float[] jvp = new float[N * outH * outW * C];
        int inWc = W * C; // NHWC row stride
        // Structural loop: window-based pooling (not element-wise, cannot use vector computer)
        for (int n = 0; n < N; n++) {
            int inOff = n * H * W * C;
            int outOff = n * outH * outW * C;
            for (int oh = 0; oh < outH; oh++) {
                int inRowStart = oh * effStride - padding;
                for (int ow = 0; ow < outW; ow++) {
                    int inColStart = ow * effStride - padding;
                    int outSpatial = (oh * outW + ow) * C;
                    for (int c = 0; c < C; c++) {
                        float sum = 0;
                        int count = 0;
                        for (int kh = 0; kh < kH; kh++) {
                            int inRow = inRowStart + kh;
                            if (inRow < 0 || inRow >= H) continue;
                            int inRowOff = inOff + inRow * inWc;
                            for (int kw = 0; kw < kW; kw++) {
                                int inCol = inColStart + kw;
                                if (inCol < 0 || inCol >= W) continue;
                                sum += td[inRowOff + inCol * C + c];
                                count++;
                            }
                        }
                        jvp[outOff + outSpatial + c] = (count > 0) ? sum / count : 0;
                    }
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor adaptiveAvgPool2d(int outH, int outW) {
        RereDiffTensor p = (RereDiffTensor) primal.adaptiveAvgPool2d(outH, outW);
        // adaptiveAvgPool2d is linear (NHWC): JVP = adaptiveAvgPool2d(tangent)
        float[] td = this.tangent.toFloatArray();
        int[] s = primal.shape();
        int N = s[0], H = s[1], W = s[2], C = s[3];
        float[] jvp = new float[N * outH * outW * C];
        // Structural loop: adaptive pooling (not element-wise, cannot use vector computer)
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < outH; oh++) {
                int hStart = (int) Math.floor((double) oh * H / outH);
                int hEnd = (int) Math.ceil((double) (oh + 1) * H / outH);
                for (int ow = 0; ow < outW; ow++) {
                    int wStart = (int) Math.floor((double) ow * W / outW);
                    int wEnd = (int) Math.ceil((double) (ow + 1) * W / outW);
                    int outSpatial = ((n * outH + oh) * outW + ow) * C;
                    for (int c = 0; c < C; c++) {
                        float sum = 0;
                        int count = 0;
                        for (int ih = hStart; ih < hEnd; ih++) {
                            int rowOff = (n * H + ih) * W * C;
                            for (int iw = wStart; iw < wEnd; iw++) {
                                sum += td[rowOff + iw * C + c];
                                count++;
                            }
                        }
                        jvp[outSpatial + c] = (count > 0) ? sum / count : 0;
                    }
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), List.of(this), p);
    }

    @Override public IDiffTensor oneHot(int numClasses) {
        RereDiffTensor p = (RereDiffTensor) primal.oneHot(numClasses);
        // oneHot is piecewise constant: the output is 0 or 1 and does not change
        // with small perturbations of the input, so JVP = 0 (mathematically correct).
        return new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor instanceNorm(IDiffTensor gamma, IDiffTensor beta, float eps) {
        TangentDiffTensor g = (TangentDiffTensor) gamma;
        TangentDiffTensor b = (TangentDiffTensor) beta;
        RereDiffTensor p = (RereDiffTensor) primal.instanceNorm(g.primal,
            b != null ? b.primal : null, eps);
        // instanceNorm JVP via tensor ops: normalize per (N, C) over spatial dims.
        // NHWC: channel = LAST dim (s[rank-1]), batch = first dim (s[0]), spatial =
        // middle dims. Each (batch, channel) instance's spatial elements are stride-C
        // apart under NHWC, so gather them into a contiguous [nInst, spatial] buffer
        // before the tensor-op math, then scatter the JVP back with the same mapping.
        // (No layout conversion of the primal — gather/scatter is index movement only.)
        int[] s = primal.shape();
        int rank = s.length;
        if (rank < 2) return new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
            b != null ? List.of(this, g, b) : List.of(this, g), p);
        int batch = s[0];
        int C = s[rank - 1];
        int spatial = (int) (primal.totalSize() / ((long) batch * C));
        int nInst = batch * C;
        float[] xd = primal.value().toFloatArray();
        float[] td = this.tangent.toFloatArray();
        float[] xg = new float[nInst * spatial];
        float[] tg = new float[nInst * spatial];
        for (int n = 0; n < batch; n++) {
            for (int c = 0; c < C; c++) {
                for (int sp = 0; sp < spatial; sp++) {
                    int src = (n * spatial + sp) * C + c;
                    int dst = (n * C + c) * spatial + sp;
                    xg[dst] = xd[src];
                    tg[dst] = td[src];
                }
            }
        }
        RereFloatTensor xr = new RereFloatTensor(xg, new int[]{nInst, spatial});
        RereFloatTensor tr = new RereFloatTensor(tg, new int[]{nInst, spatial});
        IFloatTensor mx = xr.mean(0, true);
        IFloatTensor centered = xr.sub(mx);
        IFloatTensor is = centered.pow(2).sum(0, true).div(spatial).add(eps).sqrt().pow(-1.0f);
        IFloatTensor xh = centered.mul(is);
        IFloatTensor mt = tr.mean(0, true);
        IFloatTensor mxh = tr.mul(xh).mean(0, true);
        // JVP = sigma⁻¹ * (t - meanT - xH * meanTXH) per (N,C) instance
        float[] jvpG = tr.sub(mt).sub(xh.mul(mxh)).mul(is).toFloatArray();
        float[] jvp = new float[jvpG.length];
        for (int n = 0; n < batch; n++) {
            for (int c = 0; c < C; c++) {
                for (int sp = 0; sp < spatial; sp++) {
                    int src = (n * spatial + sp) * C + c;
                    int dst = (n * C + c) * spatial + sp;
                    jvp[src] = jvpG[dst];
                }
            }
        }
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()),
            b != null ? List.of(this, g, b) : List.of(this, g), p);
    }

    @Override public IDiffTensor diagEmbed(int offset, int dim1, int dim2) {
        RereDiffTensor p = (RereDiffTensor) primal.diagEmbed(offset, dim1, dim2);
        return new TangentDiffTensor(p, new RereFloatTensor(new float[(int)p.totalSize()], p.shape()).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor dropout2d(float p) {
        RereDiffTensor pt = (RereDiffTensor) primal.dropout2d(p);
        // JVP for dropout2d: apply the same channel-wise mask to the tangent.
        // The mask is stored on the primal output node by DiffTensorExtOps.dropout2d.
        // NHWC semantics: one mask entry per (batch, channel) — batch = s[0],
        // channel = s[rank-1] (LAST dim), spatial = middle dims; the mask expands to
        // every spatial cell of that channel with NHWC indexing.
        float[] mask = pt.dropoutMask;
        if (mask != null) {
            float[] td = this.tangent.toFloatArray();
            int[] s = pt.shape();
            int rankLocal = s.length;
            int batch = s[0];
            int numChannels = s[rankLocal - 1];
            if (mask.length != batch * numChannels) {
                // Mask layout mismatch — refuse to apply a wrong-axis mask (fall back to zero)
                return new TangentDiffTensor(pt, new RereFloatTensor(new float[(int)pt.totalSize()], pt.shape()).fill_(0f),
                    List.of(this), pt);
            }
            int spatial = td.length / (batch * numChannels);
            // Expand channel mask to full spatial size (structural loop over channels, not element-wise math)
            float[] expandedMask = new float[td.length];
            for (int n = 0; n < batch; n++) {
                for (int c = 0; c < numChannels; c++) {
                    float m = mask[n * numChannels + c];
                    for (int sp = 0; sp < spatial; sp++) {
                        expandedMask[(n * spatial + sp) * numChannels + c] = m;
                    }
                }
            }
            float[] jvp = COMPUTER.binaryOperate(td, expandedMask, com.yishape.lab.math.compute.ops.BinaryOperation.MULTIPLY);
            return new TangentDiffTensor(pt, new RereFloatTensor(jvp, s), List.of(this), pt);
        }
        // Mask unavailable (should not happen for standard dropout2d path) — fall back to zero
        return new TangentDiffTensor(pt, new RereFloatTensor(new float[(int)pt.totalSize()], pt.shape()).fill_(0f),
            List.of(this), pt);
    }

    @Override public IDiffTensor depthwiseConv1d(IDiffTensor weight, int stride, int padding) {
        TangentDiffTensor w = (TangentDiffTensor) weight;
        RereDiffTensor p = (RereDiffTensor) primal.depthwiseConv1d(w.primal, stride, padding);
        // depthwiseConv1d is bilinear: JVP = conv1d(tangent_input, weight) + conv1d(input, tangent_weight)
        float[] td = this.tangent.toFloatArray();
        float[] wd = w.tangent.toFloatArray();
        RereDiffTensor tInput = new RereDiffTensor(td, primal.shape());
        RereDiffTensor tWeight = new RereDiffTensor(wd, w.primal.shape());
        IDiffTensor jvpInput = tInput.depthwiseConv1d(w.primal, stride, padding);
        IDiffTensor jvpWeight = primal.depthwiseConv1d(tWeight, stride, padding);
        IDiffTensor jvp = jvpInput.add(jvpWeight);
        return new TangentDiffTensor(p, jvp, List.of(this, w), p);
    }

    @Override public IDiffTensor interpolate(float scaleFactor, String mode) {
        RereDiffTensor p = (RereDiffTensor) primal.interpolate(scaleFactor, mode);
        // interpolate is linear in input: JVP = interpolate(tangent, scaleFactor, mode)
        float[] td = this.tangent.toFloatArray();
        RereDiffTensor tInput = new RereDiffTensor(td, primal.shape());
        IDiffTensor jvpTerm = tInput.interpolate(scaleFactor, mode);
        return new TangentDiffTensor(p, jvpTerm, List.of(this), p);
    }

    @Override public IDiffTensor logDet() {
        RereDiffTensor p = (RereDiffTensor) primal.logDet();
        return new TangentDiffTensor(p, new RereFloatTensor(new float[1], 1).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor[] slogDet() {
        IDiffTensor[] pres = primal.slogDet();
        RereDiffTensor p0 = (RereDiffTensor) pres[0];
        RereDiffTensor p1 = (RereDiffTensor) pres[1];
        return new IDiffTensor[]{
            new TangentDiffTensor(p0, new RereFloatTensor(new float[1], 1).fill_(0f), List.of(this), p0),
            new TangentDiffTensor(p1, new RereFloatTensor(new float[1], 1).fill_(0f), List.of(this), p1)
        };
    }

    @Override public IDiffTensor nuclearNorm() {
        RereDiffTensor p = (RereDiffTensor) primal.nuclearNorm();
        return new TangentDiffTensor(p, new RereFloatTensor(new float[1], 1).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths) {
        RereDiffTensor p = (RereDiffTensor) primal.ctcLoss(targets, inputLengths, targetLengths);
        return new TangentDiffTensor(p, new RereFloatTensor(new float[1], 1).fill_(0f),
            List.of(this), p);
    }
    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths, int blank) {
        RereDiffTensor p = (RereDiffTensor) primal.ctcLoss(targets, inputLengths, targetLengths, blank);
        return new TangentDiffTensor(p, new RereFloatTensor(new float[1], 1).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor cross(IDiffTensor other) {
        TangentDiffTensor o = (TangentDiffTensor) other;
        RereDiffTensor p = (RereDiffTensor) primal.cross(o.primal);
        // cross(a,b) is bilinear: JVP = cross(tangent_a, b) + cross(a, tangent_b)
        // Use RereFloatTensor ops to compute cross products without raw loops.
        IFloatTensor ta = this.tangent;
        IFloatTensor tb = o.tangent;
        IFloatTensor xa = primal.value();
        IFloatTensor xb = o.primal.value();
        int rank = ta.rank();
        // Extract components from last dim (size 3) via narrow
        IFloatTensor a0 = ta.narrow(rank - 1, 0, 1);
        IFloatTensor a1 = ta.narrow(rank - 1, 1, 1);
        IFloatTensor a2 = ta.narrow(rank - 1, 2, 1);
        IFloatTensor b0 = tb.narrow(rank - 1, 0, 1);
        IFloatTensor b1 = tb.narrow(rank - 1, 1, 1);
        IFloatTensor b2 = tb.narrow(rank - 1, 2, 1);
        IFloatTensor ya0 = xa.narrow(rank - 1, 0, 1);
        IFloatTensor ya1 = xa.narrow(rank - 1, 1, 1);
        IFloatTensor ya2 = xa.narrow(rank - 1, 2, 1);
        IFloatTensor yb0 = xb.narrow(rank - 1, 0, 1);
        IFloatTensor yb1 = xb.narrow(rank - 1, 1, 1);
        IFloatTensor yb2 = xb.narrow(rank - 1, 2, 1);
        // cross(tangent_a, b) + cross(a, tangent_b)
        IFloatTensor c0 = a1.mul(yb2).sub(a2.mul(yb1)).add(ya1.mul(b2)).sub(ya2.mul(b1));
        IFloatTensor c1 = a2.mul(yb0).sub(a0.mul(yb2)).add(ya2.mul(b0)).sub(ya0.mul(b2));
        IFloatTensor c2 = a0.mul(yb1).sub(a1.mul(yb0)).add(ya0.mul(b1)).sub(ya1.mul(b0));
        // Concatenate along last dim to restore [..., 3] shape
        IFloatTensor jvp = c0.cat(rank - 1, c1, c2);
        return new TangentDiffTensor(p, jvp, List.of(this, o), p);
    }

    @Override public IDiffTensor gridSample(IDiffTensor grid, String mode, String paddingMode) {
        RereDiffTensor p = (RereDiffTensor) primal.gridSample(grid, mode, paddingMode);
        // gridSample is linear in input: JVP = gridSample(tangent, grid, mode, paddingMode)
        float[] td = this.tangent.toFloatArray();
        RereDiffTensor tInput = new RereDiffTensor(td, primal.shape());
        IDiffTensor jvpTerm = tInput.gridSample(grid, mode, paddingMode);
        return new TangentDiffTensor(p, jvpTerm, List.of(this), p);
    }

    @Override public IDiffTensor trapezoidalScan(IDiffTensor delta, IDiffTensor A, IDiffTensor B,
                                                  IDiffTensor C, IDiffTensor D) {
        RereDiffTensor p = (RereDiffTensor) primal.trapezoidalScan(delta, A, B, C, D);
        return new TangentDiffTensor(p, new RereFloatTensor(new float[(int) p.totalSize()], p.shape()).fill_(0f),
            List.of(this), p);
    }

    @Override public IDiffTensor conv2d(IDiffTensor weight, IDiffTensor bias,
            int stride, int padding, int dilation) {
        // Forward-mode JVP for conv2d: bilinear = conv2d(tangent_input, weight, bias) + conv2d(input, tangent_weight, tangent_bias)
        // NHWC contract: input [N,H,W,C], weight [M,kH,kW,C], output [N,outH,outW,M],
        // bias [M] — the primal/tangent shapes are passed through unchanged, so only the
        // bias broadcast below is layout-sensitive.
        TangentDiffTensor w = (TangentDiffTensor) weight;
        TangentDiffTensor b = (TangentDiffTensor) bias;
        RereDiffTensor p = (RereDiffTensor) primal.conv2d(w.primal,
            b != null ? b.primal : null, stride, padding, dilation);
        float[] td = this.tangent.toFloatArray();
        float[] wd = w.tangent.toFloatArray();
        RereDiffTensor tInput = new RereDiffTensor(td, primal.shape());
        RereDiffTensor tWeight = new RereDiffTensor(wd, w.primal.shape());
        IDiffTensor jvpInput = tInput.conv2d(w.primal, b != null ? b.primal : null, stride, padding, dilation);
        IDiffTensor jvpWeight = primal.conv2d(tWeight, b != null ? b.primal : null, stride, padding, dilation);
        IDiffTensor jvp = jvpInput.add(jvpWeight);
        if (b != null) {
            // Bias JVP: tangent_bias [M] broadcast to NHWC output [N, outH, outW, M]
            // unsqueeze to [1, 1, 1, M] then expand for broadcast-add
            RereDiffTensor tBias = new RereDiffTensor(b.tangent.toFloatArray(), b.primal.shape());
            IDiffTensor biasTerm = tBias.unsqueeze(0).unsqueeze(1).unsqueeze(2).expand(p.shape());
            jvp = jvp.add(biasTerm);
        }
        return new TangentDiffTensor(p, jvp, List.of(this, w, b).stream().filter(java.util.Objects::nonNull).toList(), p);
    }

    @Override public IDiffTensor scaledDotProductAttention(IDiffTensor key, IDiffTensor vTensor,
            IDiffTensor mask, float dropout) {
        TangentDiffTensor k = (TangentDiffTensor) key;
        TangentDiffTensor v = (TangentDiffTensor) vTensor;
        TangentDiffTensor m = (TangentDiffTensor) mask;
        // M16: the JVP below only propagates V's tangent — the softmax derivative
        // w.r.t. Q and K (dQ, dK) is NOT implemented and is dropped. If Q or K
        // carry a nonzero tangent, the result would be a silently-wrong JVP; refuse
        // rather than return bad values. Use abs-max (accelerated) to detect.
        FloatVectorComputer vcChk = COMPUTER;
        float[] qTan = this.tangent.toFloatArray();
        float[] kTan = k.tangent.toFloatArray();
        float qMaxAbs = vcChk.reduceOperate(vcChk.universalOperate(qTan, UniversalOperation.ABS, 0.0f), ReduceOperation.MAX);
        float kMaxAbs = vcChk.reduceOperate(vcChk.universalOperate(kTan, UniversalOperation.ABS, 0.0f), ReduceOperation.MAX);
        if (qMaxAbs != 0.0f || kMaxAbs != 0.0f) {
            throw new UnsupportedOperationException(
                "TangentDiffTensor.scaledDotProductAttention: JVP only supports a nonzero V tangent; "
                + "Q/K tangents must be zero (their softmax derivative is not implemented).");
        }
        RereDiffTensor p = (RereDiffTensor) primal.scaledDotProductAttention(
            k.primal, v.primal, m != null ? m.primal : null, dropout);
        // JVP for attention: Q and K tangents are zero → softmax derivative term = 0.
        // JVP = attn_weights @ tangent_V where attn_weights = softmax(Q @ K^T / sqrt(d_k))
        // Use raw arrays via FloatFlatGemm + FloatVectorComputer for acceleration.
        int[] qShape = primal.shape();
        int[] kShape = k.primal.shape();
        int[] vShape = v.primal.shape();
        int batch = qShape[0], seqQ = qShape[1], dk = qShape[2];
        int seqK = kShape[1], dv = vShape[2];
        float[] qd = primal.value().toFloatArray();
        float[] kd = k.primal.value().toFloatArray();
        float scale = (float) (1.0 / Math.sqrt(dk));
        int qStride = seqQ * dk;
        int kStride = seqK * dk;
        int scoresStride = seqQ * seqK;
        FloatVectorComputer vc = COMPUTER;
        float[] scoresFlat = new float[batch * scoresStride];
        for (int b = 0; b < batch; b++) {
            float[] qSlice = java.util.Arrays.copyOfRange(qd, b * qStride, b * qStride + qStride);
            float[] kSlice = java.util.Arrays.copyOfRange(kd, b * kStride, b * kStride + kStride);
            float[] kT = FloatFlatGemm.flatTranspose(kSlice, seqK, dk);
            float[] rawScores = FloatFlatGemm.flatMmul(qSlice, seqQ, dk, kT, seqK);
            float[] scaled = vc.binaryOperate(rawScores, scale, BinaryOperation.MULTIPLY);
            // Row-wise softmax via FloatVectorComputer (GPU→SIMD→SISD)
            for (int r = 0; r < seqQ; r++) {
                int offset = r * seqK;
                float[] row = java.util.Arrays.copyOfRange(scaled, offset, offset + seqK);
                float rowMax = vc.reduceOperate(row, ReduceOperation.MAX);
                float[] shifted = vc.binaryOperate(row, rowMax, BinaryOperation.SUBTRACT);
                float[] expVals = vc.universalOperate(shifted, UniversalOperation.EXP, 0.0f);
                float sumExp = vc.reduceOperate(expVals, ReduceOperation.SUM);
                float[] probs = vc.binaryOperate(expVals, sumExp, BinaryOperation.DIVIDE);
                System.arraycopy(probs, 0, scoresFlat, b * scoresStride + offset, seqK);
            }
        }
        // JVP = attn @ tangent_V
        float[] vd = v.tangent.toFloatArray();
        int vStride = seqK * dv;
        float[] jvp = new float[batch * seqQ * dv];
        for (int b = 0; b < batch; b++) {
            float[] attnSlice = java.util.Arrays.copyOfRange(scoresFlat, b * scoresStride, b * scoresStride + scoresStride);
            float[] vSlice = java.util.Arrays.copyOfRange(vd, b * vStride, b * vStride + vStride);
            float[] vT = FloatFlatGemm.flatTranspose(vSlice, seqK, dv);
            float[] result = FloatFlatGemm.flatMmul(attnSlice, seqQ, seqK, vT, dv);
            System.arraycopy(result, 0, jvp, b * seqQ * dv, seqQ * dv);
        }
        List<TangentDiffTensor> inputs = new java.util.ArrayList<>();
        inputs.add(this); inputs.add(k); inputs.add(v);
        return new TangentDiffTensor(p, new RereFloatTensor(jvp, p.shape()), inputs, p);
    }

    // ---- in-place ops ----
    @Override public IDiffTensor add_(IFloatTensor other) {
        TangentDiffTensor o = (TangentDiffTensor) other;
        float[] aT = this.tangent.toFloatArray();
        float[] bT = o.tangent.toFloatArray();
        this.tangent.copy_(new RereFloatTensor(COMPUTER.binaryOperate(aT, bT, BinaryOperation.ADD), this.tangent.shape()));
        primal.add_(o.primal);
        return this;
    }
    @Override public IDiffTensor sub_(IFloatTensor other) {
        TangentDiffTensor o = (TangentDiffTensor) other;
        float[] aT = this.tangent.toFloatArray();
        float[] bT = o.tangent.toFloatArray();
        this.tangent.copy_(new RereFloatTensor(COMPUTER.binaryOperate(aT, bT, BinaryOperation.SUBTRACT), this.tangent.shape()));
        primal.sub_(o.primal);
        return this;
    }
    @Override public IDiffTensor mul_(IFloatTensor other) {
        TangentDiffTensor o = (TangentDiffTensor) other;
        float[] aV = this.primal.value().toFloatArray();
        float[] bV = o.primal.value().toFloatArray();
        float[] aT = this.tangent.toFloatArray();
        float[] bT = o.tangent.toFloatArray();
        float[] t = new float[aT.length];
        for (int i = 0; i < t.length; i++) t[i] = aT[i] * bV[i] + aV[i] * bT[i];
        this.tangent.copy_(new RereFloatTensor(t, this.tangent.shape()));
        primal.mul_(o.primal);
        return this;
    }
    @Override public IDiffTensor div_(IFloatTensor other) {
        TangentDiffTensor o = (TangentDiffTensor) other;
        float[] aV = this.primal.value().toFloatArray();
        float[] bV = o.primal.value().toFloatArray();
        float[] aT = this.tangent.toFloatArray();
        float[] bT = o.tangent.toFloatArray();
        float[] t = new float[aT.length];
        for (int i = 0; i < t.length; i++) t[i] = (aT[i] * bV[i] - aV[i] * bT[i]) / (bV[i] * bV[i]);
        this.tangent.copy_(new RereFloatTensor(t, this.tangent.shape()));
        primal.div_(o.primal);
        return this;
    }

    // ---- delegate remaining IFloatTensor methods ----
    // F-CRIT-1/3 (2026-10-02): in-place ops must update the tangent with the
    // DERIVATIVE, not by applying the same op. JVP rules:
    //   d(relu(x))  = [x>0]·t     — mask from OLD primal (capture before mutating)
    //   d(σ(x))     = σ(x)·(1-σ(x))·t — σ of NEW primal equals σ of old
    //   d(tanh(x))  = (1-tanh²)·t — tanh of NEW primal equals tanh of old
    //   d(|x|)      = sign(x)·t   — sign must come from OLD primal (|x| loses it)
    //   d(fill(c))  = 0           — a constant has zero derivative
    @Override public IFloatTensor neg_() { primal.neg_(); tangent.neg_(); return this; }
    @Override public IFloatTensor abs_() {
        // capture sign from OLD primal before |x| destroys it
        float[] xv = primal.toFloatArray();
        float[] tv = tangent.toFloatArray();
        for (int i = 0; i < tv.length; i++) tv[i] = (xv[i] < 0 ? -tv[i] : xv[i] > 0 ? tv[i] : 0f);
        primal.abs_();
        ((IFloatTensor) tangent).copy_(new RereFloatTensor(tv, primal.shape()));
        return this;
    }
    @Override public IFloatTensor relu_() {
        primal.relu_();
        // after relu, primal>0 iff old primal>0 → mask from NEW primal is safe
        float[] pv = primal.toFloatArray();
        float[] tv = tangent.toFloatArray();
        for (int i = 0; i < tv.length; i++) if (!(pv[i] > 0f)) tv[i] = 0f;
        ((IFloatTensor) tangent).copy_(new RereFloatTensor(tv, primal.shape()));
        return this;
    }
    @Override public IFloatTensor sigmoid_() {
        primal.sigmoid_();
        float[] s = primal.toFloatArray(); // σ of new primal == σ of old
        float[] tv = tangent.toFloatArray();
        for (int i = 0; i < tv.length; i++) tv[i] *= s[i] * (1f - s[i]);
        ((IFloatTensor) tangent).copy_(new RereFloatTensor(tv, primal.shape()));
        return this;
    }
    @Override public IFloatTensor tanh_() {
        primal.tanh_();
        float[] th = primal.toFloatArray(); // tanh of new primal == tanh of old
        float[] tv = tangent.toFloatArray();
        for (int i = 0; i < tv.length; i++) tv[i] *= 1f - th[i] * th[i];
        ((IFloatTensor) tangent).copy_(new RereFloatTensor(tv, primal.shape()));
        return this;
    }
    @Override public String toString() { return "TangentDiffTensor(primal=" + primal + ")"; }
    @Override public boolean equals(Object o) {
        if (o instanceof TangentDiffTensor t) return primal.equals(t.primal);
        return primal.equals(o);
    }
    @Override public int hashCode() { return primal.hashCode(); }
    @Override public float[] toFloatArray() { return primal.toFloatArray(); }
    @Override public com.yishape.lab.math.linalg.tensor.IDoubleTensor toDoubleTensor() { return primal.toDoubleTensor(); }
    @Override public IFloatTensor copy() { return clone(); }
    @Override public com.yishape.lab.math.linalg.IFloatMatrix toMatrix() { return primal.toMatrix(); }
    @Override public com.yishape.lab.math.linalg.IFloatVector toVector() { return primal.toVector(); }
    @Override public com.yishape.lab.math.linalg.IFloatVector toVectorCopy() { return primal.toVectorCopy(); }
    @Override public List<IFloatTensor> unstack(int dim) { return primal.unstack(dim); }

    // ---- Phase 0: triu / diag / diagonal / trace / logSumExp / split / chunk / unbind ----

    @Override public IDiffTensor triu(int diagonal) {
        RereDiffTensor p = (RereDiffTensor) primal.triu(diagonal);
        // Tangent: apply same triu mask to tangent data (linear operation)
        float[] tData = this.tangent.toFloatArray().clone();
        int r = p.rank();
        int M = p.dim(r - 2);
        int N = p.dim(r - 1);
        int batchStride = M * N;
        int batchCount = tData.length / batchStride;
        for (int b = 0; b < batchCount; b++) {
            int base = b * batchStride;
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    if (j < i + diagonal) tData[base + i * N + j] = 0.0f;
                }
            }
        }
        IFloatTensor t = new RereFloatTensor(tData, p.shape());
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor diag() {
        RereDiffTensor p = (RereDiffTensor) primal.diag();
        // Tangent: extract diagonal of tangent
        float[] tData = this.tangent.toFloatArray();
        int[] s = this.tangent.shape();
        int r = s.length;
        int M = s[r - 2];
        int batchDim = 1;
        for (int i = 0; i < r - 2; i++) batchDim *= s[i];
        float[] diagData = new float[batchDim * M];
        for (int b = 0; b < batchDim; b++) {
            int base = b * M * M;
            for (int i = 0; i < M; i++) diagData[b * M + i] = tData[base + i * M + i];
        }
        int[] resultShape = (r == 2) ? new int[]{M} : java.util.Arrays.copyOf(s, r - 1);
        if (r > 2) resultShape[r - 2] = M;
        IFloatTensor t = new RereFloatTensor(diagData, resultShape);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor diagonal(int offset, int dim1, int dim2) {
        RereDiffTensor p = (RereDiffTensor) primal.diagonal(offset, dim1, dim2);
        // Tangent: forward-mode AD for diagonal is identity operator on tangent
        // (diagonal is linear). Extract same diagonal from tangent.
        // Reuse primal's diagonal result shape, get tangent's data
        IFloatTensor t = diagonalOnTensor(this.tangent, offset, dim1, dim2);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    /** Helper: apply diagonal extraction to IFloatTensor (not differentiable). */
    private static IFloatTensor diagonalOnTensor(IFloatTensor src, int offset, int dim1, int dim2) {
        int r = src.rank();
        if (dim1 < 0) dim1 += r;
        if (dim2 < 0) dim2 += r;
        int[] s = src.shape();
        int effSize = offset >= 0
            ? Math.max(0, Math.min(s[dim1] - offset, s[dim2]))
            : Math.max(0, Math.min(s[dim1], s[dim2] + offset));
        if (effSize == 0) throw new IllegalArgumentException("diagonal: offset " + offset + " yields empty diagonal");
        int outer = 1;
        for (int i = 0; i < Math.min(dim1, dim2); i++) outer *= s[i];
        int inner = 1;
        for (int i = Math.max(dim1, dim2) + 1; i < r; i++) inner *= s[i];
        float[] vals = src.toFloatArray();
        float[] resultData = new float[outer * effSize * inner];
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < effSize; k++) {
                for (int i = 0; i < inner; i++) {
                    int[] idx = new int[r];
                    int remaining = o;
                    for (int j = Math.min(dim1, dim2) - 1; j >= 0; j--) {
                        idx[j] = remaining % s[j]; remaining /= s[j];
                    }
                    idx[dim1] = offset >= 0 ? k + offset : k;
                    idx[dim2] = offset >= 0 ? k : k - offset;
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
        return new RereFloatTensor(resultData, resultShape);
    }
    @Override public IDiffTensor trace() {
        RereDiffTensor p = (RereDiffTensor) primal.trace();
        // Tangent: trace(tangent)
        IDiffTensor diagT = (IDiffTensor) ((RereDiffTensor) primal.diag()).sum();
        // Actually trace of tangent = diag(tangent).sumAll()
        float diagSum = 0;
        float[] tDiag = computeDiag(tangent);
        for (double v : tDiag) diagSum += v;
        IFloatTensor t = new RereFloatTensor(new float[]{diagSum}, new int[]{1});
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    /** Extract diagonal elements from an IFloatTensor matrix. */
    private static float[] computeDiag(IFloatTensor src) {
        int[] s = src.shape();
        int r = s.length;
        int M = s[r - 2];
        int N = s[r - 1];
        int n = Math.min(M, N);
        int batchDim = 1;
        for (int i = 0; i < r - 2; i++) batchDim *= s[i];
        float[] vals = src.toFloatArray();
        float[] result = new float[batchDim * n];
        for (int b = 0; b < batchDim; b++) {
            int base = b * M * N;
            for (int i = 0; i < n; i++) result[b * n + i] = vals[base + i * N + i];
        }
        return result;
    }
    @Override public IDiffTensor logSumExp(int dim, boolean keepdim) {
        // Forward-mode: JVP = sum(d_tangent * softmax(x), dim)
        int d = (dim < 0 ? dim + primal.rank() : dim);
        RereDiffTensor p = (RereDiffTensor) primal.logSumExp(dim, keepdim);
        IFloatTensor sm = primal.softmax(d);
        IFloatTensor t = this.tangent.mul(sm).sum(d, keepdim);
        return new TangentDiffTensor(p, t, List.of(this), p);
    }
    @Override public IDiffTensor[] split(int splitSize, int dim) {
        IDiffTensor[] primals = primal.split(splitSize, dim);
        IFloatTensor[] tangents = null; // compute below via narrow
        IDiffTensor[] result = new IDiffTensor[primals.length];
        int offset = 0;
        int d = (dim < 0 ? dim + primal.rank() : dim);
        for (int i = 0; i < primals.length; i++) {
            int segSize = primals[i].dim(d < primals[i].rank() ? d : 0);
            IFloatTensor tSeg = this.tangent.narrow(d < this.tangent.rank() ? d : 0, offset, segSize);
            offset += segSize;
            result[i] = new TangentDiffTensor(
                (RereDiffTensor) primals[i], tSeg, List.of(this), (RereDiffTensor) primals[i]);
        }
        return result;
    }
    @Override public IDiffTensor[] split(int[] splitSizes, int dim) {
        int d = (dim < 0 ? dim + primal.rank() : dim);
        int n = splitSizes.length;
        IDiffTensor[] result = new IDiffTensor[n];
        int offset = 0;
        for (int i = 0; i < n; i++) {
            int sz = splitSizes[i];
            RereDiffTensor p = (RereDiffTensor) primal.narrow(d, offset, sz);
            IFloatTensor t = this.tangent.narrow(d, offset, sz);
            offset += sz;
            result[i] = new TangentDiffTensor(p, t, List.of(this), p);
        }
        return result;
    }
    @Override public IDiffTensor[] chunk(int chunks, int dim) {
        int d = (dim < 0 ? dim + primal.rank() : dim);
        int dimSize = primal.dim(d);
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
        int d = (dim < 0 ? dim + primal.rank() : dim);
        int dimSize = primal.dim(d);
        IDiffTensor[] result = new IDiffTensor[dimSize];
        for (int i = 0; i < dimSize; i++) {
            RereDiffTensor p = (RereDiffTensor) primal.narrow(d, i, 1);
            IFloatTensor t = this.tangent.narrow(d, i, 1);
            RereDiffTensor pS = (RereDiffTensor) p.squeeze(d);
            result[i] = new TangentDiffTensor(pS, t.squeeze(d), List.of(this), pS);
        }
        return result;
    }

    @Override public int dim(int axis) { return primal.dim(axis); }
    @Override public IFloatTensor set(float value, int... indices) { primal.set(value, indices); return this; }
    @Override public IFloatTensor fill(float value) { primal.fill(value); return this; }
}
