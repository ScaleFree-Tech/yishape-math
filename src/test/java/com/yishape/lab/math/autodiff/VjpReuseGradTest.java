package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.AutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression for C4: fused sum/mean backward closures must NOT capture a pooled
 * scratch buffer at forward time.
 *
 * <p><b>Root cause.</b> {@code tryFuseSum} / {@code buildFusedSumDim} acquired
 * {@code double[] dxBuf = AutodiffBufferPool.acquire(m)} at <i>forward</i> time and
 * captured it by reference into the {@code backwardFn} closure. The closure ran at
 * <i>backward</i> time, wrote into {@code dxBuf}, then called
 * {@code accGradFromPooled(dxBuf, m)} which {@code release()}-es {@code dxBuf} back
 * to the pool. On graph reuse (retainGraph / VJP / propagateGrad — backward invoked
 * &gt;1× on the same node) the SAME captured {@code dxBuf} was released on every pass,
 * so the pool's free-list accumulated duplicate entries of that array. Two
 * subsequent same-size {@code acquire()} calls then returned the <b>same</b> array
 * (alias) — a silent cross-op corruption hazard.
 *
 * <p><b>Fix.</b> {@code acquire} moved inside the closure (release stays in
 * {@code accGradFromPooled}); each backward pass owns a fresh buffer released exactly
 * once. No forward-time capture.
 *
 * <p>These tests assert both the user-facing contract (correct gradients across
 * reuse) and the internal contract (no free-list duplication → no aliased
 * re-acquire). The pool-no-alias check is the deterministic pre-fix signal: under
 * the old code the second backward double-released {@code dxBuf}, so two later
 * same-size acquires aliased.
 */
public class VjpReuseGradTest {

    private static final float TOL = 1e-12f;

    private static RereDiffTensor leaf(double... data) {
        RereDiffTensor x = new RereDiffTensor(data, data.length);
        x.setRequiresGrad(true);
        return x;
    }

    @Test
    void squareSum_backwardTwice_gradCorrect() {
        // df/dx = 2x
        RereDiffTensor x = leaf(1.0, 2.0, 3.0, 4.0);
        IDiffTensor f = x.square().sum();

        f.backward(true);
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f, 8.0f}, x.gradData(), TOL);

        x.setGradData(new float[]{0.0f, 0.0f, 0.0f, 0.0f});
        f.backward(true);
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f, 8.0f}, x.gradData(), TOL,
            "second backward (retainGraph) must recompute the same gradient");
    }

    /**
     * The deterministic pre-fix signal. Under the old forward-capture code, the
     * second backward double-released the captured {@code dxBuf} into the pool's
     * free-list, so two later same-size acquires returned the SAME array (alias).
     * Post-fix each backward acquires+releases its own buffer, so the free-list
     * never holds duplicates and the two acquires are distinct.
     */
    @Test
    void fusedSum_backwardTwice_poolBuffersDoNotAlias() {
        RereDiffTensor x = leaf(1.0, 2.0, 3.0, 4.0);
        IDiffTensor f = x.square().sum();

        f.backward(true);
        f.backward(true);  // pre-fix: double-releases the forward-captured dxBuf

        double[] a = AutodiffBufferPool.acquire(4);
        double[] b = AutodiffBufferPool.acquire(4);
        assertNotSame(a, b,
            "pool free-list duplicated a buffer (double-release from reused fused backward) "
            + "— two same-size acquires aliased");
        AutodiffBufferPool.release(a);
        AutodiffBufferPool.release(b);
    }

    /**
     * Backward of f, then a same-size backward of g (which reuses f's released
     * buffer from the pool), then backward of f again. Both grads must be correct
     * and g's grad must survive f's second backward (no alias write-back).
     */
    @Test
    void interveningBackward_doesNotCorruptGrads() {
        RereDiffTensor x = leaf(1.0, 2.0, 3.0, 4.0);
        IDiffTensor f = x.square().sum();          // df/dx = 2x
        f.backward(true);
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f, 8.0f}, x.gradData(), TOL);

        RereDiffTensor y = leaf(10.0, 10.0, 10.0, 10.0);
        IDiffTensor g = y.square().sum();          // dg/dy = 2y = 20
        g.backward(true);
        assertArrayEquals(new float[]{20.0f, 20.0f, 20.0f, 20.0f}, y.gradData(), TOL);

        x.setGradData(new float[]{0.0f, 0.0f, 0.0f, 0.0f});
        f.backward(true);                          // reuse f's graph
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f, 8.0f}, x.gradData(), TOL,
            "f's second backward must still be correct after g reused the pool buffer");
        assertArrayEquals(new float[]{20.0f, 20.0f, 20.0f, 20.0f}, y.gradData(), TOL,
            "g's grad corrupted by f's second backward (pool buffer aliasing)");
    }

    /**
     * Several fused unary+sum ops: gradient vs analytic derivative, across two
     * backward passes. Guards the sin/cos/softplus→universalOperate+binaryOperate
     * conversion (C4 fix merged with §7a for the transcendental ops) and the
     * acquire-inside-closure move for the conditional ops.
     */
    @Test
    void multipleFusedOps_backwardTwice_matchAnalytic() {
        double[] xv = {0.3, 0.7, 1.1, 1.4};

        // (exp).sum : d/dx exp(x) = exp(x)
        checkFusedTwice(xv, x -> x.exp().sum(), i -> Math.exp(xv[i]));
        // (sigmoid).sum : d/dx σ = σ(1-σ)
        checkFusedTwice(xv, x -> x.sigmoid().sum(), i -> {
            double s = 1.0 / (1.0 + Math.exp(-xv[i]));
            return s * (1.0 - s);
        });
        // (tanh).sum : d/dx tanh = 1 - tanh²
        checkFusedTwice(xv, x -> x.tanh().sum(), i -> {
            double t = Math.tanh(xv[i]);
            return 1.0 - t * t;
        });
        // (sin).sum : d/dx sin = cos
        checkFusedTwice(xv, x -> x.sin().sum(), i -> Math.cos(xv[i]));
        // (cos).sum : d/dx cos = -sin
        checkFusedTwice(xv, x -> x.cos().sum(), i -> -Math.sin(xv[i]));
        // (relu).sum : d/dx relu = x>0?1:0
        checkFusedTwice(xv, x -> x.relu().sum(), i -> xv[i] > 0 ? 1.0 : 0.0);
        // (abs).sum : d/dx |x| = sign(x)
        checkFusedTwice(xv, x -> x.abs().sum(), i -> Math.signum(xv[i]));
    }

    private interface FusedBuilder {
        IDiffTensor apply(RereDiffTensor x);
    }

    private void checkFusedTwice(double[] xv, FusedBuilder build, java.util.function.IntToDoubleFunction analytic) {
        RereDiffTensor x = leaf(xv.clone());
        IDiffTensor f = build.apply(x);
        float[] expected = new float[xv.length];
        for (int i = 0; i < xv.length; i++) expected[i] = (float) analytic.applyAsDouble(i);

        f.backward(true);
        assertArrayEquals(expected, x.gradData(), 1e-6f, "first backward grad mismatch");

        x.setGradData(new float[xv.length]);
        f.backward(true);
        assertArrayEquals(expected, x.gradData(), 1e-6f, "second backward (reuse) grad mismatch");
    }
}
