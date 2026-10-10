package com.yishape.lab.math.autodiff;

import java.lang.reflect.Method;
import java.util.function.Function;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression locks for register items 41 + 43.
 *
 * <p><b>Item 41:</b> {@code AD.checkGradientDetailed} used to run the analytic
 * {@code backward()} without clearing the checked leaf's gradient first. Because
 * {@code backward()} accumulates, a second call on the same leaf doubled the
 * analytical gradient (run #1 {@code [2,4,6]} → run #2 {@code [4,8,12]}) and
 * reported {@code passed=false}. The checker must zero input-leaf gradients
 * before the analytic backward so each call is self-contained.</p>
 *
 * <p><b>Item 43:</b> {@code AD.fuse} is a deprecated legacy entry point kept for
 * compatibility ({@code FusedOps} is a SIMD-interpreter chain, not a JIT single
 * kernel). New code must use {@code AD.fuseTensor}. Reflection pins the
 * {@code @Deprecated} marker; the smoke test pins unchanged runtime behavior.</p>
 */
class CheckGradientDetailedZeroingBugfixTest {

    /**
     * f32 AD graph: finite-difference noise with eps=1e-3 is ~3e-4 relative,
     * so a loose tolerance keeps the check itself stable while still failing
     * hard on the 2x accumulation bug (relErr would be 0.5).
     */
    private static final double TOL = 1e-2;

    /** Relative tolerance for comparing analytical values across two runs. */
    private static final double RUN_TO_RUN_RTOL = 1e-5;

    private static final Function<IDiffVector, IDiffVector> LOSS =
            v -> v.pow(2).sum();

    // ---------- item 41: zeroing before analytic backward ----------

    @Test
    void twoConsecutiveChecksOnSameLeafMustAgree() {
        // x = [1,2,3] → d/dx sum(x^2) = 2x = [2,4,6] (exactly representable in f32)
        IDiffVector x = AD.vector(new double[]{1.0, 2.0, 3.0});

        GradientCheckResult run1 = AD.checkGradientDetailed(LOSS, x, TOL);
        GradientCheckResult run2 = AD.checkGradientDetailed(LOSS, x, TOL);

        assertTrue(run1.passed(),
                "run #1 must pass on a fresh leaf, got: " + run1.detailedReport());
        assertTrue(run2.passed(),
                "run #2 must pass — analytic backward must not accumulate onto stale leaf grads, got: "
                        + run2.detailedReport());

        double[] a1 = run1.analyticalGrad();
        double[] a2 = run2.analyticalGrad();
        assertNotNull(a1, "run #1 analyticalGrad");
        assertNotNull(a2, "run #2 analyticalGrad");
        assertEquals(a1.length, a2.length, "analytical length must match across runs");

        // Pin the graph: analytical gradient of sum(x^2) at x=[1,2,3] is exactly [2,4,6].
        assertArrayEquals(new double[]{2.0, 4.0, 6.0}, a1, 1e-4,
                "run #1 analytical must be 2x at x=[1,2,3]");
        assertArrayEquals(new double[]{2.0, 4.0, 6.0}, a2, 1e-4,
                "run #2 analytical must equal run #1 (no accumulation)");

        // Run-to-run equality is the primary bug lock (doubling shows up here even
        // if the absolute pin above is loosened for f32 noise).
        for (int i = 0; i < a1.length; i++) {
            double tol = RUN_TO_RUN_RTOL * Math.max(Math.abs(a1[i]), 1.0);
            assertEquals(a1[i], a2[i], tol,
                    "analytical[" + i + "] must not change across consecutive checks");
        }
    }

    @Test
    void repeatedChecksStayStableOverManyCalls() {
        IDiffVector x = AD.vector(new double[]{0.5, -1.5, 2.0, 0.25});
        GradientCheckResult first = AD.checkGradientDetailed(LOSS, x, TOL);
        assertTrue(first.passed(), "first check must pass: " + first.detailedReport());

        for (int k = 0; k < 5; k++) {
            GradientCheckResult r = AD.checkGradientDetailed(LOSS, x, TOL);
            assertTrue(r.passed(), "check #" + (k + 2) + " must pass: " + r.detailedReport());
            for (int i = 0; i < first.analyticalGrad().length; i++) {
                double expected = first.analyticalGrad()[i];
                double tol = RUN_TO_RUN_RTOL * Math.max(Math.abs(expected), 1.0);
                assertEquals(expected, r.analyticalGrad()[i], tol,
                        "analytical[" + i + "] drifted on check #" + (k + 2));
            }
        }
    }

    // ---------- item 43: AD.fuse deprecation + behavior lock ----------

    @Test
    void fuseMethodIsDeprecatedAndStillFunctional() throws Exception {
        Method fuse = AD.class.getMethod("fuse", IDiffVector.class);
        assertTrue(fuse.isAnnotationPresent(Deprecated.class),
                "AD.fuse(IDiffVector) must be @Deprecated — use AD.fuseTensor instead");
    }

    @Test
    @SuppressWarnings("deprecation")
    void fuseLegacyChainStillRunsUnchanged() {
        IDiffVector x = AD.vector(new double[]{0.2, -0.5, 1.0});
        // Legacy FusedOps chain must keep working for compatibility callers.
        IDiffVector y = AD.fuse(x).exp().mul(2.0).add(1.0).tanh().compute();
        assertNotNull(y, "FusedOps.compute() must still materialize a result");
        assertEquals(3, y.getValue().size(), "fused output length must match input");

        IDiffVector loss = y.sum();
        loss.backward();
        assertNotNull(x.getGradient(), "legacy fuse chain must still propagate gradients");
    }
}
