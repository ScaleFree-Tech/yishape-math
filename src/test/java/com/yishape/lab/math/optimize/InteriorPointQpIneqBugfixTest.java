package com.yishape.lab.math.optimize;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.mcqp.McqpResult;
import com.yishape.lab.math.optimize.mcqp.RereWeightedSumQp;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bug-fix proof for tracker #35: InteriorPointQpSolver returned
 * constraint-violating points on A_ub problems (x=[2.56,2.56] for
 * x1+x2&lt;=1, violation 4.11) and froze at maxIterations.
 *
 * <p>Contract: either a feasible solution with converged=true and
 * constraintViolation &lt; 1e-6, or an honestly flagged non-convergence
 * (converged=false with the violation exposed) — never a silently
 * violating "success". Unconstrained control must keep 1-iteration
 * convergence.</p>
 *
 * <p>Also pins the pre-slack {@code processNegativeBUb} half-space inversion:
 * negative {@code b_ub} rows must keep their inequality direction.</p>
 */
public class InteriorPointQpIneqBugfixTest {

    private static final double FEAS_TOL = 1e-6;

    /**
     * Unconstrained control: min 1/2 x'x - x1 - x2 has optimum x=(1,1),
     * solved directly in 1 iteration.
     */
    @Test
    public void unconstrainedControl_convergesInOneIteration() {
        IMatrix Q = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c = Linalg.vector(new double[]{-1.0, -1.0});

        OptResult r = new InteriorPointQpSolver().solve(Q, c, null, null, null, null, null);
        assertNotNull(r);
        assertTrue(r.isConverged(), "unconstrained QP must converge");
        assertEquals(1, r.getIterations(), "unconstrained path solves in 1 iteration");
        IVector x = r.getOptimalPoint();
        assertEquals(1.0, num(x.get(0)), 1e-6);
        assertEquals(1.0, num(x.get(1)), 1e-6);
        assertEquals(-1.0, r.getOptimalValue(), 1e-6);
    }

    /**
     * Constrained QP: min 1/2(x1^2+x2^2) - x1 - x2 s.t. x1+x2 &lt;= 1, x &gt;= 0.
     * Known optimum x=(0.5,0.5), value -0.75. This is a small well-posed convex QP:
     * the solver must solve it (not return a constraint-violating point).
     */
    @Test
    public void constrainedQp_solvesConvexInequality() {
        IMatrix Q = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c = Linalg.vector(new double[]{-1.0, -1.0});
        IMatrix A_ub = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_ub = Linalg.vector(new double[]{1.0});

        OptResult r = new InteriorPointQpSolver().solve(Q, c, A_ub, b_ub, null, null, null);
        assertNotNull(r);
        IVector x = r.getOptimalPoint();
        assertNotNull(x);

        double viol = constraintViolation(A_ub, b_ub, x);
        assertTrue(Double.isFinite(r.getOptimalValue()), "objective must be finite, got " + r.getOptimalValue());
        assertTrue(viol < FEAS_TOL,
                "constrained QP must be feasible, violation=" + viol + " x=" + x);
        assertTrue(r.isConverged(), "well-posed convex QP must converge, reason=" + r.getConvergenceReason());
        assertEquals(0.5, num(x.get(0)), 1e-4);
        assertEquals(0.5, num(x.get(1)), 1e-4);
        assertEquals(-0.75, r.getOptimalValue(), 1e-4);
    }

    /**
     * Bi-objective constrained QP through RereWeightedSumQp with
     * InteriorPointQpSolver as base. The weighted solve (convex) must be
     * feasible; ideal point (per-objective convex subproblems) must be finite.
     * Nadir solves max-objective subproblems (non-convex for PSD Q); it must be
     * finite or an honest NaN from a flagged non-convergent sub-solve — never a
     * silently violating "success".
     */
    @Test
    public void biObjectiveWeightedSumQp_feasibleWithFiniteIdeal() {
        IMatrix I = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IMatrix[] Q = new IMatrix[]{I, I.copy()};
        IVector[] c = new IVector[]{
                Linalg.vector(new double[]{-1.0, 0.0}),
                Linalg.vector(new double[]{0.0, -1.0})
        };
        IMatrix A_ub = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_ub = Linalg.vector(new double[]{1.0});

        RereWeightedSumQp ws = new RereWeightedSumQp(new double[]{0.5, 0.5},
                new InteriorPointQpSolver());
        McqpResult result = ws.solve(Q, c, A_ub, b_ub, null, null, null);
        assertNotNull(result);

        IVector x = result.getSolutions().get(0);
        assertNotNull(x);
        double viol = constraintViolation(A_ub, b_ub, x);

        // Weighted objective is convex — must converge to a feasible point
        assertTrue(viol < 1e-5,
                "bi-objective solution must satisfy x1+x2<=1, violation=" + viol + " x=" + x);
        assertTrue(result.isConverged(),
                "weighted convex QP must converge, reason=" + result.getConvergenceReason());

        double[] ideal = result.getIdealPoint();
        assertNotNull(ideal);
        for (double v : ideal) {
            assertTrue(Double.isFinite(v), "ideal point must be finite, got "
                    + java.util.Arrays.toString(ideal));
        }

        double[] nadir = result.getNadirPoint();
        assertNotNull(nadir);
        for (double v : nadir) {
            // Nadir subproblems maximize convex quadratics (non-convex QP). Finite
            // when the solver finds a KKT point; NaN only via honest non-convergence.
            assertTrue(Double.isFinite(v) || Double.isNaN(v),
                    "nadir entries must be finite or honest NaN, got " + java.util.Arrays.toString(nadir));
        }
    }

    /**
     * Negative-b_ub inequality must NOT be sign-flipped pre-slack.
     *
     * <p>min 1/2 x^2 - 20x s.t. -x &lt;= -5 (i.e. x &gt;= 5) and x &lt;= 10.
     * True optimum x=10 (unconstrained minimizer x=20 is clipped by x&lt;=10),
     * objective 1/2*100 - 200 = -150.</p>
     *
     * <p>Regression for the pre-slack {@code processNegativeBUb} flip: multiplying
     * {@code a'x <= b} by -1 while keeping {@code <=} yields {@code a'x >= b} —
     * the opposite half-space. That made the solver return x=5 (obj=-87.5) for
     * the flipped system while the original constraints still checked out, i.e.
     * a silently suboptimal "success".</p>
     */
    @Test
    public void negativeBubInequality_directionPreserved() {
        IMatrix Q = Linalg.matrix(new double[][]{{1.0}});
        IVector c = Linalg.vector(new double[]{-20.0});
        IMatrix A_ub = Linalg.matrix(new double[][]{{-1.0}, {1.0}});
        IVector b_ub = Linalg.vector(new double[]{-5.0, 10.0});

        OptResult r = new InteriorPointQpSolver().solve(Q, c, A_ub, b_ub, null, null, null);
        assertNotNull(r);
        IVector x = r.getOptimalPoint();
        assertNotNull(x);

        assertEquals(10.0, num(x.get(0)), 1e-6,
                "x must sit at the upper bound 10 (region is [5,10]), got " + x);
        assertEquals(-150.0, r.getOptimalValue(), 1e-6,
                "objective 1/2 x^2 - 20x at x=10 must be -150, got " + r.getOptimalValue());
        assertTrue(r.isConverged(),
                "well-posed box-constrained QP must converge, reason=" + r.getConvergenceReason());
    }

    private static double constraintViolation(IMatrix A_ub, IVector b_ub, IVector x) {
        double max = 0.0;
        for (int i = 0; i < A_ub.rows(); i++) {
            double row = 0.0;
            for (int j = 0; j < x.length(); j++) {
                row += num(A_ub.get(i, j)) * num(x.get(j));
            }
            max = Math.max(max, row - num(b_ub.get(i)));
        }
        for (int j = 0; j < x.length(); j++) {
            max = Math.max(max, -num(x.get(j)));
        }
        return max;
    }

    private static double num(Object v) {
        return ((Number) v).doubleValue();
    }
}
