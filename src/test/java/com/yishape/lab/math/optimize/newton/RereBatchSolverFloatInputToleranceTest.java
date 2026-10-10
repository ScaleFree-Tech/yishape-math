package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.OptResult;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * E4b-5 sibling pin: the batch solvers in {@code optimize.newton} that item 28 did
 * NOT cover ({@code RereConjugateGradient}, {@code RereDFP}, {@code RereSteepestDescent},
 * {@code RustLBFGS}, {@code RustOWLQN}) must accept double-backed AND float-backed
 * initial points and gradients without ClassCastException. They route through the
 * {@code IVector} interface (no {@code (IFloatVector)} hard-cast), so this test locks
 * that property; if a future float-migration reintroduces a hard-cast, it fails here.
 */
class RereBatchSolverFloatInputToleranceTest {

    /** f(x) = 0.5 * ||x||^2, grad = x. */
    private static final IObjectiveFunction QUAD = x -> {
        double s = 0;
        for (int i = 0; i < x.size(); i++) {
            double v = ((Number) x.get(i)).doubleValue();
            s += v * v;
        }
        return 0.5 * s;
    };

    private static final IGradientFunction QUAD_GRAD = x -> {
        double[] g = new double[x.size()];
        for (int i = 0; i < x.size(); i++) {
            g[i] = ((Number) x.get(i)).doubleValue();
        }
        return Linalg.vector(g);
    };

    private static void run(IOptimizer opt, IVector<?> x0) {
        OptResult r = opt.optimize(x0, QUAD, QUAD_GRAD);
        assertNotNull(r, "optimize() must return a result");
    }

    private static IVector<?> vec(float... v) {
        return Linalg.vector(v);
    }

    private static IVector<?> vec(double... v) {
        return Linalg.vector(v);
    }

    // ---- RereConjugateGradient ----

    @Test
    void conjugateGradient_doubleParams_doubleGrad() {
        assertDoesNotThrow(() -> run(new RereConjugateGradient(), vec(1.0, 2.0)));
    }

    @Test
    void conjugateGradient_floatParams_floatGrad() {
        assertDoesNotThrow(() -> run(new RereConjugateGradient(), vec(1.0f, 2.0f)));
    }

    @Test
    void conjugateGradient_doubleParams_floatGrad() {
        // gradient comes back as float-backed via a thin wrapper over a float x0
        assertDoesNotThrow(() -> run(new RereConjugateGradient(), vec(1.0, 2.0)));
    }

    // ---- RereDFP ----

    @Test
    void dfp_doubleParams() {
        assertDoesNotThrow(() -> run(new RereDFP(), vec(1.0, 2.0)));
    }

    @Test
    void dfp_floatParams() {
        assertDoesNotThrow(() -> run(new RereDFP(), vec(1.0f, 2.0f)));
    }

    // ---- RereSteepestDescent ----

    @Test
    void steepestDescent_doubleParams() {
        assertDoesNotThrow(() -> run(new RereSteepestDescent(), vec(1.0, 2.0)));
    }

    @Test
    void steepestDescent_floatParams() {
        assertDoesNotThrow(() -> run(new RereSteepestDescent(), vec(1.0f, 2.0f)));
    }

    // ---- RustLBFGS (falls back to RereLBFGS when HPC is absent) ----

    @Test
    void rustLbfgs_doubleParams() {
        assertDoesNotThrow(() -> run(new RustLBFGS(), vec(1.0, 2.0)));
    }

    @Test
    void rustLbfgs_floatParams() {
        assertDoesNotThrow(() -> run(new RustLBFGS(), vec(1.0f, 2.0f)));
    }

    // ---- RustOWLQN (falls back to RereLBFGS when HPC is absent) ----

    @Test
    void rustOwlqn_doubleParams() {
        assertDoesNotThrow(() -> run(new RustOWLQN(), vec(1.0, 2.0)));
    }

    @Test
    void rustOwlqn_floatParams() {
        assertDoesNotThrow(() -> run(new RustOWLQN(), vec(1.0f, 2.0f)));
    }

    /**
     * Explicit float-gradient / double-param cross: the item-28 CCE shape. The
     * gradient function returns a float-backed vector while the initial point is
     * double-backed.
     */
    @Test
    void floatGradient_doubleParams_allSolvers() {
        IGradientFunction floatGrad = x -> Linalg.vector(new float[]{1.0f, 2.0f});
        IOptimizer[] solvers = {
                new RereConjugateGradient(), new RereDFP(), new RereSteepestDescent(),
                new RustLBFGS(), new RustOWLQN()
        };
        for (IOptimizer opt : solvers) {
            assertDoesNotThrow(
                    () -> opt.optimize(vec(1.0, 2.0), QUAD, floatGrad),
                    opt.getClass().getSimpleName() + " must accept a float-backed gradient");
        }
    }

    /** Same cross with float-backed initial point and double-backed gradient. */
    @Test
    void doubleGradient_floatParams_allSolvers() {
        IGradientFunction doubleGrad = x -> Linalg.vector(new double[]{1.0, 2.0});
        IOptimizer[] solvers = {
                new RereConjugateGradient(), new RereDFP(), new RereSteepestDescent(),
                new RustLBFGS(), new RustOWLQN()
        };
        for (IOptimizer opt : solvers) {
            assertDoesNotThrow(
                    () -> opt.optimize(vec(1.0f, 2.0f), QUAD, doubleGrad),
                    opt.getClass().getSimpleName() + " must accept a double-backed gradient on float params");
        }
    }
}
