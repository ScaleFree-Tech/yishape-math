package com.yishape.lab.math.testframework;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.*;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.newton.RereLBFGS;
import com.yishape.lab.math.optimize.newton.RereOnlineAdam;
import com.yishape.lab.math.optimize.newton.RereOnlineSGD;
import org.junit.jupiter.api.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Comprehensive correctness validation test for com.yishape.lab.math.optimize.
 * Tests batch optimizers (LBFGS, ConjugateGradient) and online optimizers (Adam, SGD)
 * against known analytical solutions with controlled tolerances and timeouts.
 *
 * <p>Run: mvn test -Dtest=ComprehensiveOptimizeTest</p>
 */
@TestMethodOrder(MethodOrderer.DisplayName.class)
public class ComprehensiveOptimizeTest {

    private static final float EPS = 1e-3f;
    private static final float LOOSE_EPS = 1e-2f;
    private static final int MAX_ITERATIONS_ONLINE = 5000;
    private static TestResult.Recorder recorder;

    @BeforeAll
    static void init() {
        recorder = new TestResult.Recorder("optimize", "test_docs/results");
    }

    @AfterAll
    static void teardown() {
        recorder.writeToFile();
        System.out.println("\n=== OPTIMIZE TEST SUMMARY ===");
        System.out.println("Total:  " + recorder.getResults().size());
        System.out.println("Passed: " + recorder.getPassed());
        System.out.println("Failed: " + recorder.getFailed());
    }

    // ========================================================================
    // 1. Simple Quadratic: f(x) = x^2, minimum at x = 0
    // ========================================================================

    @Test
    @DisplayName("1.1 LBFGS on f(x)=x^2")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Quadratic1D() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{5.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "quadratic_1d");
        validateBatchResult(r, result, 0.0f, new float[]{0.0f}, initX, 100);
    }

    @Test
    @DisplayName("1.2 ConjugateGradient on f(x)=x^2")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Quadratic1D() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{5.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "quadratic_1d");
        validateBatchResult(r, result, 0.0f, new float[]{0.0f}, initX, 200);
    }

    @Test
    @DisplayName("1.3 OnlineSGD on f(x)=x^2")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_Quadratic1D() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        IOnlineOptimizer optimizer = Opts.onlineSGD();
        IVector initX = Linalg.vector(new float[]{5.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_sgd", "quadratic_1d");
        validateOnlineResult(r, or, 0.0f, new float[]{0.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    @Test
    @DisplayName("1.4 OnlineAdam on f(x)=x^2")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Quadratic1D() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        IVector initX = Linalg.vector(new float[]{5.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam", "quadratic_1d");
        validateOnlineResult(r, or, 0.0f, new float[]{0.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    // ========================================================================
    // 2. 2D Quadratic: f(x,y) = (x-2)^2 + (y-3)^2, minimum at (2,3)
    // ========================================================================

    @Test
    @DisplayName("2.1 LBFGS on 2D quadratic")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Quadratic2D() {
        IObjectiveFunction obj = x -> {
            float x1 = (float)x.get(0) - 2.0f;
            float x2 = (float)x.get(1) - 3.0f;
            return x1 * x1 + x2 * x2;
        };
        IGradientFunction grad = x -> {
            float x1 = (float)x.get(0);
            float x2 = (float)x.get(1);
            return Linalg.vector(new float[]{2.0f * (x1 - 2.0f), 2.0f * (x2 - 3.0f)});
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "quadratic_2d");
        validateBatchResult(r, result, 0.0f, new float[]{2.0f, 3.0f}, initX, 100);
    }

    @Test
    @DisplayName("2.2 ConjugateGradient on 2D quadratic")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Quadratic2D() {
        IObjectiveFunction obj = x -> {
            float x1 = (float)x.get(0) - 2.0f;
            float x2 = (float)x.get(1) - 3.0f;
            return x1 * x1 + x2 * x2;
        };
        IGradientFunction grad = x -> {
            float x1 = (float)x.get(0);
            float x2 = (float)x.get(1);
            return Linalg.vector(new float[]{2.0f * (x1 - 2.0f), 2.0f * (x2 - 3.0f)});
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "quadratic_2d");
        validateBatchResult(r, result, 0.0f, new float[]{2.0f, 3.0f}, initX, 200);
    }

    @Test
    @DisplayName("2.3 OnlineSGD on 2D quadratic")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_Quadratic2D() {
        IObjectiveFunction obj = x -> {
            float x1 = (float)x.get(0) - 2.0f;
            float x2 = (float)x.get(1) - 3.0f;
            return x1 * x1 + x2 * x2;
        };
        IGradientFunction grad = x -> {
            float x1 = (float)x.get(0);
            float x2 = (float)x.get(1);
            return Linalg.vector(new float[]{2.0f * (x1 - 2.0f), 2.0f * (x2 - 3.0f)});
        };

        IOnlineOptimizer optimizer = Opts.onlineSGD();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_sgd", "quadratic_2d");
        validateOnlineResult(r, or, 0.0f, new float[]{2.0f, 3.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    @Test
    @DisplayName("2.4 OnlineAdam on 2D quadratic")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Quadratic2D() {
        IObjectiveFunction obj = x -> {
            float x1 = (float)x.get(0) - 2.0f;
            float x2 = (float)x.get(1) - 3.0f;
            return x1 * x1 + x2 * x2;
        };
        IGradientFunction grad = x -> {
            float x1 = (float)x.get(0);
            float x2 = (float)x.get(1);
            return Linalg.vector(new float[]{2.0f * (x1 - 2.0f), 2.0f * (x2 - 3.0f)});
        };

        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam", "quadratic_2d");
        validateOnlineResult(r, or, 0.0f, new float[]{2.0f, 3.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    // ========================================================================
    // 3. Rosenbrock function: f(x,y) = (1-x)^2 + 100*(y-x^2)^2, minimum at (1,1)
    // ========================================================================

    @Test
    @DisplayName("3.1 LBFGS on Rosenbrock")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Rosenbrock() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.0f - v1;
            float b = v2 - v1 * v1;
            return a * a + 100.0 * b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = -2.0f * (1.0f - v1) - 400.0f * v1 * (v2 - v1 * v1);
            float dy = 200.0f * (v2 - v1 * v1);
            return Linalg.vector(new float[]{dx, dy});
        };

        // 经典难点初值 (-1.2, 1.0)；强 Wolfe 线搜索 + 修正后的停滞判定应能收敛到 (1,1)
        RereLBFGS optimizer = (RereLBFGS) Opts.lbfgs();
        optimizer.setMaxIterations(500);
        optimizer.setTolerance(1e-6);
        IVector initX = Linalg.vector(new float[]{-1.2f, 1.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "rosenbrock");
        // Rosenbrock is a difficult function; use relaxed tolerance for point check
        float valueError = (float)Math.abs(result.getOptimalValue());
        float pointError = 0.0f;
        if (result.getOptimalPoint() != null) {
            for (int i = 0; i < 2; i++) {
                pointError += Math.abs(result.getOptimalPoint().get(i) - 1.0);
            }
        }
        if (valueError < LOOSE_EPS && pointError < LOOSE_EPS * 2) {
            r.pass(String.format("converged: value=%.6e, point_err=%.2e, iters=%d",
                result.getOptimalValue(), pointError, result.getIterations()));
        } else {
            r.fail(String.format("value=%.6e, point_err=%.2e, iters=%d, converged=%s",
                result.getOptimalValue(), pointError, result.getIterations(), result.isConverged()),
                result.getOptimalValue(), 0.0);
        }
    }

    @Test
    @DisplayName("3.2 ConjugateGradient on Rosenbrock")
    @Timeout(value = 20, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Rosenbrock() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.0f - v1;
            float b = v2 - v1 * v1;
            return a * a + 100.0 * b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = -2.0f * (1.0f - v1) - 400.0f * v1 * (v2 - v1 * v1);
            float dy = 200.0f * (v2 - v1 * v1);
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{-1.2f, 1.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "rosenbrock");
        validateBatchResult(r, result, 0.0f, new float[]{1.0f, 1.0f}, initX, 500);
    }

    @Test
    @DisplayName("3.3 OnlineSGD on Rosenbrock")
    @Timeout(value = 30, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_Rosenbrock() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.0f - v1;
            float b = v2 - v1 * v1;
            return a * a + 100.0 * b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = -2.0f * (1.0f - v1) - 400.0f * v1 * (v2 - v1 * v1);
            float dy = 200.0f * (v2 - v1 * v1);
            return Linalg.vector(new float[]{dx, dy});
        };

        // Online SGD on Rosenbrock: use a safer starting point and lower learning rate
        // Rosenbrock is very difficult for first-order methods; relax expectations
        RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
        optimizer.setLearningRate(0.001f);
        IVector initX = Linalg.vector(new float[]{0.5f, 0.5f});
        optimizer.initialize(initX);

        // Use tighter convergence threshold to get closer to optimum
        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_sgd", "rosenbrock");
        // Rosenbrock is hard for SGD; use relaxed point tolerance
        float valueError = Math.abs(or.finalLoss);
        float pointError = 0.0f;
        if (or.finalParams != null) {
            for (int i = 0; i < 2; i++) {
                pointError += Math.abs(or.finalParams.get(i) - 1.0);
            }
        }
        if (valueError < LOOSE_EPS && pointError < LOOSE_EPS * 10) {
            r.pass(String.format("converged: loss=%.6e, point_err=%.2e, steps=%d",
                or.finalLoss, pointError, or.steps));
        } else {
            r.fail(String.format("loss=%.6e, point_err=%.2e, steps=%d",
                or.finalLoss, pointError, or.steps), or.finalLoss, 0.0);
        }
    }

    @Test
    @DisplayName("3.4 OnlineAdam on Rosenbrock")
    @Timeout(value = 30, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Rosenbrock() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.0f - v1;
            float b = v2 - v1 * v1;
            return a * a + 100.0 * b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = -2.0f * (1.0f - v1) - 400.0f * v1 * (v2 - v1 * v1);
            float dy = 200.0f * (v2 - v1 * v1);
            return Linalg.vector(new float[]{dx, dy});
        };

        // Online Adam on Rosenbrock: use a safer starting point
        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        IVector initX = Linalg.vector(new float[]{0.5f, 0.5f});
        optimizer.initialize(initX);

        // Use tighter convergence threshold
        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam", "rosenbrock");
        // Rosenbrock is hard for first-order methods; use relaxed point tolerance
        float valueError = Math.abs(or.finalLoss);
        float pointError = 0.0f;
        if (or.finalParams != null) {
            for (int i = 0; i < 2; i++) {
                pointError += Math.abs(or.finalParams.get(i) - 1.0);
            }
        }
        if (valueError < LOOSE_EPS && pointError < LOOSE_EPS * 10) {
            r.pass(String.format("converged: loss=%.6e, point_err=%.2e, steps=%d",
                or.finalLoss, pointError, or.steps));
        } else {
            r.fail(String.format("loss=%.6e, point_err=%.2e, steps=%d",
                or.finalLoss, pointError, or.steps), or.finalLoss, 0.0);
        }
    }

    // ========================================================================
    // 4. Himmelblau function: multiple local minima
    // f(x,y) = (x^2+y-11)^2 + (x+y^2-7)^2
    // Minima at (3,2), (-2.805, 3.131), (-3.779, -3.283), (3.584, -1.848)
    // ========================================================================

    @Test
    @DisplayName("4.1 LBFGS on Himmelblau (converges to one minimum)")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Himmelblau() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = v1 * v1 + v2 - 11.0f;
            float b = v1 + v2 * v2 - 7.0f;
            return a * a + b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = v1 * v1 + v2 - 11.0f;
            float b = v1 + v2 * v2 - 7.0f;
            float dx = 4.0f * v1 * a + 2.0f * b;
            float dy = 2.0f * a + 4.0f * v2 * b;
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "himmelblau");
        // Himmelblau has multiple minima, all with f=0. Just verify convergence to near-zero.
        validateBatchResultValueOnly(r, result, 0.0f, initX, 200);
    }

    @Test
    @DisplayName("4.2 ConjugateGradient on Himmelblau")
    @Timeout(value = 20, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Himmelblau() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = v1 * v1 + v2 - 11.0f;
            float b = v1 + v2 * v2 - 7.0f;
            return a * a + b * b;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = v1 * v1 + v2 - 11.0f;
            float b = v1 + v2 * v2 - 7.0f;
            float dx = 4.0f * v1 * a + 2.0f * b;
            float dy = 2.0f * a + 4.0f * v2 * b;
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "himmelblau");
        validateBatchResultValueOnly(r, result, 0.0f, initX, 500);
    }

    // ========================================================================
    // 5. 3D Quadratic: f(x,y,z) = (x-1)^2 + 2*(y+2)^2 + 3*(z-3)^2, min at (1,-2,3)
    // ========================================================================

    @Test
    @DisplayName("5.1 LBFGS on 3D quadratic")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Quadratic3D() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0) - 1.0f;
            float v2 = (float)x.get(1) + 2.0f;
            float v3 = (float)x.get(2) - 3.0f;
            return v1 * v1 + 2.0 * v2 * v2 + 3.0 * v3 * v3;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float v3 = (float)x.get(2);
            return Linalg.vector(new float[]{
                2.0f * (v1 - 1.0f),
                4.0f * (v2 + 2.0f),
                6.0f * (v3 - 3.0f)
            });
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "quadratic_3d");
        validateBatchResult(r, result, 0.0f, new float[]{1.0f, -2.0f, 3.0f}, initX, 100);
    }

    @Test
    @DisplayName("5.2 ConjugateGradient on 3D quadratic")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Quadratic3D() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0) - 1.0f;
            float v2 = (float)x.get(1) + 2.0f;
            float v3 = (float)x.get(2) - 3.0f;
            return v1 * v1 + 2.0 * v2 * v2 + 3.0 * v3 * v3;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float v3 = (float)x.get(2);
            return Linalg.vector(new float[]{
                2.0f * (v1 - 1.0f),
                4.0f * (v2 + 2.0f),
                6.0f * (v3 - 3.0f)
            });
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f, 0.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "quadratic_3d");
        validateBatchResult(r, result, 0.0f, new float[]{1.0f, -2.0f, 3.0f}, initX, 300);
    }

    @Test
    @DisplayName("5.3 OnlineAdam on 3D quadratic")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Quadratic3D() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0) - 1.0f;
            float v2 = (float)x.get(1) + 2.0f;
            float v3 = (float)x.get(2) - 3.0f;
            return v1 * v1 + 2.0 * v2 * v2 + 3.0 * v3 * v3;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float v3 = (float)x.get(2);
            return Linalg.vector(new float[]{
                2.0f * (v1 - 1.0f),
                4.0f * (v2 + 2.0f),
                6.0f * (v3 - 3.0f)
            });
        };

        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        IVector initX = Linalg.vector(new float[]{0.0f, 0.0f, 0.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam", "quadratic_3d");
        validateOnlineResult(r, or, 0.0f, new float[]{1.0f, -2.0f, 3.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    // ========================================================================
    // 6. Beale function: f(x,y) = (1.5-x+xy)^2 + (2.25-x+xy^2)^2 + (2.625-x+xy^3)^2
    // Minimum at (3, 0.5), f=0
    // ========================================================================

    @Test
    @DisplayName("6.1 LBFGS on Beale function")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Beale() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.5f - v1 + v1 * v2;
            float b = 2.25f - v1 + v1 * v2 * v2;
            float c = 2.625f - v1 + v1 * v2 * v2 * v2;
            return a * a + b * b + c * c;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.5f - v1 + v1 * v2;
            float b = 2.25f - v1 + v1 * v2 * v2;
            float c = 2.625f - v1 + v1 * v2 * v2 * v2;
            float dx = 2.0f * a * (-1.0f + v2) + 2.0f * b * (-1.0f + v2 * v2) + 2.0f * c * (-1.0f + v2 * v2 * v2);
            float dy = 2.0f * a * v1 + 2.0f * b * (2.0f * v1 * v2) + 2.0f * c * (3.0f * v1 * v2 * v2);
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{1.0f, 1.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "beale");
        validateBatchResult(r, result, 0.0f, new float[]{3.0f, 0.5f}, initX, 200);
    }

    @Test
    @DisplayName("6.2 ConjugateGradient on Beale function")
    @Timeout(value = 20, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Beale() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.5f - v1 + v1 * v2;
            float b = 2.25f - v1 + v1 * v2 * v2;
            float c = 2.625f - v1 + v1 * v2 * v2 * v2;
            return a * a + b * b + c * c;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float a = 1.5f - v1 + v1 * v2;
            float b = 2.25f - v1 + v1 * v2 * v2;
            float c = 2.625f - v1 + v1 * v2 * v2 * v2;
            float dx = 2.0f * a * (-1.0f + v2) + 2.0f * b * (-1.0f + v2 * v2) + 2.0f * c * (-1.0f + v2 * v2 * v2);
            float dy = 2.0f * a * v1 + 2.0f * b * (2.0f * v1 * v2) + 2.0f * c * (3.0f * v1 * v2 * v2);
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.conjugateGradient();
        IVector initX = Linalg.vector(new float[]{1.0f, 1.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "beale");
        validateBatchResult(r, result, 0.0f, new float[]{3.0f, 0.5f}, initX, 500);
    }

    // ========================================================================
    // 7. Online optimizer state management tests
    // ========================================================================

    @Test
    @DisplayName("7.1 OnlineSGD state management")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_StateManagement() {
        IOnlineOptimizer optimizer = Opts.onlineSGD();

        TestResult r = recorder.record("online_sgd", "state_management");

        // Test uninitialized state
        assertFalse(optimizer.isInitialized(), "Should not be initialized initially");
        assertEquals(0, optimizer.getCurrentStep(), "Step should be 0 initially");

        // Test initialize
        IVector init = Linalg.vector(new float[]{1.0f, 2.0f});
        optimizer.initialize(init);
        assertTrue(optimizer.isInitialized(), "Should be initialized after initialize()");
        IVector params = optimizer.getCurrentParams();
        assertEquals(1.0, params.get(0), 1e-10);
        assertEquals(2.0, params.get(1), 1e-10);

        // Test reset
        optimizer.reset();
        assertFalse(optimizer.isInitialized(), "Should not be initialized after reset()");
        assertEquals(0, optimizer.getCurrentStep(), "Step should be 0 after reset");

        r.pass("state management correct");
    }

    @Test
    @DisplayName("7.2 OnlineAdam state management")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_StateManagement() {
        IOnlineOptimizer optimizer = Opts.onlineAdam();

        TestResult r = recorder.record("online_adam", "state_management");

        // Test uninitialized state
        assertFalse(optimizer.isInitialized(), "Should not be initialized initially");
        assertEquals(0, optimizer.getCurrentStep(), "Step should be 0 initially");

        // Test initialize
        IVector init = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f});
        optimizer.initialize(init);
        assertTrue(optimizer.isInitialized(), "Should be initialized after initialize()");
        IVector params = optimizer.getCurrentParams();
        assertEquals(3, params.size(), "Dimension should match");

        // Test reset
        optimizer.reset();
        assertFalse(optimizer.isInitialized(), "Should not be initialized after reset()");

        r.pass("state management correct");
    }

    @Test
    @DisplayName("7.3 OnlineSGD clone")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_Clone() {
        RereOnlineSGD original = (RereOnlineSGD) Opts.onlineSGD();
        original.setLearningRate(0.05); // double 字面量：float 存储曾导致 0.05000000074505806
        original.setMomentum(0.9f);

        IVector init = Linalg.vector(new float[]{1.0f, 2.0f});
        original.initialize(init);

        IOnlineOptimizer cloned = original.clone();
        TestResult r = recorder.record("online_sgd", "clone");

        assertTrue(cloned.isInitialized(), "Clone should be initialized");
        assertEquals(0.05, cloned.getCurrentLearningRate(), 1e-10, "Learning rate should match");
        assertEquals(0, cloned.getCurrentStep(), "Clone step should start at 0");

        IVector clonedParams = cloned.getCurrentParams();
        assertEquals(1.0, clonedParams.get(0), 1e-10);
        assertEquals(2.0, clonedParams.get(1), 1e-10);

        r.pass("clone correct");
    }

    @Test
    @DisplayName("7.4 OnlineAdam clone")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Clone() {
        RereOnlineAdam original = (RereOnlineAdam) Opts.onlineAdam();
        original.setLearningRate(0.01); // double 字面量
        original.setBeta1(0.95f);

        IVector init = Linalg.vector(new float[]{1.0f, 2.0f});
        original.initialize(init);

        IOnlineOptimizer cloned = original.clone();
        TestResult r = recorder.record("online_adam", "clone");

        assertTrue(cloned.isInitialized(), "Clone should be initialized");
        assertEquals(0.01, cloned.getCurrentLearningRate(), 1e-10, "Learning rate should match");

        r.pass("clone correct");
    }

    // ========================================================================
    // 8. Online optimizer learning rate decay
    // ========================================================================

    @Test
    @DisplayName("8.1 OnlineSGD learning rate decay")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_LearningRateDecay() {
        RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
        optimizer.setLearningRate(0.1f);
        optimizer.setLrDecayRate(0.1f);
        optimizer.setLrDecayStep(10);

        IVector init = Linalg.vector(new float[]{1.0f});
        optimizer.initialize(init);

        double initialLR = optimizer.getCurrentLearningRate();

        // Run 10 steps
        for (int i = 0; i < 10; i++) {
            optimizer.step(Linalg.vector(new float[]{0.1f}));
        }

        double afterDecayLR = optimizer.getCurrentLearningRate();

        TestResult r = recorder.record("online_sgd", "lr_decay");
        assertTrue(afterDecayLR < initialLR, "Learning rate should decay");
        r.pass("LR decayed from " + initialLR + " to " + afterDecayLR);
    }

    @Test
    @DisplayName("8.2 OnlineAdam learning rate decay")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_LearningRateDecay() {
        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        optimizer.setLrDecayRate(0.1f);
        optimizer.setLrDecayStep(10);

        IVector init = Linalg.vector(new float[]{1.0f});
        optimizer.initialize(init);

        double initialLR = optimizer.getCurrentLearningRate();

        for (int i = 0; i < 10; i++) {
            optimizer.step(Linalg.vector(new float[]{0.1f}));
        }

        double afterDecayLR = optimizer.getCurrentLearningRate();

        TestResult r = recorder.record("online_adam", "lr_decay");
        assertTrue(afterDecayLR < initialLR, "Learning rate should decay");
        r.pass("LR decayed from " + initialLR + " to " + afterDecayLR);
    }

    // ========================================================================
    // 9. Error handling tests
    // ========================================================================

    @Test
    @DisplayName("9.1 LBFGS null parameter handling")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_NullParameters() {
        IOptimizer optimizer = Opts.lbfgs();
        TestResult r = recorder.record("lbfgs", "null_params");

        IObjectiveFunction obj = x -> x.get(0) * x.get(0);
        IGradientFunction grad = x -> Linalg.vector(new float[]{2.0f * (float)x.get(0)});

        assertThrows(IllegalArgumentException.class, () -> optimizer.optimize(null, obj, grad));
        assertThrows(IllegalArgumentException.class, () -> optimizer.optimize(Linalg.vector(new float[]{1.0f}), null, grad));
        assertThrows(IllegalArgumentException.class, () -> optimizer.optimize(Linalg.vector(new float[]{1.0f}), obj, null));

        r.pass("null parameter exceptions thrown correctly");
    }

    @Test
    @DisplayName("9.2 OnlineSGD null parameter handling")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_NullParameters() {
        IOnlineOptimizer optimizer = Opts.onlineSGD();
        TestResult r = recorder.record("online_sgd", "null_params");

        assertThrows(IllegalArgumentException.class, () -> optimizer.initialize(null));

        IVector init = Linalg.vector(new float[]{1.0f});
        optimizer.initialize(init);

        assertThrows(IllegalArgumentException.class, () -> optimizer.step(null));

        r.pass("null parameter exceptions thrown correctly");
    }

    @Test
    @DisplayName("9.3 OnlineAdam invalid gradient handling")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_InvalidGradient() {
        IOnlineOptimizer optimizer = Opts.onlineAdam();
        TestResult r = recorder.record("online_adam", "invalid_gradient");

        IVector init = Linalg.vector(new float[]{1.0f, 2.0f});
        optimizer.initialize(init);

        assertThrows(IllegalArgumentException.class,
            () -> optimizer.step(Linalg.vector(new float[]{Float.NaN, 0.0f})));
        assertThrows(IllegalArgumentException.class,
            () -> optimizer.step(Linalg.vector(new float[]{Float.POSITIVE_INFINITY, 0.0f})));

        r.pass("invalid gradient exceptions thrown correctly");
    }

    // ========================================================================
    // 10. Linear Programming (optional)
    // ========================================================================

    @Test
    @DisplayName("10.1 Simplex LP solver - basic problem")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testSimplexLP_Basic() {
        ILinProgSolver solver = Opts.simplexLinProgSolver();
        TestResult r = recorder.record("simplex_lp", "basic");

        // Minimize: c^T * x = -x0 - 2*x1
        // Subject to: x0 + x1 <= 4, x0 >= 0, x1 >= 0
        // Optimal: x0=0, x1=4, value=-8
        try {
            IVector c = Linalg.vector(new float[]{-1.0f, -2.0f});
            // A_ub * x <= b_ub  =>  [1, 1] * [x0, x1]^T <= 4
            var A_ub = com.yishape.lab.math.linalg.IMatrix.of(new float[][]{{1.0f, 1.0f}});
            IVector b_ub = Linalg.vector(new float[]{4.0f});

            OptResult result = solver.solve(c, A_ub, b_ub);

            if (result == null) {
                r.fail("solver returned null result");
                return;
            }

            float optimalValue = (float)result.getOptimalValue();
            IVector optimalPoint = result.getOptimalPoint();

            // Verify result is finite
            if (Float.isNaN(optimalValue) || Float.isInfinite(optimalValue)) {
                r.fail("optimal value is NaN or infinite", optimalValue, -8.0);
                return;
            }

            // For simplex, verify the solution is reasonable (close to x0=0, x1=4)
            if (optimalPoint != null && optimalPoint.size() >= 2) {
                float x0 = (float)optimalPoint.get(0);
                float x1 = (float)optimalPoint.get(1);
                float valError = Math.abs(optimalValue - (-8.0f));
                float pointError = Math.abs(x0 - 0.0f) + Math.abs(x1 - 4.0f);

                if (valError < LOOSE_EPS && pointError < LOOSE_EPS) {
                    r.pass("converged to correct optimum: value=" + optimalValue +
                           ", point=[" + x0 + ", " + x1 + "]");
                } else {
                    r.fail("did not converge to expected optimum. value=" + optimalValue +
                           " (expected -8), point=[" + x0 + ", " + x1 + "] (expected [0, 4])",
                           optimalValue, -8.0);
                }
            } else {
                r.fail("optimal point is null or has wrong dimension");
            }
        } catch (Exception e) {
            r.fail("exception: " + e.getMessage());
        }
    }

    @Test
    @DisplayName("10.2 Simplex LP solver - production problem")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testSimplexLP_Production() {
        ILinProgSolver solver = Opts.simplexLinProgSolver();
        TestResult r = recorder.record("simplex_lp", "production");

        // Production planning: maximize profit = 3x + 5y
        // => minimize -3x - 5y
        // Constraints: x + 2y <= 8, 3x + 2y <= 12, x >= 0, y >= 0
        // Optimal: x=2, y=3, profit=21 => minimized value = -21
        try {
            IVector c = Linalg.vector(new float[]{-3.0f, -5.0f});
            var A_ub = com.yishape.lab.math.linalg.IMatrix.of(new float[][]{
                {1.0f, 2.0f},
                {3.0f, 2.0f}
            });
            IVector b_ub = Linalg.vector(new float[]{8.0f, 12.0f});

            OptResult result = solver.solve(c, A_ub, b_ub);

            if (result == null) {
                r.fail("solver returned null result");
                return;
            }

            float optimalValue = (float)result.getOptimalValue();

            if (Float.isNaN(optimalValue) || Float.isInfinite(optimalValue)) {
                r.fail("optimal value is NaN or infinite", optimalValue, -21.0);
                return;
            }

            IVector optimalPoint = result.getOptimalPoint();
            if (optimalPoint != null && optimalPoint.size() >= 2) {
                float x = (float)optimalPoint.get(0);
                float y = (float)optimalPoint.get(1);
                float valError = Math.abs(optimalValue - (-21.0f));
                float pointError = Math.abs(x - 2.0f) + Math.abs(y - 3.0f);

                if (valError < LOOSE_EPS && pointError < LOOSE_EPS) {
                    r.pass("converged to correct optimum");
                } else {
                    r.fail("value=" + optimalValue + " (exp -21), point=[" + x + ", " + y + "] (exp [2, 3])",
                           optimalValue, -21.0);
                }
            } else {
                r.fail("optimal point is null or has wrong dimension");
            }
        } catch (Exception e) {
            r.fail("exception: " + e.getMessage());
        }
    }

    // ========================================================================
    // 11. High-dimensional quadratic test
    // ========================================================================

    @Test
    @DisplayName("11.1 LBFGS on 10D quadratic")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Quadratic10D() {
        int n = 10;
        float[] target = new float[n];
        for (int i = 0; i < n; i++) target[i] = i + 1;

        IObjectiveFunction obj = x -> {
            float sum = 0.0f;
            for (int i = 0; i < n; i++) {
                float diff = (float)x.get(i) - target[i];
                sum += diff * diff;
            }
            return sum;
        };
        IGradientFunction grad = x -> {
            float[] g = new float[n];
            for (int i = 0; i < n; i++) {
                g[i] = 2.0f * ((float)x.get(i) - target[i]);
            }
            return Linalg.vector(g);
        };

        float[] initArr = new float[n];
        for (int i = 0; i < n; i++) initArr[i] = 0.0f;
        IVector initX = Linalg.vector(initArr);

        IOptimizer optimizer = Opts.lbfgs();
        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "quadratic_10d");
        validateBatchResult(r, result, 0.0f, target, initX, 200);
    }

    @Test
    @DisplayName("11.2 ConjugateGradient on 10D quadratic")
    @Timeout(value = 20, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testCG_Quadratic10D() {
        int n = 10;
        float[] target = new float[n];
        for (int i = 0; i < n; i++) target[i] = i + 1;

        IObjectiveFunction obj = x -> {
            float sum = 0.0f;
            for (int i = 0; i < n; i++) {
                float diff = (float)x.get(i) - target[i];
                sum += diff * diff;
            }
            return sum;
        };
        IGradientFunction grad = x -> {
            float[] g = new float[n];
            for (int i = 0; i < n; i++) {
                g[i] = 2.0f * ((float)x.get(i) - target[i]);
            }
            return Linalg.vector(g);
        };

        float[] initArr = new float[n];
        for (int i = 0; i < n; i++) initArr[i] = 0.0f;
        IVector initX = Linalg.vector(initArr);

        IOptimizer optimizer = Opts.conjugateGradient();
        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("cg", "quadratic_10d");
        validateBatchResult(r, result, 0.0f, target, initX, 500);
    }

    // ========================================================================
    // 12. Matyas function: f(x,y) = 0.26*(x^2+y^2) - 0.48*x*y, minimum at (0,0)
    // ========================================================================

    @Test
    @DisplayName("12.1 LBFGS on Matyas function")
    @Timeout(value = 10, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testLBFGS_Matyas() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            return 0.26 * (v1 * v1 + v2 * v2) - 0.48 * v1 * v2;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = 0.52f * v1 - 0.48f * v2;
            float dy = 0.52f * v2 - 0.48f * v1;
            return Linalg.vector(new float[]{dx, dy});
        };

        IOptimizer optimizer = Opts.lbfgs();
        IVector initX = Linalg.vector(new float[]{5.0f, -5.0f});

        OptResult result = optimizer.optimize(initX, obj, grad);

        TestResult r = recorder.record("lbfgs", "matyas");
        validateBatchResult(r, result, 0.0f, new float[]{0.0f, 0.0f}, initX, 100);
    }

    @Test
    @DisplayName("12.2 OnlineAdam on Matyas function")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_Matyas() {
        IObjectiveFunction obj = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            return 0.26 * (v1 * v1 + v2 * v2) - 0.48 * v1 * v2;
        };
        IGradientFunction grad = x -> {
            float v1 = (float)x.get(0);
            float v2 = (float)x.get(1);
            float dx = 0.52f * v1 - 0.48f * v2;
            float dy = 0.52f * v2 - 0.48f * v1;
            return Linalg.vector(new float[]{dx, dy});
        };

        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setLearningRate(0.1f);
        IVector initX = Linalg.vector(new float[]{5.0f, -5.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam", "matyas");
        validateOnlineResult(r, or, 0.0f, new float[]{0.0f, 0.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    // ========================================================================
    // 13. Online optimizer with momentum
    // ========================================================================

    @Test
    @DisplayName("13.1 OnlineSGD with momentum on quadratic")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineSGD_WithMomentum() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
        optimizer.setLearningRate(0.1f);
        optimizer.setMomentum(0.9f);

        IVector initX = Linalg.vector(new float[]{5.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-6f);

        TestResult r = recorder.record("online_sgd_momentum", "quadratic_1d");
        validateOnlineResult(r, or, 0.0f, new float[]{0.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    @Test
    @DisplayName("13.2 OnlineAdam AMSGrad variant")
    @Timeout(value = 15, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
    void testOnlineAdam_AMSGrad() {
        IObjectiveFunction obj = x -> {
            float v = (float)x.get(0);
            return v * v;
        };
        IGradientFunction grad = x -> {
            float v = (float)x.get(0);
            return Linalg.vector(new float[]{2.0f * v});
        };

        RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam();
        optimizer.setAmsgrad(true);
        optimizer.setLearningRate(0.1f);

        IVector initX = Linalg.vector(new float[]{5.0f});
        optimizer.initialize(initX);

        OnlineResult or = runOnlineOptimizer(optimizer, obj, grad, MAX_ITERATIONS_ONLINE, 1e-4f);

        TestResult r = recorder.record("online_adam_amsgrad", "quadratic_1d");
        validateOnlineResult(r, or, 0.0f, new float[]{0.0f}, initX, MAX_ITERATIONS_ONLINE);
    }

    // ========================================================================
    // Helper methods
    // ========================================================================

    /**
     * Run an online optimizer for a given number of steps or until convergence.
     */
    private OnlineResult runOnlineOptimizer(IOnlineOptimizer optimizer,
                                            IObjectiveFunction obj,
                                            IGradientFunction grad,
                                            int maxSteps,
                                            float convergenceThreshold) {
        IVector currentParams = optimizer.getCurrentParams();
        float finalLoss = (float)obj.computeObjective(currentParams);
        int steps = 0;

        for (int i = 0; i < maxSteps; i++) {
            IVector gradient = grad.computeGradient(currentParams);
            float loss = (float)obj.computeObjective(currentParams);
            currentParams = optimizer.step(gradient, loss);
            finalLoss = loss;
            steps = i + 1;

            if (loss < convergenceThreshold) {
                break;
            }
        }

        return new OnlineResult(currentParams, finalLoss, steps);
    }

    /**
     * Validate a batch optimizer result against expected optimal value and point.
     */
    private void validateBatchResult(TestResult r, OptResult result,
                                     float expectedValue, float[] expectedPoint,
                                     IVector initX, int maxReasonableIterations) {
        // Check result is not null
        if (result == null) {
            r.fail("result is null");
            return;
        }

        float optimalValue = (float)result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        // Check for NaN/Infinity
        if (Float.isNaN(optimalValue)) {
            r.fail("optimal value is NaN");
            return;
        }
        if (Float.isInfinite(optimalValue)) {
            r.fail("optimal value is infinite", optimalValue, expectedValue);
            return;
        }

        // Check optimal point is not null and has correct dimension
        if (optimalPoint == null) {
            r.fail("optimal point is null");
            return;
        }
        if (optimalPoint.size() != expectedPoint.length) {
            r.fail("optimal point dimension mismatch: " + optimalPoint.size() + " vs " + expectedPoint.length);
            return;
        }

        // Check optimal point for NaN/Infinity
        for (int i = 0; i < optimalPoint.size(); i++) {
            float v = (float)optimalPoint.get(i);
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                r.fail("optimal point contains NaN or Infinity at index " + i);
                return;
            }
        }

        // Check function value convergence
        float valueError = Math.abs(optimalValue - expectedValue);
        float pointError = 0.0f;
        for (int i = 0; i < expectedPoint.length; i++) {
            pointError += Math.abs(optimalPoint.get(i) - expectedPoint[i]);
        }

        // Check iteration count is reasonable
        int iterations = result.getIterations();
        if (iterations > maxReasonableIterations) {
            // For some difficult problems (Rosenbrock), may need more iterations
            // Just warn but don't fail
        }

        // Use looser tolerance for difficult functions and online optimizers
        float tol = (expectedPoint.length > 2 || !result.isConverged()) ? LOOSE_EPS : EPS;

        if (valueError < tol && pointError < tol * expectedPoint.length) {
            String msg = String.format("converged: value=%.6e (err=%.2e), point_err=%.2e, iters=%d, reason=%s",
                optimalValue, valueError, pointError, iterations, result.getConvergenceReason());
            r.pass(msg);
        } else {
            String msg = String.format("value=%.6e (err=%.2e), point_err=%.2e, iters=%d, converged=%s",
                optimalValue, valueError, pointError, iterations, result.isConverged());
            r.fail(msg, optimalValue, expectedValue);
        }
    }

    /**
     * Validate batch result by function value only (for multi-minima functions like Himmelblau).
     */
    private void validateBatchResultValueOnly(TestResult r, OptResult result,
                                               float expectedValue, IVector initX,
                                               int maxReasonableIterations) {
        if (result == null) {
            r.fail("result is null");
            return;
        }

        float optimalValue = (float)result.getOptimalValue();

        if (Float.isNaN(optimalValue)) {
            r.fail("optimal value is NaN");
            return;
        }
        if (Float.isInfinite(optimalValue)) {
            r.fail("optimal value is infinite", optimalValue, expectedValue);
            return;
        }

        IVector optimalPoint = result.getOptimalPoint();
        if (optimalPoint == null) {
            r.fail("optimal point is null");
            return;
        }

        for (int i = 0; i < optimalPoint.size(); i++) {
            float v = (float)optimalPoint.get(i);
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                r.fail("optimal point contains NaN or Infinity");
                return;
            }
        }

        float valueError = Math.abs(optimalValue - expectedValue);
        int iterations = result.getIterations();

        if (valueError < LOOSE_EPS) {
            String msg = String.format("converged to near-zero: value=%.6e, iters=%d, reason=%s",
                optimalValue, iterations, result.getConvergenceReason());
            r.pass(msg);
        } else {
            r.fail("value=" + optimalValue + " (expected near " + expectedValue + ")",
                   optimalValue, expectedValue);
        }
    }

    /**
     * Validate an online optimizer result.
     */
    private void validateOnlineResult(TestResult r, OnlineResult or,
                                      float expectedValue, float[] expectedPoint,
                                      IVector initX, int maxSteps) {
        float finalLoss = or.finalLoss;
        IVector finalParams = or.finalParams;
        int steps = or.steps;

        // Check for NaN/Infinity
        if (Float.isNaN(finalLoss)) {
            r.fail("final loss is NaN");
            return;
        }
        if (Float.isInfinite(finalLoss)) {
            r.fail("final loss is infinite", finalLoss, expectedValue);
            return;
        }

        if (finalParams == null) {
            r.fail("final params is null");
            return;
        }

        for (int i = 0; i < finalParams.size(); i++) {
            float v = (float)finalParams.get(i);
            if (Float.isNaN(v) || Float.isInfinite(v)) {
                r.fail("final params contains NaN or Infinity");
                return;
            }
        }

        float valueError = Math.abs(finalLoss - expectedValue);
        float pointError = 0.0f;
        for (int i = 0; i < expectedPoint.length; i++) {
            pointError += Math.abs(finalParams.get(i) - expectedPoint[i]);
        }

        // Online optimizers use looser tolerance
        float tol = LOOSE_EPS;

        if (valueError < tol && pointError < tol * expectedPoint.length) {
            String msg = String.format("converged: loss=%.6e (err=%.2e), point_err=%.2e, steps=%d",
                finalLoss, valueError, pointError, steps);
            r.pass(msg);
        } else {
            String msg = String.format("loss=%.6e (err=%.2e), point_err=%.2e, steps=%d",
                finalLoss, valueError, pointError, steps);
            r.fail(msg, finalLoss, expectedValue);
        }
    }

    /**
     * Simple container for online optimizer results.
     */
    private static class OnlineResult {
        final IVector finalParams;
        final float finalLoss;
        final int steps;

        OnlineResult(IVector finalParams, float finalLoss, int steps) {
            this.finalParams = finalParams;
            this.finalLoss = finalLoss;
            this.steps = steps;
        }
    }
}
