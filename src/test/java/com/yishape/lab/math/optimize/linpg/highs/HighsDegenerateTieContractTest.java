package com.yishape.lab.math.optimize.linpg.highs;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.linpg.simplex.RereSimplexLinProgSolver;

/**
 * HiGHS/Simplex 后端契约：环境无关断言（tracker row 34 的"环境相关失败"处置）。
 *
 * <p>实测事实：同一份代码在原生可用/不可用时返回不同结果——退化 LP（多最优解）
 * 上 HiGHS 与 Simplex 合法返回<b>不同顶点</b>（tie LP：原生 x=[1,3]，Simplex x=[3,1]，
 * 目标恒为 −4）。这是后端差异而非 BUG。因此契约分两级：</p>
 * <ul>
 *   <li><b>唯一最优解</b>：所有后端（HiGHS / Simplex / 自动回退）必须给出同一顶点与同一目标值；</li>
 *   <li><b>退化多最优</b>：目标值全后端一致；顶点只需落在最优面集合内，不钉具体坐标。</li>
 * </ul>
 * <p>断言不依赖原生可用性——native 开/关两种环境都必须全绿。</p>
 */
class HighsDegenerateTieContractTest {

    private static final double TOL = 1e-6;

    // 唯一最优 LP：max 3x+5y → min c=[-3,-5]
    // s.t. x≤4, 2y≤12, 3x+2y≤18, x,y≥0 → 唯一最优 (2,6)，目标值 −36
    private static ILinProgSolver[] solvers() {
        return new ILinProgSolver[]{new HighsLinProgSolver(), new RereSimplexLinProgSolver()};
    }

    private static OptResult solveUnique(ILinProgSolver s) {
        return s.solve(
                Linalg.vector(new double[]{-3.0, -5.0}),
                Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 2.0}, {3.0, 2.0}}),
                Linalg.vector(new double[]{4.0, 12.0, 18.0}),
                null, null, null);
    }

    // 退化 tie LP：max x+y → min c=[-1,-1]
    // s.t. x+y≤4, x≤3, y≤3 → 最优面 x+y=4（0≤x≤3），目标恒 −4；
    // 两后端实际返回的顶点：HiGHS [1,3]，Simplex [3,1]
    private static OptResult solveTie(ILinProgSolver s) {
        return s.solve(
                Linalg.vector(new double[]{-1.0, -1.0}),
                Linalg.matrix(new double[][]{{1.0, 1.0}, {1.0, 0.0}, {0.0, 1.0}}),
                Linalg.vector(new double[]{4.0, 3.0, 3.0}),
                null, null, null);
    }

    private static void assertPoint(double[] expected, double[] actual) {
        assertEquals(expected[0], actual[0], TOL, "x0 mismatch");
        assertEquals(expected[1], actual[1], TOL, "x1 mismatch");
    }

    @Test
    void uniqueOptimalSameVertexOnAllBackends() {
        double[] best = {2.0, 6.0};
        for (ILinProgSolver s : solvers()) {
            OptResult r = solveUnique(s);
            assertTrue(r.isConverged(), s.getClass().getSimpleName() + " did not converge");
            assertEquals(-36.0, r.getOptimalValue(), TOL,
                    s.getClass().getSimpleName() + " wrong objective");
            assertPoint(best, r.getOptimalPoint().toDoubleArray());
        }
    }

    @Test
    void degenerateTieSameObjectiveVertexWithinOptimalFace() {
        for (ILinProgSolver s : solvers()) {
            OptResult r = solveTie(s);
            assertTrue(r.isConverged(), s.getClass().getSimpleName() + " did not converge");
            // 目标值全后端必须一致（最优值是良定义的）
            assertEquals(-4.0, r.getOptimalValue(), TOL,
                    s.getClass().getSimpleName() + " wrong objective on tie LP");
            // 顶点只需在最优面 x+y=4（0≤x,y≤3）上——两后端合法地选择不同顶点
            double[] x = r.getOptimalPoint().toDoubleArray();
            assertEquals(4.0, x[0] + x[1], TOL, "vertex off optimal face");
            assertTrue(x[0] >= -TOL && x[0] <= 3.0 + TOL, "x0 out of bounds: " + x[0]);
            assertTrue(x[1] >= -TOL && x[1] <= 3.0 + TOL, "x1 out of bounds: " + x[1]);
        }
    }

    @Test
    void autoSolverObjectiveMatchesSimplexExactly() {
        // 自动路径（native 可用走 HiGHS，否则回退 Simplex）与纯 Simplex 的目标值必须一致——
        // 这正是"环境相关失败"的可断言面：目标值不随环境翻转，只有退化顶点会
        OptResult auto = solveUnique(new HighsLinProgSolver());
        OptResult simplex = solveUnique(new RereSimplexLinProgSolver());
        assertEquals(simplex.getOptimalValue(), auto.getOptimalValue(), TOL);

        OptResult autoTie = solveTie(new HighsLinProgSolver());
        OptResult simplexTie = solveTie(new RereSimplexLinProgSolver());
        assertEquals(simplexTie.getOptimalValue(), autoTie.getOptimalValue(), TOL);
    }
}
