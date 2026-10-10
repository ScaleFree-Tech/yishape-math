package com.yishape.lab.math.optimize.linpg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.Opts;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 0-1 整数规划 + 等式约束 + 预算不等式回归用例。
 *
 * <p>实例取自课程第一讲选型模型（2026-10-08 已知问题）：
 * <pre>
 *   min  -0.72x0 -0.88x1 -0.70x2 -0.85x3 -0.78x4 -0.90x5 -0.65x6 -0.80x7
 *   s.t. x0+x1 = 1, x2+x3 = 1, x4+x5 = 1, x6+x7 = 1
 *        4200x0 + 6800x1 + 3500x2 + 5200x3 + 2800x4 + 4600x5 + 1200x6 + 1800x7 &lt;= 15000
 *        xj ∈ {0,1}
 * </pre>
 * 唯一最优解 {@code x = [0,1,1,0,1,0,0,1]}（相机B+算力A+算法A+告警B），费用 14900，目标值 -3.16。
 *
 * <p>本用例锁定两条历史缺陷：
 * <ol>
 *   <li>松弛变量被延迟整数意图误标为 0-1 → 预算松弛只能取 0/1 → 问题被判不可行 → Infinity；</li>
 *   <li>单纯形 Phase I 目标行在人工变量列残留 +1 → 人工变量认不出是基变量 →
 *       Phase I→II 时人工列被删除、其所在约束被静默丢弃 → 节点 LP 返回违反 x_i=1 的解 →
 *       子树被误剪枝 → 返回次优解。</li>
 * </ol>
 */
public class IntegerProgEqualityConstraintRegressionTest {

    private static final double TOL = 1e-6;

    private static final IVector C = Linalg.vector(new double[]{
            -0.72, -0.88, -0.70, -0.85, -0.78, -0.90, -0.65, -0.80});

    private static final IMatrix A_EQ = Linalg.matrix(new double[][]{
            {1, 1, 0, 0, 0, 0, 0, 0},
            {0, 0, 1, 1, 0, 0, 0, 0},
            {0, 0, 0, 0, 1, 1, 0, 0},
            {0, 0, 0, 0, 0, 0, 1, 1}});

    private static final IVector B_EQ = Linalg.vector(new double[]{1, 1, 1, 1});

    private static final IMatrix A_UB = Linalg.matrix(new double[][]{
            {4200, 6800, 3500, 5200, 2800, 4600, 1200, 1800}});

    private static final IVector B_UB = Linalg.vector(new double[]{15000});

    /** 唯一最优解：相机B + 算力A + 算法A + 告警B */
    private static final double[] EXPECTED_POINT = {0, 1, 1, 0, 1, 0, 0, 1};
    private static final double EXPECTED_OBJ = -3.16;

    private static void assertCourseSelectionOptimum(String tag, OptResult result) {
        assertNotNull(result, tag + ": 结果不应为 null");
        IVector point = result.getOptimalPoint();
        assertNotNull(point, tag + ": 最优解不应为 null");
        assertEquals(8, point.length(), tag + ": 解向量长度应为 8");
        for (int j = 0; j < EXPECTED_POINT.length; j++) {
            assertEquals(EXPECTED_POINT[j], (Double) point.get(j), TOL,
                    tag + ": x" + j + " 应为 " + EXPECTED_POINT[j]);
        }
        assertEquals(EXPECTED_OBJ, result.getOptimalValue(), TOL,
                tag + ": 目标值应为 -3.16（不是 Infinity，也不是次优的 -3.15）");
    }

    /**
     * 已知问题原始复现路径：{@code setAllVariablesBinary()} + 等式 + 不等式约束。
     * 修复前返回 point 全 0、obj=Infinity。
     */
    @Test
    public void testAllVariablesBinaryWithEqualityAndBudget() {
        RereIntegerProg solver = new RereIntegerProg(Opts.simplexLinProgSolver());
        solver.setAllVariablesBinary();
        OptResult result = solver.solve(C, A_UB, B_UB, A_EQ, B_EQ);
        assertCourseSelectionOptimum("setAllVariablesBinary", result);
    }

    /**
     * 显式声明 0-1 变量（不含松弛变量）。修复前返回次优解 -3.15，
     * 因为含 x_i=1 固定行的节点 LP 被单纯形静默丢约束后判为不可行。
     */
    @Test
    public void testExplicitBinaryVariablesWithEqualityAndBudget() {
        RereIntegerProg solver = new RereIntegerProg(Opts.simplexLinProgSolver());
        solver.addBinaryVariables(0, 1, 2, 3, 4, 5, 6, 7);
        OptResult result = solver.solve(C, A_UB, B_UB, A_EQ, B_EQ);
        assertCourseSelectionOptimum("addBinaryVariables(0..7)", result);
    }

    /**
     * 门面 {@code Opts.intLinProgSolver()}（HiGHS，缺失时回退同一 B&B）也必须给出最优解，
     * 避免回退路径再次踩中上述两条缺陷。
     */
    @Test
    public void testFacadeSolverMatchesOptimum() {
        IIntegerProg solver = Opts.intLinProgSolver();
        solver.setAllVariablesBinary();
        OptResult result = solver.solve(C, A_UB, B_UB, A_EQ, B_EQ);
        assertCourseSelectionOptimum("Opts.intLinProgSolver()", result);
    }

    /**
     * 基础单纯形本身：等式约束 + 预算不等式的 LP 松弛必须可行，且解严格满足全部约束。
     * 历史缺陷会让人工变量所在约束被静默丢弃，从而解违反 x0+x1=1 等等式。
     */
    @Test
    public void testSimplexLpRelaxationWithEqualityConstraints() {
        ILinProgSolver lp = Opts.simplexLinProgSolver();
        OptResult result = lp.solve(C, A_UB, B_UB, A_EQ, B_EQ);
        assertNotNull(result, "LP 松弛结果不应为 null");
        IVector x = result.getOptimalPoint();
        assertNotNull(x, "LP 最优解不应为 null");
        assertEquals(8, x.length(), "LP 解向量长度应为 8");

        // 等式约束必须严格满足（历史缺陷：人工变量所在约束被静默丢弃）
        IVector eqVal = A_EQ.mmul(x);
        for (int i = 0; i < 4; i++) {
            assertEquals(1.0, (Double) eqVal.get(i), 1e-6,
                    "等式约束 " + i + " 必须满足（曾因 Phase I 人工变量未移出基而被静默丢弃）");
        }
        // 预算不等式必须满足
        double cost = 0;
        for (int j = 0; j < 8; j++) {
            cost += (Double) A_UB.get(0, j) * (Double) x.get(j);
        }
        assertTrue(cost <= 15000 + 1e-6, "预算约束必须满足，实际费用 " + cost);
        // 非负
        for (int j = 0; j < 8; j++) {
            assertTrue((Double) x.get(j) >= -1e-6, "x" + j + " 必须非负");
        }
    }

    /**
     * 仅等式约束（无不等式）路径：人工变量仍在 Phase I 中引入，
     * 必须能正确移出基并求得最优解 x1+x2=3，目标 3。
     */
    @Test
    public void testEqualityOnlyIntegerProgram() {
        IVector c = Linalg.vector(new double[]{1, 1});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1, 1}});
        IVector b_eq = Linalg.vector(new double[]{3});

        RereIntegerProg solver = new RereIntegerProg(Opts.simplexLinProgSolver());
        solver.addIntegerVariables(0, 1);
        OptResult result = solver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);
        assertNotNull(result, "整数规划结果不应为 null");
        IVector x = result.getOptimalPoint();
        assertNotNull(x, "整数规划解不应为 null");
        assertEquals(3.0, (Double) x.get(0) + (Double) x.get(1), 1e-6, "x1+x2 必须等于 3");
        assertEquals(3.0, result.getOptimalValue(), 1e-6, "最优目标值应为 3");
    }
}
