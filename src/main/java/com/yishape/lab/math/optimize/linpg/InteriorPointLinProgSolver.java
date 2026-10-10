package com.yishape.lab.math.optimize.linpg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.util.Tuple3;
import com.yishape.lab.util.YishapeLogger;

/**
 * 基于内点法的线性规划求解器
 * Interior Point Linear Programming Solver
 *
 * <p>内点法是一种用于求解线性规划问题的有效算法。
 * 该实现使用原始-对偶路径跟踪法（primal-dual path-following）求解标准形式问题，
 * 并通过松弛变量把 {@code A_ub x <= b_ub} 不等式约束转换为等式约束后一并消费。
 * The interior point method solves standard-form LPs with a primal-dual
 * path-following algorithm. Inequality constraints {@code A_ub x <= b_ub} are
 * converted to equalities with slack variables and fully consumed.</p>
 *
 * <h3>算法描述 / Algorithm Description:</h3>
 * <p>求解标准形式的线性规划:
 * minimize c^T * x
 * subject to A_eq * x = b_eq
 *            A_ub * x + s = b_ub, s >= 0
 *            x &gt;= 0
 *
 * 原始-对偶 KKT 条件:
 * A x = b,  A^T y + z = c,  X z = mu e,  x,z &gt;= 0
 *
 * Solves standard form linear programming with primal-dual KKT conditions
 * and a logarithmic-barrier central path (mu &rarr; 0).</p>
 *
 * <h3>算法特点 / Algorithm Features:</h3>
 * <ul>
 *   <li>多项式时间复杂度: 相比单纯形法有更好的理论复杂度保证 / Polynomial time complexity: better theoretical complexity than simplex method</li>
 *   <li>适合大规模问题: 对于稀疏矩阵结构效率较高 / Suitable for large-scale problems: efficient for sparse matrix structures</li>
 *   <li>路径跟踪: 沿着中心路径逐步逼近最优解 / Path following: gradually approaches optimal solution along central path</li>
 *   <li>不等式约束被真正消费: 松弛变量转换后与等式约束统一进入 KKT 系统 / Inequalities actually enforced via slack conversion into the KKT system</li>
 * </ul>
 *
 * @author lteb2
 * @see ILinProgSolver
 */
public class InteriorPointLinProgSolver implements ILinProgSolver{

    private static final YishapeLogger log = YishapeLogger.getLogger(InteriorPointLinProgSolver.class);

    // 收敛容差（原始/对偶残差与对偶间隙）。
    // 需紧于 RereIntegerProg 的 INTEGER_TOLERANCE=1e-8，否则 B&B 会把近整数 LP 松弛误判为分数解。
    // Convergence tolerance (primal/dual residual and duality gap).
    // Must be tighter than RereIntegerProg's INTEGER_TOLERANCE=1e-8 so B&B
    // does not treat near-integer LP relaxations as fractional.
    private static final double TOLERANCE = 1e-10;
    // 最大迭代次数 / Maximum iterations
    private static final int MAX_ITERATIONS = 100;
    // 中心路径参数 sigma（mu = sigma * gap / n）/ Centering parameter
    private static final double SIGMA = 0.2;
    // 分数到边界步长的安全因子 / Fraction-to-boundary safety factor
    private static final double STEP_FRACTION = 0.995;
    // 数值稳定性常量 / Numerical stability constants
    private static final double MIN_VARIABLE_VALUE = 1e-12;  // 变量的最小值 / Minimum variable value
    private static final double INITIAL_VARIABLE_VALUE = 1e-1; // 初始变量值 / Initial variable value
    // 迭代点发散阈值（无界/数值无界检测）/ Divergence threshold for unbounded detection
    private static final double DIVERGENCE_THRESHOLD = 1e12;

    /**
     * 使用内点法求解线性规划问题
     * Solve Linear Programming Problem Using Interior Point Method
     *
     * <p>不等式约束 {@code A_ub x <= b_ub} 通过松弛变量转换为等式约束后与
     * {@code A_eq} 一同进入原始-对偶 KKT 系统（与 {@link LinProgUtil} /
     * {@link RereIntegerProg} 的转换方式一致）。</p>
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_ub 不等式约束矩阵 / Inequality constraint matrix
     * @param b_ub 不等式约束右侧向量 / Inequality constraint RHS
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param initX 初始点向量（可选）/ Initial point vector (optional)
     * @return 优化结果，包含最优值、最优解和收敛信息 / Optimization result containing optimal value, solution, and convergence info
     * @throws IllegalArgumentException 如果 c 为 null / If c is null
     * @throws IllegalStateException 如果问题无界、不可行，或内点法无法给出满足约束的解 /
     *         If the problem is unbounded, infeasible, or the method cannot produce a constraint-satisfying point
     */
    @Override
    public OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX) {
        if (c == null) {
            throw new IllegalArgumentException("目标函数系数 c 不能为 null / objective coefficient c must not be null");
        }
        long startTime = System.currentTimeMillis();

        int nOrig = c.length();
        int functionEvaluations = 0;
        int gradientEvaluations = 0;

        // 将不等式与等式约束统一转换为标准形式（松弛变量列追加在原始变量之后）
        // Convert inequalities + equalities to standard form A x = b, x >= 0 (slacks appended)
        Tuple3<IVector, IMatrix, IVector> std = LinProgUtil.convertUbEqToEqConstraits(c, A_ub, b_ub, A_eq, b_eq);
        IVector cExt = std.getFirst();
        IMatrix A = std.getSecond();
        IVector b = std.getThird();
        int n = cExt.length();

        // 无约束（仅非负）的退化情形：min c'x, x>=0
        // Degenerate case: only x >= 0
        if (A == null || b == null) {
            return solveBoundOnly(c, startTime);
        }

        int m = A.rows();

        // 初始点：严格正的 x、z；y = 0
        // Initial point: strictly positive x, z; y = 0
        IVector x = buildInitialPoint(initX, A_ub, b_ub, n, A, b);
        IVector y = Linalg.zeros(m);
        IVector z = Linalg.ones(n);

        int iterations = 0;
        boolean converged = false;
        String convergenceReason = "Maximum iterations reached";
        IVector r_p = null;
        IVector r_d = null;
        double gap = Double.NaN;

        while (iterations < MAX_ITERATIONS) {
            iterations++;

            // KKT 残差: r_p = b - A x, r_d = c - A'y - z, gap = x'z
            r_p = b.sub(A.mmul(x));
            IVector aty = A.transpose().mmul(y);
            r_d = cExt.sub(aty).sub(z);
            gap = x.innerProductValue(z);
            functionEvaluations++;
            gradientEvaluations++;

            double rpNorm = infNorm(r_p);
            double rdNorm = infNorm(r_d);
            if (rpNorm < TOLERANCE && rdNorm < TOLERANCE && gap < TOLERANCE) {
                converged = true;
                convergenceReason = "Interior point method converged (KKT residuals below tolerance)";
                break;
            }

            // 无界 / 数值无界检测：迭代点发散
            if (infNorm(x) > DIVERGENCE_THRESHOLD || !Double.isFinite(gap)) {
                log.warn("Interior point LP diverged: |x|_inf={}, gap={}, iteration={}", infNorm(x), gap, iterations);
                throw new IllegalStateException(
                        "内点法检测到问题无界或数值发散：|x|_inf=" + infNorm(x)
                                + ", gap=" + gap + " / Interior point method detected unbounded or diverging iterate");
            }

            // 中心化参数 mu = sigma * gap / n
            double mu = Math.max(1e-12, SIGMA * gap / n);

            // 牛顿步：求解 KKT 系统
            // [D  -A'] [dx]   [g ]     D = diag(z/x), g = -r_d + X^{-1}(mu e - X z)
            // [A   0 ] [dy] = [r_p]
            IVector r_c = IVector.ones(n).multiplyByScalar(mu).sub(x.multiply(z));
            IVector g = r_d.multiplyByScalar(-1.0).add(r_c.divide(x));

            NewtonStep step = solveKkt(A, x, z, g, r_c, r_p);

            // 分数到边界步长（保持 x, z > 0）
            double alphaX = fractionToBoundary(x, step.dx);
            double alphaZ = fractionToBoundary(z, step.dz);
            double alpha = STEP_FRACTION * Math.min(alphaX, alphaZ);
            if (alpha < 1e-12) {
                alpha = 1e-12;
            }

            x = x.add(step.dx.multiplyByScalar(alpha));
            y = y.add(step.dy.multiplyByScalar(alpha));
            z = z.add(step.dz.multiplyByScalar(alpha));

            // 保证严格正（数值安全）
            x = enforcePositive(x);
            z = enforcePositive(z);
        }

        // 最终可行性：残差以最近一次 KKT 检查为准（循环内已计算）
        double finalRp = (r_p != null) ? infNorm(r_p) : Double.POSITIVE_INFINITY;
        double finalRd = (r_d != null) ? infNorm(r_d) : Double.POSITIVE_INFINITY;
        double finalGap = gap;
        double maxAbsX = infNorm(x);

        // 发散 / 无界：返回点不能作为解
        if (maxAbsX > DIVERGENCE_THRESHOLD || !Double.isFinite(finalGap)) {
            log.warn("Interior point LP diverged: |x|_inf={}, gap={}", maxAbsX, finalGap);
            throw new IllegalStateException(
                    "内点法检测到问题无界：|x|_inf=" + maxAbsX + ", gap=" + finalGap
                            + " / Interior point method detected unbounded problem");
        }

        // 不可行：原始残差无法压下去
        // WHY 1e-4 not TOLERANCE=1e-10: post-hoc infeasibility gate on the slack-extended primal residual, looser than the KKT solve tolerance
        if (finalRp > 1e-4) {
            String msg = "内点法判定问题不可行：|r_p|_inf=" + finalRp + ", |r_d|_inf=" + finalRd
                    + ", gap=" + finalGap + " / Problem is infeasible (primal residual "
                    + finalRp + " at iteration limit)";
            log.warn("Interior point LP failed: {}", msg);
            throw new IllegalStateException(msg);
        }

        if (!converged) {
            log.warn("Interior point LP did not reach optimality tolerance: |r_p|_inf={}, |r_d|_inf={}, gap={}, iterations={}",
                    finalRp, finalRd, finalGap, iterations);
            convergenceReason = "Maximum iterations reached (feasible point, optimality not proven): gap=" + finalGap;
        }

        // 只返回原始变量部分；目标值按原始 c 计算
        IVector xOrig = (n > nOrig) ? x.slice(0, nOrig) : x;
        double objectiveValue = c.innerProductValue(xOrig);
        functionEvaluations++;

        // 按原始约束验证可行性（含 A_ub，而不是只看标准形式）
        boolean feasible = true;
        StringBuilder errorMsg = new StringBuilder();
        double maxViolation = 0.0;

        for (int i = 0; i < xOrig.length(); i++) {
            double value = ((Number) xOrig.get(i)).doubleValue();
            maxViolation = Math.max(maxViolation, -value);
            if (value < -TOLERANCE) {
                feasible = false;
                errorMsg.append("变量 ").append(i).append(" 违反非负约束: ").append(value).append("\n");
            }
        }
        if (A_ub != null && b_ub != null) {
            IVector ubResidual = A_ub.mmul(xOrig).sub(b_ub);
            for (int i = 0; i < ubResidual.length(); i++) {
                double violation = ((Number) ubResidual.get(i)).doubleValue();
                maxViolation = Math.max(maxViolation, violation);
                // WHY 1e-4 not TOLERANCE=1e-10: post-hoc gate on the ORIGINAL A_ub rows after slack elimination, looser than the KKT solve tolerance
                if (violation > 1e-4) {
                    feasible = false;
                    errorMsg.append("不等式约束 ").append(i).append(" 违反: 误差 = ").append(violation).append("\n");
                }
            }
        }
        if (A_eq != null && b_eq != null) {
            IVector eqResidual = A_eq.mmul(xOrig).sub(b_eq);
            for (int i = 0; i < eqResidual.length(); i++) {
                double violation = Math.abs(((Number) eqResidual.get(i)).doubleValue());
                maxViolation = Math.max(maxViolation, violation);
                // WHY 1e-4 not TOLERANCE=1e-10: post-hoc gate on the ORIGINAL A_eq rows after slack elimination, looser than the KKT solve tolerance
                if (violation > 1e-4) {
                    feasible = false;
                    errorMsg.append("等式约束 ").append(i).append(" 违反: 误差 = ").append(violation).append("\n");
                }
            }
        }

        if (!feasible) {
            log.warn("Interior point LP final point violates original constraints: maxViolation={}\n{}",
                    maxViolation, errorMsg);
            throw new IllegalStateException(
                    "内点法最终解不满足原始约束：maxViolation=" + maxViolation
                            + " / Interior point final solution violates constraints ("
                            + maxViolation + ")");
        }

        OptResult.Builder builder = new OptResult.Builder(objectiveValue, xOrig)
            .converged(converged)
            .convergenceReason(convergenceReason)
            .iterations(iterations)
            .maxIterations(MAX_ITERATIONS)
            .executionTimeMs(System.currentTimeMillis() - startTime)
            .functionEvaluations(functionEvaluations)
            .gradientEvaluations(gradientEvaluations)
            .constraintViolation(maxViolation);

        return builder.build();
    }

    /**
     * 仅非负约束（无 A_eq/A_ub）: min c'x, x >= 0。
     * 全部 c_i &gt;= 0 时最优解为 0；存在 c_i &lt; 0 时问题无界。
     */
    private OptResult solveBoundOnly(IVector c, long startTime) {
        for (int i = 0; i < c.length(); i++) {
            double ci = ((Number) c.get(i)).doubleValue();
            if (ci < -TOLERANCE) {
                throw new IllegalStateException(
                        "内点法检测到问题无界：存在负目标系数 c[" + i + "]=" + ci
                                + " 且无约束 / Unbounded LP: negative objective coefficient without constraints");
            }
        }
        IVector zeros = IVector.zeros(c.length());
        return new OptResult.Builder(0.0, zeros)
                .converged(true)
                .convergenceReason("Unconstrained non-negative LP: optimum at origin")
                .iterations(0)
                .maxIterations(MAX_ITERATIONS)
                .executionTimeMs(System.currentTimeMillis() - startTime)
                .build();
    }

    /**
     * 构造严格正的初始点。若提供 initX 则扩展松弛变量（s = b - A x，截断为正）；
     * 否则用最小范数可行点回退到全正初值。
     */
    private IVector buildInitialPoint(IVector initX, IMatrix A_ub, IVector b_ub, int n, IMatrix A, IVector b) {
        IVector x;
        if (initX != null && initX.length() > 0) {
            double[] vals = new double[n];
            int copy = Math.min(initX.length(), n);
            for (int i = 0; i < copy; i++) {
                vals[i] = ((Number) initX.get(i)).doubleValue();
            }
            int nOrig = (A_ub != null) ? A_ub.cols() : initX.length();
            if (n > nOrig && A_ub != null && b_ub != null) {
                // 松弛变量: s = b - A x
                IVector ax = A_ub.mmul(initX.slice(0, nOrig));
                for (int r = 0; r < n - nOrig; r++) {
                    double s = ((Number) b_ub.get(r)).doubleValue() - ((Number) ax.get(r)).doubleValue();
                    vals[nOrig + r] = Math.max(INITIAL_VARIABLE_VALUE, s);
                }
            }
            x = Linalg.vector(vals);
        } else {
            x = IVector.ones(n).multiplyByScalar(INITIAL_VARIABLE_VALUE);
        }
        return enforcePositive(x);
    }

    /**
     * 求解 KKT 牛顿系统（Schur 补，S = A D^{-1} A' 为对称半正定）。
     * D = diag(z/x)，D^{-1} = diag(x/z)。
     *
     * <pre>
     * [D  -A'] [dx]   [g ]
     * [A   0 ] [dy] = [r_p]
     * Z dx + X dz = r_c
     * </pre>
     */
    private NewtonStep solveKkt(IMatrix A, IVector x, IVector z, IVector g, IVector r_c, IVector r_p) {
        // D^{-1} = x/z
        IVector dInv = x.divide(z);

        // H^{-1} g = dInv .* g
        IVector hInvG = g.multiply(dInv);

        // S = A * D^{-1} * A'（IMatrix 设施，无手写逐元素数值循环）
        IMatrix At = A.transpose();
        IMatrix dInvMat = Linalg.zeros(A.cols(), A.cols());
        dInvMat.setDiag(dInv);
        IMatrix S = A.mmul(dInvMat).mmul(At);

        // rhs = r_p - A * H^{-1} g
        IVector rhs = r_p.sub(A.mmul(hInvG));

        IVector dy;
        try {
            dy = S.solve(rhs);
        } catch (RuntimeException singular) {
            // 行线性相关（B&B 加界可产生冗余行）：S 奇异。用阻尼 S + eps I 保持方向可用，
            // 真正不可行的节点随后会因原始残差压不下去而被识别。
            // Linearly dependent rows (e.g. B&B bounds) make S singular; damp with
            // S + eps I so feasible rank-deficient systems still get a step.
            double scale = 0.0;
            for (int i = 0; i < S.rows(); i++) {
                double d = Math.abs(((Number) S.get(i, i)).doubleValue());
                if (d > scale) {
                    scale = d;
                }
            }
            double eps = Math.max(1e-10, 1e-10 * scale);
            IMatrix Sd = S.copy();
            for (int i = 0; i < Sd.rows(); i++) {
                Sd.set(i, i, ((Number) Sd.get(i, i)).doubleValue() + eps);
            }
            try {
                dy = Sd.solve(rhs);
            } catch (RuntimeException stillSingular) {
                throw new IllegalStateException(
                        "内点法 KKT 系统奇异（阻尼后仍不可解）/ Singular KKT system in interior point method: "
                                + stillSingular.getMessage(), stillSingular);
            }
        }

        // dx = D^{-1} * (A' dy + g)
        IVector dx = At.mmul(dy).add(g).multiply(dInv);

        // dz = (r_c - Z dx) / X
        IVector dz = r_c.sub(z.multiply(dx)).divide(x);

        return new NewtonStep(dx, dy, dz);
    }

    private static class NewtonStep {
        final IVector dx, dy, dz;
        NewtonStep(IVector dx, IVector dy, IVector dz) {
            this.dx = dx;
            this.dy = dy;
            this.dz = dz;
        }
    }

    // SISD: O(n) 迭代内小循环（夹紧/步长/范数），非热点逐元素算术；矩阵乘与线性求解走 IMatrix 设施
    // SISD: O(n) per-iteration clamp/step/norm helpers — not elementwise hot-path
    // arithmetic; matmuls and linear solves go through IMatrix facilities.
    private IVector enforcePositive(IVector v) {
        IVector out = v.copy();
        for (int i = 0; i < out.length(); i++) {
            double value = ((Number) out.get(i)).doubleValue();
            if (value < MIN_VARIABLE_VALUE) {
                out.set(i, MIN_VARIABLE_VALUE);
            }
        }
        return out;
    }

    private double fractionToBoundary(IVector v, IVector dv) {
        double alpha = 1.0;
        for (int i = 0; i < v.length(); i++) {
            double vi = ((Number) v.get(i)).doubleValue();
            double dvi = ((Number) dv.get(i)).doubleValue();
            if (dvi < -1e-12) {
                alpha = Math.min(alpha, -vi / dvi);
            }
        }
        return Math.max(alpha, 0.0);
    }

    private double infNorm(IVector v) {
        double max = 0.0;
        for (int i = 0; i < v.length(); i++) {
            double d = Math.abs(((Number) v.get(i)).doubleValue());
            if (d > max) {
                max = d;
            }
        }
        return max;
    }
}
