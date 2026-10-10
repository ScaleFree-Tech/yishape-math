package com.yishape.lab.math.optimize;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Objects;

import com.yishape.lab.util.YishapeLogger;

/**
 * 增强型内点法二次规划求解器
 * Enhanced Interior Point Method for Quadratic Programming
 *
 * <p>使用原始-对偶内点法（Primal-Dual Interior Point Method）求解凸二次规划问题。
 * 不等式约束通过松弛变量转换为等式后，与等式约束统一进入 KKT 牛顿系统
 * （每一行约束都有对应的原始残差与对偶乘子）。
 *
 * <p>标准形式：
 * minimize 1/2 * x^T * Q * x + c^T * x
 * subject to {@code A_ub * x <= b_ub}
 *            A_eq * x = b_eq
 *            x &gt;= 0</p>
 *
 * @author lteb2
 */
public class InteriorPointQpSolver implements IQpSolver {

    private static final YishapeLogger log = YishapeLogger.getLogger(InteriorPointQpSolver.class);

    private double tolerance = 1e-8;
    private int maxIterations = 150;
    private double mu0 = 0.1;
    private boolean verbose = false;
    private boolean adaptiveMu = true;

    /** 迭代点发散阈值（无界/数值无界检测）/ Divergence threshold */
    private static final double DIVERGENCE_THRESHOLD = 1e12;
    /** 最小变量值 / Minimum variable value */
    private static final double MIN_VARIABLE_VALUE = 1e-12;
    /** 分数到边界安全因子 / Fraction-to-boundary safety factor */
    private static final double STEP_FRACTION = 0.995;
    /** 中心路径参数 sigma（mu = sigma * gap / totalVars）/ Centering parameter */
    private static final double SIGMA = 0.2;
    /** 初始变量值 / Initial variable value */
    private static final double INITIAL_VARIABLE_VALUE = 1e-1;

    public InteriorPointQpSolver() {
    }

    public InteriorPointQpSolver(double tolerance, int maxIterations) {
        this.tolerance = tolerance;
        this.maxIterations = maxIterations;
    }

    public InteriorPointQpSolver withVerbose(boolean verbose) {
        this.verbose = verbose;
        return this;
    }

    @Override
    public OptResult solve(IMatrix Q, IVector c, IMatrix A_ub, IVector b_ub,
                          IMatrix A_eq, IVector b_eq, IVector initX) {
        long startTime = System.currentTimeMillis();

        Objects.requireNonNull(Q, "Q矩阵不能为null");
        Objects.requireNonNull(c, "c向量不能为null");

        int n = c.length();
        int numIneq = (A_ub != null) ? A_ub.rows() : 0;
        int numEq = (A_eq != null) ? A_eq.rows() : 0;

        // 如果无约束，使用线性系统直接求解
        if (numIneq == 0 && numEq == 0) {
            return solveUnconstrained(Q, c, initX, startTime);
        }

        // 不得对原始 A_ub/b_ub 做 processNegativeBUb：把 a'x <= b 两边乘 -1 仍保留 <=
        // 会得到 -a'x <= -b 即 a'x >= b，半空间方向翻转（仅在 convertUbEqToEqConstraits
        // 的松弛后等式行上才是安全的）。松弛 s = b - A x 对 b < 0 同样成立，
        // buildInitialPoint 已用 Math.max(INITIAL_VARIABLE_VALUE, s) 强制正松弛。
        // Do NOT sign-flip raw inequality rows: negating a'x <= b while keeping <=
        // inverts the half-space. Slack s = b - A x is valid for b < 0.

        // 扩展变量：原始变量 x + 松弛变量 s（A_ub x + s = b_ub, s >= 0）
        int totalVars = n + numIneq;

        IMatrix Q_ext = buildExtendedQ(Q, n, numIneq);
        IVector c_ext = buildExtendedC(c, n, numIneq);

        // 全部约束统一为等式：A_all [x;s] = b_all
        IMatrix A_all = buildAllEqualities(A_ub, A_eq, n, numIneq);
        IVector b_all = buildAllRhs(b_ub, b_eq);
        int m = (A_all != null) ? A_all.rows() : 0;

        // 初始化：严格正的 x、z；y = 0
        IVector xExt = buildInitialPoint(initX, A_ub, b_ub, totalVars, n);
        IVector y = Linalg.zeros(m);
        IVector z = Linalg.ones(totalVars);

        double mu = mu0;
        boolean converged = false;
        String convergenceReason = "";
        int iterations = 0;

        IVector r_p = null;
        IVector r_d = null;
        double gap = Double.NaN;

        for (int iter = 0; iter < maxIterations; iter++) {
            iterations++;

            // KKT 残差（全部约束行统一参与）
            r_p = b_all.sub(A_all.mmul(xExt));
            IVector qx = Q_ext.mmul(xExt);
            IVector aty = A_all.transpose().mmul(y);
            r_d = c_ext.add(qx).sub(aty).sub(z);
            gap = xExt.innerProductValue(z);

            double primalError = infNorm(r_p);
            double dualError = infNorm(r_d);

            if (verbose) {
                double obj = computeObjective(Q, c, extractFirstN(xExt, n));
                log.info(String.format("Iter %3d: |r_p|=%.2e |r_d|=%.2e gap=%.2e obj=%.6f",
                        iter, primalError, dualError, gap, obj));
            }

            if (primalError < tolerance && dualError < tolerance && gap < tolerance) {
                converged = true;
                convergenceReason = "原始-对偶残差均收敛";
                break;
            }

            if (!Double.isFinite(gap) || !Double.isFinite(primalError) || !Double.isFinite(dualError)) {
                // 数值崩溃（例如非凸 Q，H 不正定）：诚实报告未收敛，不抛出以免拖垮调用方
                // Numerical breakdown (e.g. non-convex Q with indefinite H): report
                // non-convergence honestly instead of throwing.
                log.warn("Interior point QP numerical breakdown at iteration {}: |r_p|={}, |r_d|={}, gap={}",
                        iter, primalError, dualError, gap);
                convergenceReason = "数值崩溃（H 可能非正定）/ Numerical breakdown (H may be indefinite)";
                converged = false;
                break;
            }
            if (infNorm(xExt) > DIVERGENCE_THRESHOLD) {
                log.warn("Interior point QP diverged: |x|_inf={}, gap={}, iteration={}",
                        infNorm(xExt), gap, iter);
                throw new IllegalStateException(
                        "内点法检测到问题无界或数值发散：|x|_inf=" + infNorm(xExt) + ", gap=" + gap
                                + " / Interior point QP detected unbounded or diverging iterate");
            }

            // 牛顿步：完整 KKT 系统（含全部约束行的乘子）
            // [H  -A'] [dx]   [g ]     H = Q + diag(z/x)
            // [A   0 ] [dy] = [r_p]
            if (adaptiveMu) {
                mu = Math.max(1e-12, SIGMA * gap / totalVars);
            }
            IVector r_c = IVector.ones(totalVars).multiplyByScalar(mu).sub(xExt.multiply(z));
            IVector g = r_d.multiplyByScalar(-1.0).add(r_c.divide(xExt));

            IVector[] step = solveKkt(Q_ext, A_all, xExt, z, g, r_c, r_p);
            IVector dx = step[0];
            IVector dy = step[1];
            IVector dz = step[2];

            double alphaX = fractionToBoundary(xExt, dx);
            double alphaZ = fractionToBoundary(z, dz);
            double alpha = STEP_FRACTION * Math.min(alphaX, alphaZ);
            if (alpha < 1e-12) {
                alpha = 1e-12;
            }

            xExt = enforcePositive(xExt.add(dx.multiplyByScalar(alpha)));
            y = y.add(dy.multiplyByScalar(alpha));
            z = enforcePositive(z.add(dz.multiplyByScalar(alpha)));
        }

        if (!converged) {
            convergenceReason = String.format("达到最大迭代次数%d", iterations);
            log.warn("Interior point QP did not converge: |r_p|_inf={}, |r_d|_inf={}, gap={}, iterations={}",
                    r_p != null ? infNorm(r_p) : Double.NaN,
                    r_d != null ? infNorm(r_d) : Double.NaN,
                    gap, iterations);
        }

        // 提取原始变量
        IVector x = extractFirstN(xExt, n);
        double optimalValue = computeObjective(Q, c, x);
        double constraintViolation = computeConstraintViolation(A_ub, b_ub, A_eq, b_eq, x);

        // WHY 1e-4 not KKT tolerance=1e-8: post-hoc gate on the ORIGINAL constraint
        // system after slack elimination — deliberately looser than the solve tolerance.
        if (constraintViolation > 1e-4) {
            log.warn("Interior point QP final point violates constraints: maxViolation={}, x={}",
                    constraintViolation, x);
            converged = false;
        }

        return new OptResult.Builder(optimalValue, x)
                .converged(converged)
                .convergenceReason(convergenceReason)
                .iterations(iterations)
                .executionTimeMs(System.currentTimeMillis() - startTime)
                .constraintViolation(constraintViolation)
                .build();
    }

    /**
     * 求解无约束凸QP
     * 使用Q.solve()可自动路由到HPC优化路径
     */
    private OptResult solveUnconstrained(IMatrix Q, IVector c, IVector initX, long startTime) {
        IVector negC = c.multiplyByScalar(-1.0);
        IVector xOpt = Q.solve(negC);
        double optimalValue = computeObjective(Q, c, xOpt);

        return new OptResult.Builder(optimalValue, xOpt)
                .converged(true)
                .convergenceReason("线性系统求解完成")
                .iterations(1)
                .executionTimeMs(System.currentTimeMillis() - startTime)
                .build();
    }

    /**
     * 构建扩展Q矩阵（松弛变量不在目标中，对应块为 0）
     */
    private IMatrix buildExtendedQ(IMatrix Q, int n, int numIneq) {
        int total = n + numIneq;
        double[][] data = new double[total][total];

        // 复制Q到左上角（结构块装配）
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                data[i][j] = ((Number) Q.get(i, j)).doubleValue();
            }
        }
        // 松弛变量块为 0：s 不出现在目标函数中
        return Linalg.matrix(data);
    }

    /**
     * 构建扩展c向量（松弛变量系数为 0）
     */
    private IVector buildExtendedC(IVector c, int n, int numIneq) {
        int total = n + numIneq;
        double[] data = new double[total];

        for (int i = 0; i < n; i++) {
            data[i] = ((Number) c.get(i)).doubleValue();
        }

        return Linalg.vector(data);
    }

    /**
     * 全部约束统一为等式行：[A_ub | I] 与 [A_eq | 0] 纵向拼接。
     */
    private IMatrix buildAllEqualities(IMatrix A_ub, IMatrix A_eq, int n, int numIneq) {
        int total = n + numIneq;
        IMatrix ubPart = null;
        IMatrix eqPart = null;

        if (A_ub != null && numIneq > 0) {
            double[][] data = new double[numIneq][total];
            for (int i = 0; i < numIneq; i++) {
                for (int j = 0; j < n; j++) {
                    data[i][j] = ((Number) A_ub.get(i, j)).doubleValue();
                }
                data[i][n + i] = 1.0;
            }
            ubPart = Linalg.matrix(data);
        }
        if (A_eq != null) {
            int m = A_eq.rows();
            double[][] data = new double[m][total];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < n; j++) {
                    data[i][j] = ((Number) A_eq.get(i, j)).doubleValue();
                }
            }
            eqPart = Linalg.matrix(data);
        }

        if (ubPart == null) {
            return eqPart;
        }
        if (eqPart == null) {
            return ubPart;
        }
        return eqPart.vstack(ubPart);
    }

    private IVector buildAllRhs(IVector b_ub, IVector b_eq) {
        if (b_ub == null) {
            return b_eq;
        }
        if (b_eq == null) {
            return b_ub;
        }
        return b_eq.concat(b_ub);
    }

    private IVector buildInitialPoint(IVector initX, IMatrix A_ub, IVector b_ub, int totalVars, int n) {
        IVector xExt;
        if (initX != null && initX.length() > 0) {
            double[] vals = new double[totalVars];
            int copy = Math.min(initX.length(), totalVars);
            for (int i = 0; i < copy; i++) {
                vals[i] = ((Number) initX.get(i)).doubleValue();
            }
            if (totalVars > n && A_ub != null && b_ub != null) {
                IVector ax = A_ub.mmul(initX.slice(0, n));
                for (int r = 0; r < totalVars - n; r++) {
                    double s = ((Number) b_ub.get(r)).doubleValue() - ((Number) ax.get(r)).doubleValue();
                    vals[n + r] = Math.max(INITIAL_VARIABLE_VALUE, s);
                }
            }
            xExt = Linalg.vector(vals);
        } else {
            xExt = Linalg.ones(totalVars);
        }
        return enforcePositive(xExt);
    }

    /**
     * 求解完整 KKT 牛顿系统。
     * H = Q + diag(z/x)（正定：z/x &gt; 0）；Schur 补 S = A H^{-1} A'。
     */
    private IVector[] solveKkt(IMatrix Q, IMatrix A, IVector x, IVector z, IVector g, IVector r_c, IVector r_p) {
        int total = x.length();
        // H = Q + diag(z/x)
        IMatrix H = Q.copy();
        IVector zx = z.divide(x);
        for (int i = 0; i < total; i++) {
            H.set(i, i, ((Number) H.get(i, i)).doubleValue() + ((Number) zx.get(i)).doubleValue());
        }

        IMatrix At = A.transpose();

        // H^{-1} A' 与 H^{-1} g（IMatrix 多右端求解）
        IMatrix HinvAt = H.solve(At);
        IVector HinvG = H.solve(g);

        // S = A * H^{-1} * A'
        IMatrix S = A.mmul(HinvAt);
        IVector rhs = r_p.sub(A.mmul(HinvG));

        IVector dy;
        try {
            dy = S.solve(rhs);
        } catch (RuntimeException singular) {
            // 冗余约束行导致 S 奇异：阻尼后重试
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
                        "内点法 KKT 系统奇异（阻尼后仍不可解）/ Singular KKT system in interior point QP: "
                                + stillSingular.getMessage(), stillSingular);
            }
        }

        // dx = H^{-1} (A' dy + g)
        IVector dx = HinvAt.mmul(dy).add(HinvG);

        // dz = (r_c - Z dx) / X
        IVector dz = r_c.sub(z.multiply(dx)).divide(x);

        return new IVector[]{dx, dy, dz};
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

    /**
     * 计算目标函数值
     */
    private double computeObjective(IMatrix Q, IVector c, IVector x) {
        IVector qx = Q.mmul(x);
        double xqx = x.dotValue(qx);
        double cx = c.dotValue(x);
        return 0.5 * xqx + cx;
    }

    /**
     * 计算约束违反度
     */
    private double computeConstraintViolation(IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector x) {
        double maxViolation = 0.0;
        if (A_ub != null && b_ub != null) {
            IVector residual = A_ub.mmul(x).sub(b_ub);
            for (int i = 0; i < residual.length(); i++) {
                double violation = ((Number) residual.get(i)).doubleValue();
                maxViolation = Math.max(maxViolation, violation);
            }
        }
        if (A_eq != null && b_eq != null) {
            IVector residual = A_eq.mmul(x).sub(b_eq);
            for (int i = 0; i < residual.length(); i++) {
                double violation = Math.abs(((Number) residual.get(i)).doubleValue());
                maxViolation = Math.max(maxViolation, violation);
            }
        }
        for (int i = 0; i < x.length(); i++) {
            maxViolation = Math.max(maxViolation, -((Number) x.get(i)).doubleValue());
        }
        return maxViolation;
    }

    /**
     * 提取向量前n个元素
     */
    private IVector extractFirstN(IVector v, int n) {
        double[] data = new double[n];
        for (int i = 0; i < n; i++) {
            data[i] = ((Number) v.get(i)).doubleValue();
        }
        return Linalg.vector(data);
    }
}
