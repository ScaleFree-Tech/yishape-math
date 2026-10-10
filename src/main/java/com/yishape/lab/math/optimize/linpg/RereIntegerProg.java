package com.yishape.lab.math.optimize.linpg;

import com.yishape.lab.util.YishapeLogger;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.linpg.simplex.RereSimplexLinProgSolver;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.util.Tuple3;

import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * 整数规划求解器，基于分支定界法（Branch and Bound）
 * Integer Programming Solver Using Branch and Bound Method
 *
 * <p>该求解器使用分支定界法求解整数规划和混合整数规划问题。
 * 支持设置整数变量、0-1变量（二进制变量），通过迭代地求解线性规划松弛问题
 * 并进行分支、剪枝操作来找到全局最优解。
 * This solver uses branch and bound method to solve integer programming and mixed-integer
 * programming problems. It supports setting integer variables and binary (0-1) variables,
 * iteratively solving LP relaxation problems and performing branching and pruning operations
 * to find the global optimal solution.</p>
 *
 * <h3>算法描述 / Algorithm Description:</h3>
 * <pre>
 * 1. 求解线性规划松弛问题 / Solve LP relaxation problem
 * 2. 如果解满足整数约束，返回最优解 / If solution satisfies integer constraints, return optimal solution
 * 3. 选择一个非整数变量进行分支 / Select a non-integer variable for branching
 * 4. 创建两个子问题（上下界约束）/ Create two subproblems (upper and lower bound constraints)
 * 5. 剪枝：下界大于当前最优值或子问题不可行 / Pruning: lower bound exceeds current best or subproblem infeasible
 * 6. 重复步骤1-5直到队列为空或达到最大迭代 / Repeat steps 1-5 until queue is empty or max iterations reached
 * </pre>
 *
 * <h3>特点 / Features:</h3>
 * <ul>
 *   <li>支持纯整数规划和混合整数规划 / Support for pure integer and mixed-integer programming</li>
 *   <li>使用缓存避免重复求解相同子问题 / Use caching to avoid solving identical subproblems</li>
 *   <li>支持热启动：可以使用初始可行解加速搜索 / Support for warm start: can use initial feasible solution to accelerate search</li>
 *   <li>多种分支策略：强分支、价值密度分支等 / Multiple branching strategies: strong branching, value density branching, etc.</li>
 *   <li>支持切割平面生成以加速收敛 / Support for cutting plane generation to accelerate convergence</li>
 * </ul>
 *
 * @author lteb2
 * @see IIntegerProg
 * @see ILinProgSolver
 */
public class RereIntegerProg implements IIntegerProg {

    private static final YishapeLogger log = YishapeLogger.getLogger(RereIntegerProg.class);


    // 默认参数 / Default parameters
    private static final double DEFAULT_TOLERANCE = 1e-6;
    private static final int DEFAULT_MAX_ITERATIONS = 5000;
    private static final double INFINITY = Double.POSITIVE_INFINITY;

    // 数值精度常量 / Numerical precision constants
    private static final double INTEGER_TOLERANCE = 1e-8;  // 整数判断容差 / Integer tolerance
    private static final double BINARY_TOLERANCE = 1e-8;   // 二进制判断容差 / Binary tolerance
    private static final double BOUND_TOLERANCE = 1e-10;   // 边界检查容差 / Bound tolerance
    private static final double MIN_GAP_TOLERANCE = 1e-12; // 最小间隙容差 / Minimum gap tolerance

    /**
     * 分支定界结果内部类
     * Branch and Bound Result Inner Class
     *
     * <p>用于携带分支定界算法执行结果和是否达到最大迭代次数的信息。
     * Used to carry the execution result of branch and bound algorithm and whether
     * maximum iterations were reached.</p>
     */
    private static class BranchAndBoundResult {

        final Tuple2<Double, IVector> solution;
        final boolean maxIterationsReached;

        /**
         * 构造函数
         * Constructor
         *
         * @param solution 最优解（值，解向量）/ Optimal solution (value, solution vector)
         * @param maxIterationsReached 是否达到最大迭代次数 / Whether max iterations reached
         */
        BranchAndBoundResult(Tuple2<Double, IVector> solution, boolean maxIterationsReached) {
            this.solution = solution;
            this.maxIterationsReached = maxIterationsReached;
        }
    }

    // 线性规划基求解器 / Linear programming base solver
    private ILinProgSolver baseSolver;

    // 整数变量索引集合 / Integer variable index set
    private Set<Integer> integerVariables;

    // 0-1变量索引集合 / Binary variable index set
    private Set<Integer> binaryVariables;

    // 算法参数 / Algorithm parameters
    private double tolerance = DEFAULT_TOLERANCE;
    private int maxIterations = DEFAULT_MAX_ITERATIONS;
    private boolean verbose = false;

    // 性能优化参数 / Performance optimization parameters
    private double gapTolerance = 1e-3;  // 最优性间隙容忍度（更保守的默认值）/ Optimality gap tolerance (more conservative default)
    private int maxDepth = 50;           // 最大搜索深度 / Maximum search depth
    private IVector globalInitX = null;

    // 启发式参数：用于指导分支变量选择 / Heuristic parameters: for guiding branch variable selection
    private IVector objectiveCoefficients = null;  // 目标函数系数（用于价值密度启发）/ Objective coefficients (for value density heuristic)
    private IMatrix constraintMatrix = null;       // 约束矩阵（用于权重计算）/ Constraint matrix (for weight calculation)

    /** 分支节点创建序号；每次 branchAndBound 重置，避免跨实例 static 计数导致队列次序不稳 */
    private final AtomicInteger branchNodeIdSeq = new AtomicInteger(0);

    /**
     * 设置全局初始点，用于热启动
     * Set global initial point for warm start
     *
     * @param initX 初始点向量 / Initial point vector
     */
    public void setInitialX(IVector initX) {
        this.globalInitX = initX;
    }

    // 添加缓存相关字段 / Add cache related fields
    private Map<String, OptResult> lpResultCache = new HashMap<>();
    private Map<Integer, Tuple2<Double, Double>> cachedBinaryBounds = new HashMap<>();
    private int cacheHits = 0;
    private int cacheMisses = 0;

    /**
     * 默认构造函数，使用单纯形法求解器作为基求解器
     * Default constructor using simplex solver as base solver
     */
    public RereIntegerProg() {
        this(new RereSimplexLinProgSolver());
    }

    /**
     * 构造函数，指定线性规划求解器
     * Constructor with specified linear programming solver
     *
     * @param baseSolver 线性规划求解器，必须实现 ILinProgSolver 接口 / Linear programming solver implementing ILinProgSolver
     * @throws IllegalArgumentException 如果 baseSolver 为 null / If baseSolver is null
     */
    public RereIntegerProg(ILinProgSolver baseSolver) {
        this.baseSolver = baseSolver;
        this.integerVariables = new HashSet<>();
        this.binaryVariables = new HashSet<>();
    }

    /**
     * 设置指定索引的变量为整数变量
     * Set variable at specified index as integer variable
     *
     * @param variableIndex 变量索引，从0开始计数 / Variable index, 0-based
     * @throws IllegalArgumentException 如果变量索引为负数 / If variable index is negative
     */
    public void setIntegerVariable(int variableIndex) {
        if (variableIndex < 0) {
            throw new IllegalArgumentException("Variable index must be non-negative: " + variableIndex);
        }
        integerVariables.add(variableIndex);
    }

    /**
     * 设置指定索引的变量为0-1变量（二进制变量）
     * Set variable at specified index as binary (0-1) variable
     *
     * <p>0-1变量自动也被标记为整数变量。
     * Binary variables are automatically marked as integer variables.</p>
     *
     * @param variableIndex 变量索引，从0开始计数 / Variable index, 0-based
     * @throws IllegalArgumentException 如果变量索引为负数 / If variable index is negative
     */
    public void setBinaryVariable(int variableIndex) {
        if (variableIndex < 0) {
            throw new IllegalArgumentException("Variable index must be non-negative: " + variableIndex);
        }
        binaryVariables.add(variableIndex);
        // 0-1变量也是整数变量 / Binary variables are also integer variables
        integerVariables.add(variableIndex);
    }

    /**
     * 批量添加整数变量
     * Add multiple integer variables at once
     *
     * @param variableIndices 变量索引数组 / Array of variable indices
     * @throws IllegalArgumentException 如果任何变量索引为负数 / If any variable index is negative
     */
    public void addIntegerVariables(int... variableIndices) {
        for (int index : variableIndices) {
            if (index < 0) {
                throw new IllegalArgumentException("Variable index must be non-negative: " + index);
            }
            integerVariables.add(index);
        }
    }

    /**
     * 批量添加0-1变量（二进制变量）
     * Add multiple binary (0-1) variables at once
     *
     * @param variableIndices 变量索引数组 / Array of variable indices
     * @throws IllegalArgumentException 如果任何变量索引为负数 / If any variable index is negative
     */
    public void addBinaryVariables(int... variableIndices) {
        for (int index : variableIndices) {
            setBinaryVariable(index); // setBinaryVariable已经包含了验证 / setBinaryVariable already includes validation
        }
    }

    /**
     * 设置所有变量为整数变量（内部方法）
     * Set all variables as integer variables (internal method)
     *
     * @param numVariables 变量总数 / Total number of variables
     */
    private void setAllVariablesInteger(int numVariables) {
        integerVariables.clear();
        binaryVariables.clear();
        for (int i = 0; i < numVariables; i++) {
            integerVariables.add(i);
        }
    }

    /**
     * 设置所有变量为0-1变量（二进制变量）（内部方法）
     * Set all variables as binary variables (internal method)
     *
     * @param numVariables 变量总数 / Total number of variables
     */
    private void setAllVariablesBinary(int numVariables) {
        integerVariables.clear();
        binaryVariables.clear();
        for (int i = 0; i < numVariables; i++) {
            binaryVariables.add(i);
            integerVariables.add(i);
        }
    }

    /**
     * 设置所有变量为整数变量，优化时能够自动识别所有整数变量
     * Set all variables as integer variables for automatic identification during optimization
     *
     * <p>此方法设置一个标记，在调用 solve() 方法时会根据变量数量
     * 自动将所有变量设置为整数变量。
     * This method sets a flag so that when solve() is called, all variables
     * will be automatically set as integer variables based on variable count.</p>
     */
    @Override
    public void setAllVariablesInteger() {
        // Record intent to set all variables as integer without throwing exception
        // Will be applied during solve() when variable count is known
        this.allVariablesInteger = true;
        this.allVariablesBinary = false; // Reset binary flag if set
    }

    /**
     * 设置所有变量为0-1变量（二进制变量），优化时自动识别所有0-1变量
     * Set all variables as binary (0-1) variables for automatic identification during optimization
     *
     * <p>此方法设置一个标记，在调用 solve() 方法时会根据变量数量
     * 自动将所有变量设置为0-1变量。
     * This method sets a flag so that when solve() is called, all variables
     * will be automatically set as binary variables based on variable count.</p>
     */
    @Override
    public void setAllVariablesBinary() {
        // Record intent to set all variables as binary without throwing exception
        // Will be applied during solve() when variable count is known
        this.allVariablesBinary = true;
        this.allVariablesInteger = false; // Reset integer flag if set
    }

    // Flags to indicate if all variables should be integer or binary
    private boolean allVariablesInteger = false;
    private boolean allVariablesBinary = false;

    /**
     * 在已知变量个数后，将 {@link #setAllVariablesInteger()} / {@link #setAllVariablesBinary()} 的延迟意图落到具体索引集合
     *（与 {@link #solveWithNonNegativeEqualConstraints} 内逻辑一致）。
     */
    protected void ensureDeferredIntegerFlagsApplied(int variableCount) {
        if (allVariablesInteger && integerVariables.isEmpty() && binaryVariables.isEmpty()) {
            setAllVariablesInteger(variableCount);
        } else if (allVariablesBinary && binaryVariables.isEmpty()) {
            setAllVariablesBinary(variableCount);
        }
    }

    /**
     * 填充混合整数标记供 HiGHS 原生接口使用：{@code flags[j] == 0} 连续，{@code 1} 非负整数，{@code 2} 为 0-1；
     * 二进制标记覆盖同一列上的普通整数标记。
     */
    protected void fillMixedIntegerIntegralityFlags(int n, int[] flags) {
        if (flags == null || flags.length < n) {
            throw new IllegalArgumentException("flags must be non-null and length >= n");
        }
        ensureDeferredIntegerFlagsApplied(n);
        Arrays.fill(flags, 0);
        for (int j : integerVariables) {
            if (j >= 0 && j < n) {
                flags[j] = 1;
            }
        }
        for (int j : binaryVariables) {
            if (j >= 0 && j < n) {
                flags[j] = 2;
            }
        }
    }

    // Store the constraint matrix dimensions for variable count inference
    private int constraintVariableCount = -1;

    // Method to set constraint variable count
    private void setConstraintVariableCount(IVector c) {
        this.constraintVariableCount = c.length();
    }

    // 保存原始变量数量，用于在扩展目标函数向量后正确提取解 / Save original variable count for correctly extracting solution after extending objective vector
    private int originalVariableCount = -1;

    /**
     * {@link #solve} 在做松弛扩展前的用户变量数，供 {@link #solveWithNonNegativeEqualConstraints} 消费后复位。
     * 延迟整数意图（{@link #setAllVariablesInteger()} / {@link #setAllVariablesBinary()}）只能落到这些变量上，
     * 不能落到 {@link LinProgUtil#convertUbEqToEqConstraits} 追加的松弛变量——否则预算松弛被逼成 0/1，
     * 问题被误判为不可行。
     */
    private int pendingUserVariableCount = -1;

    // 临时保存变量数量，用于在未解决问题前设置所有变量为二进制 / Temporarily save variable count for setting all variables as binary before problem is solved
    private int tempVariableCount = -1;

    /**
     * 设置变量数量，用于在未解决问题前设置所有变量为整数或二进制
     * Set variable count for setting all variables as integer or binary before problem is solved
     *
     * @param variableCount 变量数量，必须大于0 / Number of variables, must be greater than 0
     * @throws IllegalArgumentException 如果变量数量不大于0 / If variable count is not greater than 0
     */
    public void setVariableCount(int variableCount) {
        if (variableCount <= 0) {
            throw new IllegalArgumentException("Variable count must be positive");
        }
        this.tempVariableCount = variableCount;
        // 立刻把延迟整数意图落到已声明的变量数上。若等到 solve() 再落，
        // 届时 c 已被 convertUbEqToEqConstraits 扩展，松弛变量会被一并标成整数/0-1。
        this.originalVariableCount = variableCount;
        this.pendingUserVariableCount = variableCount;
        ensureDeferredIntegerFlagsApplied(variableCount);
    }

    /**
     * 设置收敛容差
     * Set convergence tolerance
     *
     * @param tolerance 容差值，必须大于0 / Tolerance value, must be greater than 0
     */
    public void setTolerance(double tolerance) {
        this.tolerance = tolerance;
    }

    /**
     * 设置最大迭代次数
     * Set maximum iterations
     *
     * @param maxIterations 最大迭代次数，必须大于0 / Maximum iterations, must be greater than 0
     */
    public void setMaxIterations(int maxIterations) {
        this.maxIterations = maxIterations;
    }

    /**
     * 设置是否输出详细信息
     * Set verbose mode
     *
     * @param verbose 是否详细输出 / Whether to output detailed information
     */
    public void setVerbose(boolean verbose) {
        this.verbose = verbose;
    }

    /**
     * 检查是否启用详细输出模式
     * Check if verbose mode is enabled
     *
     * @return 是否启用详细输出 / Whether verbose output is enabled
     */
    public boolean isVerbose() {
        return verbose;
    }

    /**
     * 设置最优性间隙容忍度
     * Set optimality gap tolerance
     *
     * <p>最优性间隙用于剪枝判断：当当前下界与最优值的差小于间隙容忍度时，
     * 可以认为找到了足够好的解。
     * The optimality gap is used for pruning judgment: when the difference between
     * the current lower bound and the best value is less than the gap tolerance,
     * the solution can be considered good enough.</p>
     *
     * @param gapTolerance 间隙容忍度，必须大于等于最小间隙容差 / Gap tolerance, must be greater than or equal to minimum gap tolerance
     */
    public void setGapTolerance(double gapTolerance) {
        this.gapTolerance = Math.max(gapTolerance, MIN_GAP_TOLERANCE);
    }

    /**
     * 设置最大搜索深度
     * Set maximum search depth
     *
     * <p>最大搜索深度限制分支定界树的深度，防止过深的搜索。
     * Maximum search depth limits the depth of the branch and bound tree to prevent
     * overly deep searches.</p>
     *
     * @param maxDepth 最大深度，必须大于等于1 / Maximum depth, must be greater than or equal to 1
     */
    public void setMaxDepth(int maxDepth) {
        this.maxDepth = Math.max(maxDepth, 1);
    }

    /**
     * 使用非负约束和等式约束求解整数规划问题
     * Solve Integer Programming Problem with Non-negative and Equality Constraints
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param initX 初始点（热启动点，可选）/ Initial point (warm start point, optional)
     * @return 优化结果，包含最优解和收敛信息 / Optimization result containing optimal solution and convergence info
     */
    @Override
    public OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq, IVector initX) {
        // 记录开始时间
        long startTime = System.currentTimeMillis();

        // 清理缓存以避免旧问题的缓存影响新问题
        clearCache();

        // 存储问题上下文用于启发式算法
        this.objectiveCoefficients = c;
        this.constraintMatrix = A_eq;

        // 预处理：紧缩变量边界和分析问题结构
        preprocessProblem(c, A_eq, b_eq);

        // 保存原始变量数量：
        // 外层 solve() 已按「未扩展的用户变量数」设定了 pendingUserVariableCount 时必须保留，
        // 否则 convertUbEqToEqConstraits 生成的松弛变量会被当成原始变量，
        // 并被延迟整数意图标成整数/0-1（预算松弛被逼成 0/1 → 问题误判不可行 → Infinity）。
        if (pendingUserVariableCount > 0 && pendingUserVariableCount <= c.length()) {
            originalVariableCount = pendingUserVariableCount;
        } else {
            originalVariableCount = c.length();
        }
        pendingUserVariableCount = -1;

        ensureDeferredIntegerFlagsApplied(originalVariableCount);

        // 如果没有整数变量，直接使用线性规划求解器
        if (integerVariables.isEmpty()) {
            var result = baseSolver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq, initX);
            // 如果需要，提取原始变量解
            if (result != null && originalVariableCount > 0 && result.getOptimalPoint().length() > originalVariableCount) {
                IVector originalSolution = result.getOptimalPoint().slice(0, originalVariableCount);
                return new OptResult(result.getOptimalValue(), originalSolution);
            }
            return result;
        }

        // 使用分支定界算法求解
        BranchAndBoundResult branchResult = branchAndBound(c, A_eq, b_eq, initX);
        Tuple2<Double, IVector> result = branchResult.solution;

        // 计算执行时间
        long executionTime = System.currentTimeMillis() - startTime;

        // 如果需要，提取原始变量解
        if (result != null && originalVariableCount > 0 && result.getSecond().length() > originalVariableCount) {
            IVector originalSolution = result.getSecond().slice(0, originalVariableCount);
            // 使用完整构造函数设置所有参数
            OptResult optResult = new OptResult.Builder(result.getFirst(), originalSolution)
                    .converged(!branchResult.maxIterationsReached)
                    .convergenceReason(branchResult.maxIterationsReached
                            ? "Maximum iterations reached"
                            : "Optimal integer solution found")
                    .iterations(branchResult.maxIterationsReached ? maxIterations : 0) // Use 0 for actual convergence
                    .maxIterations(maxIterations)
                    .executionTimeMs(executionTime)
                    .build();
            return optResult;
        }

        // 处理null结果的情况
        if (result == null) {
            // 创建一个默认解（可以是初始解或当前最佳解）
            IVector defaultSolution = IVector.zeros(originalVariableCount);

            // 构建丰富的OptResult，表示未收敛
            OptResult.Builder builder = new OptResult.Builder(Double.POSITIVE_INFINITY, defaultSolution)
                    .converged(false)
                    .convergenceReason(branchResult.maxIterationsReached
                            ? "Maximum iterations reached"
                            : "No feasible integer solution found")
                    .iterations(maxIterations) // Use maxIterations for iterations when max iterations reached
                    .maxIterations(maxIterations)
                    .executionTimeMs(executionTime)
                    .functionEvaluations(0);

            return builder.build();
        }

        // 处理非null结果的情况
        // 使用完整构造函数设置所有参数
        OptResult optResult = new OptResult.Builder(result.getFirst(), result.getSecond())
                .converged(!branchResult.maxIterationsReached)
                .convergenceReason(branchResult.maxIterationsReached
                        ? "Maximum iterations reached"
                        : "Optimal integer solution found")
                .iterations(branchResult.maxIterationsReached ? maxIterations : 0) // Use 0 for actual convergence
                .maxIterations(maxIterations)
                .executionTimeMs(executionTime)
                .build();

        return optResult;
    }

    /**
     * 使用非负约束和等式约束求解整数规划问题（无初始点版本）
     * Solve Integer Programming Problem with Non-negative and Equality Constraints (without initial point)
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @return 优化结果 / Optimization result
     */
    @Override
    public OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq) {
        IVector init = (this.globalInitX != null && this.globalInitX.length() == c.length())
                ? this.globalInitX
                : Linalg.ones(c.length());
        return this.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq, init);
    }

    /**
     * 分支定界算法核心实现（无初始点版本）
     * Branch and Bound Algorithm Core Implementation (without initial point version)
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @return 分支定界结果 / Branch and bound result
     */
    private BranchAndBoundResult branchAndBound(IVector c, IMatrix A_eq, IVector b_eq) {
        return branchAndBound(c, A_eq, b_eq, null);
    }

    /**
     * 分支定界算法核心实现
     * Branch and Bound Algorithm Core Implementation
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param initX 初始点（可选）/ Initial point (optional)
     * @return 分支定界结果 / Branch and bound result
     */
    private BranchAndBoundResult branchAndBound(IVector c, IMatrix A_eq, IVector b_eq, IVector initX) {
        branchNodeIdSeq.set(0);
        // 初始化最优解
        double bestObjectiveValue = INFINITY;
        IVector bestSolution = null;

        // 使用热启动向量作为初始incumbent（若可行）
        if (initX != null) {
            boolean feasibleInit = true;
            // 检查0-1变量可行性
            for (int idx : binaryVariables) {
                if (idx < initX.length()) {
                    double v = (Double) initX.get(idx);
                    if (v < -BINARY_TOLERANCE || v > 1 + BINARY_TOLERANCE) {
                        feasibleInit = false;
                        break;
                    }
                    if (Math.abs(v) > BINARY_TOLERANCE && Math.abs(v - 1) > BINARY_TOLERANCE) {
                        feasibleInit = false;
                        break;
                    }
                }
            }
            // 检查不等式约束 A_ub x <= b_ub 可行性
            if (feasibleInit && originalAUbRef != null && originalBUbRef != null) {
                IVector initXForUb = initX;
                int ubCols = originalAUbRef.cols();
                if (initXForUb.length() != ubCols) {
                    // 使用原始变量部分与A_ub维度匹配
                    initXForUb = initXForUb.slice(0, ubCols);
                }
                IVector Ax = originalAUbRef.mmul(initXForUb);
                for (int r = 0; r < Ax.length(); r++) {
                    double lhs = (Double) Ax.get(r);
                    double rhs = (Double) originalBUbRef.get(r);
                    if (lhs > rhs + BOUND_TOLERANCE) {
                        feasibleInit = false;
                        break;
                    }
                }
            }
            // 热启动必须满足等式 A_eq x = b_eq（默认 ones 向量常不可行，不可当作 incumbent）
            if (feasibleInit && A_eq != null && b_eq != null && A_eq.rows() > 0) {
                int eqCols = A_eq.cols();
                if (initX.length() < eqCols) {
                    feasibleInit = false;
                } else {
                    IVector initForEq = initX.slice(0, eqCols);
                    IVector ax = A_eq.mmul(initForEq);
                    for (int r = 0; r < ax.length(); r++) {
                        double lhs = (Double) ax.get(r);
                        double rhs = (Double) b_eq.get(r);
                        if (Math.abs(lhs - rhs) > tolerance * Math.max(1.0, Math.abs(rhs))) {
                            feasibleInit = false;
                            break;
                        }
                    }
                }
            }
            if (feasibleInit) {
                bestObjectiveValue = c.innerProductValue(initX);
                bestSolution = initX.copy();
                if (verbose) {
                    log.debug("采用热启动初始可行整数解，目标值 = " + String.format("%.2f", bestObjectiveValue));
                }
            }
        }
        // 使用优先队列存储分支节点，采用高级的多维度节点评分策略
        // 优先级考虑：1）LP间隙估计 2）节点质量评分 3）分数变量分布 4）搜索深度
        final double currentBestValue = bestObjectiveValue; // 为了在lambda中使用
        PriorityQueue<BranchNode> nodeQueue = new PriorityQueue<>((node1, node2) -> {
            // 计算节点的综合评分
            double score1 = calculateNodeScore(node1, currentBestValue);
            double score2 = calculateNodeScore(node2, currentBestValue);

            // 高评分的节点优先
            int scoreComparison = Double.compare(score2, score1); // 逆序，高分优先
            if (scoreComparison != 0) {
                return scoreComparison;
            }

            // 如果评分相近，优先选择下界更好的节点
            int boundComparison = Double.compare(node1.lowerBound, node2.lowerBound);
            if (boundComparison != 0) {
                return boundComparison;
            }

            // 最后按ID排序确保确定性
            return Integer.compare(node1.id, node2.id);
        });

        // 创建根节点
        BranchNode rootNode = new BranchNode();

        // 为根节点设置二进制变量的0-1边界约束
        for (int varIndex : binaryVariables) {
            rootNode.variableBounds.put(varIndex, new Tuple2<>(0.0, 1.0));
        }

        nodeQueue.offer(rootNode);

        int iterations = 0;
        int prunedNodes = 0;

        // 保存最佳找到的解（即使不是整数解）
        double bestRelaxedValue = INFINITY;
        IVector bestRelaxedSolution = null;

        // 自适应深度限制
        int adaptiveMaxDepth = maxDepth;

        // 添加迭代日志记录
        boolean logIterations = verbose && maxIterations > 100;

        if (verbose) {
            log.debug("开始分支定界算法，变量数: " + c.length() + ", 约束数: " + A_eq.rows());
            log.debug("整数变量: " + integerVariables);
            log.debug("0-1变量: " + binaryVariables);
        }

        // 添加一个集合来跟踪已经探索过的解模式，避免重复探索
        Set<String> exploredPatterns = new HashSet<>();

        // 添加一个计数器来跟踪每个变量被分支的次数
        Map<Integer, Integer> branchingCounts = new HashMap<>();

        while (!nodeQueue.isEmpty() && iterations < maxIterations) {
            iterations++;

            BranchNode currentNode = nodeQueue.poll();

            if (logIterations && iterations % 100 == 0) {
                log.debug("迭代 " + iterations + ": 队列大小 = " + nodeQueue.size()
                        + ", 当前下界 = " + currentNode.lowerBound
                        + ", 最佳目标值 = " + (bestSolution != null ? bestObjectiveValue : "未找到"));
            }

            // 深度剪枝
            if (currentNode.depth > adaptiveMaxDepth) {
                prunedNodes++;
                if (verbose) {
                    log.debug("  深度剪枝 (自适应深度限制: " + adaptiveMaxDepth + ")");
                }
                // 将节点返回对象池
                if (nodePool.size() < 100) { // 限制对象池大小
                    nodePool.offer(currentNode);
                }
                continue;
            }

            // 求解当前节点的线性规划松弛问题
            OptResult lpResult = null;
            try {
                lpResult = solveLPRelaxation(c, A_eq, b_eq, currentNode, initX);
            } catch (Exception e) {
                if (verbose) {
                    log.debug("求解LP松弛问题时出错: " + e.getMessage());
                }
                prunedNodes++;
                // 将节点返回对象池
                if (nodePool.size() < 100) { // 限制对象池大小
                    nodePool.offer(currentNode);
                }
                continue;
            }

            if (lpResult == null) {
                // 无可行解，剪枝
                prunedNodes++;
                if (verbose) {
                    log.debug("  无可行解，剪枝");
                }
                // 将节点返回对象池
                if (nodePool.size() < 100) { // 限制对象池大小
                    nodePool.offer(currentNode);
                }
                continue;
            }

            double objectiveValue = lpResult.getOptimalValue();
            IVector solution = lpResult.getOptimalPoint();

            // 更新最佳松弛解
            if (objectiveValue < bestRelaxedValue) {
                bestRelaxedValue = objectiveValue;
                bestRelaxedSolution = solution.copy();
            }

            // 检查解的有效性
            if (Double.isNaN(objectiveValue) || Double.isInfinite(objectiveValue)) {
                prunedNodes++;
                if (verbose) {
                    log.debug("  无效解，剪枝");
                }
                // 将节点返回对象池
                if (nodePool.size() < 100) { // 限制对象池大小
                    nodePool.offer(currentNode);
                }
                continue;
            }

            // 更新节点的下界
            currentNode.lowerBound = objectiveValue;
            currentNode.solution = solution;

            if (verbose) {
                log.debug("  LP松弛解: " + solution + ", 目标值: " + objectiveValue);
            }

            // 高级启发：简化代价固定
            if (bestSolution != null) {
                performReducedCostFixing(currentNode, bestObjectiveValue);
            }

            // 切割平面生成（每100迭代一次）
            if (iterations % 100 == 0 && !isIntegerSolution(solution)) {
                boolean cutsAdded = generateCuts(currentNode, c, A_eq, b_eq, INTEGER_TOLERANCE);
                if (cutsAdded && verbose) {
                    log.debug("  生成了切割平面，重新求解LP松弛");
                    // 重新求解LP松弛问题
                    OptResult newLpResult = solveLPRelaxation(c, A_eq, b_eq, currentNode, initX);
                    if (newLpResult != null && newLpResult.getOptimalValue() < objectiveValue) {
                        objectiveValue = newLpResult.getOptimalValue();
                        solution = newLpResult.getOptimalPoint();
                        currentNode.lowerBound = objectiveValue;
                        currentNode.solution = solution;
                        if (verbose) {
                            log.debug("  切割后新的LP解: 目标值=" + objectiveValue);
                        }
                    }
                }
            }

            // 检查是否为整数解
            if (isIntegerSolution(solution)) {
                // 验证整数解是否满足原始不等式约束
                boolean satisfiesConstraints = true;
                if (originalAUbRef != null && originalBUbRef != null) {
                    IVector solutionForUb = solution;
                    int ubCols = originalAUbRef.cols();
                    if (solution.length() != ubCols) {
                        // 使用原始变量部分与A_ub维度匹配
                        solutionForUb = solution.slice(0, Math.min(solution.length(), ubCols));
                    }
                    IVector Ax = originalAUbRef.mmul(solutionForUb);
                    for (int r = 0; r < Ax.length(); r++) {
                        double lhs = (Double) Ax.get(r);
                        double rhs = (Double) originalBUbRef.get(r);
                        if (lhs > rhs + BOUND_TOLERANCE) {
                            satisfiesConstraints = false;
                            if (verbose) {
                                log.debug("  整数解违反约束 " + r + ": " + lhs + " > " + rhs);
                            }
                            break;
                        }
                    }
                }

                if (satisfiesConstraints) {
                    // 找到更好的整数解
                    if (objectiveValue < bestObjectiveValue - tolerance) {
                        bestObjectiveValue = objectiveValue;
                        bestSolution = solution.copy(); // 创建副本

                        if (verbose) {
                            log.debug("找到新的最优整数解，目标值 = " + String.format("%.2f", bestObjectiveValue));
                            log.debug("解: " + bestSolution);

                            // 输出当前最优解的详细信息
                            if (objectiveCoefficients != null) {
                                double totalValue = 0;
                                double totalWeight = 0;
                                StringBuilder knap = new StringBuilder("  当前最优解包含物品: ");
                                for (int i = 0; i < Math.min(bestSolution.length(), objectiveCoefficients.length()); i++) {
                                    double val = (Double) bestSolution.get(i);
                                    if (val > 0.5) { // 二进制变量，大于0.5认为是1
                                        double value = Math.abs((Double) objectiveCoefficients.get(i));
                                        totalValue += value;
                                        if (constraintMatrix != null && constraintMatrix.rows() > 0 && i < constraintMatrix.cols()) {
                                            double weight = Math.abs((Double) constraintMatrix.get(0, i));
                                            totalWeight += weight;
                                            knap.append("物品").append(i).append("(价值").append(value).append(",重量").append(weight).append(") ");
                                        }
                                    }
                                }
                                log.debug(knap.toString());
                                log.debug("  总价值: " + totalValue + ", 总重量: " + totalWeight);
                            }
                        }
                    } else if (verbose) {
                        log.debug("找到整数解，但不是更优解: 目标值 = " + String.format("%.2f", objectiveValue));
                        log.debug("解: " + solution);
                    }
                } else if (verbose) {
                    log.debug("整数解不满足原始约束，继续搜索");
                }
                // 将节点返回对象池
                if (nodePool.size() < 100) { // 限制对象池大小
                    nodePool.offer(currentNode);
                }
                continue; // 整数解不需要再分支
            }

            // 改进的界限剪枝：使用更宽松的条件，避免过早剪枝最优解路径
            if (bestSolution != null && isNodePrunable(currentNode, bestObjectiveValue)) {
                prunedNodes++;
                if (verbose) {
                    log.debug("  界限剪枝: 下界(" + objectiveValue + ") >= 最优值(" + bestObjectiveValue + ") + 容差(" + Math.max(gapTolerance, MIN_GAP_TOLERANCE) + ")");
                }
                if (nodePool.size() < 100) {
                    nodePool.offer(currentNode);
                }
                continue;
            }

            // 需要分支
            int branchingVariable = selectBranchingVariableStrong(currentNode, solution, c, A_eq, b_eq, initX);
            if (branchingVariable >= 0) {
                // 更新分支计数
                branchingCounts.put(branchingVariable, branchingCounts.getOrDefault(branchingVariable, 0) + 1);

                // 对于0-1变量，使用专门的0-1分支策略
                if (binaryVariables.contains(branchingVariable)) {
                    // 0-1变量的最优分支策略：直接分支为0和1
                    BranchNode leftChild = createChildNodeForEquality(currentNode, branchingVariable, 0);
                    nodeQueue.offer(leftChild);

                    BranchNode rightChild = createChildNodeForEquality(currentNode, branchingVariable, 1);
                    nodeQueue.offer(rightChild);

                    if (verbose) {
                        log.debug("  创建0-1子节点: 左节点(x" + branchingVariable + " = 0), 右节点(x" + branchingVariable + " = 1)");
                        log.debug("    左节点 ID = " + leftChild.id + ", 右节点 ID = " + rightChild.id);
                    }
                } else {
                    // 对于一般整数变量，使用标准的分支策略
                    // 左子节点：变量 <= floor(value)
                    int floorValue = (int) Math.floor((Double) solution.get(branchingVariable));
                    BranchNode leftChild = createChildNode(currentNode, branchingVariable,
                            Double.NEGATIVE_INFINITY, floorValue);
                    nodeQueue.offer(leftChild);

                    // 右子节点：变量 >= ceil(value)
                    int ceilValue = (int) Math.ceil((Double) solution.get(branchingVariable));
                    BranchNode rightChild = createChildNode(currentNode, branchingVariable,
                            ceilValue, Double.POSITIVE_INFINITY);
                    nodeQueue.offer(rightChild);

                    if (verbose) {
                        log.debug("  创建子节点: 左节点(x" + branchingVariable + " <= " + floorValue
                                + "), 右节点(x" + branchingVariable + " >= " + ceilValue + ")");
                        log.debug("    左节点 ID = " + leftChild.id + ", 右节点 ID = " + rightChild.id);
                    }
                }
            } else if (verbose) {
                log.debug("  无法选择分支变量");
            }

            // 将处理完的节点返回对象池
            if (nodePool.size() < 100) { // 限制对象池大小
                nodePool.offer(currentNode);
            }
        }

        if (verbose) {
            log.debug("分支定界算法完成，总迭代次数: " + iterations + ", 剪枝节点数: " + prunedNodes);
            log.debug("缓存统计: 命中 " + cacheHits + ", 未命中 " + cacheMisses + ", 命中率: "
                    + (cacheMisses + cacheHits > 0 ? String.format("%.2f%%", cacheHits * 100.0 / (cacheHits + cacheMisses)) : "0%"));
            if (bestSolution != null) {
                log.debug("最优解: " + bestSolution + ", 最优值: " + bestObjectiveValue);
            } else {
                log.debug("未找到可行的整数解");
            }

            // 输出分支统计信息
            log.debug("分支统计:");
            branchingCounts.entrySet().stream()
                .sorted(Map.Entry.<Integer, Integer>comparingByValue().reversed())
                .limit(5)
                .forEach(entry -> log.debug("  变量x" + entry.getKey() + "被分支了" + entry.getValue() + "次"));
        }

        // 检查是否因为达到最大迭代次数而退出
        boolean maxIterationsReached = iterations >= maxIterations;
        if (maxIterationsReached) {
            if (verbose) {
                log.debug("达到最大迭代次数");
            }
            // 只返回整数解，不返回松弛解
            if (bestSolution != null) {
                if (verbose) {
                    log.debug("返回找到的整数解");
                }
                return new BranchAndBoundResult(new Tuple2<>(bestObjectiveValue, bestSolution), true);
            } else {
                if (verbose) {
                    log.debug("未找到可行的整数解");
                }
                return new BranchAndBoundResult(null, true);
            }
        }

        // 只返回整数解，不返回松弛解
        if (bestSolution != null) {
            if (verbose) {
                log.debug("返回最优整数解");
            }
            return new BranchAndBoundResult(new Tuple2<>(bestObjectiveValue, bestSolution), false);
        }

        // 如果没有找到整数解，返回null而不是松弛解
        if (verbose) {
            log.debug("未找到可行的整数解");
        }
        return new BranchAndBoundResult(null, false);
    }

    /**
     * 生成节点约束的唯一键用于缓存
     * Generate Unique Key for Node Constraints Used for Caching
     *
     * @param node 分支节点 / Branch node
     * @return 唯一键字符串 / Unique key string
     */
    private String generateNodeKey(BranchNode node) {
        StringBuilder key = new StringBuilder();

        // 添加深度信息
        key.append("depth:").append(node.depth).append("|");

        // 添加变量边界信息，按变量索引排序以确保一致性
        key.append("bounds:");
        node.variableBounds.entrySet().stream()
                .sorted(Map.Entry.comparingByKey())
                .forEach(entry -> {
                    key.append(entry.getKey())
                            .append(':')
                            .append(Double.doubleToRawLongBits(entry.getValue().getFirst()))
                            .append(':')
                            .append(Double.doubleToRawLongBits(entry.getValue().getSecond()))
                            .append(';');
                });

        // 添加整数变量集合的哈希值
        key.append("|intVars:").append(integerVariables.hashCode());

        // 添加二进制变量集合的哈希值
        key.append("|binVars:").append(binaryVariables.hashCode());

        return key.toString();
    }

    /**
     * 求解线性规划松弛问题
     * Solve Linear Programming Relaxation Problem
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param node 当前分支节点 / Current branch node
     * @param initX 初始点 / Initial point
     * @return 优化结果，如果无解返回 null / Optimization result, null if infeasible
     */
    private OptResult solveLPRelaxation(IVector c, IMatrix A_eq, IVector b_eq, BranchNode node, IVector initX) {
        // 尝试从缓存获取结果
        String nodeKey = generateNodeKey(node);
        OptResult cachedResult = lpResultCache.get(nodeKey);
        if (cachedResult != null) {
            cacheHits++;
            return cachedResult;
        }

        cacheMisses++;

        try {
            // 合并节点特定的变量界限和全局的0-1变量约束
            Map<Integer, Tuple2<Double, Double>> allBounds = new HashMap<>();

            // 首先添加全局的0-1变量约束
            for (int varIndex : binaryVariables) {
                if (!cachedBinaryBounds.containsKey(varIndex)) {
                    cachedBinaryBounds.put(varIndex, new Tuple2<>(0.0, 1.0));
                }
                allBounds.put(varIndex, cachedBinaryBounds.get(varIndex));
            }

            // 然后添加节点特定的变量界限（可能会覆盖0-1约束）
            allBounds.putAll(node.variableBounds);

            // 如果有任何边界约束，添加到约束中
            if (!allBounds.isEmpty()) {
                Tuple3<IVector, IMatrix, IVector> modifiedConstraints = addVariableBounds(c, A_eq, b_eq, allBounds);
                IVector newC = modifiedConstraints.getFirst();
                IMatrix newA = modifiedConstraints.getSecond();
                IVector newB = modifiedConstraints.getThird();

                // 扩展initX以匹配新的约束矩阵维度
                IVector extendedInitX = null;
                if (initX != null) {
                    int newDimension = newA.cols();
                    double[] extendedValues = new double[newDimension];
                    // 复制原始变量的初始值
                    for (int i = 0; i < Math.min(initX.length(), newDimension); i++) {
                        extendedValues[i] = (Double) initX.get(i);
                    }
                    // 松弛变量初始化为小正值
                    for (int i = initX.length(); i < newDimension; i++) {
                        extendedValues[i] = 0.1;
                    }
                    extendedInitX = Linalg.vector(extendedValues);
                }

                var result = baseSolver.solveWithNonNegativeEqualConstraints(newC, newA, newB, extendedInitX);
                if (result != null && result.isConverged()) {
                    // 验证解是否满足所有约束，包括变量界限
                    IVector solution = result.getOptimalPoint();
                    if (solution != null) {
                        boolean feasible = true;

                        // 检查所有变量界限
                        for (Map.Entry<Integer, Tuple2<Double, Double>> entry : allBounds.entrySet()) {
                            int varIndex = entry.getKey();
                            double lowerBound = entry.getValue().getFirst();
                            double upperBound = entry.getValue().getSecond();

                            if (varIndex < solution.length()) {
                                double value = (Double) solution.get(varIndex);
                                if (value < lowerBound - BOUND_TOLERANCE || value > upperBound + BOUND_TOLERANCE) {
                                    feasible = false;
                                    break;
                                }
                            }
                        }

                        if (feasible) {
                            // 只返回原始变量的解
                            IVector originalSolution = solution.slice(0, originalVariableCount);
                            OptResult finalResult = new OptResult(result.getOptimalValue(), originalSolution);
                            // 缓存结果
                            lpResultCache.put(nodeKey, finalResult);
                            return finalResult;
                        }
                    }
                }
                return null;
            } else {
                // 如果没有任何边界约束，直接求解
                OptResult result = baseSolver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq, initX);
                // 缓存结果
                if (result != null && result.isConverged() && result.getOptimalPoint() != null) {
                    // 确保只返回原始变量的解
                    if (result.getOptimalPoint().length() > originalVariableCount && originalVariableCount > 0) {
                        IVector originalSolution = result.getOptimalPoint().slice(0, originalVariableCount);
                        OptResult finalResult = new OptResult(result.getOptimalValue(), originalSolution);
                        lpResultCache.put(nodeKey, finalResult);
                        return finalResult;
                    }
                    lpResultCache.put(nodeKey, result);
                }
                return result;
            }
        } catch (Exception e) {
            // 检查是否是分支定界过程中正常的不可行子问题
            boolean isInfeasibleSubproblem = e.getMessage() != null &&
                                           e.getMessage().contains("Problem is infeasible");

            if (verbose && !isInfeasibleSubproblem) {
                // 只在verbose模式下且不是正常的不可行子问题时输出异常信息
                log.warn("solveLPRelaxation异常: " + e.getClass().getSimpleName() + ": " + e.getMessage());
            }

            // 对于不可行子问题，直接返回null让调用者处理
            if (isInfeasibleSubproblem) {
                return null;
            }

            // 对于其他异常，创建一个表示失败的OptResult
            IVector fallbackSolution = (c != null) ? IVector.zeros(c.length()) : IVector.zeros(1);
            OptResult.Builder builder = new OptResult.Builder(Double.POSITIVE_INFINITY, fallbackSolution)
                    .converged(false)
                    .convergenceReason("LP relaxation failed: " + e.getClass().getSimpleName() + " - " + e.getMessage());
            return builder.build();
        }
    }

    /**
     * 添加变量界限约束到约束矩阵中
     * Add Variable Bound Constraints to Constraint Matrix
     *
     * <p>将变量界限转换为不等式约束，然后使用 LinProgUtil 转换为等式约束。
     * Converts variable bounds to inequality constraints, then uses LinProgUtil to
     * convert to equality constraints.</p>
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param bounds 变量界限映射 / Variable bounds map
     * @return 修改后的 (c, A_eq, b_eq) / Modified (c, A_eq, b_eq)
     */
    private Tuple3<IVector, IMatrix, IVector> addVariableBounds(IVector c, IMatrix A_eq, IVector b_eq, Map<Integer, Tuple2<Double, Double>> bounds) {
        if (bounds.isEmpty()) {
            return new Tuple3<>(c, A_eq, b_eq);
        }

        // 获取原始变量数量（不包含松弛变量）
        int numOriginalVars = originalVariableCount > 0 ? originalVariableCount : c.length();
        // 约束矩阵的列数应该与目标函数向量的长度匹配（包含松弛变量）
        // 但只有原始变量可以有边界约束
        int numActualVars = c.length();

        // 使用ArrayList以便使用ensureCapacity方法
        ArrayList<double[]> ubConstraints = new ArrayList<>();
        ArrayList<Double> ubValues = new ArrayList<>();
        ArrayList<double[]> eqConstraints = new ArrayList<>();  // 用于等式约束
        ArrayList<Double> eqValues = new ArrayList<>();        // 用于等式约束值

        // 预分配约束矩阵的空间，避免动态扩容
        ubConstraints.ensureCapacity(bounds.size() * 2); // 每个变量最多两个约束
        ubValues.ensureCapacity(bounds.size() * 2);

        // 为每个有界限的变量添加约束
        for (Map.Entry<Integer, Tuple2<Double, Double>> entry : bounds.entrySet()) {
            int varIndex = entry.getKey();
            double lowerBound = entry.getValue().getFirst();
            double upperBound = entry.getValue().getSecond();

            // 确保变量索引在有效范围内
            if (varIndex >= numOriginalVars) {
                continue; // 跳过无效的变量索引
            }

            // 检查是否为等式约束（上下界相等）
            if (Math.abs(upperBound - lowerBound) < 1e-10) {
                // 等式约束: x_i = value
                double[] constraint = new double[numActualVars];
                constraint[varIndex] = 1.0;
                eqConstraints.add(constraint);
                eqValues.add(lowerBound);
            } else {
                // 添加下界约束：-x_i <= -lowerBound (即 x_i >= lowerBound)
                if (!Double.isInfinite(lowerBound)) {
                    double[] constraint = new double[numActualVars];
                    constraint[varIndex] = -1.0;
                    ubConstraints.add(constraint);
                    ubValues.add(-lowerBound);
                }

                // 添加上界约束：x_i <= upperBound
                if (!Double.isInfinite(upperBound)) {
                    double[] constraint = new double[numActualVars];
                    constraint[varIndex] = 1.0;
                    ubConstraints.add(constraint);
                    ubValues.add(upperBound);
                }
            }
        }

        // 如果没有任何约束，直接返回
        if (ubConstraints.isEmpty() && eqConstraints.isEmpty()) {
            return new Tuple3<>(c, A_eq, b_eq);
        }

        // 处理等式约束
        IMatrix A_eq_combined = A_eq;
        IVector b_eq_combined = b_eq;

        if (!eqConstraints.isEmpty()) {
            // 构建等式约束矩阵
            double[][] eqMatrix = eqConstraints.toArray(new double[0][]);
            IMatrix A_eq_new = Linalg.matrix(eqMatrix);
            IVector b_eq_new = Linalg.vector(eqValues.stream().mapToDouble(Double::doubleValue).toArray());

            // 合并等式约束
            if (A_eq_combined == null) {
                A_eq_combined = A_eq_new;
                b_eq_combined = b_eq_new;
            } else {
                A_eq_combined = A_eq_combined.vstack(A_eq_new);
                b_eq_combined = b_eq_combined.concat(b_eq_new);
            }
        }

        // 处理不等式约束
        if (!ubConstraints.isEmpty()) {
            // 构建不等式约束矩阵
            double[][] ubMatrix = ubConstraints.toArray(new double[0][]);
            IMatrix A_ub = Linalg.matrix(ubMatrix);
            IVector b_ub = Linalg.vector(ubValues.stream().mapToDouble(Double::doubleValue).toArray());

            // 使用LinProgUtil将不等式约束转换为等式约束
            // 注意：转换后的约束矩阵会增加松弛变量，所以目标函数向量也需要扩展
            Tuple3<IVector, IMatrix, IVector> result = LinProgUtil.convertUbEqToEqConstraits(c, A_ub, b_ub, A_eq_combined, b_eq_combined);
            return result;
        } else {
            // 只有等式约束，直接返回
            return new Tuple3<>(c, A_eq_combined, b_eq_combined);
        }
    }

    /**
     * 计算解中的分数变量数量（用于节点优先级排序）
     * Count Fractional Variables in Solution (for Node Priority Ordering)
     *
     * @param solution 解向量 / Solution vector
     * @return 分数变量数量 / Number of fractional variables
     */
    private int countFractionalVariables(IVector solution) {
        if (solution == null) {
            return 0;
        }

        int count = 0;
        for (int index : integerVariables) {
            if (index < solution.length()) {
                double value = (Double) solution.get(index);
                if (Math.abs(value - Math.round(value)) > INTEGER_TOLERANCE) {
                    count++;
                }
            }
        }
        return count;
    }

    /**
     * 检查解是否满足整数约束
     * Check if Solution Satisfies Integer Constraints
     *
     * @param solution 解向量 / Solution vector
     * @return 如果满足整数约束返回 true / Returns true if integer constraints are satisfied
     */
    private boolean isIntegerSolution(IVector solution) {
        // 检查普通整数变量
        for (int index : integerVariables) {
            if (index < solution.length()) {
                double value = (Double) solution.get(index);
                // 使用更严格的整数检查
                if (Math.abs(value - Math.round(value)) > INTEGER_TOLERANCE) {
                    return false;
                }
            }
        }
        // 特别检查0-1变量
        return isBinarySolution(solution);
    }

    /**
     * 检查解是否满足0-1约束
     * Check if Solution Satisfies 0-1 Constraints
     *
     * @param solution 解向量 / Solution vector
     * @return 如果满足0-1约束返回 true / Returns true if 0-1 constraints are satisfied
     */
    private boolean isBinarySolution(IVector solution) {
        // 检查0-1变量是否在[0,1]范围内
        for (int index : binaryVariables) {
            if (index < solution.length()) {
                double value = (Double) solution.get(index);
                // 更严格的边界检查
                if (value < -BINARY_TOLERANCE || value > 1 + BINARY_TOLERANCE) {
                    return false;
                }
                // 检查是否接近0或1
                if (Math.abs(value) > BINARY_TOLERANCE && Math.abs(value - 1) > BINARY_TOLERANCE) {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * 高级剪枝：基于支配关系的剪枝
     * Advanced Pruning: Dominance-based Pruning
     *
     * @param node 当前节点 / Current node
     * @param existingNodes 已存在节点列表 / List of existing nodes
     * @return 如果节点被支配返回 true / Returns true if node is dominated
     */
    private boolean isDominatedNode(BranchNode node, List<BranchNode> existingNodes) {
        for (BranchNode existing : existingNodes) {
            if (dominates(existing, node)) {
                return true;
            }
        }
        return false;
    }

    /**
     * 检查节点1是否支配节点2
     * Check if Node1 Dominates Node2
     *
     * @param node1 节点1 / Node 1
     * @param node2 节点2 / Node 2
     * @return 如果node1支配node2返回 true / Returns true if node1 dominates node2
     */
    private boolean dominates(BranchNode node1, BranchNode node2) {
        // 如果node1的下界更好且固定变量集合包含node2的固定变量集合
        if (node1.lowerBound <= node2.lowerBound + 1e-6) { // 最小化问题，更小的下界更好
            return isSubsetFixedVariables(node1.variableBounds, node2.variableBounds);
        }
        return false;
    }

    /**
     * 检查bounds1是否是bounds2的子集
     * Check if bounds1 is a Subset of bounds2
     *
     * @param bounds1 边界映射1 / Bounds map 1
     * @param bounds2 边界映射2 / Bounds map 2
     * @return 如果bounds1是bounds2的子集返回 true / Returns true if bounds1 is subset of bounds2
     */
    private boolean isSubsetFixedVariables(Map<Integer, Tuple2<Double, Double>> bounds1, Map<Integer, Tuple2<Double, Double>> bounds2) {
        if (bounds1.size() > bounds2.size()) {
            return false;
        }
        for (Map.Entry<Integer, Tuple2<Double, Double>> entry : bounds1.entrySet()) {
            Tuple2<Double, Double> bounds2Value = bounds2.get(entry.getKey());
            if (bounds2Value == null) {
                return false;
            }
            // 检查是否bounds1的约束更严格或相等（即bounds1是bounds2的子集）
            Tuple2<Double, Double> bounds1Value = entry.getValue();
            if (bounds1Value.getFirst() > bounds2Value.getFirst() + 1e-6 ||
                bounds1Value.getSecond() < bounds2Value.getSecond() - 1e-6) {
                return false;
            }
        }
        return true;
    }

    /**
     * 基于简化代价的变量固定
     * Reduced Cost Based Variable Fixing
     *
     * @param node 当前节点 / Current node
     * @param bestObjective 当前最优目标值 / Current best objective value
     */
    private void performReducedCostFixing(BranchNode node, double bestObjective) {
        // 原实现用 |c_i| 近似简化代价，在最小化目标（如背包 c = -利润）时会错误固定 0/1 并剪掉真最优解。
        // 正确做法需基于 LP 最优基的对偶简化代价；未接入前保持为空操作。
        if (node == null || bestObjective == Double.POSITIVE_INFINITY) {
            return;
        }
    }

    /**
     * 计算节点的综合评分，用于优先队列排序
     * Calculate Comprehensive Score of Node for Priority Queue Ordering
     *
     * @param node 分支节点 / Branch node
     * @param bestKnownObjective 当前已知最优目标值 / Currently known best objective value
     * @return 节点综合评分 / Node comprehensive score
     */
    private double calculateNodeScore(BranchNode node, double bestKnownObjective) {
        if (node.solution == null) {
            return 0.0; // 最低优先级
        }

        double score = 0.0;

        // 1. LP间隙评分（间隙越小评分越高）
        if (bestKnownObjective != Double.POSITIVE_INFINITY) {
            double lpGap = Math.abs(bestKnownObjective - node.lowerBound);
            score += Math.max(0, 100.0 - lpGap); // 基础分100，每增加1单位间隙扣1分
        } else {
            score += 50.0; // 没有参考就给中等分数
        }

        // 2. 分数变量评分（分数变量越多评分越高）
        int fractionalCount = countFractionalVariables(node.solution);
        score += fractionalCount * 10.0; // 每个分数变量加10分

        // 3. 变量质量评分（高价值密度的分数变量加分）
        if (objectiveCoefficients != null) {
            double densityScore = 0.0;
            for (int i = 0; i < Math.min(originalVariableCount, node.solution.length()); i++) {
                double value = (Double) node.solution.get(i);
                double fractionalPart = Math.abs(value - Math.round(value));
                if (fractionalPart > INTEGER_TOLERANCE && i < objectiveCoefficients.length()) {
                    double objCoeff = Math.abs((Double) objectiveCoefficients.get(i));
                    double density = calculateValueDensity(i, objCoeff);
                    densityScore += density * fractionalPart; // 价值密度 * 分数部分
                }
            }
            score += Math.min(densityScore * 2.0, 50.0); // 最多加50分
        }

        // 4. 深度惩罚（深度越深扣分越多，但不要过于严厉）
        score -= node.depth * 0.05; // 每增加1层深度只扣0.05分（原来是0.1）

        // 5. 固定变量加分（固定变量越多表示问题规模越小）
        score += node.variableBounds.size() * 1.5; // 每个固定变量加1.5分（原来是1.0）

        // 6. 鼓励探索高价值变量
        if (objectiveCoefficients != null) {
            for (int i = 0; i < Math.min(originalVariableCount, node.solution.length()); i++) {
                if (binaryVariables.contains(i)) { // 只对0-1变量考虑
                    double value = (Double) node.solution.get(i);
                    // 对于接近0.5的高价值变量给予额外奖励
                    if (Math.abs(value - 0.5) < 0.3) {
                        double objCoeff = Math.abs((Double) objectiveCoefficients.get(i));
                        score += objCoeff * 0.02; // 高价值变量的额外奖励（原来是0.01）
                    }
                }
            }
        }

        // 7. 鼓励探索包含高价值物品的解
        if (objectiveCoefficients != null) {
            double totalValueInSolution = 0.0;
            for (int i = 0; i < Math.min(originalVariableCount, node.solution.length()); i++) {
                if (binaryVariables.contains(i)) {
                    double value = (Double) node.solution.get(i);
                    // 使用连续松弛解中的变量值作为权重
                    double objCoeff = Math.abs((Double) objectiveCoefficients.get(i));
                    totalValueInSolution += value * objCoeff;
                }
            }
            // 高总价值解优先
            score += totalValueInSolution * 0.1; // 增加总价值的权重
        }

        // 8. 针对背包问题的特殊优化：鼓励探索轻物品
        if (constraintMatrix != null && constraintMatrix.rows() == 1) {
            double totalWeightInSolution = 0.0;
            for (int i = 0; i < Math.min(originalVariableCount, node.solution.length()); i++) {
                if (binaryVariables.contains(i)) {
                    double value = (Double) node.solution.get(i);
                    // 使用连续松弛解中的变量值作为权重
                    double weight = Math.abs((Double) constraintMatrix.get(0, i));
                    totalWeightInSolution += value * weight;
                }
            }
            // 轻物品优先（相对于容量）
            double capacity = 100.0; // 假设容量为100
            if (originalBUbRef != null && originalBUbRef.length() > 0) {
                capacity = (Double) originalBUbRef.get(0);
            }
            if (capacity > 1e-10) {
                double weightRatio = totalWeightInSolution / capacity;
                // 轻物品优先，给予额外奖励
                score += (1.0 - weightRatio) * 20.0; // 轻物品额外加分
            }
        }

        return Math.max(score, 0.0); // 确保评分非负
    }

    /**
     * 计算变量的价值密度（价值/权重）
     * Calculate Value Density (Value/Weight) of Variable
     *
     * @param varIndex 变量索引 / Variable index
     * @param objectiveCoeff 目标函数系数 / Objective function coefficient
     * @return 价值密度 / Value density
     */
    private double calculateValueDensity(int varIndex, double objectiveCoeff) {
        // 如果没有约束矩阵信息，返回目标系数的绝对值
        if (constraintMatrix == null || varIndex >= constraintMatrix.cols()) {
            return Math.abs(objectiveCoeff);
        }

        // 计算权重：使用约束矩阵中该变量的系数和作为权重
        double weight = 0.0;
        for (int i = 0; i < constraintMatrix.rows(); i++) {
            if (varIndex < constraintMatrix.cols()) {
                double coeff = Math.abs((Double) constraintMatrix.get(i, varIndex));
                weight += coeff;
            }
        }

        // 防止除以0
        if (weight < 1e-10) {
            weight = 1.0;
        }

        // 对于背包问题这样的特殊结构，直接使用重量作为权重
        if (constraintMatrix.rows() == 1 && varIndex < constraintMatrix.cols()) {
            weight = Math.abs((Double) constraintMatrix.get(0, varIndex));
        }

        return Math.abs(objectiveCoeff) / weight;
    }

    /**
     * 选择分支变量（使用改进的分支策略，特别针对背包问题优化）
     * Select Branching Variable (Using Improved Branching Strategy, Especially Optimized for Knapsack Problems)
     *
     * @param solution 当前解 / Current solution
     * @return 分支变量索引，-1表示无法选择 / Branching variable index, -1 if cannot select
     */
    private int selectBranchingVariable(IVector solution) {
        int bestVar = -1;
        double bestScore = -1.0; // 分数越高越优先选择

        // 遍历所有整数变量，选择最不适定的变量进行分支
        for (int index : integerVariables) {
            if (index < solution.length()) {
                double value = (Double) solution.get(index);
                // 只考虑非整数变量
                double fractionalPart = Math.abs(value - Math.round(value));
                if (fractionalPart <= INTEGER_TOLERANCE) {
                    continue; // 跳过已经是整数的变量
                }

                double score;

                // 对于0-1变量，优先选择接近0.5的值，并考虑价值密度
                if (binaryVariables.contains(index)) {
                    // 计算与最近整数的距离，越接近0.5越不适定
                    double distanceFromHalf = Math.abs(fractionalPart - 0.5);

                    // 基础分数：越接近0.5分数越高
                    score = 0.5 - distanceFromHalf;

                    // 加入价值密度启发：如果有目标函数信息，优先考虑高价值变量
                    if (objectiveCoefficients != null && index < objectiveCoefficients.length()) {
                        double objCoeff = Math.abs((Double) objectiveCoefficients.get(index));

                        // 计算价值密度（价值/权重）
                        double density = calculateValueDensity(index, objCoeff);

                        // 高价值密度的变量得分加成（最多加0.8）
                        score += Math.min(0.8, density * 0.3); // 增加价值密度的权重
                    }

                    // 极端情况优先：如果变量值非常接近0或1，给予更高优先级
                    if (fractionalPart > 0.4 && fractionalPart < 0.6) {
                        score += 0.5; // 额外奖励（原来是0.3）
                    }

                    // 针对背包问题的特殊优化：考虑物品的重量
                    if (constraintMatrix != null && constraintMatrix.rows() == 1 && index < constraintMatrix.cols()) {
                        double weight = Math.abs((Double) constraintMatrix.get(0, index));
                        double capacity = 100.0; // 假设容量为100
                        if (originalBUbRef != null && originalBUbRef.length() > 0) {
                            capacity = (Double) originalBUbRef.get(0);
                        }

                        // 轻物品优先（相对于容量）
                        double weightRatio = weight / capacity;
                        score += (1.0 - weightRatio) * 0.3; // 轻物品额外加分

                        // 高价值物品优先
                        if (objectiveCoefficients != null && index < objectiveCoefficients.length()) {
                            double valueCoeff = Math.abs((Double) objectiveCoefficients.get(index));
                            // 高价值物品额外加分
                            score += valueCoeff * 0.001; // 高价值物品额外加分
                        }
                    }

                } else {
                    // 对于一般整数变量，使用改进的策略
                    score = 0.5 - Math.abs(fractionalPart - 0.5);

                    // 加入目标系数考虑
                    if (objectiveCoefficients != null && index < objectiveCoefficients.length()) {
                        double objCoeff = Math.abs((Double) objectiveCoefficients.get(index));
                        score += Math.min(0.3, objCoeff * 0.03); // 更大程度考虑目标系数（原来是0.2和0.02）
                    }
                }

                // 选择分数最高的变量
                if (score > bestScore) {
                    bestScore = score;
                    bestVar = index;
                }
            }
        }

        // 如果没有找到合适的分支变量，选择第一个非整数变量
        if (bestVar == -1) {
            for (int index : integerVariables) {
                if (index < solution.length()) {
                    double value = (Double) solution.get(index);
                    if (Math.abs(value - Math.round(value)) > INTEGER_TOLERANCE) {
                        return index;
                    }
                }
            }
        }

        // 如果仍然没有找到，使用强分支策略
        if (bestVar == -1) {
            // 这里可以实现更复杂的强分支策略
            // 但现在我们先返回一个默认值
            if (!integerVariables.isEmpty()) {
                // 返回第一个整数变量
                return integerVariables.iterator().next();
            }
        }

        return bestVar;
    }

    // 添加对象池用于重用BranchNode对象
    private Queue<BranchNode> nodePool = new LinkedList<>();

    /**
     * 创建子节点
     * Create Child Node
     *
     * @param parent 父节点 / Parent node
     * @param branchingVariable 分支变量索引 / Branching variable index
     * @param lowerBound 新下界 / New lower bound
     * @param upperBound 新上界 / New upper bound
     * @return 子节点 / Child node
     */
    private BranchNode createChildNode(BranchNode parent, int branchingVariable, double lowerBound, double upperBound) {
        BranchNode child;
        // 从对象池获取或创建新节点
        if (!nodePool.isEmpty()) {
            child = nodePool.poll();
            // 重置节点状态
            child.depth = parent.depth + 1;
            child.lowerBound = Double.NEGATIVE_INFINITY;
            child.solution = null;
            child.id = branchNodeIdSeq.getAndIncrement();
        } else {
            child = new BranchNode();
            child.depth = parent.depth + 1;
            child.lowerBound = Double.NEGATIVE_INFINITY;
        }

        // Copy-on-Write: 只在需要时复制父节点的变量界限
        child.variableBounds = new HashMap<>(parent.variableBounds);

        // 添加新的变量界限
        Tuple2<Double, Double> currentBounds = child.variableBounds.getOrDefault(branchingVariable,
                new Tuple2<>(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY));
        double newLower = Math.max(currentBounds.getFirst(), lowerBound);
        double newUpper = Math.min(currentBounds.getSecond(), upperBound);
        child.variableBounds.put(branchingVariable, new Tuple2<>(newLower, newUpper));

        return child;
    }

    /**
     * 为等式约束创建子节点（用于0-1变量固定）
     * Create Child Node for Equality Constraint (for fixing 0-1 variables)
     *
     * @param parent 父节点 / Parent node
     * @param branchingVariable 分支变量索引 / Branching variable index
     * @param value 固定值（0或1）/ Fixed value (0 or 1)
     * @return 子节点 / Child node
     */
    private BranchNode createChildNodeForEquality(BranchNode parent, int branchingVariable, int value) {
        BranchNode child = new BranchNode();
        child.depth = parent.depth + 1;
        // Don't set the lower bound here, let the LP relaxation compute it
        child.lowerBound = Double.NEGATIVE_INFINITY;

        // 复制父节点的变量界限
        child.variableBounds = new HashMap<>(parent.variableBounds);

        // 添加等式约束: 变量 = value
        child.variableBounds.put(branchingVariable, new Tuple2<>((double) value, (double) value));

        return child;
    }

    /**
     * 分支节点类，用于分支定界算法
     * Branch Node Class for Branch and Bound Algorithm
     */
    private class BranchNode {

        // 节点深度
        int depth = 0;

        // 节点的下界（LP松弛问题的最优值）
        double lowerBound = Double.NEGATIVE_INFINITY;

        // 当前节点的解
        IVector solution = null;

        // 变量界限约束：变量索引 -> (下界, 上界)
        Map<Integer, Tuple2<Double, Double>> variableBounds = new HashMap<>();

        // 节点创建顺序，用于优先队列排序
        int id;

        /**
         * 默认构造函数
         * Default Constructor
         */
        BranchNode() {
            this.id = branchNodeIdSeq.getAndIncrement();
        }
    }

    /**
     * 清理缓存
     * Clear Cache
     *
     * <p>在求解新问题前调用以清除旧的缓存数据。
     * Called before solving a new problem to clear old cached data.</p>
     */
    private void clearCache() {
        lpResultCache.clear();
        cachedBinaryBounds.clear();
        cacheHits = 0;
        cacheMisses = 0;

        // 清理对象池
        nodePool.clear();
    }

    /**
     * 选择分支变量（使用改进的强分支策略，特别针对背包问题优化）
     * Select Branching Variable (Using Improved Strong Branching Strategy, Especially Optimized for Knapsack Problems)
     *
     * @param node 当前节点 / Current node
     * @param solution 当前解 / Current solution
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param initX 初始点 / Initial point
     * @return 分支变量索引，-1表示无法选择 / Branching variable index, -1 if cannot select
     */
    private int selectBranchingVariableStrong(BranchNode node, IVector solution, IVector c, IMatrix A_eq, IVector b_eq, IVector initX) {
        // 候选变量：所有非整数的整数变量
        List<Integer> candidates = new ArrayList<>();
        for (int index : integerVariables) {
            if (index < solution.length()) {
                double value = (Double) solution.get(index);
                if (Math.abs(value - Math.round(value)) > INTEGER_TOLERANCE) {
                    candidates.add(index);
                }
            }
        }
        if (candidates.isEmpty()) {
            return selectBranchingVariable(solution);
        }

        // 针对背包问题的特殊优化：优先选择高价值密度的变量
        if (constraintMatrix != null && constraintMatrix.rows() == 1 && objectiveCoefficients != null) {
            candidates.sort((i, j) -> {
                // 计算价值密度（价值/重量）
                double densityI = 0, densityJ = 0;

                if (objectiveCoefficients != null && i < objectiveCoefficients.length()) {
                    double valueI = Math.abs((Double) objectiveCoefficients.get(i));
                    double weightI = 1.0; // 默认重量
                    if (constraintMatrix != null && constraintMatrix.rows() > 0 && i < constraintMatrix.cols()) {
                        weightI = Math.abs((Double) constraintMatrix.get(0, i));
                    }
                    if (weightI > 1e-10) {
                        densityI = valueI / weightI;
                    } else {
                        densityI = valueI;
                    }
                }

                if (objectiveCoefficients != null && j < objectiveCoefficients.length()) {
                    double valueJ = Math.abs((Double) objectiveCoefficients.get(j));
                    double weightJ = 1.0; // 默认重量
                    if (constraintMatrix != null && constraintMatrix.rows() > 0 && j < constraintMatrix.cols()) {
                        weightJ = Math.abs((Double) constraintMatrix.get(0, j));
                    }
                    if (weightJ > 1e-10) {
                        densityJ = valueJ / weightJ;
                    } else {
                        densityJ = valueJ;
                    }
                }

                // 高价值密度优先
                return Double.compare(densityJ, densityI);
            });

            // 返回价值密度最高的变量
            return candidates.get(0);
        }

        // 标准的强分支策略
        // 根据接近0.5的程度和价值密度排序（0-1变量优先）
        candidates.sort((i, j) -> {
            double vi = Math.abs(((Double) solution.get(i)) - 0.5);
            double vj = Math.abs(((Double) solution.get(j)) - 0.5);
            boolean bi = binaryVariables.contains(i);
            boolean bj = binaryVariables.contains(j);

            // 0-1变量优先
            if (bi && !bj) {
                return -1;
            }
            if (!bi && bj) {
                return 1;
            }

            // 如果都是0-1变量，考虑价值密度
            if (bi && bj && objectiveCoefficients != null) {
                double densityI = calculateValueDensity(i, Math.abs((Double) objectiveCoefficients.get(i)));
                double densityJ = calculateValueDensity(j, Math.abs((Double) objectiveCoefficients.get(j)));

                // 高价值密度优先，如果密度相近再按接近0.5的程度
                int densityComparison = Double.compare(densityJ, densityI);
                if (Math.abs(densityI - densityJ) > 0.05) { // 更敏感的价值密度差异
                    return densityComparison;
                }
            }

            // 考虑目标系数的绝对值
            if (objectiveCoefficients != null) {
                double coeffI = Math.abs((Double) objectiveCoefficients.get(i));
                double coeffJ = Math.abs((Double) objectiveCoefficients.get(j));
                // 高目标系数优先
                int coeffComparison = Double.compare(coeffJ, coeffI);
                if (Math.abs(coeffI - coeffJ) > 1e-6) {
                    return coeffComparison;
                }
            }

            return Double.compare(vi, vj); // 越接近0.5越优先
        });

        // 仅评估前K个候选，避免过度计算
        int K = Math.min(3, candidates.size());
        double bestScore = Double.NEGATIVE_INFINITY;
        int bestVar = candidates.get(0);
        for (int idx = 0; idx < K; idx++) {
            int var = candidates.get(idx);
            double val = (Double) solution.get(var);
            // 构造两个子节点进行快速评估
            BranchNode left;
            BranchNode right;
            if (binaryVariables.contains(var)) {
                left = createChildNodeForEquality(node, var, 0);
                right = createChildNodeForEquality(node, var, 1);
            } else {
                int floorValue = (int) Math.floor((Double) val);
                int ceilValue = (int) Math.ceil((Double) val);
                left = createChildNode(node, var, Double.NEGATIVE_INFINITY, floorValue);
                right = createChildNode(node, var, ceilValue, Double.POSITIVE_INFINITY);
            }
            double leftBound = Double.POSITIVE_INFINITY;
            double rightBound = Double.POSITIVE_INFINITY;
            try {
                OptResult leftRes = solveLPRelaxation(c, A_eq, b_eq, left, initX);
                if (leftRes != null) {
                    leftBound = leftRes.getOptimalValue();
                }
            } catch (Exception e) {
                log.warn("LP relaxation failed for left branch: {}", e.getMessage());
            }
            try {
                OptResult rightRes = solveLPRelaxation(c, A_eq, b_eq, right, initX);
                if (rightRes != null) {
                    rightBound = rightRes.getOptimalValue();
                }
            } catch (Exception e) {
                log.warn("LP relaxation failed for right branch: {}", e.getMessage());
            }
            // 强分支评分：取两分支下界的较大者（最小化问题），较小的该值更优先
            double worstChild = Math.max(leftBound, rightBound);
            double score = -worstChild; // 最小化问题，较小的worstChild更好，取负数以便max比较
            if (score > bestScore) {
                bestScore = score;
                bestVar = var;
            }
        }
        return bestVar;
    }

    /**
     * 预处理问题：紧缩变量边界和分析问题结构
     * Preprocess Problem: Tighten Variable Bounds and Analyze Problem Structure
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     */
    private void preprocessProblem(IVector c, IMatrix A_eq, IVector b_eq) {
        if (verbose) {
            log.debug("开始问题预处理...");
        }

        // 1. 分析约束矩阵的特性
        analyzeConstraintMatrix(A_eq);

        // 2. 为0-1变量预计算价值密度并排序
        if (!binaryVariables.isEmpty()) {
            computeValueDensityRanking(c, A_eq);
        }

        // 3. 检查和紧缩显而易见的边界
        tightenObviousBounds(c, A_eq, b_eq);

        if (verbose) {
            log.debug("问题预处理完成");
        }
    }

    /**
     * 分析约束矩阵的特性
     * Analyze Constraint Matrix Characteristics
     *
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     */
    private void analyzeConstraintMatrix(IMatrix A_eq) {
        // 统计信息，用于后续的启发式算法
        int nonZeroCount = 0;
        for (int i = 0; i < A_eq.rows(); i++) {
            for (int j = 0; j < A_eq.cols(); j++) {
                if (Math.abs((Double) A_eq.get(i, j)) > 1e-10) {
                    nonZeroCount++;
                }
            }
        }

        double sparsity = 1.0 - (double) nonZeroCount / (A_eq.rows() * A_eq.cols());

        if (verbose) {
            log.debug(String.format("约束矩阵稀疏性: %.2f%%\n", sparsity * 100));
        }
    }

    /**
     * 为0-1变量计算价值密度并排序
     * Compute Value Density Ranking for Binary Variables
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     */
    private void computeValueDensityRanking(IVector c, IMatrix A_eq) {
        if (c == null || A_eq == null) return;

        List<Tuple2<Integer, Double>> densityList = new ArrayList<>();

        for (int index : binaryVariables) {
            if (index < c.length()) {
                double objCoeff = Math.abs((Double) c.get(index));
                double density = calculateValueDensity(index, objCoeff);
                densityList.add(new Tuple2<>(index, density));
            }
        }

        // 按价值密度排序（降序）
        densityList.sort((a, b) -> Double.compare(b.getSecond(), a.getSecond()));

        if (verbose && !densityList.isEmpty()) {
            log.debug("价值密度排序 (TOP 5):");
            for (int i = 0; i < Math.min(5, densityList.size()); i++) {
                Tuple2<Integer, Double> item = densityList.get(i);
                log.debug(String.format("  x%d: %.3f\n", item.getFirst(), item.getSecond()));
            }
        }
    }

    /**
     * 紧缩显而易见的边界
     * Tighten Obvious Bounds
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     */
    private void tightenObviousBounds(IVector c, IMatrix A_eq, IVector b_eq) {
        // 对于简单的情况，检查是否有变量可以固定为0或1
        for (int index : binaryVariables) {
            if (index < c.length()) {
                // 如果目标系数为0且约束系数非负，可以固定为0
                double objCoeff = (Double) c.get(index);
                if (Math.abs(objCoeff) < 1e-10) {
                    boolean allNonNegative = true;
                    for (int i = 0; i < A_eq.rows(); i++) {
                        if (index < A_eq.cols()) {
                            double coeff = (Double) A_eq.get(i, index);
                            if (coeff < -1e-10) {
                                allNonNegative = false;
                                break;
                            }
                        }
                    }

                    if (allNonNegative && verbose) {
                        log.debug(String.format("变量x%d可能可以固定为0 (目标系数为0且约束系数非负)\n", index));
                    }
                }
            }
        }
    }

    /**
     * 生成简单的切割平面（Gomory切割）
     * Generate Simple Cutting Planes (Gomory Cuts)
     *
     * @param node 当前节点 / Current node
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint right-hand side vector
     * @param tolerance 容差 / Tolerance
     * @return 如果添加了切割返回 true / Returns true if cuts were added
     */
    private boolean generateCuts(BranchNode node, IVector c, IMatrix A_eq, IVector b_eq, double tolerance) {
        if (node.solution == null) return false;

        // 简化的切割平面生成：针对分数变量生成约束
        boolean addedCuts = false;
        int cutsAdded = 0;

        for (int i = 0; i < Math.min(originalVariableCount, node.solution.length()); i++) {
            if (!integerVariables.contains(i)) continue;

            double value = (Double) node.solution.get(i);
            double fractionalPart = Math.abs(value - Math.round(value));

            // 如果变量是分数且分数部分较大
            if (fractionalPart > tolerance && fractionalPart > 0.1 && cutsAdded < 3) {
                // 生成简单的上界切割：x_i <= floor(value)
                double floorValue = Math.floor(value);
                if (!node.variableBounds.containsKey(i) ||
                    node.variableBounds.get(i).getSecond() > floorValue + 1e-6) {

                    Tuple2<Double, Double> currentBounds = node.variableBounds.getOrDefault(i,
                        new Tuple2<>(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY));
                    double newUpper = Math.min(currentBounds.getSecond(), floorValue);
                    node.variableBounds.put(i, new Tuple2<>(currentBounds.getFirst(), newUpper));

                    addedCuts = true;
                    cutsAdded++;

                    if (verbose) {
                        log.debug("  添加切割: x" + (i+1) + " <= " + floorValue +
                                         " (当前值=" + String.format("%.3f", value) + ")");
                    }
                }
            }
        }

        return addedCuts;
    }

    /**
     * 检查节点是否可以剪枝
     * Check if Node Can Be Pruned
     *
     * @param node 分支节点 / Branch node
     * @param bestObjectiveValue 当前最优目标值 / Current best objective value
     * @return 如果可以剪枝返回 true / Returns true if can be pruned
     */
    private boolean isNodePrunable(BranchNode node, double bestObjectiveValue) {
        return node.lowerBound >= bestObjectiveValue + Math.max(gapTolerance, MIN_GAP_TOLERANCE);
    }

    // 保留最近一次不等式约束引用，用于热启动可行性检查
    private IMatrix originalAUbRef = null;
    private IVector originalBUbRef = null;

    /**
     * 求解整数规划问题（完整版本，包含不等式约束和等式约束）
     * Solve Integer Programming Problem (Full Version with Inequality and Equality Constraints)
     *
     * @param c 目标函数系数向量 / Objective function coefficient vector
     * @param A_ub 不等式约束矩阵 / Inequality constraint matrix
     * @param b_ub 不等式约束右侧向量 / Inequality constraint RHS
     * @param A_eq 等式约束矩阵 / Equality constraint matrix
     * @param b_eq 等式约束右侧向量 / Equality constraint RHS
     * @param initX 初始点（可选）/ Initial point (optional)
     * @return 优化结果 / Optimization result
     */
    @Override
    public OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX) {
        this.originalAUbRef = A_ub;
        this.originalBUbRef = b_ub;
        // 记录原始变量数量
        this.originalVariableCount = c.length();
        // 延迟整数意图（setAllVariablesInteger/Binary）只能落到用户变量上，
        // 不能落到下面 convertUbEqToEqConstraits 追加的松弛变量上
        this.pendingUserVariableCount = c.length();
        // 将不等式与等式约束统一转换为等式约束
        Tuple3<IVector, IMatrix, IVector> ss = LinProgUtil.convertUbEqToEqConstraits(c, A_ub, b_ub, A_eq, b_eq);
        // 基于globalInitX构造扩展热启动向量
        IVector extendedInit = null;
        if (this.globalInitX != null) {
            int origLen = this.originalVariableCount;
            int extLen = ss.getFirst().length();
            double[] initVals = new double[extLen];
            // 拷贝原始变量部分
            int copyLen = Math.min(origLen, this.globalInitX.length());
            for (int i = 0; i < copyLen; i++) {
                initVals[i] = (Double) this.globalInitX.get(i);
            }
            // 计算并填充不等式松弛变量部分（若存在）
            int slackLen = extLen - origLen;
            if (slackLen > 0) {
                if (this.originalAUbRef != null && this.originalAUbRef.rows() == slackLen) {
                    IVector initForUb = this.globalInitX.length() == this.originalAUbRef.cols()
                            ? this.globalInitX
                            : this.globalInitX.slice(0, this.originalAUbRef.cols());
                    IVector Ax = this.originalAUbRef.mmul(initForUb);
                    for (int r = 0; r < slackLen; r++) {
                        double s = (Double) b_ub.get(r) - (Double) Ax.get(r);
                        initVals[origLen + r] = Math.max(0.0, s);
                    }
                } else {
                    for (int r = 0; r < slackLen; r++) {
                        initVals[origLen + r] = 0.0;
                    }
                }
            }
            extendedInit = Linalg.vector(initVals);
        }
        // 使用四参数版本以传入热启动
        OptResult result = this.solveWithNonNegativeEqualConstraints(ss.getFirst(), ss.getSecond(), ss.getThird(), extendedInit);
        if (result == null) {
            return null;
        }
        // 只返回原始变量的解
        if (result.getOptimalPoint() != null && result.getOptimalPoint().length() > c.length()) {
            IVector originalSolution = result.getOptimalPoint().slice(0, c.length());
            // 必须保留原结果的收敛信息：直接 new OptResult(value, point) 会把失败结果
            // 标成 converged=true / reason="Manual construction"，掩盖「无可行解」
            return new OptResult.Builder(result.getOptimalValue(), originalSolution)
                    .converged(result.isConverged())
                    .convergenceReason(result.getConvergenceReason())
                    .iterations(result.getIterations())
                    .maxIterations(result.getMaxIterations())
                    .executionTimeMs(result.getExecutionTimeMs())
                    .functionEvaluations(result.getFunctionEvaluations())
                    .build();
        }
        return result;
    }
}