# 优化算法

[English](../en/Optimization-Algorithms.md) | **简体中文**

通过 `com.yishape.lab.math.optimize` 中的 `Opts` 门面提供的数学最优化求解器——批量优化器（L-BFGS、共轭梯度、DFP、最速下降）、在线优化器（SGD、Adam）、线搜索、线性/整数规划以及等式约束优化。

## 目录

- [概述](#概述)
- [选型指南](#选型指南)
- [快速上手](#快速上手)
- [包结构](#包结构)
- [核心接口](#核心接口)
- [主要算法](#主要算法)
- [高级特性](#高级特性)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [应用场景](#应用场景)
- [自动微分集成](#自动微分集成)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

优化算法包提供用于模型训练和科学计算的数学最优化求解器：L-BFGS、在线优化器（SGD、Adam 及其变体）、线搜索、线性规划、整数规划以及等式约束优化。入口是 `Opts` 静态门面（`Opts.lbfgs()`、`Opts.onlineAdam()`、`Opts.interPointLinProgSolver()` 等），另有 `Opts.mclp` / `Opts.mcqp` 实例子门面用于多目标 LP/QP。线性规划默认走 HiGHS 后端：`ILinProgSolver.of()` 返回 `HighsLinProgSolver`。

## 选型指南

### 按问题类型选择

| 问题类型 | 约束条件 | 推荐算法 |
|---------|---------|---------|
| 线性规划（LP）| 线性等式 / 不等式 | `RereSimplexLinProgSolver`（单纯形法）|
| 线性规划（大规模）| 线性等式 / 不等式 | `InteriorPointLinProgSolver`（内点法）|
| 二次规划（QP）| 线性约束 + 二次目标 | `IQpSolver` / `InteriorPointQpSolver` |
| 非线性规划（无约束）| 无 | `RereLBFGS`（首选）或 `RereSteepestDescent` |
| 非线性规划（有等式约束）| 等式约束 | `LagrangeMultiplierSolver` |
| 整数 / 组合优化 | 整数变量 | `RereIntegerProg` |
| 在线 / 流数据优化 | 每次一个样本 | `RereOnlineSGD` / `RereOnlineAdam` |

### 按场景选择

| 场景 | 推荐 | 原因 |
|------|------|------|
| 机器学习模型训练（通用）| `RereLBFGS` | 收敛快、鲁棒、适合中小规模 |
| 深度学习风格训练（SGD/Adam）| `RereOnlineAdam` | 适合大规模、稀疏梯度、深层网络 |
| 线性 / 逻辑回归 | `RereLBFGS` 或 `RereOnlineSGD` | 统计学习标准配置 |
| 支持向量机（SVM）| `RereOnlineSGD` | 大规模 SVM 训练 |
| 信号 / 图像去噪 | `RereSteepestDescent` | L1/L2 正则化平滑 |
| 经济学 / 金融优化 | `InteriorPointLinProgSolver` | 大规模 LP，数值稳定 |

### 快速参考

| 类 | 输入 | 输出 | 特点 |
|----|------|------|------|
| `RereLBFGS` | `IVector → Double`, `IVector → IVector` | `OptResult` | 拟牛顿，收敛快 |
| `RereSteepestDescent` | `IVector → Double`, `IVector → IVector` | `OptResult` | 梯度方向，简单 |
| `RereOnlineSGD` | 通过 `step()` 传入梯度 | `IVector` | 在线学习 |
| `RereOnlineAdam` | 通过 `step()` 传入梯度 | `IVector` | 自适应学习率 |
| `RereSimplexLinProgSolver` | LP 标准型 | `OptResult` | 单纯形，适合稀疏 LP |
| `InteriorPointLinProgSolver` | LP 标准型 | `OptResult` | 内点法，大规模 LP |
| `RereIntegerProg` | MILP 实例 | `OptResult` | 分支定界 |

## 快速上手

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.Opts;

public class OptimizationQuickStart {
    public static void main(String[] args) {
        // 线性规划：min 2*x1 + 3*x2，约束 x1 + x2 = 5, x1 >= 0, x2 >= 0
        IVector<Double> c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix<Double> A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector<Double> b_eq = Linalg.vector(new double[]{5.0});

        OptResult lp = Opts.interPointLinProgSolver().solveEq(c, A_eq, b_eq);
        System.out.println("LP 最优解: " + lp.getOptimalPoint()); // 约为 [5.0, 0.0]
        System.out.println("LP 最优值: " + lp.getOptimalValue()); // 约为 10.0

        // 无约束二次函数：min x^2 + y^2，走 Opts 门面
        IObjectiveFunction obj = x -> x.get(0) * x.get(0) + x.get(1) * x.get(1);
        IGradientFunction grd = x -> Linalg.vector(new double[]{2.0 * x.get(0), 2.0 * x.get(1)});
        OptResult nlp = Opts.lbfgs().optimize(Linalg.vector(new double[]{1.0, 2.0}), obj, grd);
        System.out.println("NLP 最优解: " + nlp.getOptimalPoint()); // 约为 [0.0, 0.0]
        System.out.println("NLP 最优值: " + nlp.getOptimalValue()); // 约为 0.0
    }
}
```

自定义目标函数 / 梯度接口见 [L-BFGS 优化器](#l-bfgs-优化器)，全部求解器见「主要算法」一节。

## 包结构

优化包按职责划分为多个子包：

- **`com.yishape.lab.math.optimize`**：核心接口与共享工具
  - 核心接口：`IOptimizer`、`IOnlineOptimizer`、`IObjectiveFunction`、`IGradientFunction`、`ILinProgSolver`、`IQpSolver`
  - 线搜索：`RereLineSearch`
  - 结果对象：`OptResult`
  - 门面：`Opts`（含 `Opts.mclp` / `Opts.mcqp` 子门面）
- **`com.yishape.lab.math.optimize.newton`**：拟牛顿族与在线优化器
  - L-BFGS：`RereLBFGS`（HPC 路径另有 `RustLBFGS`、`RustOWLQN`）
  - 在线优化器：`RereOnlineSGD`、`RereOnlineAdam` 及相关变体
  - 其他牛顿类方法：`RereConjugateGradient`、`RereDFP`、`RereSteepestDescent`
- **`com.yishape.lab.math.optimize.linpg`**：线性 / 整数规划
  - 内点法 LP：`InteriorPointLinProgSolver`
  - 单纯形法 LP：`RereSimplexLinProgSolver`
  - 拉格朗日乘数法 LP：`LangMultiplierLinProgSolver`
  - HiGHS 后端（`highs/`）：`HighsLinProgSolver`（`ILinProgSolver.of()` 默认）、`HighsIntegerProg`、`HighsNativeAdapt`
  - 整数规划：`RereIntegerProg`（`IIntegerProg`）
- **`com.yishape.lab.math.optimize.constraint`**：等式约束优化
  - 拉格朗日乘数求解器：`LagrangeMultiplierSolver`
- **`com.yishape.lab.math.optimize.admm`**：共识 ADMM（`ConsensusAdmm`）

## 核心接口

### IOptimizer 接口

批量优化器接口，用于一次性优化问题。

```java
public interface IOptimizer {
    /**
     * 求解数学最优化问题。
     * @param initX 初始点
     * @param objFun 目标函数计算法
     * @param grdFun 梯度计算法
     * @return 优化结果：最优值、最优点及详细统计
     */
    public OptResult optimize(IVector initX, IObjectiveFunction objFun, IGradientFunction grdFun);

    /**
     * 便捷重载：通过 AD 自动求梯度（内部使用 Opts.lbfgs()）。
     */
    public default OptResult optimize(IVector initX, Function<IDiffVector, IDiffVector> lossFun) {
        var res = AD.optimize(initX, lossFun, Opts.lbfgs());
        return res;
    }
}
```

### IOnlineOptimizer 接口

在线优化器接口，面向增量 / 流式学习。与 `IOptimizer` 不同，在线优化器维护内部状态，逐步接收样本。

```java
import com.yishape.lab.math.linalg.IVector;
import java.util.function.BiFunction;

public interface IOnlineOptimizer {
    /** 根据初始参数向量初始化优化器状态。 */
    void initialize(IVector initialParams);

    /**
     * 执行一步优化更新。
     * @param gradient 当前梯度向量
     * @return 更新后的参数向量
     */
    IVector step(IVector gradient);

    /**
     * 执行一步优化更新（带损失值，仅用于日志）。
     * @param gradient 当前梯度向量
     * @param loss 当前损失值
     * @return 更新后的参数向量
     */
    default IVector step(IVector gradient, float loss) {
        return step(gradient);
    }

    /**
     * 基于单个样本执行一步更新（数值梯度）。
     */
    default <T> IVector step(T sample, BiFunction<IVector, T, Double> lossFunction) {
        if (sample == null) {
            throw new IllegalArgumentException("数据样本不能为null");
        }
        if (lossFunction == null) {
            throw new IllegalArgumentException("损失函数不能为null");
        }

        // 计算当前参数的损失值
        IVector currentParams = getCurrentParams();
        float loss = lossFunction.apply(currentParams, sample).floatValue();

        // 计算梯度（数值梯度）
        IVector gradient = computeNumericalGradient(currentParams, sample, lossFunction);

        // 执行优化步骤（梯度 + 损失）
        return step(gradient, loss);
    }

    /**
     * 基于一批样本执行一步更新（平均损失与平均数值梯度）。
     */
    default <T> IVector step(T[] samples, BiFunction<IVector, T, Double> lossFunction) {
        if (samples == null || samples.length == 0) {
            throw new IllegalArgumentException("数据样本数组不能为空");
        }
        if (lossFunction == null) {
            throw new IllegalArgumentException("损失函数不能为null");
        }

        IVector currentParams = getCurrentParams();

        // 计算小批量的平均损失和平均梯度
        float totalLoss = 0.0f;
        IVector totalGradient = null;

        for (int i = 0; i < samples.length; i++) {
            T sample = samples[i];
            if (sample == null) {
                throw new IllegalArgumentException("数据样本数组中不能包含null元素");
            }

            float loss = lossFunction.apply(currentParams, sample).floatValue();
            totalLoss += loss;

            IVector gradient = computeNumericalGradient(currentParams, sample, lossFunction);

            if (totalGradient == null) {
                totalGradient = gradient.copy();
            } else {
                totalGradient = totalGradient.add(gradient);
            }
        }

        float averageLoss = totalLoss / samples.length;
        IVector averageGradient = totalGradient.multiplyByScalar(1.0 / samples.length);

        return step(averageGradient, averageLoss);
    }

    /**
     * 中心差分数值梯度。
     */
    default <T> IVector computeNumericalGradient(IVector params, T sample, BiFunction<IVector, T, Double> lossFunction) {
        float epsilon = 1e-6f;
        IVector gradient = params.copy().multiplyByScalar(0.0);

        // 对每个参数计算偏导数
        for (int i = 0; i < params.size(); i++) {
            float originalValue = (float) params.get(i);

            // 计算 f(x + ε)
            IVector paramsPlus = params.copy();
            paramsPlus.set(i, originalValue + epsilon);
            float lossPlus = lossFunction.apply(paramsPlus, sample).floatValue();

            // 计算 f(x - ε)
            IVector paramsMinus = params.copy();
            paramsMinus.set(i, originalValue - epsilon);
            float lossMinus = lossFunction.apply(paramsMinus, sample).floatValue();

            // 计算梯度分量: (f(x + ε) - f(x - ε)) / (2 * ε)
            float grad = (float) ((lossPlus - lossMinus) / (2.0 * epsilon));
            gradient.set(i, grad);
        }

        return gradient;
    }

    IVector getCurrentParams();
    void setCurrentParams(IVector params);
    double getCurrentLearningRate();
    void setLearningRate(double learningRate);
    int getCurrentStep();
    void reset();
    boolean isInitialized();

    default String getStateInfo() {
        return String.format("Step: %d, LR: %.6f, Initialized: %b",
                           getCurrentStep(), getCurrentLearningRate(), isInitialized());
    }

    IOnlineOptimizer clone();
}
```

### IObjectiveFunction 接口

```java
public interface IObjectiveFunction {
    /**
     * 计算目标函数值。
     * @param x 变量值
     * @return 目标函数值
     */
    public double computeObjective(IVector x);
}
```

### IGradientFunction 接口

```java
public interface IGradientFunction {
    /**
     * 计算梯度。
     * @param x 变量值
     * @return 梯度向量
     */
    public IVector computeGradient(IVector x);
}
```

### ILinProgSolver 接口

线性规划求解器接口。所有 solve 方法返回 `OptResult`（不是裸 `IVector`）。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;

public interface ILinProgSolver {
    /**
     * 求解带不等式与等式约束的线性规划。
     * @param c 目标函数系数向量
     * @param A_ub 不等式约束矩阵
     * @param b_ub 不等式约束右端向量
     * @param A_eq 等式约束矩阵
     * @param b_eq 等式约束右端向量
     * @param initX 可选初始点
     * @return 优化结果
     */
    OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX);

    default OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq) {
        IVector initX = Linalg.ones(c.length());
        return this.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
    }

    default OptResult solve(IVector c, IMatrix A_ub, IVector b_ub) {
        IVector initX = Linalg.ones(c.length());
        // 直接调用完整的solve方法，传入null表示没有等式约束
        return this.solve(c, A_ub, b_ub, null, null, initX);
    }

    default OptResult solveEq(IVector c, IMatrix A_eq, IVector b_eq) {
        return this.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);
    }

    default OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq) {
        IVector initX = Linalg.ones(c.length());
        return this.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq, initX);
    }

    default OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq, IVector initX) {
        return this.solve(c, null, null, A_eq, b_eq, initX);
    }
}
```

工厂方法（上文略去，以便接口可独立编译）：`ILinProgSolver.of()` 即 `of(LpSolverType.Highs)`，返回 `HighsLinProgSolver`；`ILinProgSolver.of(LpSolverType)` 将 `Highs` → `HighsLinProgSolver`（默认）、`Simplex` → `RereSimplexLinProgSolver`、`InnerPoints` → `InteriorPointLinProgSolver`（`LpSolverType` 为 null 时返回 `null`）。

## 主要算法

### L-BFGS 优化器

L-BFGS 优化器位于 `com.yishape.lab.math.optimize.newton` 包。

#### 算法原理

L-BFGS（Limited-memory BFGS）是一种拟牛顿法，通过近似 Hessian 逆矩阵构造搜索方向：

- **内存效率**：只存储有限数量的向量对，而不是完整 Hessian 矩阵
- **收敛速度**：超线性收敛，比梯度下降法快
- **适用性**：适合大规模优化问题

#### 数学原理

L-BFGS 是 BFGS 公式的有限内存版本：

1. **搜索方向**：
   ```
   p_k = -H_k * ∇f(x_k)
   ```

2. **BFGS 更新公式**：
   ```
   H_{k+1} = (I - ρ_k * s_k * y_k^T) * H_k * (I - ρ_k * y_k * s_k^T) + ρ_k * s_k * s_k^T
   ```
   其中：
   - `s_k = x_{k+1} - x_k`
   - `y_k = ∇f(x_{k+1}) - ∇f(x_k)`
   - `ρ_k = 1 / (y_k^T * s_k)`

3. **有限内存实现**：
   - 只存储最近的 `m` 个向量对 `(s_i, y_i)`
   - 通过双循环递归高效计算搜索方向

#### 类参数

```java
public class RereLBFGS implements IOptimizer {
    private int m = 10;                    // 内存大小（向量对数量）
    private double tolerance = 1e-6;       // 收敛容差
    private int maxIterations = 1000;      // 最大迭代次数
    private boolean trackHistory = true;   // 是否记录完整历史
}
```

#### 使用示例

```java
// 创建 L-BFGS 优化器（容差, maxSteps）
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);
// Opts.lbfgs 中内存大小 m 固定为 10（无 m 重载）

// 定义目标函数
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        // 示例：Rosenbrock 函数
        double x1 = x.get(0);
        double x2 = x.get(1);
        return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
    }
};

// 定义梯度函数
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);

        double[] grad = new double[2];
        grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
        grad[1] = 200 * (x2 - x1 * x1);

        return Linalg.vector(grad);
    }
};

// 初始点
IVector initX = Linalg.vector(new double[]{-1.0, -1.0});

// 执行优化
OptResult result = optimizer.optimize(initX, objFun, grdFun);

// 获取结果
double optimalValue = result.getOptimalValue();
IVector optimalPoint = result.getOptimalPoint();

System.out.println("最优值: " + optimalValue);
System.out.println("最优点: " + optimalPoint);
```

### 在线随机梯度下降优化器

在线 SGD 位于 `com.yishape.lab.math.optimize.newton` 包，实现 `IOnlineOptimizer`。

#### 算法原理

在线 SGD（Online Stochastic Gradient Descent）面向流式数据和增量学习：

- **在线学习**：逐步接收数据样本并更新模型参数
- **内存效率**：维护内部状态，支持流式处理
- **动量支持**：可选动量加速收敛
- **权重衰减**：可选 L2 正则化

#### 数学原理

更新规则：

1. **基础 SGD**：
   ```
   θ_{t+1} = θ_t - α * ∇f(θ_t)
   ```

2. **带动量的 SGD**：
   ```
   v_t = μ * v_{t-1} + ∇f(θ_t)
   θ_{t+1} = θ_t - α * v_t
   ```

3. **带权重衰减的 SGD**：
   ```
   θ_{t+1} = θ_t - α * (∇f(θ_t) + λ * θ_t)
   ```

其中：
- `α` 是学习率
- `μ` 是动量系数
- `λ` 是权重衰减系数

#### 类参数

```java
public class RereOnlineSGD implements IOnlineOptimizer {
    private double learningRate = 0.01;      // 学习率
    private float momentum = 0.0f;           // 动量系数
    private float weightDecay = 0.0f;        // 权重衰减
    private float lrDecayRate = 0.0f;        // 学习率衰减率
    private int lrDecayStep = 0;             // 学习率衰减步长
    private boolean verbose = false;         // 详细输出
}
```

#### 使用示例

```java
// 创建在线 SGD 优化器（学习率、动量、权重衰减）
RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
optimizer.setLearningRate(0.01);              // 原构造函数参数
optimizer.setMomentum(0.9f);                  // 原构造函数参数
optimizer.setWeightDecay(0.0001f);            // 原构造函数参数

// 可选：设置参数
optimizer.setVerbose(true);                    // 详细输出
optimizer.setLrDecayRate(0.1f);               // 学习率衰减率
optimizer.setLrDecayStep(1000);               // 学习率衰减步长

// 初始化优化器
IVector initialParams = Linalg.vector(new double[]{0.0, 0.0});
optimizer.initialize(initialParams);

// 在线学习循环
for (int i = 0; i < numIterations; i++) {
    // 计算梯度
    IVector gradient = computeGradient(optimizer.getCurrentParams());

    // 计算损失
    float loss = (float) computeLoss(optimizer.getCurrentParams());

    // 执行一步优化
    IVector updatedParams = optimizer.step(gradient, loss);

    // 检查收敛
    if (loss < tolerance) {
        break;
    }
}

// 获取最终参数
IVector finalParams = optimizer.getCurrentParams();
```

### 在线 Adam 优化器

在线 Adam 位于 `com.yishape.lab.math.optimize.newton` 包，实现 `IOnlineOptimizer`。

#### 算法原理

在线 Adam（Adaptive Moment Estimation）结合动量与逐参数自适应学习率：

- **自适应学习率**：为每个参数维护独立学习率
- **动量机制**：一阶矩估计（梯度的指数移动平均）
- **二阶矩估计**：梯度平方的指数移动平均
- **偏差修正**：对一阶和二阶矩估计进行偏差修正

#### 数学原理

Adam 更新规则：

1. **计算梯度**：
   ```
   g_t = ∇f(θ_t)
   ```

2. **一阶矩**：
   ```
   m_t = β₁ * m_{t-1} + (1 - β₁) * g_t
   ```

3. **二阶矩**：
   ```
   v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²
   ```

4. **偏差修正**：
   ```
   m̂_t = m_t / (1 - β₁ᵗ)
   v̂_t = v_t / (1 - β₂ᵗ)
   ```

5. **参数更新**：
   ```
   θ_{t+1} = θ_t - α * m̂_t / (√v̂_t + ε)
   ```

其中：
- `α` 是学习率
- `β₁` 是一阶矩衰减率（通常 0.9）
- `β₂` 是二阶矩衰减率（通常 0.999）
- `ε` 是数值稳定性常数（通常 1e-8）

#### 类参数

```java
public class RereOnlineAdam implements IOnlineOptimizer {
    private double learningRate = 0.001;     // 学习率
    private float beta1 = 0.9f;              // 一阶矩衰减率
    private float beta2 = 0.999f;            // 二阶矩衰减率
    private float epsilon = 1e-8f;           // 数值稳定性常数
    private float weightDecay = 0.0f;        // 权重衰减
    private boolean amsgrad = false;         // 是否使用 AMSGrad 变体
    private float lrDecayRate = 0.0f;        // 学习率衰减率
    private int lrDecayStep = 0;             // 学习率衰减步长
    private boolean verbose = false;         // 详细输出
}
```

#### 使用示例

```java
// 创建在线 Adam 优化器（lr, beta1, beta2, epsilon, weight decay）
RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam(0.001, 0.9f, 0.999f);
optimizer.setEpsilon(1e-8f);                  // 原构造函数参数
optimizer.setWeightDecay(0.0001f);            // 原构造函数参数

// 可选：设置参数
optimizer.setVerbose(true);                    // 详细输出
optimizer.setAmsgrad(false);                   // 是否使用 AMSGrad
optimizer.setLrDecayRate(0.1f);               // 学习率衰减率
optimizer.setLrDecayStep(1000);               // 学习率衰减步长

// 初始化优化器
IVector initialParams = Linalg.vector(new double[]{0.0, 0.0});
optimizer.initialize(initialParams);

// 在线学习循环
for (int i = 0; i < numIterations; i++) {
    IVector gradient = computeGradient(optimizer.getCurrentParams());
    float loss = (float) computeLoss(optimizer.getCurrentParams());
    IVector updatedParams = optimizer.step(gradient, loss);
    if (loss < tolerance) {
        break;
    }
}

// 获取最终参数
IVector finalParams = optimizer.getCurrentParams();
```

### 线搜索

`RereLineSearch` 位于 `com.yishape.lab.math.optimize` 包。

#### 算法原理

线搜索是沿搜索方向确定步长的一维搜索。常用变体：

- **Armijo 线搜索**：基于函数值下降的充分条件
- **Wolfe 线搜索**：函数值下降 + 曲率条件
- **Goldstein 线搜索**：基于函数值下降的简单线搜索

#### 数学原理

求满足以下条件的步长 `α`：

1. **Armijo 条件**：
   ```
   f(x + αp) ≤ f(x) + c₁α∇f(x)^T p
   ```

2. **Wolfe 条件**：
   ```
   f(x + αp) ≤ f(x) + c₁α∇f(x)^T p
   ∇f(x + αp)^T p ≥ c₂∇f(x)^T p
   ```
   其中 `0 < c₁ < c₂ < 1`

#### 类参数

```java
public class RereLineSearch {
    private double c1 = 1e-4;                  // Armijo 条件参数
    private double c2 = 0.9;                   // Wolfe 条件参数
    private double initialStepSize = 1.0;      // 初始步长
    private int maxLineSearchIterations = 40;  // 线搜索最大迭代次数
    private int maxZoomIterations = 30;        // zoom 最大迭代次数
    private boolean strongWolfeEnabled = true; // 强 Wolfe 条件
}
```

#### 使用示例

```java
// 创建线搜索器：c1, c2, initialStepSize
RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);

// 定义目标函数
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        // 示例：二次函数
        double x1 = x.get(0);
        double x2 = x.get(1);
        return x1 * x1 + x2 * x2;
    }
};

// 定义梯度函数
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return Linalg.vector(new double[]{2 * x1, 2 * x2});
    }
};

// 当前点和搜索方向
IVector currentPoint = Linalg.vector(new double[]{2.0, 2.0});
IVector searchDirection = Linalg.vector(new double[]{-1.0, -1.0});
IVector currentGradient = grdFun.computeGradient(currentPoint);

// 执行线搜索
double optimalStep = lineSearcher.search(currentPoint, searchDirection, objFun, grdFun, currentGradient);

System.out.println("最优步长: " + optimalStep);

// 新点
IVector newPoint = currentPoint.add(searchDirection.multiplyByScalar(optimalStep));
System.out.println("新点: " + newPoint);
System.out.println("函数值变化: " + (objFun.computeObjective(newPoint) - objFun.computeObjective(currentPoint)));
```

### 约束优化

约束优化类位于 `com.yishape.lab.math.optimize.constraint` 包。

#### 拉格朗日乘数法

拉格朗日乘数法通过包装基础 `IOptimizer` 求解带等式约束的优化问题。

##### 算法原理

对于约束优化问题：

```
minimize f(x)
subject to g(x) = 0
```

将其转换为无约束问题：

```
L(x, λ) = f(x) + λ^T g(x)
```

##### 类参数

```java
public class LagrangeMultiplierSolver implements IOptimizer {
    private IOptimizer baseOptimizer;          // 基础优化器
    private IMatrix A_eq;                      // 线性等式约束系数
    private IVector b_eq;                      // 线性等式约束值
    private double penaltyFactor = 1.0;        // 惩罚因子
    private double penaltyIncreaseRate = 10.0; // 惩罚因子增长速率
    private int maxPenaltyIterations = 100;    // 最大惩罚迭代次数
}
```

##### 使用示例

```java
// 约束: x1 + x2 = 1
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{1.0});

// 创建拉格朗日乘数求解器
LagrangeMultiplierSolver solver = new LagrangeMultiplierSolver(A_eq, b_eq);

// 可选：设置参数
solver.setPenaltyFactor(1.0);         // 惩罚因子
solver.setPenaltyIncreaseRate(10.0);  // 惩罚因子增长速率
solver.setMaxPenaltyIterations(100);  // 最大惩罚迭代次数

// 定义目标函数
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return x1 * x1 + x2 * x2;  // minimize x1^2 + x2^2
    }
};

// 定义梯度函数
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return Linalg.vector(new double[]{2 * x1, 2 * x2});
    }
};

// 初始点
IVector initX = Linalg.vector(new double[]{0.5, 0.5});

// 执行约束优化
OptResult result = solver.optimize(initX, objFun, grdFun);

double optimalValue = result.getOptimalValue();
IVector optimalPoint = result.getOptimalPoint();

System.out.println("最优值: " + optimalValue);
System.out.println("最优点: " + optimalPoint);
```

### 线性规划

线性规划求解器位于 `com.yishape.lab.math.optimize.linpg` 包。

#### 单纯形法

单纯形法是求解线性规划的经典算法。

##### 算法原理

标准形式的线性规划：

```
minimize c^T x
subject to Ax = b, x ≥ 0
```

单纯形法在可行域顶点之间移动寻找最优解。

##### 类参数

```java
public class RereSimplexLinProgSolver implements ISimplexLinProgSolver { // ISimplexLinProgSolver 继承 ILinProgSolver
    private static final double DEFAULT_EPSILON = 1e-8;   // 比较容差
    private static final int DEFAULT_ULPS = 10;           // ULP 容差
    private static final double DEFAULT_CUT_OFF = 1e-12;  // 主元截断
    private static final int MAX_ITERATIONS = 10000;      // 最大迭代次数
}
```

##### 使用示例

```java
// 创建单纯形法求解器
ILinProgSolver solver = Opts.simplexLinProgSolver();

// minimize 2*x1 + 3*x2
// subject to x1 + x2 = 5, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{2.0, 3.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{5.0});

// 求解
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("最优解: " + optimalSolution);
System.out.println("最优值: " + optimalValue);
```

#### 内点法

内点法是另一种高效的线性规划算法，用对数障碍函数处理不等式约束。

##### 类参数

```java
public class InteriorPointLinProgSolver implements ILinProgSolver {
    private static final double MU_DECAY = 0.9;        // 障碍参数衰减因子
    private static final double MU_INITIAL = 1.0;      // 障碍参数初始值
    private static final double MU_MIN = 1e-10;        // 障碍参数最小值
    private static final double TOLERANCE = 1e-6;      // 收敛容差
    private static final int MAX_ITERATIONS = 100;     // 最大迭代次数
}
```

##### 使用示例

```java
// 创建内点法求解器（Opts.interPointLinProgSolver() 返回同一实现）
InteriorPointLinProgSolver solver = new InteriorPointLinProgSolver();

// minimize 2*x1 + 3*x2
// subject to x1 + x2 = 5, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{2.0, 3.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{5.0});

// 求解
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("最优解: " + optimalSolution);
System.out.println("最优值: " + optimalValue);
```

#### 拉格朗日乘数法线性规划求解器

`LangMultiplierLinProgSolver` 将拉格朗日乘数法与非负约束的障碍函数处理相结合。

##### 类参数

```java
public class LangMultiplierLinProgSolver implements ILinProgSolver {
    private static final double MU_DECAY = 0.9;        // 障碍参数衰减因子
    private static final double MU_INITIAL = 1.0;      // 障碍参数初始值
    private static final double MU_MIN = 1e-10;        // 障碍参数最小值
    private static final double TOLERANCE = 1e-8;      // 收敛容差
    private static final int MAX_ITERATIONS = 100;     // 最大迭代次数
}
```

##### 使用示例

```java
// 创建拉格朗日乘数法线性规划求解器
LangMultiplierLinProgSolver solver = new LangMultiplierLinProgSolver();

// minimize x1 + 2*x2
// subject to x1 + x2 = 3, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{1.0, 2.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{3.0});

// 等式约束用 solveEq（三参 solve 面向 A_ub / b_ub）
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("最优解: " + optimalSolution);
System.out.println("最优值: " + optimalValue);
```

### 整数规划

整数规划求解器位于 `com.yishape.lab.math.optimize.linpg` 包。

整数规划是线性规划的扩展，要求部分或全部变量取整数值。本实现使用分支定界法（Branch and Bound）。

#### 算法原理

分支定界法：

1. **松弛求解**：先求解线性规划松弛问题
2. **分支**：对非整数变量进行分支，创建子问题
3. **定界**：用下界剪枝，缩小搜索空间
4. **剪枝策略**：
   - 深度剪枝：限制搜索深度
   - 界限剪枝：下界超过已知最优值
   - 最优性间隙剪枝：间隙满足配置的容忍度

#### 类参数

```java
public class RereIntegerProg implements IIntegerProg {
    private static final double DEFAULT_TOLERANCE = 1e-6;      // 默认收敛容差
    private static final int DEFAULT_MAX_ITERATIONS = 5000;    // 默认最大迭代次数

    private ILinProgSolver baseSolver;                          // 基础线性规划求解器
    private Set<Integer> integerVariables;                      // 整数变量索引集合
    private Set<Integer> binaryVariables;                       // 0-1 变量索引集合
    private double tolerance = DEFAULT_TOLERANCE;               // 收敛容差
    private int maxIterations = DEFAULT_MAX_ITERATIONS;         // 最大迭代次数
    private boolean verbose = false;                            // 详细输出
    private double gapTolerance = 1e-3;                         // 最优性间隙容忍度
    private int maxDepth = 50;                                  // 最大搜索深度
}
```

#### 主要方法

##### 设置整数变量

```java
// 设置单个整数变量
solver.setIntegerVariable(0);

// 添加多个整数变量
solver.addIntegerVariables(0, 1, 2);

// 设置所有变量为整数
solver.setAllVariablesInteger();
```

##### 设置二进制变量

```java
// 设置单个 0-1 变量
solver.setBinaryVariable(0);

// 添加多个 0-1 变量
solver.addBinaryVariables(0, 1, 2);

// 设置所有变量为 0-1
solver.setAllVariablesBinary();
```

##### 配置算法参数

```java
// 收敛容差
solver.setTolerance(1e-8);

// 最大迭代次数
solver.setMaxIterations(500);

// 详细输出
solver.setVerbose(true);

// 最优性间隙容忍度
solver.setGapTolerance(1e-4);

// 最大搜索深度
solver.setMaxDepth(30);
```

#### 使用示例

##### 纯整数规划

```java
// 创建整数规划求解器
IIntegerProg solver = Opts.intLinProgSolver();

// minimize x1 + x2
// subject to x1 + x2 = 3, x1 >= 0, x2 >= 0, x1, x2 in Z
IVector c = Linalg.vector(new double[]{1.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{3.0});

// 标记两个变量为整数
solver.addIntegerVariables(0, 1);

// 等式约束调用 solveEq，不等式约束调用 solve
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("最优整数解: " + optimalSolution);
System.out.println("最优值: " + optimalValue);
```

##### 混合整数规划

```java
// 创建混合整数规划求解器
IIntegerProg solver = Opts.intLinProgSolver();

// minimize 2*x1 + x2
// subject to x1 + x2 = 2.5, x1 >= 0, x2 >= 0, x1 in Z（x2 为连续变量）
IVector c = Linalg.vector(new double[]{2.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{2.5});

// 只设置 x1 为整数变量
solver.setIntegerVariable(0);

// 配置求解器参数
solver.setVerbose(true);
// setMaxIterations 未在 IIntegerProg 上暴露（分支定界迭代上限）

// 等式约束调用 solveEq，不等式约束调用 solve
OptResult result = solver.solveEq(c, A_eq, b_eq);

System.out.println("混合整数解: " + result.getOptimalPoint());
System.out.println("最优值: " + result.getOptimalValue());
```

##### 复杂整数规划问题

```java
// 创建整数规划求解器
IIntegerProg solver = Opts.intLinProgSolver();

// minimize 3*x1 + 2*x2 + x3
// subject to: x1 + x2 + x3 = 4
//             2*x1 + x2 = 5
//             x1, x2, x3 >= 0, all integer
IVector c = Linalg.vector(new double[]{3.0, 2.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},
    {2.0, 1.0, 0.0}
});
IVector b_eq = Linalg.vector(new double[]{4.0, 5.0});

// 所有变量为整数
solver.setAllVariablesInteger();

// 高级参数（tolerance / gapTolerance / maxDepth 未在 IIntegerProg 上暴露）
solver.setVerbose(true);

// 求解
OptResult result = solver.solveEq(c, A_eq, b_eq);

System.out.println("复杂整数规划解: " + result.getOptimalPoint());
System.out.println("最优值: " + result.getOptimalValue());
```

##### 使用不同的基础求解器

```java
// 使用内点法作为基础 LP 求解器
RereIntegerProg solver = Opts.integerProg(Opts.interPointLinProgSolver());

// 或使用单纯形法（默认）
RereIntegerProg solver2 = Opts.integerProg(Opts.simplexLinProgSolver());

// 设置整数变量并求解
solver.addIntegerVariables(0, 1);
OptResult result = solver.solveEq(c, A_eq, b_eq);
System.out.println("最优值: " + result.getOptimalValue());
System.out.println("最优点: " + result.getOptimalPoint());
```

##### 0-1 整数规划

```java
// 创建 0-1 整数规划求解器
IIntegerProg solver = Opts.intLinProgSolver();

// minimize -3*x1 - 2*x2（等价于 maximize 3*x1 + 2*x2）
// subject to: x1 + x2 <= 1
//             x1, x2 ∈ {0, 1}
IVector c = Linalg.vector(new double[]{-3.0, -2.0});
IMatrix A_ub = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_ub = Linalg.vector(new double[]{1.0});

// 所有变量为 0-1
solver.setAllVariablesBinary();

// 配置求解器参数
solver.setVerbose(true);
// setMaxDepth 未在 IIntegerProg 上暴露

// 求解（不等式形式：A_ub, b_ub，可选 A_eq, b_eq）
OptResult result = solver.solve(c, A_ub, b_ub, null, null);

System.out.println("0-1 整数规划解: " + result.getOptimalPoint());
System.out.println("最优值: " + (-result.getOptimalValue())); // 取负数得到最大化问题的真实最优值
```

#### 性能特性

##### 算法优化

- **智能分支策略**：最大小数部分选择分支变量
- **多重剪枝**：深度剪枝、界限剪枝、间隙剪枝
- **优先队列**：按下界排序节点
- **内存效率**：紧凑的节点存储与变量界限管理

##### 收敛性能

- **全局最优**：分支定界保证找到全局最优解
- **可配置精度**：自定义收敛容差和间隙容忍度
- **深度控制**：防止过深搜索
- **详细监控**：可选详细输出

#### 应用场景

##### 运筹学

- 生产计划优化
- 资源分配问题
- 调度问题
- 网络流优化

##### 组合优化

- 背包问题
- 旅行商问题
- 设施选址问题
- 图着色问题

##### 金融工程

- 投资组合优化
- 风险管理
- 资本配置
- 交易策略优化

### 共轭梯度法

共轭梯度法位于 `com.yishape.lab.math.optimize.newton` 包，对大规模线性系统和二次优化问题高效。

#### 算法原理

共轭梯度法通过构造共轭方向加速收敛：

```
p_{k+1} = -r_{k+1} + β_k p_k
```

其中 `r_k` 是残差向量，`β_k` 是共轭系数。

#### 类参数

```java
public class RereConjugateGradient implements IOptimizer {
    private double tolerance = 1e-6;         // 收敛容差
    private int maxIterations = 1000;        // 最大迭代次数
    private double restartThreshold = 0.5;   // 自适应重启阈值
    private boolean useAdaptiveRestart = true;
}
```

#### 使用示例

```java
// 创建共轭梯度优化器
IOptimizer optimizer = Opts.conjugateGradient();
// 可选 setter（maxIterations / tolerance / restartThreshold）与类默认值一致；
// Opts.conjugateGradient() 无参数重载

// 二次目标函数: f(x) = 0.5 * x^T A x - b^T x
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        IVector Ax = A.mmul(x);
        return 0.5 * x.innerProductValue(Ax) - b.innerProductValue(x);
    }
};

IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        // ∇f(x) = A x - b
        return A.mmul(x).sub(b);
    }
};

// 初始点
IVector initX = Linalg.vector(new double[]{0.0, 0.0});

// 执行优化
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("最优值: " + result.getOptimalValue());
System.out.println("最优点: " + result.getOptimalPoint());
```

### DFP 算法

DFP（Davidon-Fletcher-Powell）位于 `com.yishape.lab.math.optimize.newton` 包，是近似 Hessian 逆的拟牛顿法。

#### 算法原理

DFP 的 Hessian 逆更新公式：

```
H_{k+1} = H_k + (s_k s_k^T)/(s_k^T y_k) - (H_k y_k y_k^T H_k)/(y_k^T H_k y_k)
```

其中：
- `s_k = x_{k+1} - x_k`（位置差）
- `y_k = ∇f(x_{k+1}) - ∇f(x_k)`（梯度差）
- `H_k` 是 Hessian 逆的近似

#### 类参数

```java
public class RereDFP implements IOptimizer {
    private double tolerance = 1e-6;        // 收敛容差
    private int maxIterations = 1000;       // 最大迭代次数
}
```

#### 使用示例

```java
// 创建 DFP 优化器
IOptimizer optimizer = Opts.dfp();
// 可选 setter（maxIterations / tolerance）与类默认值一致；
// Opts.dfp() 无参数重载

// Rosenbrock 目标函数
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
    }
};

IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);

        double[] grad = new double[2];
        grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
        grad[1] = 200 * (x2 - x1 * x1);

        return Linalg.vector(grad);
    }
};

// 初始点
IVector initX = Linalg.vector(new double[]{-1.0, -1.0});

// 执行优化
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("最优值: " + result.getOptimalValue());
System.out.println("最优点: " + result.getOptimalPoint());
```

### 最速下降法

最速下降法位于 `com.yishape.lab.math.optimize.newton` 包，是最基本的梯度下降算法。

#### 类参数

```java
public class RereSteepestDescent implements IOptimizer {
    private double tolerance = 1e-6;        // 收敛容差
    private int maxIterations = 1000;       // 最大迭代次数
    private double initialStepSize = 1.0;   // 初始步长
}
```

#### 使用示例

```java
// 创建最速下降优化器
IOptimizer optimizer = Opts.steepestDescent();
// 默认值：tolerance=1e-6, maxIterations=1000, initialStepSize=1.0
// Opts.steepestDescent() 无参数重载

// 执行优化（initX / objFun / grdFun 定义见上文）
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("最优值: " + result.getOptimalValue());
System.out.println("最优点: " + result.getOptimalPoint());
```

## 高级特性

### 参数配置

#### L-BFGS 参数

```java
// 优化参数（容差, maxSteps）
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);
// Opts.lbfgs 中存储的历史信息对数 m 固定为 10
```

#### 在线 SGD 参数

```java
RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();

// 基础参数
optimizer.setLearningRate(0.01);         // 学习率（double）
optimizer.setMomentum(0.9f);             // 动量系数（float）
optimizer.setWeightDecay(0.0001f);       // 权重衰减（float）

// 学习率调度
optimizer.setLrDecayRate(0.1f);          // 衰减率（float）
optimizer.setLrDecayStep(1000);          // 衰减步长（int）

// 输出控制
optimizer.setVerbose(true);              // 详细输出
```

#### 在线 Adam 参数

```java
RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam(0.001, 0.9f, 0.999f);

// 基础参数
optimizer.setLearningRate(0.001);        // 学习率（double）
optimizer.setBeta1(0.9f);                // 一阶矩衰减（float）
optimizer.setBeta2(0.999f);              // 二阶矩衰减（float）
optimizer.setEpsilon(1e-8f);             // 数值稳定性常数（float）
optimizer.setWeightDecay(0.0001f);       // 权重衰减（float）

// 高级参数
optimizer.setAmsgrad(false);             // 是否使用 AMSGrad

// 学习率调度
optimizer.setLrDecayRate(0.1f);          // 衰减率（float）
optimizer.setLrDecayStep(1000);          // 衰减步长（int）

// 输出控制
optimizer.setVerbose(true);              // 详细输出
```

#### 线搜索参数

```java
// c1: Armijo 条件参数（默认: 1e-4）
// c2: Wolfe 条件参数（默认: 0.9）
// initialStepSize: 初始步长（默认: 1.0）
RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);
```

### 收敛监控

#### L-BFGS 收敛监控

```java
// 创建 L-BFGS 优化器（容差, maxSteps）
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);

// 执行优化并监控收敛
OptResult result = optimizer.optimize(initX, objFun, grdFun);

// 检查最终梯度范数（norm2() 返回单元素 IVector，应使用 norm2Value()）
IVector finalGradient = grdFun.computeGradient(result.getOptimalPoint());
double gradientNorm = finalGradient.norm2Value();
System.out.println("最终梯度范数: " + gradientNorm);
System.out.println("是否收敛: " + (gradientNorm < 1e-6));
```

#### 在线优化器收敛监控

```java
// 创建在线优化器
IOnlineOptimizer optimizer = Opts.onlineAdam();
optimizer.setLearningRate(0.001);
// setVerbose 未在 IOnlineOptimizer 上暴露

// 初始化
optimizer.initialize(initialParams);

// 在线学习循环
double previousLoss = Double.MAX_VALUE;
for (int i = 0; i < maxIterations; i++) {
    IVector gradient = computeGradient(optimizer.getCurrentParams());
    double currentLoss = computeLoss(optimizer.getCurrentParams());

    optimizer.step(gradient, (float) currentLoss);

    if (Math.abs(currentLoss - previousLoss) < 1e-8) {
        System.out.println("损失收敛在第 " + i + " 步");
        break;
    }

    if (currentLoss < 1e-6) {
        System.out.println("达到目标损失在第 " + i + " 步");
        break;
    }

    previousLoss = currentLoss;
}
```

### 自定义目标函数

#### 线性回归目标函数

注意：`IVector` 的归约方法 `sum()`、`norm2()`、`innerProduct()` 返回单元素 `IVector`。需要 `double` 时请用标量访问器 `sumValue()`、`norm2Value()`、`meanValue()`、`innerProductValue()`。元素访问是 `x.get(i)`（原始 `double`）；减法方法名是 `sub`，不是 `subtract`。

```java
public class LinearRegressionObjective implements IObjectiveFunction, IGradientFunction {
    private IMatrix X;
    private IVector y;
    private double lambda1;  // L1 正则化系数
    private double lambda2;  // L2 正则化系数

    public LinearRegressionObjective(IMatrix X, IVector y, double lambda1, double lambda2) {
        this.X = X;
        this.y = y;
        this.lambda1 = lambda1;
        this.lambda2 = lambda2;
    }

    @Override
    public double computeObjective(IVector w) {
        // 计算预测值
        IVector yPred = X.mmul(w);

        // 计算残差（IVector.sub，不是 subtract）
        IVector residuals = yPred.sub(y);

        // 均方误差（sum() 返回 IVector，应使用 sumValue()）
        double mse = residuals.square().sumValue() / (2 * X.getRowNum());

        // 正则化项
        double l1Reg = lambda1 * w.abs().sumValue();
        double l2Reg = lambda2 * w.square().sumValue() / 2;

        return mse + l1Reg + l2Reg;
    }

    @Override
    public IVector computeGradient(IVector w) {
        IVector yPred = X.mmul(w);
        IVector residuals = yPred.sub(y);

        IVector grad = X.transpose().mmul(residuals).divideByScalar(X.getRowNum());

        if (lambda1 > 0) {
            IVector l1Grad = w.sign().multiplyByScalar(lambda1);
            grad = grad.add(l1Grad);
        }

        if (lambda2 > 0) {
            IVector l2Grad = w.multiplyByScalar(lambda2);
            grad = grad.add(l2Grad);
        }

        return grad;
    }
}

// 使用自定义目标函数（该类同时实现两个接口，传同一实例即可）
LinearRegressionObjective objFun = new LinearRegressionObjective(X, y, 0.01, 0.1);
IOptimizer optimizer = Opts.lbfgs();
OptResult result = optimizer.optimize(initW, objFun, objFun);
System.out.println("最优值: " + result.getOptimalValue());
System.out.println("最优点: " + result.getOptimalPoint());
```

## 性能特性

### 收敛性能

- **L-BFGS**：超线性收敛，适合大规模问题
- **在线 SGD**：线性收敛，适合在线学习
- **在线 Adam**：自适应收敛，适合非凸优化
- **线搜索**：保证函数值下降，提高优化稳定性
- **内存效率**：有限内存实现，适合高维问题

### 数值稳定性

- AD 路径上的梯度裁剪（`IDiffTensor.clipGradNorm` / `IDiffTensor.clipGradValue`）防止梯度爆炸
- 步长控制有助于收敛
- 条件数检查提高稳定性

### 并行化支持

- 向量运算并行化（SIMD）
- 矩阵运算优化（可用时走 HPC GEMM）
- 多线程支持（未来版本）

## 注意事项

1. **初始点选择**：合适的初始点有助于快速收敛
2. **参数调优**：根据问题特点调整优化参数
3. **收敛判断**：合理设置收敛条件
4. **数值精度**：注意浮点数精度限制

## 扩展性

优化算法包设计支持扩展：

- 新的优化算法（Adam、RMSprop、LAMB 等已作为在线优化器提供）
- 自适应参数调整
- 分布式优化支持（`ConsensusAdmm`）
- GPU 加速优化（v0.3.7 暂时移除，未来版本可能回归）

## 应用场景

### 机器学习

- 模型参数优化
- 损失函数最小化
- 特征选择优化
- 在线 / 增量学习
- 流式数据处理

### 科学计算

- 函数最优化
- 参数估计
- 数值求解

### 工程优化

- 设计参数优化
- 控制系统优化
- 资源分配优化

## 自动微分集成

对于本需手写梯度的优化问题，可使用 `AD.optimize()` 自动推导梯度：

```java
// 传统方式：需手写 objFun + grdFun（约 30 行代码）
// AD 方式：只需定义 loss（约 5 行代码）
var result = AD.optimize(w0,
    w -> Xc.matmul(w).sub(y).square().mean(),  // MSE 损失
    Opts.lbfgs()
);
var optimal = result.getOptimalPoint();
```

`AD.optimize()` 支持所有 `IOptimizer` 优化器（L-BFGS、DFP、共轭梯度、最速下降）。在线优化器（SGD、Adam）通过 `AD.autogradOptimizer()` 和 `AD.onlineLearn()` 集成。详见 [Autodiff-Reference](Autodiff-Reference.md)。

## 常见问题

### Q1: 线性规划（LP）和非线性规划（NLP/UNLP）该用哪个？

| 问题类型 | 约束 / 目标 | 推荐求解器 |
|---------|----------|-----------|
| 线性规划（LP）| 线性约束 + 线性目标 | `RereSimplexLinProgSolver`（单纯形法）或 `InteriorPointLinProgSolver`（内点法）|
| 整数规划（ILP）| LP + 整数变量 | `RereIntegerProg` |
| 非线性规划（NLP）| 非线性约束或目标 | `RereLBFGS` / `RereSteepestDescent` |

**快速判断**：约束和目标函数都是一次多项式（直线 / 平面）→ 线性规划；否则是非线性规划。

### Q2: 单纯形法和内点法该用哪个？

| 方法 | 适合场景 | 特点 |
|------|---------|------|
| **单纯形法** | 稀疏矩阵、中等规模 | 对某些问题收敛快，但最坏情况指数时间 |
| **内点法** | 大规模问题、稠密矩阵 | 保证多项式时间收敛，稳定 |

**实际建议**：先用内点法（`InteriorPointLinProgSolver`），除非已知问题适合单纯形且规模较小。

### Q3: L-BFGS 和梯度下降该用哪个？

**几乎总是 L-BFGS 更快更好**：

- L-BFGS 是拟牛顿法，用历史曲率信息近似 Hessian，在强凸函数上接近二阶收敛速度
- 梯度下降是严格一阶方法，收敛较慢

L-BFGS 的限制：需要目标函数可导（有梯度）。若目标函数不可导，用 `RereSteepestDescent` 或 SGD/Adam。

### Q4: 优化不收敛怎么办？

排查顺序：

1. **初始点问题** → 换一个初始点试试（随机初始化或用物理意义推断）
2. **梯度计算错误** → 用有限差分验证：`RereMathUtil.allClose(givenGrad, numericalGrad, 1e-3, 1e-6)`
3. **步长过大** → 在线优化器（仅 `IOnlineOptimizer`）可降低学习率（`optimizer.setLearningRate(1e-4)`）；批量优化器（如 `Opts.lbfgs()`）步长由线搜索驱动，可用 `Opts.lbfgs(tolerance, maxSteps)` 收紧收敛条件
4. **目标函数非凸** → 多次随机初始化，取最优结果
5. **约束冲突** → 检查约束是否允许可行域存在

### Q5: 约束优化怎么处理？

用 `LagrangeMultiplierSolver` 包装基础优化器处理等式约束。更复杂的情况：

1. **等式约束** → 拉格朗日乘数法（`optimize.constraint` 包的 `LagrangeMultiplierSolver`）
2. **LP 等式约束** → `ILinProgSolver.solveEq(...)` 或 `LangMultiplierLinProgSolver`
3. **不等式约束** → 序列二次规划（SQP）或惩罚函数法

## 示例

可直接运行的完整程序见 [Optimization-Examples](examples/Optimization-Examples.md)。

## 相关文档

- [机器学习](Machine-Learning.md) — `ML` 门面中调用这些优化器的训练循环
- [自动微分参考](Autodiff-Reference.md) — `AD.optimize()` 与自动梯度推导
- [优化示例](examples/Optimization-Examples.md) — 完整示例程序
- [矩阵运算](Matrix-Operations.md) — 作为优化器输入的 `Linalg` 向量与矩阵
