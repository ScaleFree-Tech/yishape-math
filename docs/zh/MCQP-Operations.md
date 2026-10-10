# 多目标二次规划（MCQP）

[English](../en/MCQP-Operations.md) | **简体中文**

通过 `com.yishape.lab.math.optimize` 中的 `Opts.mcqp` 门面进行多目标二次规划（MCQP）。七种求解器把相互冲突的二次目标转化为可供决策的解集：加权求和、字典序、目标规划、Pareto 前沿生成、AHP、TOPSIS 以及交互式 STEM。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
  - [双目标快速求解](#双目标快速求解)
  - [工厂方法](#工厂方法)
  - [执行求解](#执行求解)
- [核心接口](#核心接口)
  - [IMcqpSolver](#imcqpsolver)
  - [McqpResult](#mcqpresult)
- [算法总览](#算法总览)
  - [支持的求解器](#支持的求解器)
- [与 MCLP 的关系](#与-mclp-的关系)
- [算法选择指南](#算法选择指南)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

$$\min \; f_i(x) = \frac{1}{2} x^T Q_i x + c_i^T x \quad (i = 1, \dots, k)$$

多目标二次规划（Multi-Criteria Quadratic Programming，MCQP）是多目标线性规划（MCLP）的扩展，目标函数为二次形式。每个目标携带对称半正定矩阵 $Q_i$ 与线性项系数向量 $c_i$。MCQP 广泛应用于投资组合优化（马科维茨均值-方差模型）、工程设计、资源调度等需要考虑二次代价或风险度量的场景。

**入口**：`Opts.mcqp`（通过 `McqpWrapper` 提供所有 MCQP 求解器）。

---

## 快速上手

### 双目标快速求解

最常见的双目标情形可直接使用便捷方法。它以权重 `w` 与 `1 - w` 构造加权求和求解器并一次求解：

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mcqp.McqpResult;

public class McqpQuickStart {
    public static void main(String[] args) {
        // 两个目标，两个变量
        IMatrix Q1 = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c1 = Linalg.vector(0.0, 0.0);
        IMatrix Q2 = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c2 = Linalg.vector(-2.0, -2.0);

        // 无约束双目标 QP（底层为加权求和）
        McqpResult result = Opts.mcqp.solveBiObjective(
                Q1, c1, Q2, c2, null, null, 0.5);

        System.out.println(result.getSummary());
        System.out.println("最终解: " + result.getSelectedSolution());
    }
}
```

`getSummary()` 的横幅措辞来自库内，不做本地化。第二行是实测结果：

```
最终解: [1, 1]
```

`w = 0.5` 时加权目标为 $x^2/2 + y^2/2 - x - y$，唯一极小点是 $(1, 1)$，与运行结果一致。`solveBiObjective` 做最小化，不存在最大化入口。

### 工厂方法

所有求解器均通过 `Opts.mcqp` 创建。与 MCLP 门面不同，MCQP 的重载必须带参数——没有无参形式：

```java
// 加权求和 —— 必须给出权重
IMcqpSolver solver = Opts.mcqp.weightedSumQp(new double[]{0.5, 0.3, 0.2});

// 字典序 —— 必须给出优先级顺序（目标数组的下标）
IMcqpSolver solver = Opts.mcqp.lexicographicQp(new int[]{0, 2, 1});

// 目标规划 —— 目标值与权重都必须给出
IMcqpSolver solver = Opts.mcqp.goalProgrammingQp(
    new double[]{100, 200, 150},  // 目标值
    new double[]{1.0, 0.8, 0.5}   // 权重
);

// Pareto 最优 —— 必须给出采样点数
IMcqpSolver solver = Opts.mcqp.paretoQp(100);  // 100 个采样点

// AHP —— 必须给出成对比较矩阵
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 3.0, 5.0},
    {1.0 / 3.0, 1.0, 2.0},
    {1.0 / 5.0, 1.0 / 2.0, 1.0}
});
IMcqpSolver solver = Opts.mcqp.ahpQp(comparisonMatrix);

// TOPSIS —— 必须给出权重
IMcqpSolver solver = Opts.mcqp.topsisQp(new double[]{0.4, 0.3, 0.3});

// 交互式 STEM —— 必须给出最大迭代轮数。
// solve() 之前还必须设置决策者回调——见下方说明。
IMcqpSolver solver = Opts.mcqp.interactiveQp(10);  // 最多 10 轮
```

交互式 STEM 还要求决策者回调。`McqpWrapper.interactiveQp(int)` 返回的
`IMcqpSolver` 没有回调方法——须取得具体类 `RereInteractiveQp` 并在
`solve(...)` 之前调用 `setCallback(...)`，否则 `solve` 抛出
`IllegalStateException`。

### 执行求解

```java
IMatrix[] Q = new IMatrix[]{Q1, Q2, Q3};
IVector[] c = new IVector[]{c1, c2, c3};

// 不等式约束形式；不用等式约束时把 A_eq / b_eq 传 null
McqpResult result = solver.solve(Q, c, A_ub, b_ub);

// 最终选择
IVector bestSolution = result.getSelectedSolution();
double[] objectives = result.getObjectiveValue(result.getSelectedSolutionIndex());
```

---

## 核心接口

### IMcqpSolver

```java
public interface IMcqpSolver extends Serializable {
    /**
     * 求解多目标二次规划（完整形式）。
     * initX 可为 null。
     */
    McqpResult solve(IMatrix[] Q, IVector[] c, IMatrix A_ub, IVector b_ub,
                     IMatrix A_eq, IVector b_eq, IVector initX);

    /** 不等式约束简写；A_eq / b_eq / initX 置 null。 */
    default McqpResult solve(IMatrix[] Q, IVector[] c,
                             IMatrix A_ub, IVector b_ub);

    /** 等式约束简写。 */
    default McqpResult solveEq(IMatrix[] Q, IVector[] c,
                               IMatrix A_eq, IVector b_eq);

    String getName();
    default String getDescription();
    McqpSolverType getSolverType();

    static IMcqpSolver of();                                  // 加权求和
    static IMcqpSolver of(McqpSolverType solverType);
}
```

标准形式是最小化每个 $f_i(x) = \frac{1}{2} x^T Q_i x + c_i^T x$，约束为
`A_ub * x <= b_ub`、`A_eq * x = b_eq`（`InteriorPointQpSolver` 内部还带
`x >= 0`）。没有最大化入口。

### McqpResult

```java
public class McqpResult implements Serializable {
    // 解集信息
    int getNumSolutions();
    int getNumObjectives();
    List<IVector> getSolutions();              // 候选解集
    List<double[]> getObjectiveValues();       // 每个解的目标向量
    double[] getObjectiveValue(int index);     // 单个解的目标向量
    List<OptResult> getIndividualResults();    // 随求解器而异（见下方说明）

    // 回显的偏好输入
    double[] getWeights();                     // 偏好权重（加权类方法）
    int[] getPriorityOrder();                  // 优先级顺序（字典序）
    double[] getGoals();                       // 目标值（目标规划）

    // 理想点与反理想点
    double[] getIdealPoint();                  // 各目标最优值（可能为 null）
    double[] getNadirPoint();                  // 各目标最差值（可能为 null）

    // Pareto 分析
    List<IVector> getParetoFront();            // 非支配解
    static int paretoDominates(double[] a, double[] b);
    static int paretoDominates(double[] a, double[] b, double epsilon);

    // 最终选择
    int getSelectedSolutionIndex();
    IVector getSelectedSolution();             // 未设置时回退到下标 0
    void setSelectedSolutionIndex(int index);

    // 求解器元数据
    McqpSolverType getSolverType();
    String getSolverName();
    boolean isConverged();
    String getConvergenceReason();
    int getTotalIterations();
    long getExecutionTimeMs();

    // 评估指标与报告
    double getParetoCoverage();
    double getDiversityMetric();
    double getHypervolume();                   // 双目标指标；MCQP 求解器不填充，保持 0
    String getSummary();
}
```

`getIndividualResults()` **不保证**与 `getSolutions()` 对齐。长度随求解器而异：
加权求和 / AHP / 目标规划为 1；字典序按优先级步各一条（某步失败时该条为
`null`）；Pareto 按保留样本各一条；TOPSIS 与交互式 STEM 为空列表。请独立于
解集索引它。

---

## 算法总览

### 支持的求解器

MCQP 复用了 MCLP 的全部求解策略，针对二次目标函数进行适配。七种方法均做最小化。

| 求解器 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| **加权求和法** | `RereWeightedSumQp` | 线性加权和转化为单目标二次规划 | 凸 Pareto 前沿，权重已知 |
| **字典序法** | `RereLexicographicQp` | 按优先级逐个优化 | 目标有明确优先级 |
| **目标规划法** | `RereGoalProgrammingQp` | 最小化与目标值的偏差 | 目标值可设定 |
| **Pareto 最优法** | `RereParetoQp` | 生成完整 Pareto 前沿 | 需要了解全局权衡 |
| **层次分析法（AHP）** | `RereAhpQp` | 成对比较矩阵计算权重 | 复杂决策问题 |
| **TOPSIS 法** | `RereTopsisQp` | 理想解/负理想解距离排序 | 多属性决策 |
| **交互式 STEM 法** | `RereInteractiveQp` | 决策者逐步反馈 | 需要人工干预偏好 |

---

## 与 MCLP 的关系

MCQP 与 MCLP 共享相同的七种求解策略框架。区别在于目标形式，以及门面与结果
类型的表面差异：

| 特性 | MCLP | MCQP |
|------|------|------|
| 目标函数 | 线性 $c^T x$ | 二次 $\frac{1}{2} x^T Q x + c^T x$ |
| 应用场景 | 资源分配、生产计划 | 投资组合、风险优化、结构设计 |
| 入口 | `Opts.mclp` | `Opts.mcqp` |
| 求解器策略 | 7 种 | 7 种（复用 MCLP 策略） |
| 门面重载 | 存在无参形式（`weightedSumMclp()`、`topsisMclp()` 等） | 必须带参数（`weightedSumQp(double[])`、`topsisQp(double[])` 等） |
| 双目标快捷入口 | — | `Opts.mcqp.solveBiObjective(...)` |
| Pareto 查询 | `getNonDominatedSolutions()` → `List<Integer>` 下标 | `getParetoFront()` → `List<IVector>` 解向量 |
| 最终解目标值 | `getSelectedObjectiveValues()` | `getObjectiveValue(getSelectedSolutionIndex())` |
| 报告 | `getSummary()` 与 `getDetailedReport()` | 仅 `getSummary()` |

当每个目标的 $Q_i = 0$ 时，MCQP 退化为 MCLP。

`IMclpSolver.solve` 与 `IMcqpSolver.solve` 的完整形式都以可选初始点 `initX`
作为最后一个参数。

---

## 算法选择指南

MCQP 的算法选择与 MCLP 完全一致，参见
[MCLP-Operations](MCLP-Operations.md#算法选择指南) 的「算法选择指南」章节。

---

## 示例

MCQP 没有独立的示例文档。本页「快速上手」即为完整可运行的 MCQP 示例。
七种共享求解策略（线性情形）的完整可运行程序见
[MCLP-Examples](examples/MCLP-Examples.md)。MCQP 求解器内部委托的单目标 QP
类（`IQpSolver` / `InteriorPointQpSolver`）仅在
[优化算法](Optimization-Algorithms.md) 的算法选择表中列出。

## 相关文档

- [MCLP-Operations](MCLP-Operations.md) — 多目标线性规划；共享策略框架
- [优化算法](Optimization-Algorithms.md) — 优化算法包总览；列出 MCQP 求解器委托的 QP 接口
- [矩阵运算](Matrix-Operations.md) — 作为 MCQP 输入的 `Linalg` 向量与矩阵
