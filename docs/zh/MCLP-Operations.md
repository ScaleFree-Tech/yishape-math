# 多目标线性规划

[English](../en/MCLP-Operations.md) | **简体中文**

通过 `com.yishape.lab.math.optimize` 中的 `Opts.mclp` 门面进行多目标线性规划（MCLP）。七种求解器把相互冲突的目标转化为可供决策的解集：加权求和、字典序、目标规划、Pareto 前沿生成、AHP、TOPSIS 以及交互式 STEM。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心接口](#核心接口)
  - [IMclpSolver](#imclpsolver)
  - [MclpResult](#mclpresult)
- [算法总览](#算法总览)
  - [支持的求解器](#支持的求解器)
- [求解器详解](#求解器详解)
  - [1. 加权求和法](#1-加权求和法)
  - [2. 字典序法](#2-字典序法)
  - [3. 目标规划法](#3-目标规划法)
  - [4. Pareto 最优法](#4-pareto-最优法)
  - [5. 层次分析法（AHP）](#5-层次分析法ahp)
  - [6. TOPSIS 法](#6-topsis-法)
  - [7. 交互式 STEM 法](#7-交互式-stem-法)
- [算法选择指南](#算法选择指南)
- [性能调优](#性能调优)
- [参考资料](#参考资料)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

多目标线性规划（Multi-Criteria Linear Programming，MCLP）是一类优化问题，其中同时存在多个需要优化的目标函数，而这些目标函数之间可能相互冲突。MCLP 广泛应用于资源分配、投资组合优化、工程设计等需要权衡多个目标的场景。

**入口**：`Opts.mclp`（通过 `MclpWrapper` 提供所有 MCLP 求解器）。

---

## 快速上手

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;

public class MclpQuickStart {
    public static void main(String[] args) {
        // 三个目标，三个变量
        IVector[] c = {
            Linalg.vector(1.0, 2.0, 3.0),
            Linalg.vector(2.0, 1.0, 2.0),
            Linalg.vector(1.0, 1.0, 1.0)
        };

        // 不等式约束 A x <= b
        IMatrix A_ub = Linalg.matrix(new double[][]{
            {1.0, 1.0, 1.0},
            {2.0, 1.0, 0.0},
            {0.0, 1.0, 1.0}
        });
        IVector b_ub = Linalg.vector(10.0, 8.0, 7.0);

        // 加权求和求解器（权重 0.5 / 0.3 / 0.2）
        IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
        MclpResult result = solver.solve(c, A_ub, b_ub);

        System.out.println(result.getSummary());
        System.out.println("最终解: " + result.getSelectedSolution());
    }
}
```

---

## 核心接口

### IMclpSolver

```java
public interface IMclpSolver extends Serializable {
    /**
     * 求解完整约束集下的 MCLP 问题。
     * A_eq / b_eq 与 initX 可为 null。
     */
    MclpResult solve(IVector[] c, IMatrix A_ub, IVector b_ub,
                     IMatrix A_eq, IVector b_eq, IVector initX);

    /** 仅不等式约束的便捷重载（default 方法）。 */
    default MclpResult solve(IVector[] c, IMatrix A_ub, IVector b_ub) { ... }

    /** 仅等式约束的便捷重载（default 方法）。 */
    default MclpResult solveEq(IVector[] c, IMatrix A_eq, IVector b_eq) { ... }

    String getName();
    default String getDescription() { return ""; }
    MclpSolverType getSolverType();
}
```

### MclpResult

```java
public class MclpResult implements Serializable {
    // 解集信息
    int getNumSolutions();
    int getNumObjectives();
    List<IVector> getSolutions();              // 最优解集
    List<double[]> getObjectiveValues();       // 各解的目标函数值
    double[] getObjectiveValues(int index);    // 单个解的目标函数值
    List<OptResult> getIndividualResults();    // 按优先级的 OptResult（长度可能与 getSolutions() 不同）

    // 回显的偏好输入
    double[] getWeights();                     // 偏好权重（加权类方法）
    int[] getPriorityOrder();                  // 优先级顺序（字典序法）
    double[] getGoals();                       // 目标值（目标规划法）

    // 理想点与反理想点
    double[] getIdealPoint();                  // 缓存的理想点（可能为 null）
    double[] getNadirPoint();                  // 缓存的反理想点（可能为 null）
    double[] computeIdealPoint();              // 由解集重新计算
    double[] computeNadirPoint();              // 由解集重新计算

    // Pareto 分析
    List<Integer> getNonDominatedSolutions();  // 非支配解索引
    boolean isParetoOptimal(int index);

    // 最终选择
    int getSelectedSolutionIndex();
    IVector getSelectedSolution();
    double[] getSelectedObjectiveValues();

    // 求解器元信息
    MclpSolverType getSolverType();
    String getSolverName();
    boolean isConverged();
    String getConvergenceReason();
    int getTotalIterations();
    long getExecutionTimeMs();

    // 指标与报告
    double getParetoCoverage();
    double getDiversityMetric();
    double getHypervolume();                   // 仅对双目标问题有意义
    String getSummary();
    String getDetailedReport();
}
```

---

## 算法总览

### 支持的求解器

| 求解器 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| **加权求和法** | `RereWeightedSum` | 线性加权和转化为单目标 | 凸 Pareto 前沿，权重已知 |
| **字典序法** | `RereLexicographic` | 按优先级逐个优化 | 目标有明确优先级 |
| **目标规划法** | `RereGoalProgramming` | 最小化与目标值的偏差 | 目标值可设定 |
| **Pareto 最优法** | `RereParetoOptimal` | 生成完整 Pareto 前沿 | 需要了解全局权衡 |
| **层次分析法（AHP）** | `RereAHP` | 成对比较矩阵计算权重 | 复杂决策问题 |
| **TOPSIS 法** | `RereTopsis` | 按与理想解/负理想解的距离排序 | 多属性决策 |
| **交互式 STEM 法** | `RereInteractive` | 决策者逐步反馈 | 需要人工干预偏好 |

---

## 求解器详解

### 1. 加权求和法

**数学表述**：

$$\min \sum_{i=1}^k w_i f_i(x) \quad \text{s.t.} \quad Ax \leq b$$

其中 $w_i \geq 0$ 且 $\sum w_i = 1$。

**特点**：
- 简单直观，计算效率高
- 适用于凸 Pareto 前沿
- 无法找到非凸区域的最优解

```java
// 基本用法
IMclpSolver solver = Opts.mclp.weightedSumMclp();

// 带权重
IMclpSolver weighted = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
```

### 2. 字典序法

**核心思想**：按优先级逐个优化目标，前一个目标达到最优后才考虑下一个。

**特点**：
- 适用于目标有明确优先级顺序的场景
- 不会牺牲高优先级目标来改善低优先级目标
- 需要决策者明确优先级

```java
// 按优先级优化：先目标 0，再目标 2，最后目标 1
IMclpSolver solver = Opts.mclp.lexicographicMclp(new int[]{0, 2, 1});
```

### 3. 目标规划法

**数学表述**：

$$\min \sum_{i=1}^k d_i^+ + d_i^- \quad \text{s.t.} \quad f_i(x) + d_i^+ - d_i^- = g_i$$

其中 $g_i$ 是目标值，$d_i^+, d_i^-$ 是正负偏差变量。

**特点**：
- 允许决策者为每个目标设定目标值
- 最小化实际值与目标值的偏差
- 支持加权偏差和优先级

```java
// 带目标值
IMclpSolver solver = Opts.mclp.goalProgrammingMclp(new double[]{100, 200, 150});

// 带目标值和权重
IMclpSolver weightedGoals = Opts.mclp.goalProgrammingMclp(
    new double[]{100, 200, 150},  // 目标值
    new double[]{1.0, 0.8, 0.5}   // 权重
);
```

### 4. Pareto 最优法

**核心思想**：系统探索权重空间，生成完整的 Pareto 前沿，帮助决策者了解各目标之间的权衡关系。

**特点**：
- 提供全局视角的最优解集
- 支持决策者选择满意解
- 计算量较大

```java
// 生成 Pareto 前沿（采样 100 个点）
IMclpSolver solver = Opts.mclp.paretoMclp(100);

// 默认采样点数
IMclpSolver defaultSampling = Opts.mclp.paretoMclp();
```

### 5. 层次分析法（AHP）

**核心思想**：通过成对比较矩阵计算目标权重，基于 Saaty 的 1-9 标度。

**特点**：
- 适合复杂决策问题
- 考虑目标间的相对重要性
- 需要决策者进行成对比较

```java
// 无比较矩阵：等权重 1/n（不做 AHP 推导）
IMclpSolver solver = Opts.mclp.ahpMclp();

// 带比较矩阵：AHP 从成对比较推导权重
// comparisonMatrix[i][j] 表示目标 i 相对于目标 j 的重要性
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 3.0, 5.0},
    {1.0/3.0, 1.0, 2.0},
    {1.0/5.0, 1.0/2.0, 1.0}
});
IMclpSolver ahp = Opts.mclp.ahpMclp(comparisonMatrix);
```

### 6. TOPSIS 法

**核心思想**（逼近理想解排序法）：选择距离理想解最近且距离负理想解最远的方案。

**特点**：
- 基于几何距离的排序方法
- 直观易懂
- 需要权重信息

```java
// 基本用法
IMclpSolver solver = Opts.mclp.topsisMclp();

// 带权重
IMclpSolver weightedTopsis = Opts.mclp.topsisMclp(new double[]{0.4, 0.3, 0.3});
```

### 7. 交互式 STEM 法

**核心思想**：决策者逐步交互，通过反馈调整偏好找到满意解。

**特点**：
- 迭代式交互过程
- 决策者全程参与
- 适合复杂偏好结构

`RereInteractive.DecisionMakerCallback` 声明两个方法。`provideFeedback` 返回
`DecisionMakerResponse`（满意、调整期望值或调整权重），在每次迭代且尚未收敛时
被调用一次。初始期望值来自回调的 `getAspirationLevels()`（主循环前恰好调用一次）；
返回 null/空时回落到 `setAspirationLevels(...)`，仍未设置则取理想点。

```java
// 决策者回调（匿名类：两个抽象方法）
RereInteractive solver = (RereInteractive) Opts.mclp.interactiveMclp(
    new RereInteractive.DecisionMakerCallback() {
        @Override
        public RereInteractive.DecisionMakerResponse provideFeedback(
                IVector currentSolution, double[] objectiveValues, int iteration) {
            // 每次迭代调用一次，直到决策者满意
            return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                new double[]{0.2, 0.8});
        }

        @Override
        public double[] getAspirationLevels() {
            // 主循环前恰好调用一次（初始期望值）
            return new double[]{20.0, 20.0};
        }
    });

// 期望值严格劣于理想点，否则循环不会执行
solver.setAspirationLevels(new double[]{20.0, 20.0});
solver.setWeights(new double[]{0.9, 0.1});
solver.setMaxIterations(5);

// 无回调时：solve() 走自动权重调整。
// 期望值/权重/迭代次数的 setter 在 RereInteractive 上，不在 IMclpSolver 上。
IMclpSolver plain = Opts.mclp.interactiveMclp();
```

---

## 算法选择指南

```
你的决策场景是什么？
│
├─ 目标有明确优先级顺序
│   └─ 字典序法
│
├─ 知道目标权重或可以确定
│   │
│   ├─ 权重精确已知
│   │   └─ 加权求和法
│   │
│   └─ 需要通过比较确定权重
│       └─ AHP（层次分析法）
│
├─ 有明确的目标值
│   └─ 目标规划法
│
├─ 需要了解全局权衡关系
│   └─ Pareto 最优法
│
├─ 基于距离理想解排序
│   └─ TOPSIS 法
│
└─ 需要人工交互干预
    └─ 交互式 STEM 法
```

---

## 性能调优

### Pareto 前沿采样

```java
// 增加采样点以获得更完整的 Pareto 前沿
IMclpSolver solver = Opts.mclp.paretoMclp(500);  // 500 个采样点
```

### AHP 一致性

```java
// 确保成对比较矩阵具有合理的一致性。
// Saaty 建议 CR < 0.1。
```

---

## 参考资料

- Saaty, T. L. (1980). The Analytic Hierarchy Process. *McGraw-Hill*.
- Hwang, C.L. & Yoon, K. (1981). Multiple Attribute Decision Making. *Springer*.
- Steuer, R. E. (1986). Multiple Criteria Optimization. *John Wiley & Sons*.

---

## 示例

可直接运行的完整程序见
[MCLP-Examples](examples/MCLP-Examples.md)。

## 相关文档

- [MCLP-Examples](examples/MCLP-Examples.md) — 完整示例程序
- [优化算法](Optimization-Algorithms.md) — MCLP 内部使用的 LP 求解器与单目标优化器
- [矩阵运算](Matrix-Operations.md) — 作为 MCLP 输入的 `Linalg` 向量与矩阵
