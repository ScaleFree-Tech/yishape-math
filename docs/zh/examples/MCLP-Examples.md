# 多目标线性规划示例

[English](../../en/examples/MCLP-Examples.md) | **简体中文**

通过 `Opts.mclp` 门面的多目标线性规划（MCLP）可运行使用示例。API 指南见
[MCLP-Operations](../MCLP-Operations.md)。矩阵与向量推荐通过 `Linalg.matrix` /
`Linalg.vector` 创建，与库内其余文档一致。

## 目录

- [快速上手](#快速上手)
- [完整工作流示例](#完整工作流示例)
  - [1. 加权求和法](#1-加权求和法)
  - [2. 字典序法](#2-字典序法)
  - [3. 目标规划法](#3-目标规划法)
- [Pareto 前沿分析](#pareto-前沿分析)
- [AHP 层次分析法](#ahp-层次分析法)
- [TOPSIS 方法](#topsis-方法)
- [交互式 STEM 方法](#交互式-stem-方法)
- [结果分析](#结果分析)
- [常见问题处理](#常见问题处理)
- [相关文档](#相关文档)

## 快速上手

最小完整示例：三个目标、三条不等式约束、加权求和求解器。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;

public class MclpExamplesQuickStart {
    public static void main(String[] args) {
        IVector[] c = {
            Linalg.vector(1.0, 2.0, 3.0),
            Linalg.vector(2.0, 1.0, 2.0),
            Linalg.vector(1.0, 1.0, 1.0)
        };
        IMatrix A_ub = Linalg.matrix(new double[][]{
            {1.0, 1.0, 1.0},
            {2.0, 1.0, 0.0},
            {0.0, 1.0, 1.0}
        });
        IVector b_ub = Linalg.vector(10.0, 8.0, 7.0);

        IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
        MclpResult result = solver.solve(c, A_ub, b_ub);

        System.out.println(result.getSummary());
        System.out.println("最终解: " + result.getSelectedSolution());
        System.out.println("目标值: " + java.util.Arrays.toString(
            result.getSelectedObjectiveValues()));
    }
}
```

---

## 完整工作流示例

### 1. 加权求和法

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;
import java.util.Arrays;

// 目标函数系数（3 个目标）
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0, 3.0}),  // 目标 1：min x1 + 2*x2 + 3*x3
    Linalg.vector(new double[]{2.0, 1.0, 2.0}),  // 目标 2：min 2*x1 + x2 + 2*x3
    Linalg.vector(new double[]{1.0, 1.0, 1.0})   // 目标 3：min x1 + x2 + x3
};

// 不等式约束 Ax <= b
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},   // x1 + x2 + x3 <= 10
    {2.0, 1.0, 0.0},   // 2*x1 + x2 <= 8
    {0.0, 1.0, 1.0}    // x2 + x3 <= 7
});
IVector b_ub = Linalg.vector(new double[]{10, 8, 7});

// 加权求和求解器（权重：0.5, 0.3, 0.2）
IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println(result.getSummary());
IVector selectedSolution = result.getSelectedSolution();
double[] objValues = result.getSelectedObjectiveValues();
System.out.println("解: " + selectedSolution);
System.out.println("目标值: " + Arrays.toString(objValues));
```

### 2. 字典序法

```java
// 目标函数
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0}),   // 目标 1（最高优先级）
    Linalg.vector(new double[]{0.0, 1.0}),   // 目标 2（次优先级）
    Linalg.vector(new double[]{1.0, 1.0})    // 目标 3（最低优先级）
};

// 约束
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 0.0},
    {0.0, 1.0},
    {1.0, 1.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 8, 12});

// 字典序求解器：先优化目标 0，再优化目标 1，最后优化目标 2
IMclpSolver solver = Opts.mclp.lexicographicMclp(new int[]{0, 1, 2});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println(result.getSummary());
System.out.println("最终解: " + result.getSelectedSolution());
```

### 3. 目标规划法

```java
// 目标函数
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0}),
    Linalg.vector(new double[]{2.0, 1.0})
};

// 约束
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0},
    {2.0, 1.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 15});

// 目标值与权重
double[] goals = new double[]{5.0, 8.0};
double[] weights = new double[]{1.0, 0.5};

IMclpSolver solver = Opts.mclp.goalProgrammingMclp(goals, weights);

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("目标规划结果:");
System.out.println("目标值: " + Arrays.toString(result.getGoals()));
System.out.println("解: " + result.getSelectedSolution());
System.out.println("目标函数值: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

---

## Pareto 前沿分析

### 生成并分析 Pareto 前沿

下面的问题存在真实成本-质量权衡：最小化 `x1 + 4*x2` 与最大化 `x1 + 4*x2`
互相拉扯，需求/资源约束让两个极点都可行。

```java
import java.util.Arrays;
import java.util.List;

// Pareto 最优求解器（100 个权重采样）
IMclpSolver solver = Opts.mclp.paretoMclp(100);

// 具有真实权衡的双目标问题
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),    // 成本（最小化）
    Linalg.vector(new double[]{-1.0, -4.0})   // 质量（最大化 x1+4*x2 → 取负）
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   （需求）
    {1.0, 2.0}      // x1 + 2*x2 <= 14 （资源）
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

MclpResult result = solver.solve(c, A_ub, b_ub);

// Pareto 前沿
List<double[]> paretoFront = result.getObjectiveValues();
List<Integer> nonDominatedIndices = result.getNonDominatedSolutions();

System.out.println("=== Pareto 前沿分析 ===");
System.out.println("解总数: " + result.getNumSolutions());
System.out.println("非支配解数: " + nonDominatedIndices.size());

// 打印 Pareto 前沿点（质量以原始量纲显示）
for (int idx : nonDominatedIndices) {
    double[] objVals = result.getObjectiveValues(idx);
    System.out.printf("Pareto 点: x=%s 成本=%.4f 质量=%.4f%n",
        result.getSolution(idx), objVals[0], -objVals[1]);
}

// 理想点与反理想点
double[] ideal = result.getIdealPoint();
double[] nadir = result.getNadirPoint();
System.out.println("理想点: " + Arrays.toString(ideal));
System.out.println("反理想点: " + Arrays.toString(nadir));
```

预期输出（两个互异 Pareto 点，成本随质量上升）：

```
=== Pareto 前沿分析 ===
解总数: 2
非支配解数: 2
Pareto 点: x=[6, 0] 成本=6.0000 质量=6.0000
Pareto 点: x=[0, 7] 成本=28.0000 质量=28.0000
理想点: [6.0, -28.0]
反理想点: [28.0, -6.0]
```

---

## AHP 层次分析法

### 用 AHP 确定权重

```java
// 成对比较矩阵（Saaty 1-9 标度）
// 目标 1 vs 目标 2：同等重要（1）
// 目标 1 vs 目标 3：稍微重要（3）
// 目标 2 vs 目标 3：稍微重要（2）
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 1.0, 3.0},
    {1.0, 1.0, 2.0},
    {1.0/3.0, 1.0/2.0, 1.0}
});

IMclpSolver solver = Opts.mclp.ahpMclp(comparisonMatrix);

// MCLP 问题
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0, 1.0}),
    Linalg.vector(new double[]{2.0, 1.0, 1.0}),
    Linalg.vector(new double[]{1.0, 1.0, 2.0})
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},
    {2.0, 1.0, 0.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 8});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("基于 AHP 的 MCLP 结果:");
System.out.println("解: " + result.getSelectedSolution());
System.out.println("权重（来自 AHP）: " + Arrays.toString(result.getWeights()));
```

---

## TOPSIS 方法

### 多属性决策

MCLP 的所有目标均为**最小化**。效益型准则请对系数取负，使原始值越大目标值越小；
报告目标值时再取负即可还原到原始量纲。

```java
// 目标函数（全部最小化；质量为效益型准则 → 取负）
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),     // 成本（最小化）
    Linalg.vector(new double[]{-1.0, -4.0}),   // 质量（最大化 → 取负）
    Linalg.vector(new double[]{2.0, 2.0})      // 时间（最小化）
};

// 约束（需求 + 资源限制）
IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   （需求）
    {1.0, 2.0}      // x1 + 2*x2 <= 14 （资源）
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

// 成本 / 质量 / 时间的权重
double[] weights = new double[]{0.5, 0.3, 0.2};

IMclpSolver solver = Opts.mclp.topsisMclp(weights);
MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("TOPSIS 结果:");
System.out.println("最终解: " + result.getSelectedSolution());
System.out.println("目标值: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

`weights = {0.5, 0.3, 0.2}` 的预期输出：

```
TOPSIS 结果:
最终解: [6, 0]
目标值: [6.0, -6.0, 12.0]
```

不同权重向量会选出不同方案——当权重从偏成本转向偏质量时，成本-质量权衡清晰可见
（目标值为返回值，质量仍为取负形式）：

| 权重（成本, 质量, 时间） | 选定 x | 目标值 |
|--------------------------|--------|--------|
| `[0.5, 0.3, 0.2]` | `[6, 0]` | `[6.0, -6.0, 12.0]` |
| `[0.2, 0.6, 0.2]` | `[0, 7]` | `[28.0, -28.0, 14.0]` |

时间目标是退化的（最小值在多个顶点处取到），因此哪个时间最优顶点进入候选集
——进而影响部分选择结果——可能取决于 LP 后端。上表两行已在 HiGHS 路径与
Simplex 回退路径下分别验证。

若使用具体类，`RereTopsis.setMaximizationFlags(boolean[])` 是系数取负的替代方案。

---

## 交互式 STEM 方法

### 决策者反馈循环

`RereInteractive.DecisionMakerCallback` 声明两个方法。`provideFeedback` 返回
`DecisionMakerResponse`，在每次迭代且尚未收敛时被调用一次。初始期望值来自
回调的 `getAspirationLevels()`（主循环前恰好调用一次）；返回 null/空时回落到
`setAspirationLevels(...)`，仍未设置则取理想点。

`Opts.mclp.interactiveMclp(...)` 返回的是 `IMclpSolver`。需要期望值/权重/迭代次数
setter 时，将结果转型为 `RereInteractive`。

```java
import java.util.Arrays;

import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.RereInteractive;

// 具有成本-质量权衡的问题
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),     // 成本（最小化）
    Linalg.vector(new double[]{-1.0, -4.0})    // 质量（最大化 → 取负）
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   （需求）
    {1.0, 2.0}      // x1 + 2*x2 <= 14 （资源）
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

// 带决策者回调的交互式求解器
RereInteractive solver = (RereInteractive) Opts.mclp.interactiveMclp(
    new RereInteractive.DecisionMakerCallback() {
        @Override
        public RereInteractive.DecisionMakerResponse provideFeedback(
                IVector currentSolution, double[] objectiveValues, int iteration) {
            System.out.println("iter=" + iteration
                + " solution=" + currentSolution
                + " objectives=" + Arrays.toString(objectiveValues));

            // 第一次迭代：偏成本权重选出便宜点。
            // 调整为偏质量权重，选择随之翻转。
            if (iteration == 0) {
                System.out.println("  决策者调整权重 -> [0.2, 0.8]");
                return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                    new double[]{0.2, 0.8});
            }
            System.out.println("  决策者满意");
            return RereInteractive.DecisionMakerResponse.satisfied();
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

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("最终权重: " + Arrays.toString(result.getWeights()));
System.out.println("选定解: " + result.getSelectedSolution());
System.out.println("目标值: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

预期输出——`provideFeedback` 调用两次，权重变化后解随之翻转：

```
iter=0 solution=[6, 0] objectives=[6.0, -6.0]
  决策者调整权重 -> [0.2, 0.8]
iter=1 solution=[0, 7] objectives=[28.0, -28.0]
  决策者满意
最终权重: [0.2, 0.8]
选定解: [0, 7]
目标值: [28.0, -28.0]
```

---

## 结果分析

### 计算多种指标

`getSolutions()` 与 `getObjectiveValues()` 是等长的平行列表。
`getIndividualResults()` 按优先级存放，长度可能不同——不要假设它与
`getSolutions().size()` 相等。

```java
import java.util.Arrays;
import java.util.List;

// 所有解及其目标值
List<IVector> solutions = result.getSolutions();
List<double[]> objectiveValues = result.getObjectiveValues();

System.out.println("=== 解分析 ===");
System.out.println("解数量: " + solutions.size());
System.out.println("目标数量: " + result.getNumObjectives());

// 逐个查看解
for (int i = 0; i < solutions.size(); i++) {
    double[] objs = objectiveValues.get(i);
    IVector sol = solutions.get(i);
    boolean isPareto = result.isParetoOptimal(i);

    System.out.printf("解 %d:%n", i);
    System.out.printf("  x = %s%n", sol);
    System.out.printf("  f(x) = %s%n", Arrays.toString(objs));
    System.out.printf("  Pareto 最优: %s%n", isPareto);
}

// 由解集重新计算理想点与反理想点
double[] ideal = result.computeIdealPoint();
double[] nadir = result.computeNadirPoint();
System.out.println("理想点: " + Arrays.toString(ideal));
System.out.println("反理想点: " + Arrays.toString(nadir));

// 多样性与超体积（超体积仅对双目标问题有意义）
System.out.printf("多样性指标: %.4f%n", result.getDiversityMetric());
System.out.printf("超体积: %.4f%n", result.getHypervolume());
```

### 打印详细报告

```java
// 摘要
System.out.println(result.getSummary());

// 详细报告
System.out.println(result.getDetailedReport());
```

---

## 常见问题处理

### 1. 约束条件冲突

```java
// 问题：无可行解

// 解决方案：放宽约束或检查约束设置
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0},    // 原始约束太严格
    {2.0, 1.5}     // 调整为更宽松的行
});
IVector b_ub = Linalg.vector(new double[]{15, 20});  // 放宽右端项
```

### 2. 权重选择困难

```java
// 问题：不确定如何设置权重

// 解决方案：使用 AHP 或 Pareto 方法
IMclpSolver solver = Opts.mclp.ahpMclp();  // 等权重 1/n（传比较矩阵才做 AHP 推导）
// 或
IMclpSolver pareto = Opts.mclp.paretoMclp(200);  // 200 个权重采样
```

### 3. 结果解释困难

```java
// 使用 Pareto 前沿分析
MclpResult result = Opts.mclp.paretoMclp(100).solve(c, A_ub, b_ub);

List<Integer> paretoIndices = result.getNonDominatedSolutions();
System.out.println("Pareto 最优解:");
for (int idx : paretoIndices) {
    double[] objs = result.getObjectiveValues(idx);
    System.out.printf("索引 %d: [%s]%n", idx, Arrays.toString(objs));
}
```

---

## 相关文档

- [MCLP-Operations](../MCLP-Operations.md) — MCLP API 指南（求解器列表、选型指南、参考资料）
- [优化算法](../Optimization-Algorithms.md) — MCLP 内部使用的 LP 求解器与单目标优化器
- [Optimization-Examples.md](Optimization-Examples.md) — `Opts` 批量/在线优化器示例
