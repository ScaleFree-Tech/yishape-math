# 距离度量学习

[English](../en/DML-Operations.md) | **简体中文**

通过 `com.yishape.lab.math.ml` 中的 `ML.dml` 门面进行距离度量学习（Distance
Metric Learning，简称 DML）：从数据中学习最优距离，使同类样本尽可能接近、
异类样本尽可能远离。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [自主研发算法：DDML](#自主研发算法ddml)
- [算法总览](#算法总览)
  - [监督学习算法](#监督学习算法)
  - [无监督/降维算法（不属于 DML）](#无监督降维算法不属于-dml)
  - [核化算法](#核化算法)
  - [其他算法](#其他算法)
- [核心概念](#核心概念)
- [算法选择指南](#算法选择指南)
- [性能调优](#性能调优)
- [参考资料](#参考资料)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

距离度量学习是机器学习中一类重要的技术，旨在从数据中自动学习最优的距离度量，
使得同类样本之间的距离尽可能小，异类样本之间的距离尽可能大。

**本库的核心贡献**是自主研发的正则化对角距离度量学习（DDML）算法，已发表于
INFORMS Journal on Computing（2024）。

---

## 快速上手

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

public class DmlQuickStart {
    public static void main(String[] args) {
        // 20 个样本 × 3 维特征
        double[][] X = {
            {1.0, 0.2, 0.1}, {1.1, 0.3, 0.0}, {0.9, 0.1, 0.2}, {1.2, 0.4, 0.1},
            {1.0, 0.2, 0.3}, {0.8, 0.3, 0.1}, {1.1, 0.1, 0.2}, {1.0, 0.4, 0.0},
            {3.0, 2.2, 2.1}, {3.1, 2.3, 2.0}, {2.9, 2.1, 2.2}, {3.2, 2.4, 2.1},
            {3.0, 2.2, 2.3}, {2.8, 2.3, 2.1}, {3.1, 2.1, 2.2}, {3.0, 2.4, 2.0},
            {5.0, 4.2, 4.1}, {5.1, 4.3, 4.0}, {4.9, 4.1, 4.2}, {5.2, 4.4, 4.1}
        };
        String[] y = {
            "A", "A", "A", "A", "A", "A", "A", "A",
            "B", "B", "B", "B", "B", "B", "B", "B",
            "C", "C", "C", "C"
        };
        IMatrix<Double> features = Linalg.matrix(X);

        // DDML：弹性网（L1=0.1, L2=0.01）
        DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, y);
        System.out.println(metric.describeTransformMatrix());

        // 逐特征缩放权重 w_i = A[i, i]
        var w = metric.diagonalWeights();
        for (int i = 0; i < w.length(); i++) {
            System.out.printf("特征 %d: 权重=%.4f%n", i, w.get(i));
        }

        // 用学到的度量做变换
        IMatrix<Double> z = metric.transform(features);
        System.out.println("变换后形状: " + z.getRowNum() + "x" + z.getColNum());
    }
}
```

`fit` 返回 `DmlMetric`（拟合后的变换）。`ISupervisedDml.fit` 既接受
`IVector<?>` 标签，也接受 `String[]` 标签。

---

## 自主研发算法：DDML

**正则化对角距离度量学习（DDML）** 是本库**自主研发的核心算法**，已在
INFORMS Journal on Computing（UT-Dallas 24）正式发表：

> Li, T., Kou, G., Peng, Y., & Yu, P. S. (2024). Feature Selection and Grouping Effect Analysis for Credit Evaluation via Regularized Diagonal Distance Metric Learning. *INFORMS Journal on Computing*. DOI: [10.1287/ijoc.2023.0322](https://doi.org/10.1287/ijoc.2023.0322)

### DDML 核心优势

| 特性 | DDML（自主研发）| 其他 DML 算法 |
|------|------------------|---------------|
| **正则化** | L1 / L2 / 弹性网 + 稀疏驱动的自动特征选择 | 通常无正则或仅 L2 |
| **可解释性** | 对角权重直接反映特征重要性 | 低秩分解难以解释 |
| **发表论文** | INFORMS Journal on Computing（SCI 收录） | 引用他人算法的实现 |
| **分组效应** | 上述论文中的分组效应分析（特征协同关系）；库中实现正则化对角求解器 | 无此功能 |

`RereDiagDml` 中实现的求解路径为：无正则 → 线性目标；纯 L1 → 单阶线性规划
（`DiagDmlLpSolver`）；含 L2（纯 L2 或弹性网）→ 默认 ADMM
（`RereDiagDmlAdmmSolver`），`useAdmm=false` 时走增广拉格朗日
（`RereDiagDmlSolverLangMul`）。学得的向量截断为非负、开平方后用作逐特征缩放，与
`refs/ddml/julia_src/` 下的 Julia 参考实现一致。

### DDML 快速使用

```java
// 信用评估场景
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, labels);

// 特征选择（纯 L1）
DmlMetric metricL1 = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// 稳定性为主
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);
```

---

## 算法总览

### 监督学习算法

| 算法 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| **DDML** | `RereDiagDml` | L1/L2 正则化、特征选择、分组效应分析（见论文） | **信用评估（已发表）、高维特征选择** |
| NCA | `NcaDml` | 留一法 softmax 邻域概率最大化 | 低秩度量学习 |
| LMNN | `LmnnDml` | 三元组大间隔 hinge 损失 | k-NN 分类 |
| LDML | `LdmlPairwiseDml` | 成对 logistic 交叉熵 | 人脸验证、度量检索 |
| MCML | `McmlDml` | 理想分布 KL 散度 | 低秩度量学习 |
| ITML | `ItmlDml` | Bregman 散度 + LogDet | 约束驱动的度量学习 |
| DML-eig | `DmleigDml` | 特征值优化 | 全秩 PSD 度量 |
| MMC | `LsiMmcDml` | 投影梯度约束优化 | 全秩 PSD 度量 |
| NCMML | `NcmmlDml` | 最近类均值对数似然 | 类中心建模 |
| NCMC | `NcmcDml` | 多中心表示学习 | 细粒度分类 |
| DMLMJ | `DmlmjDml` | Jeffrey 散度最大化 | 成对约束优化 |
| GMML | `GmmlDml` | 流形测地线度量学习 | 流形数据 |
| CMOML | `CmomlDml` | 类均值度量学习 | 类中心建模 |
| ODML | `OdmlDml` | 在线度量学习 | 在线/增量学习 |
| ANMM | `AnmmDml` | 近邻度量学习 | 局部度量 |

### 无监督/降维算法（不属于 DML）

> **注**：PCA、SVD、t-SNE、UMAP 等变换位于 `com.yishape.lab.math.ml.dr`
> 包（门面 `ML.dr`），不属于 DML，详见
> [Machine-Learning.md](Machine-Learning.md#降维算法)。
> LDA 有两处实现：`RereLDA`（`ml.clf.lda`，分类器）与 `LldaDml`
> （`ml.dml.llda`，监督降维）。下表 LPP 行是 DML 包内的局部保留投影
> `LsiDml`。

| 算法 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| LPP | `LsiDml` | 保持局部流形结构 | 降维、特征提取 |
| LDA | `LldaDml` | 线性判别分析 | 监督降维 |
| PCA | `RerePCA` | 主成分分析 | 无监督降维 |

### 核化算法

| 算法 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| KLDA | `KLldaDml` | 核线性判别分析 | 非线性降维 |
| KANMM | `KanmmDml` | 核化近邻度量学习 | 非线性流形 |
| KDMLMJ | `KDmlmjDml` | 核化 Jeffrey 散度 | 核空间度量 |
| KODML | `KodmlDml` | 核化在线度量学习 | 核空间在线学习 |
| KLMMNN | `KlmmnDml` | 核化大间隔最近邻 | 核空间分类 |
| KDA | `KdaDml` | 核判别分析 | 非线性判别 |

### 其他算法

| 算法 | 类名 | 核心思想 | 适用场景 |
|------|------|----------|----------|
| Fisher | `FisherDml` | 类内白化 | 特征预处理 |
| RCA | `RcaDml` | chunklet 白化 | 半监督场景 |
| WithinClass | `WithinClassDml` | 类内方差缩放 | 快速基线 |
| CNN | `CondensedNearestNeighbors` | 压缩最近邻 | 数据压缩 |
| RNN | `ReducedNearestNeighbors` | 精简最近邻 | 加速检索 |
| MultiDmlKnn | `MultiDmlKnn` | 多度量 k-NN | 集成学习 |

---

## 核心概念

### 度量矩阵 vs 白化矩阵 vs 对角矩阵

DML 算法学习三种形式的度量输出（`MetricForm`：`DIAGONAL`、
`FULL_WHITENING`、`LOW_RANK`）。第 1、3 项给出距离 $d = \sqrt{\cdots}$；
第 2 项写成平方距离 $d^2 = \|W(x-y)\|^2$：

1. **度量矩阵（M）**：全秩马氏距离
   $d_M(x,y) = \sqrt{(x-y)^T M (x-y)}$
2. **白化矩阵（W）**：平方变换距离 $d^2 = \|W(x-y)\|^2$，满足 $M = W^T W$
3. **对角矩阵（DDML）**：稀疏可解释的逐维缩放
   $d_w(x,y) = \sqrt{\sum_i w_i^2 (x_i - y_i)^2}$

三者在平方形式下均与 `DmlMetric.squaredDistance` 一致，后者返回
$\|A(x-y)\|^2$，其中 `A = transformMatrix()`（距离本身取平方根）。

DDML 输出的对角矩阵具有天然的**可解释性**——每个权重 $w_i$ 就是特征 $i$
的缩放系数（因而也是重要性）。

```java
// DDML 输出的对角矩阵
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, labels);
IMatrix<Double> diagMatrix = metric.transformMatrix();  // d×d 对角矩阵
IVector<Double> weights = metric.diagonalWeights();     // w_i = A[i, i]

// 直接打印特征权重（无需额外变换）
for (int i = 0; i < weights.length(); i++) {
    System.out.printf("特征 %d: 权重=%.4f%n", i, weights.get(i));
}
```

当 `form()` 为 `DIAGONAL` 时，`metric.precisionDiagonalMatrix()` 返回对角
Mahalanobis 精度矩阵 $M = A^T A$（对角元为 $w_i^2$）。

---

## 算法选择指南

### 根据任务类型

```
你的任务是什么？
│
├─ 需要特征选择/可解释性
│   └─ DDML（自主研发，已发表论文）
│
├─ 需要可解释的低秩表示
│   └─ NCA（概率解释）/ LMNN（大间隔分类）
│
├─ 需要全秩 PSD 度量
│   └─ MMC（理论保证）/ ITML（约束驱动）
│
├─ 数据量很大，需要在线学习
│   └─ ODML（在线更新）
│
├─ 数据分布非欧氏，需要核方法
│   └─ KANMM / KDMLMJ / KLDA
│
└─ 快速基线，不需要标签
    └─ Fisher / WithinClass
```

### 根据数据特征

| 特征维度 | 样本数量 | 推荐算法 |
|----------|----------|----------|
| 任意 | 任意 | **DDML**（自主研发）|
| 低维（d < 20） | 任意 | MMC, ITML, DML-eig |
| 中维（20 ≤ d < 100） | 大 | NCA, LMNN |
| 中维（20 ≤ d < 100） | 小 | LDML, MCML |
| 高维（d ≥ 100） | 任意 | KLDA, KODML |
| 超高维 | 大 | LMNN, LDML |

---

## 性能调优

### DDML 参数调优

```java
// 特征选择为主（纯 L1）
DmlMetric metric = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// 稳定性为主（纯 L2）
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);

// 平衡模式（弹性网）
DmlMetric metricBalanced = ML.dml.diagDml(0.05, 0.05).fit(features, labels);
```

### 其他算法参数调优

```java
// NCA 早停策略
NcaDml nca = new NcaDml()
    .setConvergenceTol(1e-4)  // 启用早停（null 关闭）
    .setPatience(10)          // 连续 10 轮无足够改善则停止
    .setGradClip(5.0);        // 梯度裁剪防止爆炸

// LMNN 大间隔配置
LmnnDml lmnn = new LmnnDml()
    .setRank(2)
    .setTargetNeighbors(3)
    .setMargin(2.0)
    .setMaxSteps(50);
```

---

## 参考资料

### 自主研发算法（必读）

- **Li et al. (2024)**. Feature Selection and Grouping Effect Analysis for Credit Evaluation via Regularized Diagonal Distance Metric Learning. *INFORMS Journal on Computing*. DOI: [10.1287/ijoc.2023.0322](https://doi.org/10.1287/ijoc.2023.0322)

### 经典算法

- Goldberger et al. (2005). Neighbourhood components analysis. *NeurIPS*
- Weinberger & Saul (2009). Distance metric learning for large margin nearest neighbor classification. *JMLR*
- Xing et al. (2002). Distance metric learning with application to clustering with side-information. *NeurIPS*
- Globerson & Roweis (2006). Metric learning by collapsing classes. *NeurIPS*
- Ying & Li (2012). Distance metric learning with eigenvalue optimization. *JMLR*

---

## 示例

可直接运行的完整程序见
[DML-Examples](examples/DML-Examples.md)。

## 相关文档

- [机器学习总览](Machine-Learning.md) —— `ML` 门面概述（分类、回归、聚类）
- [降维算法](Machine-Learning.md#降维算法) —— `ML.dr` 中的 PCA / SVD / t-SNE / UMAP
- [DML-Examples](examples/DML-Examples.md) —— 完整示例程序
- [优化算法](Optimization-Algorithms.md) —— `fit` 背后的 LP / ADMM / L-BFGS 求解器
