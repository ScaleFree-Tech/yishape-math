# 统计操作

[English](../en/Statistics-Operations.md) | **简体中文**

通过 `com.yishape.lab.math.stats` 包中的 `Stats` 门面完成概率分布、假设检验、
参数估计、方差分析与高斯混合模型等统计计算。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
- [主要功能](#主要功能)
  - [概率分布创建](#1-概率分布创建)
  - [概率分布接口](#2-概率分布接口)
  - [具体分布类详解](#3-具体分布类详解)
  - [假设检验](#4-假设检验)
  - [参数估计](#5-参数估计)
  - [多元分布](#6-多元分布)
  - [高斯混合模型](#7-高斯混合模型)
  - [方差分析](#8-方差分析)
- [示例](#示例)
- [数值精度和算法](#数值精度和算法)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [应用场景](#应用场景)
- [与 SciPy 功能对照](#与-scipy-功能对照)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)
- [相关文档](#相关文档)

## 概述

`Stats` 门面及相关概率分布类提供完整的统计计算能力：概率密度/质量函数、
累积分布函数与随机采样。模块覆盖 8 种连续分布（正态、t、均匀、指数、卡方、
F、Beta、Gamma）和 6 种离散分布（伯努利、二项、泊松、几何、负二项、离散均匀），
并提供假设检验、参数估计、方差分析、多元分布与高斯混合模型等高级功能。

## 快速上手

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.testing.TestingResult;

import java.util.List;

public class StatisticsQuickStart {
    public static void main(String[] args) {
        // 标准正态分布（均值 0，标准差 1）
        NormalDistribution normal = Stats.norm(0.0, 1.0);
        double density = normal.pdf(0.0);      // 概率密度约 0.399
        double cdf = normal.cdf(1.96);         // 累积分布约 0.975
        double sample = normal.sample();       // 随机采样一个值

        // 单样本 t 检验：第三个参数是置信水平（0.95 表示 95%）
        IVector<Double> data = IVector.of(new double[]{14.1, 14.5, 14.8, 14.6, 15.1});
        TestingResult result = Stats.tester.testMeanEqualWithT(14.0, data, 0.95);
        System.out.println("通过 = " + result.pass + ", p 值 = " + result.p);

        // GMM 聚类（3 个分量，二维数据）
        List<IVector<Double>> dataList = List.of(
                IVector.of(new double[]{1.0, 2.0}),
                IVector.of(new double[]{1.5, 2.5}),
                IVector.of(new double[]{5.0, 6.0})
        );
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
        EMAlgorithm em = new EMAlgorithm();
        EMAlgorithm.EMResult emResult = em.fit(dataList, gmm);
        IVector<Double> testVector = IVector.of(new double[]{1.2, 2.1});
        int cluster = gmm.predictComponent(testVector);   // 最可能的分量
        System.out.println("收敛 = " + emResult.converged + ", 簇 = " + cluster);
    }
}
```

## 核心类

### Stats 类

`Stats` 是统计操作的核心工厂类，提供创建各种概率分布对象的静态方法，并暴露
三个子门面：`Stats.estimator`（参数估计）、`Stats.tester`（假设检验）、
`Stats.anova`（方差分析）。此外还提供 `corr` 与 `cov` 计算向量相关系数与协方差。

### 假设检验类

`HypothesisTesting` 提供常用假设检验，通过静态实例 `Stats.tester` 访问。

**主要方法：**
- `testMeanEqualWithT(h0, sample, confidence)` — 均值的单样本 t 检验
- `testVarEqualWithChi2(h0, sample, confidence)` — 方差的卡方检验

两个方法的 `h0` 是假设值，`confidence` 是 `(0, 1)` 区间内的置信水平
（例如 0.95 表示 95% 置信区间），返回 `TestingResult`。

### 参数估计类

`ParameterEstimation` 提供均值与方差的置信区间估计，通过静态实例
`Stats.estimator` 访问。

**主要方法：**
- `estimateMeanIntevalWithZ(sample, confidence, sigma)` — 总体标准差已知时用 Z 分布估计均值
- `estimateMeanIntevalWithT(sample, confidence)` — 总体标准差未知时用 t 分布估计均值
- `estimateVarIntevalWithChi2(sample, confidence)` — 用卡方分布估计方差

各方法返回 `Tuple2<Double, Double>`，其公开字段 `_1` / `_2` 分别为下界与上界。
省略 `confidence` 的重载默认使用 0.95。方法名中的 `Inteval` 是库中既有的拼写。

### 方差分析类

`ANOVA` 提供单因素、两因素与重复测量方差分析，以及假设条件检验，通过静态实例
`Stats.anova` 访问。

**主要方法：**
- `performOneWayANOVA(groups...)` — 对两组及以上数据做单因素方差分析
- `performTwoWayANOVA(data)` — 对 `[因素A][因素B][观测值]` 的 `double[][][]` 做两因素方差分析
- `performRepeatedMeasuresANOVA(data)` — 对 `[被试][时间点]` 的 `double[][]` 做重复测量方差分析
- `testNormality(group)` — 基于偏度与峰度的简化正态性检验
- `testHomogeneityOfVariance(groups...)` — 简化版 Levene 方差齐性检验
- `performTukeyHSD(groups...)` — Tukey HSD 多重比较（打印报告）

### 多元分布类

`MultivariateDistributions`（包 `com.yishape.lab.math.stats.distribution.multiv`）
是高维数据多元分布的工厂类。

**支持的多元分布：**
- `MultivariateNormalDistribution` — 多元正态分布
- `MultivariateTDistribution` — 多元 t 分布
- `MultivariateUniformDistribution` — 多元均匀分布
- `MultivariateExponentialDistribution` — 多元指数分布
- `MultivariateBetaDistribution` — 多元 Beta 分布（Dirichlet 分布）

### 高斯混合模型类

`GaussianMixtureModel`（包 `com.yishape.lab.math.stats.model`）实现高斯混合模型，
用于聚类与密度估计。

**主要功能：**
- 多元高斯分量混合
- 参数估计与模型拟合
- 聚类分析
- 密度估计
- 后验概率计算

### EM 算法类

`EMAlgorithm`（包 `com.yishape.lab.math.stats.model`）实现期望最大化算法，
用于高斯混合模型的参数估计。

**主要功能：**
- 迭代参数优化
- 收敛性检测
- 可选并行计算
- 数值稳定性防护

迭代次数通过构造函数配置——相关字段为 final，没有 setter：

```java
// 最大迭代次数、收敛阈值、是否输出详细信息
EMAlgorithm em = new EMAlgorithm(100, 1e-6, false);
```

### 结果类

#### TestingResult

假设检验结果，公开字段：
- `pass`（`Boolean`）— `h0` 落在置信区间内时为 `true`（不拒绝 H₀），否则为 `false`
- `p`（`double`）— 双侧 p 值
- `criticalInteval`（`Tuple2<Double, Double>`）— 所使用的置信区间

#### ANOVAResult

单因素方差分析结果，携带平方和（`ssBetween`、`ssWithin`、`ssTotal`）、
F 统计量（`fStatistic`）与 p 值（`p`）。

#### TwoWayANOVAResult

两因素方差分析结果，携带各效应的 F 统计量与 p 值：因素 A（`factorAF`、
`factorAP`）、因素 B（`factorBF`、`factorBP`）以及交互效应（`interactionF`、
`interactionP`）。

#### RepeatedMeasuresANOVAResult

重复测量方差分析结果，携带时间效应（`timeF`、`timeP`）与被试效应
（`subjectF`、`subjectP`）统计量。

> 注意：方差分析结果类目前以包级私有字段暴露这些统计量（没有公开 getter）。
> 通过 `perform*` 方法获得结果对象；位于 `com.yishape.lab.math.stats.anova`
> 包内的代码（如单元测试）可以直接读取这些字段。

## 主要功能

### 1. 概率分布创建

#### 连续型分布

```java
// 标准正态分布（均值 0，标准差 1）
NormalDistribution standardNormal = Stats.norm();

// 自定义正态分布：均值 5，标准差 2
NormalDistribution normal = Stats.norm(5.0, 2.0);

// 自由度为 10 的 t 分布
StudentDistribution tDist = Stats.t(10.0);

// 区间 [0, 10] 上的均匀分布
UniformDistribution uniform = Stats.uniform(0.0, 10.0);

// 速率参数 λ = 2 的指数分布
ExponentialDistribution exp = Stats.exponential(2.0);

// 自由度为 5 的卡方分布
Chi2Distribution chi2 = Stats.chi2(5.0);

// 分子自由度 5、分母自由度 10 的 F 分布
FDistribution fDist = Stats.f(5.0, 10.0);

// 形状参数 α = 2、β = 3 的 Beta 分布
BetaDistribution beta = Stats.beta(2.0, 3.0);

// 形状参数 α = 2、速率参数 β = 1 的 Gamma 分布
GammaDistribution gamma = Stats.gamma(2.0, 1.0);
```

#### 离散型分布

```java
// 成功概率 0.3 的伯努利分布
BernoulliDistribution bernoulli = Stats.bernoulli(0.3);

// 试验次数 10、成功概率 0.5 的二项分布
BinomialDistribution binomial = Stats.binomial(10, 0.5);

// 速率 λ = 2.5 的泊松分布
PoissonDistribution poisson = Stats.poisson(2.5);

// 成功概率 0.2 的几何分布
GeometricDistribution geometric = Stats.geometric(0.2);

// 成功次数 3、成功概率 0.4 的负二项分布
NegativeBinomialDistribution negBin = Stats.negativeBinomial(3, 0.4);

// {1, 2, ..., 6} 上的离散均匀分布
DiscreteUniformDistribution discreteUniform = Stats.discreteUniform(1, 6);
```

### 2. 概率分布接口

所有分布实现以下两个接口之一，方法面保持统一：
- 连续型分布实现 `IContinuousDistribution`
- 离散型分布实现 `IDiscreteDistribution`

#### 基本统计量

以下方法均返回 `double`：

```java
double mean = distribution.mean();           // 均值
double variance = distribution.var();        // 方差
double stdDev = distribution.std();          // 标准差
double median = distribution.median();       // 中位数
double mode = distribution.mode();           // 众数
double q1 = distribution.q1();               // 第一四分位数
double q3 = distribution.q3();               // 第三四分位数
double skewness = distribution.skewness();   // 偏度
double kurtosis = distribution.kurtosis();   // 超额峰度
```

#### 概率函数

**连续型分布：**
```java
double pdfValue = distribution.pdf(x);              // 概率密度
double cdfValue = distribution.cdf(x);              // 累积概率
double ppfValue = distribution.ppf(probability);    // 分位数（逆 CDF）
double sfValue = distribution.sf(x);                // 生存函数
double isfValue = distribution.isf(probability);    // 逆生存函数
```

**离散型分布** — `pmf` / `sf` 接受 `int` 点，`ppf` / `isf` 返回 `int` 分位数：

```java
double pmfValue = distribution.pmf(x);           // 概率质量
double cdfValue = distribution.cdf(x);           // 累积概率
int ppfValue = distribution.ppf(probability);    // 分位数（逆 CDF）
double sfValue = distribution.sf(x);             // 生存函数
int isfValue = distribution.isf(probability);    // 逆生存函数
```

#### 随机采样

**连续型分布：**
```java
double sample = distribution.sample();                 // 采样一个值
double[] samples = distribution.sample(1000);          // 采样 1000 个值
```

**离散型分布：**
```java
int sample = distribution.sample();                    // 采样一个值
int[] samples = distribution.sample(1000);             // 采样 1000 个值
```

### 3. 具体分布类详解

#### NormalDistribution

正态分布（高斯分布）是统计学中最重要的连续分布。

**概率密度：**
```
f(x) = (1/(σ√(2π))) * e^(-(x-μ)²/(2σ²))
```

**特性：**
- 均值 μ，方差 σ²，标准差 σ
- 偏度 0（对称）
- 超额峰度 0

**应用场景：** 中心极限定理、假设检验、质量控制、金融建模。

#### StudentDistribution

t 分布用于小样本推断，特别适合总体方差未知的场合。

**特性：**
- 自由度 > 1 时均值为 0
- 自由度 > 2 时方差为 df/(df-2)
- 自由度越大越接近正态分布

**应用场景：** t 检验、置信区间估计、回归分析。

#### UniformDistribution

指定区间上密度恒定。

**概率密度：**
```
f(x) = 1/(b-a)  当 a ≤ x ≤ b，否则为 0
```

**特性：**
- 均值 (a+b)/2
- 方差 (b-a)²/12
- 偏度 0（对称）
- 超额峰度 -1.2

**应用场景：** 随机数生成、蒙特卡洛模拟、质量控制。

#### ExponentialDistribution

泊松过程中事件间隔时间，速率参数 λ > 0。

**概率密度：**
```
f(x) = λe^(-λx)  当 x ≥ 0，否则为 0
```

**特性：**
- 均值 1/λ
- 方差 1/λ²
- 标准差 1/λ
- 偏度 2
- 超额峰度 6

**应用场景：** 可靠性分析、排队论、生存分析。

#### Chi2Distribution

独立标准正态变量平方和的分布。

**特性：**
- 均值 df
- 方差 2·df
- 偏度 √(8/df)
- 超额峰度 12/df

**应用场景：** 卡方检验、方差分析、拟合优度检验。

#### FDistribution

两个独立卡方变量（各自除以自由度）之比的分布。

**特性：**
- d2 > 2 时均值为 d2/(d2-2)
- d2 > 4 时方差为 2·d2²(d1+d2-2)/(d1(d2-2)²(d2-4))

**应用场景：** F 检验、方差分析、回归分析。

#### BetaDistribution

定义在 [0, 1] 上、由形状参数 α 与 β 控制的连续分布。

**概率密度：**
```
f(x) = (1/B(α,β)) * x^(α-1) * (1-x)^(β-1)
```

**特性：**
- 均值 α/(α+β)
- 方差 αβ/((α+β)²(α+β+1))
- 支持区间 [0, 1]

**应用场景：** 贝叶斯统计、比例建模、先验分布、机器学习。

#### GammaDistribution

定义在 [0, ∞) 上、由形状 α > 0 与**速率** β > 0 控制的连续分布。
（`Stats.gamma(alpha, beta)` 采用速率参数化：密度中含有 `e^(-βx)`。）

**概率密度：**
```
f(x) = (β^α / Γ(α)) * x^(α-1) * e^(-βx)
```

**特性**（速率参数化）：
- 均值 α/β
- 方差 α/β²
- 支持区间 [0, ∞)

> **API 说明：** 上述均值与方差是上文速率形式密度的数学性质。当前
> `GammaDistribution.mean()` / `var()` 的实现返回的是**尺度**形式
> （`α·β`、`α·β²`）——例如 `Stats.gamma(2, 3).mean()` 返回 `6` 而不是
> `2/3`。需要与该密度一致的结果时，请直接用 α 与 β 计算速率形式的矩。

**应用场景：** 等待时间建模、可靠性分析、贝叶斯统计、机器学习。

#### BernoulliDistribution

只有两个结果：成功（1）与失败（0）。

**概率质量：**
```
P(X=1) = p, P(X=0) = 1-p
```

**特性：**
- 均值 p
- 方差 p(1-p)
- 支持区间 {0, 1}

**应用场景：** 二分类问题、成功/失败事件建模、随机试验、质量控制。

#### BinomialDistribution

n 次独立伯努利试验中成功次数的分布。

**概率质量：**
```
P(X=k) = C(n,k) * p^k * (1-p)^(n-k)
```

**特性：**
- 均值 np
- 方差 np(1-p)
- 支持区间 {0, 1, ..., n}

**应用场景：** 重复试验建模、质量控制、市场调研、医学试验。

#### PoissonDistribution

固定区间内随机事件发生次数的分布。

**概率质量：**
```
P(X=k) = (λ^k * e^(-λ)) / k!
```

**特性：**
- 均值 λ
- 方差 λ
- 支持区间 {0, 1, 2, ...}

**应用场景：** 事件计数建模、排队论、可靠性分析、生物学建模。

#### GeometricDistribution

首次成功所需试验次数的分布。

**概率质量：**
```
P(X=k) = (1-p)^(k-1) * p, k = 1, 2, 3, ...
```

**特性：**
- 均值 1/p
- 方差 (1-p)/p²
- 支持区间 {1, 2, 3, ...}

**应用场景：** 等待时间建模、可靠性分析、首次成功时间、排队论。

#### NegativeBinomialDistribution

第 r 次成功所需试验次数的分布。

**概率质量：**
```
P(X=k) = C(k-1, r-1) * p^r * (1-p)^(k-r), k = r, r+1, ...
```

**特性：**
- 均值 r/p
- 方差 r(1-p)/p²
- 支持区间 {r, r+1, r+2, ...}

**应用场景：** 重复试验建模、可靠性分析、计数数据建模、过度分散数据。

#### DiscreteUniformDistribution

有限个连续整数上等概率的分布。

**概率质量：**
```
P(X=k) = 1/n, k = a, a+1, ..., b   （n = b-a+1）
```

**特性：**
- 均值 (a+b)/2
- 方差 ((b-a+1)²-1)/12
- 支持区间 {a, a+1, ..., b}

**应用场景：** 随机选择、等概率选择、模拟实验、游戏设计。

### 4. 假设检验

#### 算法原理

假设检验回答的问题是：**这份样本数据是否有足够证据拒绝先验假设？**

**核心思想：** 先假设原假设（H₀）为真，计算观测到当前数据（或更极端数据）的概率
（p 值）。若 p < α，则在显著性水平 α 下拒绝 H₀。

**两类错误：**
- **第一类错误（α）**：H₀ 为真却被拒绝 — 误报
- **第二类错误（β）**：H₀ 为假却被保留 — 漏报

α 与 β 此消彼长；α = 0.05 是「误报风险」与「检验功效」之间的常用折中。

**为什么 p < 0.05 就拒绝？** p 值是在 H₀ 为真的前提下观测到当前或更极端数据的
概率。p = 0.03 意味着：若 H₀ 为真，100 次抽样中大约有 3 次会呈现如此极端的
结果——概率足够小，因而有理由怀疑 H₀。

**t 检验 vs Z 检验：** 当总体标准差 σ 未知时（实际中几乎总是如此），用样本标准差
s 代替并改用 t 分布。样本量越大，t 分布越接近正态分布。

**使用建议：**

| 场景 | 方法 | 何时使用 |
|------|------|----------|
| 总体 σ 已知 | Z 检验 | n > 30，或分布已知 |
| 总体 σ 未知 | t 检验 | 任意样本量；通常用这个 |
| 检验方差 | 卡方检验 | 将样本方差与目标值比较 |
| 比较多组均值 | ANOVA | 3 组及以上同时比较 |

#### 均值检验

```java
// 单样本 t 检验：样本均值是否等于 h0
TestingResult result = Stats.tester.testMeanEqualWithT(h0, sample, 0.95);

if (result.pass) {
    System.out.println("不拒绝原假设");
} else {
    System.out.println("拒绝原假设");
}
System.out.println("p 值: " + result.p);
System.out.println("置信区间: ["
        + result.criticalInteval._1 + ", " + result.criticalInteval._2 + "]");
```

#### 方差检验

```java
// 卡方检验：样本方差是否等于 h0
TestingResult result = Stats.tester.testVarEqualWithChi2(h0, sample, 0.95);
```

### 5. 参数估计

#### 算法原理

参数估计回答的问题是：**根据样本数据，总体参数的最佳估计是多少？**

**点估计 vs 区间估计：**
- **点估计** — 给出一个具体数值（如 `x̄ = 5.2`），不带误差范围
- **区间估计** — 给出一个区间（如 `[4.8, 5.6]`）并附带置信度（如 95%）

**为什么分母用 n-1？** 样本方差 `s² = Σ(xi - x̄)² / (n-1)` 中的 n-1 叫自由度：
一旦均值已知，n 个偏差中只有 n-1 个是自由的。取 n-1 使 s² 成为总体方差的无偏估计。

**置信区间的正确解读：**「95% 置信区间为 [4.8, 5.6]」**不等于**「真实均值有 95%
概率落在 [4.8, 5.6]」。它的含义是：若重复抽样 100 次并构建 100 个置信区间，
大约有 95 个会包含真实均值。具体某一次的区间要么包含、要么不包含真实均值。

**Z 分布 vs t 分布：**

| | Z 分布 | t 分布 |
|--|--------|--------|
| 何时使用 | σ 已知（少见） | σ 未知（通常） |
| 分母 | σ/√n | s/√n |
| 样本量大时 | ≈ t 分布 | ≈ Z 分布 |

实际中几乎总是用 t 分布，因为总体 σ 几乎永远不会已知。

#### 均值估计

```java
// 总体标准差 sigma 已知 — Z 区间
// 签名：estimateMeanIntevalWithZ(sample, confidence, sigma)
Tuple2<Double, Double> meanIntervalZ =
        Stats.estimator.estimateMeanIntevalWithZ(sample, 0.95, sigma);

// 总体标准差未知 — t 区间
Tuple2<Double, Double> meanIntervalT =
        Stats.estimator.estimateMeanIntevalWithT(sample, 0.95);
```

#### 方差估计

```java
// 方差的卡方区间
Tuple2<Double, Double> varInterval =
        Stats.estimator.estimateVarIntevalWithChi2(sample, 0.95);
```

### 6. 多元分布

#### 多元正态分布

```java
// 三维标准多元正态分布
MultivariateNormalDistribution stdMvn = MultivariateDistributions.standardNormal(3);

// 自定义均值与协方差
double[] mean = {1.0, 2.0, 3.0};
double[][] covariance = {
    {1.0, 0.5, 0.2},
    {0.5, 1.0, 0.3},
    {0.2, 0.3, 1.0}
};
MultivariateNormalDistribution mvn = MultivariateDistributions.normal(mean, covariance);

// pdf 与 sample 使用 / 返回 IVector<Double>
IVector<Double> x = IVector.of(new double[]{1.5, 2.5, 3.5});
double pdfValue = mvn.pdf(x);

List<IVector<Double>> samples = mvn.sample(1000);   // 1000 个向量的列表
IMatrix<Double> sampleMatrix = mvn.sampleMatrix(1000);  // n × 维度
```

#### 多元 t 分布

```java
IVector<Double> location = Linalg.vector(new double[]{0.0, 0.0});
IMatrix<Double> scale = Linalg.eye(2);
MultivariateTDistribution mvt =
        MultivariateDistributions.t(location, scale, 5.0);  // 自由度 = 5

IVector<Double> x = IVector.of(new double[]{1.0, 2.0});
double pdfValue = mvt.pdf(x);
```

### 7. 高斯混合模型

#### 算法原理

GMM 把数据看作由**多个高斯分布混合生成**，每个分布代表一个潜在的「簇」。

**EM 算法**（每次迭代两步）：
1. **E 步（Expectation）** — 在当前高斯参数已知的条件下，计算每条数据属于每个簇的
   后验概率（软分配）
2. **M 步（Maximization）** — 根据软分配，重新估计每个高斯的均值、协方差与权重

重复直到收敛或达到最大迭代次数。

**为什么 GMM 比 K-Means 更强？** K-Means 是硬分配（每个点只属于一个簇），GMM 是
软分配（给出概率）。因此 GMM 能发现大小不同、形状不同的簇，给出每个点的不确定性，
并能建模协方差（椭圆形簇，而非圆形）。

**协方差类型选择**（K 个分量的协方差自由参数总数——均值与权重另计）：

| 类型 | 协方差自由参数总数 | 适用场景 |
|------|----------------|----------|
| 球形（各向同性） | K×1 | 簇大小相似、圆形 |
| 对角协方差 | K×D | 特征独立、轴对齐椭圆 |
| 满协方差 | K×D(D+1)/2 | 簇形状任意、特征相关 |

**K 值选择：** 用 BIC 或 AIC 评估 — `BIC = -2·log(L) + k·log(n)`，越小越好。
`EMAlgorithm` 提供 `computeBIC` 与 `computeAIC`。

#### 创建和训练 GMM

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;

import java.util.Arrays;
import java.util.List;

// 3 个分量，二维数据
GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);

double[][] data = {
    {1.0, 2.0}, {1.5, 2.5}, {2.0, 3.0},
    {5.0, 6.0}, {5.5, 6.5}, {6.0, 7.0},
    {9.0, 10.0}, {9.5, 10.5}, {10.0, 11.0}
};
List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(IVector::of).toList();

EMAlgorithm em = new EMAlgorithm();          // 默认：100 次迭代，阈值 1e-6
EMAlgorithm.EMResult result = em.fit(dataList, gmm);

System.out.println("收敛: " + result.converged);
System.out.println("迭代次数: " + result.iterations);
System.out.println("对数似然: " + result.logLikelihood);
```

#### 聚类和密度估计

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

// predict / pdf / computePosteriors 均接收 IVector<Double>
List<IVector<Double>> newDataList = Arrays.asList(
        Linalg.vector(new double[]{1.2, 2.3}),
        Linalg.vector(new double[]{5.8, 6.9}),
        Linalg.vector(new double[]{9.1, 10.2})
);

for (IVector<Double> v : newDataList) {
    int cluster = gmm.predictComponent(v);   // 最可能的分量索引
    System.out.println("簇: " + cluster);
}

double density = gmm.pdf(newDataList.get(0));              // 返回 double
IVector<Double> posteriors = gmm.computePosteriors(newDataList.get(0));
System.out.println("后验概率: " + posteriors);
```

`predict(x)` 是 `computePosteriors(x)` 的别名，返回后验概率向量；
`predictComponent(x)` 返回最大后验分量的索引（`int`）。

### 8. 方差分析

#### 算法原理

方差分析**把总体方差拆开**，看组间差异是否远大于组内差异。

**直观理解：** 三组学生分数中，各组内部有高有低（组内方差），三组平均分之间有
差距（组间方差）。若组间差距远大于组内差距，说明分组因素的作用不只是随机波动。

**F 统计量：**

```
F = 组间方差 / 组内方差
  = (SS_between / (k-1)) / (SS_within / (N-k))
```

- k = 组数，N = 总样本数
- SS = 平方和（Sum of Squares）
- F 越大 → p 值越小 → 越有理由拒绝 H₀（各组均值相等）

**为什么不用两两 t 检验？** 多次两两 t 检验会累积误差（多重比较问题），使假阳性
率飙升。ANOVA 一次检验 k 组；显著后再用 Tukey HSD 等事后检验做具体配对比较。

**三种类型：**

| 类型 | 何时使用 | 约束 |
|------|----------|------|
| 单因素 ANOVA | 一个分组因素（如药物剂量 A/B/C） | 组间独立 |
| 两因素 ANOVA | 两个分组因素（如药物 + 性别） | 可分析交互效应 |
| 重复测量 ANOVA | 同一对象多次测量 | 球形假设（Mauchly 检验） |

#### 单因素方差分析

```java
IDoubleVector group1 = IDoubleVector.of(new double[]{1.2, 2.3, 1.8, 3.1, 2.7});
IDoubleVector group2 = IDoubleVector.of(new double[]{2.1, 3.2, 2.8, 4.1, 3.5});
IDoubleVector group3 = IDoubleVector.of(new double[]{3.2, 4.1, 3.8, 5.2, 4.6});

ANOVAResult result = Stats.anova.performOneWayANOVA(group1, group2, group3);
// result 携带 ssBetween、ssWithin、ssTotal、fStatistic 与 p
```

#### 两因素方差分析

```java
// data[因素A][因素B][观测值] — 必须是 double[][][]
double[][][] data = {
    {{1.2, 1.5, 1.8}, {2.1, 2.4, 2.7}},   // 因素 A = 0
    {{2.3, 2.6, 2.9}, {3.2, 3.5, 3.8}}    // 因素 A = 1
};

TwoWayANOVAResult result = Stats.anova.performTwoWayANOVA(data);
// result 携带因素 A/B 与交互效应的 F 统计量及 p 值
```

#### 重复测量方差分析

```java
// data[被试][时间点] — 必须是 double[][]
double[][] data = {
    {1.2, 1.8, 2.1, 2.5},   // 被试 1
    {1.5, 2.0, 2.3, 2.7},   // 被试 2
    {1.8, 2.2, 2.5, 2.9}    // 被试 3
};

RepeatedMeasuresANOVAResult result = Stats.anova.performRepeatedMeasuresANOVA(data);
// result 携带时间效应与被试效应的 F 统计量及 p 值
```

#### 正态性检验

```java
// 简化检验：|偏度| < 1 且 |峰度| < 1
boolean isNormal = Stats.anova.testNormality(sample);
System.out.println("数据正态性: " + (isNormal ? "通过" : "未通过"));
```

#### 方差齐性检验

```java
// 跨组的简化 Levene 检验
boolean isHomogeneous = Stats.anova.testHomogeneityOfVariance(group1, group2, group3);
System.out.println("方差齐性: " + (isHomogeneous ? "通过" : "未通过"));
```

#### Tukey HSD 多重比较

```java
// 打印两两比较报告
Stats.anova.performTukeyHSD(group1, group2, group3);
```

## 示例

可运行的分主题示例见
[`examples/Statistics-Examples.md`](examples/Statistics-Examples.md)——
分布采样、假设检验、参数估计、GMM 聚类与方差分析。

## 数值精度和算法

### 正态分布算法

- **PDF：** 直接数学公式
- **CDF：** 误差函数近似（Abramowitz and Stegun）
- **PPF：** Beasley-Springer-Moro 近似
- **随机采样：** Box-Muller 变换

### 其他分布算法

- **t 分布：** 数值积分与近似方法
- **均匀分布：** 直接数学公式
- **指数分布：** 逆变换采样
- **卡方分布：** Gamma 函数近似
- **F 分布：** 基于 Beta 分布实现
- **Beta 分布：** Gamma 函数与数值积分
- **Gamma 分布：** 近似算法与查找表
- **离散分布：** 逆变换采样与拒绝采样

## 性能特性

### 计算效率

- 高效的数值算法实现
- 预计算常量与查找表
- 优化的随机数生成算法

### 内存使用

- 最小化临时对象创建
- 高效的数组操作
- 智能的缓存策略

### 数值稳定性

- 稳定的数值算法
- 边界情况处理
- 精度控制

## 注意事项

1. **参数验证** — 所有分布类都会校验输入参数，非法参数抛出
   `IllegalArgumentException`。
2. **数值精度** — 计算使用 `double`，在边界附近注意浮点精度限制。
3. **边界情况** — 特殊值（`NaN`、无穷大）按方法各自处理，详见具体分布的 Javadoc。
4. **随机性** — 分布类的采样无法通过用户传入的 `Random` 设定种子；多数内部使用
   `Math.random()`（`NormalDistribution.sample()` 使用 `ThreadLocalRandom`）。
   GMM 场景可使用 `GaussianMixtureModel(int, int, Random)` 重载传入可控随机源。
5. **结果可见性** — `TestingResult` 字段是公开的；方差分析结果字段目前是包级私有
   （见 [结果类](#结果类)）。
6. **Gamma 的 `mean()` / `var()`** — `GammaDistribution.mean()` 与 `var()` 返回
   尺度形式的矩（`α·β`、`α·β²`），与上文记录的速率形式密度
   （均值 α/β、方差 α/β²）不一致。详见
   [GammaDistribution](#gammadistribution)。

## 扩展性

### 添加新分布

1. 实现 `IContinuousDistribution` 或 `IDiscreteDistribution` 接口。
2. 在 `Stats` 类中添加工厂方法。
3. 添加相应的单元测试。

### 自定义分布

```java
public class CustomDistribution implements IContinuousDistribution {
    // 实现接口方法：mean()、var()、std()、median()、mode()、q1()、q3()
    // 以及 skewness()、kurtosis()、sample()、sample(int)、pdf(double)
    // 还有 cdf(double)、ppf(double)、sf(double)、isf(double) 等
}
```

## 应用场景

### 统计分析

- 描述性统计
- 假设检验
- 置信区间估计
- 回归分析

### 数据科学

- 数据建模
- 蒙特卡洛模拟
- 风险评估
- 质量控制

### 机器学习

- 特征分布分析
- 数据预处理
- 模型验证
- 不确定性量化

### 金融工程

- 风险建模
- 期权定价
- 投资组合优化
- 压力测试

## 与 SciPy 功能对照

| 功能类别 | Stats / 分布 API | SciPy | 说明 |
|----------|------------------|-------|------|
| **分布创建** | | | |
| 正态分布 | `Stats.norm(mean, std)` | `scipy.stats.norm(mean, std)` | 创建正态分布 |
| t 分布 | `Stats.t(df)` | `scipy.stats.t(df)` | 创建 t 分布 |
| 均匀分布 | `Stats.uniform(a, b)` | `scipy.stats.uniform(a, b-a)` | 创建均匀分布 |
| 指数分布 | `Stats.exponential(rate)` | `scipy.stats.expon(scale=1/rate)` | 创建指数分布 |
| 卡方分布 | `Stats.chi2(df)` | `scipy.stats.chi2(df)` | 创建卡方分布 |
| F 分布 | `Stats.f(df1, df2)` | `scipy.stats.f(df1, df2)` | 创建 F 分布 |
| Beta 分布 | `Stats.beta(α, β)` | `scipy.stats.beta(α, β)` | 创建 Beta 分布 |
| Gamma 分布 | `Stats.gamma(α, β)`（β 为速率） | `scipy.stats.gamma(α, scale=1/β)` | 创建 Gamma 分布 |
| **离散型分布** | | | |
| 伯努利分布 | `Stats.bernoulli(p)` | `scipy.stats.bernoulli(p)` | 创建伯努利分布 |
| 二项分布 | `Stats.binomial(n, p)` | `scipy.stats.binom(n, p)` | 创建二项分布 |
| 泊松分布 | `Stats.poisson(λ)` | `scipy.stats.poisson(λ)` | 创建泊松分布 |
| 几何分布 | `Stats.geometric(p)` | `scipy.stats.geom(p)` | 创建几何分布 |
| 负二项分布 | `Stats.negativeBinomial(r, p)` | `scipy.stats.nbinom(r, p) + r` | 第 r 次成功所需试验次数（scipy 计失败次数，需加 `r` 或用 `loc=r`） |
| 离散均匀分布 | `Stats.discreteUniform(a, b)` | `scipy.stats.randint(a, b+1)` | 创建离散均匀分布 |
| **基本统计量** | | | |
| 均值 | `dist.mean()` | `dist.mean()` | 分布均值 |
| 方差 | `dist.var()` | `dist.var()` | 分布方差 |
| 标准差 | `dist.std()` | `dist.std()` | 分布标准差 |
| 中位数 | `dist.median()` | `dist.median()` | 分布中位数 |
| 众数 | `dist.mode()` | `dist.mode()` | 分布众数 |
| 偏度 | `dist.skewness()` | `dist.stats(moments='s')` | 分布偏度 |
| 峰度 | `dist.kurtosis()` | `dist.stats(moments='k')` | 分布超额峰度 |
| **概率函数** | | | |
| PDF | `dist.pdf(x)` | `dist.pdf(x)` | 概率密度（连续） |
| PMF | `dist.pmf(x)` | `dist.pmf(x)` | 概率质量（离散） |
| CDF | `dist.cdf(x)` | `dist.cdf(x)` | 累积概率 |
| PPF | `dist.ppf(p)` | `dist.ppf(p)` | 分位数 |
| 生存函数 | `dist.sf(x)` | `dist.sf(x)` | 生存函数 |
| 逆生存函数 | `dist.isf(p)` | `dist.isf(p)` | 逆生存函数 |
| **随机采样** | | | |
| 单个样本 | `dist.sample()` | `dist.rvs()` | 采样一个值 |
| 多个样本 | `dist.sample(n)` | `dist.rvs(n)` | 采样 n 个值 |
| **分位数** | | | |
| 第一四分位数 | `dist.q1()` | `dist.ppf(0.25)` | 25% 分位数 |
| 第三四分位数 | `dist.q3()` | `dist.ppf(0.75)` | 75% 分位数 |
| 自定义分位数 | `dist.ppf(p)` | `dist.ppf(p)` | 概率 p 处的分位数 |
| **假设检验** | | | |
| 均值 t 检验 | `tester.testMeanEqualWithT(h0, sample, conf)` | `scipy.stats.ttest_1samp(sample, h0)` | 单样本均值检验 |
| 方差卡方检验 | `tester.testVarEqualWithChi2(h0, sample, conf)` | `(n-1)*s2/h0` 对照 `scipy.stats.chi2(n-1)` | 单方差 χ² 检验（不是 `chisquare`） |
| **参数估计** | | | |
| 均值 Z 估计 | `estimator.estimateMeanIntevalWithZ(sample, conf, σ)` | `scipy.stats.norm.interval(conf, loc=mean, scale=σ/√n)` | 已知方差 |
| 均值 t 估计 | `estimator.estimateMeanIntevalWithT(sample, conf)` | `scipy.stats.t.interval(conf, df, loc=mean, scale=s/√n)` | 未知方差 |
| 方差估计 | `estimator.estimateVarIntevalWithChi2(sample, conf)` | `scipy.stats.chi2.interval(conf, df, scale=s²)` | 方差区间 |
| **方差分析** | | | |
| 单因素 | `Stats.anova.performOneWayANOVA(groups...)` | `scipy.stats.f_oneway(*groups)` | 单因素方差分析 |
| 两因素 | `Stats.anova.performTwoWayANOVA(data)` | `statsmodels` ANOVA | 两因素方差分析 |
| 重复测量 | `Stats.anova.performRepeatedMeasuresANOVA(data)` | `statsmodels` AnovaRM | 重复测量方差分析 |
| 正态性 | `Stats.anova.testNormality(sample)` | `scipy.stats.normaltest(sample)` | 简化偏度/峰度检验 |
| 方差齐性 | `Stats.anova.testHomogeneityOfVariance(groups...)` | `scipy.stats.levene(*groups)` | 简化 Levene 检验 |
| Tukey HSD | `Stats.anova.performTukeyHSD(groups...)` | `scipy.stats.tukey_hsd(*groups)` | 打印两两比较报告 |
| **多元分布** | | | |
| 多元正态 | `MultivariateDistributions.normal(mean, cov)` | `scipy.stats.multivariate_normal(mean, cov)` | 多元正态分布 |
| 多元 t | `MultivariateDistributions.t(location, scale, df)` | `scipy.stats.multivariate_t(mean, scale, df)` | 多元 t 分布 |
| 多元均匀 | `MultivariateDistributions.uniform(low, high)` | — | `scipy.stats` 无多元均匀分布对应项 |
| **高斯混合模型** | | | |
| GMM 创建 | `new GaussianMixtureModel(nComponents, dimension)` | `sklearn.mixture.GaussianMixture(n_components)` | 高斯混合模型 |
| EM 训练 | `em.fit(data, gmm)` | `gmm.fit(data)` | EM 算法训练 |
| 聚类预测 | `gmm.predictComponent(vector)` | `gmm.predict(data)` | 最可能的分量 |
| 概率密度 | `gmm.pdf(vector)` | `np.exp(gmm.score_samples(data))` | `score_samples` 返回**对数**密度 |

## 最佳实践

### 选择合适分布

1. **正态分布** — 中心极限定理、对称数据
2. **t 分布** — 小样本、方差未知
3. **均匀分布** — 等概率事件
4. **指数分布** — 等待时间、寿命数据
5. **卡方分布** — 方差检验、拟合优度
6. **F 分布** — 方差比较、回归分析
7. **Beta 分布** — 比例建模、贝叶斯统计
8. **Gamma 分布** — 等待时间、可靠性分析
9. **伯努利分布** — 二分类问题
10. **二项分布** — 重复试验
11. **泊松分布** — 事件计数
12. **几何分布** — 首次成功时间
13. **负二项分布** — 过度分散计数数据
14. **离散均匀分布** — 等概率离散选择

### 数值计算建议

1. **精度控制** — 全程使用 `double`，注意浮点精度限制。
2. **边界处理** — 刻意处理极值与特殊值。
3. **参数验证** — 构造分布前先校验输入参数。
4. **异常处理** — 捕获非法参数抛出的 `IllegalArgumentException`。

### 性能优化建议

1. **批量采样** — 用 `sample(n)`，不要循环调用 `sample()`。
2. **缓存结果** — 热点循环中复用已计算的值。
3. **内存管理** — 及时释放大型采样数组。
4. **算法选择** — 按精度要求选择合适的算法。

## 常见问题

### Q1: p 值很小（< 0.01），能说明什么？

p < 0.01 意味着：若原假设（H₀）为真，观测到如此极端数据的概率不到 1%。这是反对
H₀ 的较强证据，但**不等于证明 H₀ 绝对为假**——仍可能是小概率事件发生，或多重
比较导致的假阳性。

**建议：**
- p 值接近 0.05 边界时，报告精确 p 值而非简单「显著/不显著」
- 结合效应量（effect size）判断实际意义，而不仅仅看 p 值

### Q2: 小样本（n < 30）能用 t 检验吗？

**能**，t 检验本来就是为小样本设计的（用样本标准差代替未知的总体标准差）。但需满足：
- 数据近似正态分布（可用 Q-Q 图检查，或简化的 `Stats.anova.testNormality(sample)`）
- 无明显异常值（可先用箱线图检查）

若数据严重非正态，改用非参数检验（如 Mann-Whitney U 检验）。

### Q3: 样本量很大时，t 检验总是显著？

**是的**，这是大样本的「假阳性」陷阱。样本量越大，标准误越小，t 统计量越大，即使
效应量极小（如两组均值差 0.01）也会显著。

**缓解办法：**
- 始终报告效应量（如 Cohen's d）
- 用置信区间判断实际意义：区间是否包含有实际价值的范围
- 预先设定最小重要差异，作为实际等值边界

### Q4: 正态分布的置信区间和 t 检验的置信区间有什么区别？

**没有本质区别**。t 检验用 t 分布计算置信区间，样本量足够大时 t 分布 ≈ 正态分布，
两者重合。区别在于：
- Z 分布（正态）：σ 已知时使用
- t 分布：σ 未知（通常情况）时使用，区间稍宽一些

### Q5: GMM 聚类收敛很慢？

**原因：**
1. 组件数 K 过多，与数据规模不匹配
2. 满秩协方差矩阵计算量大
3. 初始化不当导致早熟收敛

**解决：**
1. 用 K-Means++ 结果作为 GMM 初始化：
   `gmm.initializeWithKMeansPlusPlus(data)`
   （或 `em.fit(data, numComponents, true)`）
2. 优先选用更简单的协方差结构——自行构造各分量（模型本身没有协方差类型开关）
3. 用 `new EMAlgorithm(100, 1e-6, false)` 限制迭代次数，并监控对数似然变化

### Q6: 分布拟合后，如何判断哪个分布最好？

不能只看 p 值（通过检验 ≠ 最好）。选型应综合：
1. **AIC / BIC**：越小越好，同时惩罚参数数量
2. **可视化**：Q-Q 图比较拟合分布与经验分布
3. **物理意义**：根据数据生成机制选择分布（如等待时间 → 指数分布）

## 相关文档

- [`examples/Statistics-Examples.md`](examples/Statistics-Examples.md) — 可运行的统计示例
- [Vector-Operations.md](Vector-Operations.md) — 全文使用的 `IVector` 样本类型
- [Matrix-Operations.md](Matrix-Operations.md) — 协方差/尺度所用的 `IMatrix` 类型
- [Math-Utilities.md](Math-Utilities.md) — 分布背后的数值工具
- [DataFrame-Operations.md](DataFrame-Operations.md) — 把列数据送入检验与估计
- [Machine-Learning.md](Machine-Learning.md) — `KMeansPlusPlus` 等聚类入口
