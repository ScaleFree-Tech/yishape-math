# 统计操作示例

[English](../../en/examples/Statistics-Examples.md) | **简体中文**

`com.yishape.lab.math.stats` 包中 `Stats` 门面的可运行示例——分布、抽样、
参数估计、假设检验、方差分析、蒙特卡洛模拟以及高斯混合模型。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [第一部分：入门基础 (Level 1 - 基础入门)](#第一部分入门基础-level-1---基础入门)
  - [1.1 基本概念](#11-基本概念)
  - [1.2 正态分布基础](#12-正态分布基础)
  - [1.3 均匀分布基础](#13-均匀分布基础)
- [第二部分：基础应用 (Level 2 - 基础应用)](#第二部分基础应用-level-2---基础应用)
  - [2.1 正态分布应用](#21-正态分布应用)
  - [2.2 随机采样基础](#22-随机采样基础)
  - [2.3 指数分布基础](#23-指数分布基础)
- [第三部分：中级应用 (Level 3 - 中级应用)](#第三部分中级应用-level-3---中级应用)
  - [3.1 t分布应用](#31-t分布应用)
  - [3.2 卡方分布应用](#32-卡方分布应用)
  - [3.3 F分布应用](#33-f分布应用)
  - [3.4 泊松分布应用](#34-泊松分布应用)
- [第四部分：高级应用 (Level 4 - 高级应用)](#第四部分高级应用-level-4---高级应用)
  - [4.1 参数估计](#41-参数估计)
  - [4.2 假设检验](#42-假设检验)
  - [4.3 二项分布应用](#43-二项分布应用)
- [第五部分：专业应用 (Level 5 - 专业应用)](#第五部分专业应用-level-5---专业应用)
  - [5.1 质量控制分析](#51-质量控制分析)
  - [5.2 金融风险评估](#52-金融风险评估)
  - [5.3 可靠性分析](#53-可靠性分析)
  - [5.4 实验设计分析](#54-实验设计分析)
  - [5.5 方差分析应用](#55-方差分析应用)
  - [5.6 蒙特卡洛模拟](#56-蒙特卡洛模拟)
- [第六部分：高级统计建模 (Level 6 - 高级统计建模)](#第六部分高级统计建模-level-6---高级统计建模)
  - [6.1 多元分布应用](#61-多元分布应用)
  - [6.2 高斯混合模型应用](#62-高斯混合模型应用)
  - [6.3 EM算法高级应用](#63-em算法高级应用)
  - [6.4 实际应用案例](#64-实际应用案例)
- [学习路径建议](#学习路径建议)
  - [初学者路径](#初学者路径)
  - [中级用户路径](#中级用户路径)
  - [高级用户路径](#高级用户路径)
  - [专业用户路径](#专业用户路径)
- [总结](#总结)
  - [新增功能亮点](#新增功能亮点)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

本文档按从简到繁介绍 `Stats` 工厂与各分布、检验等用法；向量数据推荐用 `Linalg.vector(...)` 得到 `IVector<Double>`，再与统计模块配合。

## 快速上手

最小完整示例——对样本数据向量计算基本统计量。完整 API 见
[`../Statistics-Operations.md`](../Statistics-Operations.md)。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;

public class BasicStatisticsExample {
    public static void main(String[] args) {
        // 创建示例数据
        double[] data = {1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8};
        IVector<Double> vector = Linalg.vector(data);
        
        // 计算基本统计量
        System.out.println("=== 基本统计量 ===");
        System.out.println("数据: " + Arrays.toString(data));
        System.out.println("均值: " + vector.meanValue());
        System.out.println("中位数: " + vector.median());
        System.out.println("标准差: " + vector.stdValue());
        System.out.println("方差: " + vector.varValue());
        System.out.println("最小值: " + vector.minValue());
        System.out.println("最大值: " + vector.maxValue());
        System.out.println("数据个数: " + vector.length());
    }
}
```

## 第一部分：入门基础 (Level 1 - 基础入门)

### 1.1 基本概念

#### 基本统计量计算

上面的[快速上手](#快速上手)是最小完整示例，覆盖基本向量统计量
（`meanValue`、`median`、`stdValue`、`varValue`、`minValue`、`maxValue`、
`length`）。后续小节在此基础上展开。

### 1.2 正态分布基础

```java
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;

public class NormalDistributionBasicExample {
    public static void main(String[] args) {
        // 创建标准正态分布（均值为0，标准差为1）
        NormalDistribution standardNormal = Stats.norm();
        System.out.println("标准正态分布: " + standardNormal);
        
        // 基本统计量
        System.out.println("均值: " + standardNormal.mean());
        System.out.println("标准差: " + standardNormal.std());
        System.out.println("方差: " + standardNormal.var());
        
        // 概率密度函数
        System.out.println("\n概率密度函数值:");
        double[] xValues = {-2.0, -1.0, 0.0, 1.0, 2.0};
        for (double x : xValues) {
            System.out.printf("PDF(%.1f) = %.4f%n", x, standardNormal.pdf(x));
        }
        
        // 累积分布函数
        System.out.println("\n累积分布函数值:");
        for (double x : xValues) {
            System.out.printf("CDF(%.1f) = %.4f%n", x, standardNormal.cdf(x));
        }
    }
}
```

### 1.3 均匀分布基础

```java
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.UniformDistribution;

public class UniformDistributionBasicExample {
    public static void main(String[] args) {
        // 创建均匀分布 [0, 1]
        UniformDistribution uniform = Stats.uniform(0.0, 1.0);
        System.out.println("均匀分布[0,1]: " + uniform);
        
        // 基本统计量
        System.out.println("均值: " + uniform.mean());
        System.out.println("标准差: " + uniform.std());
        System.out.println("方差: " + uniform.var());
        
        // 概率计算
        System.out.println("\n概率计算:");
        System.out.println("P(X ≤ 0.5) = " + uniform.cdf(0.5));
        System.out.println("P(0.3 ≤ X ≤ 0.7) = " + (uniform.cdf(0.7) - uniform.cdf(0.3)));
        
        // 分位数
        System.out.println("\n分位数:");
        System.out.println("50%分位数: " + uniform.ppf(0.5));
        System.out.println("90%分位数: " + uniform.ppf(0.9));
    }
}
```

## 第二部分：基础应用 (Level 2 - 基础应用)

### 2.1 正态分布应用

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.Stats;
public class NormalDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建自定义正态分布（均值=10，标准差=2）
        NormalDistribution normal = Stats.norm(10.0, 2.0);
        System.out.println("正态分布(μ=10, σ=2): " + normal);
        
        // 基本统计量
        System.out.println("均值: " + normal.mean());
        System.out.println("标准差: " + normal.std());
        System.out.println("方差: " + normal.var());
        
        // 概率计算
        System.out.println("\n概率计算:");
        System.out.println("P(X ≤ 12) = " + normal.cdf(12.0));
        System.out.println("P(X > 8) = " + normal.sf(8.0));
        System.out.println("P(8 ≤ X ≤ 12) = " + (normal.cdf(12.0) - normal.cdf(8.0)));
        
        // 分位数计算
        System.out.println("\n分位数:");
        double[] probabilities = {0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99};
        for (double p : probabilities) {
            System.out.printf("P=%.2f, 分位数=%.4f%n", p, normal.ppf(p));
        }
    }
}
```

### 2.2 随机采样基础

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class RandomSamplingBasicExample {
    public static void main(String[] args) {
        // 正态分布采样
        NormalDistribution normal = Stats.norm(5.0, 2.0);
        
        // 生成单个随机样本
        double sample = normal.sample();
        System.out.println("单个随机样本: " + sample);
        
        // 生成多个随机样本
        double[] samples = normal.sample(1000);
        System.out.println("生成了 " + samples.length + " 个随机样本");
        
        // 计算样本统计量
        IVector<Double> sampleVector = Linalg.vector(samples);
        System.out.println("\n样本统计量:");
        System.out.printf("样本均值: %.4f (理论值: %.4f)%n", sampleVector.meanValue(), normal.mean());
        System.out.printf("样本标准差: %.4f (理论值: %.4f)%n", sampleVector.stdValue(), normal.std());
        System.out.printf("样本方差: %.4f (理论值: %.4f)%n", sampleVector.varValue(), normal.var());
    }
}
```

### 2.3 指数分布基础

```java
import com.yishape.lab.math.stats.distribution.ExponentialDistribution;
import com.yishape.lab.math.stats.Stats;
public class ExponentialDistributionBasicExample {
    public static void main(String[] args) {
        // 创建指数分布（λ = 0.5）
        ExponentialDistribution exp = Stats.exponential(0.5);
        System.out.println("指数分布(λ=0.5): " + exp);
        
        // 基本统计量
        System.out.println("均值: " + exp.mean());
        System.out.println("标准差: " + exp.std());
        System.out.println("方差: " + exp.var());
        
        // 概率计算
        System.out.println("\n概率计算:");
        double[] times = {1.0, 2.0, 3.0, 5.0, 10.0};
        for (double t : times) {
            System.out.printf("P(X ≤ %.1f) = %.4f%n", t, exp.cdf(t));
            System.out.printf("P(X > %.1f) = %.4f%n", t, exp.sf(t));
        }
        
        // 生存函数（可靠性分析）
        System.out.println("\n生存函数（设备可靠性）:");
        for (double t : times) {
            System.out.printf("R(%.1f) = P(寿命 > %.1f) = %.4f%n", t, t, exp.sf(t));
        }
    }
}
```

## 第三部分：中级应用 (Level 3 - 中级应用)

### 3.1 t分布应用

```java
import com.yishape.lab.math.stats.distribution.StudentDistribution;
import com.yishape.lab.math.stats.Stats;
public class TDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建不同自由度的t分布
        StudentDistribution t5 = Stats.t(5.0);
        StudentDistribution t10 = Stats.t(10.0);
        StudentDistribution t30 = Stats.t(30.0);
        
        System.out.println("=== t分布比较 ===");
        System.out.println("t分布(5自由度): " + t5);
        System.out.println("t分布(10自由度): " + t10);
        System.out.println("t分布(30自由度): " + t30);
        
        // 统计量比较
        System.out.println("\n统计量比较:");
        System.out.printf("自由度5 - 均值: %.4f, 标准差: %.4f%n", t5.mean(), t5.std());
        System.out.printf("自由度10 - 均值: %.4f, 标准差: %.4f%n", t10.mean(), t10.std());
        System.out.printf("自由度30 - 均值: %.4f, 标准差: %.4f%n", t30.mean(), t30.std());
        
        // 临界值计算（用于假设检验）
        System.out.println("\n临界值计算（95%置信水平）:");
        double alpha = 0.05;
        System.out.printf("t(5)临界值: %.4f%n", t5.ppf(1.0 - alpha/2.0));
        System.out.printf("t(10)临界值: %.4f%n", t10.ppf(1.0 - alpha/2.0));
        System.out.printf("t(30)临界值: %.4f%n", t30.ppf(1.0 - alpha/2.0));
    }
}
```

### 3.2 卡方分布应用

```java
import com.yishape.lab.math.stats.distribution.Chi2Distribution;
import com.yishape.lab.math.stats.Stats;
public class ChiSquaredDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建不同自由度的卡方分布
        Chi2Distribution chi2_1 = Stats.chi2(1.0);
        Chi2Distribution chi2_5 = Stats.chi2(5.0);
        Chi2Distribution chi2_10 = Stats.chi2(10.0);
        
        System.out.println("=== 卡方分布比较 ===");
        System.out.println("卡方分布(1自由度): " + chi2_1);
        System.out.println("卡方分布(5自由度): " + chi2_5);
        System.out.println("卡方分布(10自由度): " + chi2_10);
        
        // 统计量比较
        System.out.println("\n统计量比较:");
        System.out.printf("自由度1 - 均值: %.4f, 标准差: %.4f%n", chi2_1.mean(), chi2_1.std());
        System.out.printf("自由度5 - 均值: %.4f, 标准差: %.4f%n", chi2_5.mean(), chi2_5.std());
        System.out.printf("自由度10 - 均值: %.4f, 标准差: %.4f%n", chi2_10.mean(), chi2_10.std());
        
        // 临界值计算
        System.out.println("\n临界值计算（95%置信水平）:");
        double alpha = 0.05;
        System.out.printf("χ²(1)临界值: %.4f%n", chi2_1.ppf(1.0 - alpha));
        System.out.printf("χ²(5)临界值: %.4f%n", chi2_5.ppf(1.0 - alpha));
        System.out.printf("χ²(10)临界值: %.4f%n", chi2_10.ppf(1.0 - alpha));
    }
}
```

### 3.3 F分布应用

```java
import com.yishape.lab.math.stats.distribution.FDistribution;
import com.yishape.lab.math.stats.Stats;
public class FDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建不同自由度的F分布
        FDistribution f1 = Stats.f(5.0, 10.0);
        FDistribution f2 = Stats.f(10.0, 5.0);
        FDistribution f3 = Stats.f(20.0, 20.0);
        
        System.out.println("=== F分布比较 ===");
        System.out.println("F分布(5,10自由度): " + f1);
        System.out.println("F分布(10,5自由度): " + f2);
        System.out.println("F分布(20,20自由度): " + f3);
        
        // 统计量比较
        System.out.println("\n统计量比较:");
        System.out.printf("F(5,10) - 均值: %.4f%n", f1.mean());
        System.out.printf("F(10,5) - 均值: %.4f%n", f2.mean());
        System.out.printf("F(20,20) - 均值: %.4f%n", f3.mean());
        
        // 临界值计算
        System.out.println("\n临界值计算（95%置信水平）:");
        double alpha = 0.05;
        System.out.printf("F(5,10)临界值: %.4f%n", f1.ppf(1.0 - alpha));
        System.out.printf("F(10,5)临界值: %.4f%n", f2.ppf(1.0 - alpha));
        System.out.printf("F(20,20)临界值: %.4f%n", f3.ppf(1.0 - alpha));
    }
}
```

### 3.4 泊松分布应用

```java
import com.yishape.lab.math.stats.distribution.PoissonDistribution;
import com.yishape.lab.math.stats.Stats;
public class PoissonDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建泊松分布（λ = 3）
        PoissonDistribution poisson = Stats.poisson(3.0);
        System.out.println("泊松分布(λ=3): " + poisson);
        
        // 基本统计量
        System.out.println("均值: " + poisson.mean());
        System.out.println("方差: " + poisson.var());
        System.out.println("标准差: " + poisson.std());
        
        // 概率质量函数
        System.out.println("\n概率质量函数:");
        for (int k = 0; k <= 10; k++) {
            System.out.printf("P(X = %d) = %.4f%n", k, poisson.pmf(k));
        }
        
        // 累积分布函数
        System.out.println("\n累积分布函数:");
        for (int k = 0; k <= 10; k++) {
            System.out.printf("P(X ≤ %d) = %.4f%n", k, poisson.cdf(k));
        }
        
        // 随机采样
        System.out.println("\n随机采样:");
        int[] samples = new int[1000];
        for (int i = 0; i < 1000; i++) {
            samples[i] = (int) poisson.sample();
        }
        
        // 计算样本统计量
        double sampleMean = 0;
        for (int sample : samples) {
            sampleMean += sample;
        }
        sampleMean /= samples.length;
        
        System.out.printf("样本均值: %.4f (理论值: %.4f)%n", sampleMean, poisson.mean());
    }
}
```

## 第四部分：高级应用 (Level 4 - 高级应用)

### 4.1 参数估计

```java
import com.yishape.lab.math.stats.testing.ParameterEstimation;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.math.stats.Stats;
public class ParameterEstimationExample {
    public static void main(String[] args) {
        // 生成样本数据
        NormalDistribution trueDist = Stats.norm(10.0, 2.0);
        double[] samples = trueDist.sample(100);
        IVector<Double> sampleVector = Linalg.vector(samples);
        
        System.out.println("=== 参数估计示例 ===");
        System.out.println("真实参数: μ=10.0, σ=2.0");
        System.out.println("样本大小: " + sampleVector.length());
        System.out.println("样本均值: " + sampleVector.meanValue());
        System.out.println("样本标准差: " + sampleVector.stdValue());
        
        // 参数估计
        ParameterEstimation estimator = new ParameterEstimation();
        
        // 均值置信区间估计（使用t分布）
        Tuple2<Double, Double> meanCI = estimator.estimateMeanIntevalWithT(sampleVector, 0.95);
        System.out.println("\n均值95%置信区间: [" + meanCI._1 + ", " + meanCI._2 + "]");
        
        // 方差置信区间估计（使用卡方分布）
        Tuple2<Double, Double> varCI = estimator.estimateVarIntevalWithChi2(sampleVector, 0.95);
        System.out.println("方差95%置信区间: [" + varCI._1 + ", " + varCI._2 + "]");
        
        // 检查真实参数是否在置信区间内
        System.out.println("\n参数检验:");
        System.out.println("真实均值在置信区间内: " + (meanCI._1 <= 10.0 && 10.0 <= meanCI._2));
        System.out.println("真实方差在置信区间内: " + (varCI._1 <= 4.0 && 4.0 <= varCI._2));
    }
}
```

### 4.2 假设检验

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.testing.HypothesisTesting;
import com.yishape.lab.math.stats.testing.TestingResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class HypothesisTestingExample {
    public static void main(String[] args) {
        // 生成样本数据
        NormalDistribution trueDist = Stats.norm(10.0, 2.0);
        double[] samples = trueDist.sample(50);
        IVector<Double> sampleVector = Linalg.vector(samples);
        
        System.out.println("=== 假设检验示例 ===");
        System.out.println("样本数据:");
        System.out.println("  样本均值: " + sampleVector.meanValue());
        System.out.println("  样本标准差: " + sampleVector.stdValue());
        
        // 假设检验
        HypothesisTesting tester = new HypothesisTesting();
        
        // 检验均值是否等于10.0
        TestingResult meanTest = tester.testMeanEqualWithT(10.0, sampleVector, 0.95);
        System.out.println("\n均值检验 (H0: μ = 10.0):");
        System.out.println("  检验结果: " + (meanTest.pass ? "不拒绝原假设" : "拒绝原假设"));
        System.out.println("  p值: " + meanTest.p);
        System.out.println("  置信区间: [" + meanTest.criticalInteval._1 + ", " + meanTest.criticalInteval._2 + "]");
        
        // 检验方差是否等于4.0
        TestingResult varTest = tester.testVarEqualWithChi2(4.0, sampleVector, 0.95);
        System.out.println("\n方差检验 (H0: σ² = 4.0):");
        System.out.println("  检验结果: " + (varTest.pass ? "不拒绝原假设" : "拒绝原假设"));
        System.out.println("  p值: " + varTest.p);
        System.out.println("  置信区间: [" + varTest.criticalInteval._1 + ", " + varTest.criticalInteval._2 + "]");
    }
}
```

### 4.3 二项分布应用

```java
import com.yishape.lab.math.stats.distribution.BinomialDistribution;
import com.yishape.lab.math.stats.Stats;
public class BinomialDistributionApplicationExample {
    public static void main(String[] args) {
        // 创建二项分布（n=100, p=0.3）
        BinomialDistribution binomial = Stats.binomial(100, 0.3);
        System.out.println("二项分布(n=100, p=0.3): " + binomial);
        
        // 基本统计量
        System.out.println("均值: " + binomial.mean());
        System.out.println("方差: " + binomial.var());
        System.out.println("标准差: " + binomial.std());
        
        // 概率质量函数
        System.out.println("\n概率质量函数:");
        for (int k = 20; k <= 40; k += 5) {
            System.out.printf("P(X = %d) = %.4f%n", k, binomial.pmf(k));
        }
        
        // 累积分布函数
        System.out.println("\n累积分布函数:");
        for (int k = 20; k <= 40; k += 5) {
            System.out.printf("P(X ≤ %d) = %.4f%n", k, binomial.cdf(k));
        }
        
        // 随机采样
        System.out.println("\n随机采样:");
        int[] samples = new int[1000];
        for (int i = 0; i < 1000; i++) {
            samples[i] = (int) binomial.sample();
        }
        
        // 计算样本统计量
        double sampleMean = 0;
        for (int sample : samples) {
            sampleMean += sample;
        }
        sampleMean /= samples.length;
        
        System.out.printf("样本均值: %.4f (理论值: %.4f)%n", sampleMean, binomial.mean());
    }
}
```

## 第五部分：专业应用 (Level 5 - 专业应用)

### 5.1 质量控制分析

```java
import com.yishape.lab.math.stats.testing.ParameterEstimation;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.testing.HypothesisTesting;
import com.yishape.lab.math.stats.testing.TestingResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.math.stats.Stats;
public class QualityControlAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== 质量控制统计分析示例 ===");
        
        // 模拟生产过程中的产品重量数据
        // 假设产品重量应该服从正态分布，均值为100g，标准差为2g
        NormalDistribution targetDist = Stats.norm(100.0, 2.0);
        
        // 生成样本数据（模拟实际测量结果）
        double[] measurements = targetDist.sample(50);
        IVector<Double> sample = Linalg.vector(measurements);
        
        System.out.println("产品重量测量数据:");
        System.out.println("  样本大小: " + sample.length());
        System.out.println("  样本均值: " + sample.meanValue());
        System.out.println("  样本标准差: " + sample.stdValue());
        System.out.println("  最小值: " + sample.minValue());
        System.out.println("  最大值: " + sample.maxValue());
        
        // 参数估计
        ParameterEstimation estimator = new ParameterEstimation();
        Tuple2<Double, Double> meanCI = estimator.estimateMeanIntevalWithT(sample, 0.95);
        Tuple2<Double, Double> varCI = estimator.estimateVarIntevalWithChi2(sample, 0.95);
        
        System.out.println("\n参数估计结果:");
        System.out.println("  均值95%置信区间: [" + meanCI._1 + ", " + meanCI._2 + "]");
        System.out.println("  方差95%置信区间: [" + varCI._1 + ", " + varCI._2 + "]");
        
        // 假设检验
        HypothesisTesting tester = new HypothesisTesting();
        
        // 检验均值是否等于目标值100g
        TestingResult meanTest = tester.testMeanEqualWithT(100.0, sample, 0.95);
        System.out.println("\n均值检验 (H0: μ = 100g):");
        System.out.println("  检验结果: " + (meanTest.pass ? "✓ 生产过程正常" : "✗ 生产过程异常"));
        System.out.println("  p值: " + meanTest.p);
        
        // 检验方差是否等于目标值4.0
        TestingResult varTest = tester.testVarEqualWithChi2(4.0, sample, 0.95);
        System.out.println("\n方差检验 (H0: σ² = 4.0):");
        System.out.println("  检验结果: " + (varTest.pass ? "✓ 过程稳定性正常" : "✗ 过程稳定性异常"));
        System.out.println("  p值: " + varTest.p);
        
        // 计算不合格品概率
        NormalDistribution estimatedDist = Stats.norm(sample.meanValue(), sample.stdValue());
        double lowerLimit = 95.0;  // 下限
        double upperLimit = 105.0; // 上限
        
        double probBelowLower = estimatedDist.cdf(lowerLimit);
        double probAboveUpper = 1.0 - estimatedDist.cdf(upperLimit);
        double defectProb = probBelowLower + probAboveUpper;
        
        System.out.println("\n质量分析:");
        System.out.println("  不合格品概率: " + (defectProb * 100) + "%");
        System.out.println("  低于下限概率: " + (probBelowLower * 100) + "%");
        System.out.println("  高于上限概率: " + (probAboveUpper * 100) + "%");
    }
}
```

### 5.2 金融风险评估

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import com.yishape.lab.math.stats.Stats;
public class FinancialRiskAssessmentExample {
    public static void main(String[] args) {
        System.out.println("=== 金融风险评估示例 ===");
        
        // 模拟股票收益率数据（假设服从正态分布）
        NormalDistribution returnDist = Stats.norm(0.001, 0.02); // 日收益率：均值0.1%，标准差2%
        double[] dailyReturns = returnDist.sample(252); // 一年的交易日数据
        IVector<Double> returns = Linalg.vector(dailyReturns);
        
        System.out.println("股票收益率统计:");
        System.out.println("  样本大小: " + returns.length());
        System.out.println("  平均日收益率: " + (returns.meanValue() * 100) + "%");
        System.out.println("  收益率标准差: " + (returns.stdValue() * 100) + "%");
        System.out.println("  最小日收益率: " + (returns.minValue() * 100) + "%");
        System.out.println("  最大日收益率: " + (returns.maxValue() * 100) + "%");
        
        // 计算VaR (Value at Risk)
        double[] sortedReturns = dailyReturns.clone();
        Arrays.sort(sortedReturns);
        
        int var95Index = (int) (sortedReturns.length * 0.05);
        int var99Index = (int) (sortedReturns.length * 0.01);
        
        double var95 = sortedReturns[var95Index];
        double var99 = sortedReturns[var99Index];
        
        System.out.println("\n风险度量:");
        System.out.println("  VaR 95%: " + (var95 * 100) + "%");
        System.out.println("  VaR 99%: " + (var99 * 100) + "%");
        
        // 使用正态分布计算理论VaR
        NormalDistribution estimatedDist = Stats.norm(returns.meanValue(), returns.stdValue());
        double theoreticalVar95 = estimatedDist.ppf(0.05);
        double theoreticalVar99 = estimatedDist.ppf(0.01);
        
        System.out.println("\n理论VaR (基于正态分布):");
        System.out.println("  VaR 95%: " + (theoreticalVar95 * 100) + "%");
        System.out.println("  VaR 99%: " + (theoreticalVar99 * 100) + "%");
        
        // 计算最大回撤
        double maxDrawdown = calculateMaxDrawdown(dailyReturns);
        System.out.println("\n最大回撤: " + (maxDrawdown * 100) + "%");
        
        // 计算夏普比率
        double riskFreeRate = 0.03 / 252; // 年化无风险利率3%，转换为日利率
        double sharpeRatio = (returns.meanValue() - riskFreeRate) / returns.stdValue();
        System.out.println("夏普比率: " + sharpeRatio);
    }
    
    private static double calculateMaxDrawdown(double[] returns) {
        double maxDrawdown = 0.0;
        double peak = 0.0;
        double cumulative = 0.0;
        
        for (double ret : returns) {
            cumulative += ret;
            if (cumulative > peak) {
                peak = cumulative;
            }
            double drawdown = peak - cumulative;
            if (drawdown > maxDrawdown) {
                maxDrawdown = drawdown;
            }
        }
        
        return maxDrawdown;
    }
}
```

### 5.3 可靠性分析

```java
import com.yishape.lab.math.stats.distribution.ExponentialDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class ReliabilityAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== 可靠性分析示例 ===");
        
        // 模拟设备故障时间数据（假设服从指数分布）
        ExponentialDistribution failureDist = Stats.exponential(0.01); // 故障率λ=0.01/小时
        double[] failureTimes = failureDist.sample(100); // 100个故障时间样本
        IVector<Double> failures = Linalg.vector(failureTimes);
        
        System.out.println("设备故障时间统计:");
        System.out.println("  样本大小: " + failures.length());
        System.out.println("  平均故障时间: " + failures.meanValue() + " 小时");
        System.out.println("  故障时间标准差: " + failures.stdValue() + " 小时");
        System.out.println("  最短故障时间: " + failures.minValue() + " 小时");
        System.out.println("  最长故障时间: " + failures.maxValue() + " 小时");
        
        // 计算可靠性指标
        double estimatedLambda = 1.0 / failures.meanValue();
        System.out.println("\n可靠性指标:");
        System.out.println("  估计故障率: " + estimatedLambda + " /小时");
        System.out.println("  平均故障间隔时间(MTBF): " + failures.meanValue() + " 小时");
        
        // 计算不同时间点的可靠性
        double[] timePoints = {10, 50, 100, 200, 500};
        System.out.println("\n可靠性函数 R(t) = e^(-λt):");
        for (double t : timePoints) {
            double reliability = (double) Math.exp(-estimatedLambda * t);
            System.out.println("  R(" + t + ") = " + reliability);
        }
        
        // 计算故障概率密度
        System.out.println("\n故障概率密度 f(t) = λe^(-λt):");
        for (double t : timePoints) {
            double density = estimatedLambda * (double) Math.exp(-estimatedLambda * t);
            System.out.println("  f(" + t + ") = " + density);
        }
        
        // 计算累积故障概率
        System.out.println("\n累积故障概率 F(t) = 1 - e^(-λt):");
        for (double t : timePoints) {
            double cumulativeProb = 1.0 - (double) Math.exp(-estimatedLambda * t);
            System.out.println("  F(" + t + ") = " + cumulativeProb);
        }
        
        // 计算中位故障时间
        double medianTime = (double) (Math.log(2) / estimatedLambda);
        System.out.println("\n中位故障时间: " + medianTime + " 小时");
    }
}
```

### 5.4 实验设计分析

```java
import com.yishape.lab.math.stats.distribution.BinomialDistribution;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.Stats;
public class ExperimentalDesignAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== 实验设计分析示例 ===");
        
        // 模拟A/B测试数据
        // 对照组：转化率5%
        BinomialDistribution controlDist = Stats.binomial(1000, 0.05);
        int controlConversions = (int) controlDist.sample();
        
        // 实验组：转化率6%
        BinomialDistribution treatmentDist = Stats.binomial(1000, 0.06);
        int treatmentConversions = (int) treatmentDist.sample();
        
        System.out.println("A/B测试结果:");
        System.out.println("  对照组转化数: " + controlConversions + "/1000");
        System.out.println("  实验组转化数: " + treatmentConversions + "/1000");
        System.out.println("  对照组转化率: " + (controlConversions / 1000.0 * 100) + "%");
        System.out.println("  实验组转化率: " + (treatmentConversions / 1000.0 * 100) + "%");
        
        // 计算转化率差异
        double controlRate = controlConversions / 1000.0;
        double treatmentRate = treatmentConversions / 1000.0;
        double rateDifference = treatmentRate - controlRate;
        
        System.out.println("\n转化率差异: " + (rateDifference * 100) + "%");
        
        // 计算置信区间
        double controlStdError = (double) Math.sqrt(controlRate * (1 - controlRate) / 1000);
        double treatmentStdError = (double) Math.sqrt(treatmentRate * (1 - treatmentRate) / 1000);
        double diffStdError = (double) Math.sqrt(controlStdError * controlStdError + treatmentStdError * treatmentStdError);
        
        // 使用正态分布近似
        NormalDistribution diffDist = Stats.norm(rateDifference, diffStdError);
        double lowerBound = diffDist.ppf(0.025);
        double upperBound = diffDist.ppf(0.975);
        
        System.out.println("\n转化率差异95%置信区间:");
        System.out.println("  [" + (lowerBound * 100) + "%, " + (upperBound * 100) + "%]");

        // 检验 H0: 转化率差异 = 0
        // z 统计量 = 观测差异 / 差异的标准误；|z| > 1.96 时在 95% 置信水平拒绝 H0
        //（等价于 95% 置信区间不含 0）。
        double zStat = rateDifference / diffStdError;
        System.out.println("\n假设检验 (H0: 转化率差异 = 0):");
        System.out.println("  z 统计量（标准化效应）: " + zStat);
        System.out.println("  决策: " + (Math.abs(zStat) > 1.96 ? "拒绝原假设" : "不拒绝原假设"));
    }
}
```

### 5.5 方差分析应用

```java
import com.yishape.lab.math.stats.anova.RepeatedMeasuresANOVAResult;
import com.yishape.lab.math.stats.anova.TwoWayANOVAResult;
import com.yishape.lab.math.stats.anova.ANOVAResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class ANOVAApplicationExample {
    public static void main(String[] args) {
        System.out.println("=== 方差分析应用示例 ===");
        
        // 单因素方差分析示例
        demonstrateOneWayANOVA();
        
        // 两因素方差分析示例
        demonstrateTwoWayANOVA();
        
        // 重复测量方差分析示例
        demonstrateRepeatedMeasuresANOVA();
        
        // 假设检验示例
        demonstrateAssumptionTests();
    }
    
    public static void demonstrateOneWayANOVA() {
        System.out.println("\n--- 单因素方差分析示例");
        
        // 创建三个组的数据
        // 假设研究不同教学方法对学生成绩的影响
        IVector<Double> traditionalMethod = Linalg.vector(new double[]{75, 78, 82, 85, 88, 90, 92, 95});
        IVector<Double> onlineMethod = Linalg.vector(new double[]{70, 73, 76, 79, 82, 85, 87, 90});
        IVector<Double> hybridMethod = Linalg.vector(new double[]{80, 83, 86, 89, 92, 95, 97, 100});
        
        System.out.println("教学方法数据:");
        System.out.println("  传统方法: " + traditionalMethod.meanValue() + " ± " + traditionalMethod.stdValue());
        System.out.println("  在线方法: " + onlineMethod.meanValue() + " ± " + onlineMethod.stdValue());
        System.out.println("  混合方法: " + hybridMethod.meanValue() + " ± " + hybridMethod.stdValue());
        
        // 执行单因素方差分析
        ANOVAResult result = Stats.anova.performOneWayANOVA(traditionalMethod, onlineMethod, hybridMethod);
        
        // 注意: ANOVAResult 字段（fStatistic, p, ssBetween, ssWithin, ssTotal）
        // 为包级私有，无公开 getter。详见 Statistics-Operations.md。
        System.out.println("单因素方差分析完成（结果字段为包级私有）");
        
        // 执行Tukey HSD多重比较
        Stats.anova.performTukeyHSD(traditionalMethod, onlineMethod, hybridMethod);
    }
    
    public static void demonstrateTwoWayANOVA() {
        System.out.println("\n--- 两因素方差分析示例");
        
        // 创建两因素数据 [教学方法][学习风格]
        // 因素A: 教学方法 (传统 vs 在线)
        // 因素B: 学习风格 (视觉型 vs 听觉型)
        double[][][] data = {
            // 传统方法
            {{85, 87, 89, 91}, {78, 80, 82, 84}},  // 视觉型, 听觉型
            // 在线方法
            {{88, 90, 92, 94}, {81, 83, 85, 87}}   // 视觉型, 听觉型
        };
        
        System.out.println("两因素实验设计:");
        System.out.println("  因素A: 教学方法 (传统 vs 在线)");
        System.out.println("  因素B: 学习风格 (视觉型 vs 听觉型)");
        
        // 执行两因素方差分析
        TwoWayANOVAResult result = Stats.anova.performTwoWayANOVA(data);
        
        // 注意: TwoWayANOVAResult 字段为包级私有，无公开 getter。
        System.out.println("两因素方差分析完成（结果字段为包级私有）");
    }
    
    public static void demonstrateRepeatedMeasuresANOVA() {
        System.out.println("\n--- 重复测量方差分析示例");
        
        // 创建重复测量数据 [被试][时间点]
        // 研究训练前后和训练后的技能水平变化
        double[][] data = {
            {60, 65, 70, 75},  // 被试1: 训练前, 训练中, 训练后, 随访
            {55, 62, 68, 72},  // 被试2
            {58, 64, 69, 74},  // 被试3
            {62, 67, 72, 77},  // 被试4
            {57, 63, 68, 73}   // 被试5
        };
        
        System.out.println("重复测量实验设计:");
        System.out.println("  被试数: " + data.length);
        System.out.println("  测量时间点: " + data[0].length);
        System.out.println("  时间点: 训练前, 训练中, 训练后, 随访");
        
        // 执行重复测量方差分析
        RepeatedMeasuresANOVAResult result = Stats.anova.performRepeatedMeasuresANOVA(data);
        
        // 注意: RepeatedMeasuresANOVAResult 字段为包级私有，无公开 getter。
        System.out.println("重复测量方差分析完成（结果字段为包级私有）");
    }
    
    public static void demonstrateAssumptionTests() {
        System.out.println("\n--- 假设检验示例");
        
        // 创建示例数据
        IVector<Double> sample1 = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7});
        IVector<Double> sample2 = Linalg.vector(new double[]{2.1, 3.2, 2.8, 4.1, 3.5});
        IVector<Double> sample3 = Linalg.vector(new double[]{3.2, 4.1, 3.8, 5.2, 4.6});
        
        System.out.println("假设检验:");
        
        // 正态性检验
        System.out.println("\n1. 正态性检验");
        boolean isNormal1 = Stats.anova.testNormality(sample1);
        boolean isNormal2 = Stats.anova.testNormality(sample2);
        boolean isNormal3 = Stats.anova.testNormality(sample3);
        
        System.out.println("  样本1正态性: " + (isNormal1 ? "通过" : "未通过"));
        System.out.println("  样本2正态性: " + (isNormal2 ? "通过" : "未通过"));
        System.out.println("  样本3正态性: " + (isNormal3 ? "通过" : "未通过"));
        
        // 方差齐性检验
        System.out.println("\n2. 方差齐性检验");
        boolean isHomogeneous = Stats.anova.testHomogeneityOfVariance(sample1, sample2, sample3);
        System.out.println("  方差齐性: " + (isHomogeneous ? "通过" : "未通过"));
        
        // 给出建议
        System.out.println("\n3. 分析建议");
        if (isNormal1 && isNormal2 && isNormal3 && isHomogeneous) {
            System.out.println("  所有假设均满足，可以使用参数检验方法");
        } else {
            System.out.println("  部分假设未满足，建议使用非参数检验方法");
        }
    }
}
```

### 5.6 蒙特卡洛模拟

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import java.util.Arrays;
import com.yishape.lab.math.stats.Stats;
public class MonteCarloSimulationExample {
    public static void main(String[] args) {
        System.out.println("=== 蒙特卡洛模拟示例 ===");
        
        // 期权定价模拟
        simulateOptionPricing();
        
        // 风险评估模拟
        simulateRiskAssessment();
        
        // 质量控制模拟
        simulateQualityControl();
    }
    
    public static void simulateOptionPricing() {
        System.out.println("\n--- 期权定价蒙特卡洛模拟");
        
        // 参数设置
        double S0 = 100.0;      // 当前股价
        double K = 105.0;       // 执行价格
        double r = 0.05;        // 无风险利率
        double sigma = 0.2;     // 波动率
        double T = 1.0;         // 到期时间
        int nSimulations = 100000;
        
        // 创建正态分布
        NormalDistribution normal = Stats.norm();
        
        double[] payoffs = new double[nSimulations];
        
        // 蒙特卡洛模拟
        for (int i = 0; i < nSimulations; i++) {
            double z = normal.sample();
            double ST = S0 * (double) Math.exp((r - 0.5 * sigma * sigma) * T + sigma * (double) Math.sqrt(T) * z);
            payoffs[i] = Math.max(ST - K, 0.0); // 看涨期权
        }
        
        // 计算期权价格
        double optionPrice = calculateMean(payoffs) * (double) Math.exp(-r * T);
        
        System.out.printf("模拟次数: %d%n", nSimulations);
        System.out.printf("期权价格: %.4f%n", optionPrice);
        System.out.printf("标准差: %.4f%n", calculateStd(payoffs));
    }
    
    public static void simulateRiskAssessment() {
        System.out.println("\n--- 风险评估蒙特卡洛模拟");
        
        // 投资组合参数（年化）
        double[] weights = {0.4, 0.3, 0.3};       // 权重
        double[] annualMeans = {0.08, 0.12, 0.06}; // 年化预期收益率
        double[] annualStds = {0.15, 0.25, 0.10};  // 年化标准差
        int nSimulations = 50000;
        int timeHorizon = 252; // 交易日

        // 日度参数：均值按 1/252 缩放，波动率按 1/sqrt(252) 缩放
        NormalDistribution[] distributions = new NormalDistribution[3];
        for (int i = 0; i < 3; i++) {
            double dailyMean = annualMeans[i] / timeHorizon;
            double dailyStd = annualStds[i] / Math.sqrt(timeHorizon);
            distributions[i] = Stats.norm(dailyMean, dailyStd);
        }

        double[] portfolioDailyReturns = new double[nSimulations];

        // 蒙特卡洛模拟：每次抽样生成一个日度组合收益
        for (int sim = 0; sim < nSimulations; sim++) {
            double dailyReturn = 0.0;
            for (int i = 0; i < 3; i++) {
                dailyReturn += weights[i] * distributions[i].sample();
            }
            portfolioDailyReturns[sim] = dailyReturn;
        }

        // 基于日度组合收益计算风险指标
        double meanReturn = calculateMean(portfolioDailyReturns);
        double stdReturn = calculateStd(portfolioDailyReturns);
        double var95 = calculatePercentile(portfolioDailyReturns, 0.05);
        double var99 = calculatePercentile(portfolioDailyReturns, 0.01);

        System.out.printf("日预期收益率: %.4f%n", meanReturn);
        System.out.printf("日收益率标准差: %.4f%n", stdReturn);
        System.out.printf("95%% 日 VaR: %.4f%n", var95);
        System.out.printf("99%% 日 VaR: %.4f%n", var99);
    }
    
    public static void simulateQualityControl() {
        System.out.println("\n--- 质量控制蒙特卡洛模拟");
        
        // 质量控制参数
        double targetMean = 100.0;     // 目标均值
        double targetStd = 5.0;        // 目标标准差
        double specLower = 90.0;       // 规格下限
        double specUpper = 110.0;      // 规格上限
        int nSimulations = 100000;
        int sampleSize = 30;
        
        // 创建正态分布
        NormalDistribution normal = Stats.norm(targetMean, targetStd);
        
        int defectCount = 0;
        
        // 蒙特卡洛模拟
        for (int sim = 0; sim < nSimulations; sim++) {
            double[] sample = normal.sample(sampleSize);
            
            // 检查是否有不合格品
            boolean hasDefect = false;
            for (double value : sample) {
                if (value < specLower || value > specUpper) {
                    hasDefect = true;
                    break;
                }
            }
            
            if (hasDefect) {
                defectCount++;
            }
        }
        
        double defectRate = (double) defectCount / nSimulations;
        System.out.printf("模拟次数: %d%n", nSimulations);
        System.out.printf("样本大小: %d%n", sampleSize);
        System.out.printf("不合格品率: %.4f%%%n", defectRate * 100);
    }
    
    // 辅助方法
    private static double calculateMean(double[] data) {
        double sum = 0;
        for (double value : data) {
            sum += value;
        }
        return sum / data.length;
    }
    
    private static double calculateStd(double[] data) {
        double mean = calculateMean(data);
        double sumSquaredDiff = 0;
        for (double value : data) {
            double diff = value - mean;
            sumSquaredDiff += diff * diff;
        }
        return (double) Math.sqrt(sumSquaredDiff / data.length);
    }
    
    private static double calculatePercentile(double[] data, double percentile) {
        double[] sorted = data.clone();
        Arrays.sort(sorted);
        int index = (int) (sorted.length * percentile);
        return sorted[index];
    }
}
```

## 第六部分：高级统计建模 (Level 6 - 高级统计建模)

### 6.1 多元分布应用

```java
import com.yishape.lab.math.stats.distribution.multiv.MultivariateUniformDistribution;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateNormalDistribution;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateDistributions;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateTDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.List;
public class MultivariateDistributionExample {
    public static void main(String[] args) {
        System.out.println("=== 多元分布应用示例 ===");
        
        // 多元正态分布示例
        demonstrateMultivariateNormal();
        
        // 多元t分布示例
        demonstrateMultivariateT();
        
        // 多元均匀分布示例
        demonstrateMultivariateUniform();
    }
    
    public static void demonstrateMultivariateNormal() {
        System.out.println("\n--- 多元正态分布示例");
        
        // 创建3维多元正态分布
        double[] mean = {1.0, 2.0, 3.0};
        double[][] covariance = {
            {1.0, 0.5, 0.2},
            {0.5, 1.0, 0.3},
            {0.2, 0.3, 1.0}
        };
        
        MultivariateNormalDistribution mvn = MultivariateDistributions.normal(mean, covariance);
        
        System.out.println("多元正态分布参数:");
        System.out.println("  均值向量: " + Arrays.toString(mean));
        System.out.println("  协方差矩阵:");
        for (double[] row : covariance) {
            System.out.println("    " + Arrays.toString(row));
        }
        
        // 计算概率密度函数
        double[] x = {1.5, 2.5, 3.5};
        double pdfValue = mvn.pdf(Linalg.vector(x));
        System.out.println("PDF值: " + pdfValue);
        
        // 生成随机样本
        List<IVector<Double>> samples = mvn.sample(1000);
        System.out.println("生成了 " + samples.size() + " 个随机样本");
        
        // 计算样本统计量
        IVector<Double> sample1 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(0)).toArray());
        IVector<Double> sample2 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(1)).toArray());
        IVector<Double> sample3 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(2)).toArray());
        
        System.out.println("样本统计量:");
        System.out.println("  第1维均值: " + sample1.meanValue() + " (理论值: " + mean[0] + ")");
        System.out.println("  第2维均值: " + sample2.meanValue() + " (理论值: " + mean[1] + ")");
        System.out.println("  第3维均值: " + sample3.meanValue() + " (理论值: " + mean[2] + ")");
    }
    
    public static void demonstrateMultivariateT() {
        System.out.println("\n--- 多元t分布示例");
        
        // 创建2维多元t分布
        IVector<Double> mean = Linalg.vector(new double[]{0.0, 0.0});
        IMatrix<Double> scale = Linalg.eye(2);
        double degreesOfFreedom = 5.0;
        
        MultivariateTDistribution mvt = MultivariateDistributions.t(mean, scale, degreesOfFreedom);
        
        System.out.println("多元t分布参数:");
        System.out.println("  自由度: " + degreesOfFreedom);
        
        // 计算概率密度函数
        double[] x = {1.0, 2.0};
        double pdfValue = mvt.pdf(Linalg.vector(x));
        System.out.println("PDF值: " + pdfValue);
        
        // 生成随机样本
        List<IVector<Double>> samples = mvt.sample(1000);
        System.out.println("生成了 " + samples.size() + " 个随机样本");
    }
    
    public static void demonstrateMultivariateUniform() {
        System.out.println("\n--- 多元均匀分布示例");
        
        // 创建2维多元均匀分布
        double[] low = {0.0, 0.0};
        double[] high = {1.0, 2.0};
        
        MultivariateUniformDistribution mvu = MultivariateDistributions.uniform(Linalg.vector(low), Linalg.vector(high));
        
        System.out.println("多元均匀分布参数:");
        System.out.println("  下界: " + Arrays.toString(low));
        System.out.println("  上界: " + Arrays.toString(high));
        
        // 计算概率密度函数
        double[] x = {0.5, 1.0};
        double pdfValue = mvu.pdf(Linalg.vector(x));
        System.out.println("PDF值: " + pdfValue);
        
        // 生成随机样本
        List<IVector<Double>> samples = mvu.sample(1000);
        System.out.println("生成了 " + samples.size() + " 个随机样本");
    }
}
```

### 6.2 高斯混合模型应用

```java
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class GaussianMixtureModelExample {
    public static void main(String[] args) {
        System.out.println("=== 高斯混合模型应用示例 ===");
        
        // 创建和训练GMM
        demonstrateGMMTraining();
        
        // 聚类分析
        demonstrateClustering();
        
        // 密度估计
        demonstrateDensityEstimation();
    }
    
    public static void demonstrateGMMTraining() {
        System.out.println("\n--- GMM训练示例");
        
        // 创建模拟数据
        double[][] data = generateSimulatedData();
        
        System.out.println("训练数据: " + data.length + " 个样本, " + data[0].length + " 维");
        
        // 创建GMM模型
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2); // 3个分量，2维数据
        
        // 使用EM算法训练模型
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        EMAlgorithm.EMResult result = em.fit(dataList, gmm);
        
        System.out.println("训练结果:");
        System.out.println("  收敛: " + result.converged);
        System.out.println("  迭代次数: " + result.iterations);
        System.out.println("  最终对数似然: " + result.logLikelihood);
        
        // 显示模型参数
        System.out.println("模型参数:");
        for (int i = 0; i < gmm.getNumComponents(); i++) {
            System.out.println("  分量 " + i + " 权重: " + gmm.getWeights().get(i));
        }
    }
    
    public static void demonstrateClustering() {
        System.out.println("\n--- 聚类分析示例");

        // 生成模拟数据并在预测前训练 GMM
        double[][] data = generateSimulatedData();
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        em.fit(dataList, gmm);

        // 准备测试数据
        double[][] testData = {
            {1.2, 2.3}, {1.5, 2.6}, {1.8, 2.9},
            {5.1, 6.2}, {5.4, 6.5}, {5.7, 6.8},
            {9.0, 10.1}, {9.3, 10.4}, {9.6, 10.7}
        };
        
        // 对新数据进行聚类
        int[] clusterAssignments = new int[testData.length];
        for (int i = 0; i < testData.length; i++) {
            clusterAssignments[i] = gmm.predictComponent(Linalg.vector(testData[i]));
        }

        System.out.println("聚类结果:");
        for (int i = 0; i < testData.length; i++) {
            System.out.println("  数据点 " + i + ": " + Arrays.toString(testData[i]) + " -> 聚类 " + clusterAssignments[i]);
        }
        
        // 计算后验概率
        System.out.println("后验概率:");
        for (int i = 0; i < testData.length; i++) {
            IVector<Double> posteriors = gmm.computePosteriors(Linalg.vector(testData[i]));
            System.out.println("  数据点 " + i + ": " + posteriors);
        }
    }
    
    public static void demonstrateDensityEstimation() {
        System.out.println("\n--- 密度估计示例");

        // 生成模拟数据并在评估密度前训练 GMM
        double[][] data = generateSimulatedData();
        GaussianMixtureModel gmm = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        em.fit(dataList, gmm);

        // 准备测试数据
        double[][] testData = {
            {1.0, 2.0}, {1.5, 2.5}, {2.0, 3.0},
            {5.0, 6.0}, {5.5, 6.5}, {6.0, 7.0}
        };
        
        // 计算概率密度
        double[] densities = new double[testData.length];
        for (int i = 0; i < testData.length; i++) {
            densities[i] = gmm.pdf(Linalg.vector(testData[i]));
            System.out.println("  数据点 " + i + ": " + Arrays.toString(testData[i]) + " -> 密度 " + densities[i]);
        }
    }
    
    private static double[][] generateSimulatedData() {
        // 生成模拟的聚类数据
        double[][] data = new double[300][2];
        Random random = new Random(42);
        
        // 第一个聚类
        for (int i = 0; i < 100; i++) {
            data[i][0] = 1.0 + random.nextGaussian() * 0.5;
            data[i][1] = 2.0 + random.nextGaussian() * 0.5;
        }
        
        // 第二个聚类
        for (int i = 100; i < 200; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 0.5;
            data[i][1] = 6.0 + random.nextGaussian() * 0.5;
        }
        
        // 第三个聚类
        for (int i = 200; i < 300; i++) {
            data[i][0] = 9.0 + random.nextGaussian() * 0.5;
            data[i][1] = 10.0 + random.nextGaussian() * 0.5;
        }
        
        return data;
    }
}
```

### 6.3 EM算法高级应用

```java
import com.yishape.lab.math.stats.distribution.multiv.MultivariateNormalDistribution;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import java.util.ArrayList;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class EMAlgorithmAdvancedExample {
    public static void main(String[] args) {
        System.out.println("=== EM算法高级应用示例 ===");
        
        // 参数估计示例
        demonstrateParameterEstimation();
        
        // 模型选择示例
        demonstrateModelSelection();
        
        // 收敛性分析示例
        demonstrateConvergenceAnalysis();
    }
    
    public static void demonstrateParameterEstimation() {
        System.out.println("\n--- 参数估计示例");
        
        // 创建已知参数的GMM
        List<MultivariateNormalDistribution> trueComponents = new ArrayList<>();
        List<Double> trueWeights = new ArrayList<>();
        
        // 第一个分量
        IVector<Double> mean1 = Linalg.vector(new double[]{1.0, 2.0});
        IMatrix<Double> cov1 = Linalg.eye(2);
        trueComponents.add(new MultivariateNormalDistribution(mean1, cov1));
        trueWeights.add(0.4);
        
        // 第二个分量
        IVector<Double> mean2 = Linalg.vector(new double[]{5.0, 6.0});
        IMatrix<Double> cov2 = Linalg.eye(2);
        trueComponents.add(new MultivariateNormalDistribution(mean2, cov2));
        trueWeights.add(0.6);
        
        GaussianMixtureModel trueGMM = new GaussianMixtureModel(trueComponents, trueWeights);
        
        // 生成训练数据
        List<IVector<Double>> dataList = trueGMM.sample(1000);
        
        System.out.println("真实模型参数:");
        for (int i = 0; i < trueGMM.getNumComponents(); i++) {
            System.out.println("  分量 " + i + " 权重: " + trueWeights.get(i));
        }
        
        // 使用EM算法估计参数
        GaussianMixtureModel estimatedGMM = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        estimatedGMM.initializeWithKMeansPlusPlus(dataList);
        EMAlgorithm.EMResult result = em.fit(dataList, estimatedGMM);
        
        System.out.println("估计结果:");
        System.out.println("  收敛: " + result.converged);
        System.out.println("  迭代次数: " + result.iterations);
        
        System.out.println("估计的模型参数:");
        for (int i = 0; i < estimatedGMM.getNumComponents(); i++) {
            System.out.println("  分量 " + i + " 权重: " + estimatedGMM.getWeights().get(i));
        }
    }
    
    public static void demonstrateModelSelection() {
        System.out.println("\n--- 模型选择示例");
        
        // 生成测试数据
        double[][] data = generateTestData();
        
        // 测试不同数量的分量
        int[] componentCounts = {1, 2, 3, 4, 5};
        double[] logLikelihoods = new double[componentCounts.length];
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();

        for (int i = 0; i < componentCounts.length; i++) {
            GaussianMixtureModel gmm = new GaussianMixtureModel(componentCounts[i], 2);
            EMAlgorithm em = new EMAlgorithm();
            gmm.initializeWithKMeansPlusPlus(dataList);
            EMAlgorithm.EMResult result = em.fit(dataList, gmm);
            logLikelihoods[i] = result.logLikelihood;
            
            System.out.println("分量数: " + componentCounts[i] + ", 对数似然: " + logLikelihoods[i]);
        }
        
        // 使用AIC进行模型选择
        double[] aicScores = new double[componentCounts.length];
        for (int i = 0; i < componentCounts.length; i++) {
            int k = componentCounts[i] * 6 - 1; // 参数数量
            aicScores[i] = 2 * k - 2 * logLikelihoods[i];
        }
        
        int bestModel = 0;
        for (int i = 1; i < aicScores.length; i++) {
            if (aicScores[i] < aicScores[bestModel]) {
                bestModel = i;
            }
        }
        
        System.out.println("最佳模型: " + componentCounts[bestModel] + " 个分量 (AIC = " + aicScores[bestModel] + ")");
    }
    
    public static void demonstrateConvergenceAnalysis() {
        System.out.println("\n--- 收敛性分析示例");
        
        // 创建测试数据
        double[][] data = generateTestData();
        
        // 使用不同的收敛阈值
        double[] tolerances = {1e-3, 1e-4, 1e-5, 1e-6};
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();

        for (double tolerance : tolerances) {
            GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
            EMAlgorithm em = new EMAlgorithm(1000, tolerance, false, false, 4);
            gmm.initializeWithKMeansPlusPlus(dataList);
            EMAlgorithm.EMResult result = em.fit(dataList, gmm);
            
            System.out.println("收敛阈值: " + tolerance + ", 迭代次数: " + result.iterations + ", 收敛: " + result.converged);
        }
    }
    
    private static double[][] generateTestData() {
        // 生成测试数据
        double[][] data = new double[200][2];
        Random random = new Random(42);
        
        // 两个聚类
        for (int i = 0; i < 100; i++) {
            data[i][0] = 1.0 + random.nextGaussian() * 0.5;
            data[i][1] = 2.0 + random.nextGaussian() * 0.5;
        }
        
        for (int i = 100; i < 200; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 0.5;
            data[i][1] = 6.0 + random.nextGaussian() * 0.5;
        }
        
        return data;
    }
}
```

### 6.4 实际应用案例

```java
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import java.util.ArrayList;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class RealWorldApplicationExample {
    public static void main(String[] args) {
        System.out.println("=== 实际应用案例 ===");
        
        // 客户细分案例
        demonstrateCustomerSegmentation();
        
        // 异常检测案例
        demonstrateAnomalyDetection();
        
        // 图像分割案例
        demonstrateImageSegmentation();
    }
    
    public static void demonstrateCustomerSegmentation() {
        System.out.println("\n--- 客户细分案例");
        
        // 模拟客户数据 (年龄, 收入, 消费金额)
        double[][] customerData = generateCustomerData();
        
        System.out.println("客户数据: " + customerData.length + " 个客户, " + customerData[0].length + " 个特征");
        
        // 使用GMM进行客户细分
        GaussianMixtureModel gmm = new GaussianMixtureModel(4, 3); // 4个客户群体，3个特征
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> customerList = Arrays.stream(customerData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(customerList);
        EMAlgorithm.EMResult result = em.fit(customerList, gmm);

        // 预测客户群体
        int[] segments = new int[customerData.length];
        for (int i = 0; i < customerData.length; i++) {
            segments[i] = gmm.predictComponent(Linalg.vector(customerData[i]));
        }
        
        // 分析各群体的特征
        System.out.println("客户群体分析:");
        for (int segment = 0; segment < 4; segment++) {
            List<double[]> segmentData = new ArrayList<>();
            for (int i = 0; i < customerData.length; i++) {
                if (segments[i] == segment) {
                    segmentData.add(customerData[i]);
                }
            }
            
            if (!segmentData.isEmpty()) {
                double avgAge = segmentData.stream().mapToDouble(d -> d[0]).average().orElse(0);
                double avgIncome = segmentData.stream().mapToDouble(d -> d[1]).average().orElse(0);
                double avgSpending = segmentData.stream().mapToDouble(d -> d[2]).average().orElse(0);
                
                System.out.println("  群体 " + segment + ": " + segmentData.size() + " 个客户");
                System.out.println("    平均年龄: " + avgAge);
                System.out.println("    平均收入: " + avgIncome);
                System.out.println("    平均消费: " + avgSpending);
            }
        }
    }
    
    public static void demonstrateAnomalyDetection() {
        System.out.println("\n--- 异常检测案例");
        
        // 生成正常数据和异常数据
        double[][] normalData = generateNormalData();
        double[][] anomalousData = generateAnomalousData();
        
        // 使用GMM建模正常数据
        GaussianMixtureModel gmm = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> normalList = Arrays.stream(normalData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(normalList);
        em.fit(normalList, gmm);

        // 计算密度阈值
        double[] normalDensities = new double[normalData.length];
        for (int i = 0; i < normalData.length; i++) {
            normalDensities[i] = gmm.pdf(Linalg.vector(normalData[i]));
        }
        double[] sortedDensities = Arrays.stream(normalDensities).sorted().toArray();
        double threshold = sortedDensities[Math.max(0, (int) Math.floor(sortedDensities.length * 0.05))]; // 正常数据密度的 5% 分位数
        
        System.out.println("密度阈值: " + threshold);
        
        // 检测异常
        double[] anomalousDensities = new double[anomalousData.length];
        for (int i = 0; i < anomalousData.length; i++) {
            anomalousDensities[i] = gmm.pdf(Linalg.vector(anomalousData[i]));
        }
        int anomalyCount = 0;
        
        for (int i = 0; i < anomalousData.length; i++) {
            if (anomalousDensities[i] < threshold) {
                anomalyCount++;
                System.out.println("检测到异常: " + Arrays.toString(anomalousData[i]) + " (密度: " + anomalousDensities[i] + ")");
            }
        }
        
        System.out.println("异常检测结果: " + anomalyCount + "/" + anomalousData.length + " 个异常");
    }
    
    public static void demonstrateImageSegmentation() {
        System.out.println("\n--- 图像分割案例");
        
        // 模拟图像像素数据 (RGB值)
        double[][] pixelData = generatePixelData();
        
        System.out.println("图像数据: " + pixelData.length + " 个像素, " + pixelData[0].length + " 个颜色通道");
        
        // 使用GMM进行图像分割
        GaussianMixtureModel gmm = new GaussianMixtureModel(5, 3); // 5个颜色区域，3个RGB通道
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> pixelList = Arrays.stream(pixelData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(pixelList);
        em.fit(pixelList, gmm);

        // 预测像素区域
        int[] regions = new int[pixelData.length];
        for (int i = 0; i < pixelData.length; i++) {
            regions[i] = gmm.predictComponent(Linalg.vector(pixelData[i]));
        }
        
        // 分析各区域的颜色特征
        System.out.println("图像区域分析:");
        for (int region = 0; region < 5; region++) {
            List<double[]> regionData = new ArrayList<>();
            for (int i = 0; i < pixelData.length; i++) {
                if (regions[i] == region) {
                    regionData.add(pixelData[i]);
                }
            }
            
            if (!regionData.isEmpty()) {
                double avgR = regionData.stream().mapToDouble(d -> d[0]).average().orElse(0);
                double avgG = regionData.stream().mapToDouble(d -> d[1]).average().orElse(0);
                double avgB = regionData.stream().mapToDouble(d -> d[2]).average().orElse(0);
                
                System.out.println("  区域 " + region + ": " + regionData.size() + " 个像素");
                System.out.println("    平均RGB: (" + avgR + ", " + avgG + ", " + avgB + ")");
            }
        }
    }
    
    private static double[][] generateCustomerData() {
        double[][] data = new double[1000][3];
        Random random = new Random(42);
        
        // 生成4个不同的客户群体
        for (int i = 0; i < 250; i++) {
            data[i][0] = 25 + random.nextGaussian() * 5; // 年龄
            data[i][1] = 30000 + random.nextGaussian() * 5000; // 收入
            data[i][2] = 500 + random.nextGaussian() * 100; // 消费
        }
        
        for (int i = 250; i < 500; i++) {
            data[i][0] = 35 + random.nextGaussian() * 5;
            data[i][1] = 60000 + random.nextGaussian() * 10000;
            data[i][2] = 1500 + random.nextGaussian() * 300;
        }
        
        for (int i = 500; i < 750; i++) {
            data[i][0] = 45 + random.nextGaussian() * 5;
            data[i][1] = 80000 + random.nextGaussian() * 15000;
            data[i][2] = 3000 + random.nextGaussian() * 500;
        }
        
        for (int i = 750; i < 1000; i++) {
            data[i][0] = 55 + random.nextGaussian() * 5;
            data[i][1] = 100000 + random.nextGaussian() * 20000;
            data[i][2] = 5000 + random.nextGaussian() * 1000;
        }
        
        return data;
    }
    
    private static double[][] generateNormalData() {
        double[][] data = new double[500][2];
        Random random = new Random(42);
        
        for (int i = 0; i < 500; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 1.0;
            data[i][1] = 5.0 + random.nextGaussian() * 1.0;
        }
        
        return data;
    }
    
    private static double[][] generateAnomalousData() {
        double[][] data = new double[50][2];
        Random random = new Random(123);
        
        for (int i = 0; i < 50; i++) {
            data[i][0] = 10.0 + random.nextGaussian() * 2.0; // 远离正常数据
            data[i][1] = 10.0 + random.nextGaussian() * 2.0;
        }
        
        return data;
    }
    
    private static double[][] generatePixelData() {
        double[][] data = new double[10000][3];
        Random random = new Random(42);
        
        // 生成5个不同的颜色区域
        for (int i = 0; i < 2000; i++) {
            data[i][0] = 100 + random.nextGaussian() * 20; // 红色区域
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 2000; i < 4000; i++) {
            data[i][0] = 50 + random.nextGaussian() * 10; // 绿色区域
            data[i][1] = 150 + random.nextGaussian() * 20;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 4000; i < 6000; i++) {
            data[i][0] = 50 + random.nextGaussian() * 10; // 蓝色区域
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 150 + random.nextGaussian() * 20;
        }
        
        for (int i = 6000; i < 8000; i++) {
            data[i][0] = 200 + random.nextGaussian() * 30; // 黄色区域
            data[i][1] = 200 + random.nextGaussian() * 30;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 8000; i < 10000; i++) {
            data[i][0] = 100 + random.nextGaussian() * 20; // 紫色区域
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 150 + random.nextGaussian() * 20;
        }
        
        return data;
    }
}
```

## 学习路径建议

### 初学者路径

1. 从第一部分开始，掌握基本统计量计算
2. 理解正态分布和均匀分布的基本概念
3. 学习简单的随机采样和概率计算

### 中级用户路径

1. 掌握t分布、卡方分布、F分布等统计分布
2. 学习参数估计和假设检验方法
3. 理解不同分布的应用场景

### 高级用户路径

1. 掌握复杂的统计分析方法
2. 学习实际业务场景的应用
3. 理解统计推断的原理和实践

### 专业用户路径

1. 掌握蒙特卡洛模拟等高级方法
2. 能够设计复杂的统计分析方案
3. 能够处理实际业务中的复杂统计问题

## 总结

本文档按照从简单到复杂的顺序，系统性地介绍了统计操作包的各种功能。通过循序渐进的学习，您可以：

- **掌握基础**：从基本统计量开始，逐步建立统计基础
- **应用实践**：通过实际案例学习不同统计方法的使用场景
- **进阶提升**：掌握高级统计方法和专业应用
- **灵活运用**：根据实际需求选择合适的统计分析方法

### 新增功能亮点

- **方差分析 (ANOVA)**：完整的单因素、两因素和重复测量方差分析功能
- **假设检验**：正态性检验和方差齐性检验
- **多重比较**：Tukey HSD多重比较方法
- **中英文对照**：完整的双语文档支持

**统计示例**——从基础分布到混合模型，掌握统计分析的实用技能。

## 示例

这些代码是主题指南
[`../Statistics-Operations.md`](../Statistics-Operations.md) 的示例配套。
上面每个类都是可直接复制运行的完整程序。

## 相关文档

- [`../Statistics-Operations.md`](../Statistics-Operations.md) — 统计 API 指南（`Stats` 门面、分布、检验）
- [DataFrame-Examples.md](DataFrame-Examples.md) — 数据框示例（表格数据处理）
- [Vector-Examples.md](Vector-Examples.md) — 向量示例（本页示例中大量使用的 `IVector`）