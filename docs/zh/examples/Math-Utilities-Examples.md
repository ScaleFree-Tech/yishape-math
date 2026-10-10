# 数学工具类示例

[English](../../en/examples/Math-Utilities-Examples.md) | **简体中文**

`RereMathUtil` 工具类的可运行示例——类型转换、随机采样、特殊函数、组合数学，以及一条小型数据预处理流水线。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [基础示例](#基础示例)
- [概率与组合数学示例](#概率与组合数学示例)
- [特殊函数示例](#特殊函数示例)
- [数组统计示例](#数组统计示例)
- [实际应用示例](#实际应用示例)
- [总结](#总结)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

本文档提供 `RereMathUtil` 的详细使用示例。`RereMathUtil` 是 `Linalg` 与 `Stats` 门面背后的低层数学工具类。下面每个类都是完整可运行的程序。需要向量或矩阵时请用 `Linalg`，需要分布或检验时请用 `Stats`。

## 快速上手

最小完整示例——转换数组、抽一次样、求一个特殊函数值：

```java
import com.yishape.lab.math.RereMathUtil;

public class MathUtilExamplesQuickStart {
    public static void main(String[] args) {
        double[] darr = RereMathUtil.floatToDouble(new float[]{1.5f, 2.5f});
        double gamma5 = RereMathUtil.gamma(5.0);               // 约 24（4!）
        boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);  // 结果为 true

        System.out.println("darr[0]: " + darr[0]);             // 1.5
        System.out.println("gamma(5): " + gamma5);             // 约 24（4!）
        System.out.println("isClose: " + close);               // 结果为 true
    }
}
```

## 基础示例

### 类型转换

```java
import com.yishape.lab.math.RereMathUtil;

import java.util.Arrays;

public class TypeConversionExample {
    public static void main(String[] args) {
        System.out.println("=== 类型转换函数 ===");

        // 1. 基本类型数组转换
        System.out.println("1. 数组类型转换");

        double[] doubleArray = {1.1, 2.2, 3.3, 4.4, 5.5};
        int[] intArray = {1, 2, 3, 4, 5};
        float[] floatArray = {1.5f, 2.7f, 3.2f, 4.9f, 5.1f};

        float[] doubleToFloatArray = RereMathUtil.doubleToFloat(doubleArray);
        System.out.println("double[] -> float[]: " + Arrays.toString(doubleToFloatArray));

        float[] intToFloatArray = RereMathUtil.intToFloat(intArray);
        System.out.println("int[] -> float[]: " + Arrays.toString(intToFloatArray));

        double[] floatToDoubleArray = RereMathUtil.floatToDouble(floatArray);
        System.out.println("float[] -> double[]: " + Arrays.toString(floatToDoubleArray));

        double[] intToDoubleArray = RereMathUtil.intToDouble(intArray);
        System.out.println("int[] -> double[]: " + Arrays.toString(intToDoubleArray));

        // 向零截断小数部分
        int[] doubleToIntArray = RereMathUtil.doubleToInt(doubleArray);
        System.out.println("double[] -> int[]: " + Arrays.toString(doubleToIntArray));

        int[] floatToIntArray = RereMathUtil.floatToInt(floatArray);
        System.out.println("float[] -> int[]: " + Arrays.toString(floatToIntArray));

        // 2. 包装类转换
        System.out.println("\n2. 包装类转换");

        Float[] wrapperFloatArray = {1.1f, 2.2f, 3.3f, 4.4f};
        Double[] wrapperDoubleArray = {1.1, 2.2, 3.3, 4.4};
        Integer[] wrapperIntArray = {1, 2, 3, 4};

        float[] primitiveFloat = RereMathUtil.toPrimitive(wrapperFloatArray);
        double[] primitiveDouble = RereMathUtil.toPrimitive(wrapperDoubleArray);
        int[] primitiveInt = RereMathUtil.toPrimitive(wrapperIntArray);

        System.out.println("Float[] -> float[]: " + Arrays.toString(primitiveFloat));
        System.out.println("Double[] -> double[]: " + Arrays.toString(primitiveDouble));
        System.out.println("Integer[] -> int[]: " + Arrays.toString(primitiveInt));

        Float[] backToWrapperFloat = RereMathUtil.toClassArray(primitiveFloat);
        Double[] backToWrapperDouble = RereMathUtil.toClassArray(primitiveDouble);
        Integer[] backToWrapperInt = RereMathUtil.toClassArray(primitiveInt);

        System.out.println("float[] -> Float[]: " + Arrays.toString(backToWrapperFloat));
        System.out.println("double[] -> Double[]: " + Arrays.toString(backToWrapperDouble));
        System.out.println("int[] -> Integer[]: " + Arrays.toString(backToWrapperInt));

        // 3. 二维数组转换
        System.out.println("\n3. 二维数组转换");

        Float[][] wrapperFloat2D = {{1.1f, 2.2f}, {3.3f, 4.4f}};
        Double[][] wrapperDouble2D = {{1.1, 2.2}, {3.3, 4.4}};

        float[][] primitiveFloat2D = RereMathUtil.toPrimitive(wrapperFloat2D);
        double[][] primitiveDouble2D = RereMathUtil.toPrimitive(wrapperDouble2D);

        System.out.println("Float[][] -> float[][]:");
        for (float[] row : primitiveFloat2D) {
            System.out.println("  " + Arrays.toString(row));
        }

        System.out.println("Double[][] -> double[][]:");
        for (double[] row : primitiveDouble2D) {
            System.out.println("  " + Arrays.toString(row));
        }
    }
}
```

### 随机数生成

```java
import com.yishape.lab.math.RereMathUtil;

import java.util.Arrays;

public class RandomNumberExample {
    public static void main(String[] args) {
        System.out.println("=== 随机数生成 ===");

        // 1. 随机数组
        System.out.println("1. 随机数组生成");

        float[] randomFloats = RereMathUtil.generateRandomFloats(10);
        System.out.println("随机 float[10]: " + Arrays.toString(randomFloats));

        // 带种子——相同种子可复现
        float[] randomFloatsSeeded = RereMathUtil.generateRandomFloats(42L, 10);
        System.out.println("种子 42 的 float[10]: " + Arrays.toString(randomFloatsSeeded));

        // 左闭右开区间 [start, end)
        int[] randomInts = RereMathUtil.generateRandomInts(1, 101, 10);
        System.out.println("[1, 101) 内的随机 int[10]: " + Arrays.toString(randomInts));

        int[] randomIntsSeeded = RereMathUtil.generateRandomInts(42L, 1, 101, 10);
        System.out.println("种子 42 的 int[10]: " + Arrays.toString(randomIntsSeeded));

        // 2. 正态分布采样
        System.out.println("\n2. 正态分布采样");

        double[] normalSamples = new double[10];
        for (int i = 0; i < 10; i++) {
            normalSamples[i] = RereMathUtil.normalSample(0.0, 1.0);
        }
        System.out.println("标准正态抽样: " + Arrays.toString(normalSamples));

        double[] customNormalSamples = new double[10];
        for (int i = 0; i < 10; i++) {
            customNormalSamples[i] = RereMathUtil.normalSample(5.0, 2.0);
        }
        System.out.println("正态(均值 5、标准差 2) 抽样: " + Arrays.toString(customNormalSamples));

        // 3. 种子可复现性
        System.out.println("\n3. 种子可复现性");

        int[] randomInts1 = RereMathUtil.generateRandomInts(42L, 1, 101, 5);
        int[] randomInts2 = RereMathUtil.generateRandomInts(42L, 1, 101, 5);
        System.out.println("种子 42，第 1 次: " + Arrays.toString(randomInts1));
        System.out.println("种子 42，第 2 次: " + Arrays.toString(randomInts2));
        System.out.println("同种子是否相同: " + Arrays.equals(randomInts1, randomInts2));

        int[] randomInts3 = RereMathUtil.generateRandomInts(123L, 1, 101, 5);
        System.out.println("种子 123: " + Arrays.toString(randomInts3));
        System.out.println("不同种子是否相同: " + Arrays.equals(randomInts1, randomInts3));
    }
}
```

## 概率与组合数学示例

### 概率分布函数

```java
import com.yishape.lab.math.RereMathUtil;

public class ProbabilityDistributionExample {
    public static void main(String[] args) {
        System.out.println("=== 概率分布函数 ===");

        // 1. 伽马函数和贝塔函数
        System.out.println("1. 伽马函数和贝塔函数");

        double gamma5 = RereMathUtil.gamma(5.0);
        double gamma10 = RereMathUtil.gamma(10.0);
        System.out.println("gamma(5) = " + gamma5);      // 约 24（4!）
        System.out.println("gamma(10) = " + gamma10);    // 约 9! = 362880

        double beta23 = RereMathUtil.beta(2.0, 3.0);
        double beta55 = RereMathUtil.beta(5.0, 5.0);
        System.out.println("beta(2,3) = " + beta23);     // 约 0.08333
        System.out.println("beta(5,5) = " + beta55);     // 约 0.0015873

        // 2. 不完全函数
        System.out.println("\n2. 不完全函数");

        double incompleteGamma21 = RereMathUtil.incompleteGamma(2.0, 1.0);
        double incompleteGamma52 = RereMathUtil.incompleteGamma(5.0, 2.0);
        System.out.println("incompleteGamma(2,1) = " + incompleteGamma21);
        System.out.println("incompleteGamma(5,2) = " + incompleteGamma52);

        double incompleteBeta235 = RereMathUtil.incompleteBeta(2.0, 3.0, 0.5);
        double incompleteBeta551 = RereMathUtil.incompleteBeta(5.0, 5.0, 0.1);
        System.out.println("incompleteBeta(2,3,0.5) = " + incompleteBeta235);
        System.out.println("incompleteBeta(5,5,0.1) = " + incompleteBeta551);

        double regIncompleteBeta235 = RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 0.5);
        double regIncompleteGamma21 = RereMathUtil.regularizedIncompleteGamma(2, 1.0);
        System.out.println("regularizedIncompleteBeta(2,3,0.5) = " + regIncompleteBeta235);
        System.out.println("regularizedIncompleteGamma(2,1) = " + regIncompleteGamma21);

        // 3. 误差函数和逆正态分布
        System.out.println("\n3. 误差函数和逆正态分布");

        double erf1 = RereMathUtil.erf(1.0);
        double erf2 = RereMathUtil.erf(2.0);
        System.out.println("erf(1.0) = " + erf1);        // 约 0.8427
        System.out.println("erf(2.0) = " + erf2);        // 约 0.9953

        double invNormal95 = RereMathUtil.inverseNormalCDF(0.95);
        double invNormal99 = RereMathUtil.inverseNormalCDF(0.99);
        System.out.println("probit(0.95) = " + invNormal95);  // 约 1.64485
        System.out.println("probit(0.99) = " + invNormal99);  // 约 2.32635
    }
}
```

### 组合数学函数

```java
import com.yishape.lab.math.RereMathUtil;

public class CombinatoricsExample {
    public static void main(String[] args) {
        System.out.println("=== 组合数学函数 ===");

        // 1. 组合数
        System.out.println("1. 组合数");

        long c10_3 = RereMathUtil.combination(10, 3);
        long c20_5 = RereMathUtil.combination(20, 5);
        System.out.println("C(10,3) = " + c10_3);       // 120
        System.out.println("C(20,5) = " + c20_5);       // 15504

        // 对数形式可避免大 n 溢出
        double logC100_50 = RereMathUtil.logCombination(100, 50);
        double logC200_100 = RereMathUtil.logCombination(200, 100);
        System.out.println("ln C(100,50) = " + logC100_50);
        System.out.println("ln C(200,100) = " + logC200_100);

        // 2. 阶乘
        System.out.println("\n2. 阶乘");

        long fact10 = RereMathUtil.factorial(10);
        long fact15 = RereMathUtil.factorial(15);
        System.out.println("10! = " + fact10);           // 3628800
        System.out.println("15! = " + fact15);           // 1307674368000

        double logFact100 = RereMathUtil.logFactorial(100);
        double logFact1000 = RereMathUtil.logFactorial(1000);
        System.out.println("ln 100! = " + logFact100);
        System.out.println("ln 1000! = " + logFact1000);

        // 3. 第二类 Stirling 数
        System.out.println("\n3. Stirling 数");

        double s52 = RereMathUtil.stirlingNumber2(5, 2);
        double s73 = RereMathUtil.stirlingNumber2(7, 3);
        double s84 = RereMathUtil.stirlingNumber2(8, 4);
        System.out.println("S(5,2) = " + s52);           // 15.0
        System.out.println("S(7,3) = " + s73);           // 301.0
        System.out.println("S(8,4) = " + s84);           // 1701.0

        // 4. 应用示例：对数空间的二项分布概率
        System.out.println("\n4. 应用示例");

        int n = 20;
        int k = 5;
        double p = 0.3;

        double logProb = RereMathUtil.logCombination(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p);
        double prob = Math.exp(logProb);
        System.out.println("二项分布 P(X=" + k + ") = " + prob);

        double lambda = n * p;
        double poissonProb = Math.exp(-lambda + k * Math.log(lambda) - RereMathUtil.logFactorial(k));
        System.out.println("泊松近似 P(X=" + k + ") = " + poissonProb);
    }
}
```

## 特殊函数示例

### 特殊数学函数

```java
import com.yishape.lab.math.RereMathUtil;

public class SpecialFunctionsExample {
    public static void main(String[] args) {
        System.out.println("=== 特殊函数 ===");

        // 1. 伽马函数和贝塔函数
        System.out.println("1. 伽马函数和贝塔函数");
        double gamma5 = RereMathUtil.gamma(5.0);               // 约 24（4!）
        double beta23 = RereMathUtil.beta(2.0, 3.0);           // 约 0.08333
        System.out.println("gamma(5) = " + gamma5);
        System.out.println("beta(2,3) = " + beta23);

        double igamma = RereMathUtil.incompleteGamma(2.0, 1.0);
        double ibeta = RereMathUtil.incompleteBeta(2.0, 3.0, 0.5);
        System.out.println("incompleteGamma(2,1) = " + igamma);
        System.out.println("incompleteBeta(2,3,0.5) = " + ibeta);

        // 2. 误差函数和逆正态分布
        System.out.println("\n2. 误差函数和逆正态分布");
        double erf1 = RereMathUtil.erf(1.0);
        double invNormal95 = RereMathUtil.inverseNormalCDF(0.95);
        System.out.println("erf(1.0) = " + erf1);
        System.out.println("probit(0.95) = " + invNormal95);

        // 3. Sigmoid 函数
        System.out.println("\n3. Sigmoid");
        double[] xs = {-2.0, -1.0, 0.0, 1.0, 2.0};
        for (double x : xs) {
            System.out.printf("sigmoid(%.1f) = %.4f%n", x, RereMathUtil.sigmoid(x));
        }

        // 4. 浮点近似比较
        System.out.println("\n4. 浮点近似比较");
        System.out.println("isClose(1.0, 1.000001): " + RereMathUtil.isClose(1.0, 1.000001));  // 结果为 true
        System.out.println("isClose(1.0, 1.1): " + RereMathUtil.isClose(1.0, 1.1));            // 结果为 false
    }
}
```

## 数组统计示例

### 向量与矩阵统计

向量上的 `sum()`、`mean()`、`std()`、`min()`、`max()` 返回单元素向量；需要标量时请用对应的 `*Value()` 方法。`skewness()` 与 `kurtosis()` 直接返回 `double`。

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class StatisticalFunctionsExample {
    public static void main(String[] args) {
        System.out.println("=== 统计函数 ===");

        // 1. 向量统计
        System.out.println("1. 向量统计");

        float[] data = {1.2f, 3.4f, 5.6f, 7.8f, 9.0f, 2.1f, 4.3f, 6.5f, 8.7f, 0.9f};
        System.out.println("数据: " + Arrays.toString(data));

        IVector<Float> dataVector = Linalg.vector(data);
        System.out.println("数据向量: " + dataVector);

        double vectorSum = dataVector.sumValue();
        double vectorMean = dataVector.meanValue();
        double vectorStdDev = dataVector.stdValue();
        double vectorVariance = vectorStdDev * vectorStdDev;

        System.out.println("总和: " + vectorSum);
        System.out.println("均值: " + vectorMean);
        System.out.println("方差 (std^2): " + vectorVariance);
        System.out.println("标准差: " + vectorStdDev);

        // 2. 矩阵统计
        System.out.println("\n2. 矩阵统计");

        float[][] matrixData = {
                {1.1f, 2.2f, 3.3f},
                {4.4f, 5.5f, 6.6f},
                {7.7f, 8.8f, 9.9f}
        };
        IMatrix<Float> dataMatrix = Linalg.matrix(matrixData);
        System.out.println("数据矩阵: " + dataMatrix);

        double matrixSum = dataMatrix.sumValue();
        double matrixMean = dataMatrix.meanValue();

        System.out.println("矩阵总和: " + matrixSum);
        System.out.println("矩阵均值: " + matrixMean);

        // 3. 偏度和峰度
        System.out.println("\n3. 偏度和峰度");

        float[] randomData = RereMathUtil.generateRandomFloats(100);
        System.out.println("生成 100 个随机数");

        IVector<Float> randomVec = Linalg.vector(randomData);
        double dataSkew = randomVec.skewness();
        double dataKurt = randomVec.kurtosis();

        System.out.println("偏度: " + dataSkew);
        System.out.println("峰度: " + dataKurt);
    }
}
```

### 数组变换与统计

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class ArrayOperationsExample {
    public static void main(String[] args) {
        System.out.println("=== 数组操作 ===");

        // 1. 类型转换
        System.out.println("1. 类型转换");

        Float[] boxedArray = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        float[] primitiveArray = RereMathUtil.toPrimitive(boxedArray);
        System.out.println("Float[] -> float[]: " + Arrays.toString(primitiveArray));

        double[] doubleArray = RereMathUtil.floatToDouble(primitiveArray);
        System.out.println("float[] -> double[]: " + Arrays.toString(doubleArray));

        // 2. 随机向量
        System.out.println("\n2. 随机数生成");

        float[] randomFloats = RereMathUtil.generateRandomFloats(10);
        IVector<Float> randomVec = Linalg.vector(randomFloats);
        System.out.println("10 个随机数: " + randomVec);
        System.out.println("均值: " + randomVec.meanValue());
        System.out.println("标准差: " + randomVec.stdValue());

        // 3. 向量统计与排序
        System.out.println("\n3. 数组统计");

        float[] data = {1.2f, 3.4f, 5.6f, 7.8f, 9.0f};
        IVector<Float> dataVector = Linalg.vector(data);
        System.out.println("数据: " + dataVector);
        System.out.println("总和: " + dataVector.sumValue());
        System.out.println("均值: " + dataVector.meanValue());
        System.out.println("最小值: " + dataVector.minValue());
        System.out.println("最大值: " + dataVector.maxValue());
        System.out.println("标准差: " + dataVector.stdValue());
        System.out.println("偏度: " + dataVector.skewness());
        System.out.println("峰度: " + dataVector.kurtosis());
        System.out.println("排序后: " + dataVector.sort());
    }
}
```

## 实际应用示例

### 数据预处理

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class DataPreprocessingExample {
    public static void main(String[] args) {
        System.out.println("=== 数据预处理 ===");

        // 1. 模拟含噪声数据集
        System.out.println("1. 模拟数据集");

        int samples = 1000;
        float[] trueValues = new float[samples];
        float[] noise = new float[samples];
        float[] noisyData = new float[samples];

        for (int i = 0; i < samples; i++) {
            trueValues[i] = (float) i / samples * 10.0f;
            noise[i] = (float) RereMathUtil.normalSample(0.0, 0.5);
            noisyData[i] = trueValues[i] + noise[i];
        }

        System.out.println("生成 " + samples + " 个样本");
        IVector<Float> noisyVec = Linalg.vector(noisyData);
        System.out.println("数据范围: [" + noisyVec.minValue() + ", " + noisyVec.maxValue() + "]");

        // 2. 异常值检测（3σ 原则）
        System.out.println("\n2. 数据清洗");

        double mean = noisyVec.meanValue();
        double std = noisyVec.stdValue();
        double threshold = 3.0;

        int outlierCount = 0;
        for (float value : noisyData) {
            if (Math.abs(value - mean) > threshold * std) {
                outlierCount++;
            }
        }

        System.out.println("异常值数量: " + outlierCount);
        System.out.println("异常值比例: " + (outlierCount * 100.0 / samples) + "%");

        // 3. Z-score 标准化
        System.out.println("\n3. 数据标准化");

        float[] zScoreData = new float[samples];
        for (int i = 0; i < samples; i++) {
            zScoreData[i] = (float) ((noisyData[i] - mean) / std);
        }
        IVector<Float> zScoreVec = Linalg.vector(zScoreData);
        System.out.println("Z-score 后均值: " + zScoreVec.meanValue());
        System.out.println("Z-score 后标准差: " + zScoreVec.stdValue());

        // Min-Max 归一化
        double minVal = noisyVec.minValue();
        double maxVal = noisyVec.maxValue();
        float[] minMaxData = new float[samples];
        for (int i = 0; i < samples; i++) {
            minMaxData[i] = (float) ((noisyData[i] - minVal) / (maxVal - minVal));
        }
        IVector<Float> minMaxVec = Linalg.vector(minMaxData);
        System.out.println("Min-Max 后最小值: " + minMaxVec.minValue());
        System.out.println("Min-Max 后最大值: " + minMaxVec.maxValue());

        // 4. 多项式特征
        System.out.println("\n4. 特征工程");

        float[] x = new float[100];
        for (int i = 0; i < 100; i++) {
            x[i] = -2.0f + 4.0f * i / 99.0f;  // 从 -2 到 2 的线性空间
        }
        float[] xSquared = new float[x.length];
        float[] xCubed = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            xSquared[i] = x[i] * x[i];
            xCubed[i] = x[i] * x[i] * x[i];
        }

        System.out.println("特征长度: x=" + x.length
                + ", x^2=" + xSquared.length + ", x^3=" + xCubed.length);

        // 5. 随机采样（有放回）
        System.out.println("\n5. 数据采样");

        int sampleSize = 100;
        int[] randomIndices = RereMathUtil.generateRandomInts(0, samples, sampleSize);
        float[] sampledData = new float[sampleSize];
        for (int i = 0; i < sampleSize; i++) {
            sampledData[i] = noisyData[randomIndices[i]];
        }

        System.out.println("随机采样 " + sampleSize + " 个样本");
        IVector<Float> sampledVec = Linalg.vector(sampledData);
        System.out.println("采样后数据范围: [" + sampledVec.minValue() + ", " + sampledVec.maxValue() + "]");
    }
}
```

## 总结

以上示例覆盖了 `RereMathUtil` 的主要入口。实际使用中：

1. **合理选择数据类型**：用内置转换方法，不要手写循环
2. **注意数值精度**：批量缓冲可用 `float`，数学计算用 `double`
3. **需要可复现时带种子**：使用带种子的重载
4. **大 n 用对数形式**：`logCombination` / `logFactorial`
5. **标量取值用 `*Value()`**：`sumValue()`、`meanValue()`、`stdValue()`、`minValue()`、`maxValue()`

---

**数学工具类示例** — 从基础到流水线，掌握 `RereMathUtil` 的实用方法。

## 示例

这些代码片段是主题指南 [`../Math-Utilities.md`](../Math-Utilities.md) 的示例配套。下面每个类都是可复制运行的完整程序。

## 相关文档

- [`../Math-Utilities.md`](../Math-Utilities.md) — `RereMathUtil` API 指南
- [Vector-Examples.md](Vector-Examples.md) — 向量示例（`Linalg`、`IVector`）
- [Matrix-Examples.md](Matrix-Examples.md) — 矩阵示例
- [`../Vector-Operations.md`](../Vector-Operations.md) — 向量 API 指南
- [`../Matrix-Operations.md`](../Matrix-Operations.md) — 矩阵 API 指南
