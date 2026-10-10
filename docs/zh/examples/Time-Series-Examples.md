# 时间序列分析示例

[English](../../en/examples/Time-Series-Examples.md) | **简体中文**

`TSA` 门面的完整可运行示例——数据创建、基本统计、预测、分解、滤波、ARIMA、多变量分析与完整分析流程。

## 目录

- [快速上手](#快速上手)
- [概述](#概述)
- [第一部分：入门基础](#第一部分入门基础)
  - [1.1 环境准备和基本概念](#11-环境准备和基本概念)
  - [1.2 基本统计分析](#12-基本统计分析)
  - [1.3 简单预测方法](#13-简单预测方法)
- [第二部分：中级应用](#第二部分中级应用)
  - [2.1 时间序列分解](#21-时间序列分解)
  - [2.2 时间序列滤波](#22-时间序列滤波)
  - [2.3 ARIMA模型预测](#23-arima模型预测)
- [第三部分：高级应用](#第三部分高级应用)
  - [3.1 完整分析流程](#31-完整分析流程)
  - [3.2 多变量时间序列分析](#32-多变量时间序列分析)
  - [3.3 高级滤波和分解技术](#33-高级滤波和分解技术)
- [辅助方法](#辅助方法)
- [相关文档](#相关文档)

## 快速上手

最小完整示例——构造短序列、拟合线性趋势预测，并打印预测步数与拟合误差：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;

public class TimeSeriesQuickStart {
    public static void main(String[] args) {
        // 50 点趋势 + 噪声序列
        IVector<Double> data = Linalg.range(50).multiplyByScalar(0.02)
                .add(Linalg.randn(50).multiplyByScalar(0.1));

        ForecastResult result = TSA.forecast.linearTrend(data, 10, 0.95);

        System.out.println("预测步数 / Forecast steps: " + result.forecast.length());
        System.out.println("样本内MSE / In-sample MSE: " + result.mse);
    }
}
```

## 概述

本文档按照从简单到复杂的顺序，系统性地编排了时间序列分析包的详细使用示例。每个级别都包含相应的理论背景、实践示例和进阶指导。

---

## 第一部分：入门基础

### 1.1 环境准备和基本概念

#### 创建时间序列数据

通过 `TSA.data(...)`、`TimeSeriesData.of(...)` 工厂方法，或内置的 `TimeSeriesData.sample` / `TimeSeriesData.sineWave` 生成器创建序列。下方演示基本属性与 6x1 统计矩阵（均值、标准差、最小值、最大值、偏度、峰度）。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class BasicTimeSeriesExample {
    public static void main(String[] args) {
        // 创建示例数据
        IVector<Double> data = Linalg.randn(100);

        // 使用 TSA 门面创建时间序列
        TimeSeriesData timeSeries = TSA.data(data, "temperature");

        // 使用 TimeSeriesData 静态工厂方法
        TimeSeriesData timeSeries2 = TimeSeriesData.of(data, "temperature2");

        // 使用 TSA 工厂方法（等价于 TimeSeriesData.of）
        TimeSeriesData timeSeries3 = TSA.data(data, "temperature3");

        // 创建内置示例序列
        TimeSeriesData sampleSeries = TimeSeriesData.sample(100, "sample");
        TimeSeriesData sineWave = TimeSeriesData.sineWave(100, 2.0, "sine");

        // 基本属性
        System.out.println("=== 时间序列基本信息 / Time Series Basic Information ===");
        System.out.println("长度: " + timeSeries.getLength() + " / Length: " + timeSeries.getLength());
        System.out.println("变量数: " + timeSeries.getNumVariables() + " / Variables: " + timeSeries.getNumVariables());
        System.out.println("采样率: " + timeSeries.getSamplingRate() + " / Sampling Rate: " + timeSeries.getSamplingRate());
        System.out.println("是否单变量: " + timeSeries.isUnivariate() + " / Is Univariate: " + timeSeries.isUnivariate());
        System.out.println("是否多变量: " + timeSeries.isMultivariate() + " / Is Multivariate: " + timeSeries.isMultivariate());

        // 获取数据
        IVector<Double> temperature = timeSeries.getVariable("temperature");
        System.out.println("温度数据前5个值: " + temperature.slice(0, 5) + " / First 5 temperature values: " + temperature.slice(0, 5));

        // 获取统计信息（6 x 1：均值、标准差、最小值、最大值、偏度、峰度）
        IMatrix<Double> stats = timeSeries.getStatistics();
        System.out.println("统计信息矩阵形状: " + stats.getRowNum() + "x" + stats.getColNum());
    }
}
```


> **注意**：`IVector.mean()` / `IVector.std()` 返回 `IVector<T>`（长度为 1 的向量）。需要 `double` 时请用 `meanValue()` / `stdValue()`。两种形式在 1.2 节均有演示。

### 1.2 基本统计分析

`TimeSeriesAnalyzer` 以 `Map<String, Object>` 快照形式暴露数据统计、趋势分析与季节性分析。`TimeSeriesData` 提供标准化 / 合并 / 移动窗口等辅助方法。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.TimeSeriesData;

import java.util.Map;

public class BasicStatisticalAnalysisExample {
    public static void main(String[] args) {
        // 创建含趋势与季节性的示例数据
        IVector<Double> data = generateSampleTimeSeries(100);
        TimeSeriesData timeSeries = TSA.data(data, "sales");

        // 使用 TimeSeriesAnalyzer 进行分析
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(data, "sales");

        // 获取数据统计信息
        Map<String, Object> stats = analyzer.getDataStatistics();

        System.out.println("=== 数据统计信息 / Data Statistics ===");
        System.out.println("均值: " + stats.get("mean") + " / Mean: " + stats.get("mean"));
        System.out.println("标准差: " + stats.get("std") + " / Standard Deviation: " + stats.get("std"));
        System.out.println("最小值: " + stats.get("min") + " / Minimum: " + stats.get("min"));
        System.out.println("最大值: " + stats.get("max") + " / Maximum: " + stats.get("max"));
        System.out.println("偏度: " + stats.get("skewness") + " / Skewness: " + stats.get("skewness"));
        System.out.println("峰度: " + stats.get("kurtosis") + " / Kurtosis: " + stats.get("kurtosis"));
        System.out.println("是否平稳: " + stats.get("isStationary") + " / Is Stationary: " + stats.get("isStationary"));

        // 趋势分析
        Map<String, Object> trend = analyzer.getTrendAnalysis();
        System.out.println("\n=== 趋势分析 / Trend Analysis ===");
        System.out.println("趋势斜率: " + trend.get("slope") + " / Trend Slope: " + trend.get("slope"));
        System.out.println("趋势截距: " + trend.get("intercept") + " / Trend Intercept: " + trend.get("intercept"));
        System.out.println("R²值: " + trend.get("rSquared") + " / R² Value: " + trend.get("rSquared"));
        System.out.println("趋势强度: " + trend.get("strength") + " / Trend Strength: " + trend.get("strength"));

        // 使用 TimeSeriesData 增强功能
        System.out.println("\n=== TimeSeriesData增强功能 / TimeSeriesData Enhanced Features ===");

        // 标准化（meanValue/stdValue 返回标量；mean()/std() 返回 IVector）
        TimeSeriesData normalized = timeSeries.normalize();
        System.out.println("标准化后均值: " + normalized.getVariable(0).meanValue());
        System.out.println("标准化后标准差: " + normalized.getVariable(0).stdValue());

        // 合并时间序列
        TimeSeriesData sineSeries = TimeSeriesData.sineWave(100, 2.0, "sine");
        TimeSeriesData merged = timeSeries.merge(sineSeries, "merged");
        System.out.println("合并后变量数: " + merged.getNumVariables());

        // 移动窗口操作
        TimeSeriesData windowed = timeSeries.movingWindow(10, vector -> vector.meanValue());
        System.out.println("窗口操作后长度: " + windowed.getLength());
    }

    private static IVector<Double> generateSampleTimeSeries(int length) {
        // 生成包含趋势、季节性和噪声的示例数据
        IVector<Double> trend = Linalg.range(length).multiplyByScalar(0.01);
        IVector<Double> seasonal = generateSeasonalComponent(length, 12);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        return trend.add(seasonal).add(noise);
    }

    private static IVector<Double> generateSeasonalComponent(int length, int period) {
        IVector<Double> seasonal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            seasonal.set(i, Math.sin(2 * Math.PI * i / period) * 0.5);
        }
        return seasonal;
    }
}
```


> **注意**：`stats.get("isStationary")` 是 Augmented Dickey-Fuller（ADF）单位根检验（`TimeSeriesUtils.checkStationarity`）。平稳序列（白噪声）返回 `true`，含单位根或水平漂移的序列返回 `false`。它是基于 MacKinnon 临界值的单检验判定，不是 KPSS/ADF 联合评估——请当作可靠的首要信号，而非定论。

### 1.3 简单预测方法

三种经典的一次性预测器：简单移动平均、指数平滑与线性趋势回归。各自返回 `ForecastResult`，含点预测、置信区间与样本内拟合误差指标。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class SimpleForecastingExample {
    public static void main(String[] args) {
        // 创建示例数据
        IVector<Double> data = generateSampleTimeSeries(50);
        TimeSeriesData timeSeries = TSA.data(data, "value");

        // 简单移动平均预测
        System.out.println("=== 简单移动平均预测 / Simple Moving Average Forecasting ===");
        ForecastResult smaResult = TSA.forecast.movingAverage(
            data, 5, 10, 0.95);

        System.out.println("预测值: " + smaResult.forecast);
        System.out.println("置信区间下限: " + smaResult.lowerBound);
        System.out.println("置信区间上限: " + smaResult.upperBound);
        // 样本内拟合误差（真实值，逐次运行变化；90 次运行）：mse ≈ 0.006-0.015，mae ≈ 0.057-0.10
        System.out.println("均方误差: " + smaResult.mse);
        System.out.println("平均绝对误差: " + smaResult.mae);
        System.out.println("平均绝对百分比误差: " + smaResult.mape + "%");

        // 指数平滑预测
        System.out.println("\n=== 指数平滑预测 / Exponential Smoothing Forecasting ===");
        ForecastResult esResult = TSA.forecast.expSmooth(
            data, 0.3, 10, 0.95);

        System.out.println("预测值: " + esResult.forecast);
        System.out.println("均方误差: " + esResult.mse);
        System.out.println("平均绝对误差: " + esResult.mae);

        // 线性回归预测
        System.out.println("\n=== 线性回归预测 / Linear Regression Forecasting ===");
        ForecastResult lrResult = TSA.forecast.linearTrend(
            data, 10, 0.95);

        System.out.println("预测值: " + lrResult.forecast);
        System.out.println("均方误差: " + lrResult.mse);
        System.out.println("平均绝对误差: " + lrResult.mae);
    }

    private static IVector<Double> generateSampleTimeSeries(int length) {
        // 生成包含趋势和噪声的示例数据
        IVector<Double> trend = Linalg.range(length).multiplyByScalar(0.02);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        return trend.add(noise);
    }
}
```


## 第二部分：中级应用

### 2.1 时间序列分解

经典加法/乘法分解与 STL。强度分数（`trendStrength` / `seasonalStrength` / `residualStrength`）取值在 `[0, 1]`。在下方合成序列上实测（150 次运行）：加法趋势 ≈ 0.198–0.23，季节性 ≈ 0.748–0.78，残差 ≈ 0.988–0.994；STL 趋势 ≈ 0.992–0.994，季节性 ≈ 0.912–0.919，残差 ≈ 0.25–0.27。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;

public class TimeSeriesDecompositionExample {
    public static void main(String[] args) {
        // 创建含明显季节性的示例数据
        IVector<Double> data = generateSeasonalTimeSeries(120);
        TimeSeriesData timeSeries = TSA.data(data, "sales");

        // 经典分解（加法模型）
        System.out.println("=== 经典分解（加法模型）/ Classical Decomposition (Additive Model) ===");
        DecompositionResult additiveResult =
            TSA.decompose.classical(
                data, 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        System.out.println("趋势成分强度: " + additiveResult.trendStrength);
        System.out.println("季节性成分强度: " + additiveResult.seasonalStrength);
        System.out.println("残差成分强度: " + additiveResult.residualStrength);
        System.out.println("分解模型: " + additiveResult.model);
        System.out.println("季节周期: " + additiveResult.period);

        // 经典分解（乘法模型）
        System.out.println("\n=== 经典分解（乘法模型）/ Classical Decomposition (Multiplicative Model) ===");
        DecompositionResult multiplicativeResult =
            TSA.decompose.classical(
                data, 12,
                TimeSeriesDecomposition.DecompositionModel.MULTIPLICATIVE);

        System.out.println("趋势成分强度: " + multiplicativeResult.trendStrength);
        System.out.println("季节性成分强度: " + multiplicativeResult.seasonalStrength);
        System.out.println("残差成分强度: " + multiplicativeResult.residualStrength);

        // STL 分解
        System.out.println("\n=== STL分解 / STL Decomposition ===");
        DecompositionResult stlResult =
            TSA.decompose.stl(data, 12, 7, 21);

        System.out.println("趋势成分强度: " + stlResult.trendStrength);
        System.out.println("季节性成分强度: " + stlResult.seasonalStrength);
        System.out.println("残差成分强度: " + stlResult.residualStrength);
    }

    private static IVector<Double> generateSeasonalTimeSeries(int length) {
        // 生成包含趋势、季节性和噪声的示例数据
        IVector<Double> trend = Linalg.range(length).multiplyByScalar(0.02);
        IVector<Double> seasonal = generateSeasonalComponent(length, 12);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.05);

        return trend.add(seasonal).add(noise);
    }

    private static IVector<Double> generateSeasonalComponent(int length, int period) {
        IVector<Double> seasonal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            seasonal.set(i, Math.sin(2 * Math.PI * i / period) * 0.5);
        }
        return seasonal;
    }
}
```


### 2.2 时间序列滤波

移动平均、指数平滑、高斯与中值滤波。每个 `FilterResult` 的 `snr` 是由滤波输出及其残差计算的简单信噪比。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class TimeSeriesFilteringExample {
    public static void main(String[] args) {
        // 创建含噪声的示例数据
        IVector<Double> cleanData = generateCleanSignal(100);
        IVector<Double> noisyData = cleanData.add(Linalg.randn(100).multiplyByScalar(0.2));
        TimeSeriesData timeSeries = TSA.data(noisyData, "signal");

        // 移动平均滤波
        System.out.println("=== 移动平均滤波 / Moving Average Filtering ===");
        FilterResult maResult = TSA.filter.movingAverage(
            noisyData, 5);

        System.out.println("滤波类型: " + maResult.filterType);
        System.out.println("信噪比: " + maResult.snr);
        System.out.println("滤波后数据长度: " + maResult.filtered.length());

        // 指数平滑滤波
        System.out.println("\n=== 指数平滑滤波 / Exponential Smoothing Filtering ===");
        FilterResult esResult = TSA.filter.expSmooth(
            noisyData, 0.3);

        System.out.println("滤波类型: " + esResult.filterType);
        System.out.println("信噪比: " + esResult.snr);

        // 高斯滤波
        System.out.println("\n=== 高斯滤波 / Gaussian Filtering ===");
        FilterResult gaussianResult = TSA.filter.gaussian(
            noisyData, 1.0);

        System.out.println("滤波类型: " + gaussianResult.filterType);
        System.out.println("信噪比: " + gaussianResult.snr);

        // 中值滤波
        System.out.println("\n=== 中值滤波 / Median Filtering ===");
        FilterResult medianResult = TSA.filter.median(
            noisyData, 5);

        System.out.println("滤波类型: " + medianResult.filterType);
        System.out.println("信噪比: " + medianResult.snr);
    }

    private static IVector<Double> generateCleanSignal(int length) {
        // 生成清洁信号
        IVector<Double> signal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            double t = i / 10.0;
            signal.set(i, Math.sin(2 * Math.PI * t) + 0.5 * Math.sin(4 * Math.PI * t));
        }
        return signal;
    }
}
```


> **注意**：`TSA.filter.movingAverage`、`TSA.filter.median`、`TSA.filter.gaussian` 与 `TSA.filter.expSmooth` 均会把调参参数（窗口 / sigma / alpha）转发给底层滤波器——改变参数会改变输出。

### 2.3 ARIMA模型预测

`TSA.forecast.arima` 拟合 `UnifiedARIMAModel` 并返回带真实点预测与真实样本内误差指标的 `ForecastResult`。下方同时演示季节性替代方案 `TSA.forecast.holtWinters`。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class ARIMAForecastingExample {
    public static void main(String[] args) {
        // 创建示例数据
        IVector<Double> data = generateARIMASample(100);
        TimeSeriesData timeSeries = TSA.data(data, "value");

        // ARIMA(1,1,1) 调用形态
        System.out.println("=== ARIMA(1,1,1)模型预测 / ARIMA(1,1,1) Model Forecasting ===");
        ForecastResult arimaResult = TSA.forecast.arima(
            data, 1, 1, 1, 20, 0.95);

        System.out.println("预测值: " + arimaResult.forecast);
        System.out.println("置信区间下限: " + arimaResult.lowerBound);
        System.out.println("置信区间上限: " + arimaResult.upperBound);
        // 点预测与 mse/mae/mape 均为真实值。置信区间随预测步长变宽。
        System.out.println("预测步数: " + arimaResult.forecast.length());

        // 可用替代：Holt-Winters（真实点预测 + 真实误差指标）
        System.out.println("\n=== Holt-Winters 预测 / Holt-Winters Forecasting ===");
        ForecastResult hwResult = TSA.forecast.holtWinters(
            data, 0.3, 0.1, 0.1, 12, 20, 0.95);
        System.out.println("预测值: " + hwResult.forecast);
        System.out.println("均方误差: " + hwResult.mse);
        System.out.println("平均绝对误差: " + hwResult.mae);
        System.out.println("预测步数: " + hwResult.forecast.length());
    }

    private static IVector<Double> generateARIMASample(int length) {
        // 生成 ARIMA(1,1,1) 过程的示例数据
        IVector<Double> data = Linalg.zeros(length);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        // 初始化
        data.set(0, noise.get(0));

        // ARIMA(1,1,1) 过程
        for (int i = 1; i < length; i++) {
            double value = 0.7 * data.get(i-1) + noise.get(i) + 0.3 * noise.get(i-1);
            data.set(i, value);
        }

        return data;
    }
}
```


> **注意**：`TSA.forecast.arima(...)` 返回真实点预测与已填充的 `mse` / `mae` / `mape`（样本内拟合指标）。置信区间真实且随预测步长变宽。误差指标是样本内拟合值——用于在同一序列上排序候选阶数，而非作为样本外性能。

> **注意**：`TSA.forecast.auto(...)` 会让简单移动平均、指数平滑、ARIMA(1,1,1) 与线性趋势同台竞争，返回样本内 MSE 最低的候选。返回的 `getModelType()` 反映真实胜者（例如 `LINEAR_TREND` 或 `EXPONENTIAL_SMOOTHING`），不是硬编码的 ARIMA。3.1 与 3.2 节显式调用 `holtWinters` / `linearTrend` 是为了演示这些模型，并非因为 `auto` 有问题。

## 第三部分：高级应用

### 3.1 完整分析流程

完整流水线：预处理 → 分解 → 滤波 → 预测 → 诊断 → 报告。`AnalysisResult` 是**顶层**类型（`com.yishape.lab.math.timeseries.AnalysisResult`），不是 `TimeSeriesAnalyzer` 的嵌套类。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.AnalysisResult;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;

import java.util.ArrayList;
import java.util.List;

public class CompleteAnalysisWorkflowExample {
    public static void main(String[] args) {
        // 1. 创建复杂的时间序列数据
        IVector<Double> data = generateComplexTimeSeries(200);
        TimeSeriesData timeSeries = TSA.data(data, "complex_signal");

        System.out.println("=== 完整时间序列分析流程 / Complete Time Series Analysis Workflow ===");

        // 2. 数据预处理
        System.out.println("\n--- 步骤1: 数据预处理 / Step 1: Data Preprocessing ---");
        TimeSeriesData preprocessed = preprocessData(timeSeries);
        System.out.println("预处理完成，数据长度: " + preprocessed.getLength() + " / Preprocessing completed, data length: " + preprocessed.getLength());

        // 3. 时间序列分解
        System.out.println("\n--- 步骤2: 时间序列分解 / Step 2: Time Series Decomposition ---");
        DecompositionResult decomposition =
            TSA.decompose.classical(
                preprocessed.getVariable(0), 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        System.out.println("趋势成分强度: " + decomposition.trendStrength);
        System.out.println("季节性成分强度: " + decomposition.seasonalStrength);
        System.out.println("残差成分强度: " + decomposition.residualStrength);

        // 4. 滤波处理
        System.out.println("\n--- 步骤3: 滤波处理 / Step 3: Filtering ---");
        FilterResult filtering =
            TSA.filter.movingAverage(preprocessed.getVariable(0), 3);

        System.out.println("滤波类型: " + filtering.filterType);
        System.out.println("信噪比: " + filtering.snr);

        // 5. 预测分析（显式演示 Holt-Winters；TSA.forecast.auto
        //    会选出 MSE 最低的候选模型）
        System.out.println("\n--- 步骤4: 预测分析 / Step 4: Forecasting ---");
        ForecastResult forecast =
            TSA.forecast.holtWinters(filtering.filtered, 0.3, 0.1, 0.1, 12, 30, 0.95);

        System.out.println("预测步数: " + forecast.forecast.length());
        System.out.println("均方误差: " + forecast.mse);
        System.out.println("平均绝对误差: " + forecast.mae);

        // 6. 模型诊断
        System.out.println("\n--- 步骤5: 模型诊断 / Step 5: Model Diagnostics ---");
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(data, "complex_signal");
        // AnalysisResult 是顶层类型（不是 TimeSeriesAnalyzer 的嵌套类）
        AnalysisResult analysis = analyzer.quickAnalyze();

        if (analysis.diagnostics != null) {
            System.out.println("诊断完成 / Diagnostics completed");
        }

        // 7. 生成分析报告
        System.out.println("\n--- 步骤6: 生成分析报告 / Step 6: Generate Analysis Report ---");
        String report = analyzer.exportReport("text");
        System.out.println(report);
    }

    private static IVector<Double> generateComplexTimeSeries(int length) {
        // 生成包含趋势、季节性、周期性和噪声的复杂时间序列
        IVector<Double> trend = Linalg.range(length).multiplyByScalar(0.01);
        IVector<Double> seasonal = generateSeasonalComponent(length, 12);
        IVector<Double> cyclic = generateCyclicComponent(length, 50);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        return trend.add(seasonal).add(cyclic).add(noise);
    }

    private static IVector<Double> generateCyclicComponent(int length, int period) {
        IVector<Double> cyclic = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            cyclic.set(i, 0.3 * Math.sin(2 * Math.PI * i / period));
        }
        return cyclic;
    }

    private static TimeSeriesData preprocessData(TimeSeriesData timeSeries) {
        // 简化的数据预处理
        IVector<Double> data = timeSeries.getVariable(0);

        // 移除异常值（meanValue/stdValue 返回标量；mean()/std() 返回 IVector）
        double mean = data.meanValue();
        double std = data.stdValue();
        double threshold = 3.0;

        List<Double> filtered = new ArrayList<>();
        for (int i = 0; i < data.length(); i++) {
            double value = data.get(i);
            if (Math.abs(value - mean) <= threshold * std) {
                filtered.add(value);
            }
        }

        IVector<Double> cleanData = Linalg.vector(filtered.stream().mapToDouble(Double::doubleValue).toArray());
        return TimeSeriesData.of(cleanData, timeSeries.getVariableNames()[0]);
    }

    private static IVector<Double> generateSeasonalComponent(int length, int period) {
        IVector<Double> seasonal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            seasonal.set(i, Math.sin(2 * Math.PI * i / period) * 0.5);
        }
        return seasonal;
    }
}
```


> **注意**：`analyzer.exportReport("text")` 打印一份很长的双语报告，其中包含 `LocalDateTime.now()` 时间戳，因此每次运行的文本都不同。平稳性标志是正式的 ADF 单位根检验（见 1.2 节）。其余诊断（Shapiro-Wilk、Breusch-Pagan、ARCH-LM、Ljung-Box）使用库内简化 p 值近似。

### 3.2 多变量时间序列分析

用 `TSA.data(IMatrix, String[], LocalDateTime[])` 构建多列 `TimeSeriesData`，逐变量分析，然后计算相关性矩阵。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.TimeSeriesData;

import java.time.LocalDateTime;
import java.util.Map;

public class MultivariateTimeSeriesExample {
    public static void main(String[] args) {
        // 创建多变量时间序列数据
        int length = 100;
        String[] columnNames = {"temperature", "humidity", "pressure"};
        IMatrix<Double> data = Linalg.randn(length, 3);

        // 添加相关性
        for (int i = 1; i < length; i++) {
            data.set(i, 0, data.get(i-1, 0) * 0.8 + data.get(i, 0) * 0.2); // 第一列
            data.set(i, 1, data.get(i-1, 1) * 0.6 + data.get(i, 1) * 0.4); // 第二列
            data.set(i, 2, data.get(i-1, 2) * 0.7 + data.get(i, 2) * 0.3); // 第三列
        }

        LocalDateTime[] timestamps = generateTimestamps(length);
        TimeSeriesData multiTimeSeries = TSA.data(data, columnNames, timestamps);

        System.out.println("=== 多变量时间序列分析 / Multivariate Time Series Analysis ===");
        System.out.println("数据形状: " + multiTimeSeries.getLength() + " x " + multiTimeSeries.getNumVariables());

        // 分析每个变量
        for (String columnName : columnNames) {
            System.out.println("\n--- 分析变量: " + columnName + " / Analyzing Variable: " + columnName + " ---");

            // 单变量分析
            IVector<Double> variable = multiTimeSeries.getVariable(columnName);
            TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(variable, columnName);

            // 基本统计
            Map<String, Object> stats = analyzer.getDataStatistics();
            System.out.println("均值: " + stats.get("mean"));
            System.out.println("标准差: " + stats.get("std"));
            System.out.println("是否平稳: " + stats.get("isStationary"));

            // 趋势分析
            Map<String, Object> trend = analyzer.getTrendAnalysis();
            System.out.println("趋势强度: " + trend.get("strength"));

            // 季节性分析
            Map<String, Object> seasonal = analyzer.getSeasonalAnalysis(12);
            System.out.println("季节性强度: " + seasonal.get("strength"));
            System.out.println("是否有季节性: " + seasonal.get("hasSeasonality"));

            // 预测（显式演示线性趋势；TSA.forecast.auto
            // 会选出 MSE 最低的候选模型）
            ForecastResult forecast =
                TSA.forecast.linearTrend(variable, 10, 0.95);
            System.out.println("预测MSE: " + forecast.mse);
        }

        // 变量间相关性分析
        System.out.println("\n--- 变量间相关性分析 / Inter-variable Correlation Analysis ---");
        IMatrix<Double> correlationMatrix = calculateCorrelationMatrix(multiTimeSeries);
        System.out.println("相关性矩阵: / Correlation Matrix:");
        for (int i = 0; i < columnNames.length; i++) {
            for (int j = 0; j < columnNames.length; j++) {
                System.out.printf("%.3f ", correlationMatrix.get(i, j));
            }
            System.out.println();
        }
    }

    private static IMatrix<Double> calculateCorrelationMatrix(TimeSeriesData timeSeries) {
        int numVars = timeSeries.getNumVariables();
        IMatrix<Double> correlation = Linalg.zeros(numVars, numVars);

        for (int i = 0; i < numVars; i++) {
            for (int j = 0; j < numVars; j++) {
                IVector<Double> var1 = timeSeries.getVariable(i);
                IVector<Double> var2 = timeSeries.getVariable(j);

                double correlationValue = calculateCorrelation(var1, var2);
                correlation.set(i, j, correlationValue);
            }
        }

        return correlation;
    }

    private static double calculateCorrelation(IVector<Double> x, IVector<Double> y) {
        double meanX = x.meanValue();
        double meanY = y.meanValue();

        double numerator = 0.0;
        double sumXSquared = 0.0;
        double sumYSquared = 0.0;

        for (int i = 0; i < x.length(); i++) {
            double dx = x.get(i) - meanX;
            double dy = y.get(i) - meanY;
            numerator += dx * dy;
            sumXSquared += dx * dx;
            sumYSquared += dy * dy;
        }

        double denominator = Math.sqrt(sumXSquared * sumYSquared);
        return denominator == 0 ? 0 : numerator / denominator;
    }

    private static LocalDateTime[] generateTimestamps(int length) {
        LocalDateTime[] timestamps = new LocalDateTime[length];
        LocalDateTime startTime = LocalDateTime.now().minusDays(length);
        for (int i = 0; i < length; i++) {
            timestamps[i] = startTime.plusDays(i);
        }
        return timestamps;
    }
}
```


> **注意**：上文逐变量的预测 MSE 来自 `TSA.forecast.linearTrend`，其样本内拟合 MSE 是真实值且逐次运行变化（该合成数据上 90 个样本约跨越 ≈ 0.05–0.38）。另请注意本文档通篇使用的控制台标签约定：示例打印的展示性标签（本 MSE 标签，以及别处的统计、趋势与强度标签）随文档树语言呈现——本树为英文，中文树为中文。承载数据的字面量（数字、标识符、作为数据的列名）在两树中保持一致。

### 3.3 高级滤波和分解技术

频域滤波（高通、自适应）以及 X-13ARIMA-SEATS、STL 与小波分解。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class AdvancedFilteringDecompositionExample {
    public static void main(String[] args) {
        // 创建复杂信号
        IVector<Double> data = generateComplexSignal(200);
        TimeSeriesData timeSeries = TSA.data(data, "complex_signal");

        System.out.println("=== 高级滤波和分解技术 / Advanced Filtering and Decomposition Techniques ===");

        // 频域滤波
        System.out.println("\n--- 频域滤波 / Frequency Domain Filtering ---");

        // 高通滤波（在 DEFAULT_SR=1.0、阶数 4 时该截止频率附近稳定）
        FilterResult hpResult = TSA.filter.highPass(
            data, 0.01, 4);
        System.out.println("高通滤波信噪比: " + hpResult.snr);

        // 自适应滤波
        FilterResult adaptiveResult = TSA.filter.adaptive(
            data, 0.1);
        System.out.println("自适应滤波信噪比: " + adaptiveResult.snr);

        // 高级分解技术
        System.out.println("\n--- 高级分解技术 / Advanced Decomposition Techniques ---");

        // X-13ARIMA-SEATS 分解
        DecompositionResult x13Result =
            TSA.decompose.x13(data, 12);
        System.out.println("X-13ARIMA-SEATS - 趋势强度: " + x13Result.trendStrength);
        System.out.println("X-13ARIMA-SEATS - 季节性强度: " + x13Result.seasonalStrength);

        // STL 分解
        DecompositionResult stlResult =
            TSA.decompose.stl(data, 12, 7, 21);
        System.out.println("STL - 趋势强度: " + stlResult.trendStrength);
        System.out.println("STL - 季节性强度: " + stlResult.seasonalStrength);

        // 小波分解会应用指定的小波基；waveletType 与 levels 都会影响结果。
        // 此处仅为覆盖演示；真正的分解请使用上文的 STL 或经典分解。
        DecompositionResult waveletResult =
            TSA.decompose.wavelet(data, "db4", 4);
        System.out.println("小波分解 - 趋势强度: " + waveletResult.trendStrength);
        System.out.println("小波分解 - 季节性强度: " + waveletResult.seasonalStrength);
    }

    private static IVector<Double> generateComplexSignal(int length) {
        // 生成包含多个频率成分的复杂信号
        IVector<Double> signal = Linalg.zeros(length);

        for (int i = 0; i < length; i++) {
            double t = i / 10.0;
            double value = 0.0;

            // 低频成分
            value += Math.sin(2 * Math.PI * t / 20);

            // 中频成分
            value += 0.5 * Math.sin(2 * Math.PI * t / 5);

            // 高频成分
            value += 0.2 * Math.sin(2 * Math.PI * t / 1);

            // 噪声
            value += 0.1 * (Math.random() - 0.5);

            signal.set(i, value);
        }

        return signal;
    }
}
```


> **注意**：`TSA.filter.lowPass(data, cutoff, order)`、`highPass` 与 `bandPass` 在 `DEFAULT_SR=1.0` 下是稳定的 Butterworth 设计。在上文 200 采样点多音信号、阶数 4 上，8 次噪声抽样的 max|y| 在截止 0.01/0.05/0.1 时（lowPass）落在 0.99–1.59 区间，（highPass）落在 0.23–1.89 区间，`bandPass(0.1, 0.3, 4)` 约为 0.17——所有测试截止频率均无发散。截止频率按 `DEFAULT_SR=1.0` 归一化；若采样率不同，请相应缩放截止频率。

> **注意**：`TSA.decompose.wavelet(data, waveletType, levels)` 执行真正的离散小波分解。`waveletType` 选择小波基（`"haar"`、`"db1"`..`"db10"`；未知名字抛出 `IllegalArgumentException`），`levels` 设置分解深度——两个参数都会改变趋势/季节/残差强度分数。趋势由近似系数重构（并非原始输入）。需要经典季节分解时，`TSA.decompose.stl(...)`、`classical(...)` 与 `x13(...)` 仍然可用。

## 辅助方法

辅助方法参考实现。上文每个完整示例都在自己的类中私有保留了所需的辅助方法——`generateSeasonalComponent` 以私有形式出现在 1.2、2.1 与 3.1 节。下方的 `List<LocalDateTime>` 时间戳构造器仅作转换参考：3.2 节直接使用 `LocalDateTime[]` 变体，因为 `TSA.data(...)` 接受数组（如需从 `List` 转换，请用 `timestamps.toArray(new LocalDateTime[0])`）。

```java
// 生成时间戳的辅助方法（TSA.data 接受 LocalDateTime[]——
// 需要时用 timestamps.toArray(new LocalDateTime[0]) 转换）
private static List<LocalDateTime> generateTimestamps(int length) {
    List<LocalDateTime> timestamps = new ArrayList<>();
    LocalDateTime startTime = LocalDateTime.now().minusDays(length);
    for (int i = 0; i < length; i++) {
        timestamps.add(startTime.plusDays(i));
    }
    return timestamps;
}

// 生成季节性成分的辅助方法
private static IVector<Double> generateSeasonalComponent(int length, int period) {
    IVector<Double> seasonal = Linalg.zeros(length);
    for (int i = 0; i < length; i++) {
        seasonal.set(i, Math.sin(2 * Math.PI * i / period) * 0.5);
    }
    return seasonal;
}
```


## 相关文档

- [Time-Series-Analysis](../Time-Series-Analysis.md) — `TSA` 门面主题指南
- [Signal-Processing-Examples](Signal-Processing-Examples.md) — 信号生成、滤波与频谱分析
- [Signal-Processing](../Signal-Processing.md) — `Signals` 门面主题指南
