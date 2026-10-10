# 时间序列分析

[English](../en/Time-Series-Analysis.md) | **简体中文**

通过 `TSA` 门面完成时间序列分析——数据准备、预测、滤波、分解与可视化，
并内置 Levinson-Durbin 求解器用于自回归系数估计。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
  - [TSA 类](#tsa-类)
  - [TimeSeriesData 类](#timeseriesdata-类)
  - [TimeSeriesAnalyzer 类](#timeseriesanalyzer-类)
  - [TimeSeriesForecasting 类](#timeseriesforecasting-类)
  - [TimeSeriesFiltering 类](#timeseriesfiltering-类)
  - [TimeSeriesDecomposition 类](#timeseriesdecomposition-类)
- [主要功能](#主要功能)
  - [1. 时间序列数据管理](#1-时间序列数据管理)
  - [2. 时间序列分析](#2-时间序列分析)
  - [3. 时间序列预测](#3-时间序列预测)
  - [4. 时间序列滤波](#4-时间序列滤波)
  - [5. 时间序列分解](#5-时间序列分解)
  - [6. Levinson-Durbin 求解器](#6-levinson-durbin-求解器)
  - [7. 时间序列可视化](#7-时间序列可视化)
- [使用示例](#使用示例)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [与 Python 库功能对照表](#与-python-库功能对照表)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`math.timeseries` 包提供了完整的时间序列分析功能，包括数据预处理、模型选择、
预测、滤波、分解和可视化等。该模块整合了项目现有的 `linalg`、`stats` 和 `signal`
包的功能，为时间序列分析提供统一、高效的解决方案。

## 快速上手

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class TimeSeriesQuickStart {
    public static void main(String[] args) {
        // 用 TSA.data 工厂 + Linalg 创建时间序列
        IVector<Double> temperature = Linalg.randn(100); // 模拟温度数据
        TimeSeriesData ts = TSA.data(temperature, "temperature");
        System.out.println("序列长度: " + ts.getLength()); // 100

        // 简单移动平均预测（默认 95% 置信度）
        ForecastResult sma = TSA.forecast.movingAverage(temperature, 5, 10);
        System.out.println("MA 预测值: " + sma.forecast.get(0)); // 未来第 1 步预测

        // 指数平滑预测
        ForecastResult es = TSA.forecast.expSmooth(temperature, 0.3, 10);

        // 线性回归趋势
        ForecastResult lr = TSA.forecast.linearTrend(temperature, 10);

        // 序列分解（趋势 + 季节 + 残差）
        DecompositionResult decomp = TSA.decompose.stl(temperature, 12, 7, 21);
        IVector<Double> trend = decomp.trend;       // 趋势成分
        IVector<Double> seasonal = decomp.seasonal; // 季节成分

        // 滤波去噪：截止频率 0.4，阶数 4
        FilterResult filtered = TSA.filter.lowPass(temperature, 0.4, 4);
    }
}
```

## 核心类

### TSA 类

统一时间序列分析入口类。通过 `TSA.data()` 创建数据，
通过 `TSA.forecast` / `TSA.filter` / `TSA.decompose` / `TSA.cointegrate` /
`TSA.plot` 子门面调用分析功能。

### TimeSeriesData 类

时间序列数据容器类，支持单变量和多变量时间序列，提供基本的数据操作和访问方法。

#### TimeSeriesData 构造方法

TimeSeriesData 提供了多种创建时间序列数据的方式：

1. `of(IVector<Double> data, String name)` — 通过数据向量和名称创建单变量时间序列
2. `of(IVector<Double> data, String name, double frequency)` — 通过数据向量、
   名称和频率创建单变量时间序列
3. `of(IVector<Double> data, double samplingRate, String name, LocalDateTime startTime)` —
   通过数据向量、采样率、名称和开始时间创建单变量时间序列
4. `of(LocalDateTime[] timestamps, double[] values, String name)` — 通过时间戳数组、
   值数组和名称创建单变量时间序列
5. `of(LocalDateTime[] timestamps, double[][] data, String[] variableNames)` —
   通过时间戳数组、数据矩阵和变量名数组创建多变量时间序列

#### TimeSeriesData 静态工厂方法

TimeSeriesData 还提供了一些便捷的静态工厂方法：

1. `sample(int length, String name)` — 创建指定长度的示例时间序列
2. `sineWave(int length, double frequency, String name)` — 创建正弦波时间序列
3. `of(IVector<Double> data, double samplingRate, String name, LocalDateTime startTime)` —
   通过数据向量、采样率、名称和开始时间创建

#### TimeSeriesData 静态工厂方法汇总

创建时间序列推荐使用 `TSA.data()` 或 `TimeSeriesData.of()` 静态工厂方法：

```java
// 从 IVector 创建
TimeSeriesData ts1 = TSA.data(values, "temperature");

// 从 double[] 创建
TimeSeriesData ts2 = TSA.data(new double[]{1.0, 2.0, 3.0}, "price");

// 带时间戳
TimeSeriesData ts3 = TSA.data(values, "price", timestamps);

// 直接使用 TimeSeriesData.of()
TimeSeriesData ts4 = TimeSeriesData.of(values, 1.0, "temperature", LocalDateTime.now());
```

### TimeSeriesAnalyzer 类

统一时间序列分析工具类，提供完整的时间序列分析功能，包括数据预处理、
模型选择、预测、诊断等。

### TimeSeriesForecasting 类

时间序列预测类，提供多种预测方法，包括 ARIMA 模型、指数平滑、线性回归预测等。
推荐通过 `TSA.forecast` 子门面调用，而非直接使用本类。

### TimeSeriesFiltering 类

时间序列滤波类，提供多种滤波方法，包括移动平均、指数平滑、高斯滤波、中值滤波等。
推荐通过 `TSA.filter` 子门面调用，而非直接使用本类。

### TimeSeriesDecomposition 类

时间序列分解类，提供时间序列分解功能，包括趋势、季节性、周期性成分的分离。
推荐通过 `TSA.decompose` 子门面调用，而非直接使用本类。

## 主要功能

### 1. 时间序列数据管理

#### 1.1 创建时间序列数据

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;

// 使用 TSA.data 工厂创建（类似 Linalg.vector 模式）
IVector<Double> values = Linalg.randn(100);
TimeSeriesData timeSeries1 = TSA.data(values, "temperature");

// 使用 TimeSeriesData 静态工厂方法
TimeSeriesData timeSeries2 = TimeSeriesData.of(values, "temperature2");
TimeSeriesData timeSeries3 = TimeSeriesData.of(values, 1.0, "temperature3", LocalDateTime.now());

// 创建多变量时间序列
String[] columnNames = {"temperature", "humidity", "pressure"};
double[][] multiData = Linalg.randn(100, 3).toDoubleArray();
LocalDateTime[] timestamps = generateTimestamps(100);
TimeSeriesData multiTimeSeries = TimeSeriesData.of(timestamps, multiData, columnNames);

// 创建示例时间序列
TimeSeriesData sampleSeries = TimeSeriesData.sample(100, "sample");
TimeSeriesData sineWave = TimeSeriesData.sineWave(100, 2.0, "sine");
```

#### 1.2 数据访问和操作

```java
// 获取基本属性
int length = timeSeries1.getLength();
int numVariables = timeSeries1.getNumVariables();
double samplingRate = timeSeries1.getSamplingRate();
boolean isUnivariate = timeSeries1.isUnivariate();
boolean isMultivariate = timeSeries1.isMultivariate();

// 获取变量数据
IVector<Double> temperature = timeSeries1.getVariable(0);
IVector<Double> humidity = multiTimeSeries.getVariable("humidity");

// 获取变量索引
int tempIndex = timeSeries1.getVariableIndex("temperature");

// 获取时间范围
LocalDateTime[] timeRange = timeSeries1.getTimeRange();
double timeInterval = timeSeries1.getTimeInterval();

// 切片操作
TimeSeriesData sliced = timeSeries1.slice(10, 50);
TimeSeriesData timeRangeSliced = timeSeries1.slice(
    timeRange[0].plusSeconds(10),
    timeRange[0].plusSeconds(50)
);

// 重采样
TimeSeriesData resampled = timeSeries1.resample(0.5); // 降低采样率到 0.5 Hz

// 添加噪声
TimeSeriesData noisy = timeSeries1.addNoise(0.1);

// 转换为单变量时间序列
TimeSeriesData univariate = timeSeries1.toUnivariate("temperature");

// 合并时间序列
TimeSeriesData merged = timeSeries1.merge(timeSeries2, "merged_series");

// 标准化
TimeSeriesData normalized = timeSeries1.normalize();

// 移动窗口操作
TimeSeriesData windowed = timeSeries1.movingWindow(10, vector -> vector.meanValue());

// 获取统计信息
IMatrix<Double> stats = timeSeries1.getStatistics();

// 转换为数组格式
Tuple2<double[], double[][]> arrays = timeSeries1.toDoubleArrays();
```

#### 1.3 多变量时间序列创建

```java
// 创建多变量时间序列
String[] varNames = {"var1", "var2", "var3"};
IMatrix<Double> multiData = Linalg.randn(1000, 3);
LocalDateTime[] timestamps = generateTimestamps(1000);
TimeSeriesData multiTs = new TimeSeriesData(
    multiData, varNames, Arrays.asList(timestamps));

// 或使用矩阵工厂: TimeSeriesData.of(timestamps, multiData.toDoubleArray(), varNames)

// 简单单变量创建
TimeSeriesData simpleSeries = TSA.data(new double[]{1.0, 2.0, 3.0, 4.0, 5.0}, "simple_series");
```

### 2. 时间序列分析

#### 2.1 统一分析器

```java
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.AnalysisResult;

// 创建分析器
TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(values, "temperature");

// 快速分析
AnalysisResult result = analyzer.quickAnalyze();

// 自定义分析配置
TimeSeriesAnalyzer.AnalysisConfig config = new TimeSeriesAnalyzer.AnalysisConfig.Builder()
    .setForecastSteps(20)
    .setConfidenceLevel(0.95)
    .setPerformDiagnostics(true)
    .setAutoPreprocess(true)
    .build();

AnalysisResult customResult = analyzer.analyze(config);

// 获取分析结果
ITimeSeriesModel bestModel = result.bestModel;
ITimeSeriesForecastResult forecast = result.forecast;
ITimeSeriesDiagnostics diagnostics = result.diagnostics;
String summary = result.summary;
```

#### 2.2 数据统计和特征分析

```java
// 获取数据统计信息
Map<String, Object> stats = analyzer.getDataStatistics();
System.out.println("数据长度: " + stats.get("length"));
System.out.println("均值: " + stats.get("mean"));
System.out.println("标准差: " + stats.get("std"));
System.out.println("是否平稳: " + stats.get("isStationary"));

// 趋势分析
Map<String, Object> trend = analyzer.getTrendAnalysis();
System.out.println("趋势斜率: " + trend.get("slope"));
System.out.println("趋势强度: " + trend.get("strength"));
System.out.println("R²值: " + trend.get("rSquared"));

// 季节性分析
Map<String, Object> seasonal = analyzer.getSeasonalAnalysis(12); // 12 个月周期
System.out.println("季节性强度: " + seasonal.get("strength"));
System.out.println("是否有季节性: " + seasonal.get("hasSeasonality"));
```

### 3. 时间序列预测

#### 算法原理

时间序列预测的核心思想是：**利用数据的时间依赖性，用历史数据推断未来**。

**三种时间序列成分**：

- **趋势（T）**：长期方向（上升、下降、平稳）
- **季节性（S）**：固定周期的波动（如每年夏天销量上升）
- **残差（R）**：无法解释的随机波动

一个加法模型：`Y(t) = T(t) + S(t) + R(t)` 或乘法模型 `Y(t) = T(t) × S(t) × R(t)`。

**ARIMA 的直观理解**：

- **AR（自回归）**：用过去 p 个值预测当前值
- **I（差分）**：让不平稳序列变平稳
- **MA（滑动平均）**：用过去 q 个预测误差调整

Holt-Winters 是 ARIMA 的季节性扩展，加入了：
- 平滑水平 α、平滑趋势 β、平滑季节 γ（均在 0~1 之间，越接近 0 越重视历史）

**选型建议**：

| 数据特征 | 推荐方法 |
|---------|---------|
| 无趋势、无季节（随机波动）| 简单均值或白噪声 |
| 有趋势、无季节 | Holt 线性指数平滑 |
| 有趋势、有季节 | Holt-Winters |
| 有自相关（AR 性质明显）| ARIMA |
| 数据量小、特征复杂 | 机器学习（ML 回归）|

#### 3.1 简单预测方法

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.ForecastResult;

// 简单移动平均预测
ForecastResult smaResult = TSA.forecast.movingAverage(
    timeSeries.getVariable("temperature"), 5, 10);

// 指数平滑预测
ForecastResult esResult = TSA.forecast.expSmooth(
    timeSeries.getVariable("temperature"), 0.3, 10);

// 线性回归预测
ForecastResult lrResult = TSA.forecast.linearTrend(
    timeSeries.getVariable("temperature"), 10);
```

#### 3.2 高级预测方法

```java
// ARIMA 模型预测
ForecastResult arimaResult = TSA.forecast.arima(
    timeSeries.getVariable("temperature"), 1, 1, 1, 10);

// 季节性预测
ForecastResult seasonalResult = TSA.forecast.seasonal(
    timeSeries.getVariable("temperature"), 12, 10);

// Holt-Winters 预测
ForecastResult hwResult = TSA.forecast.holtWinters(
    timeSeries.getVariable(0), 0.3, 0.1, 0.1, 12, 10);  // 参数: data, alpha, beta, gamma, period, steps

// GARCH 预测
ForecastResult garchResult = TSA.forecast.garch(
    timeSeries.getVariable("temperature"), 1, 1, 10);

// 状态空间预测在当前 HEAD 上不可用——见下方说明。
// 可用替代方案（ARIMA）：
ForecastResult ssResult = TSA.forecast.arima(
    timeSeries.getVariable("temperature"), 1, 0, 1, 10);

// 自动模型选择预测
ForecastResult autoResult = TSA.forecast.auto(
    timeSeries.getVariable("temperature"), 10);
```

> **警告**：`TSA.forecast.stateSpace(data, sigmaEta, sigmaZeta, sigmaEpsilon, steps)`
> 在当前 HEAD 上会失败，抛出 `IllegalStateException: "必须先运行Kalman滤波"`。
> 原因：`StateSpaceModel.runKalmanFilter()` 把滤波输出保存在局部列表中，
> 从未写入 `forecast()` 读取的实例字段，因此该检查总是触发。
> 请改用 `TSA.forecast.arima(...)` 或 `TSA.forecast.holtWinters(...)`
> （两者均见上文）。

#### 3.3 预测结果分析

```java
// 获取预测结果
IVector<Double> forecast = result.forecast;
IVector<Double> lowerBound = result.lowerBound;
IVector<Double> upperBound = result.upperBound;

// 获取误差指标
double mse = result.mse;
double mae = result.mae;
double mape = result.mape;

// 获取模型信息
String modelType = result.modelType;
double confidenceLevel = result.confidenceLevel;

System.out.println("预测值: " + forecast);
System.out.println("置信区间: [" + lowerBound + ", " + upperBound + "]");
System.out.println("均方误差: " + mse);
System.out.println("平均绝对误差: " + mae);
System.out.println("平均绝对百分比误差: " + mape + "%");
```

### 4. 时间序列滤波

#### 4.1 基础滤波方法

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.FilterResult;

// 移动平均滤波
FilterResult maResult = TSA.filter.movingAverage(
    timeSeries.getVariable("temperature"), 5);

// 指数平滑滤波
FilterResult esResult = TSA.filter.expSmooth(
    timeSeries.getVariable("temperature"), 0.3);

// 高斯滤波
FilterResult gaussianResult = TSA.filter.gaussian(
    timeSeries.getVariable("temperature"), 1.0);

// 中值滤波
FilterResult medianResult = TSA.filter.median(
    timeSeries.getVariable("temperature"), 5);
```

#### 4.2 频域滤波方法

```java
// 低通滤波
FilterResult lpResult = TSA.filter.lowPass(
    timeSeries.getVariable("temperature"), 0.1, 4);

// 高通滤波
FilterResult hpResult = TSA.filter.highPass(
    timeSeries.getVariable("temperature"), 0.01, 4);

// 带通滤波在当前 HEAD 上不可用——见下方说明。
// 可用替代方案为上方的 lowPass / highPass 调用。

// 自适应滤波
FilterResult adaptiveResult = TSA.filter.adaptive(
    timeSeries.getVariable("temperature"), 0.1);
```

> **警告**：`TSA.filter.bandPass(data, lowFreq, highFreq, order)` 在当前 HEAD 上
> 会失败，抛出 `RuntimeException: Failed to apply bandpass filter`
> （原因：`BandpassFilter` 以截止频率 1.0 构造 Butterworth 原型，
> 未通过 `(0, 1)` 归一化截止频率检查）。请改用 `TSA.filter.lowPass(...)`
> 或 `TSA.filter.highPass(...)`（两者均见上文）。

#### 4.3 滤波结果分析

```java
// 获取滤波结果
IVector<Double> filtered = result.filtered;
IVector<Double> noise = result.noise;
double snr = result.snr;
String filterType = result.filterType;

System.out.println("滤波类型: " + filterType);
System.out.println("信噪比: " + snr);
System.out.println("滤波后数据长度: " + filtered.length());
System.out.println("噪声数据长度: " + noise.length());
```

### 5. 时间序列分解

#### 5.1 经典分解方法

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;

// 经典分解（加法模型）
DecompositionResult classicResult =
    TSA.decompose.classical(
        timeSeries.getVariable("temperature"), 12,
        TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

// 经典分解（乘法模型）
DecompositionResult multiplicativeResult =
    TSA.decompose.classical(
        timeSeries.getVariable("temperature"), 12,
        TimeSeriesDecomposition.DecompositionModel.MULTIPLICATIVE);
```

#### 5.2 高级分解方法

```java
// X-13ARIMA-SEATS 分解
DecompositionResult x13Result =
    TSA.decompose.x13(timeSeries.getVariable("temperature"), 12);

// STL 分解
DecompositionResult stlResult =
    TSA.decompose.stl(timeSeries.getVariable("temperature"), 12, 7, 21);

// 小波分解
DecompositionResult waveletResult =
    TSA.decompose.wavelet(timeSeries.getVariable("temperature"), "db4", 4);
```

#### 5.3 分解结果分析

```java
// 获取分解结果
IVector<Double> trend = result.trend;
IVector<Double> seasonal = result.seasonal;
IVector<Double> residual = result.residual;
IVector<Double> original = result.original;

// 获取成分强度
double trendStrength = result.trendStrength;
double seasonalStrength = result.seasonalStrength;
double residualStrength = result.residualStrength;

System.out.println("趋势成分强度: " + trendStrength);
System.out.println("季节性成分强度: " + seasonalStrength);
System.out.println("残差成分强度: " + residualStrength);
System.out.println("分解模型: " + result.model);
System.out.println("季节周期: " + result.period);
```

### 6. Levinson-Durbin 求解器

#### 算法原理

Levinson-Durbin 递归是一种 O(n²) 算法，用于求解 Toeplitz 线性系统和 Yule-Walker
方程。它利用 Toeplitz 矩阵的位移不变性，递归地构建解向量和自回归系数。

#### 6.1 Yule-Walker 方程

```java
import com.yishape.lab.math.timeseries.solver.LevinsonDurbinSolver;

// 从自相关函数估计 AR(p) 系数
double[] r = {1.0, 0.8, 0.5, 0.3};  // r[0], r[1], ..., r[p]
int p = 3;                            // AR 阶数

// 快速求解（仅返回 AR 系数 + 噪声方差）
IVector<Double> arCoeffs = LevinsonDurbinSolver.solveYuleWalker(r, p);

// 详细求解（含反射系数、AIC 准则）
LevinsonDurbinSolver.YuleWalkerResult result =
    LevinsonDurbinSolver.solveYuleWalkerDetailed(r, p);

double[] ar = result.arCoefficients().toDoubleArray();          // [a1, ..., ap]
double noiseVar = result.noiseVariance();                       // 噪声方差
double[] refl = result.reflectionCoefficients().toDoubleArray(); // 反射系数
double[] aic = result.aic();                                    // 各阶 AIC
```

**反射系数的含义**：第 k 个反射系数等于 PACF(k)，用于判断 AR 模型阶数（PACF 截尾性质）。

**AIC 准则**：AIC(k) = log(E_k) + 2k/(N-1)，最小值对应的 k 为最优 AR 阶数。
此处 N 为自相关输入 `r` 的长度（滞后阶数代理），并非样本量。

#### 6.2 通用 Toeplitz 系统求解

```java
// 对称 Toeplitz 系统 T x = b
double[] column = {5, 2, 1, 0.5};  // T[i][j] = column[|i-j|]
double[] b = {10, 8, 6, 4};
IVector<Double> x = LevinsonDurbinSolver.solve(column, b);

// 使用 IMatrix 接口（自动提取第一列）
IMatrix<Double> T = Linalg.toeplitz(column);
IVector<Double> x2 = LevinsonDurbinSolver.solve(T, Linalg.vector(b));
```

Durbin 递归复杂度 O(n²)，远优于稠密 LU 的 O(n³)。

#### 6.3 PACF 计算集成

`TimeSeriesUtils.calculatePartialAutocorrelation()` 内部使用 Levinson-Durbin
算法计算偏自相关函数：

```java
IVector<Double> pacf = TimeSeriesUtils.calculatePartialAutocorrelation(data, maxLag);
// pacf[k] = 第 k 阶反射系数（k = 0 固定为 1.0）
```

### 7. 时间序列可视化

#### 7.1 基础图表

```java
import com.yishape.lab.math.timeseries.TSA;

// 时间序列线图
IPlot plot1 = TSA.plot.plotTimeSeries(timeSeries, "Temperature Over Time");

// 多变量时间序列图
IPlot plot2 = TSA.plot.plotMultivariateTimeSeries(multiTimeSeries, "Environmental Data");

// 预测结果图
IPlot plot3 = TSA.plot.plotForecasting(timeSeries, 20, "Temperature Forecast");

// 分解结果图
IPlot plot4 = TSA.plot.plotSeasonalDecomposition(timeSeries, 12, "Temperature Decomposition");
```

#### 7.2 高级图表

```java
// 自相关函数图
IPlot plot5 = TSA.plot.plotAutocorrelation(timeSeries, 20, "ACF Plot");

// 偏自相关函数图
IPlot plot6 = TSA.plot.plotPartialAutocorrelation(timeSeries, 20, "PACF Plot");

// 功率谱密度图在当前 HEAD 上不可用——见下方说明。
// 可用替代方案（幅度谱）：
IPlot plot7 = Signals.plot.plotSpectrum(
    timeSeries.getVariable(0), timeSeries.getSamplingRate(), "Spectrum Plot");

// 小波变换图
IPlot plot8 = Signals.plot.plotWaveletCoefficients(
    timeSeries.getVariable(0), "DAUBECHIES", 4, "Wavelet Transform");

// 时间序列统计图
IPlot plot9 = TSA.plot.plotTimeSeriesStatistics(timeSeries, "Statistics");
```

> **警告**：`Signals.plot.plotPowerSpectralDensity(...)` 在当前 HEAD 上会失败，
> 抛出 `RuntimeException: Failed to calculate power spectral density`
> （原因：`SpectrumAnalyzer.analyzePowerSpectrum` 返回裸 `IVector`，
> 而 `AnalyzeWrapper.powerSpectralDensity` 将其强制转换为 `Tuple2`）。
> 请改用 `Signals.plot.plotSpectrum(...)`（见上文）或 `Signals.analyze.spectrum()`。
>
> 注意：`Signals.plot.plotWaveletCoefficients(...)` 接受 `WaveletType` 枚举名
> （`HAAR`、`DAUBECHIES`、`COIFLETS`、`BIORTHOGONAL`、`MORLET`、
> `MEXICAN_HAT`、`GAUSSIAN`），而非 `"db4"` 这类 Daubechies 抽头数记法。
> `TSA.decompose.wavelet(...)` 接受 `"db4"`（见 5.2 节）。

## 使用示例

### 完整分析流程

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;
import java.util.List;

public class CompleteTimeSeriesAnalysis {
    public static void main(String[] args) {
        // 1. 创建时间序列数据
        IVector<Double> data = generateSampleData();
        TimeSeriesData timeSeries = TSA.data(data, "temperature");

        // 2. 数据预处理
        TimeSeriesData preprocessed = timeSeries.normalize();

        // 3. 时间序列分解
        IVector<Double> y = preprocessed.getVariable("temperature");
        DecompositionResult decomposition =
            TSA.decompose.classical(y, 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        // 4. 滤波处理
        FilterResult filtering = TSA.filter.movingAverage(y, 3);

        // 5. 预测分析
        ForecastResult forecast = TSA.forecast.auto(y, 20);

        // 6. 结果可视化
        List<IPlot> dashboard = TSA.plot.createTimeSeriesDashboard(timeSeries, "Complete Analysis");

        // 7. 生成分析报告
        System.out.println("趋势强度: " + decomposition.trendStrength);
        System.out.println("预测步数: " + forecast.forecast.length());
        System.out.println("滤波信噪比: " + filtering.snr);
    }

    private static IVector<Double> generateSampleData() {
        // 生成包含趋势、季节性和噪声的示例数据
        return Linalg.randn(100).multiplyByScalar(0.1)
            .add(Linalg.range(100).multiplyByScalar(0.01))
            .add(generateSeasonalComponent(100, 12));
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

### 多变量时间序列分析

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

public class MultivariateTimeSeriesAnalysis {
    public static void main(String[] args) {
        // 创建多变量时间序列数据
        int length = 100;
        String[] columnNames = {"temperature", "humidity", "pressure"};
        IMatrix<Double> data = Linalg.randn(length, 3);

        // 添加相关性
        for (int i = 1; i < length; i++) {
            data.set(i, 0, data.get(i-1, 0) * 0.8 + data.get(i, 0) * 0.2); // temperature
            data.set(i, 1, data.get(i-1, 1) * 0.6 + data.get(i, 1) * 0.4); // humidity
            data.set(i, 2, data.get(i-1, 2) * 0.7 + data.get(i, 2) * 0.3); // pressure
        }

        LocalDateTime[] timestamps = generateTimestamps(length);
        TimeSeriesData multiTimeSeries = TimeSeriesData.of(timestamps, data.toDoubleArray(), columnNames);

        System.out.println("=== 多变量时间序列分析 ===");
        System.out.println("数据形状: " + multiTimeSeries.getLength() + " x " + multiTimeSeries.getNumVariables());

        // 分析每个变量
        for (String columnName : columnNames) {
            System.out.println("\n--- 分析变量: " + columnName + " ---");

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

            // 预测
            ForecastResult forecast =
                TSA.forecast.auto(multiTimeSeries.getVariable(columnName), 10);
            System.out.println("预测MSE: " + forecast.mse);
        }

        // 变量间相关性分析
        System.out.println("\n--- 变量间相关性分析 ---");
        IMatrix<Double> correlationMatrix = calculateCorrelationMatrix(multiTimeSeries);
        System.out.println("相关性矩阵:");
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

## 性能特性

### 计算效率

- 高效的向量化操作
- 优化的算法实现
- 内存友好的数据结构
- 向量化的核心运算

### 数值稳定性

- 稳定的数值算法
- 边界情况处理
- 精度控制
- 异常处理

### 扩展性

- 模块化设计
- 接口抽象
- 插件式架构
- 自定义模型支持

## 注意事项

1. **数据质量**：确保输入数据的质量和完整性
2. **参数选择**：根据数据特性选择合适的参数
3. **模型验证**：使用交叉验证等方法验证模型性能
4. **内存管理**：对于大规模数据，注意内存使用
5. **异常处理**：适当处理可能的异常情况

## 与 Python 库功能对照表

与常见 Python 库的功能映射（移植参考；不表示依赖关系）。

| 功能类别 | yishape-math | Python 库 | 说明 |
|---------|-------------|-------------------|------|
| **数据管理** | | | |
| 时间序列数据类 | `TimeSeriesData` | `pandas.Series`, `pandas.DataFrame` | 时间序列数据容器 |
| 数据切片 | `TimeSeriesData.slice()` | `pandas.Series.loc[]` | 时间序列切片 |
| 重采样 | `TimeSeriesData.resample()` | `pandas.Series.resample()` | 时间序列重采样 |
| **预测方法** | | | |
| 简单移动平均 | `TSA.forecast.movingAverage()` | `pandas.Series.rolling().mean()` | 移动平均平滑；Java 端额外输出最后一个平滑值的水平预测 |
| 指数平滑 | `TSA.forecast.expSmooth()` | `statsmodels.tsa.holtwinters.ExponentialSmoothing` | 指数平滑预测 |
| ARIMA 模型 | `TSA.forecast.arima()` | `statsmodels.tsa.arima.model.ARIMA` | ARIMA 模型预测 |
| 季节性预测 | `TSA.forecast.seasonal()` | `statsmodels.tsa.seasonal.seasonal_decompose` | 季节项提取 + 趋势外推（Python 端仅做分解） |
| Holt-Winters | `TSA.forecast.holtWinters()` | `statsmodels.tsa.holtwinters.ExponentialSmoothing` | Holt-Winters 预测 |
| GARCH 模型 | `TSA.forecast.garch()` | `arch.arch_model` | GARCH 模型预测 |
| 状态空间模型 | `TSA.forecast.stateSpace()` | `statsmodels.tsa.statespace` | 状态空间模型预测 |
| **滤波方法** | | | |
| 移动平均滤波 | `TSA.filter.movingAverage()` | `pandas.Series.rolling().mean()` | 移动平均滤波 |
| 指数平滑滤波 | `TSA.filter.expSmooth()` | `pandas.Series.ewm()` | 指数平滑滤波 |
| 高斯滤波 | `TSA.filter.gaussian()` | `scipy.ndimage.gaussian_filter1d` | 高斯滤波 |
| 中值滤波 | `TSA.filter.median()` | `scipy.signal.medfilt` | 中值滤波 |
| 低通滤波 | `TSA.filter.lowPass()` | `scipy.signal.butter` | 低通滤波 |
| 高通滤波 | `TSA.filter.highPass()` | `scipy.signal.butter` | 高通滤波 |
| 带通滤波 | `TSA.filter.bandPass()` | `scipy.signal.butter` | 带通滤波 |
| 自适应滤波 | `TSA.filter.adaptive()` | `padasip.filters.FilterLMS` | LMS 自适应滤波 |
| **分解方法** | | | |
| 经典分解 | `TSA.decompose.classical()` | `statsmodels.tsa.seasonal.seasonal_decompose` | 经典时间序列分解 |
| X-13ARIMA-SEATS | `TSA.decompose.x13()` | `statsmodels.tsa.x13.x13_arima_analysis` | X-13ARIMA-SEATS 分解 |
| STL 分解 | `TSA.decompose.stl()` | `statsmodels.tsa.seasonal.STL` | STL 分解 |
| 小波分解 | `TSA.decompose.wavelet()` | `pywt.wavedec` | 小波分解 |
| **Levinson-Durbin / Yule-Walker** | | | |
| Yule-Walker 方程 | `LevinsonDurbinSolver.solveYuleWalker()` | `statsmodels.regression.linear_model.yule_walker` | AR 系数估计 |
| Toeplitz 系统求解 | `LevinsonDurbinSolver.solve()` | `scipy.linalg.solve_toeplitz()` | O(n²) Toeplitz 求解 |
| 偏自相关（PACF） | `TimeSeriesUtils.calculatePartialAutocorrelation()` | `statsmodels.tsa.stattools.pacf()` | Levinson-Durbin 算法 |
| **可视化** | | | |
| 时间序列图 | `TSA.plot.plotTimeSeries()` | `matplotlib.pyplot.plot` | 时间序列线图 |
| 预测图 | `TSA.plot.plotForecasting()` | `matplotlib.pyplot.plot` | 预测结果图 |
| 分解图 | `TSA.plot.plotSeasonalDecomposition()` | `statsmodels.tsa.seasonal.DecomposeResult.plot()` | 分解结果图 |
| ACF 图 | `TSA.plot.plotAutocorrelation()` | `statsmodels.graphics.tsaplots.plot_acf` | 自相关函数图 |
| PACF 图 | `TSA.plot.plotPartialAutocorrelation()` | `statsmodels.graphics.tsaplots.plot_pacf` | 偏自相关函数图 |
| 功率谱密度图 | `Signals.plot.plotPowerSpectralDensity()` | `matplotlib.pyplot.psd` | 功率谱密度图 |
| 小波图 | `Signals.plot.plotWaveletCoefficients()` | `pywt.cwt` | 小波变换图 |

## 最佳实践

### 数据预处理

1. **缺失值处理**：检查并处理缺失值
2. **异常值检测**：识别并处理异常值
3. **平稳性检验**：确保数据平稳性
4. **季节性检验**：检测季节性模式

### 模型选择

1. **数据特征分析**：分析数据的基本特征
2. **模型比较**：比较不同模型的性能
3. **交叉验证**：使用交叉验证评估模型
4. **参数调优**：优化模型参数

### 结果解释

1. **统计显著性**：检查结果的统计显著性
2. **置信区间**：理解置信区间的含义
3. **误差分析**：分析预测误差的来源
4. **模型诊断**：进行模型诊断检查

## 常见问题

### Q1: 何时用移动平均，何时用指数平滑？

| 场景 | 方法 | 原因 |
|------|------|------|
| 趋势稳定的平滑 | 移动平均 | 简单，计算快 |
| 近期数据更重要 | 指数平滑（EWMA）| 近期数据权重指数衰减 |
| 有明显季节性 | Holt-Winters | 同时捕捉趋势和季节性 |
| 需要自动选择 | ARIMA | AIC/BIC 自动定阶 |

### Q2: ARIMA 阶数 (p, d, q) 怎么选？

- **d（差分阶数）**：让序列平稳所需的差分次数。通常 d=0 或 d=1，d=2 很少用。
- **p（自相关阶数）**：用 ACF（自相关函数）和 PACF（偏自相关函数）判断：
  PACF 在 p 阶后截尾 → p = 该阶数
- **q（移动平均阶数）**：ACF 在 q 阶后截尾 → q = 该阶数

实际中先用 `d=0` 尝试，若序列仍不平稳逐步加 d；p 和 q 通常不超过 5。

### Q3: 预测值和实际值差距大？

1. **数据不稳定** → 先检验平稳性（ADF 检验），不平稳先差分
2. **季节性未捕捉** → 考虑 Holt-Winters 或季节性 ARIMA（SARIMA）
3. **外推太远** → 时间序列预测只适合短期，长期预测误差急剧增大
4. **异常值影响** → 先去噪或用中值滤波预处理

### Q4: 如何判断模型好坏？

主要指标：
- **MAE / RMSE**：预测误差的平均幅度，越小越好
- **MAPE**：误差相对于实际值的百分比，适合业务理解
- **AIC / BIC**：同时惩罚误差和模型复杂度，越小越好，用于模型选择

建议同时报告多个指标，而不仅仅看 RMSE。

### Q5: 非等间隔时间序列怎么处理？

`TimeSeriesData` 支持非等间隔数据，但：
1. 插值到等间隔后再用标准方法（`TimeSeriesData.resample()` 内部会做插值）
2. 或使用适合不等间隔的模型（如 Gaussian Process）
3. 趋势分析时注明时间间隔变化点

## 示例

更多完整可运行的示例见
[Time-Series-Examples.md](examples/Time-Series-Examples.md)。

## 相关文档

- [Signal-Processing.md](Signal-Processing.md) — 与时序分析配合使用的滤波、频谱分析与小波
- [Statistics-Operations.md](Statistics-Operations.md) — 平稳性检验背后的分布与假设检验
- [Machine-Learning.md](Machine-Learning.md) — 面向复杂时序特征的回归模型
- [Vector-Operations.md](Vector-Operations.md) — 实数向量 API（`IVector`、`Linalg`）
- [Matrix-Operations.md](Matrix-Operations.md) — 实数矩阵 API（`IMatrix`、`Linalg`）
