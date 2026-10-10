# Time Series Analysis

**English** | [简体中文](../zh/Time-Series-Analysis.md)

Time series analysis through the `TSA` facade — data preparation, forecasting,
filtering, decomposition, and visualization, with Levinson-Durbin solvers for
autoregressive estimation.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
  - [TSA Class](#tsa-class)
  - [TimeSeriesData Class](#timeseriesdata-class)
  - [TimeSeriesAnalyzer Class](#timeseriesanalyzer-class)
  - [TimeSeriesForecasting Class](#timeseriesforecasting-class)
  - [TimeSeriesFiltering Class](#timeseriesfiltering-class)
  - [TimeSeriesDecomposition Class](#timeseriesdecomposition-class)
- [Main Features](#main-features)
  - [1. Time Series Data Management](#1-time-series-data-management)
  - [2. Time Series Analysis](#2-time-series-analysis)
  - [3. Time Series Forecasting](#3-time-series-forecasting)
  - [4. Time Series Filtering](#4-time-series-filtering)
  - [5. Time Series Decomposition](#5-time-series-decomposition)
  - [6. Levinson-Durbin Solver](#6-levinson-durbin-solver)
  - [7. Time Series Visualization](#7-time-series-visualization)
- [Usage Examples](#usage-examples)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Python Library Functionality Comparison](#python-library-functionality-comparison)
- [Best Practices](#best-practices)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The `math.timeseries` package provides comprehensive time series analysis
functionality including data preprocessing, model selection, forecasting,
filtering, decomposition, and visualization. This module integrates existing
`linalg`, `stats`, and `signal` package functionality to provide a unified and
efficient solution for time series analysis.

## Quick Start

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
        // Create a series via the TSA.data factory + Linalg
        IVector<Double> temperature = Linalg.randn(100); // simulated temperature
        TimeSeriesData ts = TSA.data(temperature, "temperature");
        System.out.println("Series length: " + ts.getLength()); // 100

        // Simple moving average forecast (default 95% confidence)
        ForecastResult sma = TSA.forecast.movingAverage(temperature, 5, 10);
        System.out.println("MA forecast[0]: " + sma.forecast.get(0)); // 1-step-ahead

        // Exponential smoothing forecast
        ForecastResult es = TSA.forecast.expSmooth(temperature, 0.3, 10);

        // Linear regression trend
        ForecastResult lr = TSA.forecast.linearTrend(temperature, 10);

        // Series decomposition (trend + seasonal + residual)
        DecompositionResult decomp = TSA.decompose.stl(temperature, 12, 7, 21);
        IVector<Double> trend = decomp.trend;       // trend component
        IVector<Double> seasonal = decomp.seasonal; // seasonal component

        // Filter noise: cutoff 0.4, order 4
        FilterResult filtered = TSA.filter.lowPass(temperature, 0.4, 4);
    }
}
```

## Core Classes

### TSA Class

Unified time series analysis entry point. Use `TSA.data()` to create data, and
the `TSA.forecast` / `TSA.filter` / `TSA.decompose` / `TSA.cointegrate` /
`TSA.plot` sub-facades to call analysis functions.

### TimeSeriesData Class

Time series data container class supporting univariate and multivariate time
series with basic data operations and access methods.

#### TimeSeriesData Constructor Methods

TimeSeriesData provides multiple ways to create time series data:

1. `of(IVector<Double> data, String name)` — create univariate time series from
   data vector and name
2. `of(IVector<Double> data, String name, double frequency)` — create
   univariate time series from data vector, name, and frequency
3. `of(IVector<Double> data, double samplingRate, String name, LocalDateTime startTime)` —
   create univariate time series from data vector, sampling rate, name, and start time
4. `of(LocalDateTime[] timestamps, double[] values, String name)` — create
   univariate time series from timestamp array, value array, and name
5. `of(LocalDateTime[] timestamps, double[][] data, String[] variableNames)` —
   create multivariate time series from timestamp array, data matrix, and variable name array

#### TimeSeriesData Static Factory Methods

TimeSeriesData also provides some convenient static factory methods:

1. `sample(int length, String name)` — create sample time series with specified length
2. `sineWave(int length, double frequency, String name)` — create sine wave time series
3. `of(IVector<Double> data, double samplingRate, String name, LocalDateTime startTime)` —
   create from data vector, sampling rate, name, and start time

#### TimeSeriesData Static Factory Summary

Prefer `TSA.data()` or `TimeSeriesData.of()` for creating time series:

```java
// From IVector
TimeSeriesData ts1 = TSA.data(values, "temperature");

// From double[]
TimeSeriesData ts2 = TSA.data(new double[]{1.0, 2.0, 3.0}, "price");

// With timestamps
TimeSeriesData ts3 = TSA.data(values, "price", timestamps);

// Direct TimeSeriesData.of()
TimeSeriesData ts4 = TimeSeriesData.of(values, 1.0, "temperature", LocalDateTime.now());
```

### TimeSeriesAnalyzer Class

Unified time series analysis tool class providing comprehensive time series
analysis functionality including data preprocessing, model selection,
forecasting, and diagnostics.

### TimeSeriesForecasting Class

Time series forecasting class providing various forecasting methods including
ARIMA models, exponential smoothing, and linear regression forecasting. Prefer
the `TSA.forecast` sub-facade over calling this class directly.

### TimeSeriesFiltering Class

Time series filtering class providing various filtering methods including
moving average, exponential smoothing, Gaussian, and median filtering. Prefer
the `TSA.filter` sub-facade over calling this class directly.

### TimeSeriesDecomposition Class

Time series decomposition class providing time series decomposition
functionality including trend, seasonal, and cyclical component separation.
Prefer the `TSA.decompose` sub-facade over calling this class directly.

## Main Features

### 1. Time Series Data Management

#### 1.1 Creating Time Series Data

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;

// Create via the TSA.data factory (similar to the Linalg.vector pattern)
IVector<Double> values = Linalg.randn(100);
TimeSeriesData timeSeries1 = TSA.data(values, "temperature");

// Use TimeSeriesData static factory methods
TimeSeriesData timeSeries2 = TimeSeriesData.of(values, "temperature2");
TimeSeriesData timeSeries3 = TimeSeriesData.of(values, 1.0, "temperature3", LocalDateTime.now());

// Create multivariate time series
String[] columnNames = {"temperature", "humidity", "pressure"};
double[][] multiData = Linalg.randn(100, 3).toDoubleArray();
LocalDateTime[] timestamps = generateTimestamps(100);
TimeSeriesData multiTimeSeries = TimeSeriesData.of(timestamps, multiData, columnNames);

// Create sample time series
TimeSeriesData sampleSeries = TimeSeriesData.sample(100, "sample");
TimeSeriesData sineWave = TimeSeriesData.sineWave(100, 2.0, "sine");
```

#### 1.2 Data Access and Operations

```java
// Get basic properties
int length = timeSeries1.getLength();
int numVariables = timeSeries1.getNumVariables();
double samplingRate = timeSeries1.getSamplingRate();
boolean isUnivariate = timeSeries1.isUnivariate();
boolean isMultivariate = timeSeries1.isMultivariate();

// Get variable data
IVector<Double> temperature = timeSeries1.getVariable(0);
IVector<Double> humidity = multiTimeSeries.getVariable("humidity");

// Get variable index
int tempIndex = timeSeries1.getVariableIndex("temperature");

// Get time range
LocalDateTime[] timeRange = timeSeries1.getTimeRange();
double timeInterval = timeSeries1.getTimeInterval();

// Slicing operations
TimeSeriesData sliced = timeSeries1.slice(10, 50);
TimeSeriesData timeRangeSliced = timeSeries1.slice(
    timeRange[0].plusSeconds(10),
    timeRange[0].plusSeconds(50)
);

// Resampling
TimeSeriesData resampled = timeSeries1.resample(0.5); // lower sampling rate to 0.5 Hz

// Add noise
TimeSeriesData noisy = timeSeries1.addNoise(0.1);

// Convert to univariate time series
TimeSeriesData univariate = timeSeries1.toUnivariate("temperature");

// Merge time series
TimeSeriesData merged = timeSeries1.merge(timeSeries2, "merged_series");

// Normalize
TimeSeriesData normalized = timeSeries1.normalize();

// Moving window operation
TimeSeriesData windowed = timeSeries1.movingWindow(10, vector -> vector.meanValue());

// Get statistics
IMatrix<Double> stats = timeSeries1.getStatistics();

// Convert to array format
Tuple2<double[], double[][]> arrays = timeSeries1.toDoubleArrays();
```

#### 1.3 Creating Multivariate Time Series

```java
// Create multivariate time series
String[] varNames = {"var1", "var2", "var3"};
IMatrix<Double> multiData = Linalg.randn(1000, 3);
LocalDateTime[] timestamps = generateTimestamps(1000);
TimeSeriesData multiTs = new TimeSeriesData(
    multiData, varNames, Arrays.asList(timestamps));

// Or use the matrix factory: TimeSeriesData.of(timestamps, multiData.toDoubleArray(), varNames)

// Simple univariate creation
TimeSeriesData simpleSeries = TSA.data(new double[]{1.0, 2.0, 3.0, 4.0, 5.0}, "simple_series");
```

### 2. Time Series Analysis

#### 2.1 Unified Analyzer

```java
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.AnalysisResult;

// Create analyzer
TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(values, "temperature");

// Quick analysis
AnalysisResult result = analyzer.quickAnalyze();

// Custom analysis configuration
TimeSeriesAnalyzer.AnalysisConfig config = new TimeSeriesAnalyzer.AnalysisConfig.Builder()
    .setForecastSteps(20)
    .setConfidenceLevel(0.95)
    .setPerformDiagnostics(true)
    .setAutoPreprocess(true)
    .build();

AnalysisResult customResult = analyzer.analyze(config);

// Get analysis results
ITimeSeriesModel bestModel = result.bestModel;
ITimeSeriesForecastResult forecast = result.forecast;
ITimeSeriesDiagnostics diagnostics = result.diagnostics;
String summary = result.summary;
```

#### 2.2 Data Statistics and Feature Analysis

```java
// Get data statistics
Map<String, Object> stats = analyzer.getDataStatistics();
System.out.println("Data length: " + stats.get("length"));
System.out.println("Mean: " + stats.get("mean"));
System.out.println("Std: " + stats.get("std"));
System.out.println("Is stationary: " + stats.get("isStationary"));

// Trend analysis
Map<String, Object> trend = analyzer.getTrendAnalysis();
System.out.println("Trend slope: " + trend.get("slope"));
System.out.println("Trend strength: " + trend.get("strength"));
System.out.println("R-squared: " + trend.get("rSquared"));

// Seasonal analysis
Map<String, Object> seasonal = analyzer.getSeasonalAnalysis(12); // 12-month period
System.out.println("Seasonal strength: " + seasonal.get("strength"));
System.out.println("Has seasonality: " + seasonal.get("hasSeasonality"));
```

### 3. Time Series Forecasting

#### Algorithm Principles

The core idea of time series forecasting is: **exploit the temporal dependence
of the data to infer the future from history**.

**Three time series components**:

- **Trend (T)**: long-term direction (rising, falling, stationary)
- **Seasonality (S)**: fluctuations at a fixed period (e.g. sales rising every summer)
- **Residual (R)**: unexplained random fluctuations

An additive model: `Y(t) = T(t) + S(t) + R(t)`, or a multiplicative model
`Y(t) = T(t) × S(t) × R(t)`.

**Intuition for ARIMA**:

- **AR (autoregression)**: predict the current value from the past p values
- **I (differencing)**: make a non-stationary series stationary
- **MA (moving average)**: adjust using the past q forecast errors

Holt-Winters is the seasonal extension of ARIMA, adding:
- smoothing level α, smoothing trend β, smoothing season γ (all in 0~1; values
  closer to 0 weight history more)

**Model selection guide**:

| Data characteristics | Recommended method |
|---------|---------|
| No trend, no season (random fluctuation) | Simple mean or white noise |
| Trend, no season | Holt linear exponential smoothing |
| Trend and season | Holt-Winters |
| Strong autocorrelation (clear AR behaviour) | ARIMA |
| Small sample, complex features | Machine learning (ML regression) |

#### 3.1 Simple Forecasting Methods

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.ForecastResult;

// Simple moving average forecasting
ForecastResult smaResult = TSA.forecast.movingAverage(
    timeSeries.getVariable("temperature"), 5, 10);

// Exponential smoothing forecasting
ForecastResult esResult = TSA.forecast.expSmooth(
    timeSeries.getVariable("temperature"), 0.3, 10);

// Linear regression forecasting
ForecastResult lrResult = TSA.forecast.linearTrend(
    timeSeries.getVariable("temperature"), 10);
```

#### 3.2 Advanced Forecasting Methods

```java
// ARIMA model forecasting
ForecastResult arimaResult = TSA.forecast.arima(
    timeSeries.getVariable("temperature"), 1, 1, 1, 10);

// Seasonal forecasting
ForecastResult seasonalResult = TSA.forecast.seasonal(
    timeSeries.getVariable("temperature"), 12, 10);

// Holt-Winters forecasting
ForecastResult hwResult = TSA.forecast.holtWinters(
    timeSeries.getVariable(0), 0.3, 0.1, 0.1, 12, 10);  // data, alpha, beta, gamma, period, steps

// GARCH forecasting
ForecastResult garchResult = TSA.forecast.garch(
    timeSeries.getVariable("temperature"), 1, 1, 10);

// State space forecasting is unavailable at HEAD — see note below.
// Working alternative (ARIMA):
ForecastResult ssResult = TSA.forecast.arima(
    timeSeries.getVariable("temperature"), 1, 0, 1, 10);

// Automatic model selection forecasting
ForecastResult autoResult = TSA.forecast.auto(
    timeSeries.getVariable("temperature"), 10);
```

> **Caution**: `TSA.forecast.stateSpace(data, sigmaEta, sigmaZeta, sigmaEpsilon, steps)`
> currently fails at HEAD with `IllegalStateException: "必须先运行Kalman滤波"`.
> `StateSpaceModel.runKalmanFilter()` stores its filter output in a local list and
> never populates the instance fields that `forecast()` reads, so the guard always
> trips. Use `TSA.forecast.arima(...)` or `TSA.forecast.holtWinters(...)` instead
> (both shown above).

#### 3.3 Forecast Result Analysis

```java
// Get forecast results
IVector<Double> forecast = result.forecast;
IVector<Double> lowerBound = result.lowerBound;
IVector<Double> upperBound = result.upperBound;

// Get error metrics
double mse = result.mse;
double mae = result.mae;
double mape = result.mape;

// Get model information
String modelType = result.modelType;
double confidenceLevel = result.confidenceLevel;

System.out.println("Forecast: " + forecast);
System.out.println("Confidence interval: [" + lowerBound + ", " + upperBound + "]");
System.out.println("MSE: " + mse);
System.out.println("MAE: " + mae);
System.out.println("MAPE: " + mape + "%");
```

### 4. Time Series Filtering

#### 4.1 Basic Filtering Methods

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.FilterResult;

// Moving average filtering
FilterResult maResult = TSA.filter.movingAverage(
    timeSeries.getVariable("temperature"), 5);

// Exponential smoothing filtering
FilterResult esResult = TSA.filter.expSmooth(
    timeSeries.getVariable("temperature"), 0.3);

// Gaussian filtering
FilterResult gaussianResult = TSA.filter.gaussian(
    timeSeries.getVariable("temperature"), 1.0);

// Median filtering
FilterResult medianResult = TSA.filter.median(
    timeSeries.getVariable("temperature"), 5);
```

#### 4.2 Frequency Domain Filtering Methods

```java
// Low pass filtering
FilterResult lpResult = TSA.filter.lowPass(
    timeSeries.getVariable("temperature"), 0.1, 4);

// High pass filtering
FilterResult hpResult = TSA.filter.highPass(
    timeSeries.getVariable("temperature"), 0.01, 4);

// Band pass filtering is unavailable at HEAD — see note below.
// Working alternatives are the lowPass / highPass calls above.

// Adaptive filtering
FilterResult adaptiveResult = TSA.filter.adaptive(
    timeSeries.getVariable("temperature"), 0.1);
```

> **Caution**: `TSA.filter.bandPass(data, lowFreq, highFreq, order)` currently
> fails at HEAD with `RuntimeException: Failed to apply bandpass filter`
> (cause: `BandpassFilter` builds its Butterworth prototype at cutoff 1.0, which
> fails the `(0, 1)` normalized-cutoff check). Use `TSA.filter.lowPass(...)` or
> `TSA.filter.highPass(...)` instead (both shown above).

#### 4.3 Filter Result Analysis

```java
// Get filtering results
IVector<Double> filtered = result.filtered;
IVector<Double> noise = result.noise;
double snr = result.snr;
String filterType = result.filterType;

System.out.println("Filter type: " + filterType);
System.out.println("SNR: " + snr);
System.out.println("Filtered length: " + filtered.length());
System.out.println("Noise length: " + noise.length());
```

### 5. Time Series Decomposition

#### 5.1 Classical Decomposition Methods

```java
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;

// Classical decomposition (additive model)
DecompositionResult classicResult =
    TSA.decompose.classical(
        timeSeries.getVariable("temperature"), 12,
        TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

// Classical decomposition (multiplicative model)
DecompositionResult multiplicativeResult =
    TSA.decompose.classical(
        timeSeries.getVariable("temperature"), 12,
        TimeSeriesDecomposition.DecompositionModel.MULTIPLICATIVE);
```

#### 5.2 Advanced Decomposition Methods

```java
// X-13ARIMA-SEATS decomposition
DecompositionResult x13Result =
    TSA.decompose.x13(timeSeries.getVariable("temperature"), 12);

// STL decomposition
DecompositionResult stlResult =
    TSA.decompose.stl(timeSeries.getVariable("temperature"), 12, 7, 21);

// Wavelet decomposition
DecompositionResult waveletResult =
    TSA.decompose.wavelet(timeSeries.getVariable("temperature"), "db4", 4);
```

#### 5.3 Decomposition Result Analysis

```java
// Get decomposition results
IVector<Double> trend = result.trend;
IVector<Double> seasonal = result.seasonal;
IVector<Double> residual = result.residual;
IVector<Double> original = result.original;

// Get component strengths
double trendStrength = result.trendStrength;
double seasonalStrength = result.seasonalStrength;
double residualStrength = result.residualStrength;

System.out.println("Trend strength: " + trendStrength);
System.out.println("Seasonal strength: " + seasonalStrength);
System.out.println("Residual strength: " + residualStrength);
System.out.println("Decomposition model: " + result.model);
System.out.println("Seasonal period: " + result.period);
```

### 6. Levinson-Durbin Solver

#### Algorithm Principles

The Levinson-Durbin recursion is an O(n²) algorithm for solving Toeplitz linear
systems and Yule-Walker equations. It exploits the shift-invariance of Toeplitz
matrices to recursively build solution vectors and autoregressive coefficients.

#### 6.1 Yule-Walker Equations

```java
import com.yishape.lab.math.timeseries.solver.LevinsonDurbinSolver;

// Estimate AR(p) coefficients from autocorrelation
double[] r = {1.0, 0.8, 0.5, 0.3};  // r[0], r[1], ..., r[p]
int p = 3;                            // AR order

// Fast solve (returns AR coefficients + noise variance only)
IVector<Double> arCoeffs = LevinsonDurbinSolver.solveYuleWalker(r, p);

// Detailed solve (includes reflection coefficients, AIC criterion)
LevinsonDurbinSolver.YuleWalkerResult result =
    LevinsonDurbinSolver.solveYuleWalkerDetailed(r, p);

double[] ar = result.arCoefficients().toDoubleArray();          // [a1, ..., ap]
double noiseVar = result.noiseVariance();                       // noise variance
double[] refl = result.reflectionCoefficients().toDoubleArray(); // reflection coefficients
double[] aic = result.aic();                                    // AIC per order
```

**Meaning of reflection coefficients**: the k-th reflection coefficient equals
PACF(k), used to determine the AR model order (PACF cut-off property).

**AIC criterion**: AIC(k) = log(E_k) + 2k/(N-1); the k at the minimum is the
optimal AR order. Here N is the length of the autocorrelation input `r`
(a lag-count proxy), not the sample size.

#### 6.2 General Toeplitz System Solver

```java
// Symmetric Toeplitz system T x = b
double[] column = {5, 2, 1, 0.5};  // T[i][j] = column[|i-j|]
double[] b = {10, 8, 6, 4};
IVector<Double> x = LevinsonDurbinSolver.solve(column, b);

// Using the IMatrix interface (extracts the first column automatically)
IMatrix<Double> T = Linalg.toeplitz(column);
IVector<Double> x2 = LevinsonDurbinSolver.solve(T, Linalg.vector(b));
```

The Durbin recursion achieves O(n²) complexity, significantly faster than dense
LU at O(n³).

#### 6.3 PACF Computation Integration

`TimeSeriesUtils.calculatePartialAutocorrelation()` internally uses the
Levinson-Durbin algorithm to compute the partial autocorrelation function:

```java
IVector<Double> pacf = TimeSeriesUtils.calculatePartialAutocorrelation(data, maxLag);
// pacf[k] = k-th reflection coefficient (k = 0 fixed at 1.0)
```

### 7. Time Series Visualization

#### 7.1 Basic Charts

```java
import com.yishape.lab.math.timeseries.TSA;

// Time series line chart
IPlot plot1 = TSA.plot.plotTimeSeries(timeSeries, "Temperature Over Time");

// Multivariate time series plot
IPlot plot2 = TSA.plot.plotMultivariateTimeSeries(multiTimeSeries, "Environmental Data");

// Forecast result plot
IPlot plot3 = TSA.plot.plotForecasting(timeSeries, 20, "Temperature Forecast");

// Decomposition result plot
IPlot plot4 = TSA.plot.plotSeasonalDecomposition(timeSeries, 12, "Temperature Decomposition");
```

#### 7.2 Advanced Charts

```java
// Autocorrelation function plot
IPlot plot5 = TSA.plot.plotAutocorrelation(timeSeries, 20, "ACF Plot");

// Partial autocorrelation function plot
IPlot plot6 = TSA.plot.plotPartialAutocorrelation(timeSeries, 20, "PACF Plot");

// Power spectral density plot is unavailable at HEAD — see note below.
// Working alternative (magnitude spectrum):
IPlot plot7 = Signals.plot.plotSpectrum(
    timeSeries.getVariable(0), timeSeries.getSamplingRate(), "Spectrum Plot");

// Wavelet transform plot
IPlot plot8 = Signals.plot.plotWaveletCoefficients(
    timeSeries.getVariable(0), "DAUBECHIES", 4, "Wavelet Transform");

// Time series statistics plot
IPlot plot9 = TSA.plot.plotTimeSeriesStatistics(timeSeries, "Statistics");
```

> **Caution**: `Signals.plot.plotPowerSpectralDensity(...)` currently fails at
> HEAD with `RuntimeException: Failed to calculate power spectral density`
> (cause: `SpectrumAnalyzer.analyzePowerSpectrum` returns a bare `IVector`, but
> `AnalyzeWrapper.powerSpectralDensity` casts it to `Tuple2`). Use
> `Signals.plot.plotSpectrum(...)` (shown above) or `Signals.analyze.spectrum()`
> instead.
>
> Note: `Signals.plot.plotWaveletCoefficients(...)` takes a `WaveletType` enum
> name (`HAAR`, `DAUBECHIES`, `COIFLETS`, `BIORTHOGONAL`, `MORLET`,
> `MEXICAN_HAT`, `GAUSSIAN`) — not a Daubechies tap count like `"db4"`.
> `TSA.decompose.wavelet(...)` accepts `"db4"` (see section 5.2).

## Usage Examples

### Complete Analysis Workflow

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
        // 1. Create time series data
        IVector<Double> data = generateSampleData();
        TimeSeriesData timeSeries = TSA.data(data, "temperature");

        // 2. Data preprocessing
        TimeSeriesData preprocessed = timeSeries.normalize();

        // 3. Time series decomposition
        IVector<Double> y = preprocessed.getVariable("temperature");
        DecompositionResult decomposition =
            TSA.decompose.classical(y, 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        // 4. Filtering
        FilterResult filtering = TSA.filter.movingAverage(y, 3);

        // 5. Forecasting
        ForecastResult forecast = TSA.forecast.auto(y, 20);

        // 6. Result visualization
        List<IPlot> dashboard = TSA.plot.createTimeSeriesDashboard(timeSeries, "Complete Analysis");

        // 7. Generate analysis report
        System.out.println("Trend strength: " + decomposition.trendStrength);
        System.out.println("Forecast steps: " + forecast.forecast.length());
        System.out.println("Filter SNR: " + filtering.snr);
    }

    private static IVector<Double> generateSampleData() {
        // Sample data with trend, seasonality, and noise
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

### Multivariate Time Series Analysis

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
        // Create multivariate time series data
        int length = 100;
        String[] columnNames = {"temperature", "humidity", "pressure"};
        IMatrix<Double> data = Linalg.randn(length, 3);

        // Add correlation
        for (int i = 1; i < length; i++) {
            data.set(i, 0, data.get(i-1, 0) * 0.8 + data.get(i, 0) * 0.2); // temperature
            data.set(i, 1, data.get(i-1, 1) * 0.6 + data.get(i, 1) * 0.4); // humidity
            data.set(i, 2, data.get(i-1, 2) * 0.7 + data.get(i, 2) * 0.3); // pressure
        }

        LocalDateTime[] timestamps = generateTimestamps(length);
        TimeSeriesData multiTimeSeries = TimeSeriesData.of(timestamps, data.toDoubleArray(), columnNames);

        System.out.println("=== Multivariate Time Series Analysis ===");
        System.out.println("Shape: " + multiTimeSeries.getLength() + " x " + multiTimeSeries.getNumVariables());

        // Analyze each variable
        for (String columnName : columnNames) {
            System.out.println("\n--- Analyzing Variable: " + columnName + " ---");

            // Univariate analysis
            IVector<Double> variable = multiTimeSeries.getVariable(columnName);
            TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(variable, columnName);

            // Basic statistics
            Map<String, Object> stats = analyzer.getDataStatistics();
            System.out.println("Mean: " + stats.get("mean"));
            System.out.println("Std: " + stats.get("std"));
            System.out.println("Is stationary: " + stats.get("isStationary"));

            // Trend analysis
            Map<String, Object> trend = analyzer.getTrendAnalysis();
            System.out.println("Trend strength: " + trend.get("strength"));

            // Seasonal analysis
            Map<String, Object> seasonal = analyzer.getSeasonalAnalysis(12);
            System.out.println("Seasonal strength: " + seasonal.get("strength"));
            System.out.println("Has seasonality: " + seasonal.get("hasSeasonality"));

            // Forecasting
            ForecastResult forecast =
                TSA.forecast.auto(multiTimeSeries.getVariable(columnName), 10);
            System.out.println("Forecast MSE: " + forecast.mse);
        }

        // Inter-variable correlation analysis
        System.out.println("\n--- Inter-variable Correlation Analysis ---");
        IMatrix<Double> correlationMatrix = calculateCorrelationMatrix(multiTimeSeries);
        System.out.println("Correlation Matrix:");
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

## Performance Features

### Computational Efficiency

- Efficient vectorized operations
- Optimized algorithm implementations
- Memory-friendly data structures
- Vectorized core operations

### Numerical Stability

- Stable numerical algorithms
- Boundary case handling
- Precision control
- Exception handling

### Extensibility

- Modular design
- Interface abstraction
- Plugin architecture
- Custom model support

## Notes

1. **Data Quality**: ensure input data quality and completeness
2. **Parameter Selection**: choose appropriate parameters based on data characteristics
3. **Model Validation**: use cross-validation and other methods to validate model performance
4. **Memory Management**: for large-scale data, pay attention to memory usage
5. **Exception Handling**: properly handle possible exception cases

## Python Library Functionality Comparison

Functionality mapping to common Python libraries (for reference when porting;
no dependency relationship is implied).

| Function Category | yishape-math | Python Libraries | Description |
|---------|-------------|-------------------|------|
| **Data Management** | | | |
| Time series data class | `TimeSeriesData` | `pandas.Series`, `pandas.DataFrame` | Time series data container |
| Data slicing | `TimeSeriesData.slice()` | `pandas.Series.loc[]` | Time series slicing |
| Resampling | `TimeSeriesData.resample()` | `pandas.Series.resample()` | Time series resampling |
| **Forecasting Methods** | | | |
| Simple moving average | `TSA.forecast.movingAverage()` | `pandas.Series.rolling().mean()` | SMA smoother; Java side also emits a flat forecast of the last smoothed value |
| Exponential smoothing | `TSA.forecast.expSmooth()` | `statsmodels.tsa.holtwinters.ExponentialSmoothing` | Exponential smoothing forecasting |
| ARIMA model | `TSA.forecast.arima()` | `statsmodels.tsa.arima.model.ARIMA` | ARIMA model forecasting |
| Seasonal forecasting | `TSA.forecast.seasonal()` | `statsmodels.tsa.seasonal.seasonal_decompose` | Seasonal extraction + trend extrapolation (Python side only decomposes) |
| Holt-Winters | `TSA.forecast.holtWinters()` | `statsmodels.tsa.holtwinters.ExponentialSmoothing` | Holt-Winters forecasting |
| GARCH model | `TSA.forecast.garch()` | `arch.arch_model` | GARCH model forecasting |
| State space model | `TSA.forecast.stateSpace()` | `statsmodels.tsa.statespace` | State space model forecasting |
| **Filtering Methods** | | | |
| Moving average filter | `TSA.filter.movingAverage()` | `pandas.Series.rolling().mean()` | Moving average filtering |
| Exponential smoothing filter | `TSA.filter.expSmooth()` | `pandas.Series.ewm()` | Exponential smoothing filtering |
| Gaussian filter | `TSA.filter.gaussian()` | `scipy.ndimage.gaussian_filter1d` | Gaussian filtering |
| Median filter | `TSA.filter.median()` | `scipy.signal.medfilt` | Median filtering |
| Low pass filter | `TSA.filter.lowPass()` | `scipy.signal.butter` | Low pass filtering |
| High pass filter | `TSA.filter.highPass()` | `scipy.signal.butter` | High pass filtering |
| Band pass filter | `TSA.filter.bandPass()` | `scipy.signal.butter` | Band pass filtering |
| Adaptive filter | `TSA.filter.adaptive()` | `padasip.filters.FilterLMS` | LMS adaptive filtering |
| **Decomposition Methods** | | | |
| Classical decomposition | `TSA.decompose.classical()` | `statsmodels.tsa.seasonal.seasonal_decompose` | Classical time series decomposition |
| X-13ARIMA-SEATS | `TSA.decompose.x13()` | `statsmodels.tsa.x13.x13_arima_analysis` | X-13ARIMA-SEATS decomposition |
| STL decomposition | `TSA.decompose.stl()` | `statsmodels.tsa.seasonal.STL` | STL decomposition |
| Wavelet decomposition | `TSA.decompose.wavelet()` | `pywt.wavedec` | Wavelet decomposition |
| **Levinson-Durbin / Yule-Walker** | | | |
| Yule-Walker equations | `LevinsonDurbinSolver.solveYuleWalker()` | `statsmodels.regression.linear_model.yule_walker` | AR coefficient estimation |
| Toeplitz system solver | `LevinsonDurbinSolver.solve()` | `scipy.linalg.solve_toeplitz()` | O(n²) Toeplitz solver |
| Partial autocorrelation (PACF) | `TimeSeriesUtils.calculatePartialAutocorrelation()` | `statsmodels.tsa.stattools.pacf()` | Levinson-Durbin algorithm |
| **Visualization** | | | |
| Time series plot | `TSA.plot.plotTimeSeries()` | `matplotlib.pyplot.plot` | Time series line chart |
| Forecast plot | `TSA.plot.plotForecasting()` | `matplotlib.pyplot.plot` | Forecast result plot |
| Decomposition plot | `TSA.plot.plotSeasonalDecomposition()` | `statsmodels.tsa.seasonal.DecomposeResult.plot()` | Decomposition result plot |
| ACF plot | `TSA.plot.plotAutocorrelation()` | `statsmodels.graphics.tsaplots.plot_acf` | Autocorrelation function plot |
| PACF plot | `TSA.plot.plotPartialAutocorrelation()` | `statsmodels.graphics.tsaplots.plot_pacf` | Partial autocorrelation function plot |
| Power spectral density plot | `Signals.plot.plotPowerSpectralDensity()` | `matplotlib.pyplot.psd` | Power spectral density plot |
| Wavelet plot | `Signals.plot.plotWaveletCoefficients()` | `pywt.cwt` | Wavelet transform plot |

## Best Practices

### Data Preprocessing

1. **Missing Value Handling**: check and handle missing values
2. **Outlier Detection**: identify and handle outliers
3. **Stationarity Testing**: ensure data stationarity
4. **Seasonality Testing**: detect seasonal patterns

### Model Selection

1. **Data Feature Analysis**: analyze basic data characteristics
2. **Model Comparison**: compare performance of different models
3. **Cross Validation**: use cross-validation to evaluate models
4. **Parameter Tuning**: optimize model parameters

### Result Interpretation

1. **Statistical Significance**: check statistical significance of results
2. **Confidence Intervals**: understand meaning of confidence intervals
3. **Error Analysis**: analyze sources of prediction errors
4. **Model Diagnostics**: perform model diagnostic checks

## FAQ

### Q1: When should I use moving average vs exponential smoothing?

| Scenario | Method | Reason |
|------|------|------|
| Smoothing a stable trend | Moving average | Simple and fast |
| Recent data matters more | Exponential smoothing (EWMA) | Recent data weight decays exponentially |
| Clear seasonality | Holt-Winters | Captures trend and seasonality together |
| Automatic selection needed | ARIMA | AIC/BIC automatic order selection |

### Q2: How do I choose the ARIMA orders (p, d, q)?

- **d (differencing order)**: number of differences needed to make the series
  stationary. Usually d=0 or d=1; d=2 is rarely used.
- **p (autoregressive order)**: judge from the ACF and PACF: if the PACF cuts
  off after lag p → p = that lag
- **q (moving average order)**: if the ACF cuts off after lag q → q = that lag

In practice try `d=0` first; if the series is still non-stationary increase d
step by step. p and q usually do not exceed 5.

### Q3: Forecast values differ greatly from actual values?

1. **Unstable data** → test stationarity first (ADF test); difference if non-stationary
2. **Seasonality not captured** → consider Holt-Winters or seasonal ARIMA (SARIMA)
3. **Extrapolating too far** → time series forecasting is suitable for short
   horizons only; long-horizon error grows rapidly
4. **Outlier effects** → denoise first or preprocess with a median filter

### Q4: How do I judge whether a model is good?

Main metrics:
- **MAE / RMSE**: average magnitude of forecast error; smaller is better
- **MAPE**: error as a percentage of actual values; easier for business review
- **AIC / BIC**: penalize both error and model complexity; smaller is better,
  used for model selection

Report multiple metrics together rather than RMSE alone.

### Q5: How do I handle non-equally-spaced time series?

`TimeSeriesData` supports non-equally-spaced data, but:
1. Interpolate to equal spacing first and then use standard methods
   (`TimeSeriesData.resample()` performs interpolation internally)
2. Or use a model that supports irregular spacing (e.g. Gaussian Process)
3. Note time-interval change points when analyzing trends

## Examples

More complete, runnable examples live in
[Time-Series-Examples.md](examples/Time-Series-Examples.md).

## See Also

- [Signal-Processing.md](Signal-Processing.md) — filtering, spectral analysis, and wavelets used alongside time series work
- [Statistics-Operations.md](Statistics-Operations.md) — distributions and hypothesis tests behind stationarity checks
- [Machine-Learning.md](Machine-Learning.md) — regression models for complex time series features
- [Vector-Operations.md](Vector-Operations.md) — real vector API (`IVector`, `Linalg`)
- [Matrix-Operations.md](Matrix-Operations.md) — real matrix API (`IMatrix`, `Linalg`)
