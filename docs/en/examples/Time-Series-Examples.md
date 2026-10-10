# Time Series Analysis Examples

**English** | [简体中文](../../zh/examples/Time-Series-Examples.md)

Runnable end-to-end examples for the `TSA` facade — data creation, basic statistics, forecasting, decomposition, filtering, ARIMA, multivariate analysis, and the complete analysis workflow.

## Table of Contents

- [Quick Start](#quick-start)
- [Overview](#overview)
- [Part 1: Beginner Level](#part-1-beginner-level)
  - [1.1 Environment Setup and Basic Concepts](#11-environment-setup-and-basic-concepts)
  - [1.2 Basic Statistical Analysis](#12-basic-statistical-analysis)
  - [1.3 Simple Forecasting Methods](#13-simple-forecasting-methods)
- [Part 2: Intermediate Applications](#part-2-intermediate-applications)
  - [2.1 Time Series Decomposition](#21-time-series-decomposition)
  - [2.2 Time Series Filtering](#22-time-series-filtering)
  - [2.3 ARIMA Model Forecasting](#23-arima-model-forecasting)
- [Part 3: Advanced Applications](#part-3-advanced-applications)
  - [3.1 Complete Analysis Workflow](#31-complete-analysis-workflow)
  - [3.2 Multivariate Time Series Analysis](#32-multivariate-time-series-analysis)
  - [3.3 Advanced Filtering and Decomposition Techniques](#33-advanced-filtering-and-decomposition-techniques)
- [Helper Methods](#helper-methods)
- [See Also](#see-also)

## Quick Start

The smallest complete example — build a short series, fit a linear-trend forecast, and print the horizon and fitted error:

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;

public class TimeSeriesQuickStart {
    public static void main(String[] args) {
        // 50-point trend + noise series
        IVector<Double> data = Linalg.range(50).multiplyByScalar(0.02)
                .add(Linalg.randn(50).multiplyByScalar(0.1));

        ForecastResult result = TSA.forecast.linearTrend(data, 10, 0.95);

        System.out.println("Forecast steps: " + result.forecast.length());
        System.out.println("In-sample MSE: " + result.mse);
    }
}
```

## Overview

This document systematically organizes detailed usage examples for the time series analysis package in order from simple to complex. Each level includes corresponding theoretical background, practical examples, and advanced guidance.

---

## Part 1: Beginner Level

### 1.1 Environment Setup and Basic Concepts

#### Creating Time Series Data

Create series via `TSA.data(...)`, the `TimeSeriesData.of(...)` factories, or the built-in `TimeSeriesData.sample` / `TimeSeriesData.sineWave` generators. Basic properties and the 6x1 statistics matrix (mean, std, min, max, skewness, kurtosis) are shown below.

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class BasicTimeSeriesExample {
    public static void main(String[] args) {
        // Create sample data
        IVector<Double> data = Linalg.randn(100);

        // Create time series using the TSA facade
        TimeSeriesData timeSeries = TSA.data(data, "temperature");

        // Using TimeSeriesData static factory methods
        TimeSeriesData timeSeries2 = TimeSeriesData.of(data, "temperature2");

        // Using TSA factory method (equivalent to TimeSeriesData.of)
        TimeSeriesData timeSeries3 = TSA.data(data, "temperature3");

        // Create built-in sample series
        TimeSeriesData sampleSeries = TimeSeriesData.sample(100, "sample");
        TimeSeriesData sineWave = TimeSeriesData.sineWave(100, 2.0, "sine");

        // Basic properties
        System.out.println("=== Time Series Basic Information ===");
        System.out.println("Length: " + timeSeries.getLength());
        System.out.println("Variables: " + timeSeries.getNumVariables());
        System.out.println("Sampling Rate: " + timeSeries.getSamplingRate());
        System.out.println("Is Univariate: " + timeSeries.isUnivariate());
        System.out.println("Is Multivariate: " + timeSeries.isMultivariate());

        // Get data
        IVector<Double> temperature = timeSeries.getVariable("temperature");
        System.out.println("First 5 temperature values: " + temperature.slice(0, 5));

        // Get statistics (6 x 1: mean, std, min, max, skewness, kurtosis)
        IMatrix<Double> stats = timeSeries.getStatistics();
        System.out.println("Statistics Matrix Shape: " + stats.getRowNum() + "x" + stats.getColNum());
    }
}
```


> **Note**: `IVector.mean()` / `IVector.std()` return `IVector<T>` (a length-1 vector). Use `meanValue()` / `stdValue()` when you need a `double`. Both forms are demonstrated in section 1.2.

### 1.2 Basic Statistical Analysis

`TimeSeriesAnalyzer` exposes data statistics, trend analysis, and seasonal analysis as `Map<String, Object>` snapshots. `TimeSeriesData` adds normalize / merge / moving-window helpers.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesAnalyzer;
import com.yishape.lab.math.timeseries.TimeSeriesData;

import java.util.Map;

public class BasicStatisticalAnalysisExample {
    public static void main(String[] args) {
        // Create sample data with trend and seasonality
        IVector<Double> data = generateSampleTimeSeries(100);
        TimeSeriesData timeSeries = TSA.data(data, "sales");

        // Using TimeSeriesAnalyzer for analysis
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(data, "sales");

        // Get data statistics
        Map<String, Object> stats = analyzer.getDataStatistics();

        System.out.println("=== Data Statistics ===");
        System.out.println("Mean: " + stats.get("mean"));
        System.out.println("Standard Deviation: " + stats.get("std"));
        System.out.println("Minimum: " + stats.get("min"));
        System.out.println("Maximum: " + stats.get("max"));
        System.out.println("Skewness: " + stats.get("skewness"));
        System.out.println("Kurtosis: " + stats.get("kurtosis"));
        System.out.println("Is Stationary: " + stats.get("isStationary"));

        // Trend analysis
        Map<String, Object> trend = analyzer.getTrendAnalysis();
        System.out.println("\n=== Trend Analysis ===");
        System.out.println("Trend Slope: " + trend.get("slope"));
        System.out.println("Trend Intercept: " + trend.get("intercept"));
        System.out.println("R² Value: " + trend.get("rSquared"));
        System.out.println("Trend Strength: " + trend.get("strength"));

        // Using TimeSeriesData enhanced features
        System.out.println("\n=== TimeSeriesData Enhanced Features ===");

        // Normalize (meanValue/stdValue are the scalar forms; mean()/std() return IVector)
        TimeSeriesData normalized = timeSeries.normalize();
        System.out.println("Normalized Mean: " + normalized.getVariable(0).meanValue());
        System.out.println("Normalized Std: " + normalized.getVariable(0).stdValue());

        // Merge time series
        TimeSeriesData sineSeries = TimeSeriesData.sineWave(100, 2.0, "sine");
        TimeSeriesData merged = timeSeries.merge(sineSeries, "merged");
        System.out.println("Variables After Merge: " + merged.getNumVariables());

        // Moving window operation
        TimeSeriesData windowed = timeSeries.movingWindow(10, vector -> vector.meanValue());
        System.out.println("Length After Windowing: " + windowed.getLength());
    }

    private static IVector<Double> generateSampleTimeSeries(int length) {
        // Generate sample data with trend, seasonality, and noise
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


> **Note**: `stats.get("isStationary")` is an Augmented Dickey-Fuller (ADF) unit-root test (`TimeSeriesUtils.checkStationarity`). It returns `true` for stationary series (white noise) and `false` for series with a unit root or a level shift. It is a single-test decision on a MacKinnon-style critical value, not a full KPSS/ADF joint assessment — treat it as a solid first signal rather than ground truth.

### 1.3 Simple Forecasting Methods

Three classical one-shot forecasters: simple moving average, exponential smoothing, and linear-trend regression. Each returns a `ForecastResult` with a point forecast, confidence bounds, and in-sample fitted error metrics.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class SimpleForecastingExample {
    public static void main(String[] args) {
        // Create sample data
        IVector<Double> data = generateSampleTimeSeries(50);
        TimeSeriesData timeSeries = TSA.data(data, "value");

        // Simple moving average forecasting
        System.out.println("=== Simple Moving Average Forecasting ===");
        ForecastResult smaResult = TSA.forecast.movingAverage(
            data, 5, 10, 0.95);

        System.out.println("Forecast: " + smaResult.forecast);
        System.out.println("Lower Bound: " + smaResult.lowerBound);
        System.out.println("Upper Bound: " + smaResult.upperBound);
        // In-sample fitted errors (real, vary per run; 90 runs): mse ≈ 0.006-0.015, mae ≈ 0.057-0.10
        System.out.println("MSE: " + smaResult.mse);
        System.out.println("MAE: " + smaResult.mae);
        System.out.println("MAPE: " + smaResult.mape + "%");

        // Exponential smoothing forecasting
        System.out.println("\n=== Exponential Smoothing Forecasting ===");
        ForecastResult esResult = TSA.forecast.expSmooth(
            data, 0.3, 10, 0.95);

        System.out.println("Forecast: " + esResult.forecast);
        System.out.println("MSE: " + esResult.mse);
        System.out.println("MAE: " + esResult.mae);

        // Linear regression forecasting
        System.out.println("\n=== Linear Regression Forecasting ===");
        ForecastResult lrResult = TSA.forecast.linearTrend(
            data, 10, 0.95);

        System.out.println("Forecast: " + lrResult.forecast);
        System.out.println("MSE: " + lrResult.mse);
        System.out.println("MAE: " + lrResult.mae);
    }

    private static IVector<Double> generateSampleTimeSeries(int length) {
        // Generate sample data with trend and noise
        IVector<Double> trend = Linalg.range(length).multiplyByScalar(0.02);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        return trend.add(noise);
    }
}
```


## Part 2: Intermediate Applications

### 2.1 Time Series Decomposition

Classical additive/multiplicative decomposition and STL. Strength scores (`trendStrength` / `seasonalStrength` / `residualStrength`) are in `[0, 1]`. Measured on the synthetic series below (150 runs): additive trend ≈ 0.198–0.23, seasonal ≈ 0.748–0.78, residual ≈ 0.988–0.994; STL trend ≈ 0.992–0.994, seasonal ≈ 0.912–0.919, residual ≈ 0.25–0.27.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition;

public class TimeSeriesDecompositionExample {
    public static void main(String[] args) {
        // Create sample data with obvious seasonality
        IVector<Double> data = generateSeasonalTimeSeries(120);
        TimeSeriesData timeSeries = TSA.data(data, "sales");

        // Classical decomposition (additive model)
        System.out.println("=== Classical Decomposition (Additive Model) ===");
        DecompositionResult additiveResult =
            TSA.decompose.classical(
                data, 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        System.out.println("Trend Strength: " + additiveResult.trendStrength);
        System.out.println("Seasonal Strength: " + additiveResult.seasonalStrength);
        System.out.println("Residual Strength: " + additiveResult.residualStrength);
        System.out.println("Decomposition Model: " + additiveResult.model);
        System.out.println("Seasonal Period: " + additiveResult.period);

        // Classical decomposition (multiplicative model)
        System.out.println("\n=== Classical Decomposition (Multiplicative Model) ===");
        DecompositionResult multiplicativeResult =
            TSA.decompose.classical(
                data, 12,
                TimeSeriesDecomposition.DecompositionModel.MULTIPLICATIVE);

        System.out.println("Trend Strength: " + multiplicativeResult.trendStrength);
        System.out.println("Seasonal Strength: " + multiplicativeResult.seasonalStrength);
        System.out.println("Residual Strength: " + multiplicativeResult.residualStrength);

        // STL decomposition
        System.out.println("\n=== STL Decomposition ===");
        DecompositionResult stlResult =
            TSA.decompose.stl(data, 12, 7, 21);

        System.out.println("Trend Strength: " + stlResult.trendStrength);
        System.out.println("Seasonal Strength: " + stlResult.seasonalStrength);
        System.out.println("Residual Strength: " + stlResult.residualStrength);
    }

    private static IVector<Double> generateSeasonalTimeSeries(int length) {
        // Generate sample data with trend, seasonality, and noise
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


### 2.2 Time Series Filtering

Moving average, exponential smoothing, Gaussian, and median filters. Each returns a `FilterResult` whose `snr` is a simple signal-to-noise ratio computed from the filtered output and its residual.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class TimeSeriesFilteringExample {
    public static void main(String[] args) {
        // Create sample data with noise
        IVector<Double> cleanData = generateCleanSignal(100);
        IVector<Double> noisyData = cleanData.add(Linalg.randn(100).multiplyByScalar(0.2));
        TimeSeriesData timeSeries = TSA.data(noisyData, "signal");

        // Moving average filtering
        System.out.println("=== Moving Average Filtering ===");
        FilterResult maResult = TSA.filter.movingAverage(
            noisyData, 5);

        System.out.println("Filter Type: " + maResult.filterType);
        System.out.println("SNR: " + maResult.snr);
        System.out.println("Filtered Length: " + maResult.filtered.length());

        // Exponential smoothing filtering
        System.out.println("\n=== Exponential Smoothing Filtering ===");
        FilterResult esResult = TSA.filter.expSmooth(
            noisyData, 0.3);

        System.out.println("Filter Type: " + esResult.filterType);
        System.out.println("SNR: " + esResult.snr);

        // Gaussian filtering
        System.out.println("\n=== Gaussian Filtering ===");
        FilterResult gaussianResult = TSA.filter.gaussian(
            noisyData, 1.0);

        System.out.println("Filter Type: " + gaussianResult.filterType);
        System.out.println("SNR: " + gaussianResult.snr);

        // Median filtering
        System.out.println("\n=== Median Filtering ===");
        FilterResult medianResult = TSA.filter.median(
            noisyData, 5);

        System.out.println("Filter Type: " + medianResult.filterType);
        System.out.println("SNR: " + medianResult.snr);
    }

    private static IVector<Double> generateCleanSignal(int length) {
        // Generate clean signal
        IVector<Double> signal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            double t = i / 10.0;
            signal.set(i, Math.sin(2 * Math.PI * t) + 0.5 * Math.sin(4 * Math.PI * t));
        }
        return signal;
    }
}
```


> **Note**: `TSA.filter.movingAverage`, `TSA.filter.median`, `TSA.filter.gaussian`, and `TSA.filter.expSmooth` all forward their tuning arguments (window / sigma / alpha) to the underlying filter — changing the argument changes the output.

### 2.3 ARIMA Model Forecasting

`TSA.forecast.arima` fits a `UnifiedARIMAModel` and returns a `ForecastResult` with a real point forecast and real in-sample error metrics. `TSA.forecast.holtWinters` is shown alongside it as a seasonal alternative.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.ForecastResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class ARIMAForecastingExample {
    public static void main(String[] args) {
        // Create sample data
        IVector<Double> data = generateARIMASample(100);
        TimeSeriesData timeSeries = TSA.data(data, "value");

        // ARIMA(1,1,1) call shape
        System.out.println("=== ARIMA(1,1,1) Model Forecasting ===");
        ForecastResult arimaResult = TSA.forecast.arima(
            data, 1, 1, 1, 20, 0.95);

        System.out.println("Forecast: " + arimaResult.forecast);
        System.out.println("Lower Bound: " + arimaResult.lowerBound);
        System.out.println("Upper Bound: " + arimaResult.upperBound);
        // Point forecast and mse/mae/mape are real values. Confidence bounds
        // widen with the horizon.
        System.out.println("Forecast steps: " + arimaResult.forecast.length());

        // Working alternative: Holt-Winters (real point forecast + real error metrics)
        System.out.println("\n=== Holt-Winters Forecasting ===");
        ForecastResult hwResult = TSA.forecast.holtWinters(
            data, 0.3, 0.1, 0.1, 12, 20, 0.95);
        System.out.println("Forecast: " + hwResult.forecast);
        System.out.println("MSE: " + hwResult.mse);
        System.out.println("MAE: " + hwResult.mae);
        System.out.println("Forecast steps: " + hwResult.forecast.length());
    }

    private static IVector<Double> generateARIMASample(int length) {
        // Generate sample data from ARIMA(1,1,1) process
        IVector<Double> data = Linalg.zeros(length);
        IVector<Double> noise = Linalg.randn(length).multiplyByScalar(0.1);

        // Initialize
        data.set(0, noise.get(0));

        // ARIMA(1,1,1) process
        for (int i = 1; i < length; i++) {
            double value = 0.7 * data.get(i-1) + noise.get(i) + 0.3 * noise.get(i-1);
            data.set(i, value);
        }

        return data;
    }
}
```


> **Note**: `TSA.forecast.arima(...)` returns a real point forecast and filled `mse` / `mae` / `mape` (in-sample fitted metrics). The confidence bounds are real and widen with the horizon. Error metrics are in-sample fitted values — use them to rank candidate orders on the same series, not as out-of-sample performance.

> **Note**: `TSA.forecast.auto(...)` races simple moving average, exponential smoothing, ARIMA(1,1,1), and linear trend, and returns whichever candidate has the lowest in-sample MSE. The returned `getModelType()` reflects the actual winner (for example `LINEAR_TREND` or `EXPONENTIAL_SMOOTHING`), not a hard-coded ARIMA. Sections 3.1 and 3.2 call `holtWinters` / `linearTrend` explicitly to demonstrate those models, not because `auto` is broken.

## Part 3: Advanced Applications

### 3.1 Complete Analysis Workflow

A full pipeline: preprocess → decompose → filter → forecast → diagnose → report. `AnalysisResult` is a **top-level** type (`com.yishape.lab.math.timeseries.AnalysisResult`), not a nested class of `TimeSeriesAnalyzer`.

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
        // 1. Create complex time series data
        IVector<Double> data = generateComplexTimeSeries(200);
        TimeSeriesData timeSeries = TSA.data(data, "complex_signal");

        System.out.println("=== Complete Time Series Analysis Workflow ===");

        // 2. Data preprocessing
        System.out.println("\n--- Step 1: Data Preprocessing ---");
        TimeSeriesData preprocessed = preprocessData(timeSeries);
        System.out.println("Preprocessing completed, data length: " + preprocessed.getLength());

        // 3. Time series decomposition
        System.out.println("\n--- Step 2: Time Series Decomposition ---");
        DecompositionResult decomposition =
            TSA.decompose.classical(
                preprocessed.getVariable(0), 12,
                TimeSeriesDecomposition.DecompositionModel.ADDITIVE);

        System.out.println("Trend Strength: " + decomposition.trendStrength);
        System.out.println("Seasonal Strength: " + decomposition.seasonalStrength);
        System.out.println("Residual Strength: " + decomposition.residualStrength);

        // 4. Filtering
        System.out.println("\n--- Step 3: Filtering ---");
        FilterResult filtering =
            TSA.filter.movingAverage(preprocessed.getVariable(0), 3);

        System.out.println("Filter Type: " + filtering.filterType);
        System.out.println("SNR: " + filtering.snr);

        // 5. Forecasting (Holt-Winters shown explicitly; TSA.forecast.auto
        //    picks the lowest-MSE candidate across models)
        System.out.println("\n--- Step 4: Forecasting ---");
        ForecastResult forecast =
            TSA.forecast.holtWinters(filtering.filtered, 0.3, 0.1, 0.1, 12, 30, 0.95);

        System.out.println("Forecast steps: " + forecast.forecast.length());
        System.out.println("MSE: " + forecast.mse);
        System.out.println("MAE: " + forecast.mae);

        // 6. Model diagnostics
        System.out.println("\n--- Step 5: Model Diagnostics ---");
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(data, "complex_signal");
        // AnalysisResult is a top-level type (not nested in TimeSeriesAnalyzer)
        AnalysisResult analysis = analyzer.quickAnalyze();

        if (analysis.diagnostics != null) {
            System.out.println("Diagnostics completed");
        }

        // 7. Generate analysis report
        System.out.println("\n--- Step 6: Generate Analysis Report ---");
        String report = analyzer.exportReport("text");
        System.out.println(report);
    }

    private static IVector<Double> generateComplexTimeSeries(int length) {
        // Generate complex time series with trend, seasonality, cyclicity, and noise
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
        // Simplified data preprocessing
        IVector<Double> data = timeSeries.getVariable(0);

        // Remove outliers (meanValue/stdValue return scalars; mean()/std() return IVector)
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


> **Note**: `analyzer.exportReport("text")` prints a long bilingual report including `LocalDateTime.now()` timestamps, so its exact text differs on every run. The stationarity flag is a formal ADF unit-root test (section 1.2). The remaining diagnostics (Shapiro-Wilk, Breusch-Pagan, ARCH-LM, Ljung-Box) use simplified in-library p-value approximations.

### 3.2 Multivariate Time Series Analysis

Build a multi-column `TimeSeriesData` with `TSA.data(IMatrix, String[], LocalDateTime[])`, analyze each variable, then compute a correlation matrix.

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
        TimeSeriesData multiTimeSeries = TSA.data(data, columnNames, timestamps);

        System.out.println("=== Multivariate Time Series Analysis ===");
        System.out.println("Data Shape: " + multiTimeSeries.getLength() + " x " + multiTimeSeries.getNumVariables());

        // Analyze each variable
        for (String columnName : columnNames) {
            System.out.println("\n--- Analyzing Variable: " + columnName + " ---");

            // Univariate analysis
            IVector<Double> variable = multiTimeSeries.getVariable(columnName);
            TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(variable, columnName);

            // Basic statistics
            Map<String, Object> stats = analyzer.getDataStatistics();
            System.out.println("Mean: " + stats.get("mean"));
            System.out.println("Standard Deviation: " + stats.get("std"));
            System.out.println("Is Stationary: " + stats.get("isStationary"));

            // Trend analysis
            Map<String, Object> trend = analyzer.getTrendAnalysis();
            System.out.println("Trend Strength: " + trend.get("strength"));

            // Seasonal analysis
            Map<String, Object> seasonal = analyzer.getSeasonalAnalysis(12);
            System.out.println("Seasonal Strength: " + seasonal.get("strength"));
            System.out.println("Has Seasonality: " + seasonal.get("hasSeasonality"));

            // Forecasting (linear trend shown explicitly; TSA.forecast.auto
            // picks the lowest-MSE candidate)
            ForecastResult forecast =
                TSA.forecast.linearTrend(variable, 10, 0.95);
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


> **Note**: the per-variable forecast MSE printed above comes from `TSA.forecast.linearTrend`, whose in-sample fitted MSE is real and varies per run (90 samples on this synthetic data span ≈ 0.05–0.38). Note also the console-label convention used throughout this document: the presentation labels the examples print (this MSE label, and the statistics, trend, and strength labels elsewhere) follow the tree language — English in this tree, Chinese in the Chinese tree. Data-bearing literals (numbers, identifiers, and column names used as data) stay identical in both trees.

### 3.3 Advanced Filtering and Decomposition Techniques

Frequency-domain filtering (high-pass, adaptive) plus X-13ARIMA-SEATS, STL, and wavelet decomposition.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.DecompositionResult;
import com.yishape.lab.math.timeseries.FilterResult;
import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;

public class AdvancedFilteringDecompositionExample {
    public static void main(String[] args) {
        // Create complex signal
        IVector<Double> data = generateComplexSignal(200);
        TimeSeriesData timeSeries = TSA.data(data, "complex_signal");

        System.out.println("=== Advanced Filtering and Decomposition Techniques ===");

        // Frequency domain filtering
        System.out.println("\n--- Frequency Domain Filtering ---");

        // High pass filtering (stable near this cutoff at DEFAULT_SR=1.0, order 4)
        FilterResult hpResult = TSA.filter.highPass(
            data, 0.01, 4);
        System.out.println("High-Pass SNR: " + hpResult.snr);

        // Adaptive filtering
        FilterResult adaptiveResult = TSA.filter.adaptive(
            data, 0.1);
        System.out.println("Adaptive Filter SNR: " + adaptiveResult.snr);

        // Advanced decomposition techniques
        System.out.println("\n--- Advanced Decomposition Techniques ---");

        // X-13ARIMA-SEATS decomposition
        DecompositionResult x13Result =
            TSA.decompose.x13(data, 12);
        System.out.println("X-13ARIMA-SEATS - Trend Strength: " + x13Result.trendStrength);
        System.out.println("X-13ARIMA-SEATS - Seasonal Strength: " + x13Result.seasonalStrength);

        // STL decomposition
        DecompositionResult stlResult =
            TSA.decompose.stl(data, 12, 7, 21);
        System.out.println("STL - Trend Strength: " + stlResult.trendStrength);
        System.out.println("STL - Seasonal Strength: " + stlResult.seasonalStrength);

        // Wavelet decomposition applies the named wavelet basis; waveletType and
        // levels both affect the result.
        DecompositionResult waveletResult =
            TSA.decompose.wavelet(data, "db4", 4);
        System.out.println("Wavelet Decomposition - Trend Strength: " + waveletResult.trendStrength);
        System.out.println("Wavelet Decomposition - Seasonal Strength: " + waveletResult.seasonalStrength);
    }

    private static IVector<Double> generateComplexSignal(int length) {
        // Generate complex signal with multiple frequency components
        IVector<Double> signal = Linalg.zeros(length);

        for (int i = 0; i < length; i++) {
            double t = i / 10.0;
            double value = 0.0;

            // Low frequency component
            value += Math.sin(2 * Math.PI * t / 20);

            // Medium frequency component
            value += 0.5 * Math.sin(2 * Math.PI * t / 5);

            // High frequency component
            value += 0.2 * Math.sin(2 * Math.PI * t / 1);

            // Noise
            value += 0.1 * (Math.random() - 0.5);

            signal.set(i, value);
        }

        return signal;
    }
}
```


> **Note**: `TSA.filter.lowPass(data, cutoff, order)`, `highPass`, and `bandPass` are stable Butterworth designs at `DEFAULT_SR=1.0`. On the 200-sample multi-tone signal above with order 4, 8 noise draws give max|y| in the 0.99–1.59 range at cutoffs 0.01/0.05/0.1 (lowPass), 0.23–1.89 (highPass), and ≈ 0.17 for `bandPass(0.1, 0.3, 4)` — no divergence at any tested cutoff. Cutoff is normalized to `DEFAULT_SR=1.0`; if your sample rate differs, scale the cutoff accordingly.

> **Note**: `TSA.decompose.wavelet(data, waveletType, levels)` performs a real discrete wavelet decomposition. `waveletType` selects the basis (`"haar"`, `"db1"`..`"db10"`; unknown names throw `IllegalArgumentException`) and `levels` sets the decomposition depth — both parameters change the resulting trend/seasonal/residual strength scores. The trend is reconstructed from the approximation coefficients (it is not the raw input). For classical seasonal decomposition, `TSA.decompose.stl(...)`, `classical(...)`, and `x13(...)` remain available.

## Helper Methods

Reference helper implementations. Each complete example above keeps its own private copy of the helpers it needs — `generateSeasonalComponent` appears privately in sections 1.2, 2.1, and 3.1. The `List<LocalDateTime>` timestamp builder below is a conversion reference only: section 3.2 uses a `LocalDateTime[]` variant directly, because `TSA.data(...)` accepts arrays (convert a `List` with `timestamps.toArray(new LocalDateTime[0])`).

```java
// Helper method for generating timestamps (TSA.data takes LocalDateTime[] -
// convert with timestamps.toArray(new LocalDateTime[0]) when needed)
private static List<LocalDateTime> generateTimestamps(int length) {
    List<LocalDateTime> timestamps = new ArrayList<>();
    LocalDateTime startTime = LocalDateTime.now().minusDays(length);
    for (int i = 0; i < length; i++) {
        timestamps.add(startTime.plusDays(i));
    }
    return timestamps;
}

// Helper method for generating seasonal component
private static IVector<Double> generateSeasonalComponent(int length, int period) {
    IVector<Double> seasonal = Linalg.zeros(length);
    for (int i = 0; i < length; i++) {
        seasonal.set(i, Math.sin(2 * Math.PI * i / period) * 0.5);
    }
    return seasonal;
}
```


## See Also

- [Time-Series-Analysis](../Time-Series-Analysis.md) — topic guide for the `TSA` facade
- [Signal-Processing-Examples](Signal-Processing-Examples.md) — signal generation, filtering, and spectral analysis
- [Signal-Processing](../Signal-Processing.md) — topic guide for the `Signals` facade
