# Math Utilities Examples

**English** | [简体中文](../../zh/examples/Math-Utilities-Examples.md)

Runnable examples for the `RereMathUtil` utility class — type conversion,
random sampling, special functions, combinatorics, and a small data
preprocessing pipeline.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Basic Examples](#basic-examples)
- [Probability and Combinatorics Examples](#probability-and-combinatorics-examples)
- [Special Function Examples](#special-function-examples)
- [Array Statistics Examples](#array-statistics-examples)
- [Practical Application Examples](#practical-application-examples)
- [Summary](#summary)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

This document provides detailed usage examples for `RereMathUtil`, the
low-level math helper class behind the `Linalg` and `Stats` facades. Each
class below is complete and runnable. Prefer `Linalg` when you need vector or
matrix instances, and `Stats` when you need distributions or tests.

## Quick Start

The smallest complete example — convert arrays, draw a sample, evaluate a
special function:

```java
import com.yishape.lab.math.RereMathUtil;

public class MathUtilExamplesQuickStart {
    public static void main(String[] args) {
        double[] darr = RereMathUtil.floatToDouble(new float[]{1.5f, 2.5f});
        double gamma5 = RereMathUtil.gamma(5.0);               // ~24 (4!)
        boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);  // true

        System.out.println("darr[0]: " + darr[0]);             // 1.5
        System.out.println("gamma(5): " + gamma5);             // ~24 (4!)
        System.out.println("isClose: " + close);               // true
    }
}
```

## Basic Examples

### Type Conversion

```java
import com.yishape.lab.math.RereMathUtil;

import java.util.Arrays;

public class TypeConversionExample {
    public static void main(String[] args) {
        System.out.println("=== Type Conversion Functions ===");

        // 1. Primitive array conversion
        System.out.println("1. Array Type Conversion");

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

        // Truncates the fractional part toward zero
        int[] doubleToIntArray = RereMathUtil.doubleToInt(doubleArray);
        System.out.println("double[] -> int[]: " + Arrays.toString(doubleToIntArray));

        int[] floatToIntArray = RereMathUtil.floatToInt(floatArray);
        System.out.println("float[] -> int[]: " + Arrays.toString(floatToIntArray));

        // 2. Wrapper class conversion
        System.out.println("\n2. Wrapper Class Conversion");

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

        // 3. 2D array conversion
        System.out.println("\n3. 2D Array Conversion");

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

### Random Number Generation

```java
import com.yishape.lab.math.RereMathUtil;

import java.util.Arrays;

public class RandomNumberExample {
    public static void main(String[] args) {
        System.out.println("=== Random Number Generation ===");

        // 1. Random arrays
        System.out.println("1. Random Array Generation");

        float[] randomFloats = RereMathUtil.generateRandomFloats(10);
        System.out.println("random float[10]: " + Arrays.toString(randomFloats));

        // Seeded — the same seed reproduces the same values
        float[] randomFloatsSeeded = RereMathUtil.generateRandomFloats(42L, 10);
        System.out.println("seeded float[10] (seed 42): " + Arrays.toString(randomFloatsSeeded));

        // Half-open range [start, end)
        int[] randomInts = RereMathUtil.generateRandomInts(1, 101, 10);
        System.out.println("random int[10] in [1, 101): " + Arrays.toString(randomInts));

        int[] randomIntsSeeded = RereMathUtil.generateRandomInts(42L, 1, 101, 10);
        System.out.println("seeded int[10] (seed 42): " + Arrays.toString(randomIntsSeeded));

        // 2. Normal samples
        System.out.println("\n2. Normal Distribution Samples");

        double[] normalSamples = new double[10];
        for (int i = 0; i < 10; i++) {
            normalSamples[i] = RereMathUtil.normalSample(0.0, 1.0);
        }
        System.out.println("standard normal draws: " + Arrays.toString(normalSamples));

        double[] customNormalSamples = new double[10];
        for (int i = 0; i < 10; i++) {
            customNormalSamples[i] = RereMathUtil.normalSample(5.0, 2.0);
        }
        System.out.println("normal(mean=5, std=2) draws: " + Arrays.toString(customNormalSamples));

        // 3. Seed reproducibility
        System.out.println("\n3. Seed Reproducibility");

        int[] randomInts1 = RereMathUtil.generateRandomInts(42L, 1, 101, 5);
        int[] randomInts2 = RereMathUtil.generateRandomInts(42L, 1, 101, 5);
        System.out.println("seed 42, run 1: " + Arrays.toString(randomInts1));
        System.out.println("seed 42, run 2: " + Arrays.toString(randomInts2));
        System.out.println("same seed equal? " + Arrays.equals(randomInts1, randomInts2));

        int[] randomInts3 = RereMathUtil.generateRandomInts(123L, 1, 101, 5);
        System.out.println("seed 123: " + Arrays.toString(randomInts3));
        System.out.println("different seed equal? " + Arrays.equals(randomInts1, randomInts3));
    }
}
```

## Probability and Combinatorics Examples

### Probability Distribution Functions

```java
import com.yishape.lab.math.RereMathUtil;

public class ProbabilityDistributionExample {
    public static void main(String[] args) {
        System.out.println("=== Probability Distribution Functions ===");

        // 1. Gamma and beta
        System.out.println("1. Gamma and Beta Functions");

        double gamma5 = RereMathUtil.gamma(5.0);
        double gamma10 = RereMathUtil.gamma(10.0);
        System.out.println("gamma(5) = " + gamma5);      // ~24 (4!)
        System.out.println("gamma(10) = " + gamma10);    // ~9! = 362880

        double beta23 = RereMathUtil.beta(2.0, 3.0);
        double beta55 = RereMathUtil.beta(5.0, 5.0);
        System.out.println("beta(2,3) = " + beta23);     // ~0.08333
        System.out.println("beta(5,5) = " + beta55);     // ~0.0015873

        // 2. Incomplete functions
        System.out.println("\n2. Incomplete Functions");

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

        // 3. Error function and inverse normal CDF
        System.out.println("\n3. Error Function and Inverse Normal CDF");

        double erf1 = RereMathUtil.erf(1.0);
        double erf2 = RereMathUtil.erf(2.0);
        System.out.println("erf(1.0) = " + erf1);        // ~0.8427
        System.out.println("erf(2.0) = " + erf2);        // ~0.9953

        double invNormal95 = RereMathUtil.inverseNormalCDF(0.95);
        double invNormal99 = RereMathUtil.inverseNormalCDF(0.99);
        System.out.println("probit(0.95) = " + invNormal95);  // ~1.64485
        System.out.println("probit(0.99) = " + invNormal99);  // ~2.32635
    }
}
```

### Combinatorics Functions

```java
import com.yishape.lab.math.RereMathUtil;

public class CombinatoricsExample {
    public static void main(String[] args) {
        System.out.println("=== Combinatorics Functions ===");

        // 1. Combinations
        System.out.println("1. Combinations");

        long c10_3 = RereMathUtil.combination(10, 3);
        long c20_5 = RereMathUtil.combination(20, 5);
        System.out.println("C(10,3) = " + c10_3);       // 120
        System.out.println("C(20,5) = " + c20_5);       // 15504

        // Log-space form avoids overflow for large n
        double logC100_50 = RereMathUtil.logCombination(100, 50);
        double logC200_100 = RereMathUtil.logCombination(200, 100);
        System.out.println("ln C(100,50) = " + logC100_50);
        System.out.println("ln C(200,100) = " + logC200_100);

        // 2. Factorials
        System.out.println("\n2. Factorials");

        long fact10 = RereMathUtil.factorial(10);
        long fact15 = RereMathUtil.factorial(15);
        System.out.println("10! = " + fact10);           // 3628800
        System.out.println("15! = " + fact15);           // 1307674368000

        double logFact100 = RereMathUtil.logFactorial(100);
        double logFact1000 = RereMathUtil.logFactorial(1000);
        System.out.println("ln 100! = " + logFact100);
        System.out.println("ln 1000! = " + logFact1000);

        // 3. Stirling numbers of the second kind
        System.out.println("\n3. Stirling Numbers");

        double s52 = RereMathUtil.stirlingNumber2(5, 2);
        double s73 = RereMathUtil.stirlingNumber2(7, 3);
        double s84 = RereMathUtil.stirlingNumber2(8, 4);
        System.out.println("S(5,2) = " + s52);           // 15.0
        System.out.println("S(7,3) = " + s73);           // 301.0
        System.out.println("S(8,4) = " + s84);           // 1701.0

        // 4. Applied example: binomial probability via log-space
        System.out.println("\n4. Applied Example");

        int n = 20;
        int k = 5;
        double p = 0.3;

        double logProb = RereMathUtil.logCombination(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p);
        double prob = Math.exp(logProb);
        System.out.println("binomial P(X=" + k + ") = " + prob);

        double lambda = n * p;
        double poissonProb = Math.exp(-lambda + k * Math.log(lambda) - RereMathUtil.logFactorial(k));
        System.out.println("Poisson approximation P(X=" + k + ") = " + poissonProb);
    }
}
```

## Special Function Examples

### Special Mathematical Functions

```java
import com.yishape.lab.math.RereMathUtil;

public class SpecialFunctionsExample {
    public static void main(String[] args) {
        System.out.println("=== Special Functions ===");

        // 1. Gamma and beta
        System.out.println("1. Gamma and Beta Functions");
        double gamma5 = RereMathUtil.gamma(5.0);               // ~24 (4!)
        double beta23 = RereMathUtil.beta(2.0, 3.0);           // ~0.08333
        System.out.println("gamma(5) = " + gamma5);
        System.out.println("beta(2,3) = " + beta23);

        double igamma = RereMathUtil.incompleteGamma(2.0, 1.0);
        double ibeta = RereMathUtil.incompleteBeta(2.0, 3.0, 0.5);
        System.out.println("incompleteGamma(2,1) = " + igamma);
        System.out.println("incompleteBeta(2,3,0.5) = " + ibeta);

        // 2. Error function and inverse normal CDF
        System.out.println("\n2. Error Function and Inverse Normal");
        double erf1 = RereMathUtil.erf(1.0);
        double invNormal95 = RereMathUtil.inverseNormalCDF(0.95);
        System.out.println("erf(1.0) = " + erf1);
        System.out.println("probit(0.95) = " + invNormal95);

        // 3. Sigmoid
        System.out.println("\n3. Sigmoid");
        double[] xs = {-2.0, -1.0, 0.0, 1.0, 2.0};
        for (double x : xs) {
            System.out.printf("sigmoid(%.1f) = %.4f%n", x, RereMathUtil.sigmoid(x));
        }

        // 4. Floating-point comparison
        System.out.println("\n4. Floating-Point Comparison");
        System.out.println("isClose(1.0, 1.000001): " + RereMathUtil.isClose(1.0, 1.000001));  // true
        System.out.println("isClose(1.0, 1.1): " + RereMathUtil.isClose(1.0, 1.1));            // false
    }
}
```

## Array Statistics Examples

### Vector and Matrix Statistics

`sum()`, `mean()`, `std()`, `min()`, and `max()` on vectors return 1-element
vectors; use the `*Value()` forms for scalars. `skewness()` and `kurtosis()`
return `double` directly.

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class StatisticalFunctionsExample {
    public static void main(String[] args) {
        System.out.println("=== Statistical Functions ===");

        // 1. Vector statistics
        System.out.println("1. Vector Statistics");

        float[] data = {1.2f, 3.4f, 5.6f, 7.8f, 9.0f, 2.1f, 4.3f, 6.5f, 8.7f, 0.9f};
        System.out.println("data: " + Arrays.toString(data));

        IVector<Float> dataVector = Linalg.vector(data);
        System.out.println("data vector: " + dataVector);

        double vectorSum = dataVector.sumValue();
        double vectorMean = dataVector.meanValue();
        double vectorStdDev = dataVector.stdValue();
        double vectorVariance = vectorStdDev * vectorStdDev;

        System.out.println("sum: " + vectorSum);
        System.out.println("mean: " + vectorMean);
        System.out.println("variance (std^2): " + vectorVariance);
        System.out.println("std: " + vectorStdDev);

        // 2. Matrix statistics
        System.out.println("\n2. Matrix Statistics");

        float[][] matrixData = {
                {1.1f, 2.2f, 3.3f},
                {4.4f, 5.5f, 6.6f},
                {7.7f, 8.8f, 9.9f}
        };
        IMatrix<Float> dataMatrix = Linalg.matrix(matrixData);
        System.out.println("data matrix: " + dataMatrix);

        double matrixSum = dataMatrix.sumValue();
        double matrixMean = dataMatrix.meanValue();

        System.out.println("matrix sum: " + matrixSum);
        System.out.println("matrix mean: " + matrixMean);

        // 3. Skewness and kurtosis
        System.out.println("\n3. Skewness and Kurtosis");

        float[] randomData = RereMathUtil.generateRandomFloats(100);
        System.out.println("generated 100 random floats");

        IVector<Float> randomVec = Linalg.vector(randomData);
        double dataSkew = randomVec.skewness();
        double dataKurt = randomVec.kurtosis();

        System.out.println("skewness: " + dataSkew);
        System.out.println("kurtosis: " + dataKurt);
    }
}
```

### Array Transformation and Statistics

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class ArrayOperationsExample {
    public static void main(String[] args) {
        System.out.println("=== Array Operations ===");

        // 1. Type conversion
        System.out.println("1. Type Conversion");

        Float[] boxedArray = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        float[] primitiveArray = RereMathUtil.toPrimitive(boxedArray);
        System.out.println("Float[] -> float[]: " + Arrays.toString(primitiveArray));

        double[] doubleArray = RereMathUtil.floatToDouble(primitiveArray);
        System.out.println("float[] -> double[]: " + Arrays.toString(doubleArray));

        // 2. Random vectors
        System.out.println("\n2. Random Number Generation");

        float[] randomFloats = RereMathUtil.generateRandomFloats(10);
        IVector<Float> randomVec = Linalg.vector(randomFloats);
        System.out.println("10 random floats: " + randomVec);
        System.out.println("mean: " + randomVec.meanValue());
        System.out.println("std: " + randomVec.stdValue());

        // 3. Vector statistics and sorting
        System.out.println("\n3. Array Statistics");

        float[] data = {1.2f, 3.4f, 5.6f, 7.8f, 9.0f};
        IVector<Float> dataVector = Linalg.vector(data);
        System.out.println("data: " + dataVector);
        System.out.println("sum: " + dataVector.sumValue());
        System.out.println("mean: " + dataVector.meanValue());
        System.out.println("min: " + dataVector.minValue());
        System.out.println("max: " + dataVector.maxValue());
        System.out.println("std: " + dataVector.stdValue());
        System.out.println("skewness: " + dataVector.skewness());
        System.out.println("kurtosis: " + dataVector.kurtosis());
        System.out.println("sorted: " + dataVector.sort());
    }
}
```

## Practical Application Examples

### Data Preprocessing

```java
import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class DataPreprocessingExample {
    public static void main(String[] args) {
        System.out.println("=== Data Preprocessing ===");

        // 1. Simulate a noisy dataset
        System.out.println("1. Simulate Dataset");

        int samples = 1000;
        float[] trueValues = new float[samples];
        float[] noise = new float[samples];
        float[] noisyData = new float[samples];

        for (int i = 0; i < samples; i++) {
            trueValues[i] = (float) i / samples * 10.0f;
            noise[i] = (float) RereMathUtil.normalSample(0.0, 0.5);
            noisyData[i] = trueValues[i] + noise[i];
        }

        System.out.println("generated " + samples + " samples");
        IVector<Float> noisyVec = Linalg.vector(noisyData);
        System.out.println("range: [" + noisyVec.minValue() + ", " + noisyVec.maxValue() + "]");

        // 2. Outlier detection (3-sigma rule)
        System.out.println("\n2. Data Cleaning");

        double mean = noisyVec.meanValue();
        double std = noisyVec.stdValue();
        double threshold = 3.0;

        int outlierCount = 0;
        for (float value : noisyData) {
            if (Math.abs(value - mean) > threshold * std) {
                outlierCount++;
            }
        }

        System.out.println("outliers: " + outlierCount);
        System.out.println("outlier ratio: " + (outlierCount * 100.0 / samples) + "%");

        // 3. Z-score standardization
        System.out.println("\n3. Standardization");

        float[] zScoreData = new float[samples];
        for (int i = 0; i < samples; i++) {
            zScoreData[i] = (float) ((noisyData[i] - mean) / std);
        }
        IVector<Float> zScoreVec = Linalg.vector(zScoreData);
        System.out.println("after z-score, mean: " + zScoreVec.meanValue());
        System.out.println("after z-score, std: " + zScoreVec.stdValue());

        // Min-Max normalization
        double minVal = noisyVec.minValue();
        double maxVal = noisyVec.maxValue();
        float[] minMaxData = new float[samples];
        for (int i = 0; i < samples; i++) {
            minMaxData[i] = (float) ((noisyData[i] - minVal) / (maxVal - minVal));
        }
        IVector<Float> minMaxVec = Linalg.vector(minMaxData);
        System.out.println("after min-max, min: " + minMaxVec.minValue());
        System.out.println("after min-max, max: " + minMaxVec.maxValue());

        // 4. Polynomial features
        System.out.println("\n4. Feature Engineering");

        float[] x = new float[100];
        for (int i = 0; i < 100; i++) {
            x[i] = -2.0f + 4.0f * i / 99.0f;  // linear space from -2 to 2
        }
        float[] xSquared = new float[x.length];
        float[] xCubed = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            xSquared[i] = x[i] * x[i];
            xCubed[i] = x[i] * x[i] * x[i];
        }

        System.out.println("feature lengths: x=" + x.length
                + ", x^2=" + xSquared.length + ", x^3=" + xCubed.length);

        // 5. Random sampling of indices (with replacement)
        System.out.println("\n5. Data Sampling");

        int sampleSize = 100;
        int[] randomIndices = RereMathUtil.generateRandomInts(0, samples, sampleSize);
        float[] sampledData = new float[sampleSize];
        for (int i = 0; i < sampleSize; i++) {
            sampledData[i] = noisyData[randomIndices[i]];
        }

        System.out.println("sampled " + sampleSize + " values");
        IVector<Float> sampledVec = Linalg.vector(sampledData);
        System.out.println("sample range: [" + sampledVec.minValue() + ", " + sampledVec.maxValue() + "]");
    }
}
```

## Summary

These examples cover the main `RereMathUtil` entry points. In practice:

1. **Pick the right type**: convert with the primitive helpers, not ad-hoc loops
2. **Mind precision**: `float` is fine for bulk buffers, `double` for math
3. **Seed when it matters**: use the seeded overloads for reproducible runs
4. **Prefer log-space**: `logCombination` / `logFactorial` for large `n`
5. **Use the scalar forms**: `sumValue()`, `meanValue()`, `stdValue()`,
   `minValue()`, `maxValue()` on vectors

---

**Math utilities examples** — from basics to pipelines, the working knowledge
for `RereMathUtil`.

## Examples

These snippets are the example companion to the topic guide
[`../Math-Utilities.md`](../Math-Utilities.md). Each class below is a complete
program you can copy and run.

## See Also

- [`../Math-Utilities.md`](../Math-Utilities.md) — `RereMathUtil` API guide
- [Vector-Examples.md](Vector-Examples.md) — vector examples (`Linalg`, `IVector`)
- [Matrix-Examples.md](Matrix-Examples.md) — matrix examples
- [`../Vector-Operations.md`](../Vector-Operations.md) — vector API guide
- [`../Matrix-Operations.md`](../Matrix-Operations.md) — matrix API guide
