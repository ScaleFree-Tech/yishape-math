# Vector Examples

**English** | [简体中文](../../zh/examples/Vector-Examples.md)

Runnable examples for the `Linalg` facade and the `IVector<T>` interface —
create vectors, run statistics, slice, chain calls, and wire them into small
pipelines.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Basic Examples](#basic-examples)
- [Real-world Application Scenarios](#real-world-application-scenarios)
- [Performance Optimization Examples](#performance-optimization-examples)
- [Summary](#summary)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

This document provides detailed usage examples for the `IVector<T>` generic interface, covering various practical application scenarios to help users quickly master vector operations. It is recommended to use the `Linalg` factory class to create vector instances.

For 2D broadcasting, `.npy` I/O, and related entry points shared with matrices, see **Quick reference: broadcasting and related APIs** at the start of [Matrix-Examples.md](Matrix-Examples.md).

## Quick Start

The smallest complete example — create a vector, chain a few transforms, and
print a statistic:

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorExamplesQuickStart {
    public static void main(String[] args) {
        IVector<Double> v = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        Double mean = v.multiplyByScalar(2.0).addScalar(1.0).meanValue();
        System.out.println("mean: " + mean);  // 7.0  — (1..5)*2+1 = [3,5,7,9,11]
    }
}
```

## Basic Examples

### Example 1: Vector Creation and Basic Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorBasicExample {
    public static void main(String[] args) {
        // Create vectors
        System.out.println("=== Vector Creation ===");

        // Create from array
        IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        System.out.println("v1: " + v1);

        // Create range vector
        IVector<Double> v2 = Linalg.range(10);
        System.out.println("v2 (range 10): " + v2);

        // Create special vectors
        IVector<Double> v3 = Linalg.ones(5);
        System.out.println("v3 (ones 5): " + v3);

        IVector<Float> v4 = Linalg.zeros(5, Float.class);
        System.out.println("v4 (zeros 5): " + v4);

        IVector<Double> v5 = Linalg.rand(5);
        System.out.println("v5 (random 5): " + v5);

        // Create vector from single values
        IVector<Double> v6 = Linalg.vector(5.0);
        System.out.println("v6 (single value): " + v6);

        // Create vector from double array
        IVector<Double> v7 = Linalg.vector(new double[]{1.0, 2.0});
        System.out.println("v7 (two values): " + v7);

        // Create from primitive arrays
        IVector<Double> v8 = Linalg.vector(new int[]{1, 2, 3, 4});
        System.out.println("v8 (from int array): " + v8);

        // Basic mathematical operations
        System.out.println("\n=== Basic Mathematical Operations ===");

        // Vector addition
        IVector<Double> sum = v1.add(v3);
        System.out.println("v1 + v3 = " + sum);

        // Vector subtraction
        IVector<Double> diff = v1.sub(v3);
        System.out.println("v1 - v3 = " + diff);

        // Vector multiplication
        IVector<Double> product = v1.multiply(v3);
        System.out.println("v1 * v3 = " + product);

        // Inner product
        Double dotProduct = v1.innerProductValue(v3);
        System.out.println("v1 · v3 = " + dotProduct);

        // Row vector × matrix (np.dot(v, M) / v @ M); dot(IMatrix) ≡ mmul(IMatrix)
        IMatrix<Double> m = Linalg.matrix(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        IVector<Double> row = Linalg.vector(new double[]{1, 2, 3});
        IVector<Double> byMmul = row.mmul(m);
        IVector<Double> byDot = row.dot(m);
        System.out.println("row @ M (mmul): " + byMmul + " equals dot: " + byMmul.sub(byDot).norm2Value());

        // Outer product
        IMatrix<Double> outerProduct = v1.outer(v3);
        System.out.println("v1 ⊗ v3 = " + outerProduct);

        // Scalar operations
        System.out.println("\n=== Scalar Operations ===");

        // Scalar addition
        IVector<Double> scalarAdd = v1.addScalar(10.0);
        System.out.println("v1 + 10 = " + scalarAdd);

        // Scalar multiplication
        IVector<Double> scalarMul = v1.multiplyByScalar(2.0);
        System.out.println("v1 * 2 = " + scalarMul);

        // Scalar division
        IVector<Double> scalarDiv = v1.divideByScalar(2.0);
        System.out.println("v1 / 2 = " + scalarDiv);
    }
}
```

### Example 2: Statistical Operations

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorStatisticsExample {
    public static void main(String[] args) {
        // Create test data
        double[] data = {2.5, 4.8, 6.2, 3.9, 5.1, 7.3, 4.2, 6.8, 3.5, 5.9};
        IVector<Double> vector = Linalg.vector(data);
        
        System.out.println("=== Statistical Operations Example ===");
        System.out.println("data: " + vector);
        
        // Basic statistics
        Double sum = vector.sumValue();
        Double mean = vector.meanValue();
        Double variance = vector.varValue();
        Double std = vector.stdValue();
        
        System.out.println("sum: " + sum);
        System.out.println("mean: " + mean);
        System.out.println("variance: " + variance);
        System.out.println("std: " + std);
        
        // Min/Max
        Double min = vector.minValue();
        Double max = vector.maxValue();
        int minIndex = vector.argMin();
        int maxIndex = vector.argMax();
        
        System.out.println("min: " + min + " (index: " + minIndex + ")");
        System.out.println("max: " + max + " (index: " + maxIndex + ")");
        
        // Norms
        Double norm1 = vector.norm1Value();
        Double norm2 = vector.norm2Value();
        Double normInf = vector.normInf();
        
        System.out.println("L1 norm: " + norm1);
        System.out.println("L2 norm: " + norm2);
        System.out.println("inf norm: " + normInf);
        
        // Extended statistics
        Double median = vector.median();
        Double ptp = vector.ptpValue();
        Double skewness = vector.skewness();
        Double kurtosis = vector.kurtosis();
        
        System.out.println("median: " + median);
        System.out.println("ptp: " + ptp);
        System.out.println("skewness: " + skewness);
        System.out.println("kurtosis: " + kurtosis);
    }
}
```

### Example 3: Slicing and Indexing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorSlicingExample {
    public static void main(String[] args) {
        // Create test vector
        IVector<Double> vector = Linalg.range(20);
        System.out.println("original vector: " + vector);
        
        System.out.println("\n=== Slicing Operations ===");
        
        // Basic slicing
        IVector<Double> slice1 = vector.slice(5);
        System.out.println("slice(5): " + slice1);
        
        IVector<Double> slice2 = vector.slice(5, 15);
        System.out.println("slice(5, 15): " + slice2);
        
        IVector<Double> slice3 = vector.slice(0, 20, 2);
        System.out.println("slice(0, 20, 2): " + slice3);
        
        System.out.println("\n=== Fancy Indexing ===");
        
        // Integer indexing
        int[] indices = {0, 3, 7, 12, 18};
        IVector<Double> fancy1 = vector.fancyGet(indices);
        System.out.println("fancyGet([0, 3, 7, 12, 18]): " + fancy1);
        
        // Negative indexing
        int[] negativeIndices = {-1, -5, -10, -15, -20}; // last, 5th-, 10th-, 15th-, 20th-from-end elements
        IVector<Double> fancy3 = vector.fancyGet(negativeIndices);
        System.out.println("fancyGet([-1, -5, -10, -15, -20]): " + fancy3);
        
        // Mixed indexing
        int[] mixedIndices = {0, -1, 5, -5, 10, -10}; // mixed positive and negative indices
        IVector<Double> fancy4 = vector.fancyGet(mixedIndices);
        System.out.println("fancyGet([0, -1, 5, -5, 10, -10]): " + fancy4);
        
        // Boolean indexing
        boolean[] mask = new boolean[20];
        for (int i = 0; i < 20; i++) {
            mask[i] = (i % 2 == 0); // Even indices
        }
        IVector<Double> fancy2 = vector.booleanGet(mask);
        System.out.println("booleanGet(even indices): " + fancy2);
        
        // Conditional indexing
        System.out.println("\n=== Conditional Indexing ===");
        
        // Find elements greater than 10
        boolean[] greaterThan10 = new boolean[20];
        for (int i = 0; i < 20; i++) {
            greaterThan10[i] = (vector.get(i) > 10);
        }
        IVector<Double> result = vector.booleanGet(greaterThan10);
        System.out.println("elements > 10: " + result);
    }
}
```

### Example 4: Slice Expressions and Negative Indexing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorSliceExpressionExample {
    public static void main(String[] args) {
        // Create test vector
        IVector<Double> vector = Linalg.vector(new double[]{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
        System.out.println("original vector: " + vector);
        System.out.println("vector length: " + vector.length());
        
        System.out.println("\n=== Basic Slice Expressions ===");
        
        // Basic slicing
        IVector<Double> slice1 = vector.slice("1:5");      // from index 1 to 4 (excluding 5)
        System.out.println("slice(\"1:5\"): " + slice1);
        
        IVector<Double> slice2 = vector.slice("2:");       // from index 2 to the end
        System.out.println("slice(\"2:\"): " + slice2);
        
        IVector<Double> slice3 = vector.slice(":5");       // from start to index 4 (excluding 5)
        System.out.println("slice(\":5\"): " + slice3);
        
        IVector<Double> slice4 = vector.slice("::2");      // from start to end with step 2
        System.out.println("slice(\"::2\"): " + slice4);
        
        IVector<Double> slice5 = vector.slice("1:8:2");    // from index 1 to 7 with step 2
        System.out.println("slice(\"1:8:2\"): " + slice5);
        
        System.out.println("\n=== Negative Indexing Slicing ===");
        
        // Negative indexing slicing
        IVector<Double> slice6 = vector.slice("-3:");      // from last-3 to the end
        System.out.println("slice(\"-3:\"): " + slice6);
        
        IVector<Double> slice7 = vector.slice(":-2");      // from start to last-2 (exclusive)
        System.out.println("slice(\":-2\"): " + slice7);
        
        IVector<Double> slice8 = vector.slice("-5:-1");    // from last-5 to last-1 (exclusive)
        System.out.println("slice(\"-5:-1\"): " + slice8);
        
        IVector<Double> slice9 = vector.slice("-6:-1:2");  // from last-6 to last-1 with step 2
        System.out.println("slice(\"-6:-1:2\"): " + slice9);
        
        IVector<Double> slice10 = vector.slice("::-1");    // reverse the vector
        System.out.println("slice(\"::-1\"): " + slice10);
        
        System.out.println("\n=== Negative Indexing Access ===");
        
        // Negative indexing access
        System.out.println("vector.get(0): " + vector.get(0));     // first element
        System.out.println("vector.get(-1): " + vector.get(-1));   // last element
        System.out.println("vector.get(-2): " + vector.get(-2));   // second-to-last element
        System.out.println("vector.get(-5): " + vector.get(-5));   // fifth-from-end element
        
        System.out.println("\n=== Slice Expression Edge Cases ===");
        
        // Edge cases
        IVector<Double> slice11 = vector.slice("0:0");     // empty slice
        System.out.println("slice(\"0:0\"): " + slice11 + " (length: " + slice11.length() + ")");
        
        IVector<Double> slice12 = vector.slice("5:5");     // empty slice
        System.out.println("slice(\"5:5\"): " + slice12 + " (length: " + slice12.length() + ")");
        
        IVector<Double> slice13 = vector.slice("1:1");     // empty slice
        System.out.println("slice(\"1:1\"): " + slice13 + " (length: " + slice13.length() + ")");
        
        IVector<Double> slice14 = vector.slice("-1:-1");   // empty slice
        System.out.println("slice(\"-1:-1\"): " + slice14 + " (length: " + slice14.length() + ")");
        
        System.out.println("\n=== Slice Expression Error Handling ===");
        
        try {
            // Invalid slice expression
            vector.slice("1:2:3:4");  // more than 3 colons
        } catch (IllegalArgumentException e) {
            System.out.println("caught: " + e.getMessage());
        }
        
        try {
            // Invalid step
            vector.slice("1:5:0");    // step of 0
        } catch (IllegalArgumentException e) {
            System.out.println("caught: " + e.getMessage());
        }
        
        try {
            // Position access throws when out of range (slices clamp instead)
            vector.get(20);           // index out of range
        } catch (IndexOutOfBoundsException e) {
            System.out.println("caught: " + e.getMessage());
        }
        
        System.out.println("\n=== Practical Application Examples ===");
        
        // Get first half and second half
        IVector<Double> firstHalf = vector.slice(":" + (vector.length() / 2));
        IVector<Double> secondHalf = vector.slice((vector.length() / 2) + ":");
        System.out.println("first half: " + firstHalf);
        System.out.println("second half: " + secondHalf);
        
        // Get odd and even positioned elements
        IVector<Double> oddPositions = vector.slice("1::2");  // odd positions (indices 1,3,5,7,9)
        IVector<Double> evenPositions = vector.slice("::2");  // even positions (indices 0,2,4,6,8)
        System.out.println("odd positions: " + oddPositions);
        System.out.println("even positions: " + evenPositions);
        
        // Get middle part (excluding first and last)
        IVector<Double> middle = vector.slice("1:-1");
        System.out.println("middle: " + middle);
        
        // Get last few elements
        IVector<Double> lastThree = vector.slice("-3:");
        System.out.println("last three: " + lastThree);
    }
}
```

### Example 5: Universal Function Applications

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorUniversalFunctionsExample {
    public static void main(String[] args) {
        // Create test vector
        IVector<Double> vector = Linalg.vector(new double[]{0.5, 1.0, 1.5, 2.0, 2.5});
        System.out.println("original vector: " + vector);
        
        System.out.println("\n=== Mathematical Functions ===");
        
        // Basic mathematical functions
        IVector<Double> squared = vector.square();
        System.out.println("square: " + squared);
        
        IVector<Double> sqrt = vector.sqrt();
        System.out.println("sqrt: " + sqrt);
        
        IVector<Double> exp = vector.exp();
        System.out.println("exp: " + exp);
        
        IVector<Double> log = vector.log();
        System.out.println("log: " + log);
        
        IVector<Double> abs = vector.abs();
        System.out.println("abs: " + abs);
        
        System.out.println("\n=== Trigonometric Functions ===");
        
        // Trigonometric functions
        IVector<Double> sin = vector.sin();
        System.out.println("sin: " + sin);
        
        IVector<Double> cos = vector.cos();
        System.out.println("cos: " + cos);
        
        IVector<Double> tan = vector.tan();
        System.out.println("tan: " + tan);
        
        System.out.println("\n=== Rounding Functions ===");
        
        // Rounding functions
        IVector<Double> rounded = vector.round();
        System.out.println("round: " + rounded);
        
        IVector<Double> floored = vector.floor();
        System.out.println("floor: " + floored);
        
        IVector<Double> ceiled = vector.ceil();
        System.out.println("ceil: " + ceiled);
        
        System.out.println("\n=== Statistical Functions ===");
        
        // Standardization
        IVector<Double> standardized = vector.subScalar(vector.meanValue()).divideByScalar(vector.stdValue());
        System.out.println("standardized: " + standardized);
        
        // Verify standardization results
        Double stdMean = standardized.meanValue();
        Double stdStd = standardized.stdValue();
        System.out.println("mean after standardize: " + stdMean + " (should be near 0)");
        System.out.println("std after standardize: " + stdStd + " (should be near 1)");
    }
}
```

### Example 6: Method Chaining

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorChainingExample {
    public static void main(String[] args) {
        System.out.println("=== Method Chaining Example ===");
        
        // Complex method chaining
        IVector<Double> result = Linalg.range(100)                    // vector 0-99
            .slice(10, 90)                                              // take 10-89
            .multiplyByScalar(0.1)                                        // scale by 0.1
            .addScalar(5.0)                                             // add 5
            .square()                                                    // square
            .sqrt()                                                     // square root
            .multiplyByScalar(2.0);                                       // scale by 2
        
        System.out.println("chained result: " + result);
        
        // Data preprocessing pipeline
        System.out.println("\n=== Data Preprocessing Pipeline ===");
        
        // Simulate sensor data
        IVector<Double> sensorData = Linalg.rand(1000).multiplyByScalar(100.0).addScalar(50.0);
        
        // Data preprocessing
        IVector<Double> processedData = sensorData
            .subScalar(sensorData.meanValue())                                   // center
            .divideByScalar(sensorData.stdValue())                         // standardize
            .abs()                                                    // absolute value
            .multiplyByScalar(10.0);                                    // scale by 10
        
        System.out.println("original sensor stats:");
        System.out.println("  mean: " + sensorData.meanValue());
        System.out.println("  std: " + sensorData.stdValue());
        System.out.println("  range: [" + sensorData.minValue() + ", " + sensorData.maxValue() + "]");
        
        System.out.println("processed sensor stats:");
        System.out.println("  mean: " + processedData.meanValue());
        System.out.println("  std: " + processedData.stdValue());
        System.out.println("  range: [" + processedData.minValue() + ", " + processedData.maxValue() + "]");
    }
}
```

### Example 7: Advanced Operations

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorAdvancedOperationsExample {
    public static void main(String[] args) {
        IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});
        
        System.out.println("=== Advanced Operations Example ===");
        
        // Distance calculations
        Double euclideanDist = v1.euclideanDistance(v2);
        Double manhattanDist = v1.manhattanDistance(v2);
        Double cosineSim = v1.cosineSimilarity(v2);
        
        System.out.println("euclidean distance: " + euclideanDist);
        System.out.println("manhattan distance: " + manhattanDist);
        System.out.println("cosine similarity: " + cosineSim);
        
        // Conditional operations
        boolean[] condition = {true, false, true, false};
        IVector<Double> x = Linalg.vector(new double[]{10.0, 20.0, 30.0, 40.0});
        IVector<Double> y = Linalg.vector(new double[]{100.0, 200.0, 300.0, 400.0});
        IVector<Double> result = v1.where(condition, x, y);
        
        System.out.println("where result: " + result);
        
        // Repeat and concatenation
        IVector<Double> repeated = v1.repeat(2);
        IVector<Double> tiled = v1.tile(2);
        
        System.out.println("repeat result: " + repeated);
        System.out.println("tile result: " + tiled);
        
        // Data modification
        IVector<Double> clipped = v1.copy().clip(2.0, 3.0);
        IVector<Double> filled = v1.copy();
        filled.fill(0.0);
        
        System.out.println("clip result: " + clipped);
        System.out.println("fill result: " + filled);
        
        // Cumulative operations
        IVector<Double> cumsum = v1.cumsum();
        IVector<Double> cumprod = v1.cumprod();
        
        System.out.println("cumsum: " + cumsum);
        System.out.println("cumprod: " + cumprod);
        
        // Difference operations
        IVector<Double> diff = v1.diff();
        IVector<Double> diff2 = v1.diff(2);
        
        System.out.println("diff(1): " + diff);
        System.out.println("diff(2): " + diff2);
        
        // Logical operations
        boolean[] logicalAnd = v1.logicalAnd(v2);
        boolean[] logicalOr = v1.logicalOr(v2);
        boolean[] logicalNot = v1.logicalNot();
        
        System.out.println("logical AND: " + java.util.Arrays.toString(logicalAnd));
        System.out.println("logical OR: " + java.util.Arrays.toString(logicalOr));
        System.out.println("logical NOT: " + java.util.Arrays.toString(logicalNot));
        
        // Extended linear algebra
        IVector<Double> normalized = v1.normalize();
        System.out.println("normalized: " + normalized);
        System.out.println("L2 norm after normalize: " + normalized.norm2Value());
    }
}
```

### Example 8: Random Vector Generation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class RandomVectorGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== Random Vector Generation Example ===");
        
        // Generate random vectors
        IVector<Double> randomVec = Linalg.rand(1000);                    // 1000 U[0,1) samples
        IVector<Double> normalVec = Linalg.randn(1000, 0.0, 1.0); // 1000 standard-normal samples
        
        // Generate linear space vectors
        IVector<Double> linVec = Linalg.linspace(0.0, 10.0, 100);        // 100 evenly spaced values
        IVector<Double> logVec = Linalg.logspace(0.0, 3.0, 50);          // 50 log-spaced values
        IVector<Float> linVecF = Linalg.linspace(0.0f, 10.0f, 100, Float.class); // Float linear space
        IVector<Float> logVecF = Linalg.logspace(0.0f, 3.0f, 50, Float.class);   // Float log space
        
        System.out.println("random vector stats:");
        System.out.println("  mean: " + randomVec.meanValue());
        System.out.println("  std: " + randomVec.stdValue());
        System.out.println("  range: [" + randomVec.minValue() + ", " + randomVec.maxValue() + "]");
        
        System.out.println("normal vector stats:");
        System.out.println("  mean: " + normalVec.meanValue());
        System.out.println("  std: " + normalVec.stdValue());
        System.out.println("  range: [" + normalVec.minValue() + ", " + normalVec.maxValue() + "]");
        
        System.out.println("linear space vector:");
        System.out.println("  first 5: " + linVec.slice(0, 5));
        System.out.println("  last 5: " + linVec.slice(-5));
        
        System.out.println("log space vector:");
        System.out.println("  first 5: " + logVec.slice(0, 5));
        System.out.println("  last 5: " + logVec.slice(-5));
    }
}
```

## Real-world Application Scenarios

### Scenario 1: Signal Processing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class SignalProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== Signal Processing Example ===");
        
        // Generate simulated signal
        int signalLength = 1000;
        IVector<Double> time = Linalg.range(signalLength).multiplyByScalar(0.01); // Time axis
        
        // Generate composite signal: sine wave + noise
        IVector<Double> signal = time.multiplyByScalar(2 * Math.PI * 10)  // 10Hz sine wave
            .sin()
            .add(Linalg.rand(signalLength).multiplyByScalar(0.1)); // Add noise
        
        System.out.println("signal stats:");
        System.out.println("  length: " + signal.length());
        System.out.println("  mean: " + signal.meanValue());
        System.out.println("  std: " + signal.stdValue());
        System.out.println("  peak: " + signal.maxValue());
        
        // Signal filtering
        System.out.println("\n=== Signal Filtering ===");
        
        // Simple moving average filter
        int windowSize = 20;
        IVector<Double> filteredSignal = movingAverageFilter(signal, windowSize);
        
        System.out.println("filtered signal stats:");
        System.out.println("  mean: " + filteredSignal.meanValue());
        System.out.println("  std: " + filteredSignal.stdValue());
        System.out.println("  peak: " + filteredSignal.maxValue());
        
        // Calculate signal-to-noise ratio
        Double snr = calculateSNR(signal, filteredSignal);
        System.out.println("SNR of filtered signal: " + snr + " dB");
    }
    
    // Moving average filter
    private static IVector<Double> movingAverageFilter(IVector<Double> signal, int windowSize) {
        int length = signal.length();
        double[] filtered = new double[length];
        
        for (int i = 0; i < length; i++) {
            int start = Math.max(0, i - windowSize / 2);
            int end = Math.min(length, i + windowSize / 2 + 1);
            
            double sum = 0;
            int count = 0;
            for (int j = start; j < end; j++) {
                sum += signal.get(j);
                count++;
            }
            filtered[i] = sum / count;
        }
        
        return Linalg.vector(filtered);
    }
    
    // Calculate signal-to-noise ratio
    private static Double calculateSNR(IVector<Double> original, IVector<Double> filtered) {
        IVector<Double> noise = original.sub(filtered);
        Double signalPower = filtered.square().meanValue();
        Double noisePower = noise.square().meanValue();
        
        return 10 * Math.log10(signalPower / noisePower);
    }
}
```

### Scenario 2: Image Processing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class ImageProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== Image Processing Example ===");
        
        // Simulate image data (grayscale)
        int width = 100;
        int height = 100;
        int totalPixels = width * height;
        
        // Generate test image: gradient + noise
        IVector<Double> image = generateTestImage(width, height);
        
        System.out.println("image stats:");
        System.out.println("  size: " + width + " x " + height);
        System.out.println("  pixels: " + totalPixels);
        System.out.println("  min pixel: " + image.minValue());
        System.out.println("  max pixel: " + image.maxValue());
        System.out.println("  mean pixel: " + image.meanValue());
        
        // Image enhancement
        System.out.println("\n=== Image Enhancement ===");
        
        // Contrast enhancement
        IVector<Double> enhancedImage = enhanceContrast(image);
        
        System.out.println("enhanced image stats:");
        System.out.println("  min pixel: " + enhancedImage.minValue());
        System.out.println("  max pixel: " + enhancedImage.maxValue());
        System.out.println("  mean pixel: " + enhancedImage.meanValue());
        
        // Edge detection
        System.out.println("\n=== Edge Detection ===");
        
        IVector<Double> edgeImage = detectEdges(image, width, height);
        
        System.out.println("edge image stats:");
        int edgeCount = 0;
        for (int i = 0; i < edgeImage.length(); i++) {
            if (edgeImage.get(i) > 0.5) edgeCount++;
        }
        System.out.println("  edge pixel ratio: " + (edgeCount / (double) totalPixels * 100) + "%");
    }
    
    // Generate test image
    private static IVector<Double> generateTestImage(int width, int height) {
        double[] pixels = new double[width * height];
        
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                // Create gradient
                double gradient = (x + y) / (double) (width + height);
                
                // Add noise
                double noise = (Math.random() - 0.5) * 0.1;
                
                pixels[y * width + x] = Math.max(0, Math.min(1, gradient + noise));
            }
        }
        
        return Linalg.vector(pixels);
    }
    
    // Contrast enhancement
    private static IVector<Double> enhanceContrast(IVector<Double> image) {
        double min = image.minValue();
        double max = image.maxValue();
        double range = max - min;
        
        if (range > 0) {
            return image.subScalar(min).divideByScalar(range);
        }
        return image;
    }
    
    // Simple edge detection
    private static IVector<Double> detectEdges(IVector<Double> image, int width, int height) {
        double[] edges = new double[image.length()];
        
        for (int y = 1; y < height - 1; y++) {
            for (int x = 1; x < width - 1; x++) {
                int idx = y * width + x;
                
                // Calculate gradient
                double gx = image.get(idx + 1) - image.get(idx - 1);
                double gy = image.get(idx + width) - image.get(idx - width);
                
                // Gradient magnitude
                edges[idx] = Math.sqrt(gx * gx + gy * gy);
            }
        }
        
        return Linalg.vector(edges);
    }
}
```

## Performance Optimization Examples

### Example 9: Batch Operation Optimization

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class BatchOperationExample {
    public static void main(String[] args) {
        System.out.println("=== Batch Operation Optimization Example ===");
        
        int dataSize = 1000000;
        System.out.println("data size: " + dataSize);
        
        // Generate large amount of data
        IVector<Double> largeData = Linalg.rand(dataSize);
        
        // Measure batch operation performance
        long startTime = System.currentTimeMillis();
        
        // Batch operations
        IVector<Double> result = largeData
            .addScalar(100.0)
            .multiplyByScalar(2.0)
            .square()
            .sqrt();
        
        long endTime = System.currentTimeMillis();
        long duration = endTime - startTime;
        
        System.out.println("batch op time: " + duration + " ms");
        System.out.println("result stats:");
        System.out.println("  mean: " + result.meanValue());
        System.out.println("  std: " + result.stdValue());
        
        // Compare element-wise operations
        startTime = System.currentTimeMillis();
        
        double[] manualResult = new double[dataSize];
        for (int i = 0; i < dataSize; i++) {
            double value = largeData.get(i);
            value = value + 100.0;
            value = value * 2.0;
            value = value * value;
            value = Math.sqrt(value);
            manualResult[i] = value;
        }
        
        endTime = System.currentTimeMillis();
        long manualDuration = endTime - startTime;
        
        System.out.println("elementwise op time: " + manualDuration + " ms");
        System.out.println("speedup: " + (manualDuration / (double) duration) + "x");
    }
}
```

## Summary

This document walks through the `IVector<T>` interface across everyday
scenarios. Used well, vector operations let you:

1. **Improve code readability** — method chaining keeps pipelines linear
2. **Enhance performance** — batch operations beat hand-written loops
3. **Simplify complex calculations** — built-ins cover the common math
4. **Support large-scale data** — efficient memory use and tuned algorithms
5. **Type safety** — generics give compile-time checking

Practical habits:

- Prefer the `Linalg` factory when creating vectors and matrices
- Keep generic type arguments consistent for compile-time safety
- Prefer vectorized operations over element loops
- Use method chaining where it clarifies the pipeline
- Watch allocation; avoid unnecessary temporary objects
- Pick the creation method that matches the data you already have

---

**Vector examples** — from basics to pipelines, the working knowledge for
vector operations.

## Examples

These snippets are the example companion to the topic guide
[`../Vector-Operations.md`](../Vector-Operations.md). Each class below is a
complete program you can copy and run.

## See Also

- [`../Vector-Operations.md`](../Vector-Operations.md) — vector API guide (`IVector`, `Linalg`)
- [Matrix-Examples.md](Matrix-Examples.md) — matrix examples (broadcasting, `.npy`)
- [Matrix-Operations.md](../Matrix-Operations.md) — matrix API guide
- [Math-Utilities.md](../Math-Utilities.md) — scalar math helpers
