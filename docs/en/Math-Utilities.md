# Math Utilities

**English** | [简体中文](../zh/Math-Utilities.md)

Low-level math helpers in the `RereMathUtil` utility class — type conversion,
random sampling, and special functions that support the `Linalg` and `Stats`
facades.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Class](#core-class)
- [Main Features](#main-features)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [Application Scenarios](#application-scenarios)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

`RereMathUtil` is a static utility class providing mathematical helpers:
primitive/wrapper array conversion, random number generation, combinatorics,
and special functions (gamma, beta, error function, inverse normal CDF). These
helpers back vector and matrix operations and keep data types consistent across
the library.

Use `RereMathUtil` for low-level scalar and array math. Reach for `Stats` when
you need distributions, hypothesis tests, or parameter estimation; reach for
`Linalg` when you need vectors and matrices.

## Quick Start

```java
import com.yishape.lab.math.RereMathUtil;

public class MathUtilQuickStart {
    public static void main(String[] args) {
        // Type conversion
        double[] darr = RereMathUtil.floatToDouble(new float[]{1.0f, 2.0f});
        float[] farr = RereMathUtil.intToFloat(new int[]{1, 2, 3});

        // Random numbers
        float[] randoms = RereMathUtil.generateRandomFloats(4);   // 4 uniforms in [0,1)
        double sample = RereMathUtil.normalSample(0.0, 1.0);      // standard normal draw

        // Special functions
        double gamma5 = RereMathUtil.gamma(5.0);                  // ~24 (4!)
        double sigmoid0 = RereMathUtil.sigmoid(0.0);              // 0.5
        boolean close = RereMathUtil.isClose(1.0, 1.00000001);    // true

        System.out.println("darr[0]=" + darr[0] + ", farr[0]=" + farr[0]);
        System.out.println("randoms.length=" + randoms.length + ", sample=" + sample);
        System.out.println("gamma5=" + gamma5 + ", sigmoid0=" + sigmoid0 + ", close=" + close);
    }
}
```

## Core Class

### RereMathUtil Class

`RereMathUtil` is a static utility class in `com.yishape.lab.math` containing
all mathematical utility methods. Call the methods directly; there is no
instance to construct.

## Main Features

### Type Conversion

#### Primitive Type Conversion

```java
// float <-> double
double[] doubleArray = RereMathUtil.floatToDouble(new float[]{1.0f, 2.0f, 3.0f});
float[] floatArray = RereMathUtil.doubleToFloat(new double[]{1.0, 2.0, 3.0});

// int -> float
float[] floatFromInt = RereMathUtil.intToFloat(new int[]{1, 2, 3, 4});

// float -> int (truncates the fractional part toward zero)
int[] intFromFloat = RereMathUtil.floatToInt(new float[]{1.5f, 2.7f, 3.2f, 4.9f});  // [1, 2, 3, 4]

// int <-> double
double[] doubleFromInt = RereMathUtil.intToDouble(new int[]{1, 2, 3, 4});
int[] intFromDouble = RereMathUtil.doubleToInt(new double[]{1.5, 2.7, 3.2, 4.9});   // [1, 2, 3, 4]
```

#### Wrapper Class Conversion

```java
// Wrapper -> primitive
float[] primitiveFloat = RereMathUtil.toPrimitive(new Float[]{1.0f, 2.0f, 3.0f});
double[] primitiveDouble = RereMathUtil.toPrimitive(new Double[]{1.0, 2.0, 3.0});
int[] primitiveInt = RereMathUtil.toPrimitive(new Integer[]{1, 2, 3, 4});

// 2D wrapper -> primitive
float[][] primitiveFloat2D = RereMathUtil.toPrimitive(new Float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}});
double[][] primitiveDouble2D = RereMathUtil.toPrimitive(new Double[][]{{1.0, 2.0}, {3.0, 4.0}});

// Primitive -> wrapper
Float[] wrapperFloat = RereMathUtil.toClassArray(new float[]{1.0f, 2.0f, 3.0f});
Double[] wrapperDouble = RereMathUtil.toClassArray(new double[]{1.0, 2.0, 3.0});
Integer[] wrapperInt = RereMathUtil.toClassArray(new int[]{1, 2, 3, 4});
```

### Random Number Generation

#### Uniform Random Arrays

```java
// Random float array (uniform in [0, 1))
float[] randomFloats = RereMathUtil.generateRandomFloats(10);

// Seeded random float array — same seed reproduces the same values
float[] randomFloatsSeeded = RereMathUtil.generateRandomFloats(42L, 10);

// Random int array in the half-open range [start, end)
int[] randomInts = RereMathUtil.generateRandomInts(1, 101, 10);       // 10 ints in [1, 101)

// Seeded random int array
int[] randomIntsSeeded = RereMathUtil.generateRandomInts(42L, 1, 101, 10);
```

#### Normal Distribution Samples

```java
// Standard normal draw
double normalSample = RereMathUtil.normalSample(0.0, 1.0);

// Normal draw with mean 5 and standard deviation 2
double normalSampleCustom = RereMathUtil.normalSample(5.0, 2.0);
```

For vectors of normal samples, prefer `Linalg.randn(n)` /
`Linalg.randn(n, mean, std)`. For a reusable distribution object, use
`Stats.norm()`.

### Combinatorics

```java
// Combination C(n, k)
long combination = RereMathUtil.combination(10, 3);        // 120

// Logarithm of the combination — avoids overflow for large n
double logCombination = RereMathUtil.logCombination(100, 50);

// Factorial
long factorial = RereMathUtil.factorial(10);               // 3628800

// Logarithm of the factorial
double logFactorial = RereMathUtil.logFactorial(100);

// Stirling number of the second kind S(n, k)
double stirling = RereMathUtil.stirlingNumber2(5, 3);      // 25.0
```

`logCombination` and `logFactorial` return natural logarithms. For `n > 20`
they use Stirling's approximation, so treat large-n results as approximate.

### Probability and Special Functions

#### Gamma and Beta Functions

```java
// Gamma function
double gamma = RereMathUtil.gamma(5.0);                    // ~24 (4!)

// Beta function
double beta = RereMathUtil.beta(2.0, 3.0);                 // B(2,3) = 1/12

// Incomplete gamma / beta
double incompleteGamma = RereMathUtil.incompleteGamma(2.0, 1.0);
double incompleteBeta = RereMathUtil.incompleteBeta(2.0, 3.0, 0.5);

// Regularized incomplete gamma / beta
double regIncompleteBeta = RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 0.5);
double regIncompleteGamma = RereMathUtil.regularizedIncompleteGamma(2, 1.0);
```

#### Error Function and Inverse Normal CDF

```java
// Error function
double erf = RereMathUtil.erf(1.0);

// Inverse normal CDF (probit)
double invNormalCDF = RereMathUtil.inverseNormalCDF(0.95);  // ~1.64485
```

#### Sigmoid

```java
double sigmoid0 = RereMathUtil.sigmoid(0.0);                // 0.5
```

### Comparison and Safe Conversion

```java
// Approximate floating-point equality (default rtol=1e-5, atol=1e-8)
boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);                    // true

// Custom tolerances: relative 1e-3, absolute 0
boolean closeCustom = RereMathUtil.isClose(1.0, 1.0001, 1e-3, 0.0);     // true

// Element-wise closeness for arrays
boolean allClose = RereMathUtil.allClose(new double[]{1.0, 2.0}, new double[]{1.0, 2.0});

// Null-safe Number -> double
double safe = RereMathUtil.safeDoubleValue(null, 0.0);     // 0.0
```

## Performance Features

### Memory Optimization

- Efficient array operations that minimize allocation
- Type conversion without unnecessary boxing and unboxing
- Streamlined random-number generation

### Algorithm Optimization

- Fast special-function implementations
- Optimized combinatorics via log-space formulas and symmetry
- Cheap scalar helpers suitable for tight loops

### Type Safety

- Strong typing on array conversions
- Argument validation and bounds checks on generators
- Clear failure modes for null inputs and invalid ranges

## Notes

1. **Precision**: `float` has limited precision; convert to `double` when you
   need more range or accuracy.
2. **Memory**: large array conversions allocate new arrays — watch peak usage
   on huge inputs.
3. **Randomness**: unseeded generators draw from the library RNG; pass a seed
   when you need reproducibility.
4. **Ranges**: `generateRandomInts(start, end, num)` uses the half-open range
   `[start, end)`.
5. **Overflow**: prefer `logCombination` / `logFactorial` over `combination` /
   `factorial` when `n` is large.

## Extensibility

`RereMathUtil` is designed so additional helpers can be added alongside the
existing groups:

- More special functions
- Statistical function extensions
- Numerical optimization building blocks

## Application Scenarios

### Data Preprocessing

- Numeric type conversion
- Data standardization
- Random data generation

### Scientific Computing

- Special-function evaluation
- Probability and combinatorics
- Numerical experiments

### Machine Learning

- Feature engineering helpers
- Data augmentation sampling
- Model validation utilities

## FAQ

### Q1: What is the difference between `RereMathUtil` and `Stats`?

| Class | Responsibility | Examples |
|-------|----------------|----------|
| `RereMathUtil` | Low-level math functions (library building blocks) | `gamma()`, `sigmoid()`, `isClose()` |
| `Stats` | Probability distributions and statistical inference | `Stats.norm()`, `Stats.tester` |

Rule of thumb: reach for `Stats` when you need **distributions**, **tests**, or
**estimation**; use `RereMathUtil` for the underlying scalar math.

### Q2: How does `isClose(a, b)` differ from `a == b`?

```java
// == compares exact bit patterns — almost never true for computed doubles
boolean eq = (0.1 + 0.2 == 0.3);                                  // false (round-off)

// isClose allows relative and absolute tolerance (defaults rtol=1e-5, atol=1e-8)
boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);             // true
boolean close2 = RereMathUtil.isClose(1.0, 1.0001, 1e-3, 0.0);   // true with custom tolerance
```

### Q3: When should I use `Linalg.randn`, `Stats.norm().sample()`, or `RereMathUtil`?

| Need | Method | Notes |
|------|--------|-------|
| Vector of n standard normal values | `Linalg.randn(n)` | returns `IDoubleVector` |
| Vector of n normal values with mean/std | `Linalg.randn(n, mean, std)` | returns `IDoubleVector` |
| Single draw through a distribution object | `Stats.norm().sample()` | reuse the distribution |
| Normal draw as a scalar | `RereMathUtil.normalSample(mean, std)` | one `double` at a time |
| Reproducible uniform `float[]` | `RereMathUtil.generateRandomFloats(seed, n)` | seeded, uniform in [0, 1) |

### Q4: Are `normalSample` and `sigmoid` the same kind of helper?

No. `normalSample` is **statistical sampling** (it draws from a normal
distribution), while `sigmoid` is a **deterministic math function**:

- `RereMathUtil.normalSample` — random normal draw
- `RereMathUtil.sigmoid` — activation function `1/(1+e^(-x))`

## Examples

Runnable, topic-by-topic examples live in
[`examples/Math-Utilities-Examples.md`](examples/Math-Utilities-Examples.md) —
type conversion, random sampling, special functions, combinatorics, vector
statistics, and a data-preprocessing pipeline.

## See Also

- [`examples/Math-Utilities-Examples.md`](examples/Math-Utilities-Examples.md) — runnable examples for `RereMathUtil`
- [Vector-Operations.md](Vector-Operations.md) — vector API (`IVector`, `Linalg`)
- [Matrix-Operations.md](Matrix-Operations.md) — matrix API (`IMatrix`, `Linalg`)
- [Statistics-Operations.md](Statistics-Operations.md) — distributions and tests built on these helpers
