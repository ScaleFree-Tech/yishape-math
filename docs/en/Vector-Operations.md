# Vector Operations

**English** | [简体中文](../zh/Vector-Operations.md)

Create and manipulate dense vectors through the `Linalg` facade and the
`IVector<T>` interface — the vector half of YiShape Math's core types.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Interface](#core-interface)
- [Main Features](#main-features)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [NumPy Function Mapping](#numpy-function-mapping)
- [NumPy Compatibility](#numpy-compatibility)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The `IVector<T>` interface provides comprehensive generic vector mathematical operations supporting `Float` and `Double` types, including basic mathematical operations, statistical operations, slicing and indexing, universal functions, and more. The interface features clean design, powerful functionality, and supports method chaining. It is recommended to use the `Linalg` factory class to create vector instances.

For shared broadcasting and `.npy` entry points with matrices, see the opening section of [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md).

## Quick Start

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorQuickStart {
    public static void main(String[] args) {
        // Create vectors (recommended via Linalg)
        IVector<Double> v = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        IVector<Double> ones = Linalg.ones(5);          // [1,1,1,1,1]
        IVector<Double> range = Linalg.range(1, 6);     // [1,2,3,4,5]

        // Method chaining
        Double mean = v.multiplyByScalar(2.0).addScalar(1.0).meanValue();
        System.out.println("mean: " + mean);  // 7.0  — (1..5)*2+1 = [3,5,7,9,11]

        // Vector operations
        IVector<Double> a = Linalg.vector(new double[]{1.0, 2.0, 3.0});
        IVector<Double> b = Linalg.vector(new double[]{0.1, 0.2, 0.3});
        IVector<Double> sum = a.add(b);           // [1.1, 2.2, 3.3]
        Double dot = a.innerProductValue(b);           // 1.4
        IVector<Double> norm = a.normalize();     // new vector; original unchanged
        System.out.println("sum=" + sum + ", dot=" + dot + ", norm=" + norm);
    }
}
```

## Core Interface

### IVector Interface

`IVector<T>` is the core generic interface for vector operations, defining abstract methods for all vector operations, supporting `Float` and `Double` types.

### Linalg Factory Class

`Linalg` class provides a unified entry point for vector and matrix creation, recommended for creating vector instances. This class uses delegation pattern, delegating creation requests to corresponding interface implementations.

**Architecture:**
- **Delegation chain**: `Linalg` → `IVector` → `IFloatVector` / `IDoubleVector`
- **Type inference**: picks the matching implementation from the input data type
- **API consistency**: one naming scheme and usage pattern across types

```java
// Recommended to use Linalg for vector creation
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v2 = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f, 4.0f});
```

## Main Features

### Vector Creation

#### Static Factory Methods

```java
// Recommended to use Linalg factory class

// Create vector from array
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v2 = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// Create from wrapper array
IVector<Double> v3 = Linalg.vector(new Double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v4 = Linalg.vector(new Float[]{1.0f, 2.0f, 3.0f, 4.0f});

// Create from primitive arrays
IVector<Double> v5 = Linalg.vector(new int[]{1, 2, 3, 4});        // auto-converted to Double
IVector<Double> v6 = Linalg.vector(new Integer[]{1, 2, 3, 4});    // auto-converted to Double

// Create vector from single values
IVector<Double> v7 = Linalg.vector(5.0);                          // [5.0]
IVector<Double> v8 = Linalg.vector(new double[]{1.0, 2.0});        // [1.0, 2.0]
IVector<Float> v9 = Linalg.vector(3.0f);                          // [3.0f]
IVector<Float> v10 = Linalg.vector(new float[]{1.0f, 2.0f});      // [1.0f, 2.0f]

// Create range vector
IVector<Double> v11 = Linalg.range(10);                           // [0.0, 1.0, 2.0, ..., 9.0]
IVector<Double> v12 = Linalg.range(1, 11);                        // [1.0, 2.0, 3.0, ..., 10.0]
IVector<Double> v13 = Linalg.range(0, 20, 2);                     // [0.0, 2.0, 4.0, ..., 18.0]
IVector<Float> v14 = Linalg.range(5, Float.class);                // [0.0f, 1.0f, 2.0f, 3.0f, 4.0f]

// Create special vectors
IVector<Double> v15 = Linalg.ones(5);                             // [1.0, 1.0, 1.0, 1.0, 1.0]
IVector<Float> v16 = Linalg.zeros(5, Float.class);                // [0.0f, 0.0f, 0.0f, 0.0f, 0.0f]
IVector<Double> v17 = Linalg.rand(5);                             // Random vector
IVector<Float> v18 = Linalg.rand(5, Float.class);                 // Float random vector

// Normal distribution random vectors
IVector<Double> v19 = Linalg.randn(5);                            // standard normal
IVector<Double> v20 = Linalg.randn(5, 0.0, 1.0);                  // explicit mean and standard deviation
IVector<Float> v21 = Linalg.randn(5, 0.0f, 1.0f, Float.class);    // Float normal

// Create linear space vectors
IVector<Double> v22 = Linalg.linspace(0.0, 1.0, 5);               // [0.0, 0.25, 0.5, 0.75, 1.0]
IVector<Float> v23 = Linalg.linspace(0.0f, 1.0f, 5, Float.class); // Float linear space
IVector<Double> v24 = Linalg.logspace(0.0, 2.0, 4);               // [1.0, 10.0, 100.0, 1000.0]
IVector<Float> v25 = Linalg.logspace(0.0f, 2.0f, 4, Float.class); // Float log space

// Direct use of IVector interface (not recommended)
IVector<Double> v26 = IVector.of(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v27 = IVector.of(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// Use IDoubleVector and IFloatVector interfaces
IDoubleVector v28 = IDoubleVector.of(new double[]{1.0, 2.0, 3.0, 4.0});
IFloatVector v29 = IFloatVector.of(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// IDoubleVector specific factory methods
IDoubleVector v30 = IDoubleVector.range(10);                      // [0.0, 1.0, 2.0, ..., 9.0]
IDoubleVector v31 = IDoubleVector.ones(5);                        // [1.0, 1.0, 1.0, 1.0, 1.0]
IDoubleVector v32 = IDoubleVector.zeros(5);                       // [0.0, 0.0, 0.0, 0.0, 0.0]
IDoubleVector v33 = IDoubleVector.rand(5);                        // random vector
IDoubleVector v34 = IDoubleVector.randn(5);                       // normal random vector
IDoubleVector v35 = IDoubleVector.linspace(0.0, 1.0, 5);         // linear-space vector
IDoubleVector v36 = IDoubleVector.logspace(0.0, 2.0, 4);         // log-space vector

// IFloatVector specific factory methods
IFloatVector v37 = IFloatVector.range(10);                        // [0.0f, 1.0f, 2.0f, ..., 9.0f]
IFloatVector v38 = IFloatVector.ones(5);                          // [1.0f, 1.0f, 1.0f, 1.0f, 1.0f]
IFloatVector v39 = IFloatVector.zeros(5);                         // [0.0f, 0.0f, 0.0f, 0.0f, 0.0f]
IFloatVector v40 = IFloatVector.rand(5);                          // random vector
IFloatVector v41 = IFloatVector.randn(5);                         // normal random vector
IFloatVector v42 = IFloatVector.linspace(0.0f, 1.0f, 5);         // linear-space vector
IFloatVector v43 = IFloatVector.logspace(0.0f, 2.0f, 4);         // log-space vector
```

### Basic Mathematical Operations

#### Vector-to-Vector Operations

```java
// Create vectors
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});

// Addition
IVector<Double> sum = v1.add(v2);

// Subtraction
IVector<Double> diff = v1.sub(v2);

// Element-wise multiplication
IVector<Double> product = v1.multiply(v2);

// Inner product (dot product)
Double dotProduct = v1.innerProductValue(v2);
Double dotProduct2 = v1.dotValue(v2);  // shorthand for innerProductValue

// Vector-matrix: row length must equal #matrix rows
IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}, {7.0, 8.0}});
IVector<Double> result = v1.mmul(matrix);
IVector<Double> same = v1.dot(matrix);       // same as mmul(matrix)

// Vector outer product
IMatrix<Double> outerProduct = v1.outer(v2);
```

#### Scalar Operations

```java
// Scalar addition
IVector<Double> result1 = v1.addScalar(5.0);

// Scalar subtraction
IVector<Double> result2 = v1.subScalar(2.0);

// Scalar multiplication
IVector<Double> result3 = v1.multiplyByScalar(3.0);

// Scalar division
IVector<Double> result4 = v1.divideByScalar(2.0);
```

### Statistical Operations

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});

// Basic statistics
Double sum = v1.sumValue();           // Sum
Double mean = v1.meanValue();         // Mean
Double variance = v1.varValue();      // Variance
Double std = v1.stdValue();           // Standard deviation
Double prod = v1.prodValue();         // Product

// Min/Max
Double min = v1.minValue();           // Minimum
Double max = v1.maxValue();           // Maximum
int minIndex = v1.argMin();      // Index of minimum
int maxIndex = v1.argMax();      // Index of maximum

// Norms
Double norm1 = v1.norm1Value();       // L1 norm
Double norm2 = v1.norm2Value();       // L2 norm
Double normInf = v1.normInf();   // Infinity norm
Double normP = v1.norm(3.0);     // Lp norm

// Other statistics
Double ptp = v1.ptpValue();           // Peak-to-peak value
Double median = v1.median();     // Median
Double mode = v1.mode();         // Mode
Double percentile = v1.percentile(75.0); // 75th percentile
Double skewness = v1.skewness(); // Skewness
Double kurtosis = v1.kurtosis(); // Kurtosis

// Quantiles
Double q1 = v1.q1();             // First quartile
Double q3 = v1.q3();             // Third quartile
```

### Universal Functions

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// Mathematical functions
IVector<Double> squared = v1.square();          // Square
IVector<Double> sqrt = v1.sqrt();               // Square root
IVector<Double> exp = v1.exp();                 // Exponential
IVector<Double> log = v1.log();                 // Natural logarithm
IVector<Double> log10 = v1.log10();             // Base-10 logarithm
IVector<Double> abs = v1.abs();                 // Absolute value
IVector<Double> pow = v1.pow(2.0);              // Power
IVector<Double> remainder = v1.remainder(2.0);  // Remainder
IVector<Double> reciprocal = v1.reciprocal();   // Reciprocal

// Trigonometric functions
IVector<Double> sin = v1.sin();                 // Sine
IVector<Double> cos = v1.cos();                 // Cosine
IVector<Double> tan = v1.tan();                 // Tangent
IVector<Double> arcsin = v1.arcsin();           // Arcsine
IVector<Double> arccos = v1.arccos();           // Arccosine
IVector<Double> arctan = v1.arctan();           // Arctangent

// Hyperbolic functions
IVector<Double> sinh = v1.sinh();               // Hyperbolic sine
IVector<Double> cosh = v1.cosh();               // Hyperbolic cosine
IVector<Double> tanh = v1.tanh();               // Hyperbolic tangent

// Rounding functions
IVector<Double> round = v1.round();             // Round
IVector<Double> floor = v1.floor();             // Floor
IVector<Double> ceil = v1.ceil();               // Ceiling
IVector<Double> trunc = v1.trunc();             // Truncate
```

### Slicing and Indexing

#### Range Slicing

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// Basic slicing
IVector<Double> slice1 = v1.slice(2);          // From index 2 to end
IVector<Double> slice2 = v1.slice(1, 4);       // From index 1 to 4 (exclusive)
IVector<Double> slice3 = v1.slice(0, 6, 2);    // From index 0 to 6 with step 2

// Negative indexing slicing
IVector<Double> slice4 = v1.slice(-3);         // From 3rd to last to end
IVector<Double> slice5 = v1.slice(1, -1);      // From index 1 to 2nd to last (exclusive)
IVector<Double> slice6 = v1.slice(-4, -1, 2);  // From 4th to last to 2nd to last with step 2

// String slice expressions
IVector<Double> slice7 = v1.slice("1:4");      // From index 1 to 4 (exclusive)
IVector<Double> slice8 = v1.slice(":-1");      // From start to 2nd to last (exclusive)
IVector<Double> slice9 = v1.slice("::2");      // From start to end with step 2
IVector<Double> slice10 = v1.slice("1:-1:2");  // From index 1 to 2nd to last with step 2

// Fancy indexing
IVector<Double> fancy1 = v1.fancyGet(new int[]{0, 2, 3});  // elements at indices 0, 2, 3
IVector<Double> fancy2 = v1.fancyGet(new int[]{-1, -2, 0}); // last, second-to-last, and first elements

// Boolean indexing
boolean[] mask = {true, false, true, false, true, false};
IVector<Double> fancy3 = v1.booleanGet(mask);  // elements where mask is true
```

#### Slice Expression Syntax

YiShape supports NumPy-like slice expression syntax with negative indexing:

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// Basic format: start:end:step
// Where start, end, step can be omitted, supports negative indexing

// Complete format examples
v1.slice("1:5:2");     // From index 1 to 5 with step 2
v1.slice("1:5");       // From index 1 to 5 with step 1
v1.slice("1:");        // From index 1 to end
v1.slice(":5");        // From start to index 5
v1.slice("::2");       // From start to end with step 2
v1.slice(":");         // Entire vector

// Negative indexing examples
v1.slice("-3:");       // From 3rd to last to end
v1.slice(":-2");       // From start to 2nd to last (exclusive)
v1.slice("-4:-1");     // From 4th to last to 2nd to last (exclusive)
v1.slice("-4:-1:2");   // From 4th to last to 2nd to last with step 2
v1.slice("::-1");      // Reverse vector
```

#### Negative Indexing Rules

Negative indexing starts from -1, representing the last element:

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});

// For a vector of length 5 [1.0, 2.0, 3.0, 4.0, 5.0]

// Positive indices: 0, 1, 2, 3, 4
// Negative indices: -5, -4, -3, -2, -1

Double first = v1.get(0);    // Get first element (1.0)
Double last = v1.get(-1);    // Get last element (5.0)
Double secondLast = v1.get(-2); // Get second to last element (4.0)

IVector<Double> middle = v1.slice("1:-1");  // from index 1 to the last element (exclusive), i.e. [2.0, 3.0, 4.0]
IVector<Double> lastTwo = v1.slice("-3:-1"); // from the third-to-last to the last element (exclusive), i.e. [3.0, 4.0]
```

### Comparison Operations

```java
// Create vectors
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{2.0, 1.0, 4.0, 3.0});

// Element-wise comparison
boolean[] greater = v1.gt(v2);              // Greater than
boolean[] less = v1.lt(v2);                // Less than
boolean[] equal = v1.eq(v2);               // Equal
```

### Data Conversion

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// Type conversion
double[] doubleArray = v1.toDoubleArray(); // Convert to double array
float[] floatArray = v1.toFloatArray();    // Convert to float array
int[] intArray = v1.toIntArray();          // Convert to int array

// Data access
Double element = v1.get(2);                // Get element at specific index
int length = v1.length();                  // Get vector length
```

### Advanced Operations

#### Distance Calculations

```java
// Create vectors
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{2.0, 1.0, 4.0, 3.0});

// Distance metrics
Double euclideanDist = v1.euclideanDistance(v2);  // Euclidean distance
Double manhattanDist = v1.manhattanDistance(v2);  // Manhattan distance
Double cosineSim = v1.cosineSimilarity(v2);       // Cosine similarity
```

#### Conditional Operations

```java
// Create vectors
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});

// Conditional selection
boolean[] condition = {true, false, true, false};
Double x = 10.0, y = 20.0;                                 // boxed scalars select the instance overload
IVector<Double> result = v1.where(condition, x, y);        // select scalars by condition
IVector<Double> result2 = v1.where(condition, v2, v1);     // select vectors by condition
```

#### Repeat and Concatenation

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0});

// Repeat operations
IVector<Double> repeated = v1.repeat(3);              // repeat the vector 3 times
IVector<Double> tiled = v1.tile(2);                   // tile the vector 2 times
```

#### Sorting and Searching

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{3.0, 1.0, 4.0, 2.0});

// Sorting operations
IVector<Double> sorted = v1.sort();                   // Ascending sort
IVector<Double> reversed = v1.reverse();               // Reverse vector
```

#### Data Modification

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// Element setting (set() returns void, modifies in place)
v1.set(2, 10.0);                                    // set the value at an index
v1.setFromTo(1, 4, new Double[]{10.0, 20.0, 30.0}); // set a range of values (T[] values)

// Data filling (fill() returns void, modifies in place)
v1.fill(0.0);                                       // fill all elements with 0
IVector<Double> clipped = v1.clip(0.0, 100.0);      // clip values into range
```

#### Cumulative Operations

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// Cumulative operations
IVector<Double> cumsum = v1.cumsum();                 // Cumulative sum
IVector<Double> cumprod = v1.cumprod();               // Cumulative product
```

#### Difference Operations

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 4.0, 7.0, 11.0});

// Difference operations
IVector<Double> diff = v1.diff();                     // First order difference
IVector<Double> diff2 = v1.diff(2);                   // Second order difference
```

#### Logical Operations

```java
// Create vectors
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 0.0, 1.0, 0.0});
IVector<Double> v2 = Linalg.vector(new double[]{0.0, 1.0, 1.0, 0.0});

// Logical operations
boolean[] logicalAnd = v1.logicalAnd(v2);       // Logical AND
boolean[] logicalOr = v1.logicalOr(v2);         // Logical OR
boolean[] logicalNot = v1.logicalNot();         // Logical NOT
boolean[] logicalXor = v1.logicalXor(v2);       // Logical XOR
```

#### Extended Linear Algebra

```java
// Create vector
IVector<Double> v1 = Linalg.vector(new double[]{3.0, 4.0, 0.0});

// Extended linear algebra
IVector<Double> normalized = v1.normalize();           // Vector normalization

// Convert vector to column matrix
IMatrix<Double> columnMatrix = v1.asColumnVector();    // convert the vector to a column matrix
```

## Performance Features

- **SIMD dispatch**: bulk element-wise and reduce ops go through the compute
  layer (GPU → SIMD via the Java Vector API → SISD), so well-formed calls
  vectorize without extra code. Disable with `-Dyishape.math.use.simd=false`.
- **Raw array access**: prefer `IDoubleVector.getData()` / `toFloatArray()` in
  hot loops instead of per-element `get(i)`, which avoids per-element
  virtual call and bounds-check overhead.
- **Immutable-return style**: most operations return new vectors, which keeps
  aliases safe; batch related transforms on one pipeline to limit temporaries.

## Notes

1. **Index Range**: slices clamp out-of-range endpoints; `get`/`set` throw
   `IndexOutOfBoundsException`. Boundary checks are not uniform across every
   entry point.
2. **Null Handling**: Input parameters cannot be null
3. **Precision**: Supports Float and Double types, pay attention to precision limitations
4. **Memory**: Pay attention to memory usage for large vector operations
5. **In-place Operations**: Some methods modify the original vector, pay attention to whether copying is needed
6. **Generic Types**: Ensure type consistency when using generics

## Extensibility

The `IVector<T>` interface is designed for extension — new vector type
implementations drop in without touching call sites:

- Sparse vectors
- GPU-accelerated vectors (removed in v0.3.7; may return in a future version)
- Distributed vectors
- Complex vectors
- High-precision vectors

## NumPy Function Mapping

| YiShape IVector | NumPy | Description |
|-----------------|-------|----------------------|
| `Linalg.vector(double[])` | `np.array()` | Create vector from array |
| `Linalg.zeros(n)` | `np.zeros(n)` | Create zero vector |
| `Linalg.ones(n)` | `np.ones(n)` | Create ones vector |
| `Linalg.range(n)` | `np.arange(n)` | Create range vector |
| `Linalg.range(start, end)` | `np.arange(start, end)` | Create range with start/end |
| `Linalg.range(start, end, step)` | `np.arange(start, end, step)` | Create range with step |
| `Linalg.rand(n)` | `np.random.rand(n)` | Create random vector |
| `Linalg.randn(n)` | `np.random.randn(n)` | Create normal random vector |
| `Linalg.randn(n, mean, std)` | `np.random.normal(mean, std, n)` | Create normal random vector with mean/std (no seed overload; matrix seeds are `Linalg.rand(rows, cols, long)`) |
| `Linalg.linspace(start, stop, num)` | `np.linspace(start, stop, num)` | Create linear space vector |
| `Linalg.logspace(start, stop, num)` | `np.logspace(start, stop, num)` | Create logarithmic space vector |
| `v1.add(v2)` | `v1 + v2` | Vector addition |
| `v1.sub(v2)` | `v1 - v2` | Vector subtraction |
| `v1.multiply(v2)` | `v1 * v2` | Element-wise multiplication |
| `v1.innerProductValue(v2)`, `v1.dotValue(v2)` | `np.dot(v1, v2)` | Inner product (scalar; `innerProduct`/`dot` return a 1-element vector) |
| `v1.mmul(matrix)`, `v1.dot(matrix)` | `np.dot(v1, matrix)` or `v1 @ matrix` | Row × matrix; `dot` ≡ `mmul` |
| `v1.outer(v2)` | `np.outer(v1, v2)` | Outer product |
| `v1.addScalar(s)` | `v1 + s` | Scalar addition |
| `v1.subScalar(s)` | `v1 - s` | Scalar subtraction |
| `v1.multiplyByScalar(s)` | `v1 * s` | Scalar multiplication |
| `v1.divideByScalar(s)` | `v1 / s` | Scalar division |
| `v1.sumValue()` | `np.sum(v1)` | Sum (scalar; `sum()` returns a 1-element vector) |
| `v1.meanValue()` | `np.mean(v1)` | Mean (scalar; `mean()` returns a 1-element vector) |
| `v1.varValue()` | `np.var(v1)` | Variance (scalar; `var()` returns a 1-element vector) |
| `v1.stdValue()` | `np.std(v1)` | Standard deviation (scalar; `std()` returns a 1-element vector) |
| `v1.minValue()` | `np.min(v1)` | Minimum (scalar; `min()` returns a 1-element vector) |
| `v1.maxValue()` | `np.max(v1)` | Maximum (scalar; `max()` returns a 1-element vector) |
| `v1.argMin()` | `np.argmin(v1)` | Index of minimum |
| `v1.argMax()` | `np.argmax(v1)` | Index of maximum |
| `v1.norm1Value()` | `np.linalg.norm(v1, 1)` | L1 norm (scalar; `norm1()` returns a 1-element vector) |
| `v1.norm2Value()` | `np.linalg.norm(v1, 2)` | L2 norm (scalar; `norm2()` returns a 1-element vector) |
| `v1.normInf()` | `np.linalg.norm(v1, np.inf)` | Infinity norm |
| `v1.norm(p)` | `np.linalg.norm(v1, p)` | Lp norm |
| `v1.square()` | `v1 ** 2` | Square |
| `v1.sqrt()` | `np.sqrt(v1)` | Square root |
| `v1.exp()` | `np.exp(v1)` | Exponential |
| `v1.log()` | `np.log(v1)` | Natural logarithm |
| `v1.log10()` | `np.log10(v1)` | Base-10 logarithm |
| `v1.abs()` | `np.abs(v1)` | Absolute value |
| `v1.pow(exp)` | `v1 ** exp` | Power |
| `v1.remainder(value)` | `v1 % value` | Remainder |
| `v1.sin()` | `np.sin(v1)` | Sine |
| `v1.cos()` | `np.cos(v1)` | Cosine |
| `v1.tan()` | `np.tan(v1)` | Tangent |
| `v1.arcsin()` | `np.arcsin(v1)` | Arcsine |
| `v1.arccos()` | `np.arccos(v1)` | Arccosine |
| `v1.arctan()` | `np.arctan(v1)` | Arctangent |
| `v1.sinh()` | `np.sinh(v1)` | Hyperbolic sine |
| `v1.cosh()` | `np.cosh(v1)` | Hyperbolic cosine |
| `v1.tanh()` | `np.tanh(v1)` | Hyperbolic tangent |
| `v1.round()` | `np.round(v1)` | Round |
| `v1.floor()` | `np.floor(v1)` | Floor |
| `v1.ceil()` | `np.ceil(v1)` | Ceiling |
| `v1.trunc()` | `np.trunc(v1)` | Truncate |
| `v1.slice(start)` | `v1[start:]` | Slicing |
| `v1.slice(start, end)` | `v1[start:end]` | Slicing |
| `v1.slice(start, end, step)` | `v1[start:end:step]` | Slicing with step |
| `v1.slice("1:5")` | `v1[1:5]` | String slice expression |
| `v1.slice(":-1")` | `v1[:-1]` | Negative indexing slicing |
| `v1.slice("::2")` | `v1[::2]` | Step slicing |
| `v1.slice("::-1")` | `v1[::-1]` | Reverse vector |
| `v1.get(-1)` | `v1[-1]` | Negative indexing access |
| `v1.fancyGet(indices)` | `v1[indices]` | Fancy indexing |
| `v1.fancyGet([-1, -2, 0])` | `v1[[-1, -2, 0]]` | Negative fancy indexing |
| `v1.booleanGet(mask)` | `v1[mask]` | Boolean indexing |
| `v1.gt(v2)` | `v1 > v2` | Greater than comparison, returns `boolean[]` |
| `v1.lt(v2)` | `v1 < v2` | Less than comparison, returns `boolean[]` |
| `v1.eq(v2)` | `v1 == v2` | Equality comparison, returns `boolean[]` |
| `v1.sort()` | `np.sort(v1)` | Sort (returns new vector, non-mutating) |
| `v1.reverse()` | `v1[::-1]` | Reverse (returns new vector, non-mutating) |
| `v1.copy()` | `v1.copy()` | Deep copy (returns independent copy) |
| `v1.euclideanDistance(v2)` | `np.linalg.norm(v1 - v2)` | Euclidean distance |
| `v1.manhattanDistance(v2)` | `np.sum(np.abs(v1 - v2))` | Manhattan distance |
| `v1.cosineSimilarity(v2)` | `np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))` | Cosine similarity |
| `v1.where(cond, x, y)` | `np.where(cond, x, y)` | Conditional selection |
| `v1.repeat(n)` | `np.repeat(v1, n)` | Repeat |
| `v1.tile(n)` | `np.tile(v1, n)` | Tile |
| `v1.clip(min, max)` | `np.clip(v1, min, max)` | Clip |
| `v1.ptp()` | `np.ptp(v1)` | Peak-to-peak |
| `v1.median()` | `np.median(v1)` | Median |
| `v1.percentile(q)` | `np.percentile(v1, q)` | Percentile |
| `v1.q1()` | `np.percentile(v1, 25)` | First quartile |
| `v1.q3()` | `np.percentile(v1, 75)` | Third quartile |
| `v1.mode()` | `scipy.stats.mode(v1)` | Mode |
| `v1.cumsum()` | `np.cumsum(v1)` | Cumulative sum |
| `v1.cumprod()` | `np.cumprod(v1)` | Cumulative product |
| `v1.diff()` | `np.diff(v1)` | Difference |
| `v1.diff(n=1)` | `np.diff(v1, n)` | n-th order difference, default 1st |
| `v1.logicalAnd(v2)` | `np.logical_and(v1, v2)` | Logical AND |
| `v1.logicalOr(v2)` | `np.logical_or(v1, v2)` | Logical OR |
| `v1.logicalNot()` | `np.logical_not(v1)` | Logical NOT |
| `v1.logicalXor(v2)` | `np.logical_xor(v1, v2)` | Logical XOR |
| `v1.normalize()` | `v1 / np.linalg.norm(v1)` | Vector normalization (returns new vector, non-mutating) |
| `v1.asColumnVector()` | `v1.reshape(-1, 1)` | Convert vector to column matrix |

## NumPy Compatibility

YiShape vector operations deliberately track NumPy's API design, offering
comparable entry points and behavior:

- **`np.dot` mapping**: For 1D×1D use `innerProductValue`/`dotValue(IVector)`; for 1D×2D row×matrix use `mmul(IMatrix)` or `dot(IMatrix)` (equivalent). For 2D matrix multiply use `IMatrix.mmul`, not `frobeniusInnerProduct`.
- **Syntax Similarity**: Method naming and parameter design consistent with NumPy
- **Functional Coverage**: Core functionality closely tracks NumPy vector operations
- **Performance Optimization**: Performance optimized for Java environment
- **Type Safety**: Provides stronger type safety guarantees than NumPy with generic support
- **Unified Entry**: Provides unified API entry through Linalg factory class

That mapping makes a Python/NumPy → Java/YiShape port relatively mechanical
while keeping Java's type safety and performance.

## FAQ

### Q1: Should I use Float or Double?

Prefer `Double` (double precision) in almost every case. Use `Float` (single
precision) only when:

- the data set is huge (e.g. millions of dimensions) and memory is tight
- you interoperate with an external system (some C libraries only speak float32)
- the calculation is approximate and the precision loss does not matter

**Note:** mixing `Float` and `Double` triggers automatic conversion and costs
performance. Pick one type and stay with it.

### Q2: Did my original vector change after an operation?

YiShape Math vector operations **return a new vector by default and never
modify the original** (non-mutating):

```java
IVector<Double> a = Linalg.vector(new double[]{1.0, 2.0, 3.0});
IVector<Double> b = a.multiplyByScalar(2.0);  // a unchanged; b is a new vector
System.out.println(a);  // [1.0, 2.0, 3.0]
System.out.println(b);  // [2.0, 4.0, 6.0]
```

If the original does change, you hit a mutator. In-place writers include
`set` / `setFromTo` / `fill` (they modify the receiver) and the `Into`-suffixed
calls such as `a.multiplyByScalarInto(target, scalar)`, which write the result
into the target vector.

### Q3: Are vector indices 0-based or 1-based?

**0-based**, matching NumPy/Python:

```java
IVector<Double> v = Linalg.range(5);  // [0.0, 1.0, 2.0, 3.0, 4.0]
v.get(0);   // first element = 0.0
v.get(4);   // fifth element = 4.0
```

Slices use the half-open interval `[start, end)`:

```java
v.slice(1, 4);  // [1.0, 2.0, 3.0], excluding index 4
```

### Q4: What is the difference between normalize and standardize?

| Operation | Formula | Typical use |
|-----------|---------|-------------|
| **Normalize** | x / \|\|x\|\|₂ | distance metrics (KNN, cosine similarity) |
| **Standardize** | (x - μ) / σ | gradient-based models (linear regression, neural nets) |

- **Normalize:** the vector length becomes 1; direction is unchanged
- **Standardize:** mean = 0, standard deviation = 1 (computed per feature)

### Q5: Why does `v.std()` take no ddof parameter?

`IVector.std()` computes the **sample standard deviation** (denominator n-1,
ddof=1), matching the usual unbiased estimator in statistics. For the
population standard deviation:

```java
v.stdValue();     // sample std (ddof=1)
v.stdValue(0);    // population std (ddof=0)
```

## Examples

Runnable, topic-by-topic examples live in
[`examples/Vector-Examples.md`](examples/Vector-Examples.md) — creation,
statistics, slicing, universal functions, chaining, and realistic pipelines.

## See Also

- [`examples/Vector-Examples.md`](examples/Vector-Examples.md) — runnable vector examples
- [Matrix-Operations.md](Matrix-Operations.md) — the matrix side of the core types (`IMatrix`, `mmul`)
- [Math-Utilities.md](Math-Utilities.md) — scalar math helpers used alongside vectors
- [Statistics-Operations.md](Statistics-Operations.md) — distributions and tests built on vectors
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — solvers that consume vector parameters
