# Matrix Operations

**English** | [简体中文](../zh/Matrix-Operations.md)

Create and manipulate dense matrices through the `Linalg` facade and the
`IMatrix<T>` interface — the matrix half of YiShape Math's core types.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Interface](#core-interface)
- [Main Features](#main-features)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [Application Scenarios](#application-scenarios)
- [NumPy np.dot Mapping](#numpy-npdot-mapping)
- [NumPy Functionality Comparison](#numpy-functionality-comparison)
- [Performance Comparison](#performance-comparison)
- [Best Practices](#best-practices)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The `IMatrix<T>` interface provides comprehensive generic matrix mathematical
operations supporting `Float` and `Double` types, including basic mathematical
operations, matrix transformations, linear algebra operations, eigendecomposition,
and more. The interface uses generic design, supports method chaining, and
offers rich matrix operation functionalities.

For a quick table of broadcasting, `.npy` I/O, and related matrix entry points,
see the opening section of [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md).

## Quick Start

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixQuickStart {
    public static void main(String[] args) {
        // Create matrices (recommended via Linalg)
        IMatrix<Double> a = Linalg.matrix(new double[][]{
                {4.0, -2.0},
                {-2.0, 4.0}
        });
        IMatrix<Double> b = Linalg.ones(2, 2);

        // Element-wise arithmetic and matrix multiply
        IMatrix<Double> sum = a.add(b);            // [[5.0, -1.0], [-1.0, 5.0]]
        IMatrix<Double> product = a.mmul(a);       // [[20.0, -16.0], [-16.0, 20.0]]
        IMatrix<Double> scaled = a.multiplyByScalar(2.0);

        // Linear algebra
        Double det = a.det();                      // 12.0
        IVector<Double> x = a.solve(Linalg.vector(new double[]{2.0, 2.0}));
        System.out.println("det=" + det + ", x=" + x);

        // Decompositions (cached after first call)
        IVector<Double> eigenValues = a.eigen()._1;
        IMatrix<Double> L = a.cholesky();          // lower triangular, A = L * Lᵀ
        System.out.println("eigenvalues=" + eigenValues);
        System.out.println("L=" + L);
    }
}
```

## Core Interface

### IMatrix Interface

`IMatrix<T>` is the core generic interface for matrix operations, defining
abstract methods for all matrix operations, supporting `Float` and `Double`
types.

### Linalg Factory Class

The `Linalg` class provides a unified entry point for matrix and vector
creation, recommended for creating matrix instances. This class uses a
delegation pattern, delegating creation requests to the corresponding interface
implementations.

**Architecture:**
- **Delegation chain**: `Linalg` → `IMatrix` → `IFloatMatrix` / `IDoubleMatrix`
- **Type inference**: picks the matching implementation from the input data type
- **API consistency**: one naming scheme and usage pattern across types

## Main Features

### Matrix Creation

#### Static Factory Methods

```java
// Recommended to use Linalg factory methods

import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

// Create from 2D array
double[][] data = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
IMatrix<Double> matrix1 = Linalg.matrix(data);

float[][] floatData = {{1f, 2f, 3f}, {4f, 5f, 6f}, {7f, 8f, 9f}};
IMatrix<Float> matrix1f = Linalg.matrix(floatData);

// Create from wrapper arrays
Double[][] doubleData = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
IMatrix<Double> matrix2 = Linalg.matrix(doubleData);

Float[][] floatData2 = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
IMatrix<Float> matrix2f = Linalg.matrix(floatData2);

// Create from List
List<double[]> rows = Arrays.asList(
        new double[]{1, 2, 3},
        new double[]{4, 5, 6},
        new double[]{7, 8, 9}
);
IMatrix<Double> matrix3 = Linalg.matrixFromDoubleList(rows);

List<float[]> floatRows = Arrays.asList(
        new float[]{1f, 2f, 3f},
        new float[]{4f, 5f, 6f},
        new float[]{7f, 8f, 9f}
);
IMatrix<Float> matrix3f = Linalg.matrixFromFloatList(floatRows);

// Create from a row-vector array (needs IDoubleVector[];
// pair with import com.yishape.lab.math.linalg.IDoubleVector)
IDoubleVector[] rowVecs = {
    IDoubleVector.of(new double[]{1, 2}),
    IDoubleVector.of(new double[]{3, 4})
};
IMatrix<Double> matrix4 = IMatrix.of(rowVecs);

// Create special matrices
IMatrix<Double> ones = Linalg.ones(3, 3);        // Matrix of ones
IMatrix<Float> onesF = Linalg.ones(3, 3, Float.class); // Float matrix of ones
IMatrix<Double> zeros = Linalg.zeros(3, 3);      // Zero matrix
IMatrix<Float> zerosF = Linalg.zeros(3, 3, Float.class); // Float zero matrix
IMatrix<Double> identity = Linalg.eye(3);        // Identity matrix
IMatrix<Float> identityF = Linalg.eye(3, Float.class); // Float identity matrix

// Random matrices
IMatrix<Double> random = Linalg.rand(3, 3);      // Random matrix (uniform distribution)
IMatrix<Float> randomF = Linalg.rand(3, 3, Float.class); // Float random matrix
IMatrix<Double> randomSeeded = Linalg.rand(3, 3, 12345L); // Random matrix with seed
IMatrix<Double> randomNormal = Linalg.randn(3, 3); // Random matrix (normal distribution)
IMatrix<Float> randomNormalF = Linalg.randn(3, 3, Float.class); // Float normal random matrix
IMatrix<Double> randomNormalMeanStd = Linalg.randn(3, 3, 0.0, 1.0); // Normal with mean and std

// Create Toeplitz matrix
double[] c = {5.0, 2.0, 1.0};                          // First column
double[] r = {5.0, 7.0, 3.0};                          // First row
IMatrix<Double> toeplitz = Linalg.toeplitz(c);          // Symmetric Toeplitz: T[i][j] = c[|i-j|]
IMatrix<Double> toeplitz2 = Linalg.toeplitz(c, r);      // Asymmetric Toeplitz
IMatrix<Double> toeplitz3 = Linalg.toeplitz(Linalg.vector(c)); // IVector overload

// Create diagonal matrix
IMatrix<Double> diagonal = Linalg.diag(new Double[]{1.0, 2.0, 3.0});
IMatrix<Float> diagonalF = Linalg.diag(new Float[]{1.0f, 2.0f, 3.0f});
IMatrix<Double> diagonalFromArray = Linalg.diag(new double[]{1.0, 2.0, 3.0});
IMatrix<Float> diagonalFromArrayF = Linalg.diag(new float[]{1.0f, 2.0f, 3.0f});

// Create from 1D array
IMatrix<Double> reshaped = Linalg.fromArray(new double[]{1, 2, 3, 4}, 2, 2);
IMatrix<Float> reshapedF = Linalg.fromArray(new float[]{1f, 2f, 3f, 4f}, 2, 2);

// Load from file
IMatrix<Double> loaded = Linalg.load("matrix.txt");
IMatrix<Float> loadedF = Linalg.load("matrix.txt", Float.class);

// Element-wise average of two matrices (same shape)
IMatrix<Double> averaged = IMatrix.average(matrix1, matrix2, Double.class);
```

### Basic Mathematical Operations

#### Matrix-to-Matrix Operations

```java
// Addition
IMatrix<Double> sum = matrix1.add(matrix2);

// Subtraction
IMatrix<Double> diff = matrix1.sub(matrix2);

// Matrix multiplication
IMatrix<Double> matrixProduct = matrix1.mmul(matrix2);

// Matrix-vector multiplication
IVector<Double> vector = Linalg.vector(new double[]{1.0, 2.0, 3.0});
IVector<Double> matrixVectorProduct = matrix1.mmul(vector);

// Element-wise division
IMatrix<Double> quotient = matrix1.divide(matrix2);

// Kronecker product
IMatrix<Double> k = matrix1.kron(matrix2);
// or: IMatrix<Double> k2 = Linalg.kron(matrix1, matrix2);

// Outer product after row-major flatten
IMatrix<Double> o = matrix1.outer(matrix2);
```

#### Scalar Operations

```java
// Scalar subtraction
IMatrix<Double> result1 = matrix1.sub(5.0);

// Scalar multiplication (multiplyByScalar ≡ mmul(scalar), matching ndarray * scalar)
IMatrix<Double> result2 = matrix1.multiplyByScalar(3.0);
IMatrix<Double> result2b = matrix1.mmul(3.0);

// Frobenius inner product
Double frob = matrix1.frobeniusInnerProduct(matrix2);

// Element-wise multiply
IMatrix<Double> hadamard = matrix1.multiply(matrix2);
```

### Matrix Transformations

```java
// Transpose (all three return a new matrix; original unchanged)
IMatrix<Double> transposed = matrix1.transpose();      // New object
IMatrix<Double> transposedNew = matrix1.transposeNew(); // New object
IMatrix<Double> transposedShort = matrix1.t();          // Shorthand

// Element-wise power
IMatrix<Double> squared = matrix1.pow(2.0);

// Element-wise square root
IMatrix<Double> sqrt = matrix1.sqrt();

// Inverse
IMatrix<Double> inverse = matrix1.inv();

// Pseudo-inverse
IMatrix<Double> pseudoInverse = matrix1.pinv();

// Matrix condition number
Double conditionNumber = matrix1.cond();

// Matrix rank
int rank = matrix1.rank();
```

### Linear Algebra Operations

#### Eigendecomposition

```java
// Eigendecomposition
Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = matrix1.eigen();
IVector<Double> eigenValues = eigenResult._1;      // Eigenvalues
IMatrix<Double> eigenVectors = eigenResult._2;     // Eigenvectors

// Same as eigen(): eigenpairs via the QR algorithm (not the qr() factorization).
// qrEigen() and qrEigenDecomposition() are equivalent short/long aliases.
Tuple2<IVector<Double>, IMatrix<Double>> byQrAlgo = matrix1.qrEigen();
Tuple2<IVector<Double>, IMatrix<Double>> byQrAlgoLong = matrix1.qrEigenDecomposition();
```

#### Singular Value Decomposition

```java
// SVD: A = U * diag(S) * (first k rows of VT), k = min(m, n)
// Shapes: U is m x k (thin); S has length k (descending);
// the third element is full V^T (n x n) — use VT.subMatrix(0, k, 0, n) to reconstruct.
Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = matrix1.svd();
IMatrix<Double> U = svdResult._1;                  // Left singular vectors (m x k, thin)
IVector<Double> S = svdResult._2;                  // Singular values (length k, descending)
IMatrix<Double> VT = svdResult._3;                 // V^T (n x n) — first k rows are the thin factor
```

**SVD Implementation Details**

The mainline algorithm is the classic Golub–Reinsch two-stage method:
**bidiagonal reduction + BD-SQR (QR iteration)**:

1. **Phase 1 — Bidiagonalization**: Householder reflections reduce the matrix
   to bidiagonal form (BLAS-2 updates).
2. **Phase 2 — BD-SQR**: Implicit QR iteration with Wilkinson shift on the
   bidiagonal matrix yields singular values and vectors.
3. **Parallelism**: U/V construction is parallelized via `ForkJoinPool`
   row-range partitioning.

Very large matrices can take a **BLAS-3 blocked bidiagonalization** path
(`RereSVDDecompBlas3`, LAPACK DGEBRD pattern: WY compact representation +
trailing GEMM). In pure Java without a native BLAS this path is *slower* below
~4×10⁶ elements, so it is not the default mainline.

**Special Strategies** (`RereSVDDecompBlas2` size-based dispatch, `size = m*n`):

- **Wide matrix auto-transpose**: when `m < n`, the matrix is internally
  transposed to `n×m`, then mapped back to the original orientation.
- **Size-based paths**:
  - `size <= 1000`: small-matrix RereBidiagonal path (distinct from the dense
    Golub–Reinsch reduction used below)
  - `size >= 4_000_000` and `useFaerStyle` is true: BLAS-3 FaerStyle path
  - `size > 2_500_000` and `min(m,n) >= 384`: divide-and-conquer path
  - otherwise (the common case): dense Golub–Reinsch bidiagonal + BD-SQR
- **Path toggle**: `useFaerStyle` is an **instance** field, set via
  `setUseFaerStyle(boolean)` (default `true`). It engages only at
  `size >= 4_000_000` elements; it is not a global switch.

**Numerical Stability Parameters** (SVD defaults in `RereSVDDecompBlas2` /
`RereSVDDecompBlas3`):

| Parameter | Default | Description |
|------------------|------------------|-------------------|
| `epsilon` | `1e-15` (`RerePrecision.getDefaultEpsilon()`) | Zero threshold |
| `maxIterations` | `6_000_000` | BD-SQR iteration cap |
| `TINY` | `RerePrecision.getSafeMin()` ≈ `2.2e-308` | Safe replacement for near-zeros |

#### Matrix Decomposition

```java
// QR factorization
Tuple2<IMatrix<Double>, IMatrix<Double>> qrResult = matrix1.qr();
IMatrix<Double> Q = qrResult._1;                   // Orthogonal matrix
IMatrix<Double> R = qrResult._2;                   // Upper triangular matrix

// LU with partial pivoting: matrix.lu() returns (L, U) only and drops P.
// The true relation is P·A = L·U, not A = L·U.
Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = matrix1.lu();
IMatrix<Double> L = luResult._1;                   // Lower triangular (unit diagonal)
IMatrix<Double> U = luResult._2;                   // Upper triangular

// Need P? Keep the decomposition object — getP() lives there, not on the tuple:
com.yishape.lab.math.linalg.decomposition.ILUDecomposition lu =
        com.yishape.lab.math.linalg.decomposition.Decomps.createLU();
lu.decompose(matrix1);
IMatrix<Double> P = lu.getP();                     // or: int[] piv = lu.getPivot();

// Cholesky decomposition
IMatrix<Double> L_chol = matrix1.cholesky();       // Lower triangular L, A = L * Lᵀ
```

**Underlying Algorithms**

| Decomposition | Algorithm | Key Characteristics |
|----------------------|------------------|-------------------------------|
| **SVD** | Bidiagonal reduction + BD-SQR (Golub–Reinsch); BLAS-3 blocked path only at ≥4×10⁶ elements | Size-based dispatch in `RereSVDDecompBlas2`; wide matrices auto-transposed |
| **Eigendecomposition** | Upper Hessenberg reduction → real Schur form (QR algorithm) | For general dense square matrices; complex conjugate pairs collapse to two equal real parts (imaginary parts dropped) |
| **QR factorization** | Householder reflections | Numerically stable orthogonal-triangular factorization; `qr()` returns Q, R factors |
| **LU decomposition** | Doolittle with partial pivoting | `lu()` returns (L, U); row pivots P are dropped (P·A = L·U). Get P via `Decomps.createLU()` + `getP()`/`getPivot()` |
| **Cholesky** | Classic A = L·Lᵀ (no LDLᵀ, no pivoting) | SPD only; faster and more stable than LU |

#### Determinant and Trace

```java
// Determinant
Double det = matrix1.det();

// Trace
Double trace = matrix1.trace();

// Rank
int rank = matrix1.rank();

// Condition number
Double cond = matrix1.cond();

// Matrix norms
Double frobeniusNorm = matrix1.frobeniusNorm();            // Frobenius norm
Double frobeniusDistance = matrix1.frobeniusDistance(matrix2); // Frobenius distance

// Matrix flattening
IVector<Double> flattened = matrix1.flatten();             // Flatten to vector

// Matrix reshape (element count must match)
IMatrix<Double> reshaped = matrix1.reshape(9, 1);          // Reshape to 9x1

// Matrix copy
IMatrix<Double> copied = matrix1.copy();                   // Deep copy
```

#### Linear System Solving

```java
// Solve Ax = b
IVector<Double> b = Linalg.vector(new double[]{5, 6, 7});
IVector<Double> x = matrix1.solve(b);

// Solve AX = B
IMatrix<Double> B = Linalg.matrix(new double[][]{{5, 6}, {7, 8}, {9, 10}});
IMatrix<Double> X = matrix1.solve(B);
```

### Data Access and Manipulation

#### Row and Column Operations

```java
// Get row
IVector<Double> row = matrix1.getRow(0);

// Get column
IVector<Double> column = matrix1.getColumn(0);
IMatrix<Double> columnMatrix = matrix1.getColumnMatrix(0);

// Set column
matrix1.putColumn(0, newColumnMatrix);

// Get multiple columns
IVector<Double>[] columns = matrix1.getColumns(new int[]{0, 2});

// Get shape
int[] shape = matrix1.shape();             // [row count, column count]
int rows = matrix1.getRowNum();            // Row count
int cols = matrix1.getColNum();            // Column count
int rowsAlt = matrix1.rows();              // Row count (alternative)
int colsAlt = matrix1.cols();              // Column count (alternative)

// Matrix property checks
boolean isSquare = matrix1.isSquare();           // Whether square
boolean isSymmetric = matrix1.isSymmetric();     // Whether symmetric
boolean isPositiveDefinite = matrix1.isPositiveDefinite(); // Whether positive definite

// Matrix diagonal operations
IVector<Double> diagonal = matrix1.diag();       // Extract diagonal elements

// Data access
double[][] data = matrix1.toDoubleArray();              // Raw data (IDoubleMatrix)
```

#### Matrix Slicing Operations

```java
// Basic slicing (end index is exclusive)
IMatrix<Double> slice1 = matrix1.subMatrix(1, 3, 0, 2);  // Rows 1-2, columns 0-1

// String slice expressions
IMatrix<Double> slice2 = matrix1.slice("1:3", "0:2");  // Rows 1-2, columns 0-1
IMatrix<Double> slice3 = matrix1.slice(":-1", "1:");   // All rows except last, from column 1 to end
IMatrix<Double> slice4 = matrix1.slice("::2", "::2");  // Every other row and column

// Negative indexing slicing
IMatrix<Double> slice5 = matrix1.slice("-2:", "-1:");  // Last two rows, last column
IMatrix<Double> slice6 = matrix1.slice("1:-1", "1:-1"); // Middle part (excluding boundaries)

// Row slicing
IMatrix<Double> rowSlice1 = matrix1.sliceRows("1:3");   // Rows 1-2
IMatrix<Double> rowSlice2 = matrix1.sliceRows("-2:");   // Last two rows
IMatrix<Double> rowSlice3 = matrix1.sliceRows("::2");   // Every other row

// Column slicing
IMatrix<Double> colSlice1 = matrix1.sliceColumns("0:2"); // Columns 0-1
IMatrix<Double> colSlice2 = matrix1.sliceColumns("-1:"); // Last column
IMatrix<Double> colSlice3 = matrix1.sliceColumns("::2"); // Every other column
```

#### Slice Expression Syntax

Matrix slicing supports NumPy-like slice expression syntax with negative
indexing:

```java
// Basic format: rowSlice, colSlice
// Where each slice expression format is: start:end:step

// Complete format examples
matrix1.slice("1:5:2", "0:3:1");  // Rows 1,3, columns 0,1,2
matrix1.slice("1:5", "0:3");      // Rows 1-4, columns 0-2
matrix1.slice("1:", ":3");        // From row 1 to end, from start to column 2
matrix1.slice("::2", "::2");      // Every other row and column
matrix1.slice(":", ":");          // Entire matrix

// Negative indexing examples
matrix1.slice("-3:", "-2:");      // Last three rows, last two columns
matrix1.slice(":-2", ":-1");      // All rows except last two, all columns except last
matrix1.slice("-4:-1", "-3:-1");  // 4th-to-2nd last rows, 3rd-to-2nd last columns
matrix1.slice("::-1", "::-1");    // Reverse matrix (both rows and columns reversed)
```

#### Negative Indexing Rules

Negative indexing starts from -1, representing the last element:

```java
// For a 3x4 matrix
// 0, 1, 2 (positive, along rows)
// -3, -2, -1 (negative, along rows)
// 0, 1, 2, 3 (positive, along columns)
// -4, -3, -2, -1 (negative, along columns)

matrix1.get(0, 0);    // Get first element
matrix1.get(-1, -1);  // Get last element
matrix1.get(-1, 0);   // Get first element of last row
matrix1.get(0, -1);   // Get last element of first row

matrix1.slice("1:-1", "1:-1");  // Middle part (excluding boundaries)
matrix1.slice("-2:", "-2:");    // Bottom-right 2x2 submatrix
```

#### Element Operations

```java
// Get element
Double element = matrix1.get(1, 2);

// Set element
matrix1.put(1, 2, 10.0);

// Negative indexing access
Double lastElement = matrix1.get(-1, -1);  // Get last element
matrix1.put(-1, -1, 100.0);                // Set last element
```

### Statistical Operations

```java
// Row statistics (one value per row; length = row count)
IVector<Double> rowSums = matrix1.rowSums();        // Sum of each row
IVector<Double> rowMeans = matrix1.rowMeans();      // Mean of each row

// Column statistics (one value per column; length = column count)
IVector<Double> colSums = matrix1.colSums();        // Sum of each column
IVector<Double> colMeans = matrix1.colMeans();      // Mean of each column

// Overall statistics
double sum = matrix1.sumValue();             // Total sum (scalar)
double mean = matrix1.meanValue();           // Overall mean (scalar)
double variance = matrix1.var();             // Overall variance
double stdDev = matrix1.std();               // Overall standard deviation
double max = matrix1.max();                  // Maximum
double min = matrix1.min();                  // Minimum
```

> **Note:** `sum()` and `mean()` return a 1×1 matrix for chaining; use
> `sumValue()` / `meanValue()` when you want a plain `double` scalar.

### Data Conversion and Centering

```java
// Centering (subtract column means)
IMatrix<Double> centered = matrix1.center();

// Covariance matrix
IMatrix<Double> covMatrix = matrix1.covariance();   // From raw data
IMatrix<Double> covFromCentered = matrix1.covarianceFromCentered(); // From centered data

// Normalization
IMatrix<Double> normalizedRows = matrix1.normalizeRows();      // L2 row normalization
IMatrix<Double> normalizedCols = matrix1.normalizeColumns();   // L2 column normalization

// Type conversion
double[][] doubleArray = matrix1.toDoubleArray(); // Convert to double[][]
float[][] floatArray = matrix1.toFloatArray();    // Convert to float[][]
IVector<Double> flatArray = matrix1.flatten();    // Flatten to 1D vector
```

### Mathematical Functions

```java
// Trigonometric functions
IMatrix<Double> sinResult = matrix1.sin();          // Sine
IMatrix<Double> cosResult = matrix1.cos();          // Cosine
IMatrix<Double> tanResult = matrix1.tan();          // Tangent

// Hyperbolic functions
IMatrix<Double> sinhResult = matrix1.sinh();        // Hyperbolic sine
IMatrix<Double> coshResult = matrix1.cosh();        // Hyperbolic cosine
IMatrix<Double> tanhResult = matrix1.tanh();        // Hyperbolic tangent

// Exponential and logarithm
IMatrix<Double> expResult = matrix1.exp();          // Exponential
IMatrix<Double> logResult = matrix1.log();          // Natural logarithm

// Absolute value and sign
IMatrix<Double> absResult = matrix1.abs();          // Absolute value
IMatrix<Double> signResult = matrix1.sign();        // Sign function
```

### Concatenation, Splitting, and Norms

```java
// Matrix concatenation
IMatrix<Double> hstacked = matrix1.hstack(matrix2); // Horizontal stacking
IMatrix<Double> vstacked = matrix1.vstack(matrix2); // Vertical stacking

// Matrix splitting
IMatrix<Double>[] hsplit = matrix1.hsplit(new int[]{2}); // Horizontal split
IMatrix<Double>[] vsplit = matrix1.vsplit(new int[]{2}); // Vertical split

// Matrix reshape (element count must match)
IMatrix<Double> reshaped = matrix1.reshape(9, 1);  // Reshape to 9x1

// Matrix copy
IMatrix<Double> copied = matrix1.copy();            // Deep copy

// Matrix norms
Double frobeniusNorm = matrix1.frobeniusNorm();     // Frobenius norm
Double frobeniusDistance = matrix1.frobeniusDistance(matrix2); // Frobenius distance
Double l1Norm = matrix1.norm1();                    // Matrix L1 norm
```

### Advanced Matrix Operations

#### Fancy Indexing and Submatrix Operations

```java
// Fancy indexing for matrix elements
int[] rowIndices = {0, 1, 2};
int[] colIndices = {1, 2};
IMatrix<Double> fancyResult = matrix1.fancyGet(rowIndices, colIndices);

// Submatrix operations (end index exclusive)
IMatrix<Double> subMatrix = matrix1.subMatrix(1, 3, 1, 3); // Get submatrix
matrix1.setSubMatrix(0, 2, 0, 2, subMatrix);               // Set submatrix
```

#### Matrix Property Checks

```java
// Matrix property checks
boolean isSquare = matrix1.isSquare();           // Whether square
boolean isSymmetric = matrix1.isSymmetric();     // Whether symmetric
boolean isPositiveDefinite = matrix1.isPositiveDefinite(); // Whether positive definite

// Matrix diagonal operations
IVector<Double> diagonal = matrix1.diag();       // Extract diagonal elements
```

#### Matrix Averaging and Loading

```java
IMatrix<Double> average = IMatrix.average(matrix1, matrix2, Double.class);

// Load from file with type specification
IMatrix<Float> floatMatrix = Linalg.load("matrix.txt", Float.class);
IMatrix<Double> doubleMatrix = Linalg.load("matrix.txt", Double.class);
```

### File Operations

```java
// Save matrix to file (text format: first line "rows cols", then the data)
IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});
matrix.save("matrix.txt");

// Load matrix from file
IMatrix<Double> loaded = Linalg.load("matrix.txt");
```

## Performance Features

### Memory Optimization

- Efficient 2D array operations
- Smart memory allocation strategy
- Minimize temporary object creation

### Algorithm Optimization

- Optimized linear algebra algorithms
- Efficient matrix decomposition implementation
- Parallel computing support: BLAS-3 SVD trailing updates and U/V construction
  use ForkJoinPool row-range parallelism

### Numerical Stability

- Stable eigendecomposition algorithms
- Condition number checking
- Singular value handling

## Notes

1. **Matrix Dimensions**: Ensure matrix operation dimension compatibility
2. **Numerical Precision**: Use float type only when precision requirements are
   low; prefer `Double` for general work
3. **Singular Matrix**: Some operations (like inverse) require an invertible
   matrix
4. **Memory Usage**: Pay attention to memory usage for large matrix operations
5. **Row/column statistics**: `rowSums()` / `rowMeans()` return one value per
   row (length = row count, like `np.sum(A, axis=1)`); `colSums()` /
   `colMeans()` return one value per column (length = column count, like
   `np.sum(A, axis=0)`). The method names match their meaning.

## Extensibility

The `IMatrix` interface is designed to support extensions, making it easy to
add new matrix type implementations:

- Sparse matrices
- Distributed matrices
- Special structure matrices (Toeplitz is supported; Hankel is planned)
- GPU-accelerated matrices (provided by the separate `yishape-math-gpu` project;
  see the repository docs)

## Application Scenarios

### Scientific Computing

- Linear system solving
- Eigenvalue problems
- Signal processing

### Machine Learning

- Feature engineering
- Data preprocessing
- Model training

### Data Analysis

- Statistical computing
- Data visualization
- Pattern recognition

## NumPy np.dot Mapping

NumPy's `np.dot` changes meaning with input dimensionality; this library uses
**distinct method names** so the intent is never confused with the Frobenius
inner product:

| NumPy | YiShape | Notes |
|--------|----------------|---------------|
| `np.dot(v, w)` (1D × 1D) | `v.innerProductValue(w)` or `v.dotValue(w)` | Vector inner product (scalar) |
| `np.dot(v, M)` (1D × 2D) | `v.mmul(M)` or `v.dot(M)` | Row vector × matrix; the two spellings are equivalent |
| `np.dot(A, B)` (2D × 2D) | `A.mmul(B)` | Matrix multiply (**not** the Frobenius inner product) |
| `np.sum(A * B)` (same shape) | `A.frobeniusInnerProduct(B)` | Sum of element-wise products (Frobenius inner product) |

## NumPy Functionality Comparison

| Function Category | IMatrix/Linalg | NumPy | Description |
|---------|-------------------|-------|------|
| **Matrix Creation** | | | |
| Create from array | `Linalg.matrix(data)` | `np.array(data)` | Create matrix from 2D array |
| Zero matrix | `Linalg.zeros(rows, cols)` | `np.zeros((rows, cols))` | Create zero matrix |
| Ones matrix | `Linalg.ones(rows, cols)` | `np.ones((rows, cols))` | Create ones matrix |
| Identity matrix | `Linalg.eye(n)` | `np.eye(n)` | Create n×n identity matrix |
| Random matrix | `Linalg.rand(rows, cols)` | `np.random.rand(rows, cols)` | Create random matrix (uniform) |
| Normal random matrix | `Linalg.randn(rows, cols)` | `np.random.randn(rows, cols)` | Create normal random matrix |
| Diagonal matrix | `Linalg.diag(vector)` | `np.diag(vector)` | Create diagonal matrix from vector |
| Reshape from 1D array | `Linalg.fromArray(data, rows, cols)` | `np.array(data).reshape(rows, cols)` | Reshape 1D array to matrix |
| Toeplitz matrix | `Linalg.toeplitz(column)` | `scipy.linalg.toeplitz(c)` | Create Toeplitz from first column |
| **Basic Operations** | | | |
| Matrix addition | `matrix1.add(matrix2)` | `matrix1 + matrix2` | Element-wise addition |
| Matrix subtraction | `matrix1.sub(matrix2)` | `matrix1 - matrix2` | Element-wise subtraction |
| Matrix multiplication | `matrix1.mmul(matrix2)` | `matrix1 @ matrix2` | Matrix multiplication |
| Matrix-vector multiplication | `matrix.mmul(vector)` | `matrix @ vector` | Matrix-vector multiplication |
| Element-wise division | `matrix1.divide(matrix2)` | `matrix1 / matrix2` | Element-wise division |
| Scalar multiply | `matrix.multiplyByScalar(s)` or `matrix.mmul(s)` | `matrix * scalar` | Scale each element; `mmul(matrix)` is still matmul |
| Scalar subtraction | `matrix.sub(scalar)` | `matrix - scalar` | Subtract scalar from each element |
| Hadamard product | `matrix1.multiply(matrix2)` | `matrix1 * matrix2` | Element-wise product |
| Frobenius inner product | `matrix1.frobeniusInnerProduct(matrix2)` | `np.sum(matrix1 * matrix2)` | Sum of element-wise products |
| Vector outer | `v1.outer(v2)` (IVector) | `np.outer(v1, v2)` | Outer product of two vectors |
| Outer (flattened) | `A.outer(B)` | `np.outer(A.ravel(), B.ravel())` | Row-major flatten then outer |
| Kronecker | `A.kron(B)` or `Linalg.kron(A, B)` | `np.kron(A, B)` | Block tensor product |
| **Matrix Transformations** | | | |
| Transpose | `matrix.transpose()`, `matrix.t()` | `matrix.T` | Matrix transpose |
| Power | `matrix.pow(n)` | `np.power(matrix, n)` | Element-wise power |
| Square root | `matrix.sqrt()` | `np.sqrt(matrix)` | Element-wise square root |
| Inverse | `matrix.inv()` | `np.linalg.inv(matrix)` | Matrix inverse |
| **Linear Algebra** | | | |
| Eigendecomposition | `matrix.eigen()` | `np.linalg.eig(matrix)` | Eigenvalues and eigenvectors |
| Eigen via QR algo (alias) | `matrix.qrEigen()` or `qrEigenDecomposition()` | same numeric result as `eigen` | Same as `eigen()`; **not** the `qr()` factorization |
| SVD decomposition | `matrix.svd()` | `np.linalg.svd(matrix)` | Returns (U, S, V^T); third element is V^T, matching NumPy's `Vh` |
| LU decomposition | `matrix.lu()` | `scipy.linalg.lu(matrix)` | Returns (L, U); scipy returns (P, L, U) with `A = P @ L @ U`, so scipy's P is the transpose/inverse of this library's P in `P·A = L·U`. P is dropped here; get it via `Decomps.createLU()` + `getP()`/`getPivot()` |
| QR factorization | `matrix.qr()` | `np.linalg.qr(matrix)` | A=QR (Q orthogonal, R upper triangular); **not** eigendecomposition |
| Cholesky decomposition | `matrix.cholesky()` | `np.linalg.cholesky(matrix)` | Cholesky decomposition |
| Determinant | `matrix.det()` | `np.linalg.det(matrix)` | Matrix determinant |
| Matrix rank | `matrix.rank()` | `np.linalg.matrix_rank(matrix)` | Matrix rank |
| Linear system solving | `matrix.solve(vector)` | `np.linalg.solve(matrix, vector)` | Solve Ax=b |
| **Statistical Operations** | | | |
| Row sums | `matrix.rowSums()` | `np.sum(matrix, axis=1)` | Sum within each row; result length = row count |
| Column sums | `matrix.colSums()` | `np.sum(matrix, axis=0)` | Sum within each column; result length = column count |
| Row means | `matrix.rowMeans()` | `np.mean(matrix, axis=1)` | Mean of each row |
| Column means | `matrix.colMeans()` | `np.mean(matrix, axis=0)` | Mean of each column |
| Overall sum | `matrix.sumValue()` | `np.sum(matrix)` | Sum all matrix elements (scalar; `sum()` returns a 1×1 matrix) |
| Overall mean | `matrix.meanValue()` | `np.mean(matrix)` | Mean of all matrix elements (scalar; `mean()` returns a 1×1 matrix) |
| Variance | `matrix.var()` | `np.var(matrix)` | Matrix element variance |
| Standard deviation | `matrix.std()` | `np.std(matrix)` | Matrix element standard deviation |
| **Data Preprocessing** | | | |
| Centering | `matrix.center()` | `matrix - np.mean(matrix, axis=0)` | Column centering |
| Covariance matrix | `matrix.covariance()` | `np.cov(matrix.T)` | Calculate covariance matrix |
| Row normalization | `matrix.normalizeRows()` | `matrix / np.linalg.norm(matrix, axis=1, keepdims=True)` | L2 row normalization |
| Column normalization | `matrix.normalizeColumns()` | `matrix / np.linalg.norm(matrix, axis=0, keepdims=True)` | L2 column normalization |
| **Data Access** | | | |
| Get element | `matrix.get(row, col)` | `matrix[row, col]` | Get element at specified position |
| Set element | `matrix.put(row, col, value)` | `matrix[row, col] = value` | Set element at specified position |
| Negative indexing | `matrix.get(-1, -1)` | `matrix[-1, -1]` | Negative indexing access |
| Get row | `matrix.getRow(row)` | `matrix[row, :]` | Get specified row |
| Get column | `matrix.getColumn(col)` | `matrix[:, col]` | Get specified column |
| Get shape | `matrix.shape()` | `matrix.shape` | Get matrix dimensions |
| **Matrix Slicing** | | | |
| Basic slicing | `matrix.slice(startRow, endRow, startCol, endCol)` | `matrix[startRow:endRow, startCol:endCol]` | Basic matrix slicing |
| String slicing | `matrix.slice("1:3", "0:2")` | `matrix[1:3, 0:2]` | String slice expression |
| Negative indexing | `matrix.slice("-2:", "-1:")` | `matrix[-2:, -1:]` | Negative indexing slicing |
| Step slicing | `matrix.slice("::2", "::2")` | `matrix[::2, ::2]` | Step slicing |
| Reverse matrix | `matrix.slice("::-1", "::-1")` | `matrix[::-1, ::-1]` | Reverse matrix |
| Row slicing | `matrix.sliceRows("1:3")` | `matrix[1:3, :]` | Row slicing |
| Column slicing | `matrix.sliceColumns("0:2")` | `matrix[:, 0:2]` | Column slicing |
| **Matrix Norms** | | | |
| Frobenius norm | `matrix.frobeniusNorm()`, `matrix.frobenius()` | `np.linalg.norm(matrix, 'fro')` | Frobenius norm |
| **Data Conversion** | | | |
| Convert to float array | `matrix.toFloatArray()` | `matrix.astype(np.float32)` | Get float array |
| Convert to double array | `matrix.toDoubleArray()` | `matrix.astype(np.float64)` | Convert to double array |
| Matrix copy | `matrix.copy()` | `matrix.copy()` | Deep copy matrix |
| Matrix reshape | `matrix.reshape(rows, cols)` | `matrix.reshape(rows, cols)` | Reshape matrix dimensions |
| **Mathematical Functions** | | | |
| Trigonometric functions | `matrix.sin()`, `matrix.cos()`, `matrix.tan()` | `np.sin(matrix)`, `np.cos(matrix)`, `np.tan(matrix)` | Trigonometric functions |
| Hyperbolic functions | `matrix.sinh()`, `matrix.cosh()`, `matrix.tanh()` | `np.sinh(matrix)`, `np.cosh(matrix)`, `np.tanh(matrix)` | Hyperbolic functions |
| Exponential and logarithm | `matrix.exp()`, `matrix.log()` | `np.exp(matrix)`, `np.log(matrix)` | Exponential and logarithm functions |
| Absolute value | `matrix.abs()` | `np.abs(matrix)` | Absolute value function |
| **Matrix Operations** | | | |
| Horizontal stacking | `matrix1.hstack(matrix2)` | `np.hstack([matrix1, matrix2])` | Horizontally stack matrices |
| Vertical stacking | `matrix1.vstack(matrix2)` | `np.vstack([matrix1, matrix2])` | Vertically stack matrices |
| Horizontal splitting | `matrix.hsplit(indices)` | `np.hsplit(matrix, indices)` | Horizontally split matrix |
| Vertical splitting | `matrix.vsplit(indices)` | `np.vsplit(matrix, indices)` | Vertically split matrix |
| **Advanced Features** | | | |
| Pseudo-inverse | `matrix.pinv()` | `np.linalg.pinv(matrix)` | Moore-Penrose pseudo-inverse |
| Condition number | `matrix.cond()` | `np.linalg.cond(matrix)` | Matrix condition number |
| **File Operations** | | | |
| Save matrix | `matrix.save(path)` | `np.save(path, matrix)` | Save matrix to file (text format) |
| Load matrix | `Linalg.load(path)` | `np.load(path)` | Load matrix from file |

## Performance Comparison

| Operation Type | IMatrix/RereMatrix | NumPy | Advantage Description |
|---------|-------------------|-------|----------|
| **Memory Layout** | Java `double[][]` with per-row headers; core decompositions internally use flat `double[]` | Contiguous C arrays | Java row refs are JIT-optimized; flat arrays enable future SIMD/native BLAS |
| **Computational Speed** | Pure Java with BLAS-3 blocking (SVD etc.); JIT-compiled inner loops | C/BLAS/LAPACK optimized | Competitive for small-to-medium; NumPy faster at very large scale |
| **Cross-platform** | Pure Java, cross-platform | Requires compilation | IMatrix requires no additional dependencies |
| **Integration** | Integrates with Java ecosystem | Python ecosystem | Choose based on project requirements |
| **Extensibility** | Easy to extend new features | Feature rich | Both support extension |
| **Deployment Convenience** | No additional runtime needed | Requires Python environment | IMatrix is more suitable for Java projects |

## Best Practices

### When to Choose IMatrix/RereMatrix

- Matrix computation needs in Java projects
- Need deep integration with Java ecosystem
- Strict memory usage requirements
- Need custom matrix operations and extensions

### When to Choose NumPy

- Matrix computation needs in Python projects

### Important Notes

1. **Scalar vs matrix returns**: `sum()` and `mean()` return a 1×1 matrix so
   they can chain; reach for `sumValue()` / `meanValue()` when you want a
   `double` scalar.
2. **Exception handling**: Some operations may throw exceptions, such as
   singular matrix inversion, malformed slice expressions, or a zero step in a
   slice. Element-wise `sqrt()` follows IEEE semantics and returns `NaN` for
   negative inputs rather than throwing.
3. **Memory management**: Pay attention to memory usage for large matrix
   operations; release unnecessary references in time.

## Examples

Runnable, topic-by-topic examples live in
[`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) — creation,
arithmetic, decompositions, slicing, statistics, and realistic pipelines.

## See Also

- [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) — runnable matrix examples
- [Vector-Operations.md](Vector-Operations.md) — the vector side of the core types (`IVector`, `innerProductValue`)
- [Math-Utilities.md](Math-Utilities.md) — scalar math helpers used alongside matrices
- [Statistics-Operations.md](Statistics-Operations.md) — distributions and tests built on matrices
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — solvers that consume matrix parameters
