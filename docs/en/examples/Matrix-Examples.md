# Matrix Examples

**English** | [简体中文](../../zh/examples/Matrix-Examples.md)

Runnable examples for the `Linalg` facade and the `IMatrix<T>` interface —
create matrices, run decompositions, slice, chain calls, and wire them into
small pipelines.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Quick reference: broadcasting and related APIs](#quick-reference-broadcasting-and-related-apis)
- [Basic Examples](#basic-examples)
- [Advanced Examples](#advanced-examples)
- [Performance Optimization Examples](#performance-optimization-examples)
- [Error Handling and Debugging Examples](#error-handling-and-debugging-examples)
- [Summary](#summary)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

This document provides detailed usage examples for the `IMatrix<T>` generic
interface, covering everything from basic operations to advanced applications.
It is recommended to use the `Linalg` factory class to create matrix instances.

## Quick Start

The smallest complete example — create a matrix, chain a few transforms, and
print a linear-algebra result:

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixExamplesQuickStart {
    public static void main(String[] args) {
        IMatrix<Double> a = Linalg.matrix(new double[][]{{4.0, -2.0}, {-2.0, 4.0}});
        double det = a.det();
        IMatrix<Double> chained = a.multiplyByScalar(2.0).transpose().pow(2.0);
        System.out.println("det: " + det);       // 12.0  — 4*4 - (-2)*(-2)
        System.out.println("chained: " + chained);
    }
}
```

## Quick reference: broadcasting and related APIs

Use this table alongside the sections below to find broadcasting, element-wise
ops, `.npy` I/O, and real FFT entry points on `Float` / `Double` matrices and
vectors.

| Capability | Usage |
|-------------------|------------------|
| 2D broadcasting | **`IMatrix.broadcastShape`** / **`broadcastTo`**; element-wise via **`IMatrix.broadcastElementWise`** (`double[][]` / `IMatrix<Double>` / `float[][]` etc.); for two **`IMatrix<Float>`** operands use **`IFloatMatrix.broadcastElementWise`** (explicit entry under type erasure) |
| Matrix multiply, transpose, row sums, etc. | `IMatrix#mmul`, `IMatrix#transpose`, `IMatrix#rowSums`, etc. (see `IMatrix`) |
| 1D fancy index, repeat, boolean filter | `IVector#fancyGet`, `IVector#repeat`, `IVector#booleanGet` (see `IVector` and [Vector-Examples.md](Vector-Examples.md)) |
| Histogram, bins, `polyfit`, `where` | **`IVector`** static methods; **`IDoubleVector`** / **`IFloatVector`** provide same-named convenience entry points; histogram result is **`IVector.HistogramResult`** |
| `.npy` files | `com.yishape.lab.math.util.NpyArrayIO` / **`NpyArrayIO`** |
| Real FFT | `RereFFT` |

```java
import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.util.NpyArrayIO;

IMatrix<Double> c = IMatrix.broadcastElementWise(a, b, Double::sum);
IMatrix<Float> cF = IFloatMatrix.broadcastElementWise(mF1, mF2, Double::sum);
IMatrix<Double> p = m1.mmul(m2);
IVector<Double> coef = (IVector<Double>) IVector.polyfit(xVec, yVec, 1);
IVector<Float> coefF = (IVector<Float>) IVector.polyfit(xVecF, yVecF, 1);
IMatrix<Double> roundTrip = NpyArrayIO.fromByteArray(NpyArrayIO.toByteArray(matrix));
```

Unit tests: `src/test/java/com/yishape/lab/math/linalg/DenseDoubleArrayUtilitiesTest.java`.

## Basic Examples

### Matrix Creation and Basic Operations

```java
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

public class MatrixBasicExample {
    public static void main(String[] args) {
        // Recommended to use Linalg factory class
        double[][] data = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        // Create from list of row arrays
        List<double[]> rowList = Arrays.asList(
                new double[]{1.0, 2.0, 3.0},
                new double[]{4.0, 5.0, 6.0},
                new double[]{7.0, 8.0, 9.0}
        );
        IMatrix<Double> matrix2 = Linalg.matrixFromDoubleList(rowList);

        // Rows as IDoubleVector[] (IMatrix.of takes IDoubleVector[])
        IDoubleVector[] rowVecs = new IDoubleVector[]{
                IDoubleVector.of(new double[]{1.0, 2.0, 3.0}),
                IDoubleVector.of(new double[]{4.0, 5.0, 6.0}),
                IDoubleVector.of(new double[]{7.0, 8.0, 9.0})
        };
        IMatrix<Double> matrixFromRows = IMatrix.of(rowVecs);

        // Create special matrices
        IMatrix<Double> ones = Linalg.ones(3, 3);
        IMatrix<Float> zeros = Linalg.zeros(3, 3, Float.class);
        IMatrix<Double> identity = Linalg.eye(3);
        IMatrix<Double> random = Linalg.rand(3, 3);
        IMatrix<Double> randomSeeded = Linalg.rand(3, 3, 12345L);
        IMatrix<Double> randomNormal = Linalg.randn(3, 3);
        // Seeded normal: use IMatrix.randn(rows, cols, seed)
        IMatrix<Double> randomNormalSeeded = IMatrix.randn(3, 3, 12345L);

        // Create from wrapper arrays
        Double[][] doubleData = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
        IMatrix<Double> matrix4 = Linalg.matrix(doubleData);

        Float[][] floatData = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
        IMatrix<Float> matrix5 = Linalg.matrix(floatData);

        // Create diagonal matrix
        IMatrix<Double> diagonal = Linalg.diag(new Double[]{1.0, 2.0, 3.0});

        // Create from 1D array
        IMatrix<Double> reshaped = Linalg.fromArray(new double[]{1.0, 2.0, 3.0, 4.0}, 2, 2);

        // Load from file when present
        // IMatrix<Double> loaded = Linalg.load("matrix.txt");

        // Element-wise average of two same-shape matrices: IMatrix.average (two-matrix form).
        // Linalg.average(...) is the multi-matrix form aimed at column-vector arrays;
        // for ordinary matrix averaging prefer IMatrix.average.
        IMatrix<Double> averaged = IMatrix.average(matrix, matrix2, Double.class);

        // Basic operations
        IMatrix<Double> sum = matrix.add(ones);
        IMatrix<Double> diff = matrix.sub(ones);
        IMatrix<Double> transposed = matrix.transpose();

        System.out.println("matrix: " + matrix);
        System.out.println("from row vectors: " + matrixFromRows);
        System.out.println("transpose: " + transposed);
        System.out.println("averaged: " + averaged);
    }
}
```

### Basic Mathematical Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class BasicMathOperationsExample {
    public static void main(String[] args) {
        // Create matrices
        double[][] data1 = {{1.0, 2.0}, {3.0, 4.0}};
        double[][] data2 = {{5.0, 6.0}, {7.0, 8.0}};
        IMatrix<Double> matrix1 = Linalg.matrix(data1);
        IMatrix<Double> matrix2 = Linalg.matrix(data2);

        // Basic operations
        IMatrix<Double> sum = matrix1.add(matrix2);                    // [[6.0, 8.0], [10.0, 12.0]]
        IMatrix<Double> diff = matrix1.sub(matrix2);                   // [[-4.0, -4.0], [-4.0, -4.0]]
        IMatrix<Double> matrixProduct = matrix1.mmul(matrix2);         // [[19.0, 22.0], [43.0, 50.0]]

        // Scalar element-wise multiply: multiplyByScalar ≡ mmul(scalar), matching ndarray * scalar
        IMatrix<Double> scaled = matrix1.multiplyByScalar(2.0);        // [[2.0, 4.0], [6.0, 8.0]]
        IMatrix<Double> scaled2 = matrix1.mmul(2.0);
        IMatrix<Double> shifted = matrix1.sub(10.0);                   // [[-9.0, -8.0], [-7.0, -6.0]]

        // Frobenius inner product (≈ np.sum(matrix1 * matrix2)).
        // For 2D matrix multiply use mmul (≈ np.dot(A, B) for 2D arrays).
        double frob = matrix1.frobeniusInnerProduct(matrix2);

        // Element-wise product
        IMatrix<Double> hadamard = matrix1.multiply(matrix2);

        // Kronecker product (numpy.kron) and flattened outer product (np.outer(ravel, ravel))
        IMatrix<Double> kron = matrix1.kron(matrix2);
        IMatrix<Double> flatOuter = matrix1.outer(matrix2);

        System.out.println("matrix addition: " + sum);
        System.out.println("matrix product: " + matrixProduct);
        System.out.println("scalar multiply: " + scaled);
        System.out.println("mmul(scalar) matches: " + scaled2.get(0, 0));
        System.out.println("Frobenius inner product: " + frob);
        System.out.println("Hadamard product: " + hadamard);
        System.out.println("Kronecker shape: " + kron.rows() + "x" + kron.cols());
        System.out.println("flat outer shape: " + flatOuter.rows() + "x" + flatOuter.cols());
    }
}
```

### Matrix Transformations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixTransformationsExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // Transpose
        IMatrix<Double> transposed = matrix.transpose();                // [[1.0, 3.0], [2.0, 4.0]]
        IMatrix<Double> transposedNew = matrix.transposeNew();         // also a new object
        IMatrix<Double> transposedShort = matrix.t();                  // shorthand

        // Element-wise power
        IMatrix<Double> squared = matrix.pow(2.0);

        // Element-wise square root
        IMatrix<Double> sqrt = matrix.sqrt();

        // Inverse
        IMatrix<Double> inverse = matrix.inv();

        // Pseudo-inverse
        IMatrix<Double> pseudoInverse = matrix.pinv();

        // Matrix property checks
        boolean isSquare = matrix.isSquare();
        boolean isSymmetric = matrix.isSymmetric();
        boolean isPositiveDefinite = matrix.isPositiveDefinite();

        // Matrix condition number and rank
        double conditionNumber = matrix.cond();
        int rank = matrix.rank();

        System.out.println("transpose: " + transposed);
        System.out.println("squared: " + squared);
        System.out.println("sqrt: " + sqrt);
        System.out.println("is square: " + isSquare);
        System.out.println("is symmetric: " + isSymmetric);
        System.out.println("is positive definite: " + isPositiveDefinite);
        System.out.println("condition number: " + conditionNumber);
        System.out.println("rank: " + rank);
    }
}
```

### Linear Algebra Operations

#### Eigendecomposition

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class EigendecompositionExample {
    public static void main(String[] args) {
        // Eigendecomposition
        double[][] data = {{4.0, -2.0}, {-2.0, 4.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = matrix.eigen();
        IVector<Double> eigenValues = eigenResult._1;
        IMatrix<Double> eigenVectors = eigenResult._2;

        System.out.println("eigenvalues: " + eigenValues);
        System.out.println("eigenvectors: " + eigenVectors);

        // Verify: A * v = λ * v
        IVector<Double> eigenVector1 = eigenVectors.getColumn(0);
        IVector<Double> result = matrix.mmul(eigenVector1);
        // result ≈ λ * eigenVector1

        // qrEigen() / qrEigenDecomposition() are aliases of eigen();
        // they are NOT the matrix.qr() A=QR factorization.
        Tuple2<IVector<Double>, IMatrix<Double>> evShort = matrix.qrEigen();
        System.out.println("qrEigen eigenvalues: " + evShort._1);
        System.out.println("qrEigenDecomposition eigenvalues: " + matrix.qrEigenDecomposition()._1);
    }
}
```

#### Singular Value Decomposition

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple3;

public class SVDExample {
    public static void main(String[] args) {
        double[][] data = {{4.0, -2.0}, {-2.0, 4.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        // SVD: A = U * diag(S) * V^T. The third element is already V^T.
        Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = matrix.svd();
        IMatrix<Double> U = svdResult._1;                  // Left singular vectors (thin)
        IVector<Double> S = svdResult._2;                  // Singular values (descending)
        IMatrix<Double> VT = svdResult._3;                 // V^T (rows are right singular vectors)

        System.out.println("singular values: " + S);
        System.out.println("U (left singular vectors): " + U);
        System.out.println("V^T (right singular vectors as rows): " + VT);
    }
}
```

#### Matrix Decomposition

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class MatrixDecompositionExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});

        // QR factorization, not eigendecomposition
        Tuple2<IMatrix<Double>, IMatrix<Double>> qrResult = matrix.qr();
        IMatrix<Double> Q = qrResult._1;                   // Orthogonal matrix
        IMatrix<Double> R = qrResult._2;                   // Upper triangular matrix

        // LU decomposition
        Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = matrix.lu();
        IMatrix<Double> L = luResult._1;                   // Lower triangular matrix
        IMatrix<Double> U = luResult._2;                   // Upper triangular matrix

        // Cholesky decomposition: lower L with A = L * L^T
        IMatrix<Double> L_chol = matrix.cholesky();

        System.out.println("Q: " + Q);
        System.out.println("R: " + R);
        System.out.println("L: " + L);
        System.out.println("U: " + U);
        System.out.println("Cholesky L: " + L_chol);
    }
}
```

#### Linear System Solving

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class LinearSystemExample {
    public static void main(String[] args) {
        IMatrix<Double> A = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});
        IVector<Double> b = Linalg.vector(new double[]{5.0, 6.0});

        // LU decomposition
        Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = A.lu();
        IMatrix<Double> L = luResult._1;  // lower triangular
        IMatrix<Double> U = luResult._2;  // upper triangular

        // Solve linear system Ax = b
        IVector<Double> x = A.solve(b);

        // Verify result: Ax should equal b
        IVector<Double> Ax = A.mmul(x);

        System.out.println("solution x: " + x);
        System.out.println("check A*x: " + Ax);
        System.out.println("right-hand side b: " + b);
    }
}
```

#### Determinant and Trace

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class DeterminantTraceExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});

        // Determinant
        double det = matrix.det();

        // Trace
        double trace = matrix.trace();

        // Rank
        int rank = matrix.rank();

        // Condition number
        double cond = matrix.cond();

        // Matrix norms
        double frobeniusNorm = matrix.frobeniusNorm();
        double frobeniusDistance = matrix.frobeniusDistance(matrix);

        // Matrix flattening and reshaping (element count must match)
        IVector<Double> flattened = matrix.flatten();
        IMatrix<Double> reshaped = matrix.reshape(4, 1);

        System.out.println("determinant: " + det);
        System.out.println("trace: " + trace);
        System.out.println("rank: " + rank);
        System.out.println("condition number: " + cond);
        System.out.println("Frobenius norm: " + frobeniusNorm);
        System.out.println("Frobenius distance: " + frobeniusDistance);
        System.out.println("flattened: " + flattened);
        System.out.println("reshaped: " + reshaped);
    }
}
```

### Statistical Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixStatisticsExample {
    public static void main(String[] args) {
        double[][] data = {
            {12.5, 15.2, 18.7},
            {13.9, 17.1, 19.4},
            {14.8, 16.5, 20.1}
        };

        IMatrix<Double> matrix = Linalg.matrix(data);

        // Row statistics: one value per row (length = row count)
        IVector<Double> rowSums = matrix.rowSums();        // sum of each row
        IVector<Double> rowMeans = matrix.rowMeans();      // mean of each row

        // Column statistics: one value per column (length = column count)
        IVector<Double> colSums = matrix.colSums();        // sum of each column
        IVector<Double> colMeans = matrix.colMeans();      // mean of each column

        // Overall statistics (scalars via *Value(); sum()/mean() return 1×1 matrices)
        double totalSum = matrix.sumValue();               // total sum
        double totalMean = matrix.meanValue();             // overall mean
        double variance = matrix.var();                    // overall variance
        double stdDev = matrix.std();                      // overall standard deviation
        double max = matrix.max();                         // maximum
        double min = matrix.min();                         // minimum

        System.out.println("row sums: " + rowSums);
        System.out.println("column means: " + colMeans);
        System.out.println("total sum: " + totalSum);
        System.out.println("mean: " + totalMean);
        System.out.println("variance: " + variance);
        System.out.println("std dev: " + stdDev);
    }
}
```

### Data Access and Manipulation

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class DataAccessExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}});

        // Get row
        IVector<Double> row = matrix.getRow(0);

        // Get column: vector form (n); n×1 matrix form via getColumnMatrix /
        // getColumnAsCloumnVector
        IVector<Double> column = matrix.getColumn(0);
        IMatrix<Double> columnMatrix = matrix.getColumnMatrix(0);

        // Set column: vector form via setColumn; matrix-form column via putColumn
        IVector<Double> newColumn = Linalg.vector(new double[]{10.0, 11.0, 12.0});
        matrix.setColumn(0, newColumn);

        // Get multiple columns (returns an array of column vectors)
        IVector<Double>[] columnVecs = matrix.getColumns(new int[]{0, 2});

        // Get shape
        int[] shape = matrix.shape();             // [row count, column count]
        int rows = matrix.rows();                 // row count
        int cols = matrix.cols();                 // column count

        // Get and set elements
        double element = matrix.get(1, 2);
        matrix.put(1, 2, 10.0);

        // Negative indexing access
        double lastElement = matrix.get(-1, -1);  // last element
        matrix.put(-1, -1, 100.0);                // set last element

        System.out.println("row 0: " + row);
        System.out.println("column 0 (vector): " + column);
        System.out.println("column 0 (n×1 matrix) rows: " + columnMatrix.rows());
        System.out.println("column vector array length: " + columnVecs.length);
        System.out.println("matrix shape: " + Arrays.toString(shape));
        System.out.println("last element: " + lastElement);
    }
}
```

### Matrix Slice Expressions and Negative Indexing

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class MatrixSliceExpressionExample {
    public static void main(String[] args) {
        // Create test matrix
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{
            {1.0, 2.0, 3.0, 4.0, 5.0},
            {6.0, 7.0, 8.0, 9.0, 10.0},
            {11.0, 12.0, 13.0, 14.0, 15.0},
            {16.0, 17.0, 18.0, 19.0, 20.0},
            {21.0, 22.0, 23.0, 24.0, 25.0}
        });

        System.out.println("original matrix:");
        System.out.println(matrix);
        System.out.println("matrix shape: " + Arrays.toString(matrix.shape()));

        System.out.println("\n=== Basic Slice Expressions ===");

        // Basic slicing
        IMatrix<Double> slice1 = matrix.slice("1:3", "1:3");  // rows 1-2, columns 1-2
        System.out.println("slice(\"1:3\", \"1:3\"):");
        System.out.println(slice1);

        IMatrix<Double> slice2 = matrix.slice("2:", "2:");    // row 2 to end, column 2 to end
        System.out.println("slice(\"2:\", \"2:\"):");
        System.out.println(slice2);

        IMatrix<Double> slice3 = matrix.slice(":3", ":3");    // start to row 2, start to column 2
        System.out.println("slice(\":3\", \":3\"):");
        System.out.println(slice3);

        IMatrix<Double> slice4 = matrix.slice("::2", "::2");  // every other row and column
        System.out.println("slice(\"::2\", \"::2\"):");
        System.out.println(slice4);

        IMatrix<Double> slice5 = matrix.slice("1:4:2", "1:4:2"); // rows 1,3 and columns 1,3
        System.out.println("slice(\"1:4:2\", \"1:4:2\"):");
        System.out.println(slice5);

        System.out.println("\n=== Negative Indexing Slicing ===");

        // Negative indexing slicing
        IMatrix<Double> slice6 = matrix.slice("-2:", "-2:");  // last two rows and columns
        System.out.println("slice(\"-2:\", \"-2:\"):");
        System.out.println(slice6);

        IMatrix<Double> slice7 = matrix.slice(":-2", ":-2");  // all but last two rows/columns
        System.out.println("slice(\":-2\", \":-2\"):");
        System.out.println(slice7);

        IMatrix<Double> slice8 = matrix.slice("-3:-1", "-3:-1"); // 3rd-to-last through 2nd-to-last
        System.out.println("slice(\"-3:-1\", \"-3:-1\"):");
        System.out.println(slice8);

        IMatrix<Double> slice9 = matrix.slice("-4:-1:2", "-4:-1:2"); // same range, step 2
        System.out.println("slice(\"-4:-1:2\", \"-4:-1:2\"):");
        System.out.println(slice9);

        IMatrix<Double> slice10 = matrix.slice("::-1", "::-1"); // reverse both axes
        System.out.println("slice(\"::-1\", \"::-1\"):");
        System.out.println(slice10);

        System.out.println("\n=== Row and Column Slicing ===");

        // Row slicing
        IMatrix<Double> rowSlice1 = matrix.sliceRows("1:3");   // rows 1-2
        System.out.println("sliceRows(\"1:3\"):");
        System.out.println(rowSlice1);

        IMatrix<Double> rowSlice2 = matrix.sliceRows("-2:");   // last two rows
        System.out.println("sliceRows(\"-2:\"):");
        System.out.println(rowSlice2);

        IMatrix<Double> rowSlice3 = matrix.sliceRows("::2");   // every other row
        System.out.println("sliceRows(\"::2\"):");
        System.out.println(rowSlice3);

        // Column slicing
        IMatrix<Double> colSlice1 = matrix.sliceColumns("1:3"); // columns 1-2
        System.out.println("sliceColumns(\"1:3\"):");
        System.out.println(colSlice1);

        IMatrix<Double> colSlice2 = matrix.sliceColumns("-2:"); // last two columns
        System.out.println("sliceColumns(\"-2:\"):");
        System.out.println(colSlice2);

        IMatrix<Double> colSlice3 = matrix.sliceColumns("::2"); // every other column
        System.out.println("sliceColumns(\"::2\"):");
        System.out.println(colSlice3);

        System.out.println("\n=== Negative Indexing Access ===");

        // Negative indexing access
        System.out.println("matrix.get(0, 0): " + matrix.get(0, 0));     // first element
        System.out.println("matrix.get(-1, -1): " + matrix.get(-1, -1)); // last element
        System.out.println("matrix.get(-1, 0): " + matrix.get(-1, 0));   // first of last row
        System.out.println("matrix.get(0, -1): " + matrix.get(0, -1));   // last of first row
        System.out.println("matrix.get(-2, -2): " + matrix.get(-2, -2)); // 2nd-to-last diagonal

        System.out.println("\n=== Slice Expression Edge Cases ===");

        // Edge cases: empty slices
        IMatrix<Double> slice11 = matrix.slice("0:0", "0:0");
        System.out.println("slice(\"0:0\", \"0:0\"): " + slice11 + " (shape: " + Arrays.toString(slice11.shape()) + ")");

        IMatrix<Double> slice12 = matrix.slice("2:2", "2:2");
        System.out.println("slice(\"2:2\", \"2:2\"): " + slice12 + " (shape: " + Arrays.toString(slice12.shape()) + ")");

        IMatrix<Double> slice13 = matrix.slice("-1:-1", "-1:-1");
        System.out.println("slice(\"-1:-1\", \"-1:-1\"): " + slice13 + " (shape: " + Arrays.toString(slice13.shape()) + ")");

        System.out.println("\n=== Slice Expression Error Handling ===");

        try {
            // Invalid slice expression: more than two colons
            matrix.slice("1:2:3:4", "1:2");
        } catch (IllegalArgumentException e) {
            System.out.println("caught: " + e.getMessage());
        }

        try {
            // Invalid step: zero step
            matrix.slice("1:3:0", "1:3");
        } catch (IllegalArgumentException e) {
            System.out.println("caught: " + e.getMessage());
        }

        try {
            // Unparseable expression
            matrix.slice("abc", "1:2");
        } catch (IllegalArgumentException e) {
            System.out.println("caught: " + e.getMessage());
        }

        // Note: out-of-range end indices are clamped to the matrix size, not rejected.
        IMatrix<Double> clamped = matrix.slice("1:10", "1:10");
        System.out.println("slice(\"1:10\", \"1:10\") clamps to the matrix (no exception), shape: "
                + Arrays.toString(clamped.shape()));

        System.out.println("\n=== Practical Application Examples ===");

        // Get center part (excluding boundaries)
        IMatrix<Double> center = matrix.slice("1:-1", "1:-1");
        System.out.println("center (excluding boundaries):");
        System.out.println(center);

        // Get four corners
        IMatrix<Double> topLeft = matrix.slice(":2", ":2");
        IMatrix<Double> topRight = matrix.slice(":2", "-2:");
        IMatrix<Double> bottomLeft = matrix.slice("-2:", ":2");
        IMatrix<Double> bottomRight = matrix.slice("-2:", "-2:");

        System.out.println("top-left:");
        System.out.println(topLeft);
        System.out.println("top-right:");
        System.out.println(topRight);
        System.out.println("bottom-left:");
        System.out.println(bottomLeft);
        System.out.println("bottom-right:");
        System.out.println(bottomRight);

        // Diagonal: use diag() — slice("::1", "::1") is the whole matrix, not the diagonal
        IVector<Double> diagonal = matrix.diag();
        System.out.println("diagonal (via diag()):");
        System.out.println(diagonal);

        // Odd rows and even columns
        IMatrix<Double> oddRowsEvenCols = matrix.slice("1::2", "::2");
        System.out.println("odd rows and even columns:");
        System.out.println(oddRowsEvenCols);

        // Last few rows and columns
        IMatrix<Double> lastFew = matrix.slice("-3:", "-3:");
        System.out.println("last three rows and columns:");
        System.out.println(lastFew);
    }
}
```

### Data Preprocessing

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class DataPreprocessingExample {
    public static void main(String[] args) {
        IMatrix<Double> data = Linalg.matrix(new double[][]{
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0},
            {7.0, 8.0, 9.0}
        });

        // Centering: subtract each column mean
        IMatrix<Double> centered = data.center();

        // Covariance matrix
        IMatrix<Double> covMatrix = data.covariance();                  // from raw data
        IMatrix<Double> covFromCentered = data.covarianceFromCentered(); // from centered data

        // Normalization
        IMatrix<Double> normalizedRows = data.normalizeRows();          // L2 row normalization
        IMatrix<Double> normalizedCols = data.normalizeColumns();       // L2 column normalization

        System.out.println("centered: " + centered);
        System.out.println("covariance: " + covMatrix);
        System.out.println("row-normalized: " + normalizedRows);
    }
}
```

### Mathematical Functions

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MathematicalFunctionsExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // Trigonometric functions
        IMatrix<Double> sinResult = matrix.sin();          // sine
        IMatrix<Double> cosResult = matrix.cos();          // cosine
        IMatrix<Double> tanResult = matrix.tan();          // tangent

        // Hyperbolic functions
        IMatrix<Double> sinhResult = matrix.sinh();        // hyperbolic sine
        IMatrix<Double> coshResult = matrix.cosh();        // hyperbolic cosine
        IMatrix<Double> tanhResult = matrix.tanh();        // hyperbolic tangent

        // Exponential and logarithm
        IMatrix<Double> expResult = matrix.exp();          // exponential
        IMatrix<Double> logResult = matrix.log();          // natural logarithm

        // Absolute value and sign
        IMatrix<Double> absResult = matrix.abs();          // absolute value
        IMatrix<Double> signResult = matrix.sign();        // sign function

        System.out.println("sin: " + sinResult);
        System.out.println("exp: " + expResult);
        System.out.println("abs: " + absResult);
    }
}
```

### Matrix Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixOperationsExample {
    public static void main(String[] args) {
        IMatrix<Double> A = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        IMatrix<Double> B = Linalg.matrix(new double[][]{{5.0, 6.0}, {7.0, 8.0}});

        // Horizontal concatenation
        IMatrix<Double> hstacked = A.hstack(B);  // [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]

        // Vertical concatenation
        IMatrix<Double> vstacked = A.vstack(B);  // [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]

        // Split matrix
        IMatrix<Double>[] hsplit = hstacked.hsplit(new int[]{2});  // split at column 2
        IMatrix<Double>[] vsplit = vstacked.vsplit(new int[]{2});  // split at row 2

        // Matrix reshape (element count must match)
        IMatrix<Double> reshaped = A.reshape(4, 1);  // reshape to 4x1

        // Matrix copy
        IMatrix<Double> copied = A.copy();            // deep copy

        // Matrix norms
        double frobeniusNorm = A.frobeniusNorm();
        double frobeniusDistance = A.frobeniusDistance(B);

        System.out.println("hstack: " + hstacked);
        System.out.println("vstack: " + vstacked);
        System.out.println("Frobenius norm: " + frobeniusNorm);
        System.out.println("hsplit[0] rows x cols: " + hsplit[0].rows() + "x" + hsplit[0].cols());
        System.out.println("vsplit[0] rows x cols: " + vsplit[0].rows() + "x" + vsplit[0].cols());
    }
}
```

### File Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class FileOperationsExample {
    public static void main(String[] args) {
        // Save matrix to file (text format: first line "rows cols", then the data)
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        matrix.save("matrix.txt");

        // Load matrix from file
        IMatrix<Double> loaded = Linalg.load("matrix.txt");

        System.out.println("original: " + matrix);
        System.out.println("loaded: " + loaded);
    }
}
```

## Advanced Examples

### Method Chaining

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MethodChainingExample {
    public static void main(String[] args) {
        IMatrix<Double> result = Linalg.ones(3, 3)            // 3x3 all-ones
            .sub(5.0)                                         // subtract 5 from each element
            .multiplyByScalar(2.0)                            // multiply each element by 2
            .transpose()                                      // transpose
            .pow(2.0);                                        // square each element

        System.out.println("chained result: " + result);
    }
}
```

### Matrix Decomposition and Reconstruction

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple3;

public class MatrixDecompositionReconstructionExample {
    public static void main(String[] args) {
        // Build an exact rank-10 matrix: A = G * H with G (100 x 10), H (10 x 50)
        int rows = 100;
        int cols = 50;
        int trueRank = 10;

        double[][] lowRankData = new double[rows][cols];
        java.util.Random rng = new java.util.Random(42);
        double[][] g = new double[rows][trueRank];
        double[][] h = new double[trueRank][cols];
        for (int i = 0; i < rows; i++) {
            for (int r = 0; r < trueRank; r++) {
                g[i][r] = rng.nextGaussian();
            }
        }
        for (int r = 0; r < trueRank; r++) {
            for (int j = 0; j < cols; j++) {
                h[r][j] = rng.nextGaussian();
            }
        }
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                double s = 0.0;
                for (int r = 0; r < trueRank; r++) {
                    s += g[i][r] * h[r][j];
                }
                lowRankData[i][j] = s;
            }
        }

        IMatrix<Double> originalMatrix = Linalg.matrix(lowRankData);

        // SVD: A = U * diag(S) * V^T (third element is already V^T)
        Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = originalMatrix.svd();
        IMatrix<Double> U = svdResult._1;
        IVector<Double> S = svdResult._2;
        IMatrix<Double> VT = svdResult._3;

        // Reconstruction with different ranks: keep only the first testRank singular values
        for (int testRank : new int[]{1, 5, 10, 15}) {
            int r = Math.min(testRank, S.length());
            IMatrix<Double> Ur = U.subMatrix(0, U.rows(), 0, r);
            double[] sTrunc = new double[r];
            for (int i = 0; i < r; i++) {
                sTrunc[i] = S.get(i);
            }
            IMatrix<Double> VTr = VT.subMatrix(0, r, 0, VT.cols());

            IMatrix<Double> reconstructed = Ur.mmul(Linalg.diag(sTrunc)).mmul(VTr);

            double error = originalMatrix.frobeniusDistance(reconstructed);

            System.out.println("rank " + testRank + ": reconstruction error = " + error);
        }
    }
}
```

### Machine Learning Application Examples

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class MachineLearningExample {
    public static void main(String[] args) {
        // Feature matrix
        IMatrix<Double> X = Linalg.matrix(new double[][]{
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0},
            {7.0, 8.0, 9.0}
        });

        // Label vector
        IVector<Double> y = Linalg.vector(new double[]{1.0, 2.0, 3.0});

        // Data preprocessing
        IMatrix<Double> X_centered = X.center();                    // center
        IMatrix<Double> X_normalized = X.normalizeColumns();        // column normalize

        // Compute covariance matrix
        IMatrix<Double> covMatrix = X_centered.covarianceFromCentered();

        // Eigendecomposition
        Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = covMatrix.eigen();
        IVector<Double> eigenValues = eigenResult._1;
        IMatrix<Double> eigenVectors = eigenResult._2;

        // PCA projection (full basis — truncate columns for dimensionality reduction)
        IMatrix<Double> X_pca = X_centered.mmul(eigenVectors);

        System.out.println("eigenvalues: " + eigenValues);
        System.out.println("PCA result: " + X_pca);
    }
}
```

### Image Processing Examples

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class ImageProcessingExample {
    public static void main(String[] args) {
        // Simulate image matrix
        int height = 100;
        int width = 100;
        double[][] imageData = new double[height][width];

        // Generate test image data
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                imageData[i][j] = Math.sin(i * 0.1) * Math.cos(j * 0.1);
            }
        }

        IMatrix<Double> image = Linalg.matrix(imageData);

        // Image transformations
        IMatrix<Double> image_transposed = image.transpose();        // transpose
        IMatrix<Double> image_scaled = image.multiplyByScalar(2.0);  // scale
        IMatrix<Double> image_shifted = image.sub(-0.5);             // brightness shift (scalar sub; add takes a matrix)

        // Compute image statistics (scalars via *Value(); mean() returns a 1×1 matrix)
        double mean = image.meanValue();
        double std = image.std();
        double max = image.max();
        double min = image.min();

        System.out.println("image mean: " + mean);
        System.out.println("image std: " + std);
        System.out.println("image max: " + max);
        System.out.println("image min: " + min);
    }
}
```

## Performance Optimization Examples

### Memory Optimization

```java
import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MemoryOptimizationExample {
    public static void main(String[] args) {
        IDoubleMatrix matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // The fluent API is immutable: every step returns a new matrix.
        // Chaining improves readability; it does NOT reduce allocations.
        IMatrix<Double> result = matrix.add(Linalg.ones(2, 2))
                                       .multiplyByScalar(2.0)
                                       .transpose()
                                       .pow(2.0);

        // Hot loops: mutate in place instead of allocating a new matrix per update.
        IDoubleMatrix work = matrix.copy();
        work.set(0, 0, work.get(0, 0) + 1.0);   // set() ≡ put(); element mutation
        work.transposeInPlace();                // in-place transpose

        // Tight numeric loops: getData() exposes the row-major backing double[][]
        // (toDoubleArray() is a defensive copy). For bulk elementwise/GEMM work
        // prefer the accelerated primitives.
        double[][] raw = work.getData();

        System.out.println("result: " + result);
        System.out.println("raw[0][0]: " + raw[0][0]);
    }
}
```

### Batch Operations

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

import java.util.ArrayList;
import java.util.List;

public class BatchOperationsExample {
    public static void main(String[] args) {
        // Batch matrix operations
        int batchSize = 1000;
        List<IMatrix<Double>> matrices = new ArrayList<>(batchSize);

        // Create batch matrices
        for (int i = 0; i < batchSize; i++) {
            matrices.add(Linalg.rand(10, 10));
        }

        // Batch processing
        List<IMatrix<Double>> results = new ArrayList<>(batchSize);
        for (IMatrix<Double> m : matrices) {
            results.add(m.transpose().multiplyByScalar(2.0));
        }

        // Compute batch statistics (sumValue() returns a double scalar)
        double totalSum = 0;
        for (IMatrix<Double> result : results) {
            totalSum += result.sumValue();
        }

        System.out.println("batch done, total sum: " + totalSum);
    }
}
```

## Error Handling and Debugging Examples

### Exception Handling

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class ExceptionHandlingExample {
    public static void main(String[] args) {
        // Singular matrix: inverse may fail
        IMatrix<Double> singular = Linalg.matrix(new double[][]{{1.0, 1.0}, {1.0, 1.0}});
        try {
            IMatrix<Double> inverse = singular.inv();
            System.out.println("inverse: " + inverse);
        } catch (RuntimeException e) {
            System.out.println("matrix not invertible: " + e.getMessage());
            // Use pseudo-inverse instead
            IMatrix<Double> pseudoInverse = singular.pinv();
            System.out.println("pseudo-inverse: " + pseudoInverse);
        }

        // Element-wise sqrt follows IEEE semantics: negatives become NaN, no exception
        IMatrix<Double> mixed = Linalg.matrix(new double[][]{{-1.0, 2.0}, {3.0, -4.0}});
        IMatrix<Double> sqrt = mixed.sqrt();
        System.out.println("sqrt of mixed-sign matrix (NaN for negatives): " + sqrt);

        // Take absolute values first when you need real roots
        IMatrix<Double> abs = mixed.abs();
        IMatrix<Double> safeSqrt = abs.sqrt();
        System.out.println("abs then sqrt: " + safeSqrt);
    }
}
```

### Numerical Stability Check

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class NumericalStabilityExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1e-6, 1.0}, {1.0, 1e6}});

        // Check condition number
        double cond = matrix.cond();
        System.out.println("condition number: " + cond);

        if (cond > 1e10) {
            System.out.println("warning: condition number is large; results may be numerically unstable");
        }

        // Check determinant
        double det = matrix.det();
        System.out.println("determinant: " + det);

        if (Math.abs(det) < 1e-10) {
            System.out.println("warning: matrix is close to singular");
        }
    }
}
```

## Summary

This document walked through matrix operations end to end, from basics to
advanced applications. In practice:

1. Prioritize matrix operations over element loops
2. Use matrix decomposition where it compresses or stabilizes the problem
3. Watch memory use; avoid creating too many temporary matrices
4. Pick the matrix operation that matches the problem you actually have
5. Use the `Linalg` factory class to create matrix instances
6. Keep generic type arguments consistent for compile-time safety
7. Handle exceptional cases and check numerical stability
8. Use method chaining where it clarifies the pipeline

---

**Matrix examples** — from basics to pipelines, the working knowledge for
matrix operations.

## Examples

These snippets are the example companion to the topic guide
[`../Matrix-Operations.md`](../Matrix-Operations.md). Each class in this
document is a complete program you can copy and run.

## See Also

- [`../Matrix-Operations.md`](../Matrix-Operations.md) — matrix API guide (`IMatrix`, `Linalg`)
- [Vector-Examples.md](Vector-Examples.md) — vector examples (fancy indexing, `polyfit`, `where`)
- [Vector-Operations.md](../Vector-Operations.md) — vector API guide
- [Math-Utilities.md](../Math-Utilities.md) — scalar math helpers
