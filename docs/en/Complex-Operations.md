# Complex Operations

**English** | [简体中文](../zh/Complex-Operations.md)

Complex vectors and matrices through the `Linalg` facade, built on the `Complex`
scalar type and the `IComplexMatrix` / `IComplexMatrix.IComplexVector` interfaces.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
- [Main Features](#main-features)
- [Complex Autodiff](#complex-autodiff)
- [NumPy Mapping](#numpy-mapping)
- [Notes](#notes)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

`IComplexMatrix` and `IComplexMatrix.IComplexVector` cover complex matrix and
vector algebra: construction from real/imaginary parts or polar form, arithmetic,
conjugate / Hermitian transpose, matrix multiplication, Frobenius norm, inverse,
and related properties. They suit signal processing, Fourier analysis, and other
domains that need complex arithmetic.

Create instances with the `Linalg` factory methods (`Linalg.complexMatrix`,
`Linalg.complexVector`, …). Use `Complex` for scalar complex arithmetic; use
`AD.complex(...)` when you need Wirtinger-calculus gradients.

## Quick Start

```java
import com.yishape.lab.math.core.Complex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

public class ComplexQuickStart {
    public static void main(String[] args) {
        // Scalar complex numbers
        Complex c1 = new Complex(3.0, 4.0);            // 3 + 4i
        Complex c2 = Complex.of(1.0, 2.0);             // 1 + 2i
        Complex c3 = Complex.fromPolar(5.0, Math.PI / 4);  // magnitude 5, phase pi/4

        // Complex matrix from real and imaginary parts
        double[][] real = {{1.0, 2.0}, {3.0, 4.0}};
        double[][] imag = {{0.0, 1.0}, {-1.0, 0.0}};
        IComplexMatrix matrix = Linalg.complexMatrix(real, imag);

        // Complex vector
        IComplexVector vec = Linalg.complexVector(new double[]{1.0, 2.0},
                                                  new double[]{0.0, -1.0});

        // Basic matrix algebra
        IComplexMatrix conj = matrix.conjugate();
        IComplexMatrix herm = matrix.conjugateTranspose();
        Complex trace = matrix.trace();
        double norm = matrix.frobeniusNorm();

        System.out.println("c1 * c2 = " + c1.multiply(c2));
        System.out.println("matrix = " + matrix);
        System.out.println("vec = " + vec);
        System.out.println("trace = " + trace + ", ||A||_F = " + norm);
        System.out.println("Hermitian? " + matrix.isHermitian() + ", A^H rows = " + herm.rows());
    }
}
```

## Core Classes

### Complex Class

`com.yishape.lab.math.core.Complex` is the scalar complex type. It stores `real`
and `imag` as public final fields and provides arithmetic, polar conversion, and
elementary functions.

```java
import com.yishape.lab.math.core.Complex;

// Create complex numbers
Complex c1 = new Complex(3.0, 4.0);  // 3 + 4i
Complex c2 = Complex.of(1.0, 2.0);   // 1 + 2i

// Create from polar coordinates (magnitude, phase in radians)
Complex c3 = Complex.fromPolar(5.0, Math.PI / 4);  // magnitude 5, phase pi/4

// Scalar arithmetic
Complex sum = c1.add(c2);
Complex product = c1.multiply(c2);
Complex conj = c1.conjugate();
double mag = c1.magnitude();
double phase = c1.phase();
```

### IComplexMatrix Interface

`com.yishape.lab.math.linalg.complex.IComplexMatrix` is the complex matrix
interface. Create it from real/imaginary matrices or from polar form via `Linalg`.

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;

// Create from real and imaginary parts
double[][] real = {{1.0, 2.0}, {3.0, 4.0}};
double[][] imag = {{0.0, 1.0}, {-1.0, 0.0}};
IComplexMatrix matrix = Linalg.complexMatrix(real, imag);

// Create from polar coordinates (magnitude, phase)
double[][] mag = {{5.0, 0.0}, {0.0, 5.0}};
double[][] phase = {{0.0, Math.PI / 2}, {-Math.PI / 2, 0.0}};
IComplexMatrix matrixPolar = Linalg.complexMatrixFromPolar(mag, phase);
```

### IComplexVector Interface

`IComplexVector` is nested under `IComplexMatrix`
(`com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector`) and is the
complex vector type returned by `Linalg.complexVector`.

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

// Create a complex vector from real and imaginary parts
double[] real = {1.0, 2.0, 3.0};
double[] imag = {0.0, 1.0, -1.0};
IComplexVector vec = Linalg.complexVector(real, imag);

// Element access and norms
Complex first = vec.get(0);
Complex total = vec.sum();
double mag = vec.magnitude();
```

## Main Features

### Basic Operations

```java
// Addition and subtraction
IComplexMatrix sum = matrix1.add(matrix2);
IComplexMatrix diff = matrix1.sub(matrix2);

// Scalar multiplication (real or complex scalar)
IComplexMatrix scaled = matrix1.scale(2.0);
IComplexMatrix scaledComplex = matrix1.scale(new Complex(0.0, 1.0));

// Conjugate
IComplexMatrix conj = matrix1.conjugate();

// Transpose and conjugate transpose (Hermitian transpose)
IComplexMatrix transposed = matrix1.transpose();
IComplexMatrix hermitian = matrix1.conjugateTranspose();
```

### Matrix Multiplication

```java
// Complex matrix multiplication
IComplexMatrix result = matrix1.mmul(matrix2);

// Complex matrix times complex vector
IComplexMatrix.IComplexVector vecResult = matrix1.mmul(vector);
```

### Element-wise Operations

```java
// Hadamard product (element-wise multiplication)
IComplexMatrix hadamard = matrix1.hadamard(matrix2);
```

### Matrix Properties

```java
// Trace
Complex trace = matrix.trace();

// Determinant
Complex det = matrix.det();

// Frobenius norm
double norm = matrix.frobeniusNorm();

// Check if Hermitian
boolean isHerm = matrix.isHermitian();

// Real and imaginary parts as real matrices
IMatrix<Double> re = matrix.real();
IMatrix<Double> im = matrix.imag();
```

### Inverse

```java
// Matrix inverse
IComplexMatrix inv = matrix.inv();
```

## Complex Autodiff

`IDiffComplex` (created with `AD.complex(...)`) supports reverse-mode automatic
differentiation over complex vectors using Wirtinger derivatives:

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffComplex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

IComplexVector complexVec = Linalg.complexVector(
        new double[]{1.0, 2.0}, new double[]{0.5, -0.3});

IDiffComplex z = AD.complex(complexVec);
IDiffComplex loss = z.exp().sum();  // complex ops build the graph
loss.backward();                    // Wirtinger derivative backprop
IComplexVector grad = z.getGradient();
```

## NumPy Mapping

| Function | YiShape | NumPy |
|----------|---------|-------|
| Create complex matrix | `Linalg.complexMatrix(real, imag)` | `np.array(real) + 1j * np.array(imag)` |
| Complex matmul | `A.mmul(B)` | `A @ B` |
| Conjugate transpose | `A.conjugateTranspose()` | `A.conj().T` |
| Matrix inverse | `A.inv()` | `np.linalg.inv(A)` |
| Determinant | `A.det()` | `np.linalg.det(A)` |
| Frobenius norm | `A.frobeniusNorm()` | `np.linalg.norm(A, 'fro')` |

## Notes

1. **Accuracy**: complex arithmetic can accumulate rounding error. Watch
   numerical stability on large matrices (prefer `inv()` / decompositions over
   hand-rolled normal equations).
2. **Memory**: a complex matrix stores real and imaginary parts, so it uses about
   twice the memory of a real matrix of the same shape.
3. **Performance**: complex multiplication costs more than real multiplication
   (typically a few times slower per element); prefer `mmul` / `hadamard` over
   element-by-element Java loops.

## Examples

### Fourier-style power spectrum

Complex matrices often stand in for packed FFT bins. Element-wise multiplication
with the conjugate yields the power spectrum.

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;

public class ComplexPowerSpectrum {
    public static void main(String[] args) {
        // Complex matrix simulating an FFT result (each row a spectrum slice)
        double[][] real = {{1.0, 0.0}, {0.5, 0.5}};
        double[][] imag = {{0.0, 0.0}, {0.5, -0.5}};
        IComplexMatrix fftResult = Linalg.complexMatrix(real, imag);

        // Power spectrum: Z .* conj(Z) = |Z|^2 (real-valued complex entries)
        IComplexMatrix conj = fftResult.conjugate();
        IComplexMatrix power = fftResult.hadamard(conj);

        System.out.println("FFT Result: " + fftResult);
        System.out.println("Power Spectrum: " + power);
    }
}
```

### Hermitian check and vector algebra

```java
import com.yishape.lab.math.core.Complex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

public class ComplexHermitianExample {
    public static void main(String[] args) {
        // A = [[2, i], [-i, 2]] is Hermitian
        IComplexMatrix a = Linalg.complexMatrix(
                new double[][]{{2.0, 0.0}, {0.0, 2.0}},
                new double[][]{{0.0, 1.0}, {-1.0, 0.0}});
        System.out.println("Hermitian? " + a.isHermitian());  // true
        System.out.println("det = " + a.det());               // 3 + 0i

        // u = (1, i), v = (i, 1); innerProduct is sum u_k * conj(v_k)
        IComplexVector u = Linalg.complexVector(
                new double[]{1.0, 0.0}, new double[]{0.0, 1.0});
        IComplexVector v = Linalg.complexVector(
                new double[]{0.0, 1.0}, new double[]{1.0, 0.0});
        Complex ip = u.innerProduct(v);   // 0 + 0i (u and v are orthogonal)
        System.out.println("u . v = " + ip);
        System.out.println("|u| = " + u.magnitude());  // sqrt(2)
    }
}
```

## See Also

- [Vector-Operations.md](Vector-Operations.md) — real vector API (`IVector`, `Linalg`)
- [Matrix-Operations.md](Matrix-Operations.md) — real matrix API (`IMatrix`, `Linalg`)
- [Signal-Processing.md](Signal-Processing.md) — FFT and spectral tools that produce complex data
- [Autodiff-Reference.md](Autodiff-Reference.md) — `AD.complex` and Wirtinger gradients
- [Sparse-Operations.md](Sparse-Operations.md) — sparse matrices, the other advanced core type
