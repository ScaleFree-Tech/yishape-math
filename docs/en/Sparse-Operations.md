# Sparse Matrix Operations

**English** | [简体中文](../zh/Sparse-Operations.md)

Sparse matrices through the `Linalg` facade — CSR / CSC / COO formats, special
structures, and iterative solvers on the `ISparseMatrix` interface.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Interfaces](#core-interfaces)
- [Creation](#creation)
- [Format Conversion](#format-conversion)
- [Basic Operations](#basic-operations)
- [Matrix Properties](#matrix-properties)
- [Convert to Dense](#convert-to-dense)
- [Special Sparse Matrices](#special-sparse-matrices)
- [Sparse Formats](#sparse-formats)
- [Sparse Autodiff](#sparse-autodiff)
- [Sparse Iterative Solvers](#sparse-iterative-solvers)
- [SciPy Mapping](#scipy-mapping)
- [Notes](#notes)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

A sparse matrix stores only nonzero entries. When most elements are zero, sparse
storage saves memory and skips zero work in arithmetic.

The `com.yishape.lab.math.linalg.sparse` package supports three mainstream
formats — CSR, CSC, and COO — plus specialized implementations for diagonal,
tridiagonal, identity, and zero matrices. Create instances with the `Linalg`
factories (`Linalg.sparse`, `Linalg.sparseFromCSR`, …). Use `AD.sparse(...)`
when you need gradients that stay sparse.

## Quick Start

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;
import com.yishape.lab.math.linalg.sparse.SparseFormat;

public class SparseQuickStart {
    public static void main(String[] args) {
        // Build a sparse matrix from a dense array (zeros below tolerance are dropped)
        double[][] dense = {
            {2.0, 0.0, 0.0, 0.0},
            {0.0, 2.0, 0.0, 0.0},
            {0.0, 0.0, 2.0, 0.0},
            {0.0, 0.0, 0.0, 2.0}
        };
        ISparseMatrix a = Linalg.sparse(dense);   // 4x4, nnz = 4

        // Sparse matrix-vector multiply
        IVector<Double> x = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        IVector<Double> y = a.multiply(x);        // [2, 4, 6, 8]

        // Solve A z = y with CG + ILU(0); factor the preconditioner first
        ISparsePreconditioner ilu = Linalg.sparseILU();
        ilu.factor(a);
        ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-10, 100, ilu);
        IVector<Double> z = cg.solve(a, y);

        System.out.println("nnz = " + a.nnz() + ", format = " + a.format());
        System.out.println("y = " + y);
        System.out.println("z = " + z);
        System.out.println("iterations = " + cg.getIterationCount()
                + ", residual = " + cg.getResidual());
    }
}
```

## Core Interfaces

### ISparseMatrix

`com.yishape.lab.math.linalg.sparse.ISparseMatrix` is the sparse matrix interface.
It exposes format queries (`format()`, `nnz()`, `sparsity()`), conversion
(`toFormat`, `toDense`, `toDenseArray`), and arithmetic (`add`, `sub`, `scale`,
`multiply`, `transpose`, `hadamard`).

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.SparseFormat;
```

### SparseFormat

`SparseFormat` is the storage-format enum: `CSR`, `CSC`, `COO`. Read the current
format with `sparse.format()` and convert with `sparse.toFormat(SparseFormat.CSR)`.

## Creation

### From a dense matrix

```java
double[][] dense = {
    {1.0, 0.0, 0.0, 0.0},
    {0.0, 2.0, 0.0, 0.0},
    {0.0, 0.0, 3.0, 0.0},
    {0.0, 0.0, 0.0, 4.0}
};

// From a dense array (nonzeros detected automatically, default tolerance 1e-10)
ISparseMatrix sparse = Linalg.sparse(dense);

// From a dense array with an explicit tolerance
ISparseMatrix sparse2 = Linalg.sparse(dense, 1e-10);
```

### Special sparse matrices

```java
// Sparse identity
ISparseMatrix identity = Linalg.sparseEye(4);       // 4x4 identity
ISparseMatrix identity2 = Linalg.sparseEye(3, 4);   // 3x4 identity

// Sparse diagonal
double[] diag = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix diagSparse = Linalg.sparseDiag(diag);      // 4x4 diagonal
ISparseMatrix diagSparse2 = Linalg.sparseDiag(diag, 5);  // 5x5 diagonal

// Specialized diagonal implementation (faster structure-aware ops)
ISparseMatrix diagSpecial = Linalg.diagonalSparse(diag);

// Tridiagonal
double[] lower = {1.0, 2.0, 3.0};     // sub-diagonal
double[] main = {4.0, 5.0, 6.0, 7.0}; // main diagonal
double[] upper = {8.0, 9.0, 10.0};    // super-diagonal
ISparseMatrix tridiag = Linalg.tridiagonalSparse(lower, main, upper);

// Sparse zero matrix
ISparseMatrix zero = Linalg.zeroSparse(3, 4);  // 3x4 zero matrix
```

### From compressed formats

```java
// COO (Coordinate)
int[] rowIdx = {0, 1, 2, 3};
int[] colIdx = {0, 1, 2, 3};
double[] values = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix coo = Linalg.sparseFromCOO(rowIdx, colIdx, values, 4, 4);

// CSR (Compressed Sparse Row)
int[] rowPtr = {0, 1, 2, 3, 4};
int[] colInd = {0, 1, 2, 3};
double[] csrValues = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix csr = Linalg.sparseFromCSR(rowPtr, colInd, csrValues, 4, 4);

// CSC (Compressed Sparse Column)
int[] cscRowInd = {0, 1, 2, 3};
int[] colPtr = {0, 1, 2, 3, 4};
double[] cscValues = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix csc = Linalg.sparseFromCSC(cscRowInd, colPtr, cscValues, 4, 4);
```

## Format Conversion

```java
// Convert to a specific format
ISparseMatrix csr = sparse.toFormat(SparseFormat.CSR);
ISparseMatrix csc = sparse.toFormat(SparseFormat.CSC);
ISparseMatrix coo = sparse.toFormat(SparseFormat.COO);

// Read the current format
SparseFormat format = sparse.format();
```

## Basic Operations

```java
// Matrix addition / subtraction
ISparseMatrix sum = sparse1.add(sparse2);
ISparseMatrix diff = sparse1.sub(sparse2);

// Scalar multiplication
ISparseMatrix scaled = sparse.scale(2.0);

// Sparse-sparse matrix multiply
ISparseMatrix product = sparse1.multiply(sparse2);

// Sparse matrix times dense vector
IVector<Double> result = sparse.multiply(vector);
```

## Matrix Properties

```java
// Number of stored nonzeros
int nnz = sparse.nnz();

// Sparsity (fraction of structural zeros)
double sparsity = sparse.sparsity();

// Frobenius norm
double norm = sparse.frobeniusNorm();

// Single element
double value = sparse.get(row, col);

// Transpose
ISparseMatrix transposed = sparse.transpose();
```

## Convert to Dense

```java
// Dense matrix interface
IMatrix<Double> dense = sparse.toDense();

// Dense 2-D array
double[][] denseArray = sparse.toDenseArray();
```

## Special Sparse Matrices

The specializations live as nested types of `ISpecialSparseMatrix` and are what
the `Linalg.diagonalSparse` / `tridiagonalSparse` / `identitySparse` /
`zeroSparse` factories return. Prefer the factories; construct the nested classes
directly only when you need the concrete type (for example `getDiagonal()`).

### DiagonalSparseMatrix

Diagonal matrix — nonzeros only on the main diagonal.

```java
import com.yishape.lab.math.linalg.sparse.ISpecialSparseMatrix;

// Prefer Linalg.diagonalSparse(diag); the nested class is the implementation
double[] diag = {1.0, 2.0, 3.0};
ISpecialSparseMatrix.DiagonalSparseMatrix diagMat =
    new ISpecialSparseMatrix.DiagonalSparseMatrix(diag);

double[] diagValues = diagMat.getDiagonal();  // [1.0, 2.0, 3.0]
```

### TridiagonalSparseMatrix

Tridiagonal matrix — nonzeros only on the main diagonal and its immediate
neighbors.

```java
double[] lower = {1.0, 2.0};     // sub-diagonal
double[] main = {4.0, 5.0, 6.0}; // main diagonal
double[] upper = {7.0, 8.0};     // super-diagonal
ISpecialSparseMatrix.TridiagonalSparseMatrix triMat =
    new ISpecialSparseMatrix.TridiagonalSparseMatrix(lower, main, upper);
```

### IdentitySparseMatrix

Specialized identity.

```java
ISpecialSparseMatrix.IdentitySparseMatrix identity =
    new ISpecialSparseMatrix.IdentitySparseMatrix(4);  // 4x4
```

### ZeroSparseMatrix

Zero matrix — stores no elements.

```java
ISpecialSparseMatrix.ZeroSparseMatrix zero =
    new ISpecialSparseMatrix.ZeroSparseMatrix(3, 4);  // 3x4
```

## Sparse Formats

### COO (Coordinate)

Stores a row index, column index, and value for every nonzero. Best for the
assembly phase; convert to CSR/CSC for arithmetic.

**Pros**: simple to build, easy to understand

**Cons**: lower storage efficiency, not ideal for arithmetic

### CSR (Compressed Sparse Row)

Row-compressed storage; nonzeros grouped by row. Best for row-oriented work and
sparse matrix-vector multiply.

**Pros**: fast row operations, compact storage

**Cons**: column operations are slower

### CSC (Compressed Sparse Column)

Column-compressed storage; nonzeros grouped by column. Best for column-oriented
work.

**Pros**: fast column operations, compact storage

**Cons**: row operations are slower

## Sparse Autodiff

`IDiffSparseMatrix` (created with `AD.sparse(...)`) supports reverse-mode AD on
sparse matrices. Gradients are returned as `ISparseMatrix` (the pattern may
densify):

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffSparseMatrix;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;

ISparseMatrix sparseMatrix = Linalg.sparseFromCOO(
        new int[]{0, 1, 2}, new int[]{0, 1, 2},
        new double[]{1.0, 2.0, 3.0}, 3, 3);

IDiffSparseMatrix A = AD.sparse(sparseMatrix);
IDiffVector x = AD.vector(new double[]{1.0, 2.0, 3.0});

IDiffVector y = A.matmul(x);          // sparse @ dense
IDiffVector loss = y.square().sum();
loss.backward();                      // backprop through the graph
ISparseMatrix gradA = A.getGradient();  // ISparseMatrix; pattern may densify
```

## Sparse Iterative Solvers

### Preconditioner interface

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// factor(A) analyzes A; apply(r) returns M^{-1} r
public interface ISparsePreconditioner {
    IVector<Double> apply(IVector<Double> r);
    void factor(ISparseMatrix A);
}
```

### ILU(0) / ILUT preconditioners

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// ILU(0) — incomplete LU with no fill-in
ISparsePreconditioner ilu = Linalg.sparseILU();

// ILUT — incomplete LU with drop tolerance
ISparsePreconditioner ilut = Linalg.sparseILU(1e-4);
```

### Conjugate Gradient (CG)

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// CG with an ILU preconditioner (A must be SPD).
// Call factor(A) on the preconditioner before solve — solvers do not do it for you.
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-8, 1000, ilu);
IVector<Double> x = cg.solve(A, b);

// CG with no preconditioner (pass null)
ISparseLinearSolver cg2 = Linalg.sparseSolverCG(1e-8, 1000, null);
```

### BiCGStab

```java
// BiCGStab with ILU — for nonsymmetric systems
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver bicgstab = Linalg.sparseSolverBiCGStab(1e-8, 1000, ilu);
IVector<Double> x = bicgstab.solve(A, b);
```

### Restarted GMRES(m)

```java
import com.yishape.lab.math.linalg.sparse.impl.SparseGMRESSolver;

// GMRES(30) — restarted Arnoldi + modified Gram-Schmidt + Givens rotations
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver gmres = Linalg.sparseSolverGMRES(1e-8, 1000, 30, ilu);
IVector<Double> x = gmres.solve(A, b);

// Residual history (concrete solver type)
double[] residuals = ((SparseGMRESSolver) gmres).getResidualHistory();
```

### Choosing a solver

| System | Recommended entry point |
|--------|-------------------------|
| Diagonal / tridiagonal structure | `Linalg.diagonalSparse` / `Linalg.tridiagonalSparse` + structure-aware ops |
| Symmetric positive definite | `Linalg.sparseSolverCG` + `Linalg.sparseILU()` |
| Nonsymmetric | `Linalg.sparseSolverBiCGStab` or `Linalg.sparseSolverGMRES` + ILU |
| Iteration count / residual | `ISparseLinearSolver.getIterationCount()` / `getResidual()` |

Always call `precond.factor(A)` before `solve` when passing an ILU
preconditioner; the solvers call `apply` but never `factor`.

`LinearSystemSolver.solve()` (for `IMatrix` coefficient matrices) contains a
sparse dispatch path: when the coefficient matrix also implements `ISparseMatrix`,
it routes to CG (symmetric) or GMRES (nonsymmetric), with a fast path for
`ISpecialSparseMatrix.DiagonalSparseMatrix`. For a plain `ISparseMatrix`, call
the `ISparseLinearSolver` factories above directly.

## SciPy Mapping

| Function | YiShape | SciPy |
|----------|---------|-------|
| From dense | `Linalg.sparse(dense)` | `scipy.sparse.csr_matrix(dense)` |
| Identity | `Linalg.sparseEye(n)` | `scipy.sparse.eye(n)` |
| Diagonal | `Linalg.sparseDiag(v)` | `scipy.sparse.diags(v)` |
| COO format | `Linalg.sparseFromCOO(...)` | `scipy.sparse.coo_matrix(...)` |
| CSR format | `Linalg.sparseFromCSR(...)` | `scipy.sparse.csr_matrix(...)` |
| Convert format | `A.toFormat(CSR)` | `A.tocsr()` |
| To dense | `A.toDense()` | `A.toarray()` |
| CG | `Linalg.sparseSolverCG(...)` | `scipy.sparse.linalg.cg()` |
| BiCGStab | `Linalg.sparseSolverBiCGStab(...)` | `scipy.sparse.linalg.bicgstab()` |
| GMRES | `Linalg.sparseSolverGMRES(...)` | `scipy.sparse.linalg.gmres()` |
| ILU preconditioner | `Linalg.sparseILU()` | `scipy.sparse.linalg.spilu()` |

## Notes

1. **Nonzero tolerance**: `Linalg.sparse(dense)` drops entries with
   `|value| <= 1e-10` by default; pass an explicit tolerance when needed.
2. **Format choice**:
   - assemble in COO
   - compute in CSR / CSC
   - column work in CSC, row work in CSR
3. **Memory**: sparse storage starts to win once density drops below roughly
   30–50% (format-dependent).
4. **Performance**: sparse matrix-vector multiply is typically much faster than
   dense at high sparsity (often 10–100x); sparse-sparse multiply cost depends on
   fill-in, not just `nnz`.

## Examples

### Build, convert, and multiply

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.SparseFormat;

public class SparseBuildExample {
    public static void main(String[] args) {
        // Assemble in COO
        int[] rows = {0, 0, 1, 2, 3};
        int[] cols = {0, 2, 1, 2, 3};
        double[] vals = {1.0, 2.0, 3.0, 4.0, 5.0};
        ISparseMatrix a = Linalg.sparseFromCOO(rows, cols, vals, 4, 4);

        // Convert for arithmetic
        ISparseMatrix csr = a.toFormat(SparseFormat.CSR);
        System.out.println("nnz = " + csr.nnz() + ", sparsity = " + csr.sparsity());

        // Sparse @ dense
        IVector<Double> x = Linalg.vector(new double[]{1.0, 1.0, 1.0, 1.0});
        IVector<Double> y = csr.multiply(x);
        System.out.println("A x = " + y);

        // Transpose and Hadamard
        ISparseMatrix at = csr.transpose();
        ISparseMatrix aa = csr.hadamard(csr);
        System.out.println("A^T nnz = " + at.nnz() + ", A.*A nnz = " + aa.nnz());
    }
}
```

### Solve an SPD system with CG + ILU

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;
import com.yishape.lab.math.linalg.sparse.impl.SparseGMRESSolver;

public class SparseSolveExample {
    public static void main(String[] args) {
        // SPD diagonal system: A = diag(2, 3, 4), b = [2, 6, 12] -> x = [1, 2, 3]
        ISparseMatrix a = Linalg.sparseDiag(new double[]{2.0, 3.0, 4.0});
        IVector<Double> b = Linalg.vector(new double[]{2.0, 6.0, 12.0});

        ISparsePreconditioner ilu = Linalg.sparseILU();
        ilu.factor(a);
        ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-12, 100, ilu);
        IVector<Double> x = cg.solve(a, b);
        System.out.println("x = " + x);
        System.out.println("iters = " + cg.getIterationCount()
                + ", res = " + cg.getResidual());

        // Same system through GMRES; inspect the residual history
        ISparseLinearSolver gmres = Linalg.sparseSolverGMRES(1e-12, 100, 30, null);
        IVector<Double> x2 = gmres.solve(a, b);
        double[] hist = ((SparseGMRESSolver) gmres).getResidualHistory();
        System.out.println("gmres x = " + x2 + ", history length = " + hist.length);
    }
}
```

## See Also

- [Matrix-Operations.md](Matrix-Operations.md) — dense matrix API (`IMatrix`, `Linalg`)
- [Vector-Operations.md](Vector-Operations.md) — dense vector API (`IVector`, `Linalg`)
- [Complex-Operations.md](Complex-Operations.md) — complex matrices, the other advanced core type
- [Autodiff-Reference.md](Autodiff-Reference.md) — `AD.sparse` and sparse gradients
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — larger-scale linear systems and optimization
