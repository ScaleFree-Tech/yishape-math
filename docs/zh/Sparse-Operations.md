# 稀疏矩阵运算

[English](../en/Sparse-Operations.md) | **简体中文**

通过 `Linalg` 门面进行稀疏矩阵运算——CSR / CSC / COO 格式、特殊结构，
以及基于 `ISparseMatrix` 接口的迭代求解器。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心接口](#核心接口)
- [创建](#创建)
- [格式转换](#格式转换)
- [基本运算](#基本运算)
- [矩阵属性](#矩阵属性)
- [转换为稠密矩阵](#转换为稠密矩阵)
- [特殊稀疏矩阵](#特殊稀疏矩阵)
- [稀疏格式](#稀疏格式)
- [稀疏自动微分](#稀疏自动微分)
- [稀疏迭代求解器](#稀疏迭代求解器)
- [SciPy 对照](#scipy-对照)
- [注意事项](#注意事项)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

稀疏矩阵只存储非零元素。当矩阵大部分元素为零时，稀疏存储能显著节省内存，
并在运算中跳过零元素。

`com.yishape.lab.math.linalg.sparse` 包支持三种主流格式——CSR、CSC、COO——
以及对角、三对角、单位、零矩阵等特殊实现。用 `Linalg` 工厂方法创建实例
（`Linalg.sparse`、`Linalg.sparseFromCSR` 等）。需要保持稀疏结构的梯度时用
`AD.sparse(...)`。

## 快速上手

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;
import com.yishape.lab.math.linalg.sparse.SparseFormat;

public class SparseQuickStart {
    public static void main(String[] args) {
        // 由稠密数组创建稀疏矩阵（低于容差的元素视为零并丢弃）
        double[][] dense = {
            {2.0, 0.0, 0.0, 0.0},
            {0.0, 2.0, 0.0, 0.0},
            {0.0, 0.0, 2.0, 0.0},
            {0.0, 0.0, 0.0, 2.0}
        };
        ISparseMatrix a = Linalg.sparse(dense);   // 4x4，nnz = 4

        // 稀疏矩阵乘稠密向量
        IVector<Double> x = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        IVector<Double> y = a.multiply(x);        // [2, 4, 6, 8]

        // 用 CG + ILU(0) 求解 A z = y；预条件子需先 factor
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

## 核心接口

### ISparseMatrix

`com.yishape.lab.math.linalg.sparse.ISparseMatrix` 是稀疏矩阵接口，提供格式查询
（`format()`、`nnz()`、`sparsity()`）、转换（`toFormat`、`toDense`、`toDenseArray`）
与算术运算（`add`、`sub`、`scale`、`multiply`、`transpose`、`hadamard`）。

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.SparseFormat;
```

### SparseFormat

`SparseFormat` 是存储格式枚举：`CSR`、`CSC`、`COO`。用 `sparse.format()` 读取当前
格式，用 `sparse.toFormat(SparseFormat.CSR)` 转换。

## 创建

### 从稠密矩阵创建

```java
double[][] dense = {
    {1.0, 0.0, 0.0, 0.0},
    {0.0, 2.0, 0.0, 0.0},
    {0.0, 0.0, 3.0, 0.0},
    {0.0, 0.0, 0.0, 4.0}
};

// 从稠密数组创建（自动检测非零元，默认容差 1e-10）
ISparseMatrix sparse = Linalg.sparse(dense);

// 从稠密数组创建（指定容差）
ISparseMatrix sparse2 = Linalg.sparse(dense, 1e-10);
```

### 特殊稀疏矩阵

```java
// 稀疏单位矩阵
ISparseMatrix identity = Linalg.sparseEye(4);       // 4x4 单位矩阵
ISparseMatrix identity2 = Linalg.sparseEye(3, 4);   // 3x4 单位矩阵

// 稀疏对角矩阵
double[] diag = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix diagSparse = Linalg.sparseDiag(diag);      // 4x4 对角矩阵
ISparseMatrix diagSparse2 = Linalg.sparseDiag(diag, 5);  // 5x5 对角矩阵

// 特殊对角实现（结构感知运算更快）
ISparseMatrix diagSpecial = Linalg.diagonalSparse(diag);

// 三对角矩阵
double[] lower = {1.0, 2.0, 3.0};     // 下对角线
double[] main = {4.0, 5.0, 6.0, 7.0}; // 主对角线
double[] upper = {8.0, 9.0, 10.0};    // 上对角线
ISparseMatrix tridiag = Linalg.tridiagonalSparse(lower, main, upper);

// 稀疏零矩阵
ISparseMatrix zero = Linalg.zeroSparse(3, 4);  // 3x4 零矩阵
```

### 从压缩格式创建

```java
// COO（坐标格式）
int[] rowIdx = {0, 1, 2, 3};
int[] colIdx = {0, 1, 2, 3};
double[] values = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix coo = Linalg.sparseFromCOO(rowIdx, colIdx, values, 4, 4);

// CSR（压缩稀疏行）
int[] rowPtr = {0, 1, 2, 3, 4};
int[] colInd = {0, 1, 2, 3};
double[] csrValues = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix csr = Linalg.sparseFromCSR(rowPtr, colInd, csrValues, 4, 4);

// CSC（压缩稀疏列）
int[] cscRowInd = {0, 1, 2, 3};
int[] colPtr = {0, 1, 2, 3, 4};
double[] cscValues = {1.0, 2.0, 3.0, 4.0};
ISparseMatrix csc = Linalg.sparseFromCSC(cscRowInd, colPtr, cscValues, 4, 4);
```

## 格式转换

```java
// 转换为指定格式
ISparseMatrix csr = sparse.toFormat(SparseFormat.CSR);
ISparseMatrix csc = sparse.toFormat(SparseFormat.CSC);
ISparseMatrix coo = sparse.toFormat(SparseFormat.COO);

// 读取当前格式
SparseFormat format = sparse.format();
```

## 基本运算

```java
// 矩阵加法 / 减法
ISparseMatrix sum = sparse1.add(sparse2);
ISparseMatrix diff = sparse1.sub(sparse2);

// 标量乘法
ISparseMatrix scaled = sparse.scale(2.0);

// 稀疏-稀疏矩阵乘法
ISparseMatrix product = sparse1.multiply(sparse2);

// 稀疏矩阵乘稠密向量
IVector<Double> result = sparse.multiply(vector);
```

## 矩阵属性

```java
// 存储的非零元个数
int nnz = sparse.nnz();

// 稀疏度（结构零元素比例）
double sparsity = sparse.sparsity();

// Frobenius 范数
double norm = sparse.frobeniusNorm();

// 单个元素
double value = sparse.get(row, col);

// 转置
ISparseMatrix transposed = sparse.transpose();
```

## 转换为稠密矩阵

```java
// 稠密矩阵接口
IMatrix<Double> dense = sparse.toDense();

// 稠密二维数组
double[][] denseArray = sparse.toDenseArray();
```

## 特殊稀疏矩阵

特殊实现是 `ISpecialSparseMatrix` 的嵌套类型，也正是
`Linalg.diagonalSparse` / `tridiagonalSparse` / `identitySparse` / `zeroSparse`
工厂的返回值。优先使用工厂方法；只有需要具体类型（例如 `getDiagonal()`）时才直接
构造嵌套类。

### DiagonalSparseMatrix

对角矩阵——仅主对角线有非零元。

```java
import com.yishape.lab.math.linalg.sparse.ISpecialSparseMatrix;

// 优先用 Linalg.diagonalSparse(diag)；嵌套类是其具体实现
double[] diag = {1.0, 2.0, 3.0};
ISpecialSparseMatrix.DiagonalSparseMatrix diagMat =
    new ISpecialSparseMatrix.DiagonalSparseMatrix(diag);

double[] diagValues = diagMat.getDiagonal();  // [1.0, 2.0, 3.0]
```

### TridiagonalSparseMatrix

三对角矩阵——仅主对角线及其相邻两条对角线有非零元。

```java
double[] lower = {1.0, 2.0};     // 下对角线
double[] main = {4.0, 5.0, 6.0}; // 主对角线
double[] upper = {7.0, 8.0};     // 上对角线
ISpecialSparseMatrix.TridiagonalSparseMatrix triMat =
    new ISpecialSparseMatrix.TridiagonalSparseMatrix(lower, main, upper);
```

### IdentitySparseMatrix

单位矩阵的特殊实现。

```java
ISpecialSparseMatrix.IdentitySparseMatrix identity =
    new ISpecialSparseMatrix.IdentitySparseMatrix(4);  // 4×4 单位矩阵
```

### ZeroSparseMatrix

零矩阵——不存储任何元素。

```java
ISpecialSparseMatrix.ZeroSparseMatrix zero =
    new ISpecialSparseMatrix.ZeroSparseMatrix(3, 4);  // 3×4 零矩阵
```

## 稀疏格式

### COO（坐标格式）

为每个非零元存储行索引、列索引和值。适合组装阶段；算术运算前请转为 CSR/CSC。

**优点**：构建简单，容易理解

**缺点**：存储效率较低，不适合算术运算

### CSR（压缩稀疏行）

按行压缩存储，非零元按行组织。适合行优先操作和稀疏矩阵-向量乘法。

**优点**：行操作高效，存储紧凑

**缺点**：列操作较慢

### CSC（压缩稀疏列）

按列压缩存储，非零元按列组织。适合列优先操作。

**优点**：列操作高效，存储紧凑

**缺点**：行操作较慢

## 稀疏自动微分

`IDiffSparseMatrix`（由 `AD.sparse(...)` 创建）支持稀疏矩阵上的反向模式自动微分。
梯度以 `ISparseMatrix` 返回（非零模式可能变密）：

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

IDiffVector y = A.matmul(x);            // 稀疏 @ 稠密
IDiffVector loss = y.square().sum();
loss.backward();                        // 反向传播构建梯度
ISparseMatrix gradA = A.getGradient();  // 类型为 ISparseMatrix，模式可能变密
```

## 稀疏迭代求解器

### 预条件子接口

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// factor(A) 分解矩阵，apply(r) 返回 M^{-1} r
public interface ISparsePreconditioner {
    IVector<Double> apply(IVector<Double> r);
    void factor(ISparseMatrix A);
}
```

### ILU(0) / ILUT 预条件子

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// ILU(0) — 无填充不完全 LU 分解
ISparsePreconditioner ilu = Linalg.sparseILU();

// ILUT — 带阈值截断的不完全 LU
ISparsePreconditioner ilut = Linalg.sparseILU(1e-4);
```

### 共轭梯度（CG）

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;

// 带 ILU 预条件的 CG（A 须为对称正定）。
// 求解前必须对预条件子调用 factor(A)——求解器只调用 apply，不会代劳。
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-8, 1000, ilu);
IVector<Double> x = cg.solve(A, b);

// 无预条件的 CG（传 null）
ISparseLinearSolver cg2 = Linalg.sparseSolverCG(1e-8, 1000, null);
```

### BiCGStab

```java
// 带 ILU 的 BiCGStab——适用于非对称方程组
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver bicgstab = Linalg.sparseSolverBiCGStab(1e-8, 1000, ilu);
IVector<Double> x = bicgstab.solve(A, b);
```

### 重启 GMRES(m)

```java
import com.yishape.lab.math.linalg.sparse.impl.SparseGMRESSolver;

// GMRES(30) — 重启 Arnoldi + 修正 Gram-Schmidt + Givens 旋转
ISparsePreconditioner ilu = Linalg.sparseILU();
ilu.factor(A);
ISparseLinearSolver gmres = Linalg.sparseSolverGMRES(1e-8, 1000, 30, ilu);
IVector<Double> x = gmres.solve(A, b);

// 残差历史（具体求解器类型）
double[] residuals = ((SparseGMRESSolver) gmres).getResidualHistory();
```

### 如何选择求解器

| 方程组 | 推荐入口 |
|--------|---------|
| 对角 / 三对角结构 | `Linalg.diagonalSparse` / `Linalg.tridiagonalSparse` + 结构感知运算 |
| 对称正定 | `Linalg.sparseSolverCG` + `Linalg.sparseILU()` |
| 非对称 | `Linalg.sparseSolverBiCGStab` 或 `Linalg.sparseSolverGMRES` + ILU |
| 迭代次数 / 残差 | `ISparseLinearSolver.getIterationCount()` / `getResidual()` |

传入 ILU 预条件子时，务必在 `solve` 之前调用 `precond.factor(A)`；
求解器只调用 `apply`，不会调用 `factor`。

`LinearSystemSolver.solve()`（面向 `IMatrix` 系数矩阵）含有稀疏分派路径：
当系数矩阵同时实现 `ISparseMatrix` 时，会路由到 CG（对称）或 GMRES（非对称），
并对 `ISpecialSparseMatrix.DiagonalSparseMatrix` 走快速路径。对普通的
`ISparseMatrix`，请直接调用上面的 `ISparseLinearSolver` 工厂。

## SciPy 对照

| 功能 | YiShape | SciPy |
|------|---------|-------|
| 从稠密创建 | `Linalg.sparse(dense)` | `scipy.sparse.csr_matrix(dense)` |
| 单位矩阵 | `Linalg.sparseEye(n)` | `scipy.sparse.eye(n)` |
| 对角矩阵 | `Linalg.sparseDiag(v)` | `scipy.sparse.diags(v)` |
| COO 格式 | `Linalg.sparseFromCOO(...)` | `scipy.sparse.coo_matrix(...)` |
| CSR 格式 | `Linalg.sparseFromCSR(...)` | `scipy.sparse.csr_matrix(...)` |
| 格式转换 | `A.toFormat(CSR)` | `A.tocsr()` |
| 转稠密 | `A.toDense()` | `A.toarray()` |
| CG | `Linalg.sparseSolverCG(...)` | `scipy.sparse.linalg.cg()` |
| BiCGStab | `Linalg.sparseSolverBiCGStab(...)` | `scipy.sparse.linalg.bicgstab()` |
| GMRES | `Linalg.sparseSolverGMRES(...)` | `scipy.sparse.linalg.gmres()` |
| ILU 预条件 | `Linalg.sparseILU()` | `scipy.sparse.linalg.spilu()` |

## 注意事项

1. **非零容差**：`Linalg.sparse(dense)` 默认丢弃 `|value| <= 1e-10` 的元素；
   需要时请显式传入容差。
2. **格式选择**：
   - 组装阶段用 COO
   - 运算阶段用 CSR / CSC
   - 列操作用 CSC，行操作用 CSR
3. **内存**：密度低于约 30–50% 时（与格式有关），稀疏存储开始显现优势。
4. **性能**：高稀疏度下稀疏矩阵-向量乘通常远快于稠密（常见 10–100 倍）；
   稀疏-稀疏乘法的开销取决于填充，而不仅是 `nnz`。

## 示例

### 构建、转换与乘法

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.SparseFormat;

public class SparseBuildExample {
    public static void main(String[] args) {
        // 用 COO 组装
        int[] rows = {0, 0, 1, 2, 3};
        int[] cols = {0, 2, 1, 2, 3};
        double[] vals = {1.0, 2.0, 3.0, 4.0, 5.0};
        ISparseMatrix a = Linalg.sparseFromCOO(rows, cols, vals, 4, 4);

        // 转换后做算术
        ISparseMatrix csr = a.toFormat(SparseFormat.CSR);
        System.out.println("nnz = " + csr.nnz() + ", sparsity = " + csr.sparsity());

        // 稀疏 @ 稠密
        IVector<Double> x = Linalg.vector(new double[]{1.0, 1.0, 1.0, 1.0});
        IVector<Double> y = csr.multiply(x);
        System.out.println("A x = " + y);

        // 转置与 Hadamard 积
        ISparseMatrix at = csr.transpose();
        ISparseMatrix aa = csr.hadamard(csr);
        System.out.println("A^T nnz = " + at.nnz() + ", A.*A nnz = " + aa.nnz());
    }
}
```

### 用 CG + ILU 求解对称正定方程组

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.sparse.ISparseLinearSolver;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.sparse.ISparsePreconditioner;
import com.yishape.lab.math.linalg.sparse.impl.SparseGMRESSolver;

public class SparseSolveExample {
    public static void main(String[] args) {
        // 对角 SPD 系统：A = diag(2, 3, 4)，b = [2, 6, 12] -> x = [1, 2, 3]
        ISparseMatrix a = Linalg.sparseDiag(new double[]{2.0, 3.0, 4.0});
        IVector<Double> b = Linalg.vector(new double[]{2.0, 6.0, 12.0});

        ISparsePreconditioner ilu = Linalg.sparseILU();
        ilu.factor(a);
        ISparseLinearSolver cg = Linalg.sparseSolverCG(1e-12, 100, ilu);
        IVector<Double> x = cg.solve(a, b);
        System.out.println("x = " + x);
        System.out.println("iters = " + cg.getIterationCount()
                + ", res = " + cg.getResidual());

        // 同一系统用 GMRES 求解；查看残差历史
        ISparseLinearSolver gmres = Linalg.sparseSolverGMRES(1e-12, 100, 30, null);
        IVector<Double> x2 = gmres.solve(a, b);
        double[] hist = ((SparseGMRESSolver) gmres).getResidualHistory();
        System.out.println("gmres x = " + x2 + ", history length = " + hist.length);
    }
}
```

## 相关文档

- [Matrix-Operations.md](Matrix-Operations.md) — 稠密矩阵 API（`IMatrix`、`Linalg`）
- [Vector-Operations.md](Vector-Operations.md) — 稠密向量 API（`IVector`、`Linalg`）
- [Complex-Operations.md](Complex-Operations.md) — 复数矩阵，另一种核心高级类型
- [Autodiff-Reference.md](Autodiff-Reference.md) — `AD.sparse` 与稀疏梯度
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — 大规模线性方程组与优化
