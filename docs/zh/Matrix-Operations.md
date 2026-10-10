# 矩阵操作

[English](../en/Matrix-Operations.md) | **简体中文**

通过 `Linalg` 门面与 `IMatrix<T>` 接口创建和操作稠密矩阵——YiShape Math 核心类型中的矩阵部分。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心接口](#核心接口)
- [主要功能](#主要功能)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [应用场景](#应用场景)
- [NumPy np.dot 映射](#numpy-npdot-映射)
- [与 NumPy 功能对照](#与-numpy-功能对照)
- [性能对比](#性能对比)
- [最佳实践](#最佳实践)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`IMatrix<T>` 接口提供了完整的泛型矩阵数学运算功能，支持 `Float` 和 `Double` 类型，包括基本数学运算、矩阵变换、线性代数运算、特征分解等。该接口采用泛型设计，支持链式操作，提供丰富的矩阵运算功能。

广播、`.npy` 与相关矩阵入口的速查表见 [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) 文首。

## 快速上手

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixQuickStart {
    public static void main(String[] args) {
        // 创建矩阵（推荐用 Linalg）
        IMatrix<Double> a = Linalg.matrix(new double[][]{
                {4.0, -2.0},
                {-2.0, 4.0}
        });
        IMatrix<Double> b = Linalg.ones(2, 2);

        // 逐元素运算与矩阵乘
        IMatrix<Double> sum = a.add(b);            // 结果 [[5.0, -1.0], [-1.0, 5.0]]
        IMatrix<Double> product = a.mmul(a);       // 结果 [[20.0, -16.0], [-16.0, 20.0]]
        IMatrix<Double> scaled = a.multiplyByScalar(2.0);

        // 线性代数
        Double det = a.det();                      // 12.0
        IVector<Double> x = a.solve(Linalg.vector(new double[]{2.0, 2.0}));
        System.out.println("det=" + det + ", x=" + x);

        // 分解（首次调用后缓存）
        IVector<Double> eigenValues = a.eigen()._1;
        IMatrix<Double> L = a.cholesky();          // 下三角 L，A = L * Lᵀ
        System.out.println("特征值=" + eigenValues);
        System.out.println("L=" + L);
    }
}
```

## 核心接口

### IMatrix 接口

`IMatrix<T>` 是矩阵操作的核心泛型接口，定义了所有矩阵运算的抽象方法，支持 `Float` 和 `Double` 类型。

### Linalg 工厂类

`Linalg` 类提供了统一的矩阵和向量创建入口，推荐使用此类来创建矩阵实例。该类采用委托模式，将创建请求委托给相应的接口实现。

**架构设计：**
- **委托链**：`Linalg` → `IMatrix` → `IFloatMatrix` / `IDoubleMatrix`
- **类型推断**：根据输入数据类型自动选择合适的实现
- **API 统一**：提供一致的命名和使用模式

## 主要功能

### 矩阵创建

#### 静态工厂方法

```java
// 推荐使用 Linalg 工厂方法

import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

// 从二维数组创建
double[][] data = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
IMatrix<Double> matrix1 = Linalg.matrix(data);

float[][] floatData = {{1f, 2f, 3f}, {4f, 5f, 6f}, {7f, 8f, 9f}};
IMatrix<Float> matrix1f = Linalg.matrix(floatData);

// 从包装类数组创建
Double[][] doubleData = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
IMatrix<Double> matrix2 = Linalg.matrix(doubleData);

Float[][] floatData2 = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
IMatrix<Float> matrix2f = Linalg.matrix(floatData2);

// 从 List 创建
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

// 从行向量数组创建（需要 IDoubleVector[]；
// 配合 import com.yishape.lab.math.linalg.IDoubleVector）
IDoubleVector[] rowVecs = {
    IDoubleVector.of(new double[]{1, 2}),
    IDoubleVector.of(new double[]{3, 4})
};
IMatrix<Double> matrix4 = IMatrix.of(rowVecs);

// 创建特殊矩阵
IMatrix<Double> ones = Linalg.ones(3, 3);        // 全 1 矩阵
IMatrix<Float> onesF = Linalg.ones(3, 3, Float.class); // Float 全 1 矩阵
IMatrix<Double> zeros = Linalg.zeros(3, 3);      // 零矩阵
IMatrix<Float> zerosF = Linalg.zeros(3, 3, Float.class); // Float 零矩阵
IMatrix<Double> identity = Linalg.eye(3);        // 单位矩阵
IMatrix<Float> identityF = Linalg.eye(3, Float.class); // Float 单位矩阵

// 随机矩阵
IMatrix<Double> random = Linalg.rand(3, 3);      // 随机矩阵（均匀分布）
IMatrix<Float> randomF = Linalg.rand(3, 3, Float.class); // Float 随机矩阵
IMatrix<Double> randomSeeded = Linalg.rand(3, 3, 12345L); // 指定种子的随机矩阵
IMatrix<Double> randomNormal = Linalg.randn(3, 3); // 随机矩阵（正态分布）
IMatrix<Float> randomNormalF = Linalg.randn(3, 3, Float.class); // Float 正态随机矩阵
IMatrix<Double> randomNormalMeanStd = Linalg.randn(3, 3, 0.0, 1.0); // 指定均值与标准差的正态分布

// 创建 Toeplitz 矩阵
double[] c = {5.0, 2.0, 1.0};                          // 第一列
double[] r = {5.0, 7.0, 3.0};                          // 第一行
IMatrix<Double> toeplitz = Linalg.toeplitz(c);          // 对称 Toeplitz：T[i][j] = c[|i-j|]
IMatrix<Double> toeplitz2 = Linalg.toeplitz(c, r);      // 非对称 Toeplitz
IMatrix<Double> toeplitz3 = Linalg.toeplitz(Linalg.vector(c)); // IVector 重载

// 创建对角矩阵
IMatrix<Double> diagonal = Linalg.diag(new Double[]{1.0, 2.0, 3.0});
IMatrix<Float> diagonalF = Linalg.diag(new Float[]{1.0f, 2.0f, 3.0f});
IMatrix<Double> diagonalFromArray = Linalg.diag(new double[]{1.0, 2.0, 3.0});
IMatrix<Float> diagonalFromArrayF = Linalg.diag(new float[]{1.0f, 2.0f, 3.0f});

// 从一维数组创建
IMatrix<Double> reshaped = Linalg.fromArray(new double[]{1, 2, 3, 4}, 2, 2);
IMatrix<Float> reshapedF = Linalg.fromArray(new float[]{1f, 2f, 3f, 4f}, 2, 2);

// 从文件加载
IMatrix<Double> loaded = Linalg.load("matrix.txt");
IMatrix<Float> loadedF = Linalg.load("matrix.txt", Float.class);

// 两矩阵逐元素平均（同维度）
IMatrix<Double> averaged = IMatrix.average(matrix1, matrix2, Double.class);
```

### 基本数学运算

#### 矩阵间运算

```java
// 加法
IMatrix<Double> sum = matrix1.add(matrix2);

// 减法
IMatrix<Double> diff = matrix1.sub(matrix2);

// 矩阵乘法
IMatrix<Double> matrixProduct = matrix1.mmul(matrix2);

// 矩阵-向量乘法
IVector<Double> vector = Linalg.vector(new double[]{1.0, 2.0, 3.0});
IVector<Double> matrixVectorProduct = matrix1.mmul(vector);

// 逐元素除法
IMatrix<Double> quotient = matrix1.divide(matrix2);

// Kronecker 积
IMatrix<Double> k = matrix1.kron(matrix2);
// 或：IMatrix<Double> k2 = Linalg.kron(matrix1, matrix2);

// 行主序展平后的外积
IMatrix<Double> o = matrix1.outer(matrix2);
```

#### 标量运算

```java
// 标量减法
IMatrix<Double> result1 = matrix1.sub(5.0);

// 标量乘法（multiplyByScalar ≡ mmul(标量)，对齐 ndarray * scalar）
IMatrix<Double> result2 = matrix1.multiplyByScalar(3.0);
IMatrix<Double> result2b = matrix1.mmul(3.0);

// Frobenius 内积
Double frob = matrix1.frobeniusInnerProduct(matrix2);

// 逐元素乘
IMatrix<Double> hadamard = matrix1.multiply(matrix2);
```

### 矩阵变换

```java
// 转置（三者均返回新矩阵，原矩阵不变）
IMatrix<Double> transposed = matrix1.transpose();      // 新对象
IMatrix<Double> transposedNew = matrix1.transposeNew(); // 新对象
IMatrix<Double> transposedShort = matrix1.t();          // 简写

// 元素级幂运算
IMatrix<Double> squared = matrix1.pow(2.0);

// 元素级开方
IMatrix<Double> sqrt = matrix1.sqrt();

// 逆
IMatrix<Double> inverse = matrix1.inv();

// 伪逆
IMatrix<Double> pseudoInverse = matrix1.pinv();

// 条件数
Double conditionNumber = matrix1.cond();

// 秩
int rank = matrix1.rank();
```

### 线性代数运算

#### 特征分解

```java
// 特征分解
Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = matrix1.eigen();
IVector<Double> eigenValues = eigenResult._1;      // 特征值
IMatrix<Double> eigenVectors = eigenResult._2;     // 特征向量

// 与 eigen() 相同：用 QR 算法求特征对（不是 qr() 因子分解）。
// qrEigen() 与 qrEigenDecomposition() 是等价的短名/长名别名。
Tuple2<IVector<Double>, IMatrix<Double>> byQrAlgo = matrix1.qrEigen();
Tuple2<IVector<Double>, IMatrix<Double>> byQrAlgoLong = matrix1.qrEigenDecomposition();
```

#### 奇异值分解

```java
// SVD：A = U * diag(S) *（VT 的前 k 行），k = min(m, n)
// 形状：U 为 m×k（瘦型）；S 长度 k（降序）；
// 第三项是完整 V^T（n×n）——重构时取 VT.subMatrix(0, k, 0, n)。
Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = matrix1.svd();
IMatrix<Double> U = svdResult._1;                  // 左奇异向量（m×k，瘦型）
IVector<Double> S = svdResult._2;                  // 奇异值（长度 k，降序）
IMatrix<Double> VT = svdResult._3;                 // V^T（n×n）——前 k 行即瘦型因子
```

**SVD 实现细节**

主路径是经典的 Golub–Reinsch 两阶段算法：**双对角约化 + BD-SQR（QR 迭代）**：

1. **阶段一 — 双对角化**：Householder 反射将矩阵约化为双对角形式（BLAS-2 更新）。
2. **阶段二 — BD-SQR**：对双对角矩阵做隐式 QR 迭代（Wilkinson 位移），得到奇异值与奇异向量。
3. **并行化**：U/V 构造通过 `ForkJoinPool` 行区间划分并行执行。

超大矩阵可走 **BLAS-3 分块双对角化**路径（`RereSVDDecompBlas3`，LAPACK DGEBRD 模式：WY 紧凑表示 + 尾部 GEMM）。在无原生 BLAS 的纯 Java 环境下，该路径在约 4×10⁶ 元素以下**更慢**，因此不是默认主路径。

**特殊策略**（`RereSVDDecompBlas2` 按规模分派，`size = m*n`）：

- **宽矩阵自动转置**：当 `m < n` 时，内部先转置为 `n×m`，再映射回原始方向。
- **按规模分派**：
  - `size <= 1000`：小矩阵 RereBidiagonal 路径（与下方稠密 Golub–Reinsch 约化是不同管线）
  - `size >= 4_000_000` 且 `useFaerStyle` 为 true：BLAS-3 FaerStyle 路径
  - `size > 2_500_000` 且 `min(m,n) >= 384`：分治路径
  - 其余（常见情形）：稠密 Golub–Reinsch 双对角 + BD-SQR
- **路径开关**：`useFaerStyle` 是**实例**字段，经 `setUseFaerStyle(boolean)` 设置（默认 `true`）。仅在 `size >= 4_000_000` 元素时生效；不是全局开关。

**数值稳定性参数**（`RereSVDDecompBlas2` / `RereSVDDecompBlas3` 的 SVD 默认值）：

| 参数 | 默认值 | 说明 |
|------------------|------------------|-------------------|
| `epsilon` | `1e-15`（`RerePrecision.getDefaultEpsilon()`） | 零阈值 |
| `maxIterations` | `6_000_000` | BD-SQR 迭代上限 |
| `TINY` | `RerePrecision.getSafeMin()` ≈ `2.2e-308` | 近零安全替换值 |

#### 矩阵分解

```java
// QR 分解
Tuple2<IMatrix<Double>, IMatrix<Double>> qrResult = matrix1.qr();
IMatrix<Double> Q = qrResult._1;                   // 正交矩阵
IMatrix<Double> R = qrResult._2;                   // 上三角矩阵

// 部分主元 LU：matrix.lu() 只返回 (L, U)，丢弃 P。
// 真实关系是 P·A = L·U，不是 A = L·U。
Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = matrix1.lu();
IMatrix<Double> L = luResult._1;                   // 下三角（单位对角）
IMatrix<Double> U = luResult._2;                   // 上三角

// 需要 P 时保留分解对象——getP() 在分解对象上，不在 (L, U) 元组上：
com.yishape.lab.math.linalg.decomposition.ILUDecomposition lu =
        com.yishape.lab.math.linalg.decomposition.Decomps.createLU();
lu.decompose(matrix1);
IMatrix<Double> P = lu.getP();                     // 或：int[] piv = lu.getPivot();

// Cholesky 分解
IMatrix<Double> L_chol = matrix1.cholesky();       // 下三角 L，A = L * Lᵀ
```

**底层算法**

| 分解 | 算法 | 关键特性 |
|----------------------|------------------|-------------------------------|
| **SVD** | 双对角约化 + BD-SQR（Golub–Reinsch）；仅在 ≥4×10⁶ 元素时走 BLAS-3 分块路径 | `RereSVDDecompBlas2` 按规模分派；宽矩阵自动转置 |
| **特征分解** | 上 Hessenberg 约化 → 实 Schur 型（QR 算法） | 面向一般稠密方阵；复共轭特征值对折叠为两个相同的实部（虚部丢弃） |
| **QR 分解** | Householder 反射 | 数值稳定的正交三角分解；`qr()` 返回 Q、R |
| **LU 分解** | Doolittle 部分主元 | `lu()` 返回 (L, U)；行主元 P 被丢弃（P·A = L·U）。经 `Decomps.createLU()` + `getP()`/`getPivot()` 取 P |
| **Cholesky** | 经典 A = L·Lᵀ（无 LDLᵀ，无主元） | 仅限对称正定；比 LU 更快更稳 |

#### 行列式和迹

```java
// 行列式
Double det = matrix1.det();

// 迹
Double trace = matrix1.trace();

// 秩
int rank = matrix1.rank();

// 条件数
Double cond = matrix1.cond();

// 矩阵范数
Double frobeniusNorm = matrix1.frobeniusNorm();            // Frobenius 范数
Double frobeniusDistance = matrix1.frobeniusDistance(matrix2); // Frobenius 距离

// 矩阵展平
IVector<Double> flattened = matrix1.flatten();             // 展平为向量

// 矩阵重塑（元素总数必须匹配）
IMatrix<Double> reshaped = matrix1.reshape(9, 1);          // 重塑为 9x1

// 矩阵拷贝
IMatrix<Double> copied = matrix1.copy();                   // 深拷贝
```

#### 线性方程组求解

```java
// 求解 Ax = b
IVector<Double> b = Linalg.vector(new double[]{5, 6, 7});
IVector<Double> x = matrix1.solve(b);

// 求解 AX = B
IMatrix<Double> B = Linalg.matrix(new double[][]{{5, 6}, {7, 8}, {9, 10}});
IMatrix<Double> X = matrix1.solve(B);
```

### 数据访问和操作

#### 行列操作

```java
// 获取行
IVector<Double> row = matrix1.getRow(0);

// 获取列
IVector<Double> column = matrix1.getColumn(0);
IMatrix<Double> columnMatrix = matrix1.getColumnMatrix(0);

// 设置列
matrix1.putColumn(0, newColumnMatrix);

// 获取多个列
IVector<Double>[] columns = matrix1.getColumns(new int[]{0, 2});

// 获取形状
int[] shape = matrix1.shape();             // [行数, 列数]
int rows = matrix1.getRowNum();            // 行数
int cols = matrix1.getColNum();            // 列数
int rowsAlt = matrix1.rows();              // 行数（替代方法）
int colsAlt = matrix1.cols();              // 列数（替代方法）

// 矩阵属性检查
boolean isSquare = matrix1.isSquare();           // 是否为方阵
boolean isSymmetric = matrix1.isSymmetric();     // 是否为对称矩阵
boolean isPositiveDefinite = matrix1.isPositiveDefinite(); // 是否为正定矩阵

// 矩阵对角操作
IVector<Double> diagonal = matrix1.diag();       // 获取对角线元素

// 数据访问
double[][] data = matrix1.toDoubleArray();              // 原始数据（IDoubleMatrix）
```

#### 矩阵切片操作

```java
// 基本切片（结束索引开区间）
IMatrix<Double> slice1 = matrix1.subMatrix(1, 3, 0, 2);  // 行 1-2，列 0-1

// 字符串切片表达式
IMatrix<Double> slice2 = matrix1.slice("1:3", "0:2");  // 行 1-2，列 0-1
IMatrix<Double> slice3 = matrix1.slice(":-1", "1:");   // 除最后一行外的所有行，从列 1 到末尾
IMatrix<Double> slice4 = matrix1.slice("::2", "::2");  // 每隔一行一列

// 负数索引切片
IMatrix<Double> slice5 = matrix1.slice("-2:", "-1:");  // 最后两行，最后一列
IMatrix<Double> slice6 = matrix1.slice("1:-1", "1:-1"); // 中间部分（不含边界）

// 行切片
IMatrix<Double> rowSlice1 = matrix1.sliceRows("1:3");   // 行 1-2
IMatrix<Double> rowSlice2 = matrix1.sliceRows("-2:");   // 最后两行
IMatrix<Double> rowSlice3 = matrix1.sliceRows("::2");   // 每隔一行

// 列切片
IMatrix<Double> colSlice1 = matrix1.sliceColumns("0:2"); // 列 0-1
IMatrix<Double> colSlice2 = matrix1.sliceColumns("-1:"); // 最后一列
IMatrix<Double> colSlice3 = matrix1.sliceColumns("::2"); // 每隔一列
```

#### 切片表达式语法

矩阵切片支持类 NumPy 的切片表达式语法，含负数索引：

```java
// 基本格式：rowSlice, colSlice
// 其中每个切片表达式格式为：start:end:step

// 完整格式示例
matrix1.slice("1:5:2", "0:3:1");  // 行 1,3，列 0,1,2
matrix1.slice("1:5", "0:3");      // 行 1-4，列 0-2
matrix1.slice("1:", ":3");        // 从行 1 到末尾，从开始到列 2
matrix1.slice("::2", "::2");      // 每隔一行一列
matrix1.slice(":", ":");          // 整个矩阵

// 负数索引示例
matrix1.slice("-3:", "-2:");      // 最后三行，最后两列
matrix1.slice(":-2", ":-1");      // 除最后两行外的所有行，除最后一列外的所有列
matrix1.slice("-4:-1", "-3:-1");  // 倒数第 4 至第 2 行，倒数第 3 至第 2 列
matrix1.slice("::-1", "::-1");    // 反转矩阵（行列都反转）
```

#### 负数索引规则

负数索引从 -1 开始，表示最后一个元素：

```java
// 对于 3x4 矩阵
// 0, 1, 2（正数，沿行）
// -3, -2, -1（负数，沿行）
// 0, 1, 2, 3（正数，沿列）
// -4, -3, -2, -1（负数，沿列）

matrix1.get(0, 0);    // 获取第一个元素
matrix1.get(-1, -1);  // 获取最后一个元素
matrix1.get(-1, 0);   // 获取最后一行的第一个元素
matrix1.get(0, -1);   // 获取第一行的最后一个元素

matrix1.slice("1:-1", "1:-1");  // 中间部分（不含边界）
matrix1.slice("-2:", "-2:");    // 右下 2x2 子矩阵
```

#### 元素操作

```java
// 获取元素
Double element = matrix1.get(1, 2);

// 设置元素
matrix1.put(1, 2, 10.0);

// 负数索引访问
Double lastElement = matrix1.get(-1, -1);  // 获取最后一个元素
matrix1.put(-1, -1, 100.0);                // 设置最后一个元素
```

### 统计运算

```java
// 行统计（每行一个值；长度 = 行数）
IVector<Double> rowSums = matrix1.rowSums();        // 每行之和
IVector<Double> rowMeans = matrix1.rowMeans();      // 每行均值

// 列统计（每列一个值；长度 = 列数）
IVector<Double> colSums = matrix1.colSums();        // 每列之和
IVector<Double> colMeans = matrix1.colMeans();      // 每列均值

// 整体统计
double sum = matrix1.sumValue();             // 总和（标量）
double mean = matrix1.meanValue();           // 整体均值（标量）
double variance = matrix1.var();             // 整体方差
double stdDev = matrix1.std();               // 整体标准差
double max = matrix1.max();                  // 最大值
double min = matrix1.min();                  // 最小值
```

> **注意：** `sum()` 与 `mean()` 返回 1×1 矩阵以便链式调用；需要标量 `double` 时用
> `sumValue()` / `meanValue()`。

### 数据转换和中心化

```java
// 中心化（每列减去列均值）
IMatrix<Double> centered = matrix1.center();

// 协方差矩阵
IMatrix<Double> covMatrix = matrix1.covariance();   // 从原始数据计算
IMatrix<Double> covFromCentered = matrix1.covarianceFromCentered(); // 从中心化数据计算

// 归一化
IMatrix<Double> normalizedRows = matrix1.normalizeRows();      // L2 行归一化
IMatrix<Double> normalizedCols = matrix1.normalizeColumns();   // L2 列归一化

// 类型转换
double[][] doubleArray = matrix1.toDoubleArray(); // 转换为 double[][]
float[][] floatArray = matrix1.toFloatArray();    // 转换为 float[][]
IVector<Double> flatArray = matrix1.flatten();    // 展平为一维向量
```

### 数学函数应用

```java
// 三角函数
IMatrix<Double> sinResult = matrix1.sin();          // 正弦
IMatrix<Double> cosResult = matrix1.cos();          // 余弦
IMatrix<Double> tanResult = matrix1.tan();          // 正切

// 双曲函数
IMatrix<Double> sinhResult = matrix1.sinh();        // 双曲正弦
IMatrix<Double> coshResult = matrix1.cosh();        // 双曲余弦
IMatrix<Double> tanhResult = matrix1.tanh();        // 双曲正切

// 指数与对数
IMatrix<Double> expResult = matrix1.exp();          // 指数
IMatrix<Double> logResult = matrix1.log();          // 自然对数

// 绝对值与符号
IMatrix<Double> absResult = matrix1.abs();          // 绝对值
IMatrix<Double> signResult = matrix1.sign();        // 符号函数
```

### 拼接、分割与范数

```java
// 矩阵拼接
IMatrix<Double> hstacked = matrix1.hstack(matrix2); // 水平拼接
IMatrix<Double> vstacked = matrix1.vstack(matrix2); // 垂直拼接

// 矩阵分割
IMatrix<Double>[] hsplit = matrix1.hsplit(new int[]{2}); // 水平分割
IMatrix<Double>[] vsplit = matrix1.vsplit(new int[]{2}); // 垂直分割

// 矩阵重塑（元素总数必须匹配）
IMatrix<Double> reshaped = matrix1.reshape(9, 1);  // 重塑为 9x1

// 矩阵拷贝
IMatrix<Double> copied = matrix1.copy();            // 深拷贝

// 矩阵范数
Double frobeniusNorm = matrix1.frobeniusNorm();     // Frobenius 范数
Double frobeniusDistance = matrix1.frobeniusDistance(matrix2); // Frobenius 距离
Double l1Norm = matrix1.norm1();                    // 矩阵 L1 范数
```

### 高级矩阵操作

#### 花式索引和子矩阵操作

```java
// 矩阵元素花式索引
int[] rowIndices = {0, 1, 2};
int[] colIndices = {1, 2};
IMatrix<Double> fancyResult = matrix1.fancyGet(rowIndices, colIndices);

// 子矩阵操作（结束索引开区间）
IMatrix<Double> subMatrix = matrix1.subMatrix(1, 3, 1, 3); // 获取子矩阵
matrix1.setSubMatrix(0, 2, 0, 2, subMatrix);               // 设置子矩阵
```

#### 矩阵属性检查

```java
// 矩阵属性检查
boolean isSquare = matrix1.isSquare();           // 是否为方阵
boolean isSymmetric = matrix1.isSymmetric();     // 是否为对称矩阵
boolean isPositiveDefinite = matrix1.isPositiveDefinite(); // 是否为正定矩阵

// 矩阵对角操作
IVector<Double> diagonal = matrix1.diag();       // 获取对角线元素
```

#### 矩阵平均和加载

```java
IMatrix<Double> average = IMatrix.average(matrix1, matrix2, Double.class);

// 指定类型从文件加载
IMatrix<Float> floatMatrix = Linalg.load("matrix.txt", Float.class);
IMatrix<Double> doubleMatrix = Linalg.load("matrix.txt", Double.class);
```

### 文件操作

```java
// 保存矩阵到文件（文本格式：首行 "rows cols"，随后是数据）
IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});
matrix.save("matrix.txt");

// 从文件加载矩阵
IMatrix<Double> loaded = Linalg.load("matrix.txt");
```

## 性能特性

### 内存优化

- 高效的二维数组操作
- 智能内存分配策略
- 尽量减少临时对象创建

### 算法优化

- 优化的线性代数算法
- 高效的矩阵分解实现
- 并行计算支持：BLAS-3 SVD 尾部更新与 U/V 构造使用 ForkJoinPool 行区间并行

### 数值稳定性

- 稳定的特征分解算法
- 条件数检查
- 奇异值处理

## 注意事项

1. **矩阵维度**：确保矩阵运算的维度兼容
2. **数值精度**：仅在精度要求不高时使用 Float 类型；一般场景优先 `Double`
3. **奇异矩阵**：部分运算（如求逆）要求矩阵可逆
4. **内存使用**：大规模矩阵操作注意内存占用
5. **行列统计**：`rowSums()` / `rowMeans()` 每行返回一个值（长度 = 行数，
   对应 `np.sum(A, axis=1)`）；`colSums()` / `colMeans()` 每列返回一个值
   （长度 = 列数，对应 `np.sum(A, axis=0)`）。方法名与语义一致。

## 扩展性

`IMatrix` 接口设计支持扩展，可以轻松添加新的矩阵类型实现：

- 稀疏矩阵
- 分布式矩阵
- 特殊结构矩阵（已支持 Toeplitz；Hankel 计划中）
- GPU 加速矩阵（由独立项目 `yishape-math-gpu` 提供；见仓库文档）

## 应用场景

### 科学计算

- 线性方程组求解
- 特征值问题
- 信号处理

### 机器学习

- 特征工程
- 数据预处理
- 模型训练

### 数据分析

- 统计计算
- 数据可视化
- 模式识别

## NumPy np.dot 映射

NumPy 的 `np.dot` 随输入维度含义不同；本库用**不同方法名**区分，避免与「Frobenius 内积」混淆：

| NumPy | YiShape | 说明 |
|--------|----------------|---------------|
| `np.dot(v, w)`（1D × 1D） | `v.innerProductValue(w)` 或 `v.dotValue(w)` | 向量内积（标量） |
| `np.dot(v, M)`（1D × 2D） | `v.mmul(M)` 或 `v.dot(M)` | 行向量 × 矩阵；两种写法等价 |
| `np.dot(A, B)`（2D × 2D） | `A.mmul(B)` | 矩阵乘（**不是** Frobenius 内积） |
| `np.sum(A * B)`（同形状） | `A.frobeniusInnerProduct(B)` | 逐元素乘积之和（Frobenius 内积） |

## 与 NumPy 功能对照

| 功能分类 | IMatrix/Linalg | NumPy | 说明 |
|---------|-------------------|-------|------|
| **矩阵创建** | | | |
| 从数组创建 | `Linalg.matrix(data)` | `np.array(data)` | 从二维数组创建矩阵 |
| 零矩阵 | `Linalg.zeros(rows, cols)` | `np.zeros((rows, cols))` | 创建零矩阵 |
| 全 1 矩阵 | `Linalg.ones(rows, cols)` | `np.ones((rows, cols))` | 创建全 1 矩阵 |
| 单位矩阵 | `Linalg.eye(n)` | `np.eye(n)` | 创建 n×n 单位矩阵 |
| 随机矩阵 | `Linalg.rand(rows, cols)` | `np.random.rand(rows, cols)` | 创建随机矩阵（均匀分布） |
| 正态随机矩阵 | `Linalg.randn(rows, cols)` | `np.random.randn(rows, cols)` | 创建正态随机矩阵 |
| 对角矩阵 | `Linalg.diag(vector)` | `np.diag(vector)` | 从向量创建对角矩阵 |
| 从一维数组重塑 | `Linalg.fromArray(data, rows, cols)` | `np.array(data).reshape(rows, cols)` | 一维数组重塑为矩阵 |
| Toeplitz 矩阵 | `Linalg.toeplitz(column)` | `scipy.linalg.toeplitz(c)` | 从第一列创建 Toeplitz |
| **基本运算** | | | |
| 矩阵加法 | `matrix1.add(matrix2)` | `matrix1 + matrix2` | 逐元素加法 |
| 矩阵减法 | `matrix1.sub(matrix2)` | `matrix1 - matrix2` | 逐元素减法 |
| 矩阵乘法 | `matrix1.mmul(matrix2)` | `matrix1 @ matrix2` | 矩阵乘法 |
| 矩阵-向量乘法 | `matrix.mmul(vector)` | `matrix @ vector` | 矩阵-向量乘法 |
| 逐元素除法 | `matrix1.divide(matrix2)` | `matrix1 / matrix2` | 逐元素除法 |
| 标量乘法 | `matrix.multiplyByScalar(s)` 或 `matrix.mmul(s)` | `matrix * scalar` | 逐元素缩放；`mmul(matrix)` 仍是矩阵乘 |
| 标量减法 | `matrix.sub(scalar)` | `matrix - scalar` | 每个元素减去标量 |
| Hadamard 积 | `matrix1.multiply(matrix2)` | `matrix1 * matrix2` | 逐元素乘积 |
| Frobenius 内积 | `matrix1.frobeniusInnerProduct(matrix2)` | `np.sum(matrix1 * matrix2)` | 逐元素乘积之和 |
| 向量外积 | `v1.outer(v2)`（IVector） | `np.outer(v1, v2)` | 两个向量的外积 |
| 外积（展平） | `A.outer(B)` | `np.outer(A.ravel(), B.ravel())` | 行主序展平后外积 |
| Kronecker 积 | `A.kron(B)` 或 `Linalg.kron(A, B)` | `np.kron(A, B)` | 分块张量积 |
| **矩阵变换** | | | |
| 转置 | `matrix.transpose()`、`matrix.t()` | `matrix.T` | 矩阵转置 |
| 幂运算 | `matrix.pow(n)` | `np.power(matrix, n)` | 元素级幂运算 |
| 开方 | `matrix.sqrt()` | `np.sqrt(matrix)` | 元素级开方 |
| 逆 | `matrix.inv()` | `np.linalg.inv(matrix)` | 矩阵求逆 |
| **线性代数** | | | |
| 特征分解 | `matrix.eigen()` | `np.linalg.eig(matrix)` | 特征值与特征向量 |
| QR 算法特征（别名） | `matrix.qrEigen()` 或 `qrEigenDecomposition()` | 与 `eigen` 数值结果相同 | 与 `eigen()` 相同；**不是** `qr()` 分解 |
| SVD 分解 | `matrix.svd()` | `np.linalg.svd(matrix)` | 返回 (U, S, V^T)；第三项是 V^T，与 NumPy 的 `Vh` 一致 |
| LU 分解 | `matrix.lu()` | `scipy.linalg.lu(matrix)` | 返回 (L, U)；scipy 返回 (P, L, U) 且满足 `A = P @ L @ U`，故 scipy 的 P 是本库 `P·A = L·U` 中 P 的转置/逆。此处丢弃 P；经 `Decomps.createLU()` + `getP()`/`getPivot()` 取 P |
| QR 分解 | `matrix.qr()` | `np.linalg.qr(matrix)` | A=QR（Q 正交，R 上三角）；**不是**特征分解 |
| Cholesky 分解 | `matrix.cholesky()` | `np.linalg.cholesky(matrix)` | Cholesky 分解 |
| 行列式 | `matrix.det()` | `np.linalg.det(matrix)` | 矩阵行列式 |
| 矩阵秩 | `matrix.rank()` | `np.linalg.matrix_rank(matrix)` | 矩阵秩 |
| 线性方程组求解 | `matrix.solve(vector)` | `np.linalg.solve(matrix, vector)` | 求解 Ax=b |
| **统计运算** | | | |
| 行和 | `matrix.rowSums()` | `np.sum(matrix, axis=1)` | 每行求和；结果长度 = 行数 |
| 列和 | `matrix.colSums()` | `np.sum(matrix, axis=0)` | 每列求和；结果长度 = 列数 |
| 行均值 | `matrix.rowMeans()` | `np.mean(matrix, axis=1)` | 每行均值 |
| 列均值 | `matrix.colMeans()` | `np.mean(matrix, axis=0)` | 每列均值 |
| 总和 | `matrix.sumValue()` | `np.sum(matrix)` | 所有元素之和（标量；`sum()` 返回 1×1 矩阵） |
| 整体均值 | `matrix.meanValue()` | `np.mean(matrix)` | 所有元素均值（标量；`mean()` 返回 1×1 矩阵） |
| 方差 | `matrix.var()` | `np.var(matrix)` | 矩阵元素方差 |
| 标准差 | `matrix.std()` | `np.std(matrix)` | 矩阵元素标准差 |
| **数据预处理** | | | |
| 中心化 | `matrix.center()` | `matrix - np.mean(matrix, axis=0)` | 列中心化 |
| 协方差矩阵 | `matrix.covariance()` | `np.cov(matrix.T)` | 计算协方差矩阵 |
| 行归一化 | `matrix.normalizeRows()` | `matrix / np.linalg.norm(matrix, axis=1, keepdims=True)` | L2 行归一化 |
| 列归一化 | `matrix.normalizeColumns()` | `matrix / np.linalg.norm(matrix, axis=0, keepdims=True)` | L2 列归一化 |
| **数据访问** | | | |
| 获取元素 | `matrix.get(row, col)` | `matrix[row, col]` | 获取指定位置元素 |
| 设置元素 | `matrix.put(row, col, value)` | `matrix[row, col] = value` | 设置指定位置元素 |
| 负数索引 | `matrix.get(-1, -1)` | `matrix[-1, -1]` | 负数索引访问 |
| 获取行 | `matrix.getRow(row)` | `matrix[row, :]` | 获取指定行 |
| 获取列 | `matrix.getColumn(col)` | `matrix[:, col]` | 获取指定列 |
| 获取形状 | `matrix.shape()` | `matrix.shape` | 获取矩阵维度 |
| **矩阵切片** | | | |
| 基本切片 | `matrix.slice(startRow, endRow, startCol, endCol)` | `matrix[startRow:endRow, startCol:endCol]` | 基本矩阵切片 |
| 字符串切片 | `matrix.slice("1:3", "0:2")` | `matrix[1:3, 0:2]` | 字符串切片表达式 |
| 负数索引 | `matrix.slice("-2:", "-1:")` | `matrix[-2:, -1:]` | 负数索引切片 |
| 步长切片 | `matrix.slice("::2", "::2")` | `matrix[::2, ::2]` | 步长切片 |
| 反转矩阵 | `matrix.slice("::-1", "::-1")` | `matrix[::-1, ::-1]` | 反转矩阵 |
| 行切片 | `matrix.sliceRows("1:3")` | `matrix[1:3, :]` | 行切片 |
| 列切片 | `matrix.sliceColumns("0:2")` | `matrix[:, 0:2]` | 列切片 |
| **矩阵范数** | | | |
| Frobenius 范数 | `matrix.frobeniusNorm()`、`matrix.frobenius()` | `np.linalg.norm(matrix, 'fro')` | Frobenius 范数 |
| **数据转换** | | | |
| 转换为 float 数组 | `matrix.toFloatArray()` | `matrix.astype(np.float32)` | 获取 float 数组 |
| 转换为 double 数组 | `matrix.toDoubleArray()` | `matrix.astype(np.float64)` | 转换为 double 数组 |
| 矩阵拷贝 | `matrix.copy()` | `matrix.copy()` | 深拷贝矩阵 |
| 矩阵重塑 | `matrix.reshape(rows, cols)` | `matrix.reshape(rows, cols)` | 重塑矩阵维度 |
| **数学函数** | | | |
| 三角函数 | `matrix.sin()`、`matrix.cos()`、`matrix.tan()` | `np.sin(matrix)`、`np.cos(matrix)`、`np.tan(matrix)` | 三角函数 |
| 双曲函数 | `matrix.sinh()`、`matrix.cosh()`、`matrix.tanh()` | `np.sinh(matrix)`、`np.cosh(matrix)`、`np.tanh(matrix)` | 双曲函数 |
| 指数与对数 | `matrix.exp()`、`matrix.log()` | `np.exp(matrix)`、`np.log(matrix)` | 指数与对数函数 |
| 绝对值 | `matrix.abs()` | `np.abs(matrix)` | 绝对值函数 |
| **矩阵操作** | | | |
| 水平拼接 | `matrix1.hstack(matrix2)` | `np.hstack([matrix1, matrix2])` | 水平堆叠矩阵 |
| 垂直拼接 | `matrix1.vstack(matrix2)` | `np.vstack([matrix1, matrix2])` | 垂直堆叠矩阵 |
| 水平分割 | `matrix.hsplit(indices)` | `np.hsplit(matrix, indices)` | 水平分割矩阵 |
| 垂直分割 | `matrix.vsplit(indices)` | `np.vsplit(matrix, indices)` | 垂直分割矩阵 |
| **高级特性** | | | |
| 伪逆 | `matrix.pinv()` | `np.linalg.pinv(matrix)` | Moore-Penrose 伪逆 |
| 条件数 | `matrix.cond()` | `np.linalg.cond(matrix)` | 矩阵条件数 |
| **文件操作** | | | |
| 保存矩阵 | `matrix.save(path)` | `np.save(path, matrix)` | 保存矩阵到文件（文本格式） |
| 加载矩阵 | `Linalg.load(path)` | `np.load(path)` | 从文件加载矩阵 |

## 性能对比

| 运算类型 | IMatrix/RereMatrix | NumPy | 优势说明 |
|---------|-------------------|-------|----------|
| **内存布局** | Java `double[][]` 带行头；核心分解内部使用扁平 `double[]` | 连续 C 数组 | Java 行引用经 JIT 优化；扁平数组为未来 SIMD/原生 BLAS 留接口 |
| **计算速度** | 纯 Java + BLAS-3 分块（SVD 等）；JIT 编译内层循环 | C/BLAS/LAPACK 优化 | 中小规模有竞争力；超大规模 NumPy 更快 |
| **跨平台** | 纯 Java，跨平台 | 需要编译 | IMatrix 无额外依赖 |
| **生态集成** | 与 Java 生态集成 | Python 生态 | 按项目需求选择 |
| **可扩展性** | 便于扩展新特性 | 功能丰富 | 两者都支持扩展 |
| **部署便利** | 无需额外运行时 | 需要 Python 环境 | IMatrix 更适合 Java 项目 |

## 最佳实践

### 何时选择 IMatrix/RereMatrix

- Java 项目中的矩阵计算需求
- 需要与 Java 生态深度集成
- 严格的内存使用要求
- 需要自定义矩阵操作和扩展

### 何时选择 NumPy

- Python 项目中的矩阵计算需求

### 重要提示

1. **标量与矩阵返回值**：`sum()` 与 `mean()` 返回 1×1 矩阵以便链式调用；
   需要 `double` 标量时用 `sumValue()` / `meanValue()`。
2. **异常处理**：部分操作可能抛出异常，如奇异矩阵求逆、切片表达式格式非法、
   切片步长为零。元素级 `sqrt()` 遵循 IEEE 语义，对负输入返回 `NaN` 而非抛异常。
3. **内存管理**：大规模矩阵操作注意内存占用，及时释放不再需要的引用。

## 示例

按主题组织的可运行示例见 [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md)——创建、
算术、分解、切片、统计与实际流水线。

## 相关文档

- [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) — 可运行的矩阵示例
- [Vector-Operations.md](Vector-Operations.md) — 核心类型的向量一侧（`IVector`、`innerProductValue`）
- [Math-Utilities.md](Math-Utilities.md) — 与矩阵配合使用的标量数学工具
- [Statistics-Operations.md](Statistics-Operations.md) — 基于矩阵的分布与假设检验
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — 消费矩阵参数的优化求解器
