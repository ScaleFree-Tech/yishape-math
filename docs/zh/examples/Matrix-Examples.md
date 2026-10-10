# 矩阵运算示例

[English](../../en/examples/Matrix-Examples.md) | **简体中文**

`Linalg` 门面与 `IMatrix<T>` 接口的可运行示例——创建矩阵、做分解、切片、链式操作，并接入小型数据流水线。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [广播与相关 API 速查](#广播与相关-api-速查)
- [基础示例](#基础示例)
- [进阶示例](#进阶示例)
- [性能优化示例](#性能优化示例)
- [错误处理与调试示例](#错误处理与调试示例)
- [总结](#总结)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

本文档提供了 `IMatrix<T>` 泛型接口的详细使用示例，涵盖从基础操作到高级应用的各个方面。推荐使用 `Linalg` 工厂类来创建矩阵实例。

## 快速上手

最小完整示例——创建矩阵、链式变换并打印线性代数结果：

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixExamplesQuickStart {
    public static void main(String[] args) {
        IMatrix<Double> a = Linalg.matrix(new double[][]{{4.0, -2.0}, {-2.0, 4.0}});
        double det = a.det();
        IMatrix<Double> chained = a.multiplyByScalar(2.0).transpose().pow(2.0);
        System.out.println("行列式: " + det);   // 12.0  — 4*4 - (-2)*(-2)
        System.out.println("链式操作: " + chained);
    }
}
```

## 广播与相关 API 速查

与下文各节示例配合阅读，便于快速定位 `Float` / `Double` 矩阵与向量上的广播、逐元素运算、`.npy` 与实数 FFT 等入口。

| 能力 | 使用方式 |
|-------------------|------------------|
| 二维广播 | **`IMatrix.broadcastShape`** / **`broadcastTo`**；逐元素运算为 **`IMatrix.broadcastElementWise`**（`double[][]` / `IMatrix<Double>` / `float[][]` 等）；两个操作数均为 **`IMatrix<Float>`** 时用 **`IFloatMatrix.broadcastElementWise`**（泛型擦除下需显式入口） |
| 矩阵乘、转置、行和等 | `IMatrix#mmul`、`IMatrix#transpose`、`IMatrix#rowSums` 等（见 `IMatrix`） |
| 一维选取、重复、布尔过滤 | `IVector#fancyGet`、`IVector#repeat`、`IVector#booleanGet`（见 `IVector` 与 [Vector-Examples.md](Vector-Examples.md)） |
| 直方图、分箱、`polyfit`、`where` | **`IVector`** 静态方法；`IDoubleVector` / `IFloatVector` 提供同名便捷入口；直方图结果为 **`IVector.HistogramResult`** |
| `.npy` 文件 | `com.yishape.lab.math.util.NpyArrayIO` / **`NpyArrayIO`** |
| 实数 FFT | `RereFFT` |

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

单元测试：`src/test/java/com/yishape/lab/math/linalg/DenseDoubleArrayUtilitiesTest.java`。

## 基础示例

### 矩阵创建和基本操作

```java
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

public class MatrixBasicExample {
    public static void main(String[] args) {
        // 推荐使用 Linalg 工厂类创建矩阵
        double[][] data = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        // 从 List<double[]> 创建（每行一个 double[]）
        List<double[]> rowList = Arrays.asList(
                new double[]{1.0, 2.0, 3.0},
                new double[]{4.0, 5.0, 6.0},
                new double[]{7.0, 8.0, 9.0}
        );
        IMatrix<Double> matrix2 = Linalg.matrixFromDoubleList(rowList);

        // 从行向量数组创建：IMatrix.of 需要 IDoubleVector[]（体现与 Linalg 分工）
        IDoubleVector[] rowVecs = new IDoubleVector[]{
                IDoubleVector.of(new double[]{1.0, 2.0, 3.0}),
                IDoubleVector.of(new double[]{4.0, 5.0, 6.0}),
                IDoubleVector.of(new double[]{7.0, 8.0, 9.0})
        };
        IMatrix<Double> matrixFromRows = IMatrix.of(rowVecs);

        // 创建特殊矩阵
        IMatrix<Double> ones = Linalg.ones(3, 3);
        IMatrix<Float> zeros = Linalg.zeros(3, 3, Float.class);
        IMatrix<Double> identity = Linalg.eye(3);
        IMatrix<Double> random = Linalg.rand(3, 3);
        IMatrix<Double> randomSeeded = Linalg.rand(3, 3, 12345L);
        IMatrix<Double> randomNormal = Linalg.randn(3, 3);
        // 指定种子的正态随机矩阵：用 IMatrix.randn(rows, cols, seed)
        IMatrix<Double> randomNormalSeeded = IMatrix.randn(3, 3, 12345L);

        // 从包装类数组创建
        Double[][] doubleData = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
        IMatrix<Double> matrix4 = Linalg.matrix(doubleData);

        Float[][] floatData = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
        IMatrix<Float> matrix5 = Linalg.matrix(floatData);

        // 创建对角矩阵
        IMatrix<Double> diagonal = Linalg.diag(new Double[]{1.0, 2.0, 3.0});

        // 从一维数组创建
        IMatrix<Double> reshaped = Linalg.fromArray(new double[]{1.0, 2.0, 3.0, 4.0}, 2, 2);

        // 从文件加载（需存在可读矩阵文本文件）
        // IMatrix<Double> loaded = Linalg.load("matrix.txt");

        // 同形状矩阵逐元素平均：使用 IMatrix.average（两矩阵版本）
        // Linalg.average(多个矩阵) 面向「列向量数组」的高级用法，一般矩阵平均请用本方法
        IMatrix<Double> averaged = IMatrix.average(matrix, matrix2, Double.class);

        // 基本运算
        IMatrix<Double> sum = matrix.add(ones);
        IMatrix<Double> diff = matrix.sub(ones);
        IMatrix<Double> transposed = matrix.transpose();

        System.out.println("矩阵: " + matrix);
        System.out.println("从行向量构建: " + matrixFromRows);
        System.out.println("转置: " + transposed);
        System.out.println("多矩阵平均: " + averaged);
    }
}
```

### 基本数学运算

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class BasicMathOperationsExample {
    public static void main(String[] args) {
        // 创建矩阵
        double[][] data1 = {{1.0, 2.0}, {3.0, 4.0}};
        double[][] data2 = {{5.0, 6.0}, {7.0, 8.0}};
        IMatrix<Double> matrix1 = Linalg.matrix(data1);
        IMatrix<Double> matrix2 = Linalg.matrix(data2);

        // 基本运算
        IMatrix<Double> sum = matrix1.add(matrix2);                    // 结果 [[6.0, 8.0], [10.0, 12.0]]
        IMatrix<Double> diff = matrix1.sub(matrix2);                   // 结果 [[-4.0, -4.0], [-4.0, -4.0]]
        IMatrix<Double> matrixProduct = matrix1.mmul(matrix2);         // 结果 [[19.0, 22.0], [43.0, 50.0]]

        // 标量逐元素乘：multiplyByScalar 与 mmul(标量) 等价（对齐 NumPy A*s）
        IMatrix<Double> scaled = matrix1.multiplyByScalar(2.0);        // 结果 [[2.0, 4.0], [6.0, 8.0]]
        IMatrix<Double> scaled2 = matrix1.mmul(2.0);
        IMatrix<Double> shifted = matrix1.sub(10.0);                   // 结果 [[-9.0, -8.0], [-7.0, -6.0]]

        // Frobenius 内积（≈ np.sum(matrix1 * matrix2)）；二维矩阵乘请用 mmul（≈ np.dot(A,B)）
        double frob = matrix1.frobeniusInnerProduct(matrix2);

        // 逐元素乘积
        IMatrix<Double> hadamard = matrix1.multiply(matrix2);

        // Kronecker 积（numpy.kron）与展平外积（np.outer(ravel,ravel)）
        IMatrix<Double> kron = matrix1.kron(matrix2);
        IMatrix<Double> flatOuter = matrix1.outer(matrix2);

        System.out.println("矩阵加法结果: " + sum);
        System.out.println("矩阵乘法结果: " + matrixProduct);
        System.out.println("标量乘法结果: " + scaled);
        System.out.println("mmul(标量) 与上式相同: " + scaled2.get(0, 0));
        System.out.println("Frobenius 内积: " + frob);
        System.out.println("Hadamard 积: " + hadamard);
        System.out.println("Kronecker 形状: " + kron.rows() + "x" + kron.cols());
        System.out.println("展平外积形状: " + flatOuter.rows() + "x" + flatOuter.cols());
    }
}
```

### 矩阵变换

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixTransformationsExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // 转置
        IMatrix<Double> transposed = matrix.transpose();                // 结果 [[1.0, 3.0], [2.0, 4.0]]
        IMatrix<Double> transposedNew = matrix.transposeNew();         // 同样是新对象
        IMatrix<Double> transposedShort = matrix.t();                  // 简写形式

        // 元素级幂运算
        IMatrix<Double> squared = matrix.pow(2.0);

        // 元素级开方
        IMatrix<Double> sqrt = matrix.sqrt();

        // 逆
        IMatrix<Double> inverse = matrix.inv();

        // 伪逆
        IMatrix<Double> pseudoInverse = matrix.pinv();

        // 矩阵属性检查
        boolean isSquare = matrix.isSquare();
        boolean isSymmetric = matrix.isSymmetric();
        boolean isPositiveDefinite = matrix.isPositiveDefinite();

        // 条件数与秩
        double conditionNumber = matrix.cond();
        int rank = matrix.rank();

        System.out.println("转置: " + transposed);
        System.out.println("平方: " + squared);
        System.out.println("开方: " + sqrt);
        System.out.println("是否为方阵: " + isSquare);
        System.out.println("是否为对称矩阵: " + isSymmetric);
        System.out.println("是否为正定矩阵: " + isPositiveDefinite);
        System.out.println("条件数: " + conditionNumber);
        System.out.println("矩阵秩: " + rank);
    }
}
```

### 线性代数运算

#### 特征分解

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class EigendecompositionExample {
    public static void main(String[] args) {
        // 特征分解
        double[][] data = {{4.0, -2.0}, {-2.0, 4.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = matrix.eigen();
        IVector<Double> eigenValues = eigenResult._1;
        IMatrix<Double> eigenVectors = eigenResult._2;

        System.out.println("特征值: " + eigenValues);
        System.out.println("特征向量: " + eigenVectors);

        // 验证：A * v = λ * v
        IVector<Double> eigenVector1 = eigenVectors.getColumn(0);
        IVector<Double> result = matrix.mmul(eigenVector1);
        // result ≈ λ * eigenVector1

        // qrEigen() / qrEigenDecomposition() 与 eigen() 相同；
        // 与 matrix.qr()（A=QR 因子分解）完全不同
        Tuple2<IVector<Double>, IMatrix<Double>> evShort = matrix.qrEigen();
        System.out.println("qrEigen 特征值: " + evShort._1);
        System.out.println("qrEigenDecomposition 特征值: " + matrix.qrEigenDecomposition()._1);
    }
}
```

#### 奇异值分解

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple3;

public class SVDExample {
    public static void main(String[] args) {
        double[][] data = {{4.0, -2.0}, {-2.0, 4.0}};
        IMatrix<Double> matrix = Linalg.matrix(data);

        // SVD：A = U * diag(S) * V^T。第三项已经是 V^T。
        Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = matrix.svd();
        IMatrix<Double> U = svdResult._1;                  // 左奇异向量（瘦型）
        IVector<Double> S = svdResult._2;                  // 奇异值（降序）
        IMatrix<Double> VT = svdResult._3;                 // V^T（行即右奇异向量）

        System.out.println("奇异值: " + S);
        System.out.println("U（左奇异向量）: " + U);
        System.out.println("V^T（右奇异向量按行）: " + VT);
    }
}
```

#### 矩阵分解

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class MatrixDecompositionExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});

        // QR 分解，不是特征分解
        Tuple2<IMatrix<Double>, IMatrix<Double>> qrResult = matrix.qr();
        IMatrix<Double> Q = qrResult._1;                   // 正交矩阵
        IMatrix<Double> R = qrResult._2;                   // 上三角矩阵

        // LU 分解
        Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = matrix.lu();
        IMatrix<Double> L = luResult._1;                   // 下三角矩阵
        IMatrix<Double> U = luResult._2;                   // 上三角矩阵

        // Cholesky 分解：下三角 L，A = L * L^T
        IMatrix<Double> L_chol = matrix.cholesky();

        System.out.println("Q矩阵: " + Q);
        System.out.println("R矩阵: " + R);
        System.out.println("L矩阵: " + L);
        System.out.println("U矩阵: " + U);
        System.out.println("Cholesky L: " + L_chol);
    }
}
```

#### 线性方程组求解

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class LinearSystemExample {
    public static void main(String[] args) {
        IMatrix<Double> A = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});
        IVector<Double> b = Linalg.vector(new double[]{5.0, 6.0});

        // LU 分解
        Tuple2<IMatrix<Double>, IMatrix<Double>> luResult = A.lu();
        IMatrix<Double> L = luResult._1;  // 下三角矩阵
        IMatrix<Double> U = luResult._2;  // 上三角矩阵

        // 求解 Ax = b
        IVector<Double> x = A.solve(b);

        // 验证：Ax 应等于 b
        IVector<Double> Ax = A.mmul(x);

        System.out.println("解向量x: " + x);
        System.out.println("验证Ax: " + Ax);
        System.out.println("右侧向量b: " + b);
    }
}
```

#### 行列式和迹

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class DeterminantTraceExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{2.0, 1.0}, {1.0, 3.0}});

        // 行列式
        double det = matrix.det();

        // 迹
        double trace = matrix.trace();

        // 秩
        int rank = matrix.rank();

        // 条件数
        double cond = matrix.cond();

        // 矩阵范数
        double frobeniusNorm = matrix.frobeniusNorm();
        double frobeniusDistance = matrix.frobeniusDistance(matrix);

        // 矩阵展平与重塑（元素总数必须匹配）
        IVector<Double> flattened = matrix.flatten();
        IMatrix<Double> reshaped = matrix.reshape(4, 1);

        System.out.println("行列式: " + det);
        System.out.println("迹: " + trace);
        System.out.println("秩: " + rank);
        System.out.println("条件数: " + cond);
        System.out.println("Frobenius范数: " + frobeniusNorm);
        System.out.println("Frobenius距离: " + frobeniusDistance);
        System.out.println("展平向量: " + flattened);
        System.out.println("重塑矩阵: " + reshaped);
    }
}
```

### 统计运算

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

        // 行统计：每行一个值（长度 = 行数）
        IVector<Double> rowSums = matrix.rowSums();        // 每行之和
        IVector<Double> rowMeans = matrix.rowMeans();      // 每行均值

        // 列统计：每列一个值（长度 = 列数）
        IVector<Double> colSums = matrix.colSums();        // 每列之和
        IVector<Double> colMeans = matrix.colMeans();      // 每列均值

        // 整体统计（标量用 *Value()；sum()/mean() 返回 1×1 矩阵）
        double totalSum = matrix.sumValue();               // 总和
        double totalMean = matrix.meanValue();             // 整体均值
        double variance = matrix.var();                    // 整体方差
        double stdDev = matrix.std();                      // 整体标准差
        double max = matrix.max();                         // 最大值
        double min = matrix.min();                         // 最小值

        System.out.println("行和: " + rowSums);
        System.out.println("列均值: " + colMeans);
        System.out.println("总和: " + totalSum);
        System.out.println("均值: " + totalMean);
        System.out.println("方差: " + variance);
        System.out.println("标准差: " + stdDev);
    }
}
```

### 数据访问和操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class DataAccessExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}});

        // 获取行
        IVector<Double> row = matrix.getRow(0);

        // 获取列（向量形式 n；矩阵形式 n×1 用 getColumnMatrix / getColumnAsCloumnVector）
        IVector<Double> column = matrix.getColumn(0);
        IMatrix<Double> columnMatrix = matrix.getColumnMatrix(0);

        // 设置列（向量用 setColumn；矩阵形式列用 putColumn）
        IVector<Double> newColumn = Linalg.vector(new double[]{10.0, 11.0, 12.0});
        matrix.setColumn(0, newColumn);

        // 获取多个列（返回列向量数组）
        IVector<Double>[] columnVecs = matrix.getColumns(new int[]{0, 2});

        // 获取形状
        int[] shape = matrix.shape();             // [行数, 列数]
        int rows = matrix.rows();                 // 行数
        int cols = matrix.cols();                 // 列数

        // 获取和设置元素
        double element = matrix.get(1, 2);
        matrix.put(1, 2, 10.0);

        // 负数索引访问
        double lastElement = matrix.get(-1, -1);  // 获取最后一个元素
        matrix.put(-1, -1, 100.0);                // 设置最后一个元素

        System.out.println("第0行: " + row);
        System.out.println("第0列(向量): " + column);
        System.out.println("第0列(n×1矩阵)行数: " + columnMatrix.rows());
        System.out.println("列向量数组长度: " + columnVecs.length);
        System.out.println("矩阵形状: " + Arrays.toString(shape));
        System.out.println("最后一个元素: " + lastElement);
    }
}
```

### 矩阵切片表达式和负数索引

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;

public class MatrixSliceExpressionExample {
    public static void main(String[] args) {
        // 创建测试矩阵
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{
            {1.0, 2.0, 3.0, 4.0, 5.0},
            {6.0, 7.0, 8.0, 9.0, 10.0},
            {11.0, 12.0, 13.0, 14.0, 15.0},
            {16.0, 17.0, 18.0, 19.0, 20.0},
            {21.0, 22.0, 23.0, 24.0, 25.0}
        });

        System.out.println("原始矩阵:");
        System.out.println(matrix);
        System.out.println("矩阵形状: " + Arrays.toString(matrix.shape()));

        System.out.println("\n=== 基本切片表达式 ===");

        // 基本切片
        IMatrix<Double> slice1 = matrix.slice("1:3", "1:3");  // 行1-2，列1-2
        System.out.println("slice(\"1:3\", \"1:3\"):");
        System.out.println(slice1);

        IMatrix<Double> slice2 = matrix.slice("2:", "2:");    // 从行2到末尾，从列2到末尾
        System.out.println("slice(\"2:\", \"2:\"):");
        System.out.println(slice2);

        IMatrix<Double> slice3 = matrix.slice(":3", ":3");    // 从开始到行2，从开始到列2
        System.out.println("slice(\":3\", \":3\"):");
        System.out.println(slice3);

        IMatrix<Double> slice4 = matrix.slice("::2", "::2");  // 每隔一行一列
        System.out.println("slice(\"::2\", \"::2\"):");
        System.out.println(slice4);

        IMatrix<Double> slice5 = matrix.slice("1:4:2", "1:4:2"); // 行1,3，列1,3
        System.out.println("slice(\"1:4:2\", \"1:4:2\"):");
        System.out.println(slice5);

        System.out.println("\n=== 负数索引切片 ===");

        // 负数索引切片
        IMatrix<Double> slice6 = matrix.slice("-2:", "-2:");  // 最后两行，最后两列
        System.out.println("slice(\"-2:\", \"-2:\"):");
        System.out.println(slice6);

        IMatrix<Double> slice7 = matrix.slice(":-2", ":-2");  // 除最后两行外的所有行，除最后两列外的所有列
        System.out.println("slice(\":-2\", \":-2\"):");
        System.out.println(slice7);

        IMatrix<Double> slice8 = matrix.slice("-3:-1", "-3:-1"); // 倒数第3-2行，倒数第3-2列
        System.out.println("slice(\"-3:-1\", \"-3:-1\"):");
        System.out.println(slice8);

        IMatrix<Double> slice9 = matrix.slice("-4:-1:2", "-4:-1:2"); // 同范围，步长为2
        System.out.println("slice(\"-4:-1:2\", \"-4:-1:2\"):");
        System.out.println(slice9);

        IMatrix<Double> slice10 = matrix.slice("::-1", "::-1"); // 行列都反转
        System.out.println("slice(\"::-1\", \"::-1\"):");
        System.out.println(slice10);

        System.out.println("\n=== 行切片和列切片 ===");

        // 行切片
        IMatrix<Double> rowSlice1 = matrix.sliceRows("1:3");   // 行1-2
        System.out.println("sliceRows(\"1:3\"):");
        System.out.println(rowSlice1);

        IMatrix<Double> rowSlice2 = matrix.sliceRows("-2:");   // 最后两行
        System.out.println("sliceRows(\"-2:\"):");
        System.out.println(rowSlice2);

        IMatrix<Double> rowSlice3 = matrix.sliceRows("::2");   // 每隔一行
        System.out.println("sliceRows(\"::2\"):");
        System.out.println(rowSlice3);

        // 列切片
        IMatrix<Double> colSlice1 = matrix.sliceColumns("1:3"); // 列1-2
        System.out.println("sliceColumns(\"1:3\"):");
        System.out.println(colSlice1);

        IMatrix<Double> colSlice2 = matrix.sliceColumns("-2:"); // 最后两列
        System.out.println("sliceColumns(\"-2:\"):");
        System.out.println(colSlice2);

        IMatrix<Double> colSlice3 = matrix.sliceColumns("::2"); // 每隔一列
        System.out.println("sliceColumns(\"::2\"):");
        System.out.println(colSlice3);

        System.out.println("\n=== 负数索引访问 ===");

        // 负数索引访问
        System.out.println("matrix.get(0, 0): " + matrix.get(0, 0));     // 第一个元素
        System.out.println("matrix.get(-1, -1): " + matrix.get(-1, -1)); // 最后一个元素
        System.out.println("matrix.get(-1, 0): " + matrix.get(-1, 0));   // 最后一行的第一个元素
        System.out.println("matrix.get(0, -1): " + matrix.get(0, -1));   // 第一行的最后一个元素
        System.out.println("matrix.get(-2, -2): " + matrix.get(-2, -2)); // 倒数第二行倒数第二列

        System.out.println("\n=== 切片表达式边界情况 ===");

        // 边界情况：空切片
        IMatrix<Double> slice11 = matrix.slice("0:0", "0:0");
        System.out.println("slice(\"0:0\", \"0:0\"): " + slice11 + " (形状: " + Arrays.toString(slice11.shape()) + ")");

        IMatrix<Double> slice12 = matrix.slice("2:2", "2:2");
        System.out.println("slice(\"2:2\", \"2:2\"): " + slice12 + " (形状: " + Arrays.toString(slice12.shape()) + ")");

        IMatrix<Double> slice13 = matrix.slice("-1:-1", "-1:-1");
        System.out.println("slice(\"-1:-1\", \"-1:-1\"): " + slice13 + " (形状: " + Arrays.toString(slice13.shape()) + ")");

        System.out.println("\n=== 切片表达式错误处理 ===");

        try {
            // 非法切片表达式：超过两个冒号
            matrix.slice("1:2:3:4", "1:2");
        } catch (IllegalArgumentException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }

        try {
            // 非法步长：步长为 0
            matrix.slice("1:3:0", "1:3");
        } catch (IllegalArgumentException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }

        try {
            // 无法解析的表达式
            matrix.slice("abc", "1:2");
        } catch (IllegalArgumentException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }

        // 注意：结束索引超出范围会被截断到矩阵大小，而不是抛异常
        IMatrix<Double> clamped = matrix.slice("1:10", "1:10");
        System.out.println("slice(\"1:10\", \"1:10\") 会截断到矩阵范围（不抛异常），形状: "
                + Arrays.toString(clamped.shape()));

        System.out.println("\n=== 实际应用示例 ===");

        // 获取中心部分（去除边界）
        IMatrix<Double> center = matrix.slice("1:-1", "1:-1");
        System.out.println("中心部分（去除边界）:");
        System.out.println(center);

        // 获取四个角落
        IMatrix<Double> topLeft = matrix.slice(":2", ":2");
        IMatrix<Double> topRight = matrix.slice(":2", "-2:");
        IMatrix<Double> bottomLeft = matrix.slice("-2:", ":2");
        IMatrix<Double> bottomRight = matrix.slice("-2:", "-2:");

        System.out.println("左上角:");
        System.out.println(topLeft);
        System.out.println("右上角:");
        System.out.println(topRight);
        System.out.println("左下角:");
        System.out.println(bottomLeft);
        System.out.println("右下角:");
        System.out.println(bottomRight);

        // 对角线：用 diag() —— slice("::1", "::1") 是整个矩阵，不是对角线
        IVector<Double> diagonal = matrix.diag();
        System.out.println("对角线（用 diag()）:");
        System.out.println(diagonal);

        // 奇数行和偶数列
        IMatrix<Double> oddRowsEvenCols = matrix.slice("1::2", "::2");
        System.out.println("奇数行和偶数列:");
        System.out.println(oddRowsEvenCols);

        // 最后几行几列
        IMatrix<Double> lastFew = matrix.slice("-3:", "-3:");
        System.out.println("最后三行三列:");
        System.out.println(lastFew);
    }
}
```

### 数据预处理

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

        // 中心化：每列减去列均值
        IMatrix<Double> centered = data.center();

        // 协方差矩阵
        IMatrix<Double> covMatrix = data.covariance();                  // 从原始数据计算
        IMatrix<Double> covFromCentered = data.covarianceFromCentered(); // 从中心化数据计算

        // 归一化
        IMatrix<Double> normalizedRows = data.normalizeRows();          // L2行归一化
        IMatrix<Double> normalizedCols = data.normalizeColumns();       // L2列归一化

        System.out.println("中心化后: " + centered);
        System.out.println("协方差矩阵: " + covMatrix);
        System.out.println("行归一化: " + normalizedRows);
    }
}
```

### 数学函数应用

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MathematicalFunctionsExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // 三角函数
        IMatrix<Double> sinResult = matrix.sin();          // 正弦
        IMatrix<Double> cosResult = matrix.cos();          // 余弦
        IMatrix<Double> tanResult = matrix.tan();          // 正切

        // 双曲函数
        IMatrix<Double> sinhResult = matrix.sinh();        // 双曲正弦
        IMatrix<Double> coshResult = matrix.cosh();        // 双曲余弦
        IMatrix<Double> tanhResult = matrix.tanh();        // 双曲正切

        // 指数与对数
        IMatrix<Double> expResult = matrix.exp();          // 指数
        IMatrix<Double> logResult = matrix.log();          // 自然对数

        // 绝对值与符号
        IMatrix<Double> absResult = matrix.abs();          // 绝对值
        IMatrix<Double> signResult = matrix.sign();        // 符号函数

        System.out.println("正弦: " + sinResult);
        System.out.println("指数: " + expResult);
        System.out.println("绝对值: " + absResult);
    }
}
```

### 矩阵操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MatrixOperationsExample {
    public static void main(String[] args) {
        IMatrix<Double> A = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        IMatrix<Double> B = Linalg.matrix(new double[][]{{5.0, 6.0}, {7.0, 8.0}});

        // 水平拼接
        IMatrix<Double> hstacked = A.hstack(B);  // 结果 [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]

        // 垂直拼接
        IMatrix<Double> vstacked = A.vstack(B);  // 结果 [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]

        // 分割矩阵
        IMatrix<Double>[] hsplit = hstacked.hsplit(new int[]{2});  // 在第2列处分割
        IMatrix<Double>[] vsplit = vstacked.vsplit(new int[]{2});  // 在第2行处分割

        // 矩阵重塑（元素总数必须匹配）
        IMatrix<Double> reshaped = A.reshape(4, 1);  // 重塑为4x1

        // 矩阵拷贝
        IMatrix<Double> copied = A.copy();            // 深拷贝

        // 矩阵范数
        double frobeniusNorm = A.frobeniusNorm();
        double frobeniusDistance = A.frobeniusDistance(B);

        System.out.println("水平拼接: " + hstacked);
        System.out.println("垂直拼接: " + vstacked);
        System.out.println("Frobenius范数: " + frobeniusNorm);
        System.out.println("hsplit[0] 行x列: " + hsplit[0].rows() + "x" + hsplit[0].cols());
        System.out.println("vsplit[0] 行x列: " + vsplit[0].rows() + "x" + vsplit[0].cols());
    }
}
```

### 文件操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class FileOperationsExample {
    public static void main(String[] args) {
        // 保存矩阵到文件（文本格式：首行 "rows cols"，随后是数据）
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        matrix.save("matrix.txt");

        // 从文件加载矩阵
        IMatrix<Double> loaded = Linalg.load("matrix.txt");

        System.out.println("原始矩阵: " + matrix);
        System.out.println("加载的矩阵: " + loaded);
    }
}
```

## 进阶示例

### 链式操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MethodChainingExample {
    public static void main(String[] args) {
        IMatrix<Double> result = Linalg.ones(3, 3)            // 创建3x3全1矩阵
            .sub(5.0)                                         // 每个元素减5
            .multiplyByScalar(2.0)                            // 每个元素乘2
            .transpose()                                      // 转置
            .pow(2.0);                                        // 每个元素平方

        System.out.println("链式操作结果: " + result);
    }
}
```

### 矩阵分解与重构

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple3;

public class MatrixDecompositionReconstructionExample {
    public static void main(String[] args) {
        // 构造精确秩为 10 的矩阵：A = G * H，G (100 x 10)，H (10 x 50)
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

        // SVD：A = U * diag(S) * V^T（第三项已经是 V^T）
        Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svdResult = originalMatrix.svd();
        IMatrix<Double> U = svdResult._1;
        IVector<Double> S = svdResult._2;
        IMatrix<Double> VT = svdResult._3;

        // 不同秩重构：只保留前 testRank 个奇异值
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

            System.out.println("秩 " + testRank + ": 重构误差 = " + error);
        }
    }
}
```

### 机器学习应用示例

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;

public class MachineLearningExample {
    public static void main(String[] args) {
        // 特征矩阵
        IMatrix<Double> X = Linalg.matrix(new double[][]{
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0},
            {7.0, 8.0, 9.0}
        });

        // 标签向量
        IVector<Double> y = Linalg.vector(new double[]{1.0, 2.0, 3.0});

        // 数据预处理
        IMatrix<Double> X_centered = X.center();                    // 中心化
        IMatrix<Double> X_normalized = X.normalizeColumns();        // 列归一化

        // 计算协方差矩阵
        IMatrix<Double> covMatrix = X_centered.covarianceFromCentered();

        // 特征分解
        Tuple2<IVector<Double>, IMatrix<Double>> eigenResult = covMatrix.eigen();
        IVector<Double> eigenValues = eigenResult._1;
        IMatrix<Double> eigenVectors = eigenResult._2;

        // PCA 投影（全基投影——截断列才是降维）
        IMatrix<Double> X_pca = X_centered.mmul(eigenVectors);

        System.out.println("特征值: " + eigenValues);
        System.out.println("PCA结果: " + X_pca);
    }
}
```

### 图像处理示例

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class ImageProcessingExample {
    public static void main(String[] args) {
        // 模拟图像矩阵
        int height = 100;
        int width = 100;
        double[][] imageData = new double[height][width];

        // 生成测试图像数据
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                imageData[i][j] = Math.sin(i * 0.1) * Math.cos(j * 0.1);
            }
        }

        IMatrix<Double> image = Linalg.matrix(imageData);

        // 图像变换
        IMatrix<Double> image_transposed = image.transpose();        // 转置
        IMatrix<Double> image_scaled = image.multiplyByScalar(2.0);  // 缩放
        IMatrix<Double> image_shifted = image.sub(-0.5);             // 亮度调整（标量走 sub；add 只接受矩阵）

        // 图像统计（标量用 *Value()；mean() 返回 1×1 矩阵）
        double mean = image.meanValue();
        double std = image.std();
        double max = image.max();
        double min = image.min();

        System.out.println("图像均值: " + mean);
        System.out.println("图像标准差: " + std);
        System.out.println("图像最大值: " + max);
        System.out.println("图像最小值: " + min);
    }
}
```

## 性能优化示例

### 内存优化

```java
import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class MemoryOptimizationExample {
    public static void main(String[] args) {
        IDoubleMatrix matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        // 流式 API 是不可变的：每一步都返回新矩阵。
        // 链式调用提升可读性，但**不会**减少分配。
        IMatrix<Double> result = matrix.add(Linalg.ones(2, 2))
                                       .multiplyByScalar(2.0)
                                       .transpose()
                                       .pow(2.0);

        // 热循环：就地修改，避免每次更新都分配新矩阵。
        IDoubleMatrix work = matrix.copy();
        work.set(0, 0, work.get(0, 0) + 1.0);   // set() ≡ put()；元素级修改
        work.transposeInPlace();                // 就地转置

        // 紧凑数值循环：getData() 暴露行主序后备 double[][]
        // （toDoubleArray() 是防御性拷贝）。批量逐元素/GEMM 请走加速原语。
        double[][] raw = work.getData();

        System.out.println("结果: " + result);
        System.out.println("raw[0][0]: " + raw[0][0]);
    }
}
```

### 批量操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

import java.util.ArrayList;
import java.util.List;

public class BatchOperationsExample {
    public static void main(String[] args) {
        // 批量矩阵操作
        int batchSize = 1000;
        List<IMatrix<Double>> matrices = new ArrayList<>(batchSize);

        // 创建批量矩阵
        for (int i = 0; i < batchSize; i++) {
            matrices.add(Linalg.rand(10, 10));
        }

        // 批量处理
        List<IMatrix<Double>> results = new ArrayList<>(batchSize);
        for (IMatrix<Double> m : matrices) {
            results.add(m.transpose().multiplyByScalar(2.0));
        }

        // 计算批量统计（sumValue() 返回 double 标量）
        double totalSum = 0;
        for (IMatrix<Double> result : results) {
            totalSum += result.sumValue();
        }

        System.out.println("批量处理完成，总求和: " + totalSum);
    }
}
```

## 错误处理与调试示例

### 异常处理

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class ExceptionHandlingExample {
    public static void main(String[] args) {
        // 奇异矩阵：求逆可能失败
        IMatrix<Double> singular = Linalg.matrix(new double[][]{{1.0, 1.0}, {1.0, 1.0}});
        try {
            IMatrix<Double> inverse = singular.inv();
            System.out.println("逆矩阵: " + inverse);
        } catch (RuntimeException e) {
            System.out.println("矩阵不可逆: " + e.getMessage());
            // 改用伪逆
            IMatrix<Double> pseudoInverse = singular.pinv();
            System.out.println("伪逆: " + pseudoInverse);
        }

        // 元素级 sqrt 遵循 IEEE 语义：负数得 NaN，不抛异常
        IMatrix<Double> mixed = Linalg.matrix(new double[][]{{-1.0, 2.0}, {3.0, -4.0}});
        IMatrix<Double> sqrt = mixed.sqrt();
        System.out.println("混合符号矩阵开方（负数为 NaN）: " + sqrt);

        // 需要实数平方根时先取绝对值
        IMatrix<Double> abs = mixed.abs();
        IMatrix<Double> safeSqrt = abs.sqrt();
        System.out.println("绝对值开方: " + safeSqrt);
    }
}
```

### 数值稳定性检查

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;

public class NumericalStabilityExample {
    public static void main(String[] args) {
        IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1e-6, 1.0}, {1.0, 1e6}});

        // 检查条件数
        double cond = matrix.cond();
        System.out.println("矩阵条件数: " + cond);

        if (cond > 1e10) {
            System.out.println("警告：矩阵条件数过大，可能数值不稳定");
        }

        // 检查行列式
        double det = matrix.det();
        System.out.println("矩阵行列式: " + det);

        if (Math.abs(det) < 1e-10) {
            System.out.println("警告：矩阵接近奇异");
        }
    }
}
```

## 总结

本文档展示了矩阵运算的全面使用方法，从基础操作到高级应用。建议在实际使用中：

1. 优先使用矩阵运算而不是元素级循环
2. 合理使用矩阵分解来压缩或稳定问题
3. 注意内存使用，避免创建过多临时矩阵
4. 根据具体问题选择合适的矩阵运算方法
5. 使用 `Linalg` 工厂类创建矩阵实例
6. 注意泛型类型声明，确保类型安全
7. 处理异常情况并关注数值稳定性
8. 用链式操作提高代码可读性

---

**矩阵运算示例** — 从基础到高级，掌握矩阵操作的精髓。

## 示例

这些代码片段是主题指南 [`../Matrix-Operations.md`](../Matrix-Operations.md) 的示例配套。本文档中每个类都是可复制运行的完整程序。

## 相关文档

- [`../Matrix-Operations.md`](../Matrix-Operations.md) — 矩阵 API 指南（`IMatrix`、`Linalg`）
- [Vector-Examples.md](Vector-Examples.md) — 向量示例（花式索引、`polyfit`、`where`）
- [Vector-Operations.md](../Vector-Operations.md) — 向量 API 指南
- [Math-Utilities.md](../Math-Utilities.md) — 标量数学工具
