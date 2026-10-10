# 复数运算

[English](../en/Complex-Operations.md) | **简体中文**

通过 `Linalg` 门面进行复数向量与矩阵运算，底层基于 `Complex` 标量类型与
`IComplexMatrix` / `IComplexMatrix.IComplexVector` 接口。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
- [主要功能](#主要功能)
- [复数自动微分](#复数自动微分)
- [NumPy 对照](#numpy-对照)
- [注意事项](#注意事项)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`IComplexMatrix` 与 `IComplexMatrix.IComplexVector` 覆盖复数矩阵与向量代数：
由实部/虚部或极坐标创建、四则运算、共轭 / Hermite 转置、矩阵乘法、Frobenius
范数、求逆及相关性质。适用于信号处理、傅里叶分析等需要复数运算的领域。

用 `Linalg` 工厂方法创建实例（`Linalg.complexMatrix`、`Linalg.complexVector` 等）。
标量复数运算用 `Complex`；需要 Wirtinger 微积分梯度时用 `AD.complex(...)`。

## 快速上手

```java
import com.yishape.lab.math.core.Complex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

public class ComplexQuickStart {
    public static void main(String[] args) {
        // 标量复数
        Complex c1 = new Complex(3.0, 4.0);            // 3 + 4i
        Complex c2 = Complex.of(1.0, 2.0);             // 1 + 2i
        Complex c3 = Complex.fromPolar(5.0, Math.PI / 4);  // 模 5，辐角 π/4

        // 由实部与虚部创建复数矩阵
        double[][] real = {{1.0, 2.0}, {3.0, 4.0}};
        double[][] imag = {{0.0, 1.0}, {-1.0, 0.0}};
        IComplexMatrix matrix = Linalg.complexMatrix(real, imag);

        // 复数向量
        IComplexVector vec = Linalg.complexVector(new double[]{1.0, 2.0},
                                                  new double[]{0.0, -1.0});

        // 矩阵基本代数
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

## 核心类

### Complex 类

`com.yishape.lab.math.core.Complex` 是标量复数类型。`real` 与 `imag` 以 public
final 字段存储，并提供四则运算、极坐标转换与初等函数。

```java
import com.yishape.lab.math.core.Complex;

// 创建复数
Complex c1 = new Complex(3.0, 4.0);  // 3 + 4i
Complex c2 = Complex.of(1.0, 2.0);   // 1 + 2i

// 从极坐标创建（模，弧度辐角）
Complex c3 = Complex.fromPolar(5.0, Math.PI / 4);  // 模 5，辐角 π/4

// 标量四则运算
Complex sum = c1.add(c2);
Complex product = c1.multiply(c2);
Complex conj = c1.conjugate();
double mag = c1.magnitude();
double phase = c1.phase();
```

### IComplexMatrix 接口

`com.yishape.lab.math.linalg.complex.IComplexMatrix` 是复数矩阵接口。可通过
`Linalg` 由实部/虚部矩阵或极坐标形式创建。

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;

// 由实部和虚部创建
double[][] real = {{1.0, 2.0}, {3.0, 4.0}};
double[][] imag = {{0.0, 1.0}, {-1.0, 0.0}};
IComplexMatrix matrix = Linalg.complexMatrix(real, imag);

// 从极坐标创建（幅度，相位）
double[][] mag = {{5.0, 0.0}, {0.0, 5.0}};
double[][] phase = {{0.0, Math.PI / 2}, {-Math.PI / 2, 0.0}};
IComplexMatrix matrixPolar = Linalg.complexMatrixFromPolar(mag, phase);
```

### IComplexVector 接口

`IComplexVector` 嵌套在 `IComplexMatrix` 中
（`com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector`），
是 `Linalg.complexVector` 返回的复数向量类型。

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

// 由实部和虚部创建复数向量
double[] real = {1.0, 2.0, 3.0};
double[] imag = {0.0, 1.0, -1.0};
IComplexVector vec = Linalg.complexVector(real, imag);

// 元素访问与范数
Complex first = vec.get(0);
Complex total = vec.sum();
double mag = vec.magnitude();
```

## 主要功能

### 基本运算

```java
// 加法和减法
IComplexMatrix sum = matrix1.add(matrix2);
IComplexMatrix diff = matrix1.sub(matrix2);

// 标量乘法（实数或复数标量）
IComplexMatrix scaled = matrix1.scale(2.0);
IComplexMatrix scaledComplex = matrix1.scale(new Complex(0.0, 1.0));

// 共轭
IComplexMatrix conj = matrix1.conjugate();

// 转置和共轭转置（Hermite 转置）
IComplexMatrix transposed = matrix1.transpose();
IComplexMatrix hermitian = matrix1.conjugateTranspose();
```

### 矩阵乘法

```java
// 复数矩阵乘法
IComplexMatrix result = matrix1.mmul(matrix2);

// 复数矩阵乘复数向量
IComplexMatrix.IComplexVector vecResult = matrix1.mmul(vector);
```

### 逐元素运算

```java
// Hadamard 积（逐元素乘法）
IComplexMatrix hadamard = matrix1.hadamard(matrix2);
```

### 矩阵属性

```java
// 迹
Complex trace = matrix.trace();

// 行列式
Complex det = matrix.det();

// Frobenius 范数
double norm = matrix.frobeniusNorm();

// 判断是否为 Hermite 矩阵
boolean isHerm = matrix.isHermitian();

// 实部与虚部（返回实数矩阵）
IMatrix<Double> re = matrix.real();
IMatrix<Double> im = matrix.imag();
```

### 求逆

```java
// 矩阵求逆
IComplexMatrix inv = matrix.inv();
```

## 复数自动微分

`IDiffComplex`（由 `AD.complex(...)` 创建）支持基于 Wirtinger 导数的复向量
反向模式自动微分：

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffComplex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

IComplexVector complexVec = Linalg.complexVector(
        new double[]{1.0, 2.0}, new double[]{0.5, -0.3});

IDiffComplex z = AD.complex(complexVec);
IDiffComplex loss = z.exp().sum();  // 复数运算自动构建计算图
loss.backward();                    // Wirtinger 导数反向传播
IComplexVector grad = z.getGradient();
```

## NumPy 对照

| 功能 | YiShape | NumPy |
|------|---------|-------|
| 创建复数矩阵 | `Linalg.complexMatrix(real, imag)` | `np.array(real) + 1j * np.array(imag)` |
| 复数矩阵乘法 | `A.mmul(B)` | `A @ B` |
| 共轭转置 | `A.conjugateTranspose()` | `A.conj().T` |
| 矩阵求逆 | `A.inv()` | `np.linalg.inv(A)` |
| 行列式 | `A.det()` | `np.linalg.det(A)` |
| Frobenius 范数 | `A.frobeniusNorm()` | `np.linalg.norm(A, 'fro')` |

## 注意事项

1. **精度**：复数运算会累积舍入误差。大型矩阵上要注意数值稳定性（优先用
   `inv()` / 分解，避免手写正规方程）。
2. **内存**：复数矩阵同时保存实部与虚部，内存占用约为同形状实数矩阵的 2 倍。
3. **性能**：复数乘法比实数乘法更贵（单元素通常慢数倍）；优先用 `mmul` /
   `hadamard`，避免逐元素 Java 循环。

## 示例

### 傅里叶风格功率谱

复数矩阵常用来表示打包的 FFT 频点。与共轭逐元素相乘即可得到功率谱。

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;

public class ComplexPowerSpectrum {
    public static void main(String[] args) {
        // 模拟 FFT 结果的复数矩阵（每行一段频谱）
        double[][] real = {{1.0, 0.0}, {0.5, 0.5}};
        double[][] imag = {{0.0, 0.0}, {0.5, -0.5}};
        IComplexMatrix fftResult = Linalg.complexMatrix(real, imag);

        // 功率谱：Z .* conj(Z) = |Z|^2（复数项，虚部为 0）
        IComplexMatrix conj = fftResult.conjugate();
        IComplexMatrix power = fftResult.hadamard(conj);

        System.out.println("FFT Result: " + fftResult);
        System.out.println("Power Spectrum: " + power);
    }
}
```

### Hermite 判定与向量代数

```java
import com.yishape.lab.math.core.Complex;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.complex.IComplexMatrix;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;

public class ComplexHermitianExample {
    public static void main(String[] args) {
        // A = [[2, i], [-i, 2]] 是 Hermite 矩阵
        IComplexMatrix a = Linalg.complexMatrix(
                new double[][]{{2.0, 0.0}, {0.0, 2.0}},
                new double[][]{{0.0, 1.0}, {-1.0, 0.0}});
        System.out.println("Hermitian? " + a.isHermitian());  // 结果为 true
        System.out.println("det = " + a.det());               // 3 + 0i

        // u = (1, i)，v = (i, 1)；innerProduct 为 sum u_k * conj(v_k)
        IComplexVector u = Linalg.complexVector(
                new double[]{1.0, 0.0}, new double[]{0.0, 1.0});
        IComplexVector v = Linalg.complexVector(
                new double[]{0.0, 1.0}, new double[]{1.0, 0.0});
        Complex ip = u.innerProduct(v);   // 0 + 0i（u 与 v 正交）
        System.out.println("u . v = " + ip);
        System.out.println("|u| = " + u.magnitude());  // √2
    }
}
```

## 相关文档

- [Vector-Operations.md](Vector-Operations.md) — 实数向量 API（`IVector`、`Linalg`）
- [Matrix-Operations.md](Matrix-Operations.md) — 实数矩阵 API（`IMatrix`、`Linalg`）
- [Signal-Processing.md](Signal-Processing.md) — 产生复数数据的 FFT 与频谱工具
- [Autodiff-Reference.md](Autodiff-Reference.md) — `AD.complex` 与 Wirtinger 梯度
- [Sparse-Operations.md](Sparse-Operations.md) — 稀疏矩阵，另一种核心高级类型
