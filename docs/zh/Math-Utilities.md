# 数学工具类

[English](../en/Math-Utilities.md) | **简体中文**

`RereMathUtil` 静态工具类——类型转换、随机采样与特殊函数等底层数学工具，支撑 `Linalg` 与 `Stats` 门面。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
- [主要功能](#主要功能)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [应用场景](#应用场景)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`RereMathUtil` 是一个静态工具类，提供各类数学辅助方法：基本类型/包装类数组转换、随机数生成、组合数学，以及特殊函数（伽马、贝塔、误差函数、逆正态分布）。这些工具为向量与矩阵操作提供底层支撑，并保证全库数据类型的一致性。

底层标量与数组运算用 `RereMathUtil`；需要概率分布、假设检验或参数估计时用 `Stats`；需要向量与矩阵时用 `Linalg`。

## 快速上手

```java
import com.yishape.lab.math.RereMathUtil;

public class MathUtilQuickStart {
    public static void main(String[] args) {
        // 类型转换
        double[] darr = RereMathUtil.floatToDouble(new float[]{1.0f, 2.0f});
        float[] farr = RereMathUtil.intToFloat(new int[]{1, 2, 3});

        // 随机数
        float[] randoms = RereMathUtil.generateRandomFloats(4);   // 4 个 [0,1) 均匀随机数
        double sample = RereMathUtil.normalSample(0.0, 1.0);      // 标准正态抽样

        // 特殊函数
        double gamma5 = RereMathUtil.gamma(5.0);                  // 约 24（4!）
        double sigmoid0 = RereMathUtil.sigmoid(0.0);              // 0.5
        boolean close = RereMathUtil.isClose(1.0, 1.00000001);    // 结果为 true

        System.out.println("darr[0]=" + darr[0] + ", farr[0]=" + farr[0]);
        System.out.println("randoms.length=" + randoms.length + ", sample=" + sample);
        System.out.println("gamma5=" + gamma5 + ", sigmoid0=" + sigmoid0 + ", close=" + close);
    }
}
```

## 核心类

### RereMathUtil 类

`RereMathUtil` 位于 `com.yishape.lab.math` 包，是包含全部数学工具方法的静态工具类。直接以类名调用即可，无需创建实例。

## 主要功能

### 类型转换

#### 基本类型转换

```java
// float 与 double 互转
double[] doubleArray = RereMathUtil.floatToDouble(new float[]{1.0f, 2.0f, 3.0f});
float[] floatArray = RereMathUtil.doubleToFloat(new double[]{1.0, 2.0, 3.0});

// int 转 float
float[] floatFromInt = RereMathUtil.intToFloat(new int[]{1, 2, 3, 4});

// float 转 int（向零截断小数部分）
int[] intFromFloat = RereMathUtil.floatToInt(new float[]{1.5f, 2.7f, 3.2f, 4.9f});  // [1, 2, 3, 4]

// int 与 double 互转
double[] doubleFromInt = RereMathUtil.intToDouble(new int[]{1, 2, 3, 4});
int[] intFromDouble = RereMathUtil.doubleToInt(new double[]{1.5, 2.7, 3.2, 4.9});   // [1, 2, 3, 4]
```

#### 包装类转换

```java
// 包装类转基本类型
float[] primitiveFloat = RereMathUtil.toPrimitive(new Float[]{1.0f, 2.0f, 3.0f});
double[] primitiveDouble = RereMathUtil.toPrimitive(new Double[]{1.0, 2.0, 3.0});
int[] primitiveInt = RereMathUtil.toPrimitive(new Integer[]{1, 2, 3, 4});

// 二维包装类转基本类型
float[][] primitiveFloat2D = RereMathUtil.toPrimitive(new Float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}});
double[][] primitiveDouble2D = RereMathUtil.toPrimitive(new Double[][]{{1.0, 2.0}, {3.0, 4.0}});

// 基本类型转包装类
Float[] wrapperFloat = RereMathUtil.toClassArray(new float[]{1.0f, 2.0f, 3.0f});
Double[] wrapperDouble = RereMathUtil.toClassArray(new double[]{1.0, 2.0, 3.0});
Integer[] wrapperInt = RereMathUtil.toClassArray(new int[]{1, 2, 3, 4});
```

### 随机数生成

#### 均匀随机数组

```java
// 随机 float 数组（[0, 1) 均匀分布）
float[] randomFloats = RereMathUtil.generateRandomFloats(10);

// 带种子的随机 float 数组——相同种子可复现
float[] randomFloatsSeeded = RereMathUtil.generateRandomFloats(42L, 10);

// 随机 int 数组，取值范围为左闭右开区间 [start, end)
int[] randomInts = RereMathUtil.generateRandomInts(1, 101, 10);       // 10 个 [1, 101) 内的整数

// 带种子的随机 int 数组
int[] randomIntsSeeded = RereMathUtil.generateRandomInts(42L, 1, 101, 10);
```

#### 正态分布采样

```java
// 标准正态抽样
double normalSample = RereMathUtil.normalSample(0.0, 1.0);

// 均值 5、标准差 2 的正态抽样
double normalSampleCustom = RereMathUtil.normalSample(5.0, 2.0);
```

需要正态样本向量时，优先用 `Linalg.randn(n)` / `Linalg.randn(n, mean, std)`；需要可复用的分布对象时，用 `Stats.norm()`。

### 组合数学

```java
// 组合数 C(n, k)
long combination = RereMathUtil.combination(10, 3);        // 120

// 组合数的自然对数——大 n 时避免溢出
double logCombination = RereMathUtil.logCombination(100, 50);

// 阶乘
long factorial = RereMathUtil.factorial(10);               // 3628800

// 阶乘的自然对数
double logFactorial = RereMathUtil.logFactorial(100);

// 第二类 Stirling 数 S(n, k)
double stirling = RereMathUtil.stirlingNumber2(5, 3);      // 25.0
```

`logCombination` 与 `logFactorial` 返回自然对数。`n > 20` 时使用 Stirling 近似，大 n 结果应视为近似值。

### 概率与特殊函数

#### 伽马函数和贝塔函数

```java
// 伽马函数
double gamma = RereMathUtil.gamma(5.0);                    // 约 24（4!）

// 贝塔函数
double beta = RereMathUtil.beta(2.0, 3.0);                 // B(2,3) = 1/12

// 不完全伽马 / 贝塔函数
double incompleteGamma = RereMathUtil.incompleteGamma(2.0, 1.0);
double incompleteBeta = RereMathUtil.incompleteBeta(2.0, 3.0, 0.5);

// 正则化不完全伽马 / 贝塔函数
double regIncompleteBeta = RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 0.5);
double regIncompleteGamma = RereMathUtil.regularizedIncompleteGamma(2, 1.0);
```

#### 误差函数和逆正态分布

```java
// 误差函数
double erf = RereMathUtil.erf(1.0);

// 逆正态累积分布函数（probit）
double invNormalCDF = RereMathUtil.inverseNormalCDF(0.95);  // 约 1.64485
```

#### Sigmoid

```java
double sigmoid0 = RereMathUtil.sigmoid(0.0);                // 0.5
```

### 近似比较与安全转换

```java
// 浮点近似相等（默认 rtol=1e-5, atol=1e-8）
boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);                    // 结果为 true

// 自定义容差：相对 1e-3，绝对 0
boolean closeCustom = RereMathUtil.isClose(1.0, 1.0001, 1e-3, 0.0);     // 结果为 true

// 数组逐元素近似相等
boolean allClose = RereMathUtil.allClose(new double[]{1.0, 2.0}, new double[]{1.0, 2.0});

// 空安全的 Number -> double
double safe = RereMathUtil.safeDoubleValue(null, 0.0);     // 0.0
```

## 性能特性

### 内存优化

- 高效的数组操作，尽量减少内存分配
- 类型转换避免不必要的装箱与拆箱
- 精简的随机数生成路径

### 算法优化

- 特殊函数实现高效
- 组合数学借助对数公式与对称性
- 标量辅助方法开销低，适合热点循环

### 类型安全

- 数组转换强类型
- 随机数生成器做参数校验与边界检查
- 空输入与非法范围有明确的失败行为

## 注意事项

1. **精度**：`float` 精度有限，需要更大范围或更高精度时转为 `double`。
2. **内存**：大数组转换会分配新数组，注意峰值内存。
3. **随机性**：未指定种子时使用库内默认随机源；需要可复现时请传入种子。
4. **取值范围**：`generateRandomInts(start, end, num)` 使用左闭右开区间 `[start, end)`。
5. **溢出**：`n` 较大时优先用 `logCombination` / `logFactorial`，不要直接用 `combination` / `factorial`。

## 扩展性

`RereMathUtil` 便于在既有分组旁继续扩展：

- 更多特殊函数
- 统计函数扩展
- 数值优化基础件

## 应用场景

### 数据预处理

- 数值类型转换
- 数据标准化
- 随机数据生成

### 科学计算

- 特殊函数求值
- 概率与组合数学
- 数值实验

### 机器学习

- 特征工程辅助
- 数据增强采样
- 模型验证工具

## 常见问题

### Q1: `RereMathUtil` 和 `Stats` 有什么区别？

| 类 | 职责 | 示例 |
|----|------|------|
| `RereMathUtil` | 低级数学函数（库级基础件） | `gamma()`, `sigmoid()`, `isClose()` |
| `Stats` | 概率分布与统计推断 | `Stats.norm()`, `Stats.tester` |

简单记忆：**有「分布」「检验」「估计」需求的用 `Stats`，其余底层数学用 `RereMathUtil`**。

### Q2: `isClose(a, b)` 和 `a == b` 有什么区别？

```java
// == 比较精确相等，对计算得到的浮点数几乎永不成立
boolean eq = (0.1 + 0.2 == 0.3);                                  // 结果为 false（浮点误差）

// isClose 允许相对/绝对容差（默认 rtol=1e-5, atol=1e-8）
boolean close = RereMathUtil.isClose(0.1 + 0.2, 0.3);             // 结果为 true
boolean close2 = RereMathUtil.isClose(1.0, 1.0001, 1e-3, 0.0);   // 自定义容差下为 true
```

### Q3: 何时用 `Linalg.randn`、`Stats.norm().sample()` 或 `RereMathUtil`？

| 需求 | 方法 | 说明 |
|------|------|------|
| n 个标准正态随机数向量 | `Linalg.randn(n)` | 返回 `IDoubleVector` |
| n 个指定均值/标准差的正态向量 | `Linalg.randn(n, mean, std)` | 返回 `IDoubleVector` |
| 通过分布对象单次抽样 | `Stats.norm().sample()` | 可复用分布对象 |
| 标量形式的正态抽样 | `RereMathUtil.normalSample(mean, std)` | 每次返回一个 `double` |
| 可复现的均匀 `float[]` | `RereMathUtil.generateRandomFloats(seed, n)` | 带种子，[0, 1) 均匀分布 |

### Q4: `normalSample` 和 `sigmoid` 属于同一类工具吗？

不属于。`normalSample` 是**统计学采样**（从正态分布抽样），`sigmoid` 是**确定性数学函数**：

- `RereMathUtil.normalSample` — 正态随机抽样
- `RereMathUtil.sigmoid` — 激活函数 `1/(1+e^(-x))`

## 示例

按主题组织的可运行示例见
[`examples/Math-Utilities-Examples.md`](examples/Math-Utilities-Examples.md)——类型转换、随机采样、特殊函数、组合数学、向量统计，以及一条数据预处理流水线。

## 相关文档

- [`examples/Math-Utilities-Examples.md`](examples/Math-Utilities-Examples.md) — `RereMathUtil` 可运行示例
- [Vector-Operations.md](Vector-Operations.md) — 向量 API（`IVector`、`Linalg`）
- [Matrix-Operations.md](Matrix-Operations.md) — 矩阵 API（`IMatrix`、`Linalg`）
- [Statistics-Operations.md](Statistics-Operations.md) — 建立在这些工具之上的分布与检验
