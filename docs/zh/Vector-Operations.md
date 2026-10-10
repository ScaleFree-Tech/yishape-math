# 向量操作

[English](../en/Vector-Operations.md) | **简体中文**

通过 `Linalg` 门面与 `IVector<T>` 接口创建和操作稠密向量——YiShape Math 核心类型中的向量部分。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心接口](#核心接口)
- [主要功能](#主要功能)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [与 NumPy 功能对照](#与numpy功能对照表)
- [与 NumPy 的兼容性](#与numpy的兼容性)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`IVector<T>` 接口提供了完整的泛型向量数学运算功能，支持 `Float` 和 `Double` 类型，包括基本数学运算、统计运算、切片索引、通用函数等。该接口设计简洁，功能强大，支持链式操作。推荐使用 `Linalg` 工厂类来创建向量实例。

与矩阵共用的广播、`.npy` 等入口速查见 [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) 文首。

## 快速上手

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorQuickStart {
    public static void main(String[] args) {
        // 创建向量（推荐用 Linalg）
        IVector<Double> v = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        IVector<Double> ones = Linalg.ones(5);          // [1,1,1,1,1]
        IVector<Double> range = Linalg.range(1, 6);     // [1,2,3,4,5]

        // 链式操作
        Double mean = v.multiplyByScalar(2.0).addScalar(1.0).meanValue();
        System.out.println("均值: " + mean);  // 7.0  — (1..5)*2+1 = [3,5,7,9,11]

        // 向量运算
        IVector<Double> a = Linalg.vector(new double[]{1.0, 2.0, 3.0});
        IVector<Double> b = Linalg.vector(new double[]{0.1, 0.2, 0.3});
        IVector<Double> sum = a.add(b);           // [1.1, 2.2, 3.3]
        Double dot = a.innerProductValue(b);           // 1.4
        IVector<Double> norm = a.normalize();     // 返回新向量，不修改原向量
        System.out.println("sum=" + sum + ", dot=" + dot + ", norm=" + norm);
    }
}
```

## 核心接口

### IVector 接口

`IVector<T>` 是向量操作的核心泛型接口，定义了所有向量运算的抽象方法，支持 `Float` 和 `Double` 类型。

### Linalg 工厂类

`Linalg` 类提供了统一的向量和矩阵创建入口，推荐使用此类来创建向量实例。该类采用委托模式，将创建请求委托给相应的接口实现。

**架构设计：**
- **委托链**：`Linalg` → `IVector` → `IFloatVector` / `IDoubleVector`
- **类型推断**：根据输入数据类型自动选择合适的实现
- **API 统一**：提供一致的命名和使用模式

```java
// 推荐使用 Linalg 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v2 = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f, 4.0f});
```

## 主要功能

### 向量创建

#### 静态工厂方法

```java
// 推荐使用 Linalg 工厂类

// 从数组创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v2 = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// 从包装类数组创建
IVector<Double> v3 = Linalg.vector(new Double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v4 = Linalg.vector(new Float[]{1.0f, 2.0f, 3.0f, 4.0f});

// 从基本类型数组创建
IVector<Double> v5 = Linalg.vector(new int[]{1, 2, 3, 4});        // 自动转换为Double
IVector<Double> v6 = Linalg.vector(new Integer[]{1, 2, 3, 4});    // 自动转换为Double

// 从单个值创建向量
IVector<Double> v7 = Linalg.vector(5.0);                          // [5.0]
IVector<Double> v8 = Linalg.vector(new double[]{1.0, 2.0});        // [1.0, 2.0]
IVector<Float> v9 = Linalg.vector(3.0f);                          // 值 [3.0f]
IVector<Float> v10 = Linalg.vector(new float[]{1.0f, 2.0f});      // 值 [1.0f, 2.0f]

// 创建范围向量
IVector<Double> v11 = Linalg.range(10);                           // [0.0, 1.0, 2.0, ..., 9.0]
IVector<Double> v12 = Linalg.range(1, 11);                        // [1.0, 2.0, 3.0, ..., 10.0]
IVector<Double> v13 = Linalg.range(0, 20, 2);                     // [0.0, 2.0, 4.0, ..., 18.0]
IVector<Float> v14 = Linalg.range(5, Float.class);                // 值 [0.0f, 1.0f, 2.0f, 3.0f, 4.0f]

// 创建特殊向量
IVector<Double> v15 = Linalg.ones(5);                             // [1.0, 1.0, 1.0, 1.0, 1.0]
IVector<Float> v16 = Linalg.zeros(5, Float.class);                // 值 [0.0f, 0.0f, 0.0f, 0.0f, 0.0f]
IVector<Double> v17 = Linalg.rand(5);                             // 随机向量
IVector<Float> v18 = Linalg.rand(5, Float.class);                 // Float类型随机向量

// 正态分布随机向量
IVector<Double> v19 = Linalg.randn(5);                            // 标准正态分布
IVector<Double> v20 = Linalg.randn(5, 0.0, 1.0);                  // 指定均值和标准差
IVector<Float> v21 = Linalg.randn(5, 0.0f, 1.0f, Float.class);    // Float类型正态分布

// 创建线性空间向量
IVector<Double> v22 = Linalg.linspace(0.0, 1.0, 5);               // [0.0, 0.25, 0.5, 0.75, 1.0]
IVector<Float> v23 = Linalg.linspace(0.0f, 1.0f, 5, Float.class); // Float类型线性空间
IVector<Double> v24 = Linalg.logspace(0.0, 2.0, 4);               // [1.0, 10.0, 100.0, 1000.0]
IVector<Float> v25 = Linalg.logspace(0.0f, 2.0f, 4, Float.class); // Float类型对数空间

// 直接使用 IVector 接口（不推荐）
IVector<Double> v26 = IVector.of(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Float> v27 = IVector.of(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// 使用 IDoubleVector 和 IFloatVector 接口
IDoubleVector v28 = IDoubleVector.of(new double[]{1.0, 2.0, 3.0, 4.0});
IFloatVector v29 = IFloatVector.of(new float[]{1.0f, 2.0f, 3.0f, 4.0f});

// IDoubleVector 专用工厂方法
IDoubleVector v30 = IDoubleVector.range(10);                      // [0.0, 1.0, 2.0, ..., 9.0]
IDoubleVector v31 = IDoubleVector.ones(5);                        // [1.0, 1.0, 1.0, 1.0, 1.0]
IDoubleVector v32 = IDoubleVector.zeros(5);                       // [0.0, 0.0, 0.0, 0.0, 0.0]
IDoubleVector v33 = IDoubleVector.rand(5);                        // 随机向量
IDoubleVector v34 = IDoubleVector.randn(5);                       // 正态分布随机向量
IDoubleVector v35 = IDoubleVector.linspace(0.0, 1.0, 5);         // 线性空间向量
IDoubleVector v36 = IDoubleVector.logspace(0.0, 2.0, 4);         // 对数空间向量

// IFloatVector 专用工厂方法
IFloatVector v37 = IFloatVector.range(10);                        // 值 [0.0f, 1.0f, 2.0f, ..., 9.0f]
IFloatVector v38 = IFloatVector.ones(5);                          // 值 [1.0f, 1.0f, 1.0f, 1.0f, 1.0f]
IFloatVector v39 = IFloatVector.zeros(5);                         // 值 [0.0f, 0.0f, 0.0f, 0.0f, 0.0f]
IFloatVector v40 = IFloatVector.rand(5);                          // 随机向量
IFloatVector v41 = IFloatVector.randn(5);                         // 正态分布随机向量
IFloatVector v42 = IFloatVector.linspace(0.0f, 1.0f, 5);         // 线性空间向量
IFloatVector v43 = IFloatVector.logspace(0.0f, 2.0f, 4);         // 对数空间向量
```

### 基本数学运算

#### 向量间运算

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});

// 加法
IVector<Double> sum = v1.add(v2);

// 减法
IVector<Double> diff = v1.sub(v2);

// 元素级乘法
IVector<Double> product = v1.multiply(v2);

// 内积
Double dotProduct = v1.innerProductValue(v2);
Double dotProduct2 = v1.dotValue(v2);  // innerProductValue 的简写

// 向量与矩阵乘法（行向量 × 矩阵，对齐 NumPy v @ M、np.dot(v, M)；向量长度须等于矩阵行数）
IMatrix<Double> matrix = Linalg.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}, {7.0, 8.0}});
IVector<Double> result = v1.mmul(matrix);
IVector<Double> same = v1.dot(matrix);       // 与 mmul(matrix) 等价

// 向量外积
IMatrix<Double> outerProduct = v1.outer(v2);
```

#### 标量运算

```java
// 标量加法
IVector<Double> result1 = v1.addScalar(5.0);

// 标量减法
IVector<Double> result2 = v1.subScalar(2.0);

// 标量乘法
IVector<Double> result3 = v1.multiplyByScalar(3.0);

// 标量除法
IVector<Double> result4 = v1.divideByScalar(2.0);
```

### 统计运算

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});

// 基本统计
Double sum = v1.sumValue();           // 求和
Double mean = v1.meanValue();         // 均值
Double variance = v1.varValue();      // 方差
Double std = v1.stdValue();           // 标准差
Double prod = v1.prodValue();         // 元素乘积

// 最值
Double min = v1.minValue();           // 最小值
Double max = v1.maxValue();           // 最大值
int minIndex = v1.argMin();      // 最小值索引
int maxIndex = v1.argMax();      // 最大值索引

// 范数
Double norm1 = v1.norm1Value();       // L1范数
Double norm2 = v1.norm2Value();       // L2范数
Double normInf = v1.normInf();   // 无穷范数
Double normP = v1.norm(3.0);     // Lp范数

// 其他统计量
Double ptp = v1.ptpValue();           // 峰峰值
Double median = v1.median();     // 中位数
Double mode = v1.mode();         // 众数
Double percentile = v1.percentile(75.0); // 75%分位数
Double skewness = v1.skewness(); // 偏度
Double kurtosis = v1.kurtosis(); // 峰度

// 分位数
Double q1 = v1.q1();             // 第一四分位数
Double q3 = v1.q3();             // 第三四分位数
```

### 通用函数

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// 数学函数
IVector<Double> squared = v1.square();          // 平方
IVector<Double> sqrt = v1.sqrt();               // 平方根
IVector<Double> exp = v1.exp();                 // 指数
IVector<Double> log = v1.log();                 // 自然对数
IVector<Double> log10 = v1.log10();             // 以10为底对数
IVector<Double> abs = v1.abs();                 // 绝对值
IVector<Double> pow = v1.pow(2.0);              // 幂运算
IVector<Double> remainder = v1.remainder(2.0);  // 取余运算
IVector<Double> reciprocal = v1.reciprocal();   // 倒数

// 三角函数
IVector<Double> sin = v1.sin();                 // 正弦
IVector<Double> cos = v1.cos();                 // 余弦
IVector<Double> tan = v1.tan();                 // 正切
IVector<Double> arcsin = v1.arcsin();           // 反正弦
IVector<Double> arccos = v1.arccos();           // 反余弦
IVector<Double> arctan = v1.arctan();           // 反正切

// 双曲函数
IVector<Double> sinh = v1.sinh();               // 双曲正弦
IVector<Double> cosh = v1.cosh();               // 双曲余弦
IVector<Double> tanh = v1.tanh();               // 双曲正切

// 舍入函数
IVector<Double> round = v1.round();             // 四舍五入
IVector<Double> floor = v1.floor();             // 向下取整
IVector<Double> ceil = v1.ceil();               // 向上取整
IVector<Double> trunc = v1.trunc();             // 截断取整
```

### 切片和索引

#### 范围切片

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// 基本切片
IVector<Double> slice1 = v1.slice(2);          // 从索引2到末尾
IVector<Double> slice2 = v1.slice(1, 4);       // 从索引1到4（不包含）
IVector<Double> slice3 = v1.slice(0, 6, 2);    // 从索引0到6，步长为2

// 负数索引切片
IVector<Double> slice4 = v1.slice(-3);         // 从倒数第3个到末尾
IVector<Double> slice5 = v1.slice(1, -1);      // 从索引1到倒数第1个（不包含）
IVector<Double> slice6 = v1.slice(-4, -1, 2);  // 从倒数第4个到倒数第1个，步长为2

// 字符串切片表达式
IVector<Double> slice7 = v1.slice("1:4");      // 从索引1到4（不包含）
IVector<Double> slice8 = v1.slice(":-1");      // 从开始到倒数第1个（不包含）
IVector<Double> slice9 = v1.slice("::2");      // 从开始到末尾，步长为2
IVector<Double> slice10 = v1.slice("1:-1:2");  // 从索引1到倒数第1个，步长为2

// 花式索引
IVector<Double> fancy1 = v1.fancyGet(new int[]{0, 2, 3});  // 获取索引0, 2, 3的元素
IVector<Double> fancy2 = v1.fancyGet(new int[]{-1, -2, 0}); // 获取倒数第1、2个和第一个元素

// 布尔索引
boolean[] mask = {true, false, true, false, true, false};
IVector<Double> fancy3 = v1.booleanGet(mask);  // 获取mask为true的元素
```

#### 切片表达式语法

YiShape支持类似NumPy的切片表达式语法，支持负数索引：

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

// 基本格式：start:end:step
// 其中start、end、step都可以省略，支持负数索引

// 完整格式示例
v1.slice("1:5:2");     // 从索引1到5，步长为2
v1.slice("1:5");       // 从索引1到5，步长为1
v1.slice("1:");        // 从索引1到末尾
v1.slice(":5");        // 从开始到索引5
v1.slice("::2");       // 从开始到末尾，步长为2
v1.slice(":");         // 整个向量

// 负数索引示例
v1.slice("-3:");       // 从倒数第3个到末尾
v1.slice(":-2");       // 从开始到倒数第2个（不包含）
v1.slice("-4:-1");     // 从倒数第4个到倒数第1个（不包含）
v1.slice("-4:-1:2");   // 从倒数第4个到倒数第1个，步长为2
v1.slice("::-1");      // 反转向量
```

#### 负数索引规则

负数索引从-1开始，表示最后一个元素：

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});

// 对于长度为5的向量 [1.0, 2.0, 3.0, 4.0, 5.0]

// 正数索引：0, 1, 2, 3, 4
// 负数索引：-5, -4, -3, -2, -1

Double first = v1.get(0);    // 获取第一个元素
Double last = v1.get(-1);    // 获取最后一个元素
Double secondLast = v1.get(-2); // 获取倒数第二个元素

IVector<Double> middle = v1.slice("1:-1");  // 从索引1到倒数第1个（不包含），即[2.0, 3.0, 4.0]
IVector<Double> lastTwo = v1.slice("-3:-1"); // 从倒数第3个到倒数第1个（不包含），即[3.0, 4.0]
```

### 比较运算

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{2.0, 1.0, 4.0, 3.0});

// 元素级比较
boolean[] greater = v1.gt(v2);              // 大于
boolean[] less = v1.lt(v2);                // 小于
boolean[] equal = v1.eq(v2);               // 等于
```

### 数据转换

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// 类型转换
double[] doubleArray = v1.toDoubleArray(); // 转换为double数组
float[] floatArray = v1.toFloatArray();    // 转换为float数组
int[] intArray = v1.toIntArray();          // 转换为int数组

// 数据访问
Double element = v1.get(2);                // 获取指定索引的元素
int length = v1.length();                  // 获取向量长度
```

### 高级操作

#### 距离计算

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{2.0, 1.0, 4.0, 3.0});

// 距离度量
Double euclideanDist = v1.euclideanDistance(v2);  // 欧几里得距离
Double manhattanDist = v1.manhattanDistance(v2);  // 曼哈顿距离
Double cosineSim = v1.cosineSimilarity(v2);       // 余弦相似度
```

#### 条件操作

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});

// 条件选择
boolean[] condition = {true, false, true, false};
Double x = 10.0, y = 20.0;                                 // 装箱标量以选中实例重载
IVector<Double> result = v1.where(condition, x, y);        // 根据条件选择值
IVector<Double> result2 = v1.where(condition, v2, v1);     // 根据条件选择向量
```

#### 重复和连接

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0});

// 重复操作
IVector<Double> repeated = v1.repeat(3);              // 重复向量3次
IVector<Double> tiled = v1.tile(2);                   // 平铺向量2次
```

#### 排序和查找

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{3.0, 1.0, 4.0, 2.0});

// 排序操作
IVector<Double> sorted = v1.sort();                   // 升序排序
IVector<Double> reversed = v1.reverse();               // 反转向量
```

#### 数据修改

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// 元素设置
v1.set(2, 10.0);                                    // 设置指定位置的值
v1.setFromTo(1, 4, new Double[]{10.0, 20.0, 30.0}); // 范围设置（参数为 T[]）

// 数据填充
v1.fill(0.0);                                       // 填充所有元素为0
IVector<Double> clipped = v1.clip(0.0, 100.0);      // 裁剪值到指定范围
```

#### 累积操作

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});

// 累积运算
IVector<Double> cumsum = v1.cumsum();                 // 累积求和
IVector<Double> cumprod = v1.cumprod();               // 累积乘积
```

#### 差分操作

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 4.0, 7.0, 11.0});

// 差分运算
IVector<Double> diff = v1.diff();                     // 一阶差分
IVector<Double> diff2 = v1.diff(2);                   // 二阶差分
```

#### 逻辑运算

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{1.0, 0.0, 1.0, 0.0});
IVector<Double> v2 = Linalg.vector(new double[]{0.0, 1.0, 1.0, 0.0});

// 逻辑运算
boolean[] logicalAnd = v1.logicalAnd(v2);       // 逻辑与
boolean[] logicalOr = v1.logicalOr(v2);         // 逻辑或
boolean[] logicalNot = v1.logicalNot();         // 逻辑非
boolean[] logicalXor = v1.logicalXor(v2);       // 逻辑异或
```

#### 线性代数扩展

```java
// 创建向量
IVector<Double> v1 = Linalg.vector(new double[]{3.0, 4.0, 0.0});

// 线性代数扩展
IVector<Double> normalized = v1.normalize();           // 向量归一化

// 向量转换为列矩阵
IMatrix<Double> columnMatrix = v1.asColumnVector();    // 将向量转换为列矩阵
```

## 性能特性

- **SIMD 分发**：批量逐元素与归约运算走计算层（GPU → 经 Java Vector API 的 SIMD → SISD），规范调用无需额外代码即可向量化。可用 `-Dyishape.math.use.simd=false` 关闭。
- **原始数组访问**：热点循环里优先 `IDoubleVector.getData()` / `toFloatArray()`，避免逐元素 `get(i)` 的虚拟调用与边界检查开销。
- **不可变返回风格**：多数运算返回新向量，别名安全；相关变换尽量串成一条流水线以控制临时对象。

## 注意事项

1. **索引范围**: 切片对越界端点做钳制；`get`/`set` 抛出 `IndexOutOfBoundsException`。各入口的边界行为并不一致。
2. **空值处理**: 输入参数不能为null
3. **精度**: 支持Float和Double类型，注意精度限制
4. **内存**: 大量向量操作时注意内存使用
5. **就地操作**: 某些方法会修改原向量，注意是否需要复制
6. **泛型类型**: 使用泛型时确保类型一致性

## 扩展性

`IVector<T>` 接口设计支持扩展，可以轻松添加新的向量类型实现：

- 稀疏向量
- GPU 加速向量（v0.3.7 暂时移除，未来版本可能回归）
- 分布式向量
- 复数向量
- 高精度向量

## 与NumPy功能对照表

| YiShape IVector | NumPy | 功能描述 |
|-----------------|-------|----------------------|
| `Linalg.vector(double[])` | `np.array()` | 从数组创建向量 |
| `Linalg.zeros(n)` | `np.zeros(n)` | 创建全零向量 |
| `Linalg.ones(n)` | `np.ones(n)` | 创建全一向量 |
| `Linalg.range(n)` | `np.arange(n)` | 创建范围向量 |
| `Linalg.range(start, end)` | `np.arange(start, end)` | 创建指定范围向量 |
| `Linalg.range(start, end, step)` | `np.arange(start, end, step)` | 创建带步长范围向量 |
| `Linalg.rand(n)` | `np.random.rand(n)` | 创建随机向量 |
| `Linalg.randn(n)` | `np.random.randn(n)` | 创建正态分布随机向量 |
| `Linalg.randn(n, mean, std)` | `np.random.normal(mean, std, n)` | 创建带均值/标准差的正态分布随机向量（无 seed 重载；矩阵种子见 `Linalg.rand(rows, cols, long)`） |
| `Linalg.linspace(start, stop, num)` | `np.linspace(start, stop, num)` | 创建线性空间向量 |
| `Linalg.logspace(start, stop, num)` | `np.logspace(start, stop, num)` | 创建对数空间向量 |
| `v1.add(v2)` | `v1 + v2` | 向量加法 |
| `v1.sub(v2)` | `v1 - v2` | 向量减法 |
| `v1.multiply(v2)` | `v1 * v2` | 元素级乘法 |
| `v1.innerProductValue(v2)`、`v1.dotValue(v2)` | `np.dot(v1, v2)` | 内积（标量；`innerProduct`/`dot` 返回单元素向量） |
| `v1.mmul(matrix)`、`v1.dot(matrix)` | `np.dot(v1, matrix)` 或 `v1 @ matrix` | 行向量×矩阵；`dot` 与 `mmul` 等价 |
| `v1.outer(v2)` | `np.outer(v1, v2)` | 外积 |
| `v1.addScalar(s)` | `v1 + s` | 标量加法 |
| `v1.subScalar(s)` | `v1 - s` | 标量减法 |
| `v1.multiplyByScalar(s)` | `v1 * s` | 标量乘法 |
| `v1.divideByScalar(s)` | `v1 / s` | 标量除法 |
| `v1.sumValue()` | `np.sum(v1)` | 求和（标量；`sum()` 返回单元素向量） |
| `v1.meanValue()` | `np.mean(v1)` | 均值（标量；`mean()` 返回单元素向量） |
| `v1.varValue()` | `np.var(v1)` | 方差（标量；`var()` 返回单元素向量） |
| `v1.stdValue()` | `np.std(v1)` | 标准差（标量；`std()` 返回单元素向量） |
| `v1.minValue()` | `np.min(v1)` | 最小值（标量；`min()` 返回单元素向量） |
| `v1.maxValue()` | `np.max(v1)` | 最大值（标量；`max()` 返回单元素向量） |
| `v1.argMin()` | `np.argmin(v1)` | 最小值索引 |
| `v1.argMax()` | `np.argmax(v1)` | 最大值索引 |
| `v1.norm1Value()` | `np.linalg.norm(v1, 1)` | L1 范数（标量；`norm1()` 返回单元素向量） |
| `v1.norm2Value()` | `np.linalg.norm(v1, 2)` | L2 范数（标量；`norm2()` 返回单元素向量） |
| `v1.normInf()` | `np.linalg.norm(v1, np.inf)` | 无穷范数 |
| `v1.norm(p)` | `np.linalg.norm(v1, p)` | Lp范数 |
| `v1.square()` | `v1 ** 2` | 平方 |
| `v1.sqrt()` | `np.sqrt(v1)` | 平方根 |
| `v1.exp()` | `np.exp(v1)` | 指数 |
| `v1.log()` | `np.log(v1)` | 自然对数 |
| `v1.log10()` | `np.log10(v1)` | 以10为底对数 |
| `v1.abs()` | `np.abs(v1)` | 绝对值 |
| `v1.pow(exp)` | `v1 ** exp` | 幂运算 |
| `v1.remainder(value)` | `v1 % value` | 取余运算 |
| `v1.sin()` | `np.sin(v1)` | 正弦 |
| `v1.cos()` | `np.cos(v1)` | 余弦 |
| `v1.tan()` | `np.tan(v1)` | 正切 |
| `v1.arcsin()` | `np.arcsin(v1)` | 反正弦 |
| `v1.arccos()` | `np.arccos(v1)` | 反余弦 |
| `v1.arctan()` | `np.arctan(v1)` | 反正切 |
| `v1.sinh()` | `np.sinh(v1)` | 双曲正弦 |
| `v1.cosh()` | `np.cosh(v1)` | 双曲余弦 |
| `v1.tanh()` | `np.tanh(v1)` | 双曲正切 |
| `v1.round()` | `np.round(v1)` | 四舍五入 |
| `v1.floor()` | `np.floor(v1)` | 向下取整 |
| `v1.ceil()` | `np.ceil(v1)` | 向上取整 |
| `v1.trunc()` | `np.trunc(v1)` | 截断取整 |
| `v1.slice(start)` | `v1[start:]` | 切片 |
| `v1.slice(start, end)` | `v1[start:end]` | 切片 |
| `v1.slice(start, end, step)` | `v1[start:end:step]` | 带步长切片 |
| `v1.slice("1:5")` | `v1[1:5]` | 字符串切片表达式 |
| `v1.slice(":-1")` | `v1[:-1]` | 负数索引切片 |
| `v1.slice("::2")` | `v1[::2]` | 步长切片 |
| `v1.slice("::-1")` | `v1[::-1]` | 反转向量 |
| `v1.get(-1)` | `v1[-1]` | 负数索引访问 |
| `v1.fancyGet(indices)` | `v1[indices]` | 花式索引 |
| `v1.fancyGet([-1, -2, 0])` | `v1[[-1, -2, 0]]` | 负数花式索引 |
| `v1.booleanGet(mask)` | `v1[mask]` | 布尔索引 |
| `v1.gt(v2)` | `v1 > v2` | 大于比较，返回 `boolean[]` |
| `v1.lt(v2)` | `v1 < v2` | 小于比较，返回 `boolean[]` |
| `v1.eq(v2)` | `v1 == v2` | 相等比较，返回 `boolean[]` |
| `v1.sort()` | `np.sort(v1)` | 排序（返回新向量，不修改原向量） |
| `v1.reverse()` | `v1[::-1]` | 反转（返回新向量，不修改原向量） |
| `v1.copy()` | `v1.copy()` | 深拷贝（返回独立副本） |
| `v1.euclideanDistance(v2)` | `np.linalg.norm(v1 - v2)` | 欧几里得距离 |
| `v1.manhattanDistance(v2)` | `np.sum(np.abs(v1 - v2))` | 曼哈顿距离 |
| `v1.cosineSimilarity(v2)` | `np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))` | 余弦相似度 |
| `v1.where(cond, x, y)` | `np.where(cond, x, y)` | 条件选择 |
| `v1.repeat(n)` | `np.repeat(v1, n)` | 重复 |
| `v1.tile(n)` | `np.tile(v1, n)` | 平铺 |
| `v1.clip(min, max)` | `np.clip(v1, min, max)` | 裁剪 |
| `v1.ptp()` | `np.ptp(v1)` | 峰峰值 |
| `v1.median()` | `np.median(v1)` | 中位数 |
| `v1.percentile(q)` | `np.percentile(v1, q)` | 百分位数 |
| `v1.q1()` | `np.percentile(v1, 25)` | 第一四分位数 |
| `v1.q3()` | `np.percentile(v1, 75)` | 第三四分位数 |
| `v1.mode()` | `scipy.stats.mode(v1)` | 众数 |
| `v1.cumsum()` | `np.cumsum(v1)` | 累积求和 |
| `v1.cumprod()` | `np.cumprod(v1)` | 累积乘积 |
| `v1.diff()` | `np.diff(v1)` | 差分 |
| `v1.diff(n=1)` | `np.diff(v1, n)` | n阶差分，默认一阶 |
| `v1.logicalAnd(v2)` | `np.logical_and(v1, v2)` | 逻辑与 |
| `v1.logicalOr(v2)` | `np.logical_or(v1, v2)` | 逻辑或 |
| `v1.logicalNot()` | `np.logical_not(v1)` | 逻辑非 |
| `v1.logicalXor(v2)` | `np.logical_xor(v1, v2)` | 逻辑异或 |
| `v1.normalize()` | `v1 / np.linalg.norm(v1)` | 向量归一化（返回新向量，不修改原向量） |
| `v1.asColumnVector()` | `v1.reshape(-1, 1)` | 向量转换为列矩阵 |

## 与NumPy的兼容性

YiShape 的向量操作设计参考了 NumPy 的 API，提供类似的接口与功能：

- **`np.dot` 对照**: 一维×一维内积用 `innerProductValue`/`dotValue(IVector)`；一维×二维（行向量×矩阵）用 `mmul(IMatrix)` 或 `dot(IMatrix)`（二者等价）。二维矩阵乘请使用 `IMatrix.mmul`，不要用 `frobeniusInnerProduct`。
- **语法相似性**: 方法命名和参数设计与NumPy保持一致
- **功能覆盖**: 核心功能与 NumPy 向量操作高度一致
- **性能优化**: 针对Java环境进行了性能优化
- **类型安全**: 提供比NumPy更强的类型安全保障，支持泛型
- **统一入口**: 通过Linalg工厂类提供统一的API入口

这使得从 Python/NumPy 迁移到 Java/YiShape 相对容易，同时保留 Java 的类型安全与性能优势。

## 常见问题

### Q1: Float 和 Double 选哪个？

大多数情况下用 `Double`（双精度）。`Float`（单精度）仅在：
- 数据量极大（如数百万维向量），内存紧张时
- 与外部系统交互（某些 C 库只支持 float32）
- 精度要求不高的近似计算

**注意**：混合使用 Float 和 Double 会触发自动类型转换，有性能开销。建议选定一种后统一使用。

### Q2: 向量运算后原向量被修改了？

YiShape Math 的向量操作**默认返回新向量，不修改原向量**（非 in-place）：

```java
IVector<Double> a = Linalg.vector(new double[]{1.0, 2.0, 3.0});
IVector<Double> b = a.multiplyByScalar(2.0);  // a 不变，b 是新向量
System.out.println(a);  // [1.0, 2.0, 3.0]
System.out.println(b);  // [2.0, 4.0, 6.0]
```

若发现原向量被改变，说明用到了就地写入接口：`set` / `setFromTo` / `fill` 会直接修改接收者；带 `Into` 后缀的方法（如 `a.multiplyByScalarInto(target, scalar)`）会把结果写入目标向量。

### Q3: 向量索引从 0 还是 1 开始？

**从 0 开始**，与 NumPy/Python 一致：

```java
IVector<Double> v = Linalg.range(5);  // [0.0, 1.0, 2.0, 3.0, 4.0]
v.get(0);   // 第 1 个元素 = 0.0
v.get(4);   // 第 5 个元素 = 4.0
```

切片也使用左闭右开区间 `[start, end)`：

```java
v.slice(1, 4);  // [1.0, 2.0, 3.0]，不含索引 4
```

### Q4: 归一化（normalize）和标准化（standardize）有什么区别？

| 操作 | 公式 | 适用场景 |
|------|------|---------|
| **归一化** | x / \|\|x\|\|₂ | 距离度量（KNN、余弦相似度） |
| **标准化** | (x - μ) / σ | 梯度下降类算法（线性回归、神经网络） |

- 归一化：向量长度变为 1，方向不变
- 标准化：均值=0，标准差=1（按特征计算）

### Q5: `v.std()` 为什么不用 ddof 参数？

`IVector.std()` 默认计算的是**样本标准差**（分母为 n-1，ddof=1），与统计学中默认的无偏估计一致。若需要总体标准差：

```java
v.stdValue();     // 样本标准差，ddof=1
v.stdValue(0);    // 总体标准差，ddof=0
```

## 示例

按主题组织的可运行示例见 [`examples/Vector-Examples.md`](examples/Vector-Examples.md)——创建、统计、切片、通用函数、链式操作与实际流水线。

## 相关文档

- [`examples/Vector-Examples.md`](examples/Vector-Examples.md) — 可运行的向量示例
- [Matrix-Operations.md](Matrix-Operations.md) — 核心类型的矩阵一侧（`IMatrix`、`mmul`）
- [Math-Utilities.md](Math-Utilities.md) — 与向量配合使用的标量数学工具
- [Statistics-Operations.md](Statistics-Operations.md) — 基于向量的分布与假设检验
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — 消费向量参数的优化求解器
