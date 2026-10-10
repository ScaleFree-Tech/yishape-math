# 向量运算示例

[English](../../en/examples/Vector-Examples.md) | **简体中文**

`Linalg` 门面与 `IVector<T>` 接口的可运行示例——创建向量、统计、切片、链式操作，并接入小型数据流水线。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [基础示例](#基础示例)
- [实际应用场景示例](#实际应用场景示例)
- [性能优化示例](#性能优化示例)
- [总结](#总结)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

本文档提供了 `IVector<T>` 泛型接口的详细使用示例，涵盖各种实际应用场景，帮助用户快速掌握向量操作的使用方法。推荐使用 `Linalg` 工厂类来创建向量实例。

二维广播、`.npy` 等与矩阵侧共用的入口速查见 [Matrix-Examples.md](Matrix-Examples.md) 文首「广播与相关 API 速查」。

## 快速上手

最小完整示例——创建向量、链式变换并打印统计量：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorExamplesQuickStart {
    public static void main(String[] args) {
        IVector<Double> v = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        Double mean = v.multiplyByScalar(2.0).addScalar(1.0).meanValue();
        System.out.println("均值: " + mean);  // 7.0  — (1..5)*2+1 = [3,5,7,9,11]
    }
}
```

## 基础示例

### 示例1：向量创建和基本操作

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorBasicExample {
    public static void main(String[] args) {
        // 1. 创建向量
        System.out.println("=== 向量创建 ===");

        // 从数组创建
        IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0, 5.0});
        System.out.println("v1: " + v1);

        // 创建范围向量
        IVector<Double> v2 = Linalg.range(10);
        System.out.println("v2 (range 10): " + v2);

        // 创建特殊向量
        IVector<Double> v3 = Linalg.ones(5);
        System.out.println("v3 (ones 5): " + v3);

        IVector<Float> v4 = Linalg.zeros(5, Float.class);
        System.out.println("v4 (zeros 5): " + v4);

        IVector<Double> v5 = Linalg.rand(5);
        System.out.println("v5 (random 5): " + v5);

        // 从单个值创建向量
        IVector<Double> v6 = Linalg.vector(5.0);
        System.out.println("v6 (single value): " + v6);

        // 从double数组创建向量
        IVector<Double> v7 = Linalg.vector(new double[]{1.0, 2.0});
        System.out.println("v7 (two values): " + v7);

        // 从基本类型数组创建
        IVector<Double> v8 = Linalg.vector(new int[]{1, 2, 3, 4});
        System.out.println("v8（由 int 数组创建）: " + v8);

        // 2. 基本数学运算
        System.out.println("\n=== 基本数学运算 ===");

        // 向量加法
        IVector<Double> sum = v1.add(v3);
        System.out.println("v1 + v3 = " + sum);

        // 向量减法
        IVector<Double> diff = v1.sub(v3);
        System.out.println("v1 - v3 = " + diff);

        // 向量乘法
        IVector<Double> product = v1.multiply(v3);
        System.out.println("v1 * v3 = " + product);

        // 内积
        Double dotProduct = v1.innerProductValue(v3);
        System.out.println("v1 · v3 = " + dotProduct);

        // 行向量 × 矩阵（np.dot(v, M) / v @ M）；dot(IMatrix) ≡ mmul(IMatrix)
        IMatrix<Double> m = Linalg.matrix(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        IVector<Double> row = Linalg.vector(new double[]{1, 2, 3});
        IVector<Double> byMmul = row.mmul(m);
        IVector<Double> byDot = row.dot(m);
        System.out.println("row @ M (mmul): " + byMmul + " 与 dot 相等: " + byMmul.sub(byDot).norm2Value());

        // 外积
        IMatrix<Double> outerProduct = v1.outer(v3);
        System.out.println("v1 ⊗ v3 = " + outerProduct);

        // 3. 标量运算
        System.out.println("\n=== 标量运算 ===");

        // 标量加法
        IVector<Double> scalarAdd = v1.addScalar(10.0);
        System.out.println("v1 + 10 = " + scalarAdd);

        // 标量乘法
        IVector<Double> scalarMul = v1.multiplyByScalar(2.0);
        System.out.println("v1 * 2 = " + scalarMul);

        // 标量除法
        IVector<Double> scalarDiv = v1.divideByScalar(2.0);
        System.out.println("v1 / 2 = " + scalarDiv);
    }
}
```

### 示例2：统计运算

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorStatisticsExample {
    public static void main(String[] args) {
        // 创建测试数据
        double[] data = {2.5, 4.8, 6.2, 3.9, 5.1, 7.3, 4.2, 6.8, 3.5, 5.9};
        IVector<Double> vector = Linalg.vector(data);
        
        System.out.println("=== 统计运算示例 ===");
        System.out.println("数据: " + vector);
        
        // 基本统计
        Double sum = vector.sumValue();
        Double mean = vector.meanValue();
        Double variance = vector.varValue();
        Double std = vector.stdValue();
        
        System.out.println("求和: " + sum);
        System.out.println("均值: " + mean);
        System.out.println("方差: " + variance);
        System.out.println("标准差: " + std);
        
        // 最值
        Double min = vector.minValue();
        Double max = vector.maxValue();
        int minIndex = vector.argMin();
        int maxIndex = vector.argMax();
        
        System.out.println("最小值: " + min + " (索引: " + minIndex + ")");
        System.out.println("最大值: " + max + " (索引: " + maxIndex + ")");
        
        // 范数
        Double norm1 = vector.norm1Value();
        Double norm2 = vector.norm2Value();
        Double normInf = vector.normInf();
        
        System.out.println("L1范数: " + norm1);
        System.out.println("L2范数: " + norm2);
        System.out.println("无穷范数: " + normInf);
        
        // 扩展统计
        Double median = vector.median();
        Double ptp = vector.ptpValue();
        Double skewness = vector.skewness();
        Double kurtosis = vector.kurtosis();
        
        System.out.println("中位数: " + median);
        System.out.println("峰峰值: " + ptp);
        System.out.println("偏度: " + skewness);
        System.out.println("峰度: " + kurtosis);
    }
}
```

### 示例3：切片和索引

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorSlicingExample {
    public static void main(String[] args) {
        // 创建测试向量
        IVector<Double> vector = Linalg.range(20);
        System.out.println("原始向量: " + vector);
        
        System.out.println("\n=== 切片操作 ===");
        
        // 基本切片
        IVector<Double> slice1 = vector.slice(5);
        System.out.println("slice(5): " + slice1);
        
        IVector<Double> slice2 = vector.slice(5, 15);
        System.out.println("slice(5, 15): " + slice2);
        
        IVector<Double> slice3 = vector.slice(0, 20, 2);
        System.out.println("slice(0, 20, 2): " + slice3);
        
        System.out.println("\n=== 花式索引 ===");
        
        // 整数索引
        int[] indices = {0, 3, 7, 12, 18};
        IVector<Double> fancy1 = vector.fancyGet(indices);
        System.out.println("fancyGet([0, 3, 7, 12, 18]): " + fancy1);
        
        // 负数索引
        int[] negativeIndices = {-1, -5, -10, -15, -20}; // 倒数第1,5,10,15,20个元素
        IVector<Double> fancy3 = vector.fancyGet(negativeIndices);
        System.out.println("fancyGet([-1, -5, -10, -15, -20]): " + fancy3);
        
        // 混合索引
        int[] mixedIndices = {0, -1, 5, -5, 10, -10}; // 正数和负数索引混合
        IVector<Double> fancy4 = vector.fancyGet(mixedIndices);
        System.out.println("fancyGet([0, -1, 5, -5, 10, -10]): " + fancy4);
        
        // 布尔索引
        boolean[] mask = new boolean[20];
        for (int i = 0; i < 20; i++) {
            mask[i] = (i % 2 == 0); // 偶数索引
        }
        IVector<Double> fancy2 = vector.booleanGet(mask);
        System.out.println("booleanGet(even indices): " + fancy2);
        
        // 条件索引
        System.out.println("\n=== 条件索引 ===");
        
        // 找出大于10的元素
        boolean[] greaterThan10 = new boolean[20];
        for (int i = 0; i < 20; i++) {
            greaterThan10[i] = (vector.get(i) > 10);
        }
        IVector<Double> result = vector.booleanGet(greaterThan10);
        System.out.println("大于10的元素: " + result);
    }
}
```

### 示例4：切片表达式和负数索引

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorSliceExpressionExample {
    public static void main(String[] args) {
        // 创建测试向量
        IVector<Double> vector = Linalg.vector(new double[]{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0});
        System.out.println("原始向量: " + vector);
        System.out.println("向量长度: " + vector.length());
        
        System.out.println("\n=== 基本切片表达式 ===");
        
        // 基本切片
        IVector<Double> slice1 = vector.slice("1:5");      // 从索引1到4（不包含5）
        System.out.println("slice(\"1:5\"): " + slice1);
        
        IVector<Double> slice2 = vector.slice("2:");       // 从索引2到末尾
        System.out.println("slice(\"2:\"): " + slice2);
        
        IVector<Double> slice3 = vector.slice(":5");       // 从开始到索引4（不包含5）
        System.out.println("slice(\":5\"): " + slice3);
        
        IVector<Double> slice4 = vector.slice("::2");      // 从开始到末尾，步长为2
        System.out.println("slice(\"::2\"): " + slice4);
        
        IVector<Double> slice5 = vector.slice("1:8:2");    // 从索引1到7，步长为2
        System.out.println("slice(\"1:8:2\"): " + slice5);
        
        System.out.println("\n=== 负数索引切片 ===");
        
        // 负数索引切片
        IVector<Double> slice6 = vector.slice("-3:");      // 从倒数第3个到末尾
        System.out.println("slice(\"-3:\"): " + slice6);
        
        IVector<Double> slice7 = vector.slice(":-2");      // 从开始到倒数第2个（不包含）
        System.out.println("slice(\":-2\"): " + slice7);
        
        IVector<Double> slice8 = vector.slice("-5:-1");    // 从倒数第5个到倒数第1个（不包含）
        System.out.println("slice(\"-5:-1\"): " + slice8);
        
        IVector<Double> slice9 = vector.slice("-6:-1:2");  // 从倒数第6个到倒数第1个，步长为2
        System.out.println("slice(\"-6:-1:2\"): " + slice9);
        
        IVector<Double> slice10 = vector.slice("::-1");    // 反转向量
        System.out.println("slice(\"::-1\"): " + slice10);
        
        System.out.println("\n=== 负数索引访问 ===");
        
        // 负数索引访问
        System.out.println("vector.get(0): " + vector.get(0));     // 第一个元素
        System.out.println("vector.get(-1): " + vector.get(-1));   // 最后一个元素
        System.out.println("vector.get(-2): " + vector.get(-2));   // 倒数第二个元素
        System.out.println("vector.get(-5): " + vector.get(-5));   // 倒数第五个元素
        
        System.out.println("\n=== 切片表达式边界情况 ===");
        
        // 边界情况
        IVector<Double> slice11 = vector.slice("0:0");     // 空切片
        System.out.println("slice(\"0:0\"): " + slice11 + " (长度: " + slice11.length() + ")");
        
        IVector<Double> slice12 = vector.slice("5:5");     // 空切片
        System.out.println("slice(\"5:5\"): " + slice12 + " (长度: " + slice12.length() + ")");
        
        IVector<Double> slice13 = vector.slice("1:1");     // 空切片
        System.out.println("slice(\"1:1\"): " + slice13 + " (长度: " + slice13.length() + ")");
        
        IVector<Double> slice14 = vector.slice("-1:-1");   // 空切片
        System.out.println("slice(\"-1:-1\"): " + slice14 + " (长度: " + slice14.length() + ")");
        
        System.out.println("\n=== 切片表达式错误处理 ===");
        
        try {
            // 无效的切片表达式
            vector.slice("1:2:3:4");  // 超过3个冒号
        } catch (IllegalArgumentException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }
        
        try {
            // 无效的步长
            vector.slice("1:5:0");    // 步长为0
        } catch (IllegalArgumentException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }
        
        try {
            // 位置访问越界时抛异常（切片则做钳制）
            vector.get(20);           // 索引超出范围
        } catch (IndexOutOfBoundsException e) {
            System.out.println("捕获异常: " + e.getMessage());
        }
        
        System.out.println("\n=== 实际应用示例 ===");
        
        // 获取前一半和后一半
        IVector<Double> firstHalf = vector.slice(":" + (vector.length() / 2));
        IVector<Double> secondHalf = vector.slice((vector.length() / 2) + ":");
        System.out.println("前一半: " + firstHalf);
        System.out.println("后一半: " + secondHalf);
        
        // 获取奇数位置和偶数位置的元素
        IVector<Double> oddPositions = vector.slice("1::2");  // 奇数位置（索引1,3,5,7,9）
        IVector<Double> evenPositions = vector.slice("::2");  // 偶数位置（索引0,2,4,6,8）
        System.out.println("奇数位置: " + oddPositions);
        System.out.println("偶数位置: " + evenPositions);
        
        // 获取中间部分（去除首尾）
        IVector<Double> middle = vector.slice("1:-1");
        System.out.println("中间部分: " + middle);
        
        // 获取最后几个元素
        IVector<Double> lastThree = vector.slice("-3:");
        System.out.println("最后三个: " + lastThree);
    }
}
```

### 示例5：通用函数应用

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorUniversalFunctionsExample {
    public static void main(String[] args) {
        // 创建测试向量
        IVector<Double> vector = Linalg.vector(new double[]{0.5, 1.0, 1.5, 2.0, 2.5});
        System.out.println("原始向量: " + vector);
        
        System.out.println("\n=== 数学函数 ===");
        
        // 基本数学函数
        IVector<Double> squared = vector.square();
        System.out.println("平方: " + squared);
        
        IVector<Double> sqrt = vector.sqrt();
        System.out.println("平方根: " + sqrt);
        
        IVector<Double> exp = vector.exp();
        System.out.println("指数: " + exp);
        
        IVector<Double> log = vector.log();
        System.out.println("自然对数: " + log);
        
        IVector<Double> abs = vector.abs();
        System.out.println("绝对值: " + abs);
        
        System.out.println("\n=== 三角函数 ===");
        
        // 三角函数
        IVector<Double> sin = vector.sin();
        System.out.println("正弦: " + sin);
        
        IVector<Double> cos = vector.cos();
        System.out.println("余弦: " + cos);
        
        IVector<Double> tan = vector.tan();
        System.out.println("正切: " + tan);
        
        System.out.println("\n=== 舍入函数 ===");
        
        // 舍入函数
        IVector<Double> rounded = vector.round();
        System.out.println("四舍五入: " + rounded);
        
        IVector<Double> floored = vector.floor();
        System.out.println("向下取整: " + floored);
        
        IVector<Double> ceiled = vector.ceil();
        System.out.println("向上取整: " + ceiled);
        
        System.out.println("\n=== 统计函数 ===");
        
        // 标准化
        IVector<Double> standardized = vector.subScalar(vector.meanValue()).divideByScalar(vector.stdValue());
        System.out.println("标准化: " + standardized);
        
        // 验证标准化结果
        Double stdMean = standardized.meanValue();
        Double stdStd = standardized.stdValue();
        System.out.println("标准化后均值: " + stdMean + " (应该接近0)");
        System.out.println("标准化后标准差: " + stdStd + " (应该接近1)");
    }
}
```

### 示例6：链式操作

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorChainingExample {
    public static void main(String[] args) {
        System.out.println("=== 链式操作示例 ===");
        
        // 复杂的链式操作
        IVector<Double> result = Linalg.range(100)                    // 创建0-99的向量
            .slice(10, 90)                                              // 取10-89
            .multiplyByScalar(0.1)                                        // 乘以0.1
            .addScalar(5.0)                                             // 加5
            .square()                                                    // 平方
            .sqrt()                                                     // 开方
            .multiplyByScalar(2.0);                                       // 乘以2
        
        System.out.println("链式操作结果: " + result);
        
        // 数据预处理管道
        System.out.println("\n=== 数据预处理管道 ===");
        
        // 模拟传感器数据
        IVector<Double> sensorData = Linalg.rand(1000).multiplyByScalar(100.0).addScalar(50.0);
        
        // 数据预处理
        IVector<Double> processedData = sensorData
            .subScalar(sensorData.meanValue())                                   // 中心化
            .divideByScalar(sensorData.stdValue())                         // 标准化
            .abs()                                                    // 取绝对值
            .multiplyByScalar(10.0);                                    // 放大10倍
        
        System.out.println("原始传感器数据统计:");
        System.out.println("  均值: " + sensorData.meanValue());
        System.out.println("  标准差: " + sensorData.stdValue());
        System.out.println("  范围: [" + sensorData.minValue() + ", " + sensorData.maxValue() + "]");
        
        System.out.println("处理后数据统计:");
        System.out.println("  均值: " + processedData.meanValue());
        System.out.println("  标准差: " + processedData.stdValue());
        System.out.println("  范围: [" + processedData.minValue() + ", " + processedData.maxValue() + "]");
    }
}
```

### 示例7：高级操作

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class VectorAdvancedOperationsExample {
    public static void main(String[] args) {
        IVector<Double> v1 = Linalg.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        IVector<Double> v2 = Linalg.vector(new double[]{5.0, 6.0, 7.0, 8.0});
        
        System.out.println("=== 高级操作示例 ===");
        
        // 距离计算
        Double euclideanDist = v1.euclideanDistance(v2);
        Double manhattanDist = v1.manhattanDistance(v2);
        Double cosineSim = v1.cosineSimilarity(v2);
        
        System.out.println("欧几里得距离: " + euclideanDist);
        System.out.println("曼哈顿距离: " + manhattanDist);
        System.out.println("余弦相似度: " + cosineSim);
        
        // 条件操作
        boolean[] condition = {true, false, true, false};
        IVector<Double> x = Linalg.vector(new double[]{10.0, 20.0, 30.0, 40.0});
        IVector<Double> y = Linalg.vector(new double[]{100.0, 200.0, 300.0, 400.0});
        IVector<Double> result = v1.where(condition, x, y);
        
        System.out.println("条件选择结果: " + result);
        
        // 重复和连接
        IVector<Double> repeated = v1.repeat(2);
        IVector<Double> tiled = v1.tile(2);
        
        System.out.println("重复结果: " + repeated);
        System.out.println("平铺结果: " + tiled);
        
        // 数据修改
        IVector<Double> clipped = v1.copy().clip(2.0, 3.0);
        IVector<Double> filled = v1.copy();
        filled.fill(0.0);
        
        System.out.println("裁剪结果: " + clipped);
        System.out.println("填充结果: " + filled);
        
        // 累积操作
        IVector<Double> cumsum = v1.cumsum();
        IVector<Double> cumprod = v1.cumprod();
        
        System.out.println("累积求和: " + cumsum);
        System.out.println("累积乘积: " + cumprod);
        
        // 差分操作
        IVector<Double> diff = v1.diff();
        IVector<Double> diff2 = v1.diff(2);
        
        System.out.println("一阶差分: " + diff);
        System.out.println("二阶差分: " + diff2);
        
        // 逻辑运算
        boolean[] logicalAnd = v1.logicalAnd(v2);
        boolean[] logicalOr = v1.logicalOr(v2);
        boolean[] logicalNot = v1.logicalNot();
        
        System.out.println("逻辑与: " + java.util.Arrays.toString(logicalAnd));
        System.out.println("逻辑或: " + java.util.Arrays.toString(logicalOr));
        System.out.println("逻辑非: " + java.util.Arrays.toString(logicalNot));
        
        // 线性代数扩展
        IVector<Double> normalized = v1.normalize();
        System.out.println("归一化结果: " + normalized);
        System.out.println("归一化后L2范数: " + normalized.norm2Value());
    }
}
```

### 示例8：随机向量生成

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class RandomVectorGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== 随机向量生成示例 ===");
        
        // 生成随机向量
        IVector<Double> randomVec = Linalg.rand(1000);                    // 1000个[0,1)随机数
        IVector<Double> normalVec = Linalg.randn(1000, 0.0, 1.0); // 1000个标准正态分布随机数
        
        // 生成线性空间向量
        IVector<Double> linVec = Linalg.linspace(0.0, 10.0, 100);        // 100个等间距值
        IVector<Double> logVec = Linalg.logspace(0.0, 3.0, 50);          // 50个对数等间距值
        IVector<Float> linVecF = Linalg.linspace(0.0f, 10.0f, 100, Float.class); // Float类型线性空间
        IVector<Float> logVecF = Linalg.logspace(0.0f, 3.0f, 50, Float.class);   // Float类型对数空间
        
        System.out.println("随机向量统计:");
        System.out.println("  均值: " + randomVec.meanValue());
        System.out.println("  标准差: " + randomVec.stdValue());
        System.out.println("  范围: [" + randomVec.minValue() + ", " + randomVec.maxValue() + "]");
        
        System.out.println("正态分布向量统计:");
        System.out.println("  均值: " + normalVec.meanValue());
        System.out.println("  标准差: " + normalVec.stdValue());
        System.out.println("  范围: [" + normalVec.minValue() + ", " + normalVec.maxValue() + "]");
        
        System.out.println("线性空间向量:");
        System.out.println("  前5个值: " + linVec.slice(0, 5));
        System.out.println("  后5个值: " + linVec.slice(-5));
        
        System.out.println("对数空间向量:");
        System.out.println("  前5个值: " + logVec.slice(0, 5));
        System.out.println("  后5个值: " + logVec.slice(-5));
    }
}
```

## 实际应用场景示例

### 场景1：信号处理

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class SignalProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== 信号处理示例 ===");
        
        // 生成模拟信号
        int signalLength = 1000;
        IVector<Double> time = Linalg.range(signalLength).multiplyByScalar(0.01); // 时间轴
        
        // 生成复合信号：正弦波 + 噪声
        IVector<Double> signal = time.multiplyByScalar(2 * Math.PI * 10)  // 10Hz正弦波
            .sin()
            .add(Linalg.rand(signalLength).multiplyByScalar(0.1)); // 添加噪声
        
        System.out.println("信号统计:");
        System.out.println("  长度: " + signal.length());
        System.out.println("  均值: " + signal.meanValue());
        System.out.println("  标准差: " + signal.stdValue());
        System.out.println("  峰值: " + signal.maxValue());
        
        // 信号滤波
        System.out.println("\n=== 信号滤波 ===");
        
        // 简单的移动平均滤波
        int windowSize = 20;
        IVector<Double> filteredSignal = movingAverageFilter(signal, windowSize);
        
        System.out.println("滤波后信号统计:");
        System.out.println("  均值: " + filteredSignal.meanValue());
        System.out.println("  标准差: " + filteredSignal.stdValue());
        System.out.println("  峰值: " + filteredSignal.maxValue());
        
        // 计算信噪比
        Double snr = calculateSNR(signal, filteredSignal);
        System.out.println("滤波信号信噪比: " + snr + " dB");
    }
    
    // 移动平均滤波
    private static IVector<Double> movingAverageFilter(IVector<Double> signal, int windowSize) {
        int length = signal.length();
        double[] filtered = new double[length];
        
        for (int i = 0; i < length; i++) {
            int start = Math.max(0, i - windowSize / 2);
            int end = Math.min(length, i + windowSize / 2 + 1);
            
            double sum = 0;
            int count = 0;
            for (int j = start; j < end; j++) {
                sum += signal.get(j);
                count++;
            }
            filtered[i] = sum / count;
        }
        
        return Linalg.vector(filtered);
    }
    
    // 计算信噪比
    private static Double calculateSNR(IVector<Double> original, IVector<Double> filtered) {
        IVector<Double> noise = original.sub(filtered);
        Double signalPower = filtered.square().meanValue();
        Double noisePower = noise.square().meanValue();
        
        return 10 * Math.log10(signalPower / noisePower);
    }
}
```

### 场景2：图像处理

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class ImageProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== 图像处理示例 ===");
        
        // 模拟图像数据（灰度图）
        int width = 100;
        int height = 100;
        int totalPixels = width * height;
        
        // 生成测试图像：渐变 + 噪声
        IVector<Double> image = generateTestImage(width, height);
        
        System.out.println("图像统计:");
        System.out.println("  尺寸: " + width + " x " + height);
        System.out.println("  像素数: " + totalPixels);
        System.out.println("  最小像素值: " + image.minValue());
        System.out.println("  最大像素值: " + image.maxValue());
        System.out.println("  平均像素值: " + image.meanValue());
        
        // 图像增强
        System.out.println("\n=== 图像增强 ===");
        
        // 对比度增强
        IVector<Double> enhancedImage = enhanceContrast(image);
        
        System.out.println("增强后图像统计:");
        System.out.println("  最小像素值: " + enhancedImage.minValue());
        System.out.println("  最大像素值: " + enhancedImage.maxValue());
        System.out.println("  平均像素值: " + enhancedImage.meanValue());
        
        // 边缘检测
        System.out.println("\n=== 边缘检测 ===");
        
        IVector<Double> edgeImage = detectEdges(image, width, height);
        
        System.out.println("边缘图像统计:");
        int edgeCount = 0;
        for (int i = 0; i < edgeImage.length(); i++) {
            if (edgeImage.get(i) > 0.5) edgeCount++;
        }
        System.out.println("  边缘像素比例: " + (edgeCount / (double) totalPixels * 100) + "%");
    }
    
    // 生成测试图像
    private static IVector<Double> generateTestImage(int width, int height) {
        double[] pixels = new double[width * height];
        
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                // 创建渐变
                double gradient = (x + y) / (double) (width + height);
                
                // 添加噪声
                double noise = (Math.random() - 0.5) * 0.1;
                
                pixels[y * width + x] = Math.max(0, Math.min(1, gradient + noise));
            }
        }
        
        return Linalg.vector(pixels);
    }
    
    // 对比度增强
    private static IVector<Double> enhanceContrast(IVector<Double> image) {
        double min = image.minValue();
        double max = image.maxValue();
        double range = max - min;
        
        if (range > 0) {
            return image.subScalar(min).divideByScalar(range);
        }
        return image;
    }
    
    // 简单的边缘检测
    private static IVector<Double> detectEdges(IVector<Double> image, int width, int height) {
        double[] edges = new double[image.length()];
        
        for (int y = 1; y < height - 1; y++) {
            for (int x = 1; x < width - 1; x++) {
                int idx = y * width + x;
                
                // 计算梯度
                double gx = image.get(idx + 1) - image.get(idx - 1);
                double gy = image.get(idx + width) - image.get(idx - width);
                
                // 梯度幅值
                edges[idx] = Math.sqrt(gx * gx + gy * gy);
            }
        }
        
        return Linalg.vector(edges);
    }
}
```

## 性能优化示例

### 示例9：批量操作优化

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

public class BatchOperationExample {
    public static void main(String[] args) {
        System.out.println("=== 批量操作优化示例 ===");
        
        int dataSize = 1000000;
        System.out.println("数据大小: " + dataSize);
        
        // 生成大量数据
        IVector<Double> largeData = Linalg.rand(dataSize);
        
        // 测量批量操作性能
        long startTime = System.currentTimeMillis();
        
        // 批量操作
        IVector<Double> result = largeData
            .addScalar(100.0)
            .multiplyByScalar(2.0)
            .square()
            .sqrt();
        
        long endTime = System.currentTimeMillis();
        long duration = endTime - startTime;
        
        System.out.println("批量操作耗时: " + duration + " ms");
        System.out.println("结果统计:");
        System.out.println("  均值: " + result.meanValue());
        System.out.println("  标准差: " + result.stdValue());
        
        // 比较逐元素操作
        startTime = System.currentTimeMillis();
        
        double[] manualResult = new double[dataSize];
        for (int i = 0; i < dataSize; i++) {
            double value = largeData.get(i);
            value = value + 100.0;
            value = value * 2.0;
            value = value * value;
            value = Math.sqrt(value);
            manualResult[i] = value;
        }
        
        endTime = System.currentTimeMillis();
        long manualDuration = endTime - startTime;
        
        System.out.println("逐元素操作耗时: " + manualDuration + " ms");
        System.out.println("性能提升: " + (manualDuration / (double) duration) + "x");
    }
}
```

## 总结

本文档展示了 `IVector<T>` 接口的各种使用方法和实际应用场景。通过合理使用向量操作，可以：

1. **提高代码可读性**: 链式操作使代码更清晰
2. **提升性能**: 批量操作比循环操作更快
3. **简化复杂计算**: 内置函数处理常见数学运算
4. **支持大规模数据**: 高效的内存管理和算法优化
5. **类型安全**: 泛型设计确保编译时类型检查

建议在实际使用中：
- 优先使用 `Linalg` 工厂类创建向量和矩阵
- 注意泛型类型声明，确保类型安全
- 优先使用向量化操作而不是循环
- 合理使用链式操作提高代码可读性
- 注意内存使用，避免创建过多临时对象
- 根据具体需求选择合适的向量创建方法

**向量运算示例** — 从基础到高级，掌握向量操作的精髓！

## 示例

这些代码片段是主题指南 [`../Vector-Operations.md`](../Vector-Operations.md) 的示例配套。下面每个类都是可复制运行的完整程序。

## 相关文档

- [`../Vector-Operations.md`](../Vector-Operations.md) — 向量 API 指南（`IVector`、`Linalg`）
- [Matrix-Examples.md](Matrix-Examples.md) — 矩阵示例（广播、`.npy`）
- [Matrix-Operations.md](../Matrix-Operations.md) — 矩阵 API 指南
- [Math-Utilities.md](../Math-Utilities.md) — 标量数学工具
