# 数据框操作

[English](../en/DataFrame-Operations.md) | **简体中文**

通过 `com.yishape.lab.math.data` 包中的 `DataFrame` 门面创建和操作结构化表格数据——CSV 读写、带类型列、NumPy 风格切片，以及与 `IMatrix` 的互转。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
- [主要功能](#主要功能)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [与 pandas 功能对照](#与-pandas-功能对照)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`DataFrame` 类提供类似 pandas DataFrame 的结构化数据处理能力：从 CSV 读取、行列切片、类型转换，以及与 `IMatrix` 的互转。每列通过 `ColumnType` 声明类型，并各自携带列名、类型和数据列表，因此数据框在整个处理流程中保持自描述。

## 快速上手

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.util.Arrays;
import java.util.List;

public class DataFrameQuickStart {
    public static void main(String[] args) {
        // 用 Column 构建 DataFrame。Column 只有默认构造函数；
        // setName / setColumnType / setData 是 void 设置器（非链式）。
        Column nameCol = new Column();
        nameCol.setName("name");
        nameCol.setColumnType(ColumnType.String);
        nameCol.setData(Arrays.asList("Alice", "Bob", "Carol"));

        Column ageCol = new Column();
        ageCol.setName("age");
        ageCol.setColumnType(ColumnType.Numeric);
        ageCol.setData(Arrays.asList(25.0, 30.0, 35.0));

        List<Column> columns = Arrays.asList(nameCol, ageCol);
        DataFrame df = new DataFrame(columns);

        // 查看数据——toString() 打印前 5 行
        System.out.println("shape = " + Arrays.toString(df.shape()));  // [3, 2]
        System.out.println(df);

        // 数值列统计（count/mean/std/min/q1/median/q3/max）
        IMatrix<Double> stats = df.describe();
        System.out.println(stats);
        System.out.println("统计行: " + df.describeIndex());
        System.out.println("统计列: " + df.describeColumns());

        // 按名称或索引取列（负索引从末尾计数）
        System.out.println(df.getColumnByName("age").toVec());
        System.out.println(df.get(-1).getName());  // 列名 "age"

        // 或从 CSV 读取（路径, 分隔符, 是否有表头）
        // DataFrame csv = DataFrame.readCsv("data.csv", ",", true);
    }
}
```

## 核心类

### DataFrame 类

`DataFrame` 是数据框操作的核心类。`Column` 表示其中一列。`ColumnType` 枚举定义列的逻辑类型：

| `ColumnType` | 含义 |
|--------------|------|
| `String` | 文本值 |
| `Numeric` | 浮点值（以 `Double` 存储） |
| `Integer` | 整数值 |
| `Boolean` | 布尔值 |
| `DateTime` | 日期时间值 |

`Numeric` 与 `Integer` 在 `ColumnType.isNumeric()` 中都被视为数值类型，可参与 `toMatrix()`、`toVec()` 和 `describe()`。

## 主要功能

### DataFrame 创建

#### 构造函数

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

// 默认构造函数
DataFrame df1 = new DataFrame();

// 带列列表的构造函数。Column 只有默认构造函数，
// 用 setName / setColumnType / setData 配置。
List<Column> columns = new ArrayList<>();
Column nameCol = new Column();
nameCol.setName("name");
nameCol.setColumnType(ColumnType.String);
nameCol.setData(Arrays.asList("Alice", "Bob"));
columns.add(nameCol);
Column ageCol = new Column();
ageCol.setName("age");
ageCol.setColumnType(ColumnType.Numeric);
ageCol.setData(Arrays.asList(25.0, 30.0));
columns.add(ageCol);
DataFrame df2 = new DataFrame(columns);
```

#### 从 CSV 文件读取

```java
import com.yishape.lab.math.data.DataFrame;

// 从 CSV 文件读取：路径, 分隔符, 是否有表头
DataFrame df = DataFrame.readCsv("data.csv", ",", true);

// 简写重载——逗号分隔，含表头行
DataFrame df2 = DataFrame.readCsv("data.csv");

// 示例 CSV 文件内容：
// 表头: name,age,salary
// 数据: Alice,25,50000
// 数据: Bob,30,60000
// 数据: Charlie,35,70000
```

数值单元格解析为 `Double`，`true`/`false` 解析为 `Boolean`，空单元格或 `NA`/`NaN`/`null` 视为缺失值（`Double.NaN`）。

### 数据访问和操作

#### 基本属性

```java
import com.yishape.lab.math.data.ColumnType;

import java.util.List;

// 获取形状
int[] shape = df.shape();                    // [行数, 列数]
int rowCount = df.getRowCount();             // 行数
int columnCount = df.getColumnCount();       // 列数

// 检查是否为空
boolean isEmpty = df.isEmpty();

// 获取列名
List<String> columnNames = df.getColumnNames();

// 获取列类型
List<ColumnType> columnTypes = df.getColumnTypes();
```

#### 列操作

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;

import java.util.Arrays;

// 获取列——按索引（负索引从末尾计数）或按名称
Column column = df.get(0);                        // 按索引
Column lastColumn = df.getColumn(-1);             // 最后一列
Column columnByName = df.getColumnByName("age");  // 按名称（不存在时返回 null）

// 添加列
Column newColumn = new Column();
newColumn.setName("department");
newColumn.setColumnType(ColumnType.String);
newColumn.setData(Arrays.asList("IT", "HR", "Finance"));
df.addColumn(newColumn);

// 删除列——返回被删除的列，支持负索引
Column removedColumn = df.removeColumn(0);        // 按索引
Column removedLast = df.removeColumn(-1);         // 最后一列
```

### 切片操作

#### 列切片

```java
// 基本列切片（结束索引不包含）
DataFrame colSlice1 = df.sliceColumn(1, 3);     // 第 1..2 列
DataFrame colSlice2 = df.sliceColumn(1);        // 第 1 列到末尾
DataFrame colSlice3 = df.sliceColumn(0, 4, 2);  // 第 0,2 列（步长 2）

// 负索引从末尾计数
DataFrame colSlice4 = df.sliceColumn(-2, -1);   // 倒数第二列到倒数第一列（不含）
DataFrame lastTwo = df.sliceColumn(-2);         // 最后两列
```

#### 通用切片

NumPy 风格的 `start:end` / `start:end:step` 表达式；`null` 表示“全部”。

```java
// 通用切片
DataFrame sliced = df.slice("1:3", "0:2");      // 行 1:3，列 0:2
DataFrame sliced2 = df.slice("0:5:2", "1:4");  // 行 0:5:2（步长 2），列 1:4

// 只进行行切片
DataFrame rowSliced = df.slice("1:3", null);

// 只进行列切片
DataFrame colSliced = df.slice(null, "0:2");
```

### 数据类型转换

#### 与 IMatrix 转换

```java
import com.yishape.lab.math.linalg.IMatrix;

// 将数值列转换为 IMatrix
IMatrix<Double> matrix = df.toMatrix();

// 注意：Numeric 与 Integer 列会被转换；String（及其他非数值）列被忽略。
// 仅当数据框完全没有数值列时，toMatrix() 才抛出 IllegalStateException。
```

#### 列数据类型转换

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.linalg.IVector;

import java.util.List;

// 获取数值列并转换
Column ageColumn = df.getColumnByName("age");

// 转换为向量（仅限 Numeric / Integer 列）
IVector<Double> ageVector = ageColumn.toVec();

// 转换为字符串列表（任意列类型）
List<String> ageStrings = ageColumn.toStringList();

// 原始 double[] 与统计信息映射（count/mean/std/min/max/median/q1/q3）
double[] ageDoubles = ageColumn.toDoubleArray();
var stats = ageColumn.statistics();
```

### 数据输出

#### 保存为 CSV

```java
// 保存 DataFrame 为 CSV 文件（逗号分隔）
df.toCsv("output.csv");

// 指定分隔符
df.toCsv("output.tsv", "\t");
```

### 数据复制和清理

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.DataFrame;

import java.util.List;

// 复制 DataFrame（深拷贝）
DataFrame dfCopy = df.copy();

// 清空 DataFrame
df.clear();

// 替换列列表（各列长度必须一致）
List<Column> newColumns = dfCopy.getColumns();
df.setColumns(newColumns);
```

缺失值处理与数值列筛选：

```java
import com.yishape.lab.math.data.DataFrame;

boolean hasMissing = df.hasMissingValues();
int missing = df.missingCount();

DataFrame cleaned = df.dropNa();          // 删除含缺失值的行
DataFrame filled = df.fillNa(0.0);        // 用 0.0 填充缺失值
DataFrame filledMean = df.fillNaWithMean();  // 用各数值列均值填充——列中仍有 NaN 时无效（均值会传播 NaN）
DataFrame numericOnly = df.selectNumeric();  // 只保留 Numeric / Integer 列
```

### 机器学习预处理

```java
import com.yishape.lab.math.data.DataFrame;

// 对数值列做 Z-score 标准化（返回新 DataFrame）
DataFrame standardized = df.standardize();

// 对数值列做最小-最大归一化
DataFrame normalized = df.normalize();

// 随机打乱行（seed 参数当前未生效）并划分训练/测试集
DataFrame shuffled = df.shuffle(42L);
DataFrame[] parts = shuffled.trainTestSplit(0.8);  // 数组长度 2：train、test
```

## 性能特性

### 内存优化

- 列数据用 `ArrayList` 存储，支持动态扩展
- 数值列统一以 `Double` 存储，全链路保持一种表示
- `slice()` / `copy()` 复制选中的列；`sliceColumn` 共享 `Column` 引用——修改切片结果会影响原数据框

### 数据处理优化

- 类型推断对解析后的 CSV 记录做单次遍历（Apache Commons CSV）
- 列数据以装箱 `List<Object>` 存储；建议一次转成 `IMatrix`/`IVector`，避免逐单元格迭代
- `toMatrix()` 一次分配稠密 `double[][]`，按行主序填充

### 类型安全

- 向量/矩阵转换前校验 `ColumnType`
- 列长度不一致时抛出明确异常
- 缺失值统一为 `Double.NaN`，便于数值代码检测

## 注意事项

1. **数据类型**：五种列类型——`String`、`Numeric`（Double）、`Integer`、`Boolean`、`DateTime`
2. **CSV 格式**：确保文件格式正确、分隔符一致；文件按 UTF-8 读写
3. **内存使用**：大数据集注意内存——每列都持有完整 `List<Object>`
4. **索引范围**：切片和取列支持负索引（从末尾计数）
5. **矩阵转换**：`toMatrix()` 保留 `Numeric`/`Integer` 列，忽略其余列；仅当不存在数值列时抛异常
6. **异常处理**：文件操作和矩阵转换可能抛出 `IOException` / `IllegalStateException`
7. **缺失值**：空单元格和 `NA`/`NaN`/`null` 存为 `Double.NaN`；`dropNa` / `fillNa` / `fillNaWithMean` 针对这些值操作

## 与 pandas 功能对照

| 功能类别 | DataFrame | pandas | 说明 |
|----------|-----------|--------|------|
| **数据创建** | | | |
| 从 CSV 读取 | `DataFrame.readCsv(path, sep, header)` | `pd.read_csv(path, sep, header)` | 从 CSV 文件读取数据 |
| 创建空 DataFrame | `new DataFrame()` | `pd.DataFrame()` | 创建空数据框 |
| 从列列表创建 | `new DataFrame(columns)` | `pd.DataFrame(dict)` | 从列数据创建 |
| **数据访问** | | | |
| 获取形状 | `df.shape()` | `df.shape` | 获取数据框形状 |
| 获取列名 | `df.getColumnNames()` | `df.columns` | 获取列名列表 |
| 获取列 | `df.get(i)`, `df.getColumnByName(name)` | `df[col]`, `df[col_name]` | 获取指定列 |
| 检查是否为空 | `df.isEmpty()` | `df.empty` | 检查数据框是否为空 |
| **数据操作** | | | |
| 添加列 | `df.addColumn(column)` | `df[new_col] = values` | 添加新列 |
| 删除列 | `df.removeColumn(i)` | `del df[col]`, `df.drop(col)` | 删除指定列 |
| 列切片 | `df.sliceColumn(start, end)` | `df.iloc[:, start:end]` | 按列切片 |
| 行切片 | `df.slice(row_exp, null)` | `df.iloc[start:end, :]` | 按行切片 |
| 通用切片 | `df.slice(row_exp, col_exp)` | `df.iloc[row_slice, col_slice]` | 通用切片操作 |
| **数据类型转换** | | | |
| 转换为矩阵 | `df.toMatrix()` | `df.values`, `df.to_numpy()` | 将数值列转换为矩阵 |
| 列转向量 | `col.toVec()` | `df[col].values` | 将列转换为向量 |
| 列转字符串列表 | `col.toStringList()` | `df[col].astype(str).tolist()` | 将列转换为字符串列表 |
| **数据输出** | | | |
| 保存为 CSV | `df.toCsv(path)` | `df.to_csv(path)` | 保存为 CSV 文件 |
| **数据复制** | | | |
| 复制数据框 | `df.copy()` | `df.copy()` | 深拷贝数据框 |
| 清空数据框 | `df.clear()` | `df.drop(df.index, inplace=True)` | 清空所有数据 |
| **缺失值** | | | |
| 删除缺失行 | `df.dropNa()` | `df.dropna()` | 删除含缺失值的行 |
| 填充缺失值 | `df.fillNa(v)` | `df.fillna(v)` | 用常量填充缺失值 |

## 最佳实践

### 数据加载

1. **文件格式检查**：确保 CSV 格式正确、分隔符匹配
2. **编码处理**：文件保存为 UTF-8——`readCsv`/`toCsv` 固定使用 UTF-8，与平台字符集无关
3. **内存管理**：超大文件分批读取后合并

### 数据处理

1. **类型转换**：向量/矩阵转换做一次并复用结果
2. **切片优化**：用切片只保留需要的行列
3. **异常处理**：妥善处理文件操作的 `IOException` 和类型转换的 `IllegalStateException`

### 性能优化

1. **批量操作**：优先使用 `toMatrix()` / `toVectors()`，避免逐元素循环
2. **内存释放**：及时释放中间 `DataFrame` 引用
3. **数据类型选择**：数值列保持 `Numeric` 类型，确保可转矩阵

---

**数据框操作**——结构化数据处理的核心。

## 常见问题

### Q1: CSV 有中文表头或中文内容乱码？

`readCsv` 固定按 UTF-8 读取，与 JVM 默认字符集无关。若中文表头或内容乱码，
说明文件本身不是 UTF-8——请将文件重新保存为 UTF-8（以平台字符集保存的
旧文件需先转换编码）。

### Q2: `sliceColumn` 负索引是什么意思？

`-1` 表示倒数第一列，`-2` 表示倒数第二列：

```java
DataFrame df = DataFrame.readCsv("data.csv");
df.sliceColumn(0, -1);   // 第 0 列到倒数第 1 列（不含），即除最后一列外的所有列
df.sliceColumn(0, -2);   // 第 0 列到倒数第 2 列
df.getColumn(-1);        // 获取最后一列
```

### Q3: `toMatrix()` / `toVec()` 抛异常了，怎么回事？

`toMatrix()` 保留 `Numeric` 和 `Integer` 列，**忽略** `String` 列。仅当数据框**没有**任何数值列时才抛出 `IllegalStateException`。`toVec()` 在列本身不是数值类型时抛异常。

列类型混合时，显式筛选数值列：

```java
// 只取数值列，再转换
DataFrame numericDf = df.selectNumeric();
var matrix = numericDf.toMatrix();
```

### Q4: 训练模型时特征列顺序乱了？

用 `sliceColumn` 显式指定特征顺序，不要依赖 CSV 列顺序：

```java
// 显式取特征列（仅数值列，按原有顺序）
var features = df.sliceColumn(0, df.cols() - 1).toMatrix();
// 标签列单独取
var labels = df.getColumn(df.cols() - 1).toStringArray();
```

### Q5: 大 CSV 文件读取很慢？

- 只读需要的列：用 `getColumnByName` / `sliceColumn`，避免整个 `toMatrix()`
- 尽早用 `slice` 过滤行，让后续步骤处理更少数据
- 超大文件分块读取后合并

## 示例

可运行的分主题示例见
[`examples/DataFrame-Examples.md`](examples/DataFrame-Examples.md)——创建、
CSV 读写、访问与切片、类型转换、清洗流水线，以及机器学习数据准备。

## 相关文档

- [`examples/DataFrame-Examples.md`](examples/DataFrame-Examples.md) — 可运行的数据框示例
- [Vector-Operations.md](Vector-Operations.md) — `Column.toVec()` 返回的向量类型
- [Matrix-Operations.md](Matrix-Operations.md) — `DataFrame.toMatrix()` 返回的矩阵类型
- [Statistics-Operations.md](Statistics-Operations.md) — 基于列值的分布与检验
- [Machine-Learning.md](Machine-Learning.md) — 将 `DataFrame` 输出作为模型特征使用
