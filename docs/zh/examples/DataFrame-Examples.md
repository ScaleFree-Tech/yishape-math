# 数据框示例

[English](../../en/examples/DataFrame-Examples.md) | **简体中文**

`com.yishape.lab.math.data` 包中 `DataFrame` 门面的可运行示例——构建数据框、读取 CSV、切片、类型转换、数据清洗，以及机器学习特征准备。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [基础示例](#基础示例)
- [高级示例](#高级示例)
- [错误处理和调试示例](#错误处理和调试示例)
- [性能优化示例](#性能优化示例)
- [总结](#总结)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

本文档提供 `DataFrame` 类的详细使用示例，涵盖从基础操作到高级应用的各个方面。下面每个类都是可直接复制运行的完整程序。API 说明见
[`../DataFrame-Operations.md`](../DataFrame-Operations.md)。

## 快速上手

最小完整示例——构建两列数据框，查看形状，并读取数值列：

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataFrameExamplesQuickStart {
    public static void main(String[] args) {
        Column nameCol = new Column();
        nameCol.setName("name");
        nameCol.setColumnType(ColumnType.String);
        nameCol.setData(Arrays.asList("Alice", "Bob", "Carol"));

        Column ageCol = new Column();
        ageCol.setName("age");
        ageCol.setColumnType(ColumnType.Numeric);
        ageCol.setData(Arrays.asList(25.0, 30.0, 35.0));

        DataFrame df = new DataFrame(Arrays.asList(nameCol, ageCol));
        System.out.println("shape = " + Arrays.toString(df.shape()));  // [3, 2]
        System.out.println("平均年龄 = " + df.getColumnByName("age").toVec().meanValue());  // 30.0
    }
}
```

## 基础示例

### 示例 1：DataFrame 创建和基本操作

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataFrameBasicExample {
    public static void main(String[] args) {
        // 创建空 DataFrame
        DataFrame df = new DataFrame();

        // 添加字符串列
        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        // 添加数值列
        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0));
        df.addColumn(ageColumn);

        // 添加薪资列
        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(50000.0, 60000.0, 70000.0, 55000.0));
        df.addColumn(salaryColumn);

        // 显示 DataFrame 信息
        System.out.println("形状 = " + Arrays.toString(df.shape()));  // [4, 3]
        System.out.println("行数 = " + df.getRowCount());            // 4
        System.out.println("列数 = " + df.getColumnCount());         // 3
        System.out.println("列名 = " + df.getColumnNames());
        System.out.println("列类型 = " + df.getColumnTypes());
        System.out.println("是否为空 = " + df.isEmpty());            // false
        System.out.println(df);
    }
}
```

### 示例 2：从 CSV 文件读取数据

```java
import com.yishape.lab.math.data.DataFrame;

import java.io.IOException;
import java.util.Arrays;

public class CSVReadingExample {
    public static void main(String[] args) {
        try {
            // 从 CSV 文件读取数据。
            // 文件内容示例：
            // 表头: name,age,salary,department
            // 数据: Alice,25,50000,IT
            // 数据: Bob,30,60000,HR
            // 数据: Charlie,35,70000,Finance
            // 数据: David,28,55000,IT
            DataFrame df = DataFrame.readCsv("employees.csv", ",", true);

            System.out.println("形状 = " + Arrays.toString(df.shape()));
            System.out.println("列名 = " + df.getColumnNames());
            System.out.println("列类型 = " + df.getColumnTypes());
            System.out.println(df);

        } catch (IOException e) {
            System.err.println("读取 CSV 失败: " + e.getMessage());
        }
    }
}
```

### 示例 3：数据访问和列操作

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataAccessExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 获取列——按索引（负索引从末尾计数）或按名称
        Column nameColumn = df.get(0);
        Column ageColumn = df.getColumnByName("age");

        System.out.println("第 0 列 = " + nameColumn.getName());   // 列名 "name"
        System.out.println("年龄数据 = " + ageColumn.getData());

        // 添加新列
        Column departmentColumn = new Column();
        departmentColumn.setName("department");
        departmentColumn.setColumnType(ColumnType.String);
        departmentColumn.setData(Arrays.asList("IT", "HR", "Finance", "IT"));
        df.addColumn(departmentColumn);

        System.out.println("添加后的列名 = " + df.getColumnNames());

        // 删除列（负索引从末尾计数）
        Column removedColumn = df.removeColumn(-1);
        System.out.println("删除的列 = " + removedColumn.getName());  // 列名 "department"
        System.out.println("当前列数 = " + df.getColumnCount());      // 2
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0));
        df.addColumn(ageColumn);

        return df;
    }
}
```

### 示例 4：切片操作

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class SlicingExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 列切片
        DataFrame colSlice1 = df.sliceColumn(1, 3);     // 第 1..2 列
        DataFrame colSlice2 = df.sliceColumn(0, 4, 2);  // 第 0,2 列（步长 2）
        DataFrame colSlice3 = df.sliceColumn(-2);       // 最后两列

        System.out.println("列切片(1:3):\n" + colSlice1);
        System.out.println("列切片(0:4:2):\n" + colSlice2);
        System.out.println("列切片(-2:):\n" + colSlice3);

        // 通用切片
        DataFrame sliced1 = df.slice("1:3", "0:2");     // 行 1..2，列 0..1
        DataFrame sliced2 = df.slice("0:4:2", "1:3");  // 行 0,2，列 1..2
        DataFrame rowOnly = df.slice("1:3", null);      // 只进行行切片
        DataFrame colOnly = df.slice(null, "0:2");      // 只进行列切片

        System.out.println("行 1:3, 列 0:2:\n" + sliced1);
        System.out.println("行 0:4:2, 列 1:3:\n" + sliced2);
        System.out.println("行 1:3:\n" + rowOnly);
        System.out.println("列 0:2:\n" + colOnly);
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David", "Eve"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0, 32.0));
        df.addColumn(ageColumn);

        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(50000.0, 60000.0, 70000.0, 55000.0, 65000.0));
        df.addColumn(salaryColumn);

        Column deptColumn = new Column();
        deptColumn.setName("department");
        deptColumn.setColumnType(ColumnType.String);
        deptColumn.setData(Arrays.asList("IT", "HR", "Finance", "IT", "Marketing"));
        df.addColumn(deptColumn);

        return df;
    }
}
```

### 示例 5：数据类型转换

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;

import java.util.Arrays;
import java.util.List;

public class DataConversionExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 将数值列转换为矩阵（String 列被忽略）
        try {
            IMatrix<Double> matrix = df.toMatrix();
            System.out.println("矩阵:\n" + matrix);
            System.out.println("矩阵形状 = " + Arrays.toString(matrix.shape()));
        } catch (IllegalStateException e) {
            System.out.println("转换失败: " + e.getMessage());
            System.out.println("toMatrix() 至少需要一个数值列");
        }

        // 列数据转换
        Column ageColumn = df.getColumnByName("age");
        if (ageColumn != null) {
            IVector<Double> ageVector = ageColumn.toVec();
            System.out.println("年龄向量: " + ageVector);
            System.out.println("向量长度: " + ageVector.length());

            List<String> ageStrings = ageColumn.toStringList();
            System.out.println("年龄字符串列表: " + ageStrings);
        }

        // 字符串列转换
        Column nameColumn = df.getColumnByName("name");
        if (nameColumn != null) {
            List<String> nameStrings = nameColumn.toStringList();
            System.out.println("姓名列表: " + nameStrings);
        }
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        // 先加数值列（供 toMatrix() 使用）
        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0));
        df.addColumn(ageColumn);

        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(50000.0, 60000.0, 70000.0, 55000.0));
        df.addColumn(salaryColumn);

        Column experienceColumn = new Column();
        experienceColumn.setName("experience");
        experienceColumn.setColumnType(ColumnType.Numeric);
        experienceColumn.setData(Arrays.asList(2.0, 5.0, 8.0, 3.0));
        df.addColumn(experienceColumn);

        // 字符串列（toMatrix() 忽略）
        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        return df;
    }
}
```

### 示例 6：数据保存

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.io.IOException;
import java.util.Arrays;

public class DataSavingExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        try {
            // 保存为 CSV
            df.toCsv("output_data.csv");
            System.out.println("已保存到 output_data.csv");

            // 重新加载以验证
            DataFrame loadedDf = DataFrame.readCsv("output_data.csv", ",", true);
            System.out.println("重新加载:\n" + loadedDf);

        } catch (IOException e) {
            System.err.println("保存失败: " + e.getMessage());
        }
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0));
        df.addColumn(ageColumn);

        return df;
    }
}
```

## 高级示例

### 示例 7：数据预处理管道

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class DataPreprocessingPipeline {
    public static void main(String[] args) {
        try {
            // 1. 从 CSV 读取原始数据
            DataFrame rawData = DataFrame.readCsv("raw_data.csv", ",", true);
            System.out.println("原始形状 = " + Arrays.toString(rawData.shape()));
            System.out.println(rawData);

            // 2. 数据清洗——只保留前 10 行
            DataFrame cleaned = rawData.slice("0:10", null);
            System.out.println("清洗后形状 = " + Arrays.toString(cleaned.shape()));

            // 3. 特征选择——只保留数值列
            DataFrame numericOnly = cleaned.selectNumeric();
            System.out.println("数值列:\n" + numericOnly);

            // 4. 转换为矩阵以便进一步处理
            IMatrix<Double> matrix = numericOnly.toMatrix();
            System.out.println("特征矩阵形状 = " + Arrays.toString(matrix.shape()));

            // 5. 标准化——先中心化，再按列归一化
            IMatrix<Double> centered = matrix.center();
            IMatrix<Double> standardized = centered.normalizeColumns();
            System.out.println("标准化后的矩阵:\n" + standardized);

            // 6. 此时可将标准化矩阵写回 DataFrame / CSV，
            //    或直接送入模型。

        } catch (IOException e) {
            System.err.println("处理失败: " + e.getMessage());
        }
    }
}
```

### 示例 8：数据分析和统计

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IVector;

import java.util.Arrays;

public class DataAnalysisExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 基本统计
        System.out.println("=== 基本统计 ===");
        System.out.println("形状 = " + Arrays.toString(df.shape()));
        System.out.println("列名 = " + df.getColumnNames());
        System.out.println("列类型 = " + df.getColumnTypes());

        // 各数值列统计
        System.out.println("\n=== 数值列统计 ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            if (col.getColumnType() == ColumnType.Numeric) {
                System.out.println("\n列 " + col.getName() + ":");

                IVector<Double> vector = col.toVec();
                System.out.println("  均值     = " + vector.meanValue());
                System.out.println("  标准差   = " + vector.stdValue());
                System.out.println("  方差     = " + vector.varValue());
                System.out.println("  最小值   = " + vector.minValue());
                System.out.println("  最大值   = " + vector.maxValue());
                System.out.println("  总和     = " + vector.sumValue());
                System.out.println("  中位数   = " + vector.median());
            }
        }

        // 切片分析
        System.out.println("\n=== 切片分析 ===");
        DataFrame youngPeople = df.slice("0:2", null);   // 前两行
        System.out.println("年轻人群:\n" + youngPeople);

        DataFrame highSalary = df.slice("2:4", null);    // 第 3-4 行
        System.out.println("高薪人群:\n" + highSalary);
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David", "Eve"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0, 32.0));
        df.addColumn(ageColumn);

        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(50000.0, 60000.0, 70000.0, 55000.0, 65000.0));
        df.addColumn(salaryColumn);

        Column expColumn = new Column();
        expColumn.setName("experience");
        expColumn.setColumnType(ColumnType.Numeric);
        expColumn.setData(Arrays.asList(2.0, 5.0, 8.0, 3.0, 6.0));
        df.addColumn(expColumn);

        return df;
    }
}
```

### 示例 9：机器学习数据准备

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class MLDataPreparationExample {
    public static void main(String[] args) {
        try {
            // 读取原始数据
            DataFrame rawData = DataFrame.readCsv("ml_data.csv", ",", true);
            System.out.println("原始形状 = " + Arrays.toString(rawData.shape()));

            // 分离特征和标签
            DataFrame features = rawData.slice(null, "0:-1");  // 除最后一列外的所有列
            DataFrame labels = rawData.slice(null, "-1:");     // 最后一列

            System.out.println("特征形状 = " + Arrays.toString(features.shape()));
            System.out.println("标签形状 = " + Arrays.toString(labels.shape()));

            // 将特征转换为矩阵
            IMatrix<Double> featureMatrix = features.toMatrix();
            System.out.println("特征矩阵形状 = " + Arrays.toString(featureMatrix.shape()));

            // 预处理——先中心化，再按列归一化
            IMatrix<Double> centeredFeatures = featureMatrix.center();
            IMatrix<Double> normalizedFeatures = centeredFeatures.normalizeColumns();

            System.out.println("中心化后:\n" + centeredFeatures);
            System.out.println("归一化后:\n" + normalizedFeatures);

            // 归一化特征的协方差矩阵
            IMatrix<Double> covMatrix = normalizedFeatures.covariance();
            System.out.println("协方差矩阵:\n" + covMatrix);

            // 特征选择（如 PCA）可在此通过 ML.dr.pca() 进行

            System.out.println("预处理完成——特征矩阵已就绪");

        } catch (IOException e) {
            System.err.println("准备失败: " + e.getMessage());
        }
    }
}
```

### 示例 10：数据验证和清理

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataValidationExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 数据验证
        System.out.println("=== 数据验证 ===");
        System.out.println("形状 = " + Arrays.toString(df.shape()));
        System.out.println("列数 = " + df.getColumnCount());
        System.out.println("行数 = " + df.getRowCount());

        // 检查列长度一致性
        boolean isConsistent = true;
        int expectedRows = df.getRowCount();
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            if (col.getData().size() != expectedRows) {
                System.out.println("警告: 列 " + col.getName() + " 长度不一致");
                isConsistent = false;
            }
        }
        if (isConsistent) {
            System.out.println("所有列长度一致");
        }

        // 数据类型检查
        System.out.println("\n=== 数据类型 ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("列 " + col.getName() + ": " + col.getColumnType());
        }

        // 数据清理——只保留前 3 行
        System.out.println("\n=== 数据清理 ===");
        DataFrame cleaned = df.slice("0:3", null);
        System.out.println("清理后:\n" + cleaned);

        // 数据复制
        DataFrame dfCopy = df.copy();
        System.out.println("副本:\n" + dfCopy);

        // 清空数据
        df.clear();
        System.out.println("清空后是否为空 = " + df.isEmpty());  // true
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0));
        df.addColumn(ageColumn);

        return df;
    }
}
```

### 示例 11：批量数据处理

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class BatchProcessingExample {
    public static void main(String[] args) {
        // 创建多个 DataFrame 进行批量处理
        DataFrame[] dataFrames = new DataFrame[5];
        for (int i = 0; i < dataFrames.length; i++) {
            dataFrames[i] = createSampleDataFrame(i);
        }

        // 批量统计
        System.out.println("=== 批量统计 ===");
        for (int i = 0; i < dataFrames.length; i++) {
            DataFrame df = dataFrames[i];
            System.out.println("DataFrame " + i + " 形状 = " + Arrays.toString(df.shape()));

            for (int j = 0; j < df.getColumnCount(); j++) {
                Column col = df.get(j);
                if (col.getColumnType() == ColumnType.Numeric) {
                    IVector<Double> vector = col.toVec();
                    System.out.println("  列 " + col.getName() + " 均值 = " + vector.meanValue());
                }
            }
        }

        // 批量转换
        System.out.println("\n=== 批量转换 ===");
        List<IMatrix<Double>> matrices = new ArrayList<>();
        for (int i = 0; i < dataFrames.length; i++) {
            try {
                matrices.add(dataFrames[i].toMatrix());
                System.out.println("DataFrame " + i + " 转换成功");
            } catch (IllegalStateException e) {
                System.out.println("DataFrame " + i + " 转换失败: " + e.getMessage());
            }
        }

        // 批量保存
        System.out.println("\n=== 批量保存 ===");
        for (int i = 0; i < dataFrames.length; i++) {
            try {
                dataFrames[i].toCsv("batch_data_" + i + ".csv");
                System.out.println("DataFrame " + i + " 保存成功");
            } catch (IOException e) {
                System.err.println("DataFrame " + i + " 保存失败: " + e.getMessage());
            }
        }
    }

    private static DataFrame createSampleDataFrame(int index) {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice" + index, "Bob" + index, "Charlie" + index));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0 + index, 30.0 + index, 35.0 + index));
        df.addColumn(ageColumn);

        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(
                50000.0 + index * 1000, 60000.0 + index * 1000, 70000.0 + index * 1000));
        df.addColumn(salaryColumn);

        return df;
    }
}
```

## 错误处理和调试示例

### 示例 12：异常处理

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class ExceptionHandlingExample {
    public static void main(String[] args) {
        // 文件读取
        try {
            DataFrame df = DataFrame.readCsv("nonexistent.csv", ",", true);
        } catch (IOException e) {
            System.err.println("文件读取失败: " + e.getMessage());
        }

        // 矩阵转换——toMatrix() 至少需要一个数值列
        DataFrame stringOnly = createStringOnlyDataFrame();
        try {
            IMatrix<Double> matrix = stringOnly.toMatrix();
        } catch (IllegalStateException e) {
            System.err.println("矩阵转换失败: " + e.getMessage());
            System.out.println("toMatrix() 至少需要一个数值列");
        }

        // 索引越界
        try {
            Column col = stringOnly.get(10);  // 这里只有 1 列
        } catch (IndexOutOfBoundsException e) {
            System.err.println("索引越界: " + e.getMessage());
        }

        // 非法步长——step 必须大于 0
        try {
            stringOnly.sliceColumn(0, 1, 0);
        } catch (IllegalArgumentException e) {
            System.err.println("参数无效: " + e.getMessage());
        }
    }

    private static DataFrame createStringOnlyDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie"));
        df.addColumn(nameColumn);

        return df;
    }
}
```

注意：`sliceColumn(start, end)` 在 `start >= end` 时返回空数据框，**不会**抛异常。
只有非正的 `step` 会被拒绝。

### 示例 13：数据验证和调试

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataValidationDebuggingExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // 数据完整性
        System.out.println("=== 完整性 ===");
        System.out.println("是否为空 = " + df.isEmpty());
        System.out.println("行数 = " + df.getRowCount());
        System.out.println("列数 = " + df.getColumnCount());

        // 列长度检查
        System.out.println("\n=== 列长度 ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("列 " + col.getName() + " 长度 = " + col.getData().size());
        }

        // 数据类型验证
        System.out.println("\n=== 数据类型 ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("列 " + col.getName() + " 类型 = " + col.getColumnType());

            // 数值列存储 Number 元素（CSV 解析后为 Double）
            if (col.getColumnType() == ColumnType.Numeric) {
                boolean allNumeric = true;
                for (Object value : col.getData()) {
                    if (!(value instanceof Number)) {
                        allNumeric = false;
                        break;
                    }
                }
                System.out.println("  所有值都是数值: " + allNumeric);
            }
        }

        // 切片验证
        System.out.println("\n=== 切片 ===");
        try {
            DataFrame sliced = df.slice("0:2", "0:2");
            System.out.println("切片成功，形状 = " + Arrays.toString(sliced.shape()));
        } catch (Exception e) {
            System.err.println("切片失败: " + e.getMessage());
        }
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie"));
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0));
        df.addColumn(ageColumn);

        return df;
    }
}
```

## 性能优化示例

### 示例 14：内存优化

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class MemoryOptimizationExample {
    public static void main(String[] args) {
        DataFrame df = createLargeDataFrame();

        // 不好的做法——链式切片每次分配一个中间数据框
        DataFrame temp1 = df.slice("0:100", null);
        DataFrame temp2 = temp1.slice(null, "0:2");
        DataFrame temp3 = temp2.slice("0:50", null);
        DataFrame result1 = temp3.slice(null, "0:1");

        // 好的做法——一次切片表达完整范围
        DataFrame result2 = df.slice("0:50", "0:1");

        // 及时释放中间引用
        temp1 = null;
        temp2 = null;
        temp3 = null;

        System.out.println("链式结果形状 = " + Arrays.toString(result1.shape()));
        System.out.println("直接结果形状 = " + Arrays.toString(result2.shape()));
    }

    private static DataFrame createLargeDataFrame() {
        DataFrame df = new DataFrame();

        List<Object> names = new ArrayList<>();
        List<Object> ages = new ArrayList<>();
        List<Object> salaries = new ArrayList<>();

        for (int i = 0; i < 1000; i++) {
            names.add("Person" + i);
            ages.add(20.0 + i % 50);
            salaries.add(30000.0 + i * 100);
        }

        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(names);
        df.addColumn(nameColumn);

        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(ages);
        df.addColumn(ageColumn);

        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(salaries);
        df.addColumn(salaryColumn);

        return df;
    }
}
```

## 总结

这些示例覆盖了 `DataFrame` 从基础到高级流水线的用法。实际使用时：

1. **优先单次切片**——避免分配大量临时数据框
2. **注意列类型**——只有 `Numeric`/`Integer` 列参与 `toMatrix()` / `toVec()`
3. **处理异常**——文件操作的 `IOException`，类型转换的 `IllegalStateException`
4. **释放引用**——用完中间数据框后及时释放
5. **验证数据**——训练前检查长度、类型和缺失值
6. **能批则批**——`toMatrix()` / `toVectors()` 优于逐元素循环

---

**数据框示例**——从基础到流水线，掌握结构化数据处理的实用技能。

## 示例

这些代码是主题指南
[`../DataFrame-Operations.md`](../DataFrame-Operations.md) 的示例配套。
下面每个类都是可直接复制运行的完整程序。

## 相关文档

- [`../DataFrame-Operations.md`](../DataFrame-Operations.md) — 数据框 API 指南（`DataFrame`、`Column`、`ColumnType`）
- [Matrix-Examples.md](Matrix-Examples.md) — 矩阵示例（`toMatrix()` 返回的 `IMatrix`）
- [Vector-Examples.md](Vector-Examples.md) — 向量示例（`toVec()` 返回的 `IVector`）
- [Statistics-Examples.md](Statistics-Examples.md) — 基于列值的统计检验
- [Machine-Learning-Examples.md](Machine-Learning-Examples.md) — 在准备好的特征上训练模型
