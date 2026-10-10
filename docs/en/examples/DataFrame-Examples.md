# DataFrame Examples

**English** | [简体中文](../../zh/examples/DataFrame-Examples.md)

Runnable examples for the `DataFrame` facade in `com.yishape.lab.math.data` —
build frames, read CSV, slice, convert types, clean data, and prepare features
for machine learning.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Basic Examples](#basic-examples)
- [Advanced Examples](#advanced-examples)
- [Error Handling and Debugging Examples](#error-handling-and-debugging-examples)
- [Performance Optimization Examples](#performance-optimization-examples)
- [Summary](#summary)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

This document provides detailed usage examples for the `DataFrame` class,
covering everything from basic operations to advanced applications. Each class
below is a complete program you can copy and run. For the API reference, see
[`../DataFrame-Operations.md`](../DataFrame-Operations.md).

## Quick Start

The smallest complete example — build a two-column frame, inspect its shape,
and read a numeric column:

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
        System.out.println("mean age = " + df.getColumnByName("age").toVec().meanValue());  // 30.0
    }
}
```

## Basic Examples

### Example 1: DataFrame Creation and Basic Operations

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataFrameBasicExample {
    public static void main(String[] args) {
        // Create empty DataFrame
        DataFrame df = new DataFrame();

        // Add string column
        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        // Add numeric column
        Column ageColumn = new Column();
        ageColumn.setName("age");
        ageColumn.setColumnType(ColumnType.Numeric);
        ageColumn.setData(Arrays.asList(25.0, 30.0, 35.0, 28.0));
        df.addColumn(ageColumn);

        // Add salary column
        Column salaryColumn = new Column();
        salaryColumn.setName("salary");
        salaryColumn.setColumnType(ColumnType.Numeric);
        salaryColumn.setData(Arrays.asList(50000.0, 60000.0, 70000.0, 55000.0));
        df.addColumn(salaryColumn);

        // Display DataFrame information
        System.out.println("shape = " + Arrays.toString(df.shape()));  // [4, 3]
        System.out.println("rows = " + df.getRowCount());              // 4
        System.out.println("cols = " + df.getColumnCount());           // 3
        System.out.println("names = " + df.getColumnNames());
        System.out.println("types = " + df.getColumnTypes());
        System.out.println("empty = " + df.isEmpty());                 // false
        System.out.println(df);
    }
}
```

### Example 2: Reading Data from CSV Files

```java
import com.yishape.lab.math.data.DataFrame;

import java.io.IOException;
import java.util.Arrays;

public class CSVReadingExample {
    public static void main(String[] args) {
        try {
            // Read data from a CSV file.
            // Example file content:
            // name,age,salary,department
            // Alice,25,50000,IT
            // Bob,30,60000,HR
            // Charlie,35,70000,Finance
            // David,28,55000,IT
            DataFrame df = DataFrame.readCsv("employees.csv", ",", true);

            System.out.println("shape = " + Arrays.toString(df.shape()));
            System.out.println("names = " + df.getColumnNames());
            System.out.println("types = " + df.getColumnTypes());
            System.out.println(df);

        } catch (IOException e) {
            System.err.println("Failed to read CSV: " + e.getMessage());
        }
    }
}
```

### Example 3: Data Access and Column Operations

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataAccessExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // Get columns — by index (negative counts from the end) or by name
        Column nameColumn = df.get(0);
        Column ageColumn = df.getColumnByName("age");

        System.out.println("column 0 = " + nameColumn.getName());       // name
        System.out.println("age data = " + ageColumn.getData());

        // Add a new column
        Column departmentColumn = new Column();
        departmentColumn.setName("department");
        departmentColumn.setColumnType(ColumnType.String);
        departmentColumn.setData(Arrays.asList("IT", "HR", "Finance", "IT"));
        df.addColumn(departmentColumn);

        System.out.println("names after add = " + df.getColumnNames());

        // Remove a column (negative index = from the end)
        Column removedColumn = df.removeColumn(-1);
        System.out.println("removed = " + removedColumn.getName());     // department
        System.out.println("cols now = " + df.getColumnCount());        // 2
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

### Example 4: Slicing Operations

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class SlicingExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // Column slicing
        DataFrame colSlice1 = df.sliceColumn(1, 3);     // columns 1..2
        DataFrame colSlice2 = df.sliceColumn(0, 4, 2);  // columns 0,2 (step 2)
        DataFrame colSlice3 = df.sliceColumn(-2);       // last two columns

        System.out.println("colSlice(1:3):\n" + colSlice1);
        System.out.println("colSlice(0:4:2):\n" + colSlice2);
        System.out.println("colSlice(-2:):\n" + colSlice3);

        // General slicing
        DataFrame sliced1 = df.slice("1:3", "0:2");     // rows 1..2, cols 0..1
        DataFrame sliced2 = df.slice("0:4:2", "1:3");  // rows 0,2, cols 1..2
        DataFrame rowOnly = df.slice("1:3", null);      // row slicing only
        DataFrame colOnly = df.slice(null, "0:2");      // column slicing only

        System.out.println("rows 1:3, cols 0:2:\n" + sliced1);
        System.out.println("rows 0:4:2, cols 1:3:\n" + sliced2);
        System.out.println("rows 1:3:\n" + rowOnly);
        System.out.println("cols 0:2:\n" + colOnly);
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

### Example 5: Data Type Conversion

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

        // Convert numeric columns to a matrix (String columns are ignored)
        try {
            IMatrix<Double> matrix = df.toMatrix();
            System.out.println("matrix:\n" + matrix);
            System.out.println("matrix shape = " + Arrays.toString(matrix.shape()));
        } catch (IllegalStateException e) {
            System.out.println("conversion failed: " + e.getMessage());
            System.out.println("toMatrix() needs at least one numeric column");
        }

        // Column data conversion
        Column ageColumn = df.getColumnByName("age");
        if (ageColumn != null) {
            IVector<Double> ageVector = ageColumn.toVec();
            System.out.println("age vector: " + ageVector);
            System.out.println("age length: " + ageVector.length());

            List<String> ageStrings = ageColumn.toStringList();
            System.out.println("age as strings: " + ageStrings);
        }

        // String column conversion
        Column nameColumn = df.getColumnByName("name");
        if (nameColumn != null) {
            List<String> nameStrings = nameColumn.toStringList();
            System.out.println("names: " + nameStrings);
        }
    }

    private static DataFrame createSampleDataFrame() {
        DataFrame df = new DataFrame();

        // Numeric columns first (they feed toMatrix())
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

        // String column (ignored by toMatrix())
        Column nameColumn = new Column();
        nameColumn.setName("name");
        nameColumn.setColumnType(ColumnType.String);
        nameColumn.setData(Arrays.asList("Alice", "Bob", "Charlie", "David"));
        df.addColumn(nameColumn);

        return df;
    }
}
```

### Example 6: Data Saving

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
            // Save to CSV
            df.toCsv("output_data.csv");
            System.out.println("saved to output_data.csv");

            // Verify by loading it back
            DataFrame loadedDf = DataFrame.readCsv("output_data.csv", ",", true);
            System.out.println("loaded:\n" + loadedDf);

        } catch (IOException e) {
            System.err.println("failed to save: " + e.getMessage());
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

## Advanced Examples

### Example 7: Data Preprocessing Pipeline

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class DataPreprocessingPipeline {
    public static void main(String[] args) {
        try {
            // 1. Read raw data from CSV
            DataFrame rawData = DataFrame.readCsv("raw_data.csv", ",", true);
            System.out.println("raw shape = " + Arrays.toString(rawData.shape()));
            System.out.println(rawData);

            // 2. Data cleaning — keep the first 10 rows
            DataFrame cleaned = rawData.slice("0:10", null);
            System.out.println("cleaned shape = " + Arrays.toString(cleaned.shape()));

            // 3. Feature selection — keep only numeric columns
            DataFrame numericOnly = cleaned.selectNumeric();
            System.out.println("numeric columns:\n" + numericOnly);

            // 4. Convert to a matrix for further processing
            IMatrix<Double> matrix = numericOnly.toMatrix();
            System.out.println("feature matrix shape = " + Arrays.toString(matrix.shape()));

            // 5. Standardize — center, then normalize each column
            IMatrix<Double> centered = matrix.center();
            IMatrix<Double> standardized = centered.normalizeColumns();
            System.out.println("standardized matrix:\n" + standardized);

            // 6. At this point the standardized matrix can be written back to
            //    a DataFrame / CSV, or passed straight to a model.

        } catch (IOException e) {
            System.err.println("processing failed: " + e.getMessage());
        }
    }
}
```

### Example 8: Data Analysis and Statistics

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IVector;

import java.util.Arrays;

public class DataAnalysisExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // Basic statistics
        System.out.println("=== basic statistics ===");
        System.out.println("shape = " + Arrays.toString(df.shape()));
        System.out.println("names = " + df.getColumnNames());
        System.out.println("types = " + df.getColumnTypes());

        // Per-numeric-column statistics
        System.out.println("\n=== numeric column statistics ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            if (col.getColumnType() == ColumnType.Numeric) {
                System.out.println("\ncolumn " + col.getName() + ":");

                IVector<Double> vector = col.toVec();
                System.out.println("  mean     = " + vector.meanValue());
                System.out.println("  std      = " + vector.stdValue());
                System.out.println("  variance = " + vector.varValue());
                System.out.println("  min      = " + vector.minValue());
                System.out.println("  max      = " + vector.maxValue());
                System.out.println("  sum      = " + vector.sumValue());
                System.out.println("  median   = " + vector.median());
            }
        }

        // Data slicing analysis
        System.out.println("\n=== slicing analysis ===");
        DataFrame youngPeople = df.slice("0:2", null);   // first two rows
        System.out.println("young people:\n" + youngPeople);

        DataFrame highSalary = df.slice("2:4", null);    // rows 3-4
        System.out.println("high salary:\n" + highSalary);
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

### Example 9: Machine Learning Data Preparation

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class MLDataPreparationExample {
    public static void main(String[] args) {
        try {
            // Read raw data
            DataFrame rawData = DataFrame.readCsv("ml_data.csv", ",", true);
            System.out.println("raw shape = " + Arrays.toString(rawData.shape()));

            // Separate features and labels
            DataFrame features = rawData.slice(null, "0:-1");  // all but the last column
            DataFrame labels = rawData.slice(null, "-1:");     // the last column

            System.out.println("features shape = " + Arrays.toString(features.shape()));
            System.out.println("labels shape = " + Arrays.toString(labels.shape()));

            // Convert features to a matrix
            IMatrix<Double> featureMatrix = features.toMatrix();
            System.out.println("feature matrix shape = " + Arrays.toString(featureMatrix.shape()));

            // Preprocess — center, then normalize each column
            IMatrix<Double> centeredFeatures = featureMatrix.center();
            IMatrix<Double> normalizedFeatures = centeredFeatures.normalizeColumns();

            System.out.println("centered:\n" + centeredFeatures);
            System.out.println("normalized:\n" + normalizedFeatures);

            // Covariance matrix over the normalized features
            IMatrix<Double> covMatrix = normalizedFeatures.covariance();
            System.out.println("covariance:\n" + covMatrix);

            // Feature selection (e.g. PCA) can run here via ML.dr.pca()

            System.out.println("preprocessing complete — feature matrix ready");

        } catch (IOException e) {
            System.err.println("preparation failed: " + e.getMessage());
        }
    }
}
```

### Example 10: Data Validation and Cleaning

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataValidationExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // Data validation
        System.out.println("=== data validation ===");
        System.out.println("shape = " + Arrays.toString(df.shape()));
        System.out.println("cols = " + df.getColumnCount());
        System.out.println("rows = " + df.getRowCount());

        // Check column length consistency
        boolean isConsistent = true;
        int expectedRows = df.getRowCount();
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            if (col.getData().size() != expectedRows) {
                System.out.println("warning: column " + col.getName() + " has inconsistent length");
                isConsistent = false;
            }
        }
        if (isConsistent) {
            System.out.println("all column lengths match");
        }

        // Data type check
        System.out.println("\n=== data types ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("column " + col.getName() + ": " + col.getColumnType());
        }

        // Data cleaning — keep the first 3 rows
        System.out.println("\n=== data cleaning ===");
        DataFrame cleaned = df.slice("0:3", null);
        System.out.println("cleaned:\n" + cleaned);

        // Data copying
        DataFrame dfCopy = df.copy();
        System.out.println("copy:\n" + dfCopy);

        // Clear data
        df.clear();
        System.out.println("empty after clear = " + df.isEmpty());  // true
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

### Example 11: Batch Data Processing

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
        // Create several DataFrames for batch processing
        DataFrame[] dataFrames = new DataFrame[5];
        for (int i = 0; i < dataFrames.length; i++) {
            dataFrames[i] = createSampleDataFrame(i);
        }

        // Batch statistics
        System.out.println("=== batch statistics ===");
        for (int i = 0; i < dataFrames.length; i++) {
            DataFrame df = dataFrames[i];
            System.out.println("DataFrame " + i + " shape = " + Arrays.toString(df.shape()));

            for (int j = 0; j < df.getColumnCount(); j++) {
                Column col = df.get(j);
                if (col.getColumnType() == ColumnType.Numeric) {
                    IVector<Double> vector = col.toVec();
                    System.out.println("  column " + col.getName() + " mean = " + vector.meanValue());
                }
            }
        }

        // Batch conversion
        System.out.println("\n=== batch conversion ===");
        List<IMatrix<Double>> matrices = new ArrayList<>();
        for (int i = 0; i < dataFrames.length; i++) {
            try {
                matrices.add(dataFrames[i].toMatrix());
                System.out.println("DataFrame " + i + " converted");
            } catch (IllegalStateException e) {
                System.out.println("DataFrame " + i + " conversion failed: " + e.getMessage());
            }
        }

        // Batch saving
        System.out.println("\n=== batch saving ===");
        for (int i = 0; i < dataFrames.length; i++) {
            try {
                dataFrames[i].toCsv("batch_data_" + i + ".csv");
                System.out.println("DataFrame " + i + " saved");
            } catch (IOException e) {
                System.err.println("DataFrame " + i + " save failed: " + e.getMessage());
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

## Error Handling and Debugging Examples

### Example 12: Exception Handling

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.io.IOException;
import java.util.Arrays;

public class ExceptionHandlingExample {
    public static void main(String[] args) {
        // File reading
        try {
            DataFrame df = DataFrame.readCsv("nonexistent.csv", ",", true);
        } catch (IOException e) {
            System.err.println("file read failed: " + e.getMessage());
        }

        // Matrix conversion — toMatrix() needs at least one numeric column
        DataFrame stringOnly = createStringOnlyDataFrame();
        try {
            IMatrix<Double> matrix = stringOnly.toMatrix();
        } catch (IllegalStateException e) {
            System.err.println("matrix conversion failed: " + e.getMessage());
            System.out.println("toMatrix() needs at least one numeric column");
        }

        // Index out of bounds
        try {
            Column col = stringOnly.get(10);  // only 1 column here
        } catch (IndexOutOfBoundsException e) {
            System.err.println("index out of bounds: " + e.getMessage());
        }

        // Invalid step — step must be > 0
        try {
            stringOnly.sliceColumn(0, 1, 0);
        } catch (IllegalArgumentException e) {
            System.err.println("invalid argument: " + e.getMessage());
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

Note: `sliceColumn(start, end)` with `start >= end` returns an empty frame —
it does **not** throw. Only a non-positive `step` is rejected.

### Example 13: Data Validation and Debugging

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.Arrays;

public class DataValidationDebuggingExample {
    public static void main(String[] args) {
        DataFrame df = createSampleDataFrame();

        // Data integrity
        System.out.println("=== integrity ===");
        System.out.println("empty = " + df.isEmpty());
        System.out.println("rows = " + df.getRowCount());
        System.out.println("cols = " + df.getColumnCount());

        // Column length check
        System.out.println("\n=== column lengths ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("column " + col.getName() + " length = " + col.getData().size());
        }

        // Data type validation
        System.out.println("\n=== data types ===");
        for (int i = 0; i < df.getColumnCount(); i++) {
            Column col = df.get(i);
            System.out.println("column " + col.getName() + " type = " + col.getColumnType());

            // Numeric columns store Number elements (Double after CSV parsing)
            if (col.getColumnType() == ColumnType.Numeric) {
                boolean allNumeric = true;
                for (Object value : col.getData()) {
                    if (!(value instanceof Number)) {
                        allNumeric = false;
                        break;
                    }
                }
                System.out.println("  all values are numbers: " + allNumeric);
            }
        }

        // Slicing operation check
        System.out.println("\n=== slicing ===");
        try {
            DataFrame sliced = df.slice("0:2", "0:2");
            System.out.println("slice ok, shape = " + Arrays.toString(sliced.shape()));
        } catch (Exception e) {
            System.err.println("slice failed: " + e.getMessage());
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

## Performance Optimization Examples

### Example 14: Memory Optimization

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

        // Bad practice — chained slices allocate one intermediate frame each
        DataFrame temp1 = df.slice("0:100", null);
        DataFrame temp2 = temp1.slice(null, "0:2");
        DataFrame temp3 = temp2.slice("0:50", null);
        DataFrame result1 = temp3.slice(null, "0:1");

        // Good practice — one slice expresses the whole range
        DataFrame result2 = df.slice("0:50", "0:1");

        // Release intermediates promptly
        temp1 = null;
        temp2 = null;
        temp3 = null;

        System.out.println("chained result shape = " + Arrays.toString(result1.shape()));
        System.out.println("direct result shape  = " + Arrays.toString(result2.shape()));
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

## Summary

These examples cover `DataFrame` from basics to advanced pipelines. In real
use:

1. **Prefer one slice over a chain** — avoid allocating many temporary frames
2. **Watch column types** — only `Numeric`/`Integer` columns feed `toMatrix()` / `toVec()`
3. **Handle exceptions** — `IOException` on file ops, `IllegalStateException` on type conversion
4. **Release references** — drop intermediate frames as soon as you are done
5. **Validate data** — check lengths, types, and missing values before training
6. **Batch when you can** — `toMatrix()` / `toVectors()` beat per-element loops

---

**DataFrame examples** — from basics to pipelines, the working knowledge for
structured data processing.

## Examples

These snippets are the example companion to the topic guide
[`../DataFrame-Operations.md`](../DataFrame-Operations.md). Each class below is
a complete program you can copy and run.

## See Also

- [`../DataFrame-Operations.md`](../DataFrame-Operations.md) — DataFrame API guide (`DataFrame`, `Column`, `ColumnType`)
- [Matrix-Examples.md](Matrix-Examples.md) — matrix examples (`IMatrix` returned by `toMatrix()`)
- [Vector-Examples.md](Vector-Examples.md) — vector examples (`IVector` returned by `toVec()`)
- [Statistics-Examples.md](Statistics-Examples.md) — statistical tests over column values
- [Machine-Learning-Examples.md](Machine-Learning-Examples.md) — training models on prepared features
