# DataFrame Operations

**English** | [简体中文](../zh/DataFrame-Operations.md)

Create and manipulate structured tabular data through the `DataFrame` facade
in `com.yishape.lab.math.data` — CSV I/O, typed columns, NumPy-style slicing,
and `IMatrix` interconversion.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
- [Main Features](#main-features)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Pandas Functionality Comparison](#pandas-functionality-comparison)
- [Best Practices](#best-practices)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The `DataFrame` class provides pandas-like functionality for handling
structured data: reading from CSV, row/column slicing, type conversion, and
interconversion with `IMatrix`. Columns are typed via `ColumnType` and carry
their own name, type, and data list, so a frame stays self-describing through
the pipeline.

## Quick Start

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IMatrix;

import java.util.Arrays;
import java.util.List;

public class DataFrameQuickStart {
    public static void main(String[] args) {
        // Build a DataFrame from columns. Column has a default constructor;
        // setName / setColumnType / setData are void setters (not fluent).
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

        // Inspect — toString() prints the first 5 rows
        System.out.println("shape = " + Arrays.toString(df.shape()));  // [3, 2]
        System.out.println(df);

        // Statistics over numeric columns (count/mean/std/min/q1/median/q3/max)
        IMatrix<Double> stats = df.describe();
        System.out.println(stats);
        System.out.println("stats rows: " + df.describeIndex());
        System.out.println("stats cols: " + df.describeColumns());

        // Column access by name or index (negative index counts from the end)
        System.out.println(df.getColumnByName("age").toVec());
        System.out.println(df.get(-1).getName());  // age

        // Or read from CSV (path, separator, hasHeader)
        // DataFrame csv = DataFrame.readCsv("data.csv", ",", true);
    }
}
```

## Core Classes

### DataFrame Class

`DataFrame` is the core class for tabular operations. `Column` represents one
column of the frame. The `ColumnType` enum defines the column's logical type:

| `ColumnType` | Meaning |
|--------------|---------|
| `String` | text values |
| `Numeric` | floating-point values (stored as `Double`) |
| `Integer` | integer values |
| `Boolean` | boolean values |
| `DateTime` | date-time values |

`Numeric` and `Integer` are both treated as numeric by `ColumnType.isNumeric()`
and participate in `toMatrix()`, `toVec()`, and `describe()`.

## Main Features

### DataFrame Creation

#### Constructors

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;
import com.yishape.lab.math.data.DataFrame;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

// Default constructor
DataFrame df1 = new DataFrame();

// Constructor with a column list. Column has only a default constructor;
// configure it with setName / setColumnType / setData.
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

#### Reading from CSV Files

```java
import com.yishape.lab.math.data.DataFrame;

// Read data from a CSV file: path, separator, hasHeader
DataFrame df = DataFrame.readCsv("data.csv", ",", true);

// Convenience overload — comma separator, header row present
DataFrame df2 = DataFrame.readCsv("data.csv");

// Example CSV file content:
// name,age,salary
// Alice,25,50000
// Bob,30,60000
// Charlie,35,70000
```

Numeric cells become `Double`, `true`/`false` become `Boolean`, and empty
cells or `NA`/`NaN`/`null` become missing values (`Double.NaN`).

### Data Access and Manipulation

#### Basic Properties

```java
import com.yishape.lab.math.data.ColumnType;

import java.util.List;

// Get shape
int[] shape = df.shape();                    // [rowCount, columnCount]
int rowCount = df.getRowCount();             // number of rows
int columnCount = df.getColumnCount();       // number of columns

// Check if empty
boolean isEmpty = df.isEmpty();

// Get column names
List<String> columnNames = df.getColumnNames();

// Get column types
List<ColumnType> columnTypes = df.getColumnTypes();
```

#### Column Operations

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.ColumnType;

import java.util.Arrays;

// Get column — by index (negative counts from the end) or by name
Column column = df.get(0);                        // by index
Column lastColumn = df.getColumn(-1);             // last column
Column columnByName = df.getColumnByName("age");  // by name (null if absent)

// Add column
Column newColumn = new Column();
newColumn.setName("department");
newColumn.setColumnType(ColumnType.String);
newColumn.setData(Arrays.asList("IT", "HR", "Finance"));
df.addColumn(newColumn);

// Remove column — returns the removed column, negative index supported
Column removedColumn = df.removeColumn(0);        // by index
Column removedLast = df.removeColumn(-1);         // last column
```

### Slicing Operations

#### Column Slicing

```java
// Basic column slicing (end index is exclusive)
DataFrame colSlice1 = df.sliceColumn(1, 3);     // columns 1..2
DataFrame colSlice2 = df.sliceColumn(1);        // columns 1..end
DataFrame colSlice3 = df.sliceColumn(0, 4, 2);  // columns 0,2 (step 2)

// Negative indices count from the end
DataFrame colSlice4 = df.sliceColumn(-2, -1);   // second-to-last .. last (exclusive)
DataFrame lastTwo = df.sliceColumn(-2);         // last two columns
```

#### General Slicing

NumPy-style `start:end` / `start:end:step` expressions; `null` means "all".

```java
// General slicing
DataFrame sliced = df.slice("1:3", "0:2");      // rows 1:3, columns 0:2
DataFrame sliced2 = df.slice("0:5:2", "1:4");  // rows 0:5:2 (step 2), columns 1:4

// Row slicing only
DataFrame rowSliced = df.slice("1:3", null);

// Column slicing only
DataFrame colSliced = df.slice(null, "0:2");
```

### Data Type Conversion

#### Conversion with IMatrix

```java
import com.yishape.lab.math.linalg.IMatrix;

// Convert numeric columns to IMatrix
IMatrix<Double> matrix = df.toMatrix();

// Note: Numeric and Integer columns are converted; String (and other
// non-numeric) columns are ignored. toMatrix() throws IllegalStateException
// only when the frame has no numeric column at all.
```

#### Column Data Type Conversion

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.linalg.IVector;

import java.util.List;

// Get a numeric column and convert it
Column ageColumn = df.getColumnByName("age");

// Convert to a vector (Numeric / Integer columns only)
IVector<Double> ageVector = ageColumn.toVec();

// Convert to a string list (any column type)
List<String> ageStrings = ageColumn.toStringList();

// Raw double[] and a statistics map (count/mean/std/min/max/median/q1/q3)
double[] ageDoubles = ageColumn.toDoubleArray();
var stats = ageColumn.statistics();
```

### Data Output

#### Save to CSV

```java
// Save DataFrame to a CSV file (comma separator)
df.toCsv("output.csv");

// Explicit separator
df.toCsv("output.tsv", "\t");
```

### Data Copying and Cleaning

```java
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.data.DataFrame;

import java.util.List;

// Copy DataFrame (deep copy)
DataFrame dfCopy = df.copy();

// Clear DataFrame
df.clear();

// Replace the column list (all columns must have the same length)
List<Column> newColumns = dfCopy.getColumns();
df.setColumns(newColumns);
```

Missing-value helpers and numeric selection:

```java
import com.yishape.lab.math.data.DataFrame;

boolean hasMissing = df.hasMissingValues();
int missing = df.missingCount();

DataFrame cleaned = df.dropNa();          // drop rows containing missing values
DataFrame filled = df.fillNa(0.0);        // replace missing values with 0.0
DataFrame filledMean = df.fillNaWithMean();  // fill each numeric column with its mean — ineffective when the column still contains NaN (mean propagates NaN)
DataFrame numericOnly = df.selectNumeric();  // keep only Numeric / Integer columns
```

### ML Preprocessing

```java
import com.yishape.lab.math.data.DataFrame;

// Z-score standardization over numeric columns (returns a new DataFrame)
DataFrame standardized = df.standardize();

// Min-max normalization over numeric columns
DataFrame normalized = df.normalize();

// Shuffle rows randomly (seed parameter not currently applied) and split into train/test
DataFrame shuffled = df.shuffle(42L);
DataFrame[] parts = shuffled.trainTestSplit(0.8);  // [train, test]
```

## Performance Features

### Memory Optimization

- Column data is stored in `ArrayList`, so columns can grow dynamically
- Numeric columns store `Double`, keeping one representation through the pipeline
- `slice()` / `copy()` copy the selected columns; `sliceColumn` shares `Column` references — mutating a sliced frame affects the original

### Data Processing Optimization

- Type inference is a single pass over the parsed CSV records (Apache Commons CSV)
- Column data is stored as boxed `List<Object>`; convert once to `IMatrix`/`IVector` rather than iterating cells
- `toMatrix()` allocates one dense `double[][]` and fills it in row-major order

### Type Safety

- `ColumnType` is checked before vector/matrix conversion
- Parameter validation and explicit exceptions for inconsistent column lengths
- Missing values are normalized to `Double.NaN` so numeric code can test for them

## Notes

1. **Data Types**: five column types — `String`, `Numeric` (Double), `Integer`, `Boolean`, `DateTime`
2. **CSV Format**: ensure the file is well-formed and the delimiter is consistent; files are read and written as UTF-8
3. **Memory Usage**: watch memory on large datasets — every column keeps its full `List<Object>`
4. **Index Range**: slicing and column lookup support negative indices (count from the end)
5. **Matrix Conversion**: `toMatrix()` keeps `Numeric`/`Integer` columns and ignores the rest; it throws only when no numeric column exists
6. **Exception Handling**: file operations and matrix conversion may throw `IOException` / `IllegalStateException`
7. **Missing Values**: empty cells and `NA`/`NaN`/`null` are stored as `Double.NaN`; `dropNa` / `fillNa` / `fillNaWithMean` operate on those

## Pandas Functionality Comparison

| Function Category | DataFrame | pandas | Description |
|-------------------|-----------|--------|-------------|
| **Data Creation** | | | |
| Read from CSV | `DataFrame.readCsv(path, sep, header)` | `pd.read_csv(path, sep, header)` | Read data from CSV file |
| Create empty DataFrame | `new DataFrame()` | `pd.DataFrame()` | Create empty data frame |
| Create from column list | `new DataFrame(columns)` | `pd.DataFrame(dict)` | Create from column data |
| **Data Access** | | | |
| Get shape | `df.shape()` | `df.shape` | Get data frame shape |
| Get column names | `df.getColumnNames()` | `df.columns` | Get column name list |
| Get column | `df.get(i)`, `df.getColumnByName(name)` | `df[col]`, `df[col_name]` | Get specified column |
| Check if empty | `df.isEmpty()` | `df.empty` | Check if data frame is empty |
| **Data Operations** | | | |
| Add column | `df.addColumn(column)` | `df[new_col] = values` | Add new column |
| Remove column | `df.removeColumn(i)` | `del df[col]`, `df.drop(col)` | Remove specified column |
| Column slicing | `df.sliceColumn(start, end)` | `df.iloc[:, start:end]` | Slice by columns |
| Row slicing | `df.slice(row_exp, null)` | `df.iloc[start:end, :]` | Slice by rows |
| General slicing | `df.slice(row_exp, col_exp)` | `df.iloc[row_slice, col_slice]` | General slicing operation |
| **Data Type Conversion** | | | |
| Convert to matrix | `df.toMatrix()` | `df.values`, `df.to_numpy()` | Convert numeric columns to a matrix |
| Column to vector | `col.toVec()` | `df[col].values` | Convert column to vector |
| Column to string list | `col.toStringList()` | `df[col].astype(str).tolist()` | Convert column to string list |
| **Data Output** | | | |
| Save to CSV | `df.toCsv(path)` | `df.to_csv(path)` | Save to CSV file |
| **Data Copying** | | | |
| Copy data frame | `df.copy()` | `df.copy()` | Deep copy data frame |
| Clear data frame | `df.clear()` | `df.drop(df.index, inplace=True)` | Clear all data |
| **Missing Values** | | | |
| Drop missing rows | `df.dropNa()` | `df.dropna()` | Drop rows with missing values |
| Fill missing values | `df.fillNa(v)` | `df.fillna(v)` | Fill missing values with a constant |

## Best Practices

### Data Loading

1. **File Format Check**: ensure the CSV file is well-formed and the delimiter matches
2. **Encoding Handling**: save files as UTF-8 — `readCsv`/`toCsv` use UTF-8 regardless of the platform charset
3. **Memory Management**: for very large files, read in batches and concatenate

### Data Processing

1. **Type Conversion**: convert columns to vectors/matrices once and reuse the result
2. **Slicing Optimization**: use slicing to keep only the rows/columns you need
3. **Exception Handling**: handle `IOException` on file operations and `IllegalStateException` on type conversion

### Performance Optimization

1. **Batch Operations**: prefer `toMatrix()` / `toVectors()` over per-element loops
2. **Memory Release**: drop references to intermediate `DataFrame` values promptly
3. **Data Type Selection**: keep numeric columns as `Numeric` so they stay matrix-convertible

---

**DataFrame Operations** — the core of structured data processing.

## FAQ

### Q1: Chinese CSV headers or cells look garbled

`readCsv` always reads with UTF-8, independent of the JVM default charset.
If Chinese headers or cells look garbled, the file itself is not UTF-8 —
re-save the file as UTF-8 (legacy files saved in the platform charset must
be converted first).

### Q2: What do negative indices mean in `sliceColumn`?

`-1` is the last column, `-2` is the second-to-last:

```java
DataFrame df = DataFrame.readCsv("data.csv");
df.sliceColumn(0, -1);   // column 0 .. last (exclusive) — all but the last column
df.sliceColumn(0, -2);   // column 0 .. second-to-last (exclusive)
df.getColumn(-1);        // the last column
```

### Q3: `toMatrix()` / `toVec()` threw — what went wrong?

`toMatrix()` keeps `Numeric` and `Integer` columns and **ignores** `String`
columns. It throws `IllegalStateException` only when the frame has **no**
numeric column. `toVec()` throws when the column itself is not numeric.

Select numeric columns explicitly when the frame mixes types:

```java
// Keep only numeric columns, then convert
DataFrame numericDf = df.selectNumeric();
var matrix = numericDf.toMatrix();
```

### Q4: Feature column order got scrambled when training a model

Pin the feature order with `sliceColumn` instead of trusting the CSV order:

```java
// Explicit feature columns (numeric columns only, in their original order)
var features = df.sliceColumn(0, df.cols() - 1).toMatrix();
// Label column taken separately
var labels = df.getColumn(df.cols() - 1).toStringArray();
```

### Q5: Large CSV files read slowly

- Read only the columns you need via `getColumnByName` / `sliceColumn` instead
  of converting the whole frame with `toMatrix()`
- Filter rows early with `slice` so later steps touch less data
- For very large files, read in chunks and concatenate the pieces

## Examples

Runnable, topic-by-topic examples live in
[`examples/DataFrame-Examples.md`](examples/DataFrame-Examples.md) — creation,
CSV I/O, access and slicing, type conversion, cleaning pipelines, and ML data
preparation.

## See Also

- [`examples/DataFrame-Examples.md`](examples/DataFrame-Examples.md) — runnable DataFrame examples
- [Vector-Operations.md](Vector-Operations.md) — the vector type returned by `Column.toVec()`
- [Matrix-Operations.md](Matrix-Operations.md) — the matrix type returned by `DataFrame.toMatrix()`
- [Statistics-Operations.md](Statistics-Operations.md) — distributions and tests over column values
- [Machine-Learning.md](Machine-Learning.md) — consuming `DataFrame` output as model features
