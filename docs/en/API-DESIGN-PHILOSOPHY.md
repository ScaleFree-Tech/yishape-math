# yishape-math API Design Philosophy and Best Practices

**English** | [简体中文](../zh/API-DESIGN-PHILOSOPHY.md)

> **Audience**: Agents and human developers who use this library for mathematical computing
> **Goal**: Stop guessing API usage blindly and stop burning tokens on repeated corrections

A design-and-usage guide covering the ten facades — `Linalg`, `DataFrame`, `Stats`, `ML`,
`Opts`, `AD`, `Signals`, `TSA`, `Plots`, `VI` — the interface/implementation split,
factory conventions, and the pitfalls that cost the most debugging time.

## Table of Contents

- [Quick Start](#quick-start)
- [1. Core Design Philosophy](#1-core-design-philosophy)
- [2. Ten Facade Entry Points](#2-ten-facade-entry-points)
- [3. Interface and Implementation Separation](#3-interface-and-implementation-separation)
- [4. The Rere Naming Convention](#4-the-rere-naming-convention)
- [5. Generic Type System](#5-generic-type-system)
- [6. Factory Method Conventions](#6-factory-method-conventions)
- [7. Optimizer Usage Patterns](#7-optimizer-usage-patterns)
- [8. Machine Learning Usage Patterns](#8-machine-learning-usage-patterns)
- [9. Vector Index Usage Patterns](#9-vector-index-usage-patterns)
- [10. Signal Processing Usage Patterns](#10-signal-processing-usage-patterns)
- [11. Time Series Usage Patterns](#11-time-series-usage-patterns)
- [12. Plotting Usage Patterns](#12-plotting-usage-patterns)
- [13. Common Pitfalls and How to Avoid Them](#13-common-pitfalls-and-how-to-avoid-them)
- [14. Performance Notes](#14-performance-notes)
- [Appendix A: Complete Import List](#appendix-a-complete-import-list)
- [Appendix B: Quick Reference Card](#appendix-b-quick-reference-card)
- [See Also](#see-also)

## Quick Start

Everything is created through static facades. The complete class below is the
shortest tour of that rule: `Linalg` builds matrices and vectors, `ML.clf`
trains a classifier, and nothing ever calls `new RereXXX()`.

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;

public class ApiDesignQuickStart {
    public static void main(String[] args) {
        // Facade entry: create matrices/vectors through Linalg, never `new RereXXX()`
        IDoubleMatrix eye = Linalg.eye(3);
        IDoubleVector v = Linalg.vector(new double[]{1.0, 2.0, 3.0});

        System.out.println("eye(3)[0][0] = " + eye.get(0, 0));
        System.out.println("eye(3)[0][1] = " + eye.get(0, 1));
        System.out.println("v.dotValue(v) = " + v.dotValue(v));

        // ML facade: fit returns the classifier itself; predict via predictBatch
        IDoubleMatrix X = Linalg.matrix(new double[][]{
                {1.0, 2.0}, {1.5, 1.8}, {5.0, 8.0}, {6.0, 9.0},
                {1.2, 0.8}, {6.2, 8.5}, {0.8, 1.1}, {5.5, 7.9}});
        String[] y = {"a", "a", "b", "b", "a", "b", "a", "b"};

        IClassifier clf = ML.clf.logisticRegression().fit(X, y);
        String[] pred = clf.predictBatch(X);
        System.out.println("isTrained = " + clf.isTrained());
        System.out.println("pred.length = " + pred.length);
        System.out.println("pred[0] = " + pred[0]);
    }
}
```

Measured on this machine (compiled with `javac` against `target/classes`,
run with exit code 0):

```
eye(3)[0][0] = 1.0
eye(3)[0][1] = 0.0
v.dotValue(v) = 14.0
isTrained = true
pred.length = 8
pred[0] = a
```

Two details worth internalizing immediately:

- `IVector.dot(IVector)` returns an `IVector` (a length-1 vector). For a
  scalar inner product use `dotValue` / `innerProductValue`.
- `IClassifier.fit(...)` returns the classifier for chaining. Batch
  prediction is `predictBatch`, which returns `String[]` labels.

---

## 1. Core Design Philosophy

### 1.1 Delegation Chain

The library uses a **three-layer delegation chain**:

```
+-------------------------------------------------------------+
|  User code                                                   |
|  Linalg.matrix(...) / ML.dr.pca(...) / Opts.lbfgs()         |
+-----------------------------+-------------------------------+
                              v
+-------------------------------------------------------------+
|  Facade classes (factory methods)                            |
|  Linalg / ML / Opts / Stats                                  |
|  Static factory methods, a single entry point                |
+-----------------------------+-------------------------------+
                              v
+-------------------------------------------------------------+
|  Interface layer (abstraction)                               |
|  IMatrix / IVector / IOptimizer / IClassifier                |
|  Contracts that guarantee interchangeability                 |
+-----------------------------+-------------------------------+
                              v
+-------------------------------------------------------------+
|  Implementation layer (concrete algorithms)                  |
|  RereDoubleMatrix / RereLBFGS / RerePCA                      |
|  In-house implementations                                    |
+-------------------------------------------------------------+
```

### 1.2 Ten Facade Entry Points

| Facade class | Package | Responsibility |
|--------|--------|------|
| `Linalg` | `com.yishape.lab.math.linalg` | Linear algebra: matrix/vector creation, decomposition, solvers |
| `DataFrame` | `com.yishape.lab.math.data` | Data frames: structured data, CSV read/write, slicing |
| `Stats` | `com.yishape.lab.math.stats` | Statistics: distributions, hypothesis tests, parameter estimation |
| `ML` | `com.yishape.lab.math.ml` | Machine learning: classification, regression, dimensionality reduction, clustering, metric learning |
| `Opts` | `com.yishape.lab.math.optimize` | Optimization: unconstrained optimization, linear programming, online optimization |
| `AD` | `com.yishape.lab.math.autodiff` | Automatic differentiation: reverse/forward mode, higher-order, Neural ODE |
| `Signals` | `com.yishape.lab.math.signal` | Signal processing: generation, filtering, transforms, analysis |
| `TSA` | `com.yishape.lab.math.timeseries` | Time series: forecasting, decomposition, filtering, cointegration |
| `Plots` | `com.yishape.lab.math.plot` | Plotting: static factories create `IPlot`; JavaFX / ECharts / SVG backends |
| `VI` | `com.yishape.lab.math.vecidx` | Vector indexing: nearest-neighbour search (HNSW, LSH, KD-Tree, ...) |

---

## 2. Ten Facade Entry Points

### 2.1 Linalg — Linear Algebra Entry

**Package**: `com.yishape.lab.math.linalg.Linalg`

**Core rules**:
- Create every matrix/vector through `Linalg` factory methods
- The old `of` names are now `matrix` / `vector`
- Default numeric type is `Double`

```java
// ✅ Correct: create through the Linalg facade
IMatrix<Double> A = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});
IVector<Double> v = Linalg.vector(new double[]{1, 2, 3});

// ✅ Correct: convenience constructors
IMatrix<Double> zeros = Linalg.zeros(3, 3);
IMatrix<Double> eye = Linalg.eye(3);
IVector<Double> range = Linalg.range(0, 10, 2);  // [0, 2, 4, 6, 8]

// ✅ Correct: sparse matrix
ISparseMatrix sparse = Linalg.sparseFromCOO(rowIdx, colIdx, values, rows, cols);

// ❌ Wrong: instantiating an implementation class directly
// IMatrix<Double> A = new RereDoubleMatrix(...);
```

> **Caution** — the last line is an anti-pattern shown on purpose. Facade
> factories are the only supported construction path; `Rere*` classes are
> implementation details and may change without notice.

### 2.2 DataFrame — Data Frame Entry

**Package**: `com.yishape.lab.math.data.DataFrame`

**Core rules**:
- Create an empty frame with `new DataFrame()`, then fill it via `addColumn(Column)`
- Read CSV through the static factory `DataFrame.readCsv()`
- Slicing, missing-value handling and summary statistics are instance methods

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.data.Column;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.IVector;

// ✅ Correct: read a CSV file (the only static factory)
DataFrame df = DataFrame.readCsv("data.csv");

// ✅ Correct: build a DataFrame by hand
DataFrame df = new DataFrame();
Column col1 = new Column();
col1.setName("A");
col1.getData().add(1.0);
col1.getData().add(2.0);
col1.getData().add(3.0);
df.addColumn(col1);

Column col2 = new Column();
col2.setName("B");
col2.getData().add(4.0);
col2.getData().add(5.0);
col2.getData().add(6.0);
df.addColumn(col2);

// ✅ Correct: read a delimited CSV without a header row
DataFrame df2 = DataFrame.readCsv("data.tsv", "\t", false);

// ✅ Correct: export to CSV
df.toCsv("output.csv");

// ✅ Correct: convert to a matrix
IMatrix<Double> mat = df.toMatrix();

// ✅ Correct: numeric summary statistics
IMatrix<Double> stats = df.describe();  // rows: count/mean/std/min/q1/median/q3/max
List<String> statRows = df.describeIndex();    // row labels
List<String> statCols = df.describeColumns();  // numeric column labels

// ✅ Correct: missing-value handling
DataFrame cleaned = df.dropNa();       // drop rows containing missing values
DataFrame filled = df.fillNa(0.0);     // fill missing values with 0

// ✅ Correct: convert a numeric column to a vector
IVector<Double> vec = df.getColumns().get(0).toVec();
```

### 2.3 Stats — Statistics Entry

**Package**: `com.yishape.lab.math.stats.Stats`

**Core rules**:
- Distribution objects come from `Stats.xxx()` static methods
- Both continuous and discrete distributions are supported

```java
// ✅ Correct: create distribution objects
NormalDistribution norm = Stats.norm(0.0, 1.0);  // standard normal
StudentDistribution t = Stats.t(10.0);           // Student's t
PoissonDistribution poi = Stats.poisson(2.5);    // Poisson

// ✅ Correct: use distribution methods
double pdf = norm.pdf(0.5);      // probability density
double cdf = norm.cdf(0.5);      // cumulative distribution
double sample = norm.sample();   // random sample

// ✅ Correct: summary statistics
double corr = Stats.corr(x, y);  // correlation coefficient
double cov = Stats.cov(x, y);    // covariance
```

### 2.4 ML — Machine Learning Entry

**Package**: `com.yishape.lab.math.ml.ML`

**Core rules**:
- Sub-modules are exposed as static wrapper fields
- Each sub-module offers a fluent API (chained calls)

```java
// ✅ Correct: classification
IClassifier clf = ML.clf.logisticRegression();
IClassifier rf = ML.clf.randomForest();

// ✅ Correct: dimensionality reduction (fit-transform style)
IMatrix<Double> Z = ML.dr.pca(2).fitTransform(X);

// ✅ Correct: clustering
int[] labels = ML.clu.kMeans(3).fitPredict(X);

// ✅ Correct: preprocessing
var scaler = ML.preproc.standardScaler().fit(X);
IMatrix<Double> Xscaled = scaler.transform(X);
```

> **Caution — `IClustering.getResult()` does not exist.**
>
> The legacy call was `var clusters = ML.clu.kMeans(3).fit(X).getResult();`.
> Measured on this machine: compiling that expression fails with the javac
> message "找不到符号 方法 getResult() 位置: 接口 IClustering"
> (English: cannot find symbol: method getResult() in interface IClustering).
> `IClustering` exposes `fit` / `fitPredict` / `predict` / `getClusterCenters` /
> `getLabels` — and no `getResult()`.
>
> Working alternative (compiled and run here):
> `int[] labels = ML.clu.kMeans(3).fitPredict(X);` printed
> `P_C_OK labels_len=8`, and
> `var km = ML.clu.kMeans(3); km.fit(X); var centers = km.getClusterCenters();`
> printed `P_C_OK centers=3`.
>
> Likewise `result.getClusters()` / `result.getResult()` are not part of the
> clustering path. Use `getLabels()` for the assignment array and
> `getClusterCenters()` for the centroids.

### 2.5 Opts — Optimization Entry

**Package**: `com.yishape.lab.math.optimize.Opts`

**Core rules**:
- Optimizers come from static methods such as `Opts.lbfgs()`
- The objective and gradient are passed in as interface instances

```java
// ✅ Correct: create an optimizer
IOptimizer optimizer = Opts.lbfgs();

// ✅ Correct: define objective and gradient
// computeObjective returns double — use dotValue, not dot (dot returns IVector)
IObjectiveFunction objFun = x -> x.dotValue(x);   // f(x) = x·x
IGradientFunction grdFun = x -> x.scale(2.0);     // grad f(x) = 2x

// ✅ Correct: run the optimization
OptResult result = optimizer.optimize(initX, objFun, grdFun);
```

Measured on this machine with `initX = [3.0, -2.0]`,
`Opts.lbfgs(1e-6, 50)`: `converged=true value=0.0 iters=2
reason=Gradient norm below tolerance`.

### 2.6 Plots — Plotting Entry

**Package**: `com.yishape.lab.math.plot.Plots`

**Core rules**:
- Same as `Linalg` and `Stats`: **create charts only through `Plots` static methods**
- `Plots.of()` / `Plots.line(...)` return an `IPlot`; further chaining happens on the interface
- Backend selection: `Plots.setProvider(PlotProvider.Echarts)`, or one-shot
  `Plots.ofEcharts()` / `ofJavaFx()` / `ofSvg()`

```java
// ✅ Correct
Plots.line(x, y).title("Example").show();

// ❌ Wrong: IPlot is an interface, not a factory entry
// IPlot p = new JavaFxPlot();  // use Plots.of() or Plots.ofJavaFx() instead
```

---

## 3. Interface and Implementation Separation

### 3.1 Core Interfaces

| Interface | Path | Purpose |
|------|------|------|
| `IMatrix<T>` | `linalg/IMatrix.java` | Generic matrix interface |
| `IVector<T>` | `linalg/IVector.java` | Generic vector interface |
| `IDoubleMatrix` | `linalg/IDoubleMatrix.java` | Double matrix |
| `IFloatMatrix` | `linalg/IFloatMatrix.java` | Float matrix |
| `IOptimizer` | `optimize/IOptimizer.java` | Optimizer interface |
| `IObjectiveFunction` | `optimize/IObjectiveFunction.java` | Objective function |
| `IGradientFunction` | `optimize/IGradientFunction.java` | Gradient function |
| `IClassifier` | `ml/clf/IClassifier.java` | Classifier interface |
| `IVecIdx` | `vecidx/IVecIdx.java` | Vector index interface |

### 3.2 Why Interfaces

**Benefits**:
1. **Interchangeability**: swap implementations easily (e.g. `RereLBFGS` for `RustLBFGS`)
2. **Testability**: straightforward to mock
3. **Stability**: user code depends on contracts, not on implementations

```java
// ✅ Correct: program against the interface
IMatrix<Double> A = Linalg.eye(3);
IVector<Double> v = Linalg.zeros(3);

// ❌ Wrong: depending on a concrete implementation class
// RereDoubleMatrix A = new RereDoubleMatrix(...);
```

> **Caution** — the `new RereDoubleMatrix(...)` line above is a deliberate
> anti-pattern illustration. Do not copy it into working code.

---

## 4. The Rere Naming Convention

### 4.1 What `Rere*` Means

`Rere*` is short for the library author's handle **RereMouse**. It marks
classes that are **in-house implementations** — literally "RereMouse-implemented".

### 4.2 Rere* Families

| Category | Examples | Notes |
|------|------|------|
| **Rere* vectors/matrices** | `RereDoubleVector`, `RereFloatMatrix` | Underlying data structures |
| **Rere* decompositions** | `RereSVDDecomp`, `RereQRDecomposition` | Matrix factorization algorithms |
| **Rere* optimizers** | `RereLBFGS`, `RereSimplexLinProgSolver` | Optimization algorithms |
| **Rere* ML** | `RerePCA`, `RereKnn`, `RereTSNE` | Machine-learning algorithms |
| **Rere* signal** | `RereFFT`, `RereDCT` | Signal-processing algorithms |

### 4.3 Rere* vs Rust*

Some features ship both a Java implementation (`Rere*`) and a Rust/HPC
accelerated implementation (`Rust*`):

```java
// Java implementation (pure Java, runs anywhere)
IOptimizer javaLbfgs = Opts.lbfgs(LBFGSType.Java);  // or simply Opts.lbfgs()

// Rust/HPC accelerated implementation (needs the native library; falls back automatically)
IOptimizer rustLbfgs = Opts.lbfgs(LBFGSType.Rust);
```

---

## 5. Generic Type System

### 5.1 Supported Types

The library primarily supports two numeric types:

| Type | Interfaces | Default factory result |
|------|------|-------------|
| `Double` | `IDoubleMatrix`, `IDoubleVector` | `Linalg.matrix(...)` returns `IDoubleMatrix` |
| `Float` | `IFloatMatrix`, `IFloatVector` | `Linalg.matrix(float[][])` returns `IFloatMatrix` |

### 5.2 Type Inference Rules

```java
// ✅ Correct: double[][] infers IDoubleMatrix
IMatrix<Double> A = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});

// ✅ Correct: float[][] yields the Float family
IMatrix<Float> B = Linalg.matrix(new float[][]{{1f, 2f}, {3f, 4f}});

// ❌ Wrong: type mismatch
// IMatrix<Double> C = Linalg.matrix(floatData);  // compile error
```

> **Note** — there is no `Linalg.matrix(float[][], Float.class)` overload.
> The element type is chosen by the array type (`double[][]` vs `float[][]`).

### 5.3 Type Conversion

```java
// ✅ Correct: vector conversion
IVector<Double> doubleVec = Linalg.vector(new double[]{1, 2, 3});
IVector<Float> floatVec = doubleVec.toFloatVector();

// ✅ Correct: matrix conversion
IMatrix<Double> doubleMat = Linalg.eye(3);
IFloatMatrix floatMat = doubleMat.toFloatMatrix();
```

---

## 6. Factory Method Conventions

### 6.1 Linalg Factory Cheat Sheet

#### Matrix creation

```java
// From arrays
Linalg.matrix(double[][] data)    -> IDoubleMatrix
Linalg.matrix(float[][] data)     -> IFloatMatrix

// Special matrices
Linalg.zeros(int rows, int cols)  -> IDoubleMatrix (all zeros)
Linalg.ones(int rows, int cols)   -> IDoubleMatrix (all ones)
Linalg.eye(int size)              -> IDoubleMatrix (identity)
Linalg.diag(double[] values)      -> IDoubleMatrix (diagonal)

// Random matrices
Linalg.rand(int rows, int cols)   -> IDoubleMatrix (uniform on [0,1))
Linalg.randn(int rows, int cols)  -> IDoubleMatrix (standard normal)

// Sparse matrices
Linalg.sparse(double[][] data)           -> ISparseMatrix
Linalg.sparseFromCOO(...)               -> ISparseMatrix
Linalg.sparseFromCSR(...)               -> ISparseMatrix
Linalg.sparseFromCSC(...)               -> ISparseMatrix
```

#### Vector creation

```java
// From arrays
Linalg.vector(double[] data)      -> IDoubleVector
Linalg.vector(float[] data)       -> IFloatVector

// Range vectors
Linalg.range(int end)                          -> IDoubleVector (0 .. end, step 1)
Linalg.range(int start, int end)               -> IDoubleVector
Linalg.range(int start, int end, int step)     -> IDoubleVector

// Special vectors
Linalg.ones(int len)              -> IDoubleVector
Linalg.zeros(int len)             -> IDoubleVector
Linalg.linspace(double start, double stop, int num) -> IDoubleVector
```

#### Linear algebra

```java
// Solving linear systems
Linalg.solve(A, b)                -> IVector<Double>
Linalg.lstsq(A, b)                -> Tuple2<IVector<Double>, Double>

// Structured matrices
Linalg.lowerTriMatrix(int m)      -> IDoubleMatrix
Linalg.upperTriMatrix(int m)      -> IDoubleMatrix
Linalg.tridiagonalMatrix(...)     -> IDoubleMatrix
Linalg.blockDiagonalMatrix(...)   -> IMatrix<Double>
```

### 6.2 Stats Factory Cheat Sheet

#### Continuous distributions

```java
Stats.norm()                           -> NormalDistribution (standard normal N(0,1))
Stats.norm(double mean, double std)    -> NormalDistribution
Stats.t(double dof)                    -> StudentDistribution
Stats.t(double dof, double loc, double scale) -> StudentDistribution
Stats.uniform(double a, double b)      -> UniformDistribution
Stats.exponential(double rate)         -> ExponentialDistribution
Stats.chi2(double dof)                 -> Chi2Distribution
Stats.f(double d1, double d2)          -> FDistribution
Stats.beta(double a, double b)         -> BetaDistribution
Stats.gamma(double shape, double scale) -> GammaDistribution
```

#### Discrete distributions

```java
Stats.bernoulli(double p)              -> BernoulliDistribution
Stats.binomial(int n, double p)        -> BinomialDistribution
Stats.discreteUniform(int a, int b)    -> DiscreteUniformDistribution
Stats.geometric(double p)              -> GeometricDistribution
Stats.negativeBinomial(int r, double p) -> NegativeBinomialDistribution
Stats.poisson(double lambda)           -> PoissonDistribution
```

#### Summary statistics

```java
Stats.corr(x, y)     -> double (Pearson correlation)
Stats.cov(x, y)      -> double (covariance)
Stats.estimator      -> ParameterEstimation
Stats.tester         -> HypothesisTesting
Stats.anova          -> ANOVA
```

---

## 7. Optimizer Usage Patterns

### 7.1 Creating Optimizers

```java
// Unconstrained optimizers
Opts.lbfgs()                          -> IOptimizer (L-BFGS)
Opts.lbfgs(double tol, int maxIter)   -> IOptimizer (with parameters)
Opts.conjugateGradient()              -> IOptimizer (conjugate gradient)
Opts.dfp()                            -> IOptimizer (DFP quasi-Newton)
Opts.steepestDescent()                -> IOptimizer (steepest descent)

// Online optimizers
Opts.onlineAdam()                     -> IOnlineOptimizer
Opts.onlineSGD()                      -> IOnlineOptimizer

// Linear / integer programming
Opts.linProgSolver()                  -> ILinProgSolver (default HiGHS)
Opts.simplexLinProgSolver()           -> ILinProgSolver (simplex)
Opts.intLinProgSolver()               -> IIntegerProg (integer programming)
```

### 7.2 Defining the Objective

```java
// Lambda
IObjectiveFunction obj = x -> x.dotValue(x) - 5.0;

// Anonymous class
IObjectiveFunction obj = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        return x.dotValue(x);
    }
};

// Composite objective
IObjectiveFunction regularized = x -> loss(x) + lambda * x.dotValue(x);
```

> **Note** — `computeObjective` must return a `double`. `IVector.dot(IVector)`
> returns an `IVector` (length-1), so use `dotValue` (or `innerProductValue`)
> whenever a scalar is required.

### 7.3 Defining the Gradient

```java
// Lambda
IGradientFunction grad = x -> x.scale(2.0);

// Anonymous class
IGradientFunction grad = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        return x.scale(2.0);
    }
};
```

### 7.4 Running an Optimization

```java
// 1. Create the optimizer
IOptimizer optimizer = Opts.lbfgs(1e-6, 100);

// 2. Initial point
IVector<Double> initX = Linalg.zeros(10);

// 3. Objective and gradient
IObjectiveFunction obj = x -> /* ... */;
IGradientFunction grad = x -> /* ... */;

// 4. Optimize
OptResult result = optimizer.optimize(initX, obj, grad);

// 5. Read the result
if (result.isConverged()) {
    IVector<Double> optimal = result.getOptimalPoint();
    double value = result.getOptimalValue();
}
```

### 7.5 Reading `OptResult`

```java
OptResult result = optimizer.optimize(initX, objFun, gradFun);

// Basic information
result.getOptimalPoint();          // optimal point
result.getOptimalValue();          // optimal objective value
result.isConverged();              // convergence flag
result.getConvergenceReason();     // why it stopped
result.getIterations();            // iteration count

// Statistics
result.getExecutionTimeMs();       // wall-clock time (milliseconds)
result.getFunctionEvaluations();   // objective evaluations
result.getGradientEvaluations();   // gradient evaluations

// History
result.getFunctionValueHistory();  // objective value history
result.getGradientNormHistory();   // gradient-norm history

// Validation
result.validate();                 // structural validation of the result
result.getSummary();               // formatted summary
```

### 7.6 Linear Programming — `solve` Minimizes

> **Note — minimize contract.** `ILinProgSolver.solve(c, ...)` solves
> **minimize** `c^T x` subject to the supplied constraints. To *maximize*,
> negate the coefficients before the call and negate the reported optimal
> value afterwards. Do not assume `solve` maximizes.

```java
// Minimize c^T x  (the native contract of solve)
ILinProgSolver solver = Opts.linProgSolver();
OptResult min = solver.solve(c, A_ub, b_ub, A_eq, b_eq);

// To maximize c^T x: negate c, then negate the reported value
OptResult maxAsMin = solver.solve(c.multiplyByScalar(-1.0), A_ub, b_ub, A_eq, b_eq);
double maxValue = -maxAsMin.getOptimalValue();
```

### 7.7 Online Optimizers Take Float Vectors

> **Caution — `step()` hard-casts to `IFloatVector`.**
>
> The legacy call was `sgd.step(Linalg.vector(new double[]{0.1, 0.2}))`.
> Measured on this machine:
> `java.lang.ClassCastException: class com.yishape.lab.math.linalg.RereDoubleVector cannot be cast to class com.yishape.lab.math.linalg.IFloatVector`
> at `RereOnlineSGD.step(RereOnlineSGD.java:175)`.
>
> Working alternative (compiled and run here): pass a float vector —
> `sgd.initialize(Linalg.vector(new float[]{1f, 1f}));
> IVector<?> out = sgd.step(Linalg.vector(new float[]{0.1f, 0.2f}));`
> printed `ONLINE_FLOAT_OK step_len=2 out0=0.9990000128746033`.

```java
IOnlineOptimizer sgd = Opts.onlineSGD();
sgd.initialize(Linalg.vector(new float[]{1f, 1f}));
IVector<?> next = sgd.step(Linalg.vector(new float[]{0.1f, 0.2f}));
```

### 7.8 Unconstrained Objective: `IObjectiveFunction` Signature

```java
public interface IObjectiveFunction extends Serializable {
    double computeObjective(IVector x);
}

public interface IGradientFunction extends Serializable {
    IVector computeGradient(IVector x);
}
```

Both are `Serializable`, so optimizers can snapshot them. The raw `IVector`
parameter is intentional — the optimizer supplies the concrete implementation.

---

## 8. Machine Learning Usage Patterns

### 8.1 Classification (`ML.clf`)

```java
// Logistic regression
IClassifier lr = ML.clf.logisticRegression();

// Random forest
IClassifier rf = ML.clf.randomForest();

// Decision tree
IClassifier dt = ML.clf.decisionTree();

// Linear SVM
IClassifier svm = ML.clf.linearSvm();

// XGBoost
IClassifier xgb = ML.clf.xGboost();

// K-nearest neighbours
IClassifier knn = ML.clf.kNN(5);

// Ensemble classifier — strategies: VOTING, WEIGHTED_VOTING, STACKING
IClassifier ensemble = ML.clf.ensembleClassifier(
    EnsembleClassifier.EnsembleStrategy.VOTING, 42L);

// Fit and predict — labels are String[]
IClassifier clf = ML.clf.logisticRegression().fit(Xtrain, ytrain);
String[] predictions = clf.predictBatch(Xtest);
String one = clf.predict(Linalg.vector(new double[]{1.0, 2.0}));
```

> **Caution — `IClassifier.getResult()` is a `null` default; no `score()` / `predict(IMatrix)`.**
>
> The legacy snippet was
> `IClassifier clf = ML.clf.logisticRegression().fit(Xtrain, ytrain);`
> `int[] predictions = clf.predict(Xtest);`
> `double score = clf.score(Xtest, ytest);`.
> Measured on this machine after `fit`: reflecting `getResult()` printed
> `P_K_result=null` (`getResult()` is declared on `IClassifier` with a `null`
> default and returns `null` until a concrete classifier populates it — still
> `null` after `fit` on this path).
> `IClassifier.score(...)` and `IClassifier.predict(IMatrix)` both raise
> `NoSuchMethodException`.
>
> Working alternative (compiled and run here):
> `String[] pred = clf.predictBatch(X);` printed `PRED_BATCH_OK len=8 first=a`,
> and `clf.predict(Linalg.vector(new double[]{1.0, 2.0}))` printed `PRED_ONE_OK a`.
> For an accuracy-style metric use
> `ML.clf.classificationMetrics(model, X, trueLabels)`.

### 8.2 Regression (`ML.reg`)

```java
// Linear regression (lambda1, lambda2) — see the caution below
IRegression reg = ML.reg.linear();

// Fit and predict
IRegression fitted = ML.reg.linear().fit(Xtrain, ytrain);
double[] predictions = fitted.predictBatch(Xtest);
double one = fitted.predict(Linalg.vector(new double[]{1.0, 2.0}));
```

> **Note — `ML.reg.linear(double lambda1, double lambda2)`** names L1/L2
> regularization weights (there is no learning-rate argument; this is a batch
> solver, not SGD). The 3-arg overload is
> `linear(boolean includeBias, double lambda1, double lambda2)`.
>
> **Caution — the L1/L2 weights are currently ignored by the fit path.**
> Measured behaviour: `ML.reg.linear(0.0, 0.1).fit(X, y)` runs and produces
> predictions, but the regularization arguments do not change the fitted
> coefficients. Do not rely on this overload for regularized regression until
> the fit path honours the weights; construct the objective explicitly in
> `Opts` if you need a genuinely regularized solve.

### 8.3 Dimensionality Reduction (`ML.dr`)

```java
// PCA
ITransform<Double> pca = ML.dr.pca(2);  // reduce to 2 dimensions
IMatrix<Double> Z = pca.fitTransform(X);

// SVD
ITransform<Double> svd = ML.dr.svd(2);

// t-SNE
ITransform<Double> tsne = ML.dr.tsne(2);

// UMAP
ITransform<Double> umap = ML.dr.umap(2);
```

> **Note** — the transform contract is
> `com.yishape.lab.math.ml.preprocessing.ITransform`
> (`fit` / `transform` / `fitTransform`). There is no `IDimReduction`
> interface; legacy imports of that name do not compile.

### 8.4 Clustering (`ML.clu`)

```java
// K-Means
int[] labels = ML.clu.kMeans(3).fitPredict(X);
IClustering km = ML.clu.kMeans(3);
km.fit(X);
List<IVector<Double>> centers = km.getClusterCenters();
int[] assigned = km.getLabels();

// Gaussian mixture — the factory name is gmm, not gaussianMixture
IClustering gmm = ML.clu.gmm(3);
int[] gmmLabels = gmm.fitPredict(X);
```

> **Note** — `ML.clu.gaussianMixture(3)` does not compile
> (`NoSuchMethodException: com.yishape.lab.math.ml.CluWrapper.gaussianMixture(int)`).
> Use `ML.clu.gmm(3)`.

### 8.5 Preprocessing (`ML.preproc`)

```java
// Standardization (mean 0, variance 1)
var scaler = ML.preproc.standardScaler();
IMatrix<Double> Xscaled = scaler.fitTransform(X);

// Min-Max normalization
var normalizer = ML.preproc.minMaxScaler();
IMatrix<Double> Xnorm = normalizer.fitTransform(X);

// Polynomial features
var poly = ML.preproc.polynomialFeatures(2);
IMatrix<Double> Xpoly = poly.fitTransform(X);
```

> **Note** — there is no `ML.preproc.imputer()` factory and no
> `Imputer.Strategy` type in this library. Handle missing values on the
> `DataFrame` side (`dropNa` / `fillNa`) before fitting.

### 8.6 Distance Metric Learning (`ML.dml`)

```java
// Supervised metric learning — the factory is diagDml()
var metricLearner = ML.dml.diagDml();
DmlMetric learnedDmlMetric = metricLearner.fit(X, y);  // X: features, y: labels

// Use the learned metric for nearest-neighbour search (via the VI factory).
// DmlMetric is not an IDisMetric<Double> — wrap it with DmlMetricAdapter.
IDisMetric<Double> metric = DmlMetricAdapter.of(learnedDmlMetric);
VecSearchOption options = VecSearchOption.hnsw(16, 200, 200);  // M, efConstruction, efSearch
IMutableDoubleVecIdx index = VI.build(vectors, ids, metric, options);
List<SearchHit> neighbors = index.search(query, k);
```

> **Note** — `ML.dml.ddml()` does not exist
> (`NoSuchMethodException: com.yishape.lab.math.ml.DmlWrapper.ddml()`).
> The DDML-style factory is `ML.dml.diagDml()`, and `fit` returns the
> `DmlMetric` directly — there is no `getResult()` step. Wrap it with
> `DmlMetricAdapter.of(...)` before passing it to `VI.build` (`DmlMetric`
> does not implement `IDisMetric<Double>`).
> `VecSearchOption` is a record: build it with the static factories
> (`VecSearchOption.hnsw(M, efConstruction, efSearch)`, `.ivf(K, nprobe)`,
> `.pq(...)`, `.pqHnsw(...)`) or `VecSearchOption.DEFAULT`.

---

## 9. Vector Index Usage Patterns

### 9.1 VI Factory Entry

**Package**: `com.yishape.lab.math.vecidx.VI`

**Core rules**:
- Build indexes with `VI.build(...)` (double or float overloads)
- Index type can be auto-selected (`IdxType.AUTO`)
- Supported types: `HNSW`, `KDTree`, `LSH`, `PQ`, `BRUTE_FORCE`, `PQ_HNSW`, `AUTO`

### 9.2 Supported Index Types

| Index type | Description | Typical use |
|----------|------|----------|
| `HNSW` | Hierarchical navigable small-world graph | High recall, low latency, large data |
| `KDTree` | KD-tree | Low-dimensional data (dim <= 20) |
| `LSH` | Locality-sensitive hashing | Approximate nearest neighbour |
| `PQ` | Product quantization | Memory-constrained large data |
| `PQ_HNSW` | PQ + HNSW hybrid | Very large data |
| `BRUTE_FORCE` | Exhaustive search | Small sets or benchmarking |
| `AUTO` | Automatic selection | Chooses from the data scale |

### 9.3 Usage Examples

```java
// ✅ Correct: build an index through the VI factory
double[][] data = /* load data */;
String[] ids = /* document ids */;
// VecSearchOption is a record — static factories, not a fluent builder
VecSearchOption options = VecSearchOption.hnsw(16, 100, 200);  // M, efConstruction, efSearch

// Double-precision vector index
IMutableDoubleVecIdx index = VI.build(data, ids, options);

// ✅ Correct: custom distance metric
IDisMetric<Double> metric = CosineMetric.DOUBLE;
IMutableDoubleVecIdx index2 = VI.build(data, ids, metric, options);

// ✅ Correct: automatic index selection
VecSearchOption auto = VecSearchOption.DEFAULT;  // AUTO: choose from the data scale
IMutableDoubleVecIdx autoIndex = VI.build(data, ids, auto);

// ✅ Correct: search — results are List<SearchHit>
IVector<Double> query = Linalg.vector(new double[]{0.1, 0.2});
int k = 10;
List<SearchHit> hits = index.search(query, k);
String firstId = hits.get(0).id();
double firstDistance = hits.get(0).distance();

// ❌ Wrong: instantiating an index implementation directly
// IVecIdx index = new HnswDoubleVecIdx(data, ids, metric, options);
```

> **Note** — the factory is `VI.build(...)`, not `VI.buildDouble(...)`
> (measured: `NoSuchMethodException: com.yishape.lab.math.vecidx.VI.buildDouble(...)`).
> The returned type is `IMutableDoubleVecIdx` / `IMutableFloatVecIdx`.
> Search results are `List<SearchHit>` records (`id()`, `distance()`); there is
> no `SearchResult` wrapper with `getNeighborIds()` / `getDistances()`.

### 9.4 Distance Metrics

```java
// Euclidean distance
IDisMetric<Double> euclidean = EuclideanMetric.DOUBLE;

// Squared Euclidean distance
IDisMetric<Double> squaredEuclidean = SquaredEuclideanMetric.DOUBLE;

// Cosine distance
IDisMetric<Double> cosine = CosineMetric.DOUBLE;

// Metric learned from data (DmlMetric adapts to IDisMetric)
IDisMetric<Double> learned = DmlMetricAdapter.of(learnedDmlMetric);
```

---

## 10. Signal Processing Usage Patterns

### 10.1 Signals Entry

**Package**: `com.yishape.lab.math.signal.Signals`

**Core rules**:
- Two-tier facade: the top-level `Signals` class exposes static wrapper sub-domains
- Sub-domains: `gen` (generation), `filt` (filtering), `xform` (transforms),
  `analyze` (analysis), `plot` (visualization)

### 10.2 Signal Generation (`Signals.gen`)

```java
// Sine wave
IVector<Double> sine = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
// Arguments: length, frequency, sampling rate, amplitude, phase

// Cosine wave
IVector<Double> cos = Signals.gen.cosineWave(1000, 10.0, 1000.0, 1.0, 0.0);

// Square wave
IVector<Double> square = Signals.gen.squareWave(1000, 10.0, 1000.0, 1.0, 0.5);
// Arguments: length, frequency, sampling rate, amplitude, duty cycle

// Triangle wave
IVector<Double> tri = Signals.gen.triangularWave(1000, 10.0, 1000.0, 1.0, 0.5);

// White noise
IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
// Arguments: length, power

// Pink noise
IVector<Double> pink = Signals.gen.pinkNoise(1000, 0.1);

// Composite signal
IVector<Double> composite = Signals.gen.compositeSignal(signalTypes, length, parameters);

// Add noise
IVector<Double> noisySignal = Signals.gen.addNoise(signal, noiseType, parameters);
```

### 10.3 Signal Filtering (`Signals.filt`)

```java
// Moving-average filter
IVector<Double> smoothed = Signals.filt.movingAverage(signal, windowSize);

// Median filter
IVector<Double> median = Signals.filt.medianFilter(signal, windowSize);

// Gaussian filter
IVector<Double> gaussian = Signals.filt.gaussianFilter(signal, sigma);
IVector<Double> gaussian2 = Signals.filt.gaussianFilter(signal, sigma, kernelSize);

// Butterworth low-pass
IVector<Double> lowpassed = Signals.filt.butterworthLowPass(signal, cutoffFreq, samplingRate, order);

// Butterworth high-pass
IVector<Double> highpassed = Signals.filt.butterworthHighPass(signal, cutoffFreq, samplingRate, order);

// Band-pass
IVector<Double> bandpassed = Signals.filt.bandPass(signal, lowFreq, highFreq, samplingRate, order);

// Band-stop
IVector<Double> bandstop = Signals.filt.bandStop(signal, lowFreq, highFreq, samplingRate, order);

// Kalman filter
IVector<Double> kalman = Signals.filt.kalmanFilter(signal, processNoise, measurementNoise);

// Wiener filter
IVector<Double> wiener = Signals.filt.wienerFilter(signal, signalPower, noisePower, filterLength);
```

### 10.4 Signal Transforms (`Signals.xform`)

```java
// Fast Fourier transform (FFT)
Complex[] spectrum = Signals.xform.fft(complexSignal);

// Inverse FFT
Complex[] timeSignal = Signals.xform.ifft(freqSignal);

// Magnitude spectrum
double[] magnitude = Signals.xform.magnitudeSpectrum(fftResult);

// Phase spectrum
double[] phase = Signals.xform.phaseSpectrum(fftResult);

// Power spectrum
double[] power = Signals.xform.powerSpectrum(fftResult);

// Discrete cosine transform (DCT)
IVector<Double> dct = Signals.xform.dct2(signal);
IVector<Double> idct = Signals.xform.idct2(dctSignal);

// Hilbert transform
IVector<Double> hilbert = Signals.xform.hilbertTransform(signal);

// Analytic signal
Complex[] analytic = Signals.xform.analyticSignal(signal);

// Instantaneous amplitude, phase, frequency
IVector<Double> amp = Signals.xform.instantaneousAmplitude(signal);
IVector<Double> ph = Signals.xform.instantaneousPhase(signal);
IVector<Double> freq = Signals.xform.instantaneousFrequency(signal, samplingRate);

// Discrete wavelet transform
WaveletCoefficients coeffs = Signals.xform.discreteWaveletTransform(signal, waveletType, levels, param);
IVector<Double> reconstructed = Signals.xform.inverseDiscreteWaveletTransform(coeffs, waveletType, param);
```

### 10.5 Signal Analysis (`Signals.analyze`)

```java
// Power spectral density
Tuple2<IVector<Double>, IVector<Double>> psd = Signals.analyze.powerSpectralDensity(signal, windowSize, overlap, samplingRate);
// Returns: (frequency vector, power spectral density vector)

// Autocorrelation
IVector<Double> autocorr = Signals.analyze.autocorrelation(signal);

// Cross-correlation
IVector<Double> crosscorr = Signals.analyze.crossCorrelation(signal1, signal2);
IVector<Double> crosscorr2 = Signals.analyze.crossCorrelation(signal1, signal2, maxLag);

// Spectrum
Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spec = Signals.analyze.spectrum(signal, samplingRate);
// Returns: (frequency vector, amplitude vector, phase vector)

// Short-time Fourier transform
IMatrix<Double> stft = Signals.analyze.shortTimeFourierTransform(signal, windowSize, hopSize, samplingRate);

// Signal-to-noise ratio
double snr = Signals.analyze.signalToNoiseRatio(signal, noise);

// Peak signal-to-noise ratio
double psnr = Signals.analyze.peakSignalToNoiseRatio(original, reconstructed);
```

---

## 11. Time Series Usage Patterns

### 11.1 TSA Entry

**Package**: `com.yishape.lab.math.timeseries.TSA`

**Core rules**:
- Two-tier facade: the top-level `TSA` class offers static factories and wrapper sub-domains
- `TSA.data()` creates `TimeSeriesData` (same pattern as `Linalg.vector()`)
- Sub-domains: `forecast`, `filter`, `decompose`, `cointegrate`, `plot`

### 11.2 Creating Time Series

```java
// From an IVector (same pattern as Linalg.vector)
TimeSeriesData ts = TSA.data(values, "price");

// From double[]
TimeSeriesData ts2 = TSA.data(new double[]{1.0, 2.0, 3.0}, "price");

// With timestamps
LocalDateTime[] timestamps = { /* ... */ };
TimeSeriesData ts3 = TSA.data(values, "price", timestamps);

// Or the TimeSeriesData static factories directly
TimeSeriesData ts4 = TimeSeriesData.of(values, "price");
TimeSeriesData ts5 = TimeSeriesData.of(values, 1.0, "price", LocalDateTime.now());
```

### 11.3 Forecasting (`TSA.forecast`)

```java
IVector<Double> y = ts.getVariable(0);

// Moving-average forecast (default 95% confidence)
ForecastResult sma = TSA.forecast.movingAverage(y, windowSize, forecastSteps);

// Exponential smoothing (confidence level configurable)
ForecastResult exp = TSA.forecast.expSmooth(y, alpha, forecastSteps, 0.95);

// Linear trend
ForecastResult linear = TSA.forecast.linearTrend(y, forecastSteps);

// ARIMA (p = AR order, d = differencing order, q = MA order)
ForecastResult arima = TSA.forecast.arima(y, p, d, q, forecastSteps);

// Seasonal
ForecastResult seasonal = TSA.forecast.seasonal(y, period, forecastSteps);

// Holt-Winters triple exponential smoothing
ForecastResult hw = TSA.forecast.holtWinters(y, alpha, beta, gamma, period, forecastSteps);

// GARCH
ForecastResult garch = TSA.forecast.garch(y, p, q, forecastSteps);

// State-space model
ForecastResult ssm = TSA.forecast.stateSpace(y, sigmaEta, sigmaZeta, sigmaEpsilon, forecastSteps);

// Automatic model selection
ForecastResult auto = TSA.forecast.auto(y, forecastSteps);
```

### 11.4 Decomposition (`TSA.decompose`)

```java
IVector<Double> y = ts.getVariable(0);

// Classical decomposition (additive model)
DecompositionResult classical = TSA.decompose.classical(y, period,
    TimeSeriesDecomposition.DecompositionModel.ADDITIVE);
// or MULTIPLICATIVE

// X-13 decomposition
DecompositionResult x13 = TSA.decompose.x13(y, period);

// STL decomposition
DecompositionResult stl = TSA.decompose.stl(y, period, seasonalWindow, trendWindow);

// Wavelet decomposition
DecompositionResult wavelet = TSA.decompose.wavelet(y, "haar", levels);
```

### 11.5 Filtering (`TSA.filter`)

```java
IVector<Double> y = ts.getVariable(0);

// Moving average
FilterResult ma = TSA.filter.movingAverage(y, windowSize);

// Exponential smoothing
FilterResult exp = TSA.filter.expSmooth(y, alpha);

// Gaussian
FilterResult gauss = TSA.filter.gaussian(y, sigma);

// Median
FilterResult median = TSA.filter.median(y, windowSize);

// Low-pass / high-pass / band-pass (default sampling rate = 1.0)
FilterResult lp = TSA.filter.lowPass(y, cutoffFreq, order);
FilterResult hp = TSA.filter.highPass(y, cutoffFreq, order);
FilterResult bp = TSA.filter.bandPass(y, lowFreq, highFreq, order);

// Adaptive filter
FilterResult adaptive = TSA.filter.adaptive(y, learningRate);
```

### 11.6 Cointegration Analysis (`TSA.cointegrate`)

```java
// Engle-Granger test
CointegrationAnalysis.EngleGrangerResult eg = TSA.cointegrate.engleGrangerTest(y, x, maxLags);

// Johansen test
CointegrationAnalysis.JohansenResult joh = TSA.cointegrate.johansenTest(data, maxLags, TrendType.CONSTANT);
// TrendType: CONSTANT, TREND, NONE

// Estimate the cointegrating relationship
CointegrationAnalysis.CointegratingRelationship cr = TSA.cointegrate.estimateCointegratingRelationship(y, x);

// Error-correction model
CointegrationAnalysis.ErrorCorrectionModel ecm = TSA.cointegrate.estimateECM(deltaY, deltaX, residuals, maxLags);
```

---

## 12. Plotting Usage Patterns

### 12.1 Plots Entry

**Package**: `com.yishape.lab.math.plot.Plots`

**Core rules**:
- **`Plots` is the only static factory entry for charting** (peer of `Linalg`, `Stats`); never `new` a backend class
- `Plots.of()`, `Plots.line(x, y)` and friends return an **`IPlot`** for chained configuration and display
- Rendering backend is chosen by **`PlotProvider`**: `JavaFx` (default), `Echarts`, `Svg`
- 3D plotting uses `Plots.of3d()`; the backend is `PlotProvider3d` (`JavaFx` / `EchartsGL`)

```java
// ✅ Correct: create a chart through Plots
Plots.line(x, y)
    .title("Line Chart Example")
    .xlabel("X")
    .ylabel("Y")
    .show();

// ✅ Correct: switch the global backend (affects later of()/line/scatter factories)
Plots.setProvider(PlotProvider.Echarts);

// ✅ Correct: pick a backend for one chart (does not change the global default)
IPlot webPlot = Plots.ofEcharts();
IPlot desktopPlot = Plots.ofJavaFx();
SvgPlot vectorPlot = Plots.ofSvg();

// ✅ Correct: list available theme names
List<String> themes = Plots.listThemes();

// ❌ Wrong: treating IPlot as a factory (IPlot is an interface)
// IPlot plot = ???;  // use Plots.of() or Plots.line(...)
```

### 12.2 Basic Charts

```java
// Line chart (Plots.line creates the plot and draws the first series; keep chaining to add more)
Plots.line(x, y)
   .title("Line Chart Example")
   .show();

// Multi-series line chart: append on an existing IPlot, or call the line factory repeatedly
IPlot plot = Plots.of();
plot.line(x, y1, labels1)
   .line(x, y2, labels2)
   .show();

// Scatter
Plots.scatter(x, y)
   .title("Scatter Example")
   .show();

// Bar
Plots.bar(x)
   .title("Bar Chart Example")
   .show();

// Grouped bar
Plots.bar(xticks, y, hue)
   .title("Grouped Bar")
   .show();

// Pie
Plots.pie(values)
   .title("Pie Example")
   .show();

// Pie with labels
Plots.pie(values, labels)
   .show();

// Histogram
Plots.hist(data, true)  // true = draw the fitted curve
   .title("Histogram Example")
   .show();
```

### 12.3 Statistical Charts

```java
// Box plot
Plots.boxplot(data, labels)
   .title("Box Plot")
   .show();

// Violin plot
Plots.violinplot(data, labels)
   .title("Violin Plot")
   .show();

// Candlestick (OHLC)
IMatrix ohlc = /* open, high, low, close */;
Plots.candlestick(ohlc, dates)
   .title("Candlestick")
   .show();
```

### 12.4 Polar Charts

```java
// Polar bar
Plots.polarBar(data, categories)
   .title("Polar Bar")
   .show();

// Polar line
Plots.polarLine(data, categories)
   .show();

// Polar scatter
Plots.polarScatter(data, categories)
   .show();
```

### 12.5 Advanced Charts

```java
// Heatmap
Plots.heatmap(data, xLabels, yLabels)
   .title("Heatmap")
   .show();

// Radar
Plots.radar(data, indicators)
   .title("Radar")
   .show();

// Gauge
Plots.gauge(value, max, min)
   .title("Gauge")
   .show();

// Funnel
Plots.funnel(data, labels)
   .title("Funnel")
   .show();

// Graph (node-link)
Plots.graph(nodes, links)
   .title("Graph")
   .show();

// Parallel coordinates
Plots.parallel(data, dimensions)
   .title("Parallel Coordinates")
   .show();
```

### 12.6 Fluent Configuration

```java
Plots.line(x, y)
   .title("Title", "Subtitle")     // title + subtitle
   .xlabel("X label")
   .ylabel("Y label")
   .size(800, 600)                 // chart size
   .theme("dark")                  // theme
   .setPalette("viridis")          // palette
   .show();

// Saving (methods live on IPlot, called on the instance returned by the Plots factory)
Plots.line(x, y).saveAsHtml("chart.html");
Plots.line(x, y).saveAsPng("chart.png");
Plots.line(x, y).saveAsSvg("chart.svg");
Plots.line(x, y).saveAsPdf("chart.pdf");
```

### 12.7 Special Charts (Map / Tree Structures)

```java
// Sankey
List<Map<String, Object>> nodes = /* ... */;
List<Map<String, Object>> links = /* ... */;
Plots.sankey(nodes, links)
   .title("Sankey")
   .show();

// Sunburst
Plots.sunburst(hierarchicalData)
   .show();

// Theme river
Plots.themeRiver(multiSeriesData, categories)
   .show();

// Tree
Plots.tree(treeData)
   .show();

// Treemap
Plots.treemap(hierarchicalData)
   .show();
```

### 12.8 Division of Labour: `Plots` vs `IPlot`

| Layer | Type | Responsibility |
|------|------|------|
| Entry | `Plots` | Static factories, `setProvider`, one-line chart constructors |
| Contract | `IPlot` | Chained configuration, `show()`, export HTML/PNG/SVG/PDF |
| Implementation | `JavaFxPlot` / `EchartsPlot` / `SvgPlot` | Not a user dependency; selected via `PlotProvider` |

---

## 13. Common Pitfalls and How to Avoid Them

### 13.1 Matrix/Vector Shape Errors

```java
// ❌ Wrong: dimension mismatch
IMatrix<Double> A = Linalg.rand(3, 4);
IVector<Double> v = Linalg.rand(5);  // length 5 != A's column count 4
IVector<Double> c = A.mmul(v);       // runtime error

// ✅ Right: make the shapes agree
IVector<Double> v = Linalg.rand(4);  // length 4 == A's column count
IVector<Double> c = A.mmul(v);       // OK
```

> **Note** — `IMatrix.mmul(IVector)` returns an `IVector`, not an `IMatrix`.
> Use `A.mmul(B)` only when `B` is a matrix.

### 13.2 Type Mismatches

```java
// ❌ Wrong: mixing Double and Float
IMatrix<Double> A = Linalg.eye(3);
IMatrix<Float> B = /* cannot assign Double to Float */;

// ✅ Right: convert explicitly
IFloatMatrix B = A.toFloatMatrix();
```

### 13.3 Optimizer Errors

```java
// ❌ Wrong: objective and gradient disagree
IObjectiveFunction obj = x -> x.dotValue(x);
IGradientFunction grad = x -> x.scale(3.0);  // should be 2x, not 3x

// ✅ Right: keep them mathematically consistent
IObjectiveFunction obj = x -> x.dotValue(x);      // f(x) = x·x
IGradientFunction grad = x -> x.scale(2.0);       // grad f(x) = 2x
```

### 13.4 Sparse Matrix Errors

```java
// ❌ Wrong: out-of-range sparse access
ISparseMatrix sparse = Linalg.sparseEye(5);
double v = sparse.get(10, 10);  // out of range!

// ✅ Right: respect the declared shape
int n = sparse.rows();  // or cols()
double v = sparse.get(Math.min(10, n - 1), Math.min(10, n - 1));
```

> **Note** — `ISparseMatrix` is read-mostly: it exposes `get(row, col)` but
> no in-place `set(row, col, value)`. Build a new sparse matrix (e.g. via
> `sparseFromCOO`) when you need different entries.

### 13.5 Machine Learning Pipeline Errors

```java
// ❌ Wrong: swapping train and test
IClassifier clf = ML.clf.logisticRegression().fit(Xtest, ytest);  // oops!
String[] pred = clf.predictBatch(Xtrain);  // should be Xtest

// ✅ Right: fit on train, predict on test
IClassifier clf = ML.clf.logisticRegression().fit(Xtrain, ytrain);
String[] pred = clf.predictBatch(Xtest);
```

### 13.6 Plotting Entry Errors

```java
// ❌ Wrong: treating IPlot as a factory, or new-ing a backend directly
// IPlot plot = new JavaFxPlot();
// plot.line(x, y).show();  // always enter through Plots

// ✅ Right: Plots creates, IPlot is only for chained configuration
Plots.line(x, y).title("Example").show();
Plots.setProvider(PlotProvider.Echarts);  // switch backend when a web chart is needed
```

---

## 14. Performance Notes

### 14.1 Hot-Path Optimization

On hot paths, work with raw arrays (`double[]` / `float[]`) to avoid `IVector`
wrapping overhead:

```java
// High-performance path: raw arrays
float[] a = new float[]{1f, 2f, 3f};
float[] b = new float[]{4f, 5f, 6f};
float dotProduct = Linalg.dot(a, b);  // SIMD-accelerated, no IVector allocated

float sqDist = Linalg.squaredDistance(a, b);  // squared Euclidean distance
```

Measured on this machine: `Linalg.dot(a, b)` = `32.0`,
`Linalg.squaredDistance(a, b)` = `27.0` for the arrays above (exact).

### 14.2 Double vs Float

- **Default to `Double`**: more precision
- **Use `Float` when memory-bound**: halves the footprint
- **Prefer `Float` for accelerated kernels**: SIMD throughput is higher

### 14.3 Avoid Needless Copies

```java
// ❌ Wrong: copying every iteration
IMatrix<Double> A = Linalg.rand(1000, 1000);
for (int i = 0; i < 100; i++) {
    IMatrix<Double> B = A.copy();  // copies every time
    // ...
}

// ✅ Right: copy on demand
IMatrix<Double> A = Linalg.rand(1000, 1000);
IMatrix<Double> B = A.copy();  // copy once, when needed
```

### 14.4 Prefer Batch Operations

```java
// ✅ Right: bulk-construct the index (via the VI factory)
VecSearchOption options = VecSearchOption.hnsw(16, 200, 200);
IMutableDoubleVecIdx index = VI.build(vectors, ids, options);

// ❌ Wrong: adding vectors one at a time after construction
for (String id : ids) {
    index.add(id, /* single vector */);
}
```

---

## Appendix A: Complete Import List

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;

import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;

import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;
import com.yishape.lab.math.ml.reg.IRegression;
import com.yishape.lab.math.ml.preprocessing.ITransform;
import com.yishape.lab.math.ml.clu.IClustering;
import com.yishape.lab.math.ml.dml.DmlMetric;

import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.IOnlineOptimizer;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;

import com.yishape.lab.math.vecidx.VI;
import com.yishape.lab.math.vecidx.IVecIdx;
import com.yishape.lab.math.vecidx.IDisMetric;
import com.yishape.lab.math.vecidx.IMutableDoubleVecIdx;
import com.yishape.lab.math.vecidx.SearchHit;
import com.yishape.lab.math.vecidx.VecSearchOption;
import com.yishape.lab.math.vecidx.IdxType;
import com.yishape.lab.math.vecidx.distance.DmlMetricAdapter;

import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

import com.yishape.lab.math.timeseries.TSA;
import com.yishape.lab.math.timeseries.TimeSeriesData;
import com.yishape.lab.math.timeseries.ForecastResult;

import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotProvider;
```

> **Note** — the legacy import `com.yishape.lab.math.ml.dr.IDimReduction` does
> not exist (measured: `ClassNotFoundException`).
> Use `com.yishape.lab.math.ml.preprocessing.ITransform` instead.

## Appendix B: Quick Reference Card

### Linalg

| Task | Code |
|------|------|
| 3x3 zero matrix | `Linalg.zeros(3, 3)` |
| 3x3 identity | `Linalg.eye(3)` |
| Random matrix | `Linalg.rand(3, 4)` |
| Create a vector | `Linalg.vector(new double[]{1,2,3})` |
| Matrix multiply | `A.mmul(B)` |
| Transpose | `A.t()` |
| Inverse | `A.inv()` |
| Solve a linear system | `Linalg.solve(A, b)` |

### ML

| Task | Code |
|------|------|
| PCA | `ML.dr.pca(k).fitTransform(X)` |
| K-Means clustering | `ML.clu.kMeans(k).fitPredict(X)` |
| Logistic regression | `ML.clf.logisticRegression().fit(X, y)` |
| Standardize features | `ML.preproc.standardScaler().fitTransform(X)` |

### Opts

| Task | Code |
|------|------|
| Create L-BFGS | `Opts.lbfgs()` |
| Create Adam | `Opts.onlineAdam()` |
| Create an LP solver | `Opts.linProgSolver()` |
| Run an optimization | `optimizer.optimize(x0, obj, grad)` |

### VI

| Task | Code |
|------|------|
| Build a vector index | `VI.build(data, ids, options)` |
| Automatic index type | `VI.build(data, ids, VecSearchOption.DEFAULT)` |
| Search nearest neighbours | `index.search(query, k)` |

### Signals

| Task | Code |
|------|------|
| Generate a sine wave | `Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0)` |
| FFT | `Signals.xform.fft(complexSignal)` |
| Power spectral density | `Signals.analyze.powerSpectralDensity(signal, window, overlap, samplingRate)` |
| Low-pass filter | `Signals.filt.butterworthLowPass(signal, cutoffFreq, samplingRate, order)` |

### TSA

| Task | Code |
|------|------|
| Create a time series | `TSA.data(values, "price")` |
| ARIMA forecast | `TSA.forecast.arima(y, p, d, q, steps)` |
| Exponential smoothing | `TSA.forecast.expSmooth(y, alpha, steps)` |
| STL decomposition | `TSA.decompose.stl(y, period, seasonalWindow, trendWindow)` |
| Low-pass filter | `TSA.filter.lowPass(y, cutoffFreq, order)` |
| Cointegration test | `TSA.cointegrate.engleGrangerTest(y, x, maxLags)` |

### Plots

| Task | Code |
|------|------|
| Create a plot instance | `Plots.of()` |
| Line chart | `Plots.line(x, y).title("Title").show()` |
| Scatter chart | `Plots.scatter(x, y).show()` |
| Histogram | `Plots.hist(data, true).show()` |
| Switch to ECharts | `Plots.setProvider(PlotProvider.Echarts)` |
| Save HTML | `Plots.line(x, y).saveAsHtml("chart.html")` |

---

*Document version: 1.3*
*Last updated: 2026-10-07*

## See Also

- [API-Reference.md](API-Reference.md) -- public class and method reference for the facade surface
- [HPC-Performance.md](HPC-Performance.md) -- native backends, SIMD, and benchmark detail
- [YSD-Model-Serialization.md](YSD-Model-Serialization.md) -- model save/load format used by `ML.clf.saveClassifier`
- [Matrix-Operations.md](Matrix-Operations.md) -- `IMatrix` creation, decompositions and solvers behind `Linalg`
- [Vector-Operations.md](Vector-Operations.md) -- `IVector` data used throughout the examples
- [Machine-Learning.md](Machine-Learning.md) -- `ML` classifiers, regressors, clustering and preprocessing
- [Optimization-Algorithms.md](Optimization-Algorithms.md) -- `Opts` unconstrained optimizers and `OptResult`
- [Statistics-Operations.md](Statistics-Operations.md) -- `Stats` distributions and hypothesis tests
- [Signal-Processing.md](Signal-Processing.md) -- `Signals.gen` / `filt` / `xform` / `analyze`
- [Time-Series-Analysis.md](Time-Series-Analysis.md) -- `TSA` forecasting, decomposition and cointegration
- [Visualization-Plotting.md](Visualization-Plotting.md) -- `Plots` chart catalogue and backends
- [DataFrame-Operations.md](DataFrame-Operations.md) -- `DataFrame` CSV I/O and missing-value handling
- [DML-Operations.md](DML-Operations.md) -- distance metric learning feeding `VI` indexes
- [Sparse-Operations.md](Sparse-Operations.md) -- `ISparseMatrix` formats and solvers
- [Autodiff-Reference.md](Autodiff-Reference.md) -- `AD` facade for gradient-based optimization
