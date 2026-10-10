# API Reference

**English** | [简体中文](../zh/API-Reference.md)

Public class and method reference for the `yishape-math` library — linear algebra,
statistics, machine learning, optimization, autodiff, time series, and plotting.
Signatures below are transcribed from the source tree; the source under
`src/main/java` is the final authority.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Recommended Public APIs](#recommended-public-apis)
- [Main Functional Modules](#main-functional-modules)
- [Core Factory Classes](#core-factory-classes)
  - [Linalg](#linalg)
  - [Stats](#stats)
  - [Plots](#plots)
  - [Opts](#opts)
  - [AD](#ad)
  - [TSA](#tsa)
- [Core Interfaces](#core-interfaces)
  - [IVector](#ivector)
  - [IMatrix](#imatrix)
  - [IPlot](#iplot)
  - [IOptimizer](#ioptimizer)
  - [IRegression](#iregression)
  - [IClassifier](#iclassifier)
  - [ITransform](#itransform)
- [Optimization Algorithms](#optimization-algorithms)
- [Dimensionality Reduction](#dimensionality-reduction)
- [Machine Learning](#machine-learning)
- [Data Structures](#data-structures)
- [High-Performance Computing](#high-performance-computing)
- [Data Visualization](#data-visualization)
- [Math Utilities](#math-utilities)
- [Enums](#enums)
- [Data Types](#data-types)
- [Usage Guidelines](#usage-guidelines)
- [Time Series Analysis](#time-series-analysis)
- [See Also](#see-also)

## Overview

`yishape-math` is a Java 25 numerical computing library. Every entry point goes
through one of the static facades — `Linalg`, `DataFrame`, `Stats`, `ML`, `Opts`,
`AD`, `Signals`, `TSA`, `Plots`, `VI` — and APIs return interface types
(`IMatrix`, `IVector`, `IPlot`, …) rather than concrete implementation classes.
Prefer the facades; do not `new RereXXX()`.

## Quick Start

A complete, runnable class exercising the main facades. Compiled and run against
`target/classes`; measured output follows the listing.

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.reg.IRegression;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;

public class QuickStart {
    public static void main(String[] args) {
        // Linear algebra
        IDoubleMatrix A = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});
        IDoubleVector v = Linalg.vector(new double[]{1, 2, 3});
        System.out.println("A.rowSums()=" + java.util.Arrays.toString(A.rowSums().toDoubleArray()));
        System.out.println("v.sumValue()=" + v.sumValue());

        // Statistics
        NormalDistribution normal = Stats.norm(0, 1);
        System.out.println("normal.pdf(0)=" + normal.pdf(0));
        System.out.println("normal.cdf(1.96)=" + normal.cdf(1.96));

        // Machine learning — linear regression
        IDoubleMatrix X = Linalg.matrix(new double[][]{
            {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}});
        IDoubleVector y = Linalg.vector(new double[]{2.1, 3.9, 6.2, 7.8, 10.1});
        IRegression reg = ML.reg.linear(0.0, 0.0);
        reg.fit(X, y);
        double yhat = reg.predict(Linalg.vector(new double[]{6, 1}));
        System.out.println("predict([6,1])=" + yhat);

        // Plotting
        IPlot plot = Plots.of(640, 400);
        plot.line(Linalg.vector(new double[]{0, 1, 2, 3}),
                  Linalg.vector(new double[]{0, 1, 4, 9}))
            .title("y = x squared");
        System.out.println("plot.class=" + plot.getClass().getSimpleName());

        // Automatic differentiation
        IDiffVector x = AD.vector(new double[]{3.0, 4.0});
        IDiffVector loss = x.pow(2.0f).sum();
        loss.backward();
        IFloatVector grad = x.getGradient();
        System.out.println("grad=" + java.util.Arrays.toString(grad.toDoubleArray()));
    }
}
```

Measured stdout (`≈` marks float-rounding results):

```
A.rowSums()=[3.0, 7.0]
v.sumValue()=6.0
normal.pdf(0)=0.3989422804014327
normal.cdf(1.96)=0.9750021738917761
predict([6,1])≈11.99
plot.class=SvgPlot
grad=[6.0, 8.0]
```

## Recommended Public APIs

**Core factory classes**

- **`Linalg`** — linear algebra factory for matrices and vectors (**recommended**)
- **`Stats`** — statistics factory for distributions and tools (**recommended**)
- **`Plots`** — plotting factory for charts (**recommended**)
- **`AD`** — autodiff factory for variables and differentiation (**recommended**)
- **`ML`** — machine learning facade with `.clf` `.reg` `.dr` `.clu` `.dml` `.preproc` (**recommended**)
- **`Opts`** — optimization and linear programming entry point (**recommended**)
- **`TSA`** — time series entry point (`TSA.data()` plus `.forecast` `.filter` `.decompose` `.cointegrate`) (**recommended**)
- **`RereMathUtil`** — math utilities (conversions, special functions, RNG)

**Core interfaces**

- **`IMatrix<T>` / `IVector<T>`** — matrix and vector operations; primary linear algebra API
- **`IDoubleMatrix` / `IFloatMatrix` / `IDoubleVector` / `IFloatVector`** — precision specializations
- **`IPlot`** — plotting API (2D chart families, styling, export)
- **`IRegression` / `IClassifier` / `ITransform<T>`** — regression, classification, and transform interfaces
- **`IOptimizer` / `IObjectiveFunction` / `IGradientFunction`** — optimization contracts
- **`IDiffVector` / `IDiffMatrix` / `IDiffTensor`** — autodiff variable interfaces

### Internal implementation classes

Concrete classes such as `RereLinearRegression`, `RereLogisticRegression`,
`RerePCA`, `RereTSNE`, `RereUMAP`, `RereSVD`, `RereLBFGS`, `SvgPlot`,
`DoubleVectorComputer`, and `FloatVectorComputer` are framework internals.
Program against the interfaces and the facades; swapping an implementation
should not require renaming types at the call site.

## Main Functional Modules

### 1. Linear algebra

`Linalg` creates matrices and vectors; `IMatrix` / `IVector` are the operating
interfaces. Sparse support via `ISparseMatrix` (COO/CSR/CSC),
`ISparseLinearSolver` (CG/BiCGStab/GMRES), `ISparsePreconditioner` (ILU(0)).
`Linalg.toeplitz(...)` builds Toeplitz matrices.

### 2. Statistical analysis

`Stats` creates probability distributions (normal, t, chi-squared, F, Beta,
Gamma, Poisson, Bernoulli, binomial, geometric, negative binomial, discrete
uniform, exponential, uniform). Estimation and hypothesis testing live on
`Stats.estimator` and `Stats.tester`; ANOVA on `Stats.anova`.

### 3. Machine learning

- `ML.reg` — regression factory (`linear()`, `linear(l1, l2)`, …)
- `ML.clf` — classification factory (`logisticRegression()`, `randomForest()`, `xGboost()`, `kNN(k)`, `decisionTree()`, `linearSvm()`, `ensembleClassifier(...)`, `loadClassifier(path)`)
- `ML.dr` — dimensionality reduction (`pca(n)`, `svd(n)`, `tsne(n)`, `umap(n)`, `fa(n)`, `nmf(n)`, `kernelPca(...)`)
- `ML.clu` — clustering (`kMeans(k)`, `kMeans(seed)`, `gmm(k)`, `clusteringMetrics(...)`, `loadClustering(path)`, `saveClustering(model, path)`)
- `ML.dml` — distance metric learning (`diagDml(...)`, `lmnn(...)`, proprietary DDML, …)
- `ML.preproc` — preprocessing (`standardScaler()`, `minMaxScaler()`, `robustScaler()`, …)

### 4. Data visualization

`Plots` is the static factory; `IPlot` is the plot interface (Chart2d +
ChartStyleConfig + ChartExport). Default backend is SVG (`SvgPlot`); JavaFX and
ECharts backends are selectable via `Plots.ofJavaFx` / `Plots.ofEcharts`.

### 5. Optimization

`Opts` is the unified entry: `Opts.lbfgs()`, `Opts.onlineAdam()`,
`Opts.simplexLinProgSolver()`, `Opts.intLinProgSolver()`. Multi-criteria
sub-facades: `Opts.mclp` and `Opts.mcqp`.

### 6. Automatic differentiation

`AD` is the unified entry: `AD.vector(...)`, `AD.matrix(...)`, `AD.tangent(...)`,
`AD.jacobian(...)`, `AD.optimize(...)`, `AD.odeint(...)`, `AD.checkGradient(...)`,
`AD.render(...)`, plus sparse / complex / mixed-precision factories.

### 7–11. Other modules

- **Dimensionality reduction** — `ML.dr.pca / svd / tsne / umap` returning `ITransform<Double>`
- **Data structures** — `DataFrame`, `Column`, `ColumnType`, `Tuple2`–`Tuple9`
- **Math utilities** — `RereMathUtil` (type conversion, special functions, combinatorics, RNG)
- **Time series** — `TSA` facade plus `TimeSeriesData`, `TimeSeriesAnalyzer`, `TimeSeriesForecasting`, `TimeSeriesFiltering`, `TimeSeriesDecomposition`
- **Signal processing** — `Signals` facade (`Signals.gen`, `.filt`, `.xform`, `.analyze`); see [Signal-Processing.md](Signal-Processing.md)

### 12. Broadcasting and dense-array APIs

- **`IMatrix`** — `broadcastShape`, `broadcastTo`, `broadcastElementWise` for
  `double[][]` / `IMatrix<Double>` / `float[][]`. For two `IMatrix<Float>`
  operands use `IFloatMatrix.broadcastElementWise` (type erasure).
- **`IDoubleMatrix` / `IFloatMatrix`** — `broadcast*` aligned with `IMatrix`.
- **`IMatrix` / `IVector`** — matrix multiply, transpose, row sums; vector
  `fancyGet` / `booleanGet` / `repeat`.
- **`IVector`** statics — `histogram`, `digitize`, `polyfit`, `where`
  (raw `double[]`/`float[]` and vector overloads; two-vector `polyfit` returns
  `IVector<? extends Number>`; see `IVector.HistogramResult`).
- **`NpyArrayIO`** — `.npy` read/write, pairs with `Linalg.matrix` / `IMatrix`.
- Real FFT: `RereFFT`.
- Examples: opening **Quick reference: broadcasting and related APIs** in
  [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md).

## Core Factory Classes

### Linalg

`com.yishape.lab.math.linalg.Linalg` — static factory for matrices and vectors.

```java
public class Linalg {
    // Matrix creation — double[][] and float[][] plus boxed variants.
    // There is NO matrix(int[][]) overload: convert to float[][] / double[][]
    // or use a boxed array.
    static IDoubleMatrix matrix(double[][] array);
    static IFloatMatrix matrix(float[][] array);
    static IDoubleMatrix matrix(Double[][] array);
    static IFloatMatrix matrix(Float[][] array);

    // Special matrices
    static IDoubleMatrix zeros(int rows, int cols);
    static IDoubleMatrix ones(int rows, int cols);
    static IDoubleMatrix eye(int size);
    static IDoubleMatrix rand(int rows, int cols);
    static IDoubleMatrix randn(int rows, int cols);
    static <T extends Number> IMatrix<T> diag(IVector diagonal);

    // Vector creation. vector(int[]) EXISTS and returns IVector<T>.
    static IDoubleVector vector(double[] array);
    static IFloatVector vector(float[] array);
    static <T extends Number> IVector<T> vector(int[] array);

    // Special vectors (double variants; Class<T> overloads for other types)
    static IDoubleVector zeros(int length);
    static IDoubleVector ones(int length);
    static IDoubleVector rand(int length);
    static IDoubleVector randn(int length);
    static IDoubleVector range(int start, int end);
    static IDoubleVector range(int start, int end, int step);
    static IDoubleVector linspace(double start, double stop, int num);
    static IDoubleVector logspace(double start, double stop, int num);

    // Kronecker product, equivalent to a.kron(b)
    static <T extends Number> IMatrix<T> kron(IMatrix<T> a, IMatrix<T> b);

    // Toeplitz builder
    static IMatrix<Double> toeplitz(double[] column);
    static IMatrix<Double> toeplitz(double[] column, double[] row);

    // Solvers
    static IVector<Double> solve(IMatrix<Double> a, IVector<Double> b);
}
```

### Stats

`com.yishape.lab.math.stats.Stats` — distributions and statistical tools.
Note the hypothesis-testing field is **`tester`**, not `testor`.

```java
public class Stats {
    // Continuous distributions
    static NormalDistribution norm();                          // N(0, 1)
    static NormalDistribution norm(double mean, double stdDev);
    static StudentDistribution t(double degreesOfFreedom);
    static UniformDistribution uniform(double min, double max);
    static ExponentialDistribution exponential(double lambda);
    static Chi2Distribution chi2(double degreesOfFreedom);
    static FDistribution f(double df1, double df2);
    static BetaDistribution beta(double alpha, double beta);
    static GammaDistribution gamma(double shape, double scale);

    // Discrete distributions
    static BernoulliDistribution bernoulli(double p);
    static BinomialDistribution binomial(int n, double p);
    static DiscreteUniformDistribution discreteUniform(int min, int max);
    static GeometricDistribution geometric(double p);
    static NegativeBinomialDistribution negativeBinomial(int r, double p);
    static PoissonDistribution poisson(double lambda);

    // Statistical tools (instance fields)
    static ParameterEstimation estimator;   // parameter estimation
    static HypothesisTesting tester;        // hypothesis testing (field: tester)
    static ANOVA anova;                     // analysis of variance

    // Correlation helpers
    static <T extends Number> double corr(IVector<T> x1, IVector<T> x2);
    static <T extends Number> double cov(IVector<T> x1, IVector<T> x2);
}
```

### Plots

`com.yishape.lab.math.plot.Plots` — static plotting factory. Every factory and
chart shortcut returns **`IPlot`** (or `SvgPlot` / `I3dPlot` where noted).
There is no `RerePlot` class.

```java
public final class Plots {
    // Create a plot object — all return IPlot
    static IPlot of();
    static IPlot of(int width, int height);
    static IPlot of(int width, int height, String theme);
    static IPlot of(PlotProvider provider);

    // Backend selectors
    static IPlot ofJavaFx(int width, int height);
    static IPlot ofEcharts(int width, int height);
    static SvgPlot ofSvg(int width, int height);      // SVG extras available
    static I3dPlot of3d(int width, int height);

    // Chart-type shortcuts — all return IPlot
    static IPlot line(IVector<?> x, IVector<?> y);
    static IPlot line(IVector<?> x);
    static IPlot line(IVector<?> x, IVector<?> y, List<String> hue);
    static IPlot scatter(IVector<?> x, IVector<?> y);
    static IPlot scatter(IVector<?> x, IVector<?> y, List<String> hue);
    static IPlot pie(IVector<?> x);
    static IPlot bar(IVector<?> x);
    static IPlot bar(IVector<?> x, List<String> hue);
    static IPlot bar(List<String> xticks, IVector<?> y);
    static IPlot hist(IVector<?> x, boolean fittingLine);

    // Polar charts
    static IPlot polarBar(IVector<?> data, List<String> categories);
    static IPlot polarLine(IVector<?> data, List<String> categories);
    static IPlot polarScatter(IVector<?> data, List<String> categories);

    // Advanced charts
    static IPlot heatmap(IMatrix<?> data, List<String> xLabels, List<String> yLabels);
    static IPlot radar(IVector<?> data, List<String> indicators);
    static IPlot gauge(double value, double max, double min);   // arg order: value, max, min
    static IPlot boxplot(IVector<?> data);
    static IPlot violinplot(IVector<?> data);                   // name is violinplot, not violin
    static IPlot candlestick(IMatrix<?> data, List<String> dates);
    static IPlot funnel(IVector<?> data, List<String> labels);
    static IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    static IPlot sunburst(List<Map<String, Object>> data);
    static IPlot treemap(List<Map<String, Object>> data);
    static IPlot tree(List<Map<String, Object>> data);
    static IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    static IPlot parallel(IMatrix<?> data, List<String> dimensions);
    static IPlot themeRiver(List<Map<String, Object>> data, List<String> categories);

    // Themes
    static List<String> listThemes();
    static void registerTheme(String name, ThemeManager.Theme theme);
}
```

> **Caution — `RerePlot` does not exist.** Older drafts of this manual listed a
> class `RerePlot` with constructors `RerePlot()`, `RerePlot(int, int)`,
> `RerePlot(int, int, String)` and documented `Plots.of(...)` as returning
> `RerePlot`. That type is not on the classpath.
>
> Broken call as previously written:
> ```java
> import com.yishape.lab.math.plot.RerePlot;
> RerePlot plot = Plots.of(800, 600);
> ```
> Measured compile failure (`javac -J-Duser.language=en`):
> ```
> error: cannot find symbol
> import com.yishape.lab.math.plot.RerePlot;
>                                 ^
>   symbol:   class RerePlot
>   location: package com.yishape.lab.math.plot
> 2 errors
> ```
> Working alternative actually run:
> ```java
> IPlot plot = Plots.of(800, 600);
> System.out.println("P_A_OK class=" + plot.getClass().getSimpleName());
> ```
> Measured output:
> ```
> P_A_OK class=SvgPlot
> ```
> `Plots.of()`, `Plots.of(640, 400)`, and `Plots.of(800, 600)` all return
> `IPlot` (runtime class `SvgPlot`). Use `Plots.ofSvg(...)` when you need the
> SVG-only extras listed under [Data Visualization](#data-visualization).

### Opts

`com.yishape.lab.math.optimize.Opts` — optimization and linear programming.

```java
public class Opts {
    static IOptimizer lbfgs();
    static IOptimizer lbfgs(double tolerance, int maxSteps);
    static IOptimizer owlqn();
    static IOptimizer conjugateGradient();
    static IOnlineOptimizer onlineAdam();
    static ILinProgSolver simplexLinProgSolver();
    static IIntegerProg intLinProgSolver();

    static MclpWrapper mclp;   // multi-criteria linear programming
    static McqpWrapper mcqp;   // multi-criteria quadratic programming
}
```

### AD

`com.yishape.lab.math.autodiff.AD` — automatic differentiation.

```java
public class AD {
    // Variable factories
    static IDiffVector vector(double... data);
    static IDiffMatrix matrix(double[][] data);
    static IDiffTensor tensor(double[] data, int... shape);
    static IDiffSparseMatrix sparse(ISparseMatrix data);
    static IDiffComplex complex(IComplexVector data);
    static IDiffVector diffFloat(float[] data);            // mixed precision

    // Constants and higher-order
    static IDiffVector constant(double scalar);
    static IDiffVector[] grad(IDiffVector output, IDiffVector... inputs);

    // Operator fusion / checkpointing
    static FusedOps fuse(IDiffVector x);
    static IDiffVector elementwise(IDiffVector x, Function<IDiffVector, IDiffVector> fn);
    static IDiffVector checkpoint(Function<IDiffVector, IDiffVector> fn, IDiffVector x);

    // Neural ODE
    static IDiffVector odeint(Function<IDiffVector, IDiffVector> dynamics,
                              IDiffVector z0, double t0, double t1, double dt);

    // Graph tools
    static String render(IDiffVector root);                // Graphviz DOT
    static GraphOptimizer.GraphStats graphStats(IDiffVector x);

    // Forward mode / vmap / checking
    static IDiffVector tangent(IDiffVector primal, IDiffVector tangent);
    static IFloatMatrix jacobian(Function<IDiffVector, IDiffVector> fn, IDiffVector x);
    static IDiffVector[] vmap(Function<IDiffVector, IDiffVector> fn,
                              List<? extends IDiffVector> xs);
    static boolean checkGradient(Function<IDiffVector, IDiffVector> lossFn,
                                 IDiffVector x, double tolerance);

    // Optimizer integration
    static OptResult optimize(IDiffVector initX,
                              Function<IDiffVector, IDiffVector> lossBuilder,
                              IOptimizer optimizer);
}
```

### TSA

`com.yishape.lab.math.timeseries.TSA` — time series entry point.

```java
public final class TSA {
    static ForecastWrapper forecast;
    static FilterWrapper filter;
    static DecomposeWrapper decompose;
    static CointegrateWrapper cointegrate;

    static TimeSeriesData data(IVector<Double> values, String name);
    static TimeSeriesData data(double[] values, String name);
    static TimeSeriesData data(IVector<Double> values, String name,
                               LocalDateTime[] timestamps);
    static TimeSeriesData data(IMatrix<Double> values, String[] names,
                               LocalDateTime[] timestamps);
}
```

## Core Interfaces

### IVector

`IVector<T extends Number>` is the vector contract; `IDoubleVector` (`T=Double`)
and `IFloatVector` (`T=Float`) are the precision specializations. Scalar-returning
helpers use the `*Value()` suffix (`sumValue()`, `meanValue()`, `norm2Value()`, …);
the unsuffixed names return a vector-shaped result for chaining.

```java
public interface IVector<T extends Number> {
    // Factories
    static IDoubleVector of(double[] array);
    static IFloatVector of(float[] array);
    static <T extends Number> IVector<T> of(int[] array);   // int[] overload EXISTS
    static IVector<Double> zeros(int length);
    static IVector<Double> ones(int length);

    // Basic properties
    int length();
    double[] toDoubleArray();
    int[] toIntArray();

    // Element access
    double get(int index);                     // primitive double
    void set(int index, double value);         // void, not chainable
    IVector<T> slice(int start, int end);
    IVector<T> slice(int[] indices);
    IVector<T> fancyGet(int[] indices);
    IVector<T> booleanGet(boolean[] mask);

    // Arithmetic (element-wise, returns new vector)
    IVector<T> add(IVector<T> other);
    IVector<T> subtract(IVector<T> other);
    IVector<T> multiply(IVector<T> other);
    IVector<T> divide(IVector<T> other);

    // Linear algebra
    IVector<T> dot(IVector<T> other);          // vector-shaped result
    double dotValue(IVector<T> other);         // scalar inner product
    IVector<T> dot(IMatrix<T> matrix);         // row @ matrix
    IVector<T> norm1();
    IVector<T> norm2();
    double norm1Value();
    double norm2Value();
    IVector<T> normalize();
    double cosineSimilarity(IVector<T> other);
    double euclideanDistance(IVector<T> other);
    double manhattanDistance(IVector<T> other);

    // Statistics — vector-shaped; use *Value() for scalars
    IVector<T> sum();
    IVector<T> mean();
    IVector<T> min();
    IVector<T> max();
    IVector<T> std();
    double sumValue();
    double meanValue();
    double minValue();
    double maxValue();
    double stdValue();
    double varValue();

    // Element-wise functions
    IVector<T> abs();
    IVector<T> sqrt();
    IVector<T> exp();
    IVector<T> log();
    IVector<T> pow(double exponent);
    IVector<T> sin();
    IVector<T> cos();
    IVector<T> tan();

    // Sorting
    IVector<T> sort();
    int[] argsort();
    IVector<T> repeat(int times);

    // Static helpers
    static HistogramResult histogram(double[] data, int bins);
    static int[] digitize(double[] data, double[] bins);
    static double[] polyfit(double[] x, double[] y, int degree);
    static IVector<? extends Number> polyfit(
            IVector<? extends Number> x, IVector<? extends Number> y, int degree);
    static double[] where(boolean[] mask, double ifTrue, double ifFalse);
}
```

### IMatrix

`IMatrix<T extends Number>` is the matrix contract. `set(int, int, double)` is
`void`. Decomposition access is `eigen()` (plus short aliases `qrEigen()` /
`qrEigenDecomposition()`). Row/column reductions are `rowSums()` / `sum(int)` /
`mean(int)`.

```java
public interface IMatrix<T extends Number> {
    // Factories (via Linalg or IMatrix.of)
    static IDoubleMatrix of(double[][] array);
    static IFloatMatrix of(float[][] array);
    static IMatrix<Double> zeros(int rows, int cols);
    static IMatrix<Double> ones(int rows, int cols);
    static IMatrix<Double> eye(int size);

    // Basic properties
    int getRowNum();
    int getColNum();
    double[][] toDoubleArray();

    // Element access
    double get(int row, int col);
    void set(int row, int col, double value);           // void
    IVector<T> getRow(int row);
    IVector<T> getColumn(int col);
    IMatrix<T> slice(int startRow, int endRow, int startCol, int endCol);

    // Arithmetic
    IMatrix<T> add(IMatrix<T> other);
    IMatrix<T> subtract(IMatrix<T> other);
    IMatrix<T> multiply(IMatrix<T> other);              // element-wise
    IMatrix<T> divide(IMatrix<T> other);

    // Matrix operations
    IMatrix<T> mmul(IMatrix<T> other);                  // matrix multiply
    IVector<T> mmul(IVector<T> vector);                 // matrix-vector
    IMatrix<T> mmul(double scalar);                     // scalar multiply
    double frobeniusInnerProduct(IMatrix<T> other);     // sum(A*B), same shape
    IMatrix<T> transpose();                             // returns new matrix
    IMatrix<T> inverse();
    double determinant();
    double trace();
    int rank();

    // Decompositions and norms
    Tuple2<IVector<T>, IMatrix<T>> eigen();             // eigenvalues, eigenvectors
    Tuple2<IVector<T>, IMatrix<T>> qrEigen();           // alias of eigen()
    Tuple3<IMatrix<T>, IVector<T>, IMatrix<T>> svd();
    double frobeniusNorm();
    double norm1();
    double norm();

    // Statistics
    IMatrix<T> sum();
    IMatrix<T> mean();
    IVector<T> rowSums();
    IVector<T> sum(int axis);
    IVector<T> mean(int axis);

    // Transforms
    IMatrix<T> center();
    IMatrix<T> normalize();
    IMatrix<T> covariance();

    // Element-wise
    IMatrix<T> abs();
    IMatrix<T> sqrt();
    IMatrix<T> exp();
    IMatrix<T> log();
    IMatrix<T> pow(T exponent);

    // NumPy-aligned extras
    IMatrix<T> outer(IMatrix<T> other);
    IMatrix<T> kron(IMatrix<T> other);
}
```

### IPlot

`com.yishape.lab.math.plot.IPlot` aggregates `Chart2d`, `ChartStyleConfig`, and
`ChartExport`. Chart methods return `IPlot` for chaining. Export uses
`saveAsHtml` / `saveAsSvg` / `saveAsPng` / `saveAsPdf` — there is no
`saveToFile(String)`.

```java
public interface IPlot extends Chart2d, ChartStyleConfig, ChartExport, Serializable {
    // Chart2d — representative subset (all return IPlot)
    IPlot line(IVector x, IVector y);
    IPlot line(IVector x);
    IPlot scatter(IVector x, IVector y);
    IPlot pie(IVector x);
    IPlot bar(IVector x);
    IPlot hist(IVector x, boolean fittingLine);
    IPlot boxplot(IVector data);
    IPlot violinplot(IVector data);                 // name: violinplot
    IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels);
    IPlot radar(IVector data, List<String> indicators);
    IPlot gauge(double value, double max, double min);

    // ChartStyleConfig
    IPlot title(String titleText);
    IPlot title(String titleText, String subtitleText);
    IPlot xlabel(String name);
    IPlot ylabel(String name);
    IPlot theme(String themeName);
    IPlot legend();
    IPlot size(int width, int height);

    // ChartExport
    IPlot show();
    IPlot saveAsHtml(String filePath);
    IPlot saveAsSvg(String filePath);
    IPlot saveAsPng(String filePath);
    IPlot saveAsPdf(String filePath);
    String toHtml();
    String toJson();
    String toBase64Svg();
    String toBase64Png();
}
```

### IOptimizer

```java
public interface IOptimizer extends Serializable {
    // Returns OptResult — not Tuple2<Float, IVector>
    OptResult optimize(IVector initX,
                       IObjectiveFunction objectiveFunction,
                       IGradientFunction gradientFunction);

    // AD integration (default method)
    OptResult optimize(IVector initX,
                       Function<IDiffVector, IDiffVector> lossFun);
}
```

`OptResult` exposes `getOptimalValue()`, `getOptimalPoint()`, `isConverged()`,
`getIterations()`, `getFinalGradientNorm()`, and history lists.

### IRegression

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix features, IVector labels);   // returns this
    double[] fitPredict(IMatrix features, IVector labels);
    double predict(IVector x);                           // double, single sample
    double[] predictBatch(IMatrix features);             // double[], batch
    boolean isTrained();
    RegressionResult getResult();
}
```

### IClassifier

```java
public interface IClassifier extends ISerializableModel {
    IClassifier fit(IMatrix feature, String[] labels);   // returns this
    String predict(IVector x);
    Map<String, Double> predictProb(IVector x);
    String[] predictBatch(IMatrix features);
    BatchPredResult predictBatchWithProbs(IMatrix features);
    boolean isTrained();
    ClassificationMetrics getMetrics();
    void setMetrics(ClassificationMetrics metrics);
    default ClfResult getResult();                       // default: often null — see caution
}
```

### ITransform

Common contract for preprocessors and dimensionality reducers.

```java
public interface ITransform<T extends Number> extends Serializable {
    boolean ifTrained();
    ITransform<T> fit(IMatrix feature);
    IMatrix<T> transform(IMatrix feature);
    IMatrix<T> getFeature();
    default IMatrix<T> fitTransform(IMatrix feature);
}
```

## Optimization Algorithms

### Objective and gradient functions

Method names are `computeObjective` / `computeGradient` (not `compute`), and the
objective returns primitive `double` (not `float`).

```java
@FunctionalInterface
public interface IObjectiveFunction extends Serializable {
    double computeObjective(IVector x);
}

@FunctionalInterface
public interface IGradientFunction extends Serializable {
    IVector computeGradient(IVector x);
}
```

### L-BFGS

Obtain an `IOptimizer` via `Opts.lbfgs()`. History lives on `OptResult`
(`getFunctionValueHistory()`, `getGradientNormHistory()`, `getParameterHistory()`).

```java
IOptimizer opt = Opts.lbfgs();
OptResult result = opt.optimize(x0, objective, gradient);
double best = result.getOptimalValue();
IVector point = result.getOptimalPoint();
```

## Dimensionality Reduction

All reducers implement `ITransform<Double>` and are created through `ML.dr`.
The concrete classes (`RerePCA`, `RereTSNE`, `RereUMAP`, `RereSVD`) share one
shape: `setNComponents(int)`, `fit(IMatrix)`, `transform(IMatrix)`,
`getFeature()`, `dimensionReduction(IMatrix, int)`.

```java
public class RerePCA implements ITransform<Double>, ISerializableModel {
    public RerePCA();
    public ITransform<Double> fit(IMatrix feature);
    public IMatrix transform(IMatrix feature);
    public IMatrix getFeature();
    public RerePCA setNComponents(int nComponents);
    public int getNComponents();
    public IMatrix dimensionReduction(IMatrix originalData, int dim);
    // inherited: fitTransform(IMatrix) from ITransform
}
```

`RereTSNE`, `RereUMAP`, and `RereSVD` declare the same public methods, each
with `setNComponents` returning its own type. Prefer the facade:

```java
var reduced = ML.dr.pca(2).fitTransform(data);   // ITransform<Double>
```

> **Note.** `ML.dr.pca(...)` returns `ITransform<Double>`, so concrete getters
> such as `getNComponents()` are not reachable without a cast. `fitTransform`,
> `transform`, and `fit` are on the interface and are the supported path.

## Machine Learning

### Regression

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix features, IVector labels);
    double predict(IVector x);
    double[] predictBatch(IMatrix features);
    RegressionResult getResult();
}
```

`RereLinearRegression` (`com.yishape.lab.math.ml.reg`) implements
`IRegression`, `IGradientFunction`, `IObjectiveFunction`:

```java
public class RereLinearRegression
        implements IRegression, IGradientFunction, IObjectiveFunction {
    public RereLinearRegression();
    public IRegression fit(IMatrix feature, IVector labels);
    public double predict(IVector x);
    public double[] predictBatch(IMatrix features);
    public double r2ScoreOn(IMatrix features, IVector labels);
    public double rmseOn(IMatrix features, IVector labels);
    public IVector getWeights();
    public double getBias();
    public RegularizationType getRegularizationType();
    public void setRegularization(double lambda1, double lambda2);
    public void setRegularization(RegularizationType type,
                                  double lambda1, double lambda2);
    public RegressionResult getResult();
}
```

`RegularizationType` is a **nested** enum:
`RereLinearRegression.RegularizationType { NONE, L1, L2, ELASTIC_NET }`.

> **Caution — linear `fit` ignores L1/L2.** Older drafts presented
> `ML.reg.linear(l1, l2)` as training a regularized model.
>
> Broken claim as previously written:
> ```java
> var lr = ML.reg.linear(0.0, 0.1);  // L1, L2 regularization coefficients
> lr.fit(X, y);
> ```
> Measured behaviour: the live `RereLinearRegression.fit` optimizes a pure MSE
> objective through `AD.optimize` — no regularization term. `lambda1`/`lambda2`
> are applied only inside `computeObjective`/`computeGradient`, which the
> deprecated `fitWithManualGradient` path consumes. `ML.reg.linear(0.0, 0.1)`
> therefore trains unregularized OLS.
>
> Working alternative actually exercised:
> ```java
> IRegression reg = ML.reg.linear(0.0, 0.0);
> reg.fit(X, y);
> double yhat = reg.predict(Linalg.vector(new double[]{6, 1}));
> ```
> Measured output:
> ```
> predict([6,1])≈11.99
> ```
> Validate on held-out data with `r2ScoreOn(X_val, y_val)` / `rmseOn(...)`.

### Classification

> **Caution — `ClassificationResult` does not exist.** Older drafts documented a
> class `com.yishape.lab.math.ml.ClassificationResult` with `getAccuracy()`,
> `getConfusionMatrix()`, and similar. That type is not on the classpath.
>
> Broken call as previously written:
> ```java
> import com.yishape.lab.math.ml.ClassificationResult;
> ClassificationResult result = logReg.fit(X, labels);
> ```
> Measured compile failure (`javac -J-Duser.language=en`):
> ```
> error: cannot find symbol
> import com.yishape.lab.math.ml.ClassificationResult;
>                               ^
>   symbol:   class ClassificationResult
>   location: package com.yishape.lab.math.ml
> 2 errors
> ```
> Working alternative actually run — reflection probe:
> ```
> B_CNFE: java.lang.ClassNotFoundException: com.yishape.lab.math.ml.ClassificationResult
> B_ClfResult_OK
> ```
> The real type is **`com.yishape.lab.math.ml.clf.ClfResult`** (abstract class).
> Per-class metrics (accuracy, precision, recall, F1, confusion matrix) live on
> **`ClassificationMetrics`** (`com.yishape.lab.math.ml.metric`), obtained via
> `ML.clf.classificationMetrics(model, X, y)`.

`IClassifier` surface:

```java
public interface IClassifier extends ISerializableModel {
    IClassifier fit(IMatrix feature, String[] labels);
    String predict(IVector x);
    Map<String, Double> predictProb(IVector x);
    String[] predictBatch(IMatrix features);
    BatchPredResult predictBatchWithProbs(IMatrix features);
    boolean isTrained();
    ClassificationMetrics getMetrics();
    default ClfResult getResult();
}
```

`ClfResult` (abstract) exposes `getNumClasses()`, `isBinaryClassification()`,
`getLabelMapping()`, `getTrainAccuracy()`, `getLoss()`, `getFeatureImportance()`,
`getClassLabels()`, `toReport()`. It does **not** carry precision/recall or the
confusion matrix — those are on `ClassificationMetrics`.

`RereLogisticRegression`
(`com.yishape.lab.math.ml.clf.lr`) implements `IClassifier`,
`IGradientFunction`, `IObjectiveFunction` (`ISerializableModel` arrives via
`IClassifier`):

```java
public class RereLogisticRegression
        implements IClassifier, IGradientFunction, IObjectiveFunction {
    public RereLogisticRegression();
    public RereLogisticRegression(double lambda1, double lambda2);
    public IClassifier fit(IMatrix feature, String[] labels);
    public String predict(IVector x);
    public Map<String, Double> predictProb(IVector x);
    public double predictProbability(IVector x);   // binary sigmoid
    public IMatrix getWeights();
    public IVector getBias();
    public boolean isBinaryClassification();
    public int getNumClasses();
    public void setRegularization(double lambda1, double lambda2);
    public RegularizationType getRegularizationType();
    // nested enum RegularizationType { NONE, L1, L2, ELASTIC_NET }
}
```

> **Caution — `getResult()` after `fit` returns `null` for classifiers.** Older
> drafts presented `logReg.getResult()` as the way to read training output.
>
> Broken call as previously written:
> ```java
> var logReg = ML.clf.logisticRegression(0.0, 0.0);
> logReg.fit(X, labels);
> var clfResult = logReg.getResult();   // expected training summary
> ```
> Measured output (runtime probe through both `IClassifier` and the concrete
> `RereLogisticRegression` after a successful `fit`):
> ```
> P_B_OK result=null
> ```
> Working path actually exercised — use the `fit` return value and `predict` /
> `predictProb`:
> ```java
> IClassifier logReg = ML.clf.logisticRegression();
> logReg.fit(X, labels);
> String prediction = logReg.predict(Linalg.vector(new double[]{3.5, 4.5}));
> Map<String, Double> probs = logReg.predictProb(Linalg.vector(new double[]{3.5, 4.5}));
> ```
> Measured output:
> ```
> K_predict=a
> K2_predictProb={a=0.5000009103739234, b=0.4999990896260766}
> K_isTrained=true
> ```
> Regression is different: `IRegression.getResult()` after `fit` **does** return
> a populated `RegressionResult` (measured `K_reg_r2≈1.0` on a linear toy set).

### RegressionResult

```java
public class RegressionResult implements IRichReport {
    public IVector getWeights();
    public IVector getBias();
    public double getLoss();
    public double getR2Score();   // train-set R², filled by fit
    public double getRmse();      // train-set RMSE (no getMse())
    public String toReport();
}
```

Validation-set R²: `RereLinearRegression.r2ScoreOn(X_val, y_val)` (pass data
that was not seen during training).

### Classification factories (`ML.clf`)

```java
IClassifier logisticRegression();
IClassifier logisticRegression(double l1Weight, double l2Weight);
IClassifier randomForest();
IClassifier xGboost();                          // capital G
IClassifier kNN(int k);
IClassifier decisionTree();
IClassifier linearSvm();
IClassifier ensembleClassifier(EnsembleClassifier.EnsembleStrategy strategy, long seed);
ClassificationMetrics classificationMetrics(IClassifier model, IMatrix feature, String[] trueLabels);
CrossValidationResult kFoldCrossValidation(IClassifier classifier, IMatrix<Double> X, String[] y, int k);
IClassifier loadClassifier(String modelPath);
void saveClassifier(IClassifier classifier, String modelPath);
```

### Clustering (`ML.clu`)

`ML.clu` is a `CluWrapper`; factories return `IClustering`
(`com.yishape.lab.math.ml.clu`).

```java
// ML.clu factories
IClustering kMeans();
IClustering kMeans(int numClusters);
IClustering kMeans(long randomSeed);
IClustering kMeans(int numClusters, long randomSeed);
IClustering gmm();
IClustering gmm(int numClusters);
ClusteringMetrics clusteringMetrics(IClustering model, IMatrix<Double> data);
ClusteringMetrics clusteringMetrics(IClustering model, List<IVector<Double>> data);
IClustering loadClustering(String modelPath);
void saveClustering(IClustering clustering, String modelPath);
```

```java
public interface IClustering extends ISerializableModel {
    IClustering fit(List<IVector<Double>> data);
    IClustering fit(IMatrix<Double> data);
    int[] fitPredict(List<IVector<Double>> data);
    int[] fitPredict(IMatrix<Double> data);
    int[] predict(List<IVector<Double>> data);
    int predict(IVector<Double> point);
    List<IVector<Double>> getClusterCenters();
    int[] getLabels();
    int getNumClusters();
    ClusteringMetrics evaluateQuality(List<IVector<Double>> data);
}
```

`ClusteringMetrics` (`com.yishape.lab.math.ml.clu`) exposes `getInertia()`,
`getSilhouetteScore()`, `getCalinskiHarabaszIndex()`, `getDaviesBouldinIndex()`,
`getBetweenClusterDistance()`, `getWithinClusterDistance()`, `toReport()`.

## Data Structures

### DataFrame

`com.yishape.lab.math.data.DataFrame` — structured data with CSV I/O and matrix
conversion.

```java
public class DataFrame implements Serializable {
    public DataFrame();
    public DataFrame(List<Column> columns);

    // CSV
    static DataFrame readCsv(String filePath) throws IOException;
    static DataFrame readCsv(String filePath, String separator,
                             boolean ifHasHead) throws IOException;
    void toCsv(String filePath) throws IOException;          // write: toCsv

    // Access
    Column get(int position);
    Column getColumnByName(String columnName);
    List<Column> getColumns();
    List<String> getColumnNames();
    List<ColumnType> getColumnTypes();

    // Mutation
    void addColumn(Column column);
    Column removeColumn(int position);
    DataFrame copy();
    void clear();

    // Slicing
    DataFrame sliceColumn(int start, int end, int step);
    DataFrame sliceColumn(int start, int end);
    DataFrame slice(String rowExp, String colExp);

    // Conversion
    IMatrix<Double> toMatrix();
    List<IVector<Double>> toVectors();

    // Properties
    int getRowCount();
    int getColumnCount();
    int[] shape();
    boolean isEmpty();
}
```

### Column and ColumnType

```java
public class Column implements Serializable {
    public Column();
    String getName();
    void setName(String name);
    ColumnType getColumnType();
    void setColumnType(ColumnType columnType);
    List<Object> getData();
    void setData(List<Object> data);
    IVector<Double> toVec();
    double[] toDoubleArray();
    List<String> toStringList();
}
```

```java
public enum ColumnType {
    String, Numeric, Integer, Boolean, DateTime;
    boolean isNumeric();
    boolean canBeNumeric();
}
```

## High-Performance Computing

Linear algebra primitives (GEMM, decompositions), linear programming, HNSW, and
classical optimizers can dispatch to a native Rust backend. The fallback chain
for linear algebra is GPU → HPC → SIMD → SISD; DL/AD operators use GPU → SIMD →
SISD. HPC needs `--enable-native-access=ALL-UNNAMED`; SIMD needs
`--add-modules jdk.incubator.vector`.

Benchmark tables, backend selection, and platform notes live in
[HPC-Performance.md](HPC-Performance.md) — this section is only an index and
deliberately does not duplicate those tables.

## Data Visualization

### Plot surface

Program against `IPlot`. Create plots with `Plots.of(...)`, `Plots.ofSvg(...)`,
`Plots.ofJavaFx(...)`, or `Plots.ofEcharts(...)`.

Chart families on `IPlot` / `Chart2d`: line, scatter (incl. bubble), area, step,
errorbar, pie, bar / barh / barStacked, hist, boxplot, violinplot, regplot,
qqplot, kdeplot, pairplot, jointplot, ecdfplot, candlestick, funnel, sankey,
sunburst, treemap, tree, graph, parallel, themeRiver, heatmap, radar, gauge, and
the polar trio (polarBar / polarLine / polarScatter).

Styling (`ChartStyleConfig`): `title`, `xlabel`, `ylabel`, `y2label`, `size`,
`theme`, `legend`, `xscale` / `yscale`, `setPalette`, `setDefaultStyle`,
`applyTheme`, `createGradientTheme`, `createMonochromeTheme`.

Export (`ChartExport`): `show()`, `saveAsHtml`, `saveAsSvg`, `saveAsPng`,
`saveAsPdf`, `toHtml()`, `toJson()`, `toBase64Svg()`, `toBase64Png()`.

### SvgPlot extras (SVG backend only)

`com.yishape.lab.math.plot.svg.SvgPlot` implements `IPlot` and adds
SVG-specific methods. Obtain it via `Plots.ofSvg(...)` / `Plots.svg(w, h)`
(whose return type is `SvgPlot`, not `IPlot`):

```java
public class SvgPlot implements IPlot {
    public SvgPlot histogram(IVector data);
    public SvgPlot histogram(IVector data, int bins);
    public SvgPlot facetGrid(int rows, int cols, boolean shareX, boolean shareY);
    public SvgPlot maxScatterPoints(int maxPoints);      // scatter downsample cap
    public SvgPlot interactiveHtml(boolean enabled);     // inline JS in HTML export
}
```

### ColorPalette and ThemeManager

Both live in `com.yishape.lab.math.plot`.

```java
public class ColorPalette {
    static String[] getPalette(String paletteName);
    static List<String> getAvailablePalettes();
    static void registerPalette(String name, String[] colors);
    static String[] generateAdvancedGradient(String start, String end,
                                             int steps, String algorithm);
    static boolean isColorBlindFriendly(String[] colors);
}

public class ThemeManager {
    public void setTheme(String themeName);
    public String getCurrentTheme();
    public String[] getColorPalette();
    static Map<String, Object> getBuiltinTheme(String themeName);
    static List<String> getBuiltinThemeNames();
    static Theme createGradientTheme(String name, String start,
                                     String end, String background);
}
```

Built-in theme names include `default`, `light`, `dark`, `academic`,
`business`, `minimal`, `rainbow`, `vintage`, `futuristic`, `seaborn`,
`colorblind` (constants `ThemeManager.THEME_*`).

## Math Utilities

`com.yishape.lab.math.RereMathUtil` — type conversion, special functions,
combinatorics, and RNG helpers.

```java
public class RereMathUtil {
    // Type conversion
    static double[] floatToDouble(float[] array);
    static float[] doubleToFloat(float[] array);
    static float[] intToFloat(int[] array);
    static int[] floatToInt(float[] array);
    static double[] intToDouble(int[] array);
    static int[] doubleToInt(double[] array);
    static float[] toPrimitive(Float[] array);
    static float[][] toPrimitive(Float[][] array);
    static Float[] toClassArray(float[] array);
    static double[] toPrimitive(Double[] array);
    static double[][] toPrimitive(Double[][] array);
    static Double[] toClassArray(double[] array);
    static int[] toPrimitive(Integer[] array);
    static Integer[] toClassArray(int[] array);

    // RNG
    static int[] generateRandomInts(int start, int end, int num);
    static int[] generateRandomInts(long seed, int start, int end, int num);
    static float[] generateRandomFloats(int n);
    static float[] generateRandomFloats(long seed, int n);
    static double normalSample(double mean, double stdDev);

    // Special functions
    static double gamma(double x);
    static double logGamma(double x);
    static double beta(double a, double b);
    static double incompleteBeta(double a, double b, double x);
    static double incompleteGamma(double a, double x);
    static double regularizedIncompleteBeta(double a, double b, double x);
    static double regularizedIncompleteBeta(int a, int b, double x);
    static double regularizedIncompleteGamma(double a, double x);
    static double regularizedIncompleteGamma(int a, double x);
    static double regularizedIncompleteGammaQ(double a, double x);
    static double erf(double x);
    static double inverseNormalCDF(double p);
    static double sigmoid(double x);

    // Combinatorics
    static long combination(int n, int k);
    static double logCombination(int n, int k);
    static long factorial(int n);
    static double logFactorial(int n);
    static double stirlingNumber2(int n, int k);

    // Comparison helpers
    static boolean isClose(double a, double b);
    static boolean isClose(double a, double b, double rtol, double atol);
    static boolean allClose(double[] a, double[] b);
    static boolean allClose(double[] a, double[] b, double rtol, double atol);
    static double safeDoubleValue(Number number);
    static double safeDoubleValue(Number number, double defaultValue);
}
```

## Enums

### RegularizationType (nested)

Not a top-level type. Nested in both regression and classification classes:

```java
// com.yishape.lab.math.ml.reg.RereLinearRegression.RegularizationType
// com.yishape.lab.math.ml.clf.lr.RereLogisticRegression.RegularizationType
public enum RegularizationType {
    NONE, L1, L2, ELASTIC_NET
}
```

> **Note.** An older draft listed a top-level `LineSearchType`
> (`ARMIJO`, `WOLFE`, `STRONG_WOLFE`) and `RereLBFGS.setLineSearchType(...)`.
> No `LineSearchType` type exists in `src/main`. Line-search behaviour is
> encapsulated by `com.yishape.lab.math.optimize.RereLineSearch` (a class, not
> an enum) and is not settable through a public enum API.

### ColumnType

See [Data Structures](#data-structures):
`String, Numeric, Integer, Boolean, DateTime`.

## Data Types

### Tuple2 / Tuple3

Generic tuples in `com.yishape.lab.util`, used by decompositions and solvers.

```java
public class Tuple2<T1, T2> {
    public final T1 _1;
    public final T2 _2;
    public Tuple2(T1 first, T2 second);
    public T1 getFirst();
    public T2 getSecond();
}

public class Tuple3<T1, T2, T3> {
    public final T1 _1;
    public final T2 _2;
    public final T3 _3;
    public Tuple3(T1 first, T2 second, T3 third);
    public T1 getFirst();
    public T2 getSecond();
    public T3 getThird();
}
```

`IMatrix.eigen()` returns `Tuple2<IVector<T>, IMatrix<T>>` (eigenvalues,
eigenvectors). `IMatrix.svd()` returns `Tuple3<IMatrix<T>, IVector<T>, IMatrix<T>>`.

## Usage Guidelines

### Exception handling

- `IllegalArgumentException` — invalid parameters
- `UnsupportedOperationException` — unsupported operation on the current backend
- `ArithmeticException` — mathematical computation failure
- `IndexOutOfBoundsException` — array index out of range
- `DecompositionFailedException` (and subclasses) — factorization failure

### Performance

1. Prefer bulk vector/matrix operations over per-element loops; use
   `getData()` / `toDoubleArray()` for hot loops.
2. Choose `float` only when memory-bound and precision-tolerant.
3. Large GEMM and decompositions can use HPC / SIMD automatically; enable
   SIMD with `--add-modules jdk.incubator.vector`.
4. `transpose()` returns a new matrix; use `transposeInPlace()` only when you
   intentionally mutate.

### Best practices

1. Program against `IMatrix` / `IVector` / `IPlot` and the static facades.
2. Standardize features before distance-based models (`ML.preproc.standardScaler()`).
3. Evaluate with held-out data (`r2ScoreOn`, `ML.clf.classificationMetrics`,
   `ML.clf.kFoldCrossValidation`).
4. Validate gradients of custom autodiff ops with `AD.checkGradient`.

## Time Series Analysis

### TimeSeriesData

Container for uni- and multivariate series.

```java
public class TimeSeriesData implements Serializable {
    public TimeSeriesData(IVector<Double> values, String variableName,
                          List<LocalDateTime> timestamps);
    public TimeSeriesData(IMatrix<Double> data, String[] variableNames,
                          List<LocalDateTime> timestamps);
    public TimeSeriesData(IVector<Double> values, double samplingRate,
                          String variableName, LocalDateTime startTime);

    List<LocalDateTime> getTimestamps();
    IMatrix<Double> getData();
    String[] getVariableNames();
    double getSamplingRate();
    int getLength();
    int getNumVariables();
    boolean isUnivariate();
    boolean isMultivariate();
    IVector<Double> getVariable(int variableIndex);
    IVector<Double> getVariable(String columnName);

    TimeSeriesData slice(int startIndex, int endIndex);
    TimeSeriesData slice(LocalDateTime startTime, LocalDateTime endTime);
    TimeSeriesData resample(double newSamplingRate);
    TimeSeriesData addNoise(double noiseLevel);
    IMatrix<Double> getStatistics();
}
```

### TimeSeriesAnalyzer

Unified analysis (model selection, forecasting, diagnostics).

```java
public class TimeSeriesAnalyzer {
    public TimeSeriesAnalyzer(IVector<Double> data, String name);
    public TimeSeriesAnalyzer(IVector<Double> data, String name,
                              LocalDateTime[] timestamps);

    AnalysisResult analyze(AnalysisConfig config);
    AnalysisResult quickAnalyze();
    ITimeSeriesForecastResult forecast(int steps, double confidenceLevel);
    ITimeSeriesDiagnostics diagnose();
    Map<String, Object> getDataStatistics();
    String exportReport(String format);
}
```

`AnalysisConfig` is built with `AnalysisConfig.Builder` (candidate models,
selection criterion, forecast steps, confidence level, diagnostics flags).

### TimeSeriesForecasting

Static helpers; every method takes `IVector<Double>` first. Default confidence
is 95% (`DEFAULT_CONFIDENCE = 0.95`). Prefer the `TSA.forecast` wrapper
(`TSA.forecast.arima(y, 1, 0, 1, 10)`) which drops the trailing `confidence`
argument via an overload.

```java
// Top-level type: com.yishape.lab.math.timeseries.ForecastResult
public class ForecastResult {
    public final IVector<Double> forecast;
    public final IVector<Double> lowerBound;
    public final IVector<Double> upperBound;
    public final double mse, mae, mape;
    public final String modelType;
    public final double confidenceLevel;
}

// Top-level type: com.yishape.lab.math.timeseries.TimeSeriesForecasting
public class TimeSeriesForecasting {
    static final double DEFAULT_CONFIDENCE = 0.95;  // package-private; not public API

    static ForecastResult movingAverage(IVector<Double> data, int windowSize,
                                        int steps, double confidence);
    static ForecastResult exponentialSmoothing(IVector<Double> data, double alpha,
                                               int steps, double confidence);
    static ForecastResult linearRegression(IVector<Double> data, int steps,
                                           double confidence);
    static ForecastResult arimaForecast(IVector<Double> data, int p, int d, int q,
                                        int steps, double confidence);
    static ForecastResult seasonalForecast(IVector<Double> data, int period,
                                           int steps, double confidence);
    static ForecastResult holtWintersForecast(IVector<Double> data,
                                              double alpha, double beta, double gamma,
                                              int period, int steps, double confidence);
    static ForecastResult garchForecast(IVector<Double> data, int p, int q,
                                        int steps, double confidence);
    static ForecastResult stateSpaceForecast(IVector<Double> data,
                                             double sigmaEta, double sigmaZeta,
                                             double sigmaEpsilon, int steps,
                                             double confidence);
    static ForecastResult autoForecast(IVector<Double> data, int steps,
                                       double confidence);
}
```

### TimeSeriesFiltering

```java
// Top-level type: com.yishape.lab.math.timeseries.FilterResult
public class FilterResult {
    public final IVector<Double> filtered;
    public final IVector<Double> noise;
    public final double snr;
    public final String filterType;
}

// Top-level type: com.yishape.lab.math.timeseries.TimeSeriesFiltering
public class TimeSeriesFiltering {
    static FilterResult movingAverage(IVector<Double> data, int windowSize);
    static FilterResult exponentialSmoothing(IVector<Double> data, double alpha);
    static FilterResult gaussianFilter(IVector<Double> data, double sigma);
    static FilterResult medianFilter(IVector<Double> data, int windowSize);
    static FilterResult lowPassFilter(IVector<Double> data, double cutoffFreq,
                                      double samplingRate, int order);
    static FilterResult highPassFilter(IVector<Double> data, double cutoffFreq,
                                       double samplingRate, int order);
    static FilterResult bandPassFilter(IVector<Double> data, double lowFreq,
                                       double highFreq, double samplingRate, int order);
    static FilterResult adaptiveFilter(IVector<Double> data, double learningRate);
}
```

### TimeSeriesDecomposition

```java
// Top-level type: com.yishape.lab.math.timeseries.DecompositionResult
public class DecompositionResult {
    public final IVector<Double> trend;
    public final IVector<Double> seasonal;
    public final IVector<Double> residual;
    public final IVector<Double> original;
    public final DecompositionModel model;
    public final int period;
    public final double trendStrength, seasonalStrength, residualStrength;
}

// Top-level type: com.yishape.lab.math.timeseries.TimeSeriesDecomposition
public class TimeSeriesDecomposition {
    public enum DecompositionModel { ADDITIVE, MULTIPLICATIVE }

    static DecompositionResult classicalDecomposition(
            IVector<Double> data, int period, DecompositionModel model);
    static DecompositionResult x13Decomposition(IVector<Double> data, int period);
    static DecompositionResult stlDecomposition(
            IVector<Double> data, int period, int seasonalWindow, int trendWindow);
    static DecompositionResult waveletDecomposition(
            IVector<Double> data, String wavelet, int levels);
}
```

Related: `LevinsonDurbinSolver`
(`com.yishape.lab.math.timeseries.solver`) solves Yule-Walker and general
Toeplitz systems in O(n²); `TimeSeriesUtils` provides PACF/ACF and stationarity
helpers.

---

**API Reference** — comprehensive reference of the primary API surface for rapid development.

## See Also

- [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) -- design rules behind the facade / interface split
- [HPC-Performance.md](HPC-Performance.md) -- native backends, SIMD, and benchmark detail
- [YSD-Model-Serialization.md](YSD-Model-Serialization.md) -- model save/load format used by `ML.clf.saveClassifier`
- [Vector-Operations.md](Vector-Operations.md) -- `IVector` deep dive
- [Matrix-Operations.md](Matrix-Operations.md) -- `IMatrix` deep dive and broadcasting
- [Machine-Learning.md](Machine-Learning.md) -- `ML` facade guides and workflows
- [Visualization-Plotting.md](Visualization-Plotting.md) -- `Plots` chart gallery and styling
- [Optimization-Algorithms.md](Optimization-Algorithms.md) -- `Opts` optimizers and LP
- [Autodiff-Reference.md](Autodiff-Reference.md) -- `AD` reverse/forward mode reference
- [Statistics-Operations.md](Statistics-Operations.md) -- `Stats` distributions and tests
- [Time-Series-Analysis.md](Time-Series-Analysis.md) -- `TSA` forecasting and decomposition
- [examples/Matrix-Examples.md](examples/Matrix-Examples.md) -- broadcasting and dense-array quick reference
