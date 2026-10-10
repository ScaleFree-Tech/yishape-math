# API 参考手册

[English](../en/API-Reference.md) | **简体中文**

`yishape-math` 库的公共类与方法参考——线性代数、统计分析、机器学习、优化、
自动微分、时间序列与绘图。下文签名自源码树抄录；最终以
`src/main/java` 下的源码为准。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [推荐使用的公开 API](#推荐使用的公开-api)
- [主要功能模块](#主要功能模块)
- [核心工厂类](#核心工厂类)
  - [Linalg](#linalg)
  - [Stats](#stats)
  - [Plots](#plots)
  - [Opts](#opts)
  - [AD](#ad)
  - [TSA](#tsa)
- [核心接口](#核心接口)
  - [IVector](#ivector)
  - [IMatrix](#imatrix)
  - [IPlot](#iplot)
  - [IOptimizer](#ioptimizer)
  - [IRegression](#iregression)
  - [IClassifier](#iclassifier)
  - [ITransform](#itransform)
- [优化算法](#优化算法)
- [降维算法](#降维算法)
- [机器学习](#机器学习)
- [数据结构](#数据结构)
- [高性能计算](#高性能计算)
- [数据可视化](#数据可视化)
- [数学工具](#数学工具)
- [枚举类型](#枚举类型)
- [数据类型](#数据类型)
- [使用指南](#使用指南)
- [时间序列分析](#时间序列分析)
- [相关文档](#相关文档)

## 概述

`yishape-math` 是 Java 25 数值计算库。所有入口统一走静态门面——`Linalg`、
`DataFrame`、`Stats`、`ML`、`Opts`、`AD`、`Signals`、`TSA`、`Plots`、`VI`——
API 返回接口类型（`IMatrix`、`IVector`、`IPlot` 等），而非具体实现类。
优先使用门面，禁止 `new RereXXX()`。

## 快速上手

下面是一个完整可运行类，覆盖主要门面。已针对 `target/classes` 编译并运行，
实测输出附在代码之后。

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
        // 线性代数
        IDoubleMatrix A = Linalg.matrix(new double[][]{{1, 2}, {3, 4}});
        IDoubleVector v = Linalg.vector(new double[]{1, 2, 3});
        System.out.println("A.rowSums()=" + java.util.Arrays.toString(A.rowSums().toDoubleArray()));
        System.out.println("v.sumValue()=" + v.sumValue());

        // 统计分析
        NormalDistribution normal = Stats.norm(0, 1);
        System.out.println("normal.pdf(0)=" + normal.pdf(0));
        System.out.println("normal.cdf(1.96)=" + normal.cdf(1.96));

        // 机器学习——线性回归
        IDoubleMatrix X = Linalg.matrix(new double[][]{
            {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}});
        IDoubleVector y = Linalg.vector(new double[]{2.1, 3.9, 6.2, 7.8, 10.1});
        IRegression reg = ML.reg.linear(0.0, 0.0);
        reg.fit(X, y);
        double yhat = reg.predict(Linalg.vector(new double[]{6, 1}));
        System.out.println("predict([6,1])=" + yhat);

        // 绘图
        IPlot plot = Plots.of(640, 400);
        plot.line(Linalg.vector(new double[]{0, 1, 2, 3}),
                  Linalg.vector(new double[]{0, 1, 4, 9}))
            .title("y = x squared");
        System.out.println("plot.class=" + plot.getClass().getSimpleName());

        // 自动微分
        IDiffVector x = AD.vector(new double[]{3.0, 4.0});
        IDiffVector loss = x.pow(2.0f).sum();
        loss.backward();
        IFloatVector grad = x.getGradient();
        System.out.println("grad=" + java.util.Arrays.toString(grad.toDoubleArray()));
    }
}
```

实测标准输出（`≈` 标记浮点舍入结果）：

```
A.rowSums()=[3.0, 7.0]
v.sumValue()=6.0
normal.pdf(0)=0.3989422804014327
normal.cdf(1.96)=0.9750021738917761
predict([6,1])≈11.99
plot.class=SvgPlot
grad=[6.0, 8.0]
```

## 推荐使用的公开 API

**核心工厂类**

- **`Linalg`** — 线性代数工厂，创建矩阵与向量（**推荐使用**）
- **`Stats`** — 统计工厂，创建分布与统计工具（**推荐使用**）
- **`Plots`** — 绘图工厂，创建各类图表（**推荐使用**）
- **`AD`** — 自动微分工厂，创建变量并执行微分（**推荐使用**）
- **`ML`** — 机器学习门面，含 `.clf` `.reg` `.dr` `.clu` `.dml` `.preproc`（**推荐使用**）
- **`Opts`** — 优化与线性规划统一入口（**推荐使用**）
- **`TSA`** — 时间序列入口（`TSA.data()` 及 `.forecast` `.filter` `.decompose` `.cointegrate`）（**推荐使用**）
- **`RereMathUtil`** — 数学工具（类型转换、特殊函数、随机数）

**核心接口**

- **`IMatrix<T>` / `IVector<T>`** — 矩阵与向量运算，线性代数主 API
- **`IDoubleMatrix` / `IFloatMatrix` / `IDoubleVector` / `IFloatVector`** — 精度特化
- **`IPlot`** — 绘图 API（二维图表族、样式、导出）
- **`IRegression` / `IClassifier` / `ITransform<T>`** — 回归、分类、变换接口
- **`IOptimizer` / `IObjectiveFunction` / `IGradientFunction`** — 优化契约
- **`IDiffVector` / `IDiffMatrix` / `IDiffTensor`** — 自动微分变量接口

### 内部实现类

`RereLinearRegression`、`RereLogisticRegression`、`RerePCA`、`RereTSNE`、
`RereUMAP`、`RereSVD`、`RereLBFGS`、`SvgPlot`、`DoubleVectorComputer`、
`FloatVectorComputer` 等具体类均为框架内部实现。请面向接口与门面编程；
替换实现时不应需要改动调用点的类型名。

## 主要功能模块

### 1. 线性代数

`Linalg` 创建矩阵与向量；`IMatrix` / `IVector` 是运算接口。稀疏支持经由
`ISparseMatrix`（COO/CSR/CSC）、`ISparseLinearSolver`（CG/BiCGStab/GMRES）、
`ISparsePreconditioner`（ILU(0)）。`Linalg.toeplitz(...)` 构建 Toeplitz 矩阵。

### 2. 统计分析

`Stats` 创建概率分布（正态、t、卡方、F、Beta、Gamma、泊松、伯努利、二项、
几何、负二项、离散均匀、指数、均匀）。参数估计与假设检验在 `Stats.estimator`
与 `Stats.tester` 上；方差分析在 `Stats.anova`。

### 3. 机器学习

- `ML.reg` — 回归工厂（`linear()`、`linear(l1, l2)` 等）
- `ML.clf` — 分类工厂（`logisticRegression()`、`randomForest()`、`xGboost()`、`kNN(k)`、`decisionTree()`、`linearSvm()`、`ensembleClassifier(...)`、`loadClassifier(path)`）
- `ML.dr` — 降维（`pca(n)`、`svd(n)`、`tsne(n)`、`umap(n)`、`fa(n)`、`nmf(n)`、`kernelPca(...)`）
- `ML.clu` — 聚类（`kMeans(k)`、`kMeans(seed)`、`gmm(k)`、`clusteringMetrics(...)`、`loadClustering(path)`、`saveClustering(model, path)`）
- `ML.dml` — 距离度量学习（`diagDml(...)`、`lmnn(...)`、含自研 DDML 等）
- `ML.preproc` — 预处理（`standardScaler()`、`minMaxScaler()`、`robustScaler()` 等）

### 4. 数据可视化

`Plots` 是静态工厂；`IPlot` 是绘图接口（Chart2d + ChartStyleConfig + ChartExport）。
默认后端为 SVG（`SvgPlot`）；可通过 `Plots.ofJavaFx` / `Plots.ofEcharts` 选择
JavaFX 与 ECharts 后端。

### 5. 优化算法

`Opts` 是统一入口：`Opts.lbfgs()`、`Opts.onlineAdam()`、
`Opts.simplexLinProgSolver()`、`Opts.intLinProgSolver()`。
多目标子门面：`Opts.mclp` 与 `Opts.mcqp`。

### 6. 自动微分

`AD` 是统一入口：`AD.vector(...)`、`AD.matrix(...)`、`AD.tangent(...)`、
`AD.jacobian(...)`、`AD.optimize(...)`、`AD.odeint(...)`、`AD.checkGradient(...)`、
`AD.render(...)`，以及稀疏 / 复数 / 混合精度工厂。

### 7–11. 其他模块

- **降维** — `ML.dr.pca / svd / tsne / umap`，返回 `ITransform<Double>`
- **数据结构** — `DataFrame`、`Column`、`ColumnType`、`Tuple2`–`Tuple9`
- **数学工具** — `RereMathUtil`（类型转换、特殊函数、组合数学、随机数）
- **时间序列** — `TSA` 门面，以及 `TimeSeriesData`、`TimeSeriesAnalyzer`、
  `TimeSeriesForecasting`、`TimeSeriesFiltering`、`TimeSeriesDecomposition`
- **信号处理** — `Signals` 门面（`Signals.gen`、`.filt`、`.xform`、`.analyze`）；
  见 [Signal-Processing.md](Signal-Processing.md)

### 12. 广播与稠密数组相关 API

- **`IMatrix`** — `broadcastShape`、`broadcastTo`、`broadcastElementWise`，
  支持 `double[][]` / `IMatrix<Double>` / `float[][]`。两个 `IMatrix<Float>`
  操作数请用 `IFloatMatrix.broadcastElementWise`（泛型擦除）。
- **`IDoubleMatrix` / `IFloatMatrix`** — 与 `IMatrix` 对齐的 `broadcast*`。
- **`IMatrix` / `IVector`** — 矩阵乘、转置、行和；向量 `fancyGet` /
  `booleanGet` / `repeat`。
- **`IVector`** 静态方法 — `histogram`、`digitize`、`polyfit`、`where`
  （原始 `double[]`/`float[]` 与向量重载；两向量 `polyfit` 返回
  `IVector<? extends Number>`；见 `IVector.HistogramResult`）。
- **`NpyArrayIO`** — `.npy` 读写，可与 `Linalg.matrix` / `IMatrix` 配合。
- 实数 FFT：`RereFFT`。
- 示例：见 [`examples/Matrix-Examples.md`](examples/Matrix-Examples.md) 文首
  「广播与相关 API 速查」。

## 核心工厂类

### Linalg

`com.yishape.lab.math.linalg.Linalg` — 矩阵与向量的静态工厂。

```java
public class Linalg {
    // 矩阵创建——double[][] 与 float[][] 及包装类数组。
    // 无 matrix(int[][]) 重载：请转为 float[][] / double[][]
    // 或使用包装类数组。
    static IDoubleMatrix matrix(double[][] array);
    static IFloatMatrix matrix(float[][] array);
    static IDoubleMatrix matrix(Double[][] array);
    static IFloatMatrix matrix(Float[][] array);

    // 特殊矩阵
    static IDoubleMatrix zeros(int rows, int cols);
    static IDoubleMatrix ones(int rows, int cols);
    static IDoubleMatrix eye(int size);
    static IDoubleMatrix rand(int rows, int cols);
    static IDoubleMatrix randn(int rows, int cols);
    static <T extends Number> IMatrix<T> diag(IVector diagonal);

    // 向量创建。vector(int[]) 存在，返回 IVector<T>。
    static IDoubleVector vector(double[] array);
    static IFloatVector vector(float[] array);
    static <T extends Number> IVector<T> vector(int[] array);

    // 特殊向量（double 变体；其他类型用 Class<T> 重载）
    static IDoubleVector zeros(int length);
    static IDoubleVector ones(int length);
    static IDoubleVector rand(int length);
    static IDoubleVector randn(int length);
    static IDoubleVector range(int start, int end);
    static IDoubleVector range(int start, int end, int step);
    static IDoubleVector linspace(double start, double stop, int num);
    static IDoubleVector logspace(double start, double stop, int num);

    // Kronecker 积，等价于 a.kron(b)
    static <T extends Number> IMatrix<T> kron(IMatrix<T> a, IMatrix<T> b);

    // Toeplitz 构建器
    static IMatrix<Double> toeplitz(double[] column);
    static IMatrix<Double> toeplitz(double[] column, double[] row);

    // 求解器
    static IVector<Double> solve(IMatrix<Double> a, IVector<Double> b);
}
```

### Stats

`com.yishape.lab.math.stats.Stats` — 分布与统计工具。
注意假设检验字段名是 **`tester`**，不是 `testor`。

```java
public class Stats {
    // 连续型分布
    static NormalDistribution norm();                          // 标准正态分布 N(0, 1)
    static NormalDistribution norm(double mean, double stdDev);
    static StudentDistribution t(double degreesOfFreedom);
    static UniformDistribution uniform(double min, double max);
    static ExponentialDistribution exponential(double lambda);
    static Chi2Distribution chi2(double degreesOfFreedom);
    static FDistribution f(double df1, double df2);
    static BetaDistribution beta(double alpha, double beta);
    static GammaDistribution gamma(double shape, double scale);

    // 离散型分布
    static BernoulliDistribution bernoulli(double p);
    static BinomialDistribution binomial(int n, double p);
    static DiscreteUniformDistribution discreteUniform(int min, int max);
    static GeometricDistribution geometric(double p);
    static NegativeBinomialDistribution negativeBinomial(int r, double p);
    static PoissonDistribution poisson(double lambda);

    // 统计工具（实例字段）
    static ParameterEstimation estimator;   // 参数估计
    static HypothesisTesting tester;        // 假设检验（字段名：tester）
    static ANOVA anova;                     // 方差分析

    // 相关性辅助
    static <T extends Number> double corr(IVector<T> x1, IVector<T> x2);
    static <T extends Number> double cov(IVector<T> x1, IVector<T> x2);
}
```

### Plots

`com.yishape.lab.math.plot.Plots` — 静态绘图工厂。所有工厂与图表快捷方法
返回 **`IPlot`**（或下文注明的 `SvgPlot` / `I3dPlot`）。
不存在 `RerePlot` 类。

```java
public final class Plots {
    // 创建绘图对象——均返回 IPlot
    static IPlot of();
    static IPlot of(int width, int height);
    static IPlot of(int width, int height, String theme);
    static IPlot of(PlotProvider provider);

    // 后端选择
    static IPlot ofJavaFx(int width, int height);
    static IPlot ofEcharts(int width, int height);
    static SvgPlot ofSvg(int width, int height);      // 可用 SVG 扩展方法
    static I3dPlot of3d(int width, int height);

    // 图表类型快捷方法——均返回 IPlot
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

    // 极坐标图
    static IPlot polarBar(IVector<?> data, List<String> categories);
    static IPlot polarLine(IVector<?> data, List<String> categories);
    static IPlot polarScatter(IVector<?> data, List<String> categories);

    // 高级图表
    static IPlot heatmap(IMatrix<?> data, List<String> xLabels, List<String> yLabels);
    static IPlot radar(IVector<?> data, List<String> indicators);
    static IPlot gauge(double value, double max, double min);   // 参数顺序：value, max, min
    static IPlot boxplot(IVector<?> data);
    static IPlot violinplot(IVector<?> data);                   // 方法名是 violinplot，不是 violin
    static IPlot candlestick(IMatrix<?> data, List<String> dates);
    static IPlot funnel(IVector<?> data, List<String> labels);
    static IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    static IPlot sunburst(List<Map<String, Object>> data);
    static IPlot treemap(List<Map<String, Object>> data);
    static IPlot tree(List<Map<String, Object>> data);
    static IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    static IPlot parallel(IMatrix<?> data, List<String> dimensions);
    static IPlot themeRiver(List<Map<String, Object>> data, List<String> categories);

    // 主题
    static List<String> listThemes();
    static void registerTheme(String name, ThemeManager.Theme theme);
}
```

> **警告 — `RerePlot` 不存在。** 本手册早期版本列出了类 `RerePlot`，含构造函数
> `RerePlot()`、`RerePlot(int, int)`、`RerePlot(int, int, String)`，并把
> `Plots.of(...)` 的返回类型写成 `RerePlot`。该类型不在 classpath 上。
>
> 旧文档中的错误调用：
> ```java
> import com.yishape.lab.math.plot.RerePlot;
> RerePlot plot = Plots.of(800, 600);
> ```
> 实测编译失败（`javac -J-Duser.language=en`）：
> ```
> error: cannot find symbol
> import com.yishape.lab.math.plot.RerePlot;
>                                 ^
>   symbol:   class RerePlot
>   location: package com.yishape.lab.math.plot
> 2 errors
> ```
> 实际运行过的可用替代：
> ```java
> IPlot plot = Plots.of(800, 600);
> System.out.println("P_A_OK class=" + plot.getClass().getSimpleName());
> ```
> 实测输出：
> ```
> P_A_OK class=SvgPlot
> ```
> `Plots.of()`、`Plots.of(640, 400)`、`Plots.of(800, 600)` 均返回
> `IPlot`（运行时类为 `SvgPlot`）。需要 SVG 专有扩展时用
> `Plots.ofSvg(...)`，见[数据可视化](#数据可视化)。

### Opts

`com.yishape.lab.math.optimize.Opts` — 优化与线性规划。

```java
public class Opts {
    static IOptimizer lbfgs();
    static IOptimizer lbfgs(double tolerance, int maxSteps);
    static IOptimizer owlqn();
    static IOptimizer conjugateGradient();
    static IOnlineOptimizer onlineAdam();
    static ILinProgSolver simplexLinProgSolver();
    static IIntegerProg intLinProgSolver();

    static MclpWrapper mclp;   // 多目标线性规划
    static McqpWrapper mcqp;   // 多目标二次规划
}
```

### AD

`com.yishape.lab.math.autodiff.AD` — 自动微分。

```java
public class AD {
    // 变量工厂
    static IDiffVector vector(double... data);
    static IDiffMatrix matrix(double[][] data);
    static IDiffTensor tensor(double[] data, int... shape);
    static IDiffSparseMatrix sparse(ISparseMatrix data);
    static IDiffComplex complex(IComplexVector data);
    static IDiffVector diffFloat(float[] data);            // 混合精度

    // 常量与高阶
    static IDiffVector constant(double scalar);
    static IDiffVector[] grad(IDiffVector output, IDiffVector... inputs);

    // 算子融合 / 梯度检查点
    static FusedOps fuse(IDiffVector x);
    static IDiffVector elementwise(IDiffVector x, Function<IDiffVector, IDiffVector> fn);
    static IDiffVector checkpoint(Function<IDiffVector, IDiffVector> fn, IDiffVector x);

    // 神经 ODE
    static IDiffVector odeint(Function<IDiffVector, IDiffVector> dynamics,
                              IDiffVector z0, double t0, double t1, double dt);

    // 图工具
    static String render(IDiffVector root);                // Graphviz DOT 格式
    static GraphOptimizer.GraphStats graphStats(IDiffVector x);

    // 前向模式 / vmap / 校验
    static IDiffVector tangent(IDiffVector primal, IDiffVector tangent);
    static IFloatMatrix jacobian(Function<IDiffVector, IDiffVector> fn, IDiffVector x);
    static IDiffVector[] vmap(Function<IDiffVector, IDiffVector> fn,
                              List<? extends IDiffVector> xs);
    static boolean checkGradient(Function<IDiffVector, IDiffVector> lossFn,
                                 IDiffVector x, double tolerance);

    // 优化器集成
    static OptResult optimize(IDiffVector initX,
                              Function<IDiffVector, IDiffVector> lossBuilder,
                              IOptimizer optimizer);
}
```

### TSA

`com.yishape.lab.math.timeseries.TSA` — 时间序列入口。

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

## 核心接口

### IVector

`IVector<T extends Number>` 是向量契约；`IDoubleVector`（`T=Double`）与
`IFloatVector`（`T=Float`）是精度特化。返回标量的方法用 `*Value()` 后缀
（`sumValue()`、`meanValue()`、`norm2Value()` 等）；无后缀名称返回向量形态
结果以便链式调用。

```java
public interface IVector<T extends Number> {
    // 工厂方法
    static IDoubleVector of(double[] array);
    static IFloatVector of(float[] array);
    static <T extends Number> IVector<T> of(int[] array);   // int[] 重载存在
    static IVector<Double> zeros(int length);
    static IVector<Double> ones(int length);

    // 基本属性
    int length();
    double[] toDoubleArray();
    int[] toIntArray();

    // 元素访问
    double get(int index);                     // 原始 double
    void set(int index, double value);         // void，不可链式
    IVector<T> slice(int start, int end);
    IVector<T> slice(int[] indices);
    IVector<T> fancyGet(int[] indices);
    IVector<T> booleanGet(boolean[] mask);

    // 算术（逐元素，返回新向量）
    IVector<T> add(IVector<T> other);
    IVector<T> subtract(IVector<T> other);
    IVector<T> multiply(IVector<T> other);
    IVector<T> divide(IVector<T> other);

    // 线性代数
    IVector<T> dot(IVector<T> other);          // 向量形态结果
    double dotValue(IVector<T> other);         // 标量内积
    IVector<T> dot(IMatrix<T> matrix);         // 行 @ 矩阵
    IVector<T> norm1();
    IVector<T> norm2();
    double norm1Value();
    double norm2Value();
    IVector<T> normalize();
    double cosineSimilarity(IVector<T> other);
    double euclideanDistance(IVector<T> other);
    double manhattanDistance(IVector<T> other);

    // 统计——向量形态；标量请用 *Value()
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

    // 逐元素函数
    IVector<T> abs();
    IVector<T> sqrt();
    IVector<T> exp();
    IVector<T> log();
    IVector<T> pow(double exponent);
    IVector<T> sin();
    IVector<T> cos();
    IVector<T> tan();

    // 排序
    IVector<T> sort();
    int[] argsort();
    IVector<T> repeat(int times);

    // 静态辅助
    static HistogramResult histogram(double[] data, int bins);
    static int[] digitize(double[] data, double[] bins);
    static double[] polyfit(double[] x, double[] y, int degree);
    static IVector<? extends Number> polyfit(
            IVector<? extends Number> x, IVector<? extends Number> y, int degree);
    static double[] where(boolean[] mask, double ifTrue, double ifFalse);
}
```

### IMatrix

`IMatrix<T extends Number>` 是矩阵契约。`set(int, int, double)` 返回 `void`。
分解访问是 `eigen()`（短名别名 `qrEigen()` / `qrEigenDecomposition()`）。
行/列归约是 `rowSums()` / `sum(int)` / `mean(int)`。

```java
public interface IMatrix<T extends Number> {
    // 工厂方法（经由 Linalg 或 IMatrix.of）
    static IDoubleMatrix of(double[][] array);
    static IFloatMatrix of(float[][] array);
    static IMatrix<Double> zeros(int rows, int cols);
    static IMatrix<Double> ones(int rows, int cols);
    static IMatrix<Double> eye(int size);

    // 基本属性
    int getRowNum();
    int getColNum();
    double[][] toDoubleArray();

    // 元素访问
    double get(int row, int col);
    void set(int row, int col, double value);           // void，不可链式
    IVector<T> getRow(int row);
    IVector<T> getColumn(int col);
    IMatrix<T> slice(int startRow, int endRow, int startCol, int endCol);

    // 算术
    IMatrix<T> add(IMatrix<T> other);
    IMatrix<T> subtract(IMatrix<T> other);
    IMatrix<T> multiply(IMatrix<T> other);              // 逐元素
    IMatrix<T> divide(IMatrix<T> other);

    // 矩阵运算
    IMatrix<T> mmul(IMatrix<T> other);                  // 矩阵乘
    IVector<T> mmul(IVector<T> vector);                 // 矩阵-向量
    IMatrix<T> mmul(double scalar);                     // 标量乘
    double frobeniusInnerProduct(IMatrix<T> other);     // sum(A*B)，同形状
    IMatrix<T> transpose();                             // 返回新矩阵
    IMatrix<T> inverse();
    double determinant();
    double trace();
    int rank();

    // 分解与范数
    Tuple2<IVector<T>, IMatrix<T>> eigen();             // 特征值、特征向量
    Tuple2<IVector<T>, IMatrix<T>> qrEigen();           // eigen() 别名
    Tuple3<IMatrix<T>, IVector<T>, IMatrix<T>> svd();
    double frobeniusNorm();
    double norm1();
    double norm();

    // 统计
    IMatrix<T> sum();
    IMatrix<T> mean();
    IVector<T> rowSums();
    IVector<T> sum(int axis);
    IVector<T> mean(int axis);

    // 变换
    IMatrix<T> center();
    IMatrix<T> normalize();
    IMatrix<T> covariance();

    // 逐元素
    IMatrix<T> abs();
    IMatrix<T> sqrt();
    IMatrix<T> exp();
    IMatrix<T> log();
    IMatrix<T> pow(T exponent);

    // NumPy 对齐的补充
    IMatrix<T> outer(IMatrix<T> other);
    IMatrix<T> kron(IMatrix<T> other);
}
```

### IPlot

`com.yishape.lab.math.plot.IPlot` 聚合了 `Chart2d`、`ChartStyleConfig` 与
`ChartExport`。图表方法返回 `IPlot` 以便链式调用。导出使用
`saveAsHtml` / `saveAsSvg` / `saveAsPng` / `saveAsPdf`——不存在
`saveToFile(String)`。

```java
public interface IPlot extends Chart2d, ChartStyleConfig, ChartExport, Serializable {
    // Chart2d —— 代表性子集（均返回 IPlot）
    IPlot line(IVector x, IVector y);
    IPlot line(IVector x);
    IPlot scatter(IVector x, IVector y);
    IPlot pie(IVector x);
    IPlot bar(IVector x);
    IPlot hist(IVector x, boolean fittingLine);
    IPlot boxplot(IVector data);
    IPlot violinplot(IVector data);                 // 方法名：violinplot
    IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels);
    IPlot radar(IVector data, List<String> indicators);
    IPlot gauge(double value, double max, double min);

    // ChartStyleConfig 样式配置
    IPlot title(String titleText);
    IPlot title(String titleText, String subtitleText);
    IPlot xlabel(String name);
    IPlot ylabel(String name);
    IPlot theme(String themeName);
    IPlot legend();
    IPlot size(int width, int height);

    // ChartExport 导出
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
    // 返回 OptResult——不是 Tuple2<Float, IVector>
    OptResult optimize(IVector initX,
                       IObjectiveFunction objectiveFunction,
                       IGradientFunction gradientFunction);

    // AD 集成（default 方法）
    OptResult optimize(IVector initX,
                       Function<IDiffVector, IDiffVector> lossFun);
}
```

`OptResult` 提供 `getOptimalValue()`、`getOptimalPoint()`、`isConverged()`、
`getIterations()`、`getFinalGradientNorm()` 以及历史列表。

### IRegression

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix features, IVector labels);   // 返回 this
    double[] fitPredict(IMatrix features, IVector labels);
    double predict(IVector x);                           // double，单样本
    double[] predictBatch(IMatrix features);             // double[]，批量
    boolean isTrained();
    RegressionResult getResult();
}
```

### IClassifier

```java
public interface IClassifier extends ISerializableModel {
    IClassifier fit(IMatrix feature, String[] labels);   // 返回 this
    String predict(IVector x);
    Map<String, Double> predictProb(IVector x);
    String[] predictBatch(IMatrix features);
    BatchPredResult predictBatchWithProbs(IMatrix features);
    boolean isTrained();
    ClassificationMetrics getMetrics();
    void setMetrics(ClassificationMetrics metrics);
    default ClfResult getResult();                       // default 常为 null——见警告
}
```

### ITransform

预处理器与降维器的公共契约。

```java
public interface ITransform<T extends Number> extends Serializable {
    boolean ifTrained();
    ITransform<T> fit(IMatrix feature);
    IMatrix<T> transform(IMatrix feature);
    IMatrix<T> getFeature();
    default IMatrix<T> fitTransform(IMatrix feature);
}
```

## 优化算法

### 目标函数与梯度函数

方法名是 `computeObjective` / `computeGradient`（不是 `compute`），
目标函数返回原始 `double`（不是 `float`）。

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

通过 `Opts.lbfgs()` 获取 `IOptimizer`。迭代历史在 `OptResult` 上
（`getFunctionValueHistory()`、`getGradientNormHistory()`、
`getParameterHistory()`）。

```java
IOptimizer opt = Opts.lbfgs();
OptResult result = opt.optimize(x0, objective, gradient);
double best = result.getOptimalValue();
IVector point = result.getOptimalPoint();
```

## 降维算法

所有降维器实现 `ITransform<Double>`，经由 `ML.dr` 创建。
具体类（`RerePCA`、`RereTSNE`、`RereUMAP`、`RereSVD`）接口一致：
`setNComponents(int)`、`fit(IMatrix)`、`transform(IMatrix)`、
`getFeature()`、`dimensionReduction(IMatrix, int)`。

```java
public class RerePCA implements ITransform<Double>, ISerializableModel {
    public RerePCA();
    public ITransform<Double> fit(IMatrix feature);
    public IMatrix transform(IMatrix feature);
    public IMatrix getFeature();
    public RerePCA setNComponents(int nComponents);
    public int getNComponents();
    public IMatrix dimensionReduction(IMatrix originalData, int dim);
    // 继承：ITransform 的 fitTransform(IMatrix)
}
```

`RereTSNE`、`RereUMAP`、`RereSVD` 声明相同的公共方法，
各自 `setNComponents` 返回自身类型。优先使用门面：

```java
var reduced = ML.dr.pca(2).fitTransform(data);   // 返回 ITransform<Double>
```

> **注意。** `ML.dr.pca(...)` 返回 `ITransform<Double>`，因此具体类的
> getter（如 `getNComponents()`）未经强转不可直接调用。
> `fitTransform`、`transform`、`fit` 在接口上，是受支持的调用路径。

## 机器学习

### 回归

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix features, IVector labels);
    double predict(IVector x);
    double[] predictBatch(IMatrix features);
    RegressionResult getResult();
}
```

`RereLinearRegression`（`com.yishape.lab.math.ml.reg`）实现
`IRegression`、`IGradientFunction`、`IObjectiveFunction`：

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

`RegularizationType` 是**嵌套**枚举：
`RereLinearRegression.RegularizationType { NONE, L1, L2, ELASTIC_NET }`。

> **警告 — 线性回归 `fit` 忽略 L1/L2。** 早期版本把
> `ML.reg.linear(l1, l2)` 写成训练正则化模型。
>
> 旧文档中的错误写法：
> ```java
> var lr = ML.reg.linear(0.0, 0.1);  // L1, L2 正则化系数
> lr.fit(X, y);
> ```
> 实测行为：现行 `RereLinearRegression.fit` 通过 `AD.optimize` 优化纯 MSE
> 目标——目标式中没有正则项。`lambda1`/`lambda2` 只在
> `computeObjective`/`computeGradient` 中生效，而那条路径仅由已废弃的
> `fitWithManualGradient` 消费。因此 `ML.reg.linear(0.0, 0.1)` 实际训练的
> 是无正则 OLS。
>
> 实际运行过的可用替代：
> ```java
> IRegression reg = ML.reg.linear(0.0, 0.0);
> reg.fit(X, y);
> double yhat = reg.predict(Linalg.vector(new double[]{6, 1}));
> ```
> 实测输出：
> ```
> predict([6,1])≈11.99
> ```
> 请用 `r2ScoreOn(X_val, y_val)` / `rmseOn(...)` 在留出集上评估。

### 分类

> **警告 — `ClassificationResult` 不存在。** 早期版本记录了类
> `com.yishape.lab.math.ml.ClassificationResult`，含 `getAccuracy()`、
> `getConfusionMatrix()` 等。该类型不在 classpath 上。
>
> 旧文档中的错误调用：
> ```java
> import com.yishape.lab.math.ml.ClassificationResult;
> ClassificationResult result = logReg.fit(X, labels);
> ```
> 实测编译失败（`javac -J-Duser.language=en`）：
> ```
> error: cannot find symbol
> import com.yishape.lab.math.ml.ClassificationResult;
>                               ^
>   symbol:   class ClassificationResult
>   location: package com.yishape.lab.math.ml
> 2 errors
> ```
> 实际运行过的可用替代（反射探测）：
> ```
> B_CNFE: java.lang.ClassNotFoundException: com.yishape.lab.math.ml.ClassificationResult
> B_ClfResult_OK
> ```
> 真实类型是 **`com.yishape.lab.math.ml.clf.ClfResult`**（抽象类）。
> 各类别指标（准确率、精确率、召回率、F1、混淆矩阵）在
> **`ClassificationMetrics`**（`com.yishape.lab.math.ml.metric`）上，
> 经由 `ML.clf.classificationMetrics(model, X, y)` 获取。

`IClassifier` 接口面：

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

`ClfResult`（抽象类）提供 `getNumClasses()`、`isBinaryClassification()`、
`getLabelMapping()`、`getTrainAccuracy()`、`getLoss()`、
`getFeatureImportance()`、`getClassLabels()`、`toReport()`。
它**不**携带精确率/召回率或混淆矩阵——那些在 `ClassificationMetrics` 上。

`RereLogisticRegression`（`com.yishape.lab.math.ml.clf.lr`）实现
`IClassifier`、`IGradientFunction`、`IObjectiveFunction`
（`ISerializableModel` 经 `IClassifier` 继承而来）：

```java
public class RereLogisticRegression
        implements IClassifier, IGradientFunction, IObjectiveFunction {
    public RereLogisticRegression();
    public RereLogisticRegression(double lambda1, double lambda2);
    public IClassifier fit(IMatrix feature, String[] labels);
    public String predict(IVector x);
    public Map<String, Double> predictProb(IVector x);
    public double predictProbability(IVector x);   // 二分类 sigmoid
    public IMatrix getWeights();
    public IVector getBias();
    public boolean isBinaryClassification();
    public int getNumClasses();
    public void setRegularization(double lambda1, double lambda2);
    public RegularizationType getRegularizationType();
    // 嵌套枚举 RegularizationType { NONE, L1, L2, ELASTIC_NET }
}
```

> **警告 — 分类器 `fit` 之后 `getResult()` 返回 `null`。** 早期版本把
> `logReg.getResult()` 写成读取训练输出的途径。
>
> 旧文档中的错误调用：
> ```java
> var logReg = ML.clf.logisticRegression(0.0, 0.0);
> logReg.fit(X, labels);
> var clfResult = logReg.getResult();   // 期望训练摘要
> ```
> 实测输出（`fit` 成功后，经 `IClassifier` 与具体类
> `RereLogisticRegression` 两条路径探测）：
> ```
> P_B_OK result=null
> ```
> 实际运行过的可用路径——使用 `fit` 的返回值以及 `predict` / `predictProb`：
> ```java
> IClassifier logReg = ML.clf.logisticRegression();
> logReg.fit(X, labels);
> String prediction = logReg.predict(Linalg.vector(new double[]{3.5, 4.5}));
> Map<String, Double> probs = logReg.predictProb(Linalg.vector(new double[]{3.5, 4.5}));
> ```
> 实测输出：
> ```
> K_predict=a
> K2_predictProb={a=0.5000009103739234, b=0.4999990896260766}
> K_isTrained=true
> ```
> 回归路径不同：`fit` 之后 `IRegression.getResult()` **确实**返回已填充的
> `RegressionResult`（线性玩具数据上实测 `K_reg_r2≈1.0`）。

### RegressionResult

```java
public class RegressionResult implements IRichReport {
    public IVector getWeights();
    public IVector getBias();
    public double getLoss();
    public double getR2Score();   // 训练集 R²，由 fit 填充
    public double getRmse();      // 训练集 RMSE（无 getMse()）
    public String toReport();
}
```

验证集 R²：`RereLinearRegression.r2ScoreOn(X_val, y_val)`（传入未参与
训练的数据）。

### 分类工厂（`ML.clf`）

```java
IClassifier logisticRegression();
IClassifier logisticRegression(double l1Weight, double l2Weight);
IClassifier randomForest();
IClassifier xGboost();                          // 大写 G
IClassifier kNN(int k);
IClassifier decisionTree();
IClassifier linearSvm();
IClassifier ensembleClassifier(EnsembleClassifier.EnsembleStrategy strategy, long seed);
ClassificationMetrics classificationMetrics(IClassifier model, IMatrix feature, String[] trueLabels);
CrossValidationResult kFoldCrossValidation(IClassifier classifier, IMatrix<Double> X, String[] y, int k);
IClassifier loadClassifier(String modelPath);
void saveClassifier(IClassifier classifier, String modelPath);
```

### 聚类（`ML.clu`）

`ML.clu` 是 `CluWrapper`；工厂方法返回 `IClustering`
（`com.yishape.lab.math.ml.clu`）。

```java
// ML.clu 工厂方法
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

`ClusteringMetrics`（`com.yishape.lab.math.ml.clu`）提供 `getInertia()`、
`getSilhouetteScore()`、`getCalinskiHarabaszIndex()`、`getDaviesBouldinIndex()`、
`getBetweenClusterDistance()`、`getWithinClusterDistance()`、`toReport()`。

## 数据结构

### DataFrame

`com.yishape.lab.math.data.DataFrame` — 结构化数据，支持 CSV 读写与矩阵转换。

```java
public class DataFrame implements Serializable {
    public DataFrame();
    public DataFrame(List<Column> columns);

    // CSV 读写
    static DataFrame readCsv(String filePath) throws IOException;
    static DataFrame readCsv(String filePath, String separator,
                             boolean ifHasHead) throws IOException;
    void toCsv(String filePath) throws IOException;          // 写出：toCsv

    // 访问
    Column get(int position);
    Column getColumnByName(String columnName);
    List<Column> getColumns();
    List<String> getColumnNames();
    List<ColumnType> getColumnTypes();

    // 变更
    void addColumn(Column column);
    Column removeColumn(int position);
    DataFrame copy();
    void clear();

    // 切片
    DataFrame sliceColumn(int start, int end, int step);
    DataFrame sliceColumn(int start, int end);
    DataFrame slice(String rowExp, String colExp);

    // 转换
    IMatrix<Double> toMatrix();
    List<IVector<Double>> toVectors();

    // 属性
    int getRowCount();
    int getColumnCount();
    int[] shape();
    boolean isEmpty();
}
```

### Column 与 ColumnType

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

## 高性能计算

线性代数原语（GEMM、分解）、线性规划、HNSW 与传统最优化可分发到 Rust
原生后端。线性代数回退链为 GPU → HPC → SIMD → SISD；DL/AD 算子为
GPU → SIMD → SISD。HPC 需要 `--enable-native-access=ALL-UNNAMED`；
SIMD 需要 `--add-modules jdk.incubator.vector`。

基准表、后端选择与平台说明见
[HPC-Performance.md](HPC-Performance.md)——本节只是索引，刻意不复制
那些表格。

## 数据可视化

### 绘图接口

面向 `IPlot` 编程。用 `Plots.of(...)`、`Plots.ofSvg(...)`、
`Plots.ofJavaFx(...)` 或 `Plots.ofEcharts(...)` 创建绘图对象。

`IPlot` / `Chart2d` 上的图表族：line、scatter（含气泡）、area、step、
errorbar、pie、bar / barh / barStacked、hist、boxplot、violinplot、regplot、
qqplot、kdeplot、pairplot、jointplot、ecdfplot、candlestick、funnel、sankey、
sunburst、treemap、tree、graph、parallel、themeRiver、heatmap、radar、gauge，
以及极坐标三件套（polarBar / polarLine / polarScatter）。

样式（`ChartStyleConfig`）：`title`、`xlabel`、`ylabel`、`y2label`、`size`、
`theme`、`legend`、`xscale` / `yscale`、`setPalette`、`setDefaultStyle`、
`applyTheme`、`createGradientTheme`、`createMonochromeTheme`。

导出（`ChartExport`）：`show()`、`saveAsHtml`、`saveAsSvg`、`saveAsPng`、
`saveAsPdf`、`toHtml()`、`toJson()`、`toBase64Svg()`、`toBase64Png()`。

### SvgPlot 扩展（仅 SVG 后端）

`com.yishape.lab.math.plot.svg.SvgPlot` 实现 `IPlot` 并追加 SVG 专有方法。
经 `Plots.ofSvg(...)` / `Plots.svg(w, h)` 获取（返回类型是 `SvgPlot`，
不是 `IPlot`）：

```java
public class SvgPlot implements IPlot {
    public SvgPlot histogram(IVector data);
    public SvgPlot histogram(IVector data, int bins);
    public SvgPlot facetGrid(int rows, int cols, boolean shareX, boolean shareY);
    public SvgPlot maxScatterPoints(int maxPoints);      // 散点降采样上限
    public SvgPlot interactiveHtml(boolean enabled);     // HTML 导出内联 JS
}
```

### ColorPalette 与 ThemeManager

两者都在 `com.yishape.lab.math.plot`。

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

内建主题名包括 `default`、`light`、`dark`、`academic`、`business`、
`minimal`、`rainbow`、`vintage`、`futuristic`、`seaborn`、`colorblind`
（常量 `ThemeManager.THEME_*`）。

## 数学工具

`com.yishape.lab.math.RereMathUtil` — 类型转换、特殊函数、组合数学与随机数。

```java
public class RereMathUtil {
    // 类型转换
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

    // 随机数
    static int[] generateRandomInts(int start, int end, int num);
    static int[] generateRandomInts(long seed, int start, int end, int num);
    static float[] generateRandomFloats(int n);
    static float[] generateRandomFloats(long seed, int n);
    static double normalSample(double mean, double stdDev);

    // 特殊函数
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

    // 组合数学
    static long combination(int n, int k);
    static double logCombination(int n, int k);
    static long factorial(int n);
    static double logFactorial(int n);
    static double stirlingNumber2(int n, int k);

    // 比较辅助
    static boolean isClose(double a, double b);
    static boolean isClose(double a, double b, double rtol, double atol);
    static boolean allClose(double[] a, double[] b);
    static boolean allClose(double[] a, double[] b, double rtol, double atol);
    static double safeDoubleValue(Number number);
    static double safeDoubleValue(Number number, double defaultValue);
}
```

## 枚举类型

### RegularizationType（嵌套）

不是顶层类型。嵌套在回归与分类两个类中：

```java
// 嵌套于：com.yishape.lab.math.ml.reg.RereLinearRegression.RegularizationType
// 嵌套于：com.yishape.lab.math.ml.clf.lr.RereLogisticRegression.RegularizationType
public enum RegularizationType {
    NONE, L1, L2, ELASTIC_NET
}
```

> **注意。** 早期版本列出了顶层 `LineSearchType`
> （`ARMIJO`、`WOLFE`、`STRONG_WOLFE`）和
> `RereLBFGS.setLineSearchType(...)`。`src/main` 中不存在
> `LineSearchType` 类型。线搜索行为封装在
> `com.yishape.lab.math.optimize.RereLineSearch`（类，非枚举）中，
> 没有公开的枚举设置 API。

### ColumnType

见[数据结构](#数据结构)：`String, Numeric, Integer, Boolean, DateTime`。

## 数据类型

### Tuple2 / Tuple3

`com.yishape.lab.util` 下的泛型元组，被分解与求解器使用。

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

`IMatrix.eigen()` 返回 `Tuple2<IVector<T>, IMatrix<T>>`（特征值、特征向量）。
`IMatrix.svd()` 返回 `Tuple3<IMatrix<T>, IVector<T>, IMatrix<T>>`。

## 使用指南

### 异常处理

- `IllegalArgumentException` — 参数无效
- `UnsupportedOperationException` — 当前后端不支持该操作
- `ArithmeticException` — 数学计算失败
- `IndexOutOfBoundsException` — 数组越界
- `DecompositionFailedException`（及其子类）— 分解失败

### 性能建议

1. 优先使用批量向量/矩阵运算而非逐元素循环；热点循环用
   `getData()` / `toDoubleArray()`。
2. 仅在内存受限且精度要求不高时选择 `float`。
3. 大规模 GEMM 与分解会自动使用 HPC / SIMD；用
   `--add-modules jdk.incubator.vector` 启用 SIMD。
4. `transpose()` 返回新矩阵；仅在确实需要原地修改时用 `transposeInPlace()`。

### 最佳实践

1. 面向 `IMatrix` / `IVector` / `IPlot` 与静态门面编程。
2. 距离类模型前先标准化特征（`ML.preproc.standardScaler()`）。
3. 用留出数据评估（`r2ScoreOn`、`ML.clf.classificationMetrics`、
   `ML.clf.kFoldCrossValidation`）。
4. 自定义自动微分算子用 `AD.checkGradient` 校验梯度。

## 时间序列分析

### TimeSeriesData

单变量与多变量序列容器。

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

统一分析（模型选择、预测、诊断）。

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

`AnalysisConfig` 用 `AnalysisConfig.Builder` 构建（候选模型、选择准则、
预测步数、置信水平、诊断开关）。

### TimeSeriesForecasting

静态辅助方法；每个方法首参数为 `IVector<Double>`。默认置信度 95%
（`DEFAULT_CONFIDENCE = 0.95`）。推荐使用 `TSA.forecast` 包装器
（`TSA.forecast.arima(y, 1, 0, 1, 10)`），它通过重载省去末尾的
`confidence` 参数。

```java
// 顶层类型：com.yishape.lab.math.timeseries.ForecastResult
public class ForecastResult {
    public final IVector<Double> forecast;
    public final IVector<Double> lowerBound;
    public final IVector<Double> upperBound;
    public final double mse, mae, mape;
    public final String modelType;
    public final double confidenceLevel;
}

// 顶层类型：com.yishape.lab.math.timeseries.TimeSeriesForecasting
public class TimeSeriesForecasting {
    static final double DEFAULT_CONFIDENCE = 0.95;  // 包级私有，非公开 API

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
// 顶层类型：com.yishape.lab.math.timeseries.FilterResult
public class FilterResult {
    public final IVector<Double> filtered;
    public final IVector<Double> noise;
    public final double snr;
    public final String filterType;
}

// 顶层类型：com.yishape.lab.math.timeseries.TimeSeriesFiltering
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
// 顶层类型：com.yishape.lab.math.timeseries.DecompositionResult
public class DecompositionResult {
    public final IVector<Double> trend;
    public final IVector<Double> seasonal;
    public final IVector<Double> residual;
    public final IVector<Double> original;
    public final DecompositionModel model;
    public final int period;
    public final double trendStrength, seasonalStrength, residualStrength;
}

// 顶层类型：com.yishape.lab.math.timeseries.TimeSeriesDecomposition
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

相关：`LevinsonDurbinSolver`（`com.yishape.lab.math.timeseries.solver`）
以 O(n²) 求解 Yule-Walker 与一般 Toeplitz 方程组；`TimeSeriesUtils` 提供
PACF/ACF 与平稳性辅助方法。

---

**API 参考手册** — 主要 API 面的综合参考，助您快速开发。

## 相关文档

- [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) — 门面 / 接口分离背后的设计规则
- [HPC-Performance.md](HPC-Performance.md) — 原生后端、SIMD 与基准细节
- [YSD-Model-Serialization.md](YSD-Model-Serialization.md) — `ML.clf.saveClassifier` 使用的模型存取格式
- [Vector-Operations.md](Vector-Operations.md) — `IVector` 详解
- [Matrix-Operations.md](Matrix-Operations.md) — `IMatrix` 详解与广播
- [Machine-Learning.md](Machine-Learning.md) — `ML` 门面指南与工作流
- [Visualization-Plotting.md](Visualization-Plotting.md) — `Plots` 图库与样式
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — `Opts` 优化器与线性规划
- [Autodiff-Reference.md](Autodiff-Reference.md) — `AD` 反向/前向模式参考
- [Statistics-Operations.md](Statistics-Operations.md) — `Stats` 分布与检验
- [Time-Series-Analysis.md](Time-Series-Analysis.md) — `TSA` 预测与分解
- [examples/Matrix-Examples.md](examples/Matrix-Examples.md) — 广播与稠密数组速查
