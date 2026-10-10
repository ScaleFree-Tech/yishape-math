# YiShape-Math 易形数学

[![Java](https://img.shields.io/badge/Java-25+-blue.svg)](https://www.oracle.com/java/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE.txt)
[![Version](https://img.shields.io/badge/Version-0.5.0-blue.svg)]()

[English](README.md) | **简体中文**

## 项目简介

**易形数学（YiShape-Math）** 是一个基于Java开发的数学计算库，提供向量&矩阵运算、数据可视化、统计学、最优化、距离度量学习、多目标规划、时间序列、信号处理、机器学习、向量索引等核心功能，其API设计最大程度拟合了Python NumPy、SkLearn等现代数值计算库的API风格。项目源自发起人读博期间研究距离度量学习算法时的最优化代码积累，后用于 电子科技大学 等高校 的《商务统计》、《商业大数据》、《数据分析与决策》等课程的实验教学。近年来经SIMD、Rust后端支持、BLAS3 等方面性能优化改造，当前已经具备Java领域领先的工业级性能水准。本库当前也是 [易形空间 向量数据库管理系统（YiShape VecDB）](https://github.com/ScaleFree-Tech/YiShape-VecDB) 和[易形深度学习（YiShape DeepLearning）](https://github.com/ScaleFree-Tech/yiShape-dl) 的底层数值计算引擎，并已用于科学计算、商务数据分析、运筹学和机器学习的各类商业场景。为方便学习，我们提供的[ModelZoo](model_zoo/)下有大量应用建模示例，同时我们也正在编写中文版的[教材](book/)，内容完善将翻译对应的英文版本。

### 核心模块

![核心模块关系图](docs/images/mindmap.png)

## 主要功能

### 🔢 核心数学运算

- **向量运算**: 向量创建、数学运算、统计运算、切片索引等
- **矩阵运算**: 矩阵创建、基本运算、线性代数、矩阵变换、矩阵分解等
- **数学工具**: 类型转换、随机数生成、数学函数

### 📋 数据框操作

- **结构化数据处理**: 完整的DataFrame数据处理功能
- **CSV文件读写**：支持自定义分隔符、表头、编码设置
- **灵活数据切片**：行切片、列切片、通用切片，支持负数索引和步长

### 📈 统计学运算

- **概率分布**: 14种概率分布（正态、t、卡方、F、均匀、指数、Beta、Gamma、伯努利、二项、泊松、几何、负二项、离散均匀）和多元分布
- **概率函数与统计描述**: PDF、CDF、PPF、SF、ISF计算, 均值、方差、标准差、中位数、众数、偏度、峰度等
- **假设检验**: t检验、卡方检验、F检验、参数估计、置信区间估计
- **方差分析**: 单因素ANOVA、双因素ANOVA、重复测量ANOVA
- **统计模型**: 高斯混合模型(GMM)、EM算法

### 📊 数据可视化

- **基础图表**: 线图、散点图、饼图、柱状图、直方图、箱线图、K线图、小提琴图、回归图、核密度曲线图、配对图、联合图、热力图、漏斗图、桑基图、旭日图、热力图、雷达图等
- **统一样式系统**: matplotlib风格样式表达式、流式API、主题管理
- **三种后端实现**: SVG（内置）、JavaFx、Echarts三种后端实现，适用于不同场景

### 🧠 机器学习算法

- **线性回归**: 支持L1、L2、ElasticNet正则化，LBFGS优化
- **分类算法**: 逻辑回归、XGBoost、RandomForest、EnsembleClassifier
- **聚类算法**: K-Means++聚类、高斯混合模型聚类、聚类质量评估
- **降维算法**: PCA、SVD、t-SNE、UMAP等降维方法
- **模型评估**: 回归结果分析和分类结果分析

### ⚡ 数学最优化

- **优化器**: L-BFGS、DFP、共轭梯度法、最速下降法
- **在线优化器**: SGD、Adam
- **线搜索**: 一维搜索优化方法
- **线性规划求解器**: 单纯形法、内点法、拉格朗日乘数法、整数规划求解器
- **约束优化**: 拉格朗日乘数法、ADMM

### 🔗 自动微分

- **反向模式 AD**: `AD.vector()` 创建变量，`loss.backward()` 自动传播梯度，支持 40+ 种运算（含 softmax/gelu/silu/mish/clamp/dropout/layerNorm 等高级激活函数）
- **前向模式 AD**: `AD.jacobian()` 计算完整 Jacobian 矩阵，`AD.tangent()` 计算 Jacobian-vector product
- **混合模式 AD**: `MixedMode.hvp()` 计算 Hessian-vector product，`MixedMode.hessian()` 计算完整 Hessian，forward-over-reverse 架构
- **高阶微分**: `AD.grad()` tape-of-tape 架构支持任意阶梯度计算
- **VJP / vmap**: `AD.vjp()` 可复用向量-Jacobian积算子，`AD.vmap()` 自动批处理，`AD.batchVjp()` 批量 VJP
- **计算图工具**: 常量折叠、JIT 算子融合（`AD.fuse()`）、DOT 可视化（`AD.render()`）、JSON 调试导出（`AD.dumpGraphJson()`）
- **Neural ODE**: `AD.odeint()` 通过 adjoint method 反向传播梯度穿过 ODE 求解器，含 RK4 积分器
- **高级类型支持**: 稀疏矩阵 autodiff（`IDiffSparseMatrix`）、复数 Wirtinger 导数（`IDiffComplex`）、可微张量（`IDiffTensor`）、混合精度 FP32（`AD.diffFloat()`）
- **自定义操作**: `CustomOp` / `TensorCustomOp` 自包含可微操作，反向嵌入图节点
- **ML 集成**: `AD.optimize()` 一行代码替代手写梯度，与 L-BFGS/Adam/SGD 等优化器无缝配合

### 🎯 多目标决策

- **多目标线性规划 (MCLP)**: 加权求和法、字典序法、目标规划法、Pareto 最优法、AHP、TOPSIS、交互式 STEM 法
- **多目标二次规划 (MCQP)**: 针对二次目标函数的多目标优化，支持双目标快速求解及完整 MCLP 求解器迁移

### 📏 距离度量学习

- **自主研发 DDML 算法**: 正则化对角距离度量学习，已发表于 INFORMS Journal on Computing (2024)，支持 L1/L2/弹性网正则化和自动特征选择
- **经典 DML 算法**: NCA、LMNN、ITML、DML-eig、MMC、LDML、MCML、NCMML 等 14+ 种算法
- **核化 DML**: KLDA、KANMM、KDMLMJ、KODML 等核方法扩展

### 📡 信号处理

- **信号生成与滤波**: 基本波形生成、噪声信号、移动平均、中值滤波、巴特沃斯滤波器等
- **频谱分析**: FFT变换、功率谱密度、短时傅里叶变换、自相关分析等
- **小波分析**: 离散小波变换(DWT)、连续小波变换(CWT)、小波去噪、小波压缩等

### ⏰ 时间序列分析

- **数据管理**: 单变量/多变量时间序列、数据切片、重采样、时间戳处理等
- **预测方法**: 移动平均、指数平滑、ARIMA模型、Holt-Winters、自动模型选择等
- **滤波与分解**: 时域/频域滤波、趋势/季节性分解、STL分解、小波分解等

### 🚀 高性能计算

- **SIMD (Single Instruction, Multiple Data)支持**: 基于Java Vector API提供向量&矩阵乘法、通用函数、规约函数等方面的SIMD并行计算支持
- **Rust端HPC支持**：支持通过 Java FFM 调用 Rust 原生数值计算库，为线性代数、线性规划、近似最近邻搜索和最优化提供 **3-12×** 加速。HPC 模式与纯 Java SISD/SIMD 共享同一套 API，切换无需修改业务代码。

## 快速开始

### 环境要求

- Java 25 或更高版本
- Maven 3.6+

### 安装

#### 方式一：GitHub Packages（推荐）

在 `~/.m2/settings.xml` 中配置 GitHub Personal Access Token（需 `read:packages` 权限），`server` 的 `id` 须与仓库 `id` 一致。示例见 [`.github/maven-settings.example.xml`](.github/maven-settings.example.xml)。

**核心库（必选）：**

```xml
<repositories>
	<repository>
		<id>gitea</id>
		<url>http://git.yishape.com/api/packages/yishape-lab/maven</url>
	</repository>
</repositories>

<dependency>
  <groupId>com.yishape.lab</groupId>
  <artifactId>yishape-math</artifactId>
  <version>0.6.0</version>
</dependency>
```

**HPC 加速扩展（可选）：**

添加 Rust 原生加速层，为线性代数、线性规划等提供 3–12× 加速：

```xml
<repositories>
  <repository>
    <id>github-hpc</id>
    <url>https://maven.pkg.github.com/ScaleFree-Tech/yishape-math-hpc</url>
  </repository>
</repositories>

<dependency>
  <groupId>com.yishape.lab</groupId>
  <artifactId>yishape-math-hpc</artifactId>
  <version>0.5.0</version>
</dependency>
```

**GPU 加速扩展（可选）：**

添加 wgpu 着色器加速，为 autodiff 计算图提供 GPU 执行：

```xml
<repositories>
  <repository>
    <id>github-gpu</id>
    <url>https://maven.pkg.github.com/ScaleFree-Tech/yishape-math-gpu</url>
  </repository>
</repositories>

<dependency>
  <groupId>com.yishape.lab</groupId>
  <artifactId>yishape-math-gpu</artifactId>
  <version>0.5.0</version>
</dependency>
```

**绘图扩展（可选）：**

添加 ECharts 和 JavaFX 绘图后端（SVG 后端已内置，无需额外依赖）：

```xml
<repositories>
  <repository>
    <id>github-plot</id>
    <url>https://maven.pkg.github.com/ScaleFree-Tech/yishape-plot-ext</url>
  </repository>
</repositories>

<dependency>
  <groupId>com.yishape.lab</groupId>
  <artifactId>yishape-plot-ext</artifactId>
  <version>0.5.0</version>
</dependency>
```

> **注意**：`yishape-plot-ext` 使用 Java SPI 自动注册，添加依赖后即可直接使用 `Plots.ofEcharts()` 和 `Plots.ofJavaFx()`，无需手动配置。

#### 方式二：源码构建

无需 GitHub 账号，只需 JDK 25：

```bash
git clone https://github.com/ScaleFree-Tech/yishape-math.git
cd yishape-math
./mvnw install -DskipTests
```

HPC 和 GPU 扩展同样支持源码构建（`libs/` 目录已包含各平台预编译原生库，无需 Rust 工具链）：

```bash
# HPC（需预编译原生库放入 libs/ 目录）
git clone https://github.com/ScaleFree-Tech/yishape-math-hpc.git
cd yishape-math-hpc
./mvnw install -DskipTests -DskipNativeBuild=true

# GPU（需预编译原生库放入 libs/ 目录）
git clone https://github.com/ScaleFree-Tech/yishape-math-gpu.git
cd yishape-math-gpu
./mvnw install -DskipTests -DskipNativeBuild=true
```

#### JAR 下载

无需 Maven：仓库 `libs/` 目录已包含 `yishape-math`、`yishape-math-hpc`、`yishape-math-gpu` 的预编译 JAR 及全部依赖（batik、javafx、pdfbox、echarts-java 等），直接下载加入 classpath 即可使用。也可从 [Releases](https://github.com/ScaleFree-Tech/yishape-math/releases) 下载。

### JVM 运行参数

**SIMD / Vector API（可选）：**

**不加** `--add-modules jdk.incubator.vector` 时，本库仍可正常使用，向量运算走标量（SISD）实现；**加上**该参数后，运行时会探测并成功加载 Vector API，即可使用 SIMD 路径（默认尝试 SIMD，可用 `-Dyishape.math.use.simd=false` 强制始终使用标量）。

**HPC / GPU 原生访问（使用 HPC/GPU 扩展时必需）：**

```
--enable-native-access=ALL-UNNAMED
```

### API设计哲学

本库在API设计中参考了现代科学计算库的风格，如NumPy、SkLearn等，主要功能均包装在门面类中，并通过流式API引出绝大多数功能。十大门面入口类如下表所示，使用时输入如：ML.，IDE会提示类下的成员。

| 门面入口类| 包路径| 职责|
|--------|--------|------|
| `Linalg` | `com.yishape.lab.math.linalg` | 线性代数：矩阵/向量创建、分解、求解|
| `DataFrame` | `com.yishape.lab.math.data` | 数据框操作：结构化数据处理、CSV文件读写、数据切片|
| `Stats` | `com.yishape.lab.math.stats` | 统计学：概率分布、假设检验、参数估计|
| `ML` | `com.yishape.lab.math.ml` | 机器学习：分类、回归、降维、聚类、度量学习|
| `Opts` | `com.yishape.lab.math.optimize` | 优化：无约束优化、线性规划、在线优化|
| `AD` | `com.yishape.lab.math.autodiff` | 自动微分：反向/前向/混合模式、计算图优化、Neural ODE、稀疏/复数/Tensor|
| `Signals` | `com.yishape.lab.math.signal` | 信号处理：生成、滤波、变换、分析|
| `TSA` | `com.yishape.lab.math.timeseries` | 时间序列：预测、分解、滤波、协整分析|
| `Plots` | `com.yishape.lab.math.plot` | 绘图：静态工厂创建 `IPlot`，支持 JavaFX/ECharts/SVG 后端|
| `VI` | `com.yishape.lab.math.vecidx` | 向量索引：最近邻搜索（hnsw、LSH、KD-Tree等）|

### 基本使用示例

#### 向量运算

```java
// 创建向量
var v1 = Linalg.vector(new double[]{1, 2, 3, 4});
var v2 = Linalg.range(10);

// 基本运算
var sum = v1.add(v2.slice("1:10:2"));
double dotProduct = v1.dot(v2.slice(5, -1, 1));

// 统计运算
double mean = v1.mean();
double std = v1.std(1);// ddof = 1, 计算样本标准差
```

#### 矩阵运算

```java
// 创建矩阵
var matrix1 = Linalg.ones(3, 3);
var matrix2 = Linalg.eye(3, 3);
var matrix3 = Linalg.rand(3, 3);

// 矩阵运算
var result = matrix1.add(matrix2).mmul(2.0);
var transposed = matrix2.t();
// 二维矩阵乘对应 NumPy np.dot(A,B) / A @ B，用 mmul；同形逐元素乘再求和用 frobeniusInnerProduct（≈ np.sum(A*B)）
```

#### DataFrame 数据框操作

```java
// 从CSV文件读取数据
var df = DataFrame.readCsv("data.csv", ",", true);

// 数据切片
var sliced = df.slice("1:3", "0:2");  // 行1-2，列0-1

// 转换为矩阵
var matrix = df.toMatrix();

// 保存数据
df.toCsv("output.csv");
```

#### 统计学分布

```java
// 创建分布
var normal = Stats.norm(0, 1);  // 正态分布
var tDist = Stats.t(10);  // t分布
var chi2Dist = Stats.chi2(5);  // 卡方分布
var fDist = Stats.f(3, 7);  // F分布
var uniform = Stats.uniform(0, 1);  // 均匀分布
var exp = Stats.exponential(2.0);  // 指数分布
var beta = Stats.beta(2, 3);  // Beta分布
var gamma = Stats.gamma(2, 1);  // Gamma分布
var bernoulli = Stats.bernoulli(0.3);  // 伯努利分布
var binomial = Stats.binomial(10, 0.5);  // 二项分布
var poisson = Stats.poisson(2.5);  // 泊松分布

// 概率函数计算
double pdf = normal.pdf(1.0);  // 概率密度函数
double cdf = normal.cdf(1.0);  // 累积分布函数
double ppf = normal.ppf(0.95);  // 百分点函数
double mean_val = normal.mean();  // 均值
double variance = normal.var();  // 方差
double[] samples = normal.sample(1000);  // 随机采样
```

#### 假设检验与参数估计

```java
// 创建样本数据
var sample = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8});

// 参数估计
var meanInterval = Stats.estimator.estimateMeanIntevalWithT(sample, 0.95);  // 均值置信区间

// 假设检验
var meanTest = Stats.tester.testMeanEqualWithT(2.0, sample, 0.95);  // 均值检验

// 方差分析
var group1 = Linalg.vector(new double[]{1, 2, 3, 4, 5});
var group2 = Linalg.vector(new double[]{2, 3, 4, 5, 6});
var result = Stats.anova.performOneWayANOVA(group1, group2);  // 单因素方差分析

// 相关性分析
var x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
var y = Linalg.vector(new double[]{2, 4, 6, 8, 10});
double correlation = Stats.corr(x, y);  // 皮尔逊相关系数
```

#### 数据可视化

```java
// 后端选择
// SVG 后端（内置，无需额外依赖）
Plots.ofSvg().line(x, y).show();

// ECharts 后端（需要 yishape-plot-ext 依赖）
Plots.ofEcharts().line(x, y).show();

// JavaFX 后端（需要 yishape-plot-ext 依赖）
Plots.ofJavaFx().line(x, y).show();

// 基础线图
var x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
var y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
Plots.of(800, 600)
    .line(x, y)
    .title("销售趋势图", "2024年各月销售数据")
    .xlabel("月份")
    .ylabel("销售额（万元）")
    .show();

// matplotlib风格样式表达式
Plots.of(800, 600)
    .line(x, y, "r-")        // 红色实线
    .line(x, y, "b--o")      // 蓝色虚线带圆圈
    .scatter(x, y, "ko")     // 黑色圆圈散点
    .title("样式表达式示例")
    .show();

// 高级颜色操作
PlotStyle style = new PlotStyle()
    .color("#3498DB")
    .lineWidth(2.5)
    .opacity(0.8)
    .emphasis(new PlotStyle().color("#E74C3C").lineWidth(4.0))
    .blur(new PlotStyle().opacity(0.3));

Plots.of(800, 600)
    .line(x, y, style)
    .title("高级样式应用")
    .show();

// 主题管理
Plots.of(800, 600, "dark")  // 使用dark主题
    .line(x, y)
    .title("暗色主题图表")
    .show();

// 散点图，矢量图
Plots.ofSvg().scatter(x, y)
    .title("身高体重关系图")
    .xlabel("身高（cm）")
    .ylabel("体重（kg）")
    .saveAsSvg("scatter_chart.svg");

// 饼图
IVector<Double> data = Linalg.vector(new double[]{30, 25, 20, 15, 10});
Plots.pie(data)
    .title("市场份额分布")
    .saveAsPng("pie_chart.png");

// 柱状图
Plots.bar(data)
    .title("销售业绩对比")
    .xlabel("季度")
    .ylabel("销售额（万元）")
    .saveAsPng("bar_chart.png");

// 直方图
var histData = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8});
Plots.hist(histData, true)  // true表示显示拟合线
    .title("数据分布直方图")
    .xlabel("数值区间")
    .ylabel("频次")
    .saveAsPng("histogram_chart.png");

// 箱线图
var boxData = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
List<String> labels = Arrays.asList("数据集");
Plots.boxplot(boxData, labels)
    .title("数据分布箱线图")
    .xlabel("指标")
    .ylabel("数值")
    .saveAsPng("boxplot_chart.png");

// K线图
double[][] candlestickArray = {{100, 110, 95, 115}, {110, 120, 105, 125}, {120, 115, 110, 130}};
var candlestickData = Linalg.matrix(candlestickArray);
var dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03");
Plots.ofEcharts().candlestick(candlestickData, dates)
    .title("股票价格K线图")
    .xlabel("日期")
    .ylabel("价格（元）")
    .saveAsHtml("candlestick_chart.html");

// 小提琴图
var violinData = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
Plots.violinplot(violinData, labels)
    .title("数据分布小提琴图")
    .xlabel("指标")
    .ylabel("数值")
    .saveAsPng("violin_chart.png");

```

#### 最优化算法

```java
// L-BFGS优化器示例
var optimizer = Opts.lbfgs();

// 定义目标函数（Rosenbrock函数）
IObjectiveFunction objFun = (IVector x) -> {
            double x1 = x.get(0);
            double x2 = x.get(1);
            return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
        };

// 定义梯度函数
IGradientFunction grdFun = (IVector x) -> {
            double x1 = x.get(0);
            double x2 = x.get(1);
            double[] grad = new double[2];
            grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
            grad[1] = 200 * (x2 - x1 * x1);
            return Linalg.vector(grad);
        };

// 执行优化
var initX = Linalg.ones(2);
var result = optimizer.optimize(initX, objFun, grdFun);
```

```java
// 在线Adam优化器示例
var adamOptimizer = Opts.onlineAdam();

// 初始化优化器
var initialParams = Linalg.zeros(2);
adamOptimizer.initialize(initialParams);

// 在线学习循环
for (int i = 0; i < numIterations; i++) {
    IVector gradient = computeGradient(adamOptimizer.getCurrentParams());
    double loss = computeLoss(adamOptimizer.getCurrentParams());
    
    // 执行一步优化
    IVector updatedParams = adamOptimizer.step(gradient, loss);
    
    if (loss < tolerance) break;
}
```

#### 线性规划

```java
// 创建单纯形法求解器
var solver = Opts.simplexLinProgSolver();

// 定义线性规划问题
// minimize 2x1 + 3x2
// subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0
var c = Linalg.vector(new double[]{2.0, 3.0});
var A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
var b_eq = Linalg.vector(new double[]{5.0});

// 求解(等式约束调用solveEq，小于等于约束调用solve)
var result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
var optimalSolution = result.getOptimalPoint();

System.out.println("最优解: " + optimalSolution);
System.out.println("最优值: " + optimalValue);

```

#### 整数规划（0-1规划）

```java
// 创建整数规划求解器
var solver = Opts.intLinProgSolver();

// 定义整数规划问题
// minimize x1 + x2
// subject to x1 + x2 = 3, x1 ≥ 0, x2 ≥ 0, x1,x2 ∈ Z
var c = Linalg.vector(new double[]{1.0, 1.0});
var A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
var b_eq = Linalg.vector(new double[]{3.0});

// 设置所有变量为整数(如果不是所有变量序号，则为混合整数规划)
solver.addIntegerVariables(0, 1);
// 另一种方法设置所有变量为整数变量
//solver.setAllVariablesInteger();
// 设置所有变量为二进制变量（0-1变量）
//solver.setAllVariablesBinary();

// 求解(等式约束调用solveEq，小于等于约束调用solve)
var result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
var optimalSolution = result.getOptimalPoint();

System.out.println("最优整数解 / Optimal solution: " + optimalSolution);
System.out.println("最优值 / Optimal value: " + optimalValue);

```

#### 多目标线性规划

```java
// 定义3个目标的线性系数
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0, 3.0}),
    Linalg.vector(new double[]{2.0, 1.0, 2.0}),
    Linalg.vector(new double[]{1.0, 1.0, 1.0})
};

// 不等式约束 Ax <= b
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},
    {2.0, 1.0, 0.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 8});

// 加权求和法求解
var solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
var result = solver.solve(c, A_ub, b_ub);

System.out.println(result.getSummary());
System.out.println("最优解 / Best solution: " + result.getSelectedSolution());
```

#### 多目标二次规划

```java
// 双目标二次规划：投资组合优化
IMatrix Q1 = Linalg.matrix(new double[][]{{0.1, 0.02}, {0.02, 0.08}}); // 风险矩阵
IVector c1 = Linalg.vector(new double[]{-0.08, -0.06});                 // 收益
IMatrix Q2 = Linalg.matrix(new double[][]{{0.05, 0.01}, {0.01, 0.04}});
IVector c2 = Linalg.vector(new double[]{-0.05, -0.07});

// 约束：权重和为1，各资产>=0
IMatrix A_ub = Linalg.matrix(new double[][]{{-1.0, -1.0}});
IVector b_ub = Linalg.vector(new double[]{-1.0});

// 快速双目标求解（权重0.5）
var result = Opts.mcqp.solveBiObjective(Q1, c1, Q2, c2, A_ub, b_ub, 0.5);

System.out.println("最优配置 / Optimal allocation: " + result.getSelectedSolution());
System.out.println("目标值 / Objective values: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

#### 自动微分

```java
// 反向模式：定义损失函数，自动计算梯度
var x = AD.vector(new double[]{3.0, 4.0});
var loss = x.pow(2).sum();         // f(x) = Σ x_i²
loss.backward();                     // 自动计算 ∂f/∂x = 2x
var grad = x.getGradient();         // [6.0, 8.0]

// ML 训练：无需手写梯度代码
// 用 AD.matrix() 包装特征矩阵，AD.constant() 包装标签向量
var Xm = AD.matrix((IDoubleMatrix) Xc);
var yConst = AD.constant((IDoubleVector) y);
var w0 = Linalg.zeros(nFeatures + 1);
var result = AD.optimize(w0,
    w -> Xm.matmul(w).sub(yConst).square().mean(),  // MSE 损失
    Opts.lbfgs()
);

// 前向模式 Jacobian
var J = AD.jacobian(z -> z.mul(z).exp(), x);

// Neural ODE: 梯度穿过 ODE 求解器反向传播
var z1 = AD.odeint(
    z -> z.tanh(),  // 动力学: dz/dt = tanh(z)
    z0, 0.0, 2.0, 0.1
);
var lossOde = z1.square().sum();
lossOde.backward();  // 通过 adjoint method 反向传播
```

#### 线性回归

```java
// 创建线性回归模型（L2正则化，岭回归）
// lambda1>0 → L1, lambda2>0 → L2, 均大于0 → ElasticNet
var lr = ML.reg.linear(0.0, 0.1);

// 训练模型
var result = lr.fit(featureMatrix, labelVector);

// 预测
double prediction = lr.predict(newFeatureVector);
```

#### 降维

```java
// 创建PCA降维器
var pca = ML.dr.pca(2);

// 执行降维
var reducedData = pca.fitTransform(originalData);
```

#### 逻辑回归分类

```java
String path = "path of iris dataset/iris.csv";
try {
    // 读取数据集
    var df = DataFrame.readCsv(path);
    // 提取特征和标签
    var feature = df.sliceColumn(0, -1).toMatrix(); // 取除最后一列外的所有列
    var labels = df.getColumn(-1).toStringArray(); // 取数据框最后一列
    // 创建逻辑回归分类器（两个参数分别是L1和L2正则化系数）
    var lr = ML.clf.logisticRegression(0.0,0.0);
    // 训练模型
    var res = lr.fit(feature, labels).getResult();
    System.out.println(res);
    // 预测类别
    var predicted = lr.predictBatch(feature);
    // 计算分类指标
    var metrics = ML.clf.classificationMetrics(lr, feature, labels);
    System.out.println(metrics);
    // 交叉验证
    var result = ML.clf.kFoldCrossValidation(lr, feature, labels, 3);
    System.out.println(result);
} catch (Exception e) {
    e.printStackTrace();
}
```

#### 距离度量学习

```java
// 学习对角度量（特征选择）
var metric = ML.dml.diagDml(0.1, 0.01).fit(features, labels);

// 转换数据
var transformed = metric.transform(features);

// 查看特征权重
IMatrix<Double> diag = metric.transformMatrix();
for (int i = 0; i < diag.getRowNum(); i++) {
    System.out.printf("Feature %d weight: %.4f%n", i, Math.sqrt(diag.get(i, i)));
}
```

#### 信号处理

```java
// 生成信号
var time = Signals.linspace(0, 1, 1000);
var signal = Signals.sin(2 * Math.PI * 5 * time);  // 5Hz正弦波

// 添加噪声
var noise = Signals.randn(1000).mul(0.1);
var noisySignal = signal.add(noise);

// 卡尔曼滤波
var filteredSignal = Signals.kalmanFilter(noisySignal, 0.1);

// 信号可视化
Plots.of(800, 400)
    .line(time, signal, "b-", "原始信号 / Original Signal")
    .line(time, noisySignal, "r-", "含噪声信号 / Noisy Signal")
    .line(time, filteredSignal, "g-", "滤波后信号 / Filtered Signal")
    .xlabel("时间 (秒) / Time (s)")
    .ylabel("幅度 / Amplitude")
    .title("信号处理示例 / Signal Processing Example")
    .legend()
    .show();
```

#### 时间序列分析

```java
var values = Linalg.vector(new double[]{10, 12, 13, 15, 18, 20, 22, 25, 28, 30});
var ts = TSA.data(values, "sales");

// 分解
var decomp = TSA.decompose.classical(values, 4, DecompositionModel.ADDITIVE);
System.out.println("Trend: " + decomp.getTrend());
System.out.println("Seasonal: " + decomp.getSeasonal());

// 预测
var forecast = TSA.forecast.arima(values, 2, 1, 1, 3, 0.95);
System.out.println("Forecast: " + forecast.getForecast());
System.out.println("95% CI lower: " + forecast.getLowerBounds());
System.out.println("95% CI upper: " + forecast.getUpperBounds());
```

## 核心类文档

- [API设计哲学 (API Design Philosophy)](docs/zh/API-DESIGN-PHILOSOPHY.md)
- [向量操作 (Vector Operations)](docs/zh/Vector-Operations.md)
- [矩阵操作 (Matrix Operations)](docs/zh/Matrix-Operations.md)
- [DataFrame 数据框操作 (DataFrame Operations)](docs/zh/DataFrame-Operations.md)
- [数学工具类 (Math Utilities)](docs/zh/Math-Utilities.md)
- [复数运算 (Complex Operations)](docs/zh/Complex-Operations.md)
- [稀疏矩阵运算 (Sparse Operations)](docs/zh/Sparse-Operations.md)
- [统计操作 (Statistics Operations)](docs/zh/Statistics-Operations.md)
- [数据可视化 (Data Visualization)](docs/zh/Visualization-Plotting.md)
- [机器学习 (Machine-Learning)](docs/zh/Machine-Learning.md)
- [距离度量学习 (DML)](docs/zh/DML-Operations.md)
- [优化算法 (Optimization Algorithms)](docs/zh/Optimization-Algorithms.md)
- [自动微分 (Autodiff)](docs/zh/Autodiff-Reference.md)
- [多目标线性规划 (MCLP)](docs/zh/MCLP-Operations.md)
- [多目标二次规划 (MCQP)](docs/zh/MCQP-Operations.md)
- [信号处理 (Signal Processing)](docs/zh/Signal-Processing.md)
- [时间序列分析 (Time Series Analysis)](docs/zh/Time-Series-Analysis.md)
- [HPC 性能指南 (HPC Performance)](docs/zh/HPC-Performance.md)

## 使用示例

- [向量运算示例](docs/zh/examples/Vector-Examples.md)
- [矩阵运算示例](docs/zh/examples/Matrix-Examples.md)
- [DataFrame 数据框示例](docs/zh/examples/DataFrame-Examples.md)
- [数学工具类示例](docs/zh/examples/Math-Utilities-Examples.md)
- [统计操作示例](docs/zh/examples/Statistics-Examples.md)
- [数据可视化示例](docs/zh/examples/Visualization-Plotting-Examples.md)
- [机器学习示例](docs/zh/examples/Machine-Learning-Examples.md)
- [距离度量学习示例](docs/zh/examples/DML-Examples.md)
- [优化算法示例](docs/zh/examples/Optimization-Examples.md)
- [自动微分示例](docs/zh/examples/Autodiff-Examples.md)
- [多目标线性规划示例](docs/zh/examples/MCLP-Examples.md)
- [信号处理示例](docs/zh/examples/Signal-Processing-Examples.md)

## 项目结构

### 整体架构图

```mermaid
graph TB
    subgraph "应用层 (Application Layer)"
        VIZ[数据可视化层<br/>Data Visualization Layer<br/>RerePlot, IPlot, Plots<br/>ColorPalette, ThemeManager]
        ML[机器学习层<br/>Machine Learning Layer<br/>RereLinearRegression, RereLogisticRegression<br/>KMeansPlusPlus, GMMClustering<br/>RerePCA, RereSVD, RereTSNE, RereUMAP]
        STAT[统计分析层<br/>Statistical Analysis Layer<br/>Stats, Distributions<br/>ANOVA, HypothesisTesting<br/>GaussianMixtureModel, EMAlgorithm]
        TS[时间序列层<br/>Time Series Layer<br/>Series, TimeSeriesData<br/>TimeSeriesAnalyzer, TimeSeriesForecasting<br/>ARIMA, GARCH, VAR]
        SIG[信号处理层<br/>Signal Processing Layer<br/>Signals, SignalGeneration<br/>SignalUtilities, WaveletAnalysis<br/>RereFFT, RereDCT, RereHilbert]
        AUD[音频处理层<br/>Audio Processing Layer<br/>AudioAnalyzer, AudioProcessor<br/>MusicAnalyzer, MusicGenerator<br/>AudioFeatures, AudioPlots]
        IMG[图像处理层<br/>Image Processing Layer<br/>ImageData, ImageFilter<br/>ImageSegmentation, ImageTransform<br/>SIFTFeatureDetector, SURFFeatureDetector]
    end
    
    subgraph "中间层 (Middle Layer)"
        DATA[数据处理层<br/>Data Processing Layer<br/>DataFrame, Column<br/>ColumnType]
        OPT[优化算法层<br/>Optimization Layer<br/>RereLBFGS, RereLineSearch<br/>RereOnlineAdam, RereOnlineSGD<br/>IOptimizer, IObjectiveFunction]
        AUDIFF[自动微分层<br/>Autodiff Layer<br/>IDiffVector, IDiffMatrix<br/>IDiffTensor, IDiffSparseMatrix<br/>IDiffComplex, AD, MixedMode<br/>CustomOp, VjpFunction<br/>GraphOptimizer, FusedOps]
        COMP[计算加速层<br/>Computing Acceleration Layer<br/>CPUComputeFloatUtils<br/>CPUComputeDoubleUtils]
    end
    
    subgraph "基础层 (Foundation Layer)"
        MATH[基础数学层<br/>Core Math Layer<br/>IMatrix, IVector<br/>RereDoubleMatrix, RereFloatMatrix<br/>RereDoubleVector, RereFloatVector<br/>Linalg, SliceExpressionParser]
        UTIL[工具类层<br/>Utility Layer<br/>RereMathUtil, StringUtils<br/>Tuple2-9, RereTree]
    end
    
    VIZ --> MATH
    VIZ --> DATA
    VIZ --> COMP
    ML --> MATH
    ML --> OPT
    ML --> AUDIFF
    ML --> COMP
    AUDIFF --> MATH
    AUDIFF --> OPT
    STAT --> MATH
    STAT --> COMP
    TS --> MATH
    TS --> DATA
    TS --> COMP
    SIG --> MATH
    SIG --> DATA
    SIG --> COMP
    AUD --> MATH
    AUD --> DATA
    AUD --> COMP
    IMG --> MATH
    IMG --> DATA
    IMG --> COMP
    DATA --> MATH
    DATA --> UTIL
    OPT --> MATH
    OPT --> COMP
    COMP --> MATH
```

### 文件结构

[文件结构](file_structure.md "点击查看文件结构")

## 高性能计算

过去40年，高性能数值计算库主要由Fortran、C++及Rust语言构建，如BLAS、LAPACK、Highs等。虽然我们已在SIMD、BLAS3 等方面作了最大程度的优化，但Java作为一种主要用于商务系统的虚拟机语言，短期内难以补全在CPU密集数值计算领域的积累。鉴于此，我们为本库构建了一种HPC （High Performance Computing）模式，即通过Java FFM调用由Rust语言封装的Faer、Highs等库，以实现原生的高性能计算。因此，本库主要有三种后端支持：SISD、SIMD、HPC，如下表介绍。

**Maven（须与 yishape-math 同版本；不随主库传递，须显式声明）:**

```xml
<repositories>
  <repository>
    <id>github-hpc</id>
    <url>https://maven.pkg.github.com/ScaleFree-Tech/yishape-math-hpc</url>
  </repository>
</repositories>

<dependency>
    <groupId>com.yishape.lab</groupId>
    <artifactId>yishape-math-hpc</artifactId>
    <version>0.5.0</version>
</dependency>
```

`settings.xml` 中为 `github-hpc` 配置 PAT，见 [`.github/maven-settings.example.xml`](.github/maven-settings.example.xml)。Windows 预编译库已打入 HPC JAR 的 `META-INF/native-libs/windows-x86_64/`；运行应用时需 `--enable-native-access=ALL-UNNAMED`。

**三种执行后端**:

| 后端| 说明| 适用场景|
|------|------|------|
| **YiShape SISD** | 纯 Java 标量| 零依赖部署|
| **YiShape SIMD** | Java Vector API 向量化| 通用加速|
| **YiShape HPC** | Rust 原生 via JNI| 大规模极致性能|

为验证本库的数值计算性能，我们针对常见的数值计算场景，如SVD、GEMM、线性规划等，与其它著名的数值计算库，如Commons Math4（CM4）、NumPy（BLAS/LAPACK Python封装）进行了对比验证。

> 测试环境：Java 25，Intel Core i7-13700H，DDR5-5600。

**SVD 分解**（单位 ms）

| 规模 | SISD | SIMD | HPC | CM4 | NumPy |
|------|-----:|-----:|----:|----:|------:|
| 200×200 | 54.7 | 91.9 | **15.2** | 87.4 | 90.8 |
| 500×500 | 775 | 876 | **131** | 1818 | 555 |
| 1000×1000 | 7131 | 6146 | **597** | 23551 | 1978 |

**GEMM 矩阵乘法**（单位 ms）

| 规模 | SISD | SIMD | HPC | CM4 | NumPy |
|------|-----:|-----:|----:|----:|------:|
| 500×500 | 16.1 | 20.2 | 6.3 | 176 | **3.1** |
| 1000×1000 | 136 | 146 | 33.5 | 1975 | **28.8** |
| 1500×1500 | 539 | 581 | 111 | 23879 | **101** |

**Cholesky 分解**（单位 ms）

| 规模 | SISD | SIMD | HPC | CM4 | NumPy |
|------|-----:|-----:|----:|----:|------:|
| 200×200 | **0.46** | 4.1 | 4.9 | 1.5 | 4.0 |
| 500×500 | **5.0** | 5.2 | 24.0 | 13.7 | 11.3 |
| 1000×1000 | 78.1 | 63.3 | 50.8 | 106 | **33.8** |

**LU 分解**（单位 ms）

| 规模 | SISD | SIMD | HPC | CM4 | NumPy |
|------|-----:|-----:|----:|----:|------:|
| 200×200 | 8.2 | 8.8 | 12.4 | 9.6 | **2.1** |
| 500×500 | 85.3 | **41.4** | 58.5 | 49.2 | 92.8 |
| 1000×1000 | 334 | 239 | 150 | 507 | **146** |

**QR 分解**（单位 ms）

| 规模 | SISD | SIMD | HPC | CM4 | NumPy |
|------|-----:|-----:|----:|----:|------:|
| 200×200 | 8.0 | 7.5 | 106 | **4.4** | 23.1 |
| 500×500 | 85.5 | 63.2 | 283 | 111 | **109** |
| 1000×1000 | 666 | 486 | 1039 | 802 | **345** |

**线性方程组求解 Ax=b**（单位 ms）

| 规模 | SISD | SIMD | HPC| CM4 | NumPy |
|------|-----------|-----------|-----------------|----------|------------|
| 100 | 1.7 | **0.94** | 2.8 | 0.73 | 9.8 |
| 500 | 9.8 | **8.9** | 42.6 | 44.2 | 121 |
| 1000 | **83.9** | 97.0 | 101 | 574 | 154 |
| 1500 | 283 | 270 | 189 | 2919 | **165** |

**线性规划 (LP)**（单位 ms；SISD 列为本库的纯Java实现：RereSimplexLinProgSolver，HPC和SciPy均使用线性规划专业求解库：HiGHS，CM4不适用）

| 规模 (n×m) | SISD | SIMD | HPC | CM4 | SciPy |
|------------|-----:|-----:|----:|----:|------:|
| 500×500 | 27.9 | — | 12.6 | — | **8.5** |
| 500×1000 | 530 | — | **204** | — | 224 |
| 1000×1000 | 167 | — | 44.1 | — | **20.3** |
| 1000×2000 | 4991 | — | 844 | — | **774** |
| 2000×2000 | 783 | — | 223 | — | **62.8** |
| 2000×4000 | 41999 | — | **3577** | — | 3673 |
| 3500×3500 | 2721 | — | 706 | — | **185** |

**L-BFGS 最优化**（单位 ms）

| 问题 | SISD | SIMD | HPC | CM4 | SciPy |
|------|-----:|-----:|----:|----:|------:|
| Rosenbrock 2D | **0.37** | 0.68 | 0.39 | — | 4.8 |
| Extended Rosenbrock, d=100 | **0.35** | — | 1.2 | — | 64.9 |
| Extended Rosenbrock, d=500 | **3.1** | — | 2.2 | — | 69.3 |

> 详细文档：[HPC 性能指南](docs/zh/HPC-Performance.md)

以上测试结果表明，在大规模矩阵乘法等运算上，本库的纯Java实现相对于其它Java数值计算库（如Common-Math4.jar）有约 **10** 倍的性能领先。而在大规模矩阵分解（SVD / LU）等方面，本库的HPC版本相对纯Java实现又加速达 **3–12** 倍。

## 扩展计算

为打通Java与专业数值计算社区的生态，我们构建了一个专门的与Julia语言（数学专用语言）进行桥接的中间件库：[Ju4Ja](https://github.com/lteb2002/ju4ja), [https://github.com/lteb2002/ju4ja](https://github.com/lteb2002/ju4ja)。如果您有复杂的数值计算需求，可以使用Julia语言实现，然后在Java中通过Ju4Ja库来调用Julia功能。

## 贡献指南

我们欢迎社区贡献！请遵循以下步骤：

1. Fork 本项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 开启 Pull Request

### 贡献细则

- 请确保代码符合项目的编码规范
- 添加适当的测试用例
- 更新相关文档
- 确保所有测试通过

## 许可证

本项目采用 Apache License 2.0 - 查看 [LICENSE](LICENSE.txt) 文件了解详情。

### Apache 2.0 许可证条款

Apache 2.0 是一个宽松的开源许可证，允许您自由使用、修改、分发和销售软件，同时提供专利授权保护。

## 联系方式

- 项目维护者: 电子科技大学大数据决策分析研究中心、西南财经大学大数据研究院、河南工业大学人工智能与大数据学院、成都无标度科技有限公司
- 项目地址: [https://github.com/ScaleFree-Tech/yishape-math](https://github.com/ScaleFree-Tech/yishape-math), [https://gitee.com/scalefree-tech/yishape-math](https://gitee.com/scalefree-tech/yishape-math)
- 问题反馈: [https://github.com/ScaleFree-Tech/yishape-math/issues](https://github.com/ScaleFree-Tech/yishape-math/issues)

### 获取帮助

如果您在使用过程中遇到问题，可以通过以下方式获取帮助：

- **GitHub Issues**: 报告bug或提出功能请求
- **文档**: 查看详细的API文档和示例
- **社区**: 参与讨论和分享经验

## 更新日志

### v0.5.0 (2026-06)

- 自动微分
- 多目标决策
- 距离度量学习
- Rust端HPC支持
- WGPU支持
- 由于依赖于Java FFM API与RUST端交互，JDK切换为25

### v0.3.8 (2026-05)

- **Bug Fixes**: 修复了矩阵分解、降维等方面的错误
- **绘图系统增加JavaFx和SVG两种新的实现**: 增加JavaFx和SVG两种新的绘图实现，增强了kde曲线、回归线、配对图、联合图等
- **分类器增加线性SVM和决策树，增强了XGBoost**: 增加了线性SVM和单棵决策树，XGBoost性能得到增强

### v0.3.7 (2025-12)

- **Bug Fixes**: 修复了LU分解、T检验、逻辑斯蒂回归等方面的错误
- **优化运算效率提升**: 改进了L-BFGS等算法中的缓存机制，优化效率得以提升
- **暂时移除GPU支持**: 由于GPU计算依赖的包过重，在复杂的优化算法中性能提升有限，暂时移除

### v0.3.0 (2025-10)

- **SIMD (Single Instruction, Multiple Data)支持**: 基于Java Vector API提供向量&矩阵乘法、通用函数、规约函数等方面的SIMD并行计算支持
- **Bug Fixes**: 修复已知问题和错误

### v0.2.2 (2025-09)

- **新增音频处理功能**: 音频特征提取、音高检测、音频增强、i-vector模型训练等
- 📡 信号处理模块：信号生成、滤波、频谱分析、小波分析
- ⏰ 时间序列分析：数据管理、预测方法、滤波分解、可视化

### v0.2.0 (2025-08，初始开源)

- ⚡ GPU加速计算：矩阵运算、向量运算、高级运算，支持自动回退
- 📊 DataFrame数据框：CSV读写、数据切片、NumPy风格切片语法
- 📊 数据可视化：基础图表、统计图表、特殊图表，ECharts集成
- 📈 统计学增强：14种概率分布、统计描述、假设检验
- 📊 统计学分布函数库：正态、t、卡方、F、均匀、指数分布
- 🔢 概率密度函数和累积分布函数
- 📋 统计描述功能：均值、方差、中位数、众数等
- ✨ 向量与矩阵、最优化与机器学习：核心向量矩阵运算、机器学习算法、优化算法、降维算法

---

**YiShape-Math** - 让Java应用中的数学计算更简单、更高效！
