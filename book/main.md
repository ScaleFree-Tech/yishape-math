# Data Analytics Meets YiShape-Math

# 数据分析遇见 YiShape-Math

## 开场：为什么我们写了这本书

写这本书的起因很简单：**我们受够了在 Java 项目里做数据分析时的那种「别扭感」。**

Python 用户说：「一行 `np.linalg.svd` 就搞定了。」

Java 用户说：「……我去找个 native 库吧。」

这一找，就引入了 JVM 之外的依赖、跨语言调试的坑、以及版本不匹配的烦恼。

**所以我们自己写了一个。**

YiShape-Math 是我们从零构建的纯 Java 数学库——没有 native 依赖，不需要 Python 桥接，直接在 JVM 上跑线性代数、统计推断、机器学习、信号处理。不是为了重复造轮子，而是因为现有的轮子要么太重（依赖一整套生态），要么太轻（只覆盖一半场景），要么 API 设计得让人想吐。

这本书，就是我们写给「想用 Java 做数据分析、但不想被数学和工程细节夹在中间」的人的一本指南。

---

## 🎯 本书特色

这是一本**面向 Java 工程师的数据分析教材**，和市面上其他数据分析书有三个本质区别：

### 1. 数学直观优先于数学形式

大多数教材的节奏是「定义 → 公式 → 代码 → 应用」，我们反过来：

**先问「这个算法在现实里长什么样」**，再给数学符号。

比如讲逻辑回归，先问：「为什么邮件系统能判断一封邮件是垃圾邮件而不是让你手动拉黑？」——这个「分类」的直觉建立之后，sigmoid 和交叉熵才是水到渠成的工具，而不是从天而降的神秘公式。

数学公式是工具，不是起点。理解*为什么需要它*，比*记住它长什么样*重要一百倍。

### 2. 每一行代码都对应一个数学直觉

我们在代码和公式之间建立了**双向映射**：

- 每个数学推导旁边，都有 `YiShape-Math` 代码验证
- 每个代码示例旁边，都标注它对应哪个数学概念
- 代码里的变量名和论文里的数学符号**一致**（不用 `w` 代表权重然后偷偷换成 `theta`）

学完这本书，你能**直接读得懂论文里的公式**，也能**把公式直接翻译成可运行代码**。

### 3. Java 工程实践融入学术内容

很多教材把代码写成「实验脚本」——变量随便命名，没有错误处理，不考虑边界情况。

我们不一样：

- 所有代码遵循**工厂模式 + 接口设计**（和你的真实项目一致）
- 错误场景有**⚠️ 警告提示**（「正负样本不平衡时准确率会骗人」这类实战经验）
- 学完即插即用——代码风格和你们团队的项目可以直接对接

### 快速对照：本书 vs 其他教材

| | 其他教材 | 本书 |
|--|---------|------|
| 开场 | 公式/定义 | 真实工业场景 |
| 数学→代码 | 单向推导 | 双向映射 |
| 代码风格 | 教学脚本 | 工程实践 |
| 概念关联 | 独立章节 | 跨章节联系 |
| 公式解释 | 符号定义 | 先直觉后形式 |
| 练习题 | 无答案 | 集中 Answers.md |
| 索引 | 无 | 附录术语表 |

---

## 读这本书能做什么

- **掌握线性代数的工程直觉**：矩阵不只是数学符号，是数据结构和线性算子——理解这个等价性，代码和论文就能一起看懂
- **建立统计思维**：看到数据报告先问「这是显著差异还是噪声」，而不是直接接受结论
- **独立完成一个机器学习项目**：从数据清洗到模型训练到结果可视化，全链路不走断头路
- **理解自动微分的数学与工程**：从计算图到反向传播到高阶导数，掌握深度学习的核心引擎
- **写一手好代码**：YiShape-Math 的 API 设计遵循工厂类 + 接口的模式，学完之后你自己写 Java 代码也会更干净

---


---

## 🔧 工厂模式约定：YiShape-Math 的 API 设计哲学

YiShape-Math 所有功能都通过**门面类**（Facade）统一入口。这种设计的好处是：

- **只需记住十个门面类名**：不用记几十种不同的静态方法
- **接口与实现分离**：你调用的是接口，具体实现由工厂负责切换
- **链式调用风格**：`var coef = ML.reg.linear().fit(X, y).getCoef()`

### 十大门面类速览

| 门面类      | 职责                            | 典型用法                                                                                       |
|-----------|-------------------------------|--------------------------------------------------------------------------------------------|
| `Linalg`  | 向量/矩阵/张量/稀疏/复数创建，分解，求解          | `Linalg.vector(arr)`、`Linalg.matrix(mx)`、`Linalg.eye(n)`                                    |
| `DataFrame` | CSV 读写，数据切片，矩阵转换             | `DataFrame.readCsv(path)`、`df.toMatrix()`、`df.describe()`     |
| `Stats`   | 统计分布、假设检验、参数估计、ANOVA             | `Stats.norm(0,1).cdf(1.96)`、`Stats.tester.testMeanEqualWithT(...)`、`Stats.estimator.*`     |
| `ML`      | 机器学习（按子领域分组：clf/reg/clu/dr/dml/preproc） | `ML.reg.linear()`、`ML.clf.logisticRegression(...)`、`ML.clu.kMeans(k)`、`ML.dr.pca(k)`       |
| `Opts`    | 优化算法（L-BFGS / LP / ILP / 在线优化 / 多目标） | `Opts.lbfgs()`、`Opts.simplexLinProgSolver()`、`Opts.onlineAdam()`                            |
| `AD`      | 自动微分：计算图、反向传播、高阶导数           | `AD.vector(data)`、`AD.backward(loss)`、`AD.graphStats(x)`                                |
| `Signals` | 信号生成、滤波、变换、频谱分析（子模块：gen/filt/xform/analyze/plot） | `Signals.xform.fft(...)`、`Signals.filt.movingAverage(...)`、`Signals.gen.sineWave(...)`     |
| `TSA`     | 时间序列预测、滤波、分解、协整分析         | `TSA.forecast.arima(...)`、`TSA.decompose.classical(..., ADDITIVE)`                                |
| `Plots`   | 数据可视化（2D/3D，支持 JavaFX/ECharts/SVG 三后端） | `Plots.line(x,y)`、`Plots.scatter(x,y)`、`Plots.heatmap(mat)`                                |
| `VI`      | 向量索引：HNSW、LSH、PQ、KD-Tree        | `VI.hnsw(dim)`、`VI.lsh(dim)`、`VI.kdTree(dim)`                                |

> ⚠️ **常见误区**：
> - `ML`、`Signals`、`Stats` 都使用**子包装器**（wrapper）模式。`ML.logisticRegression(...)` 是不存在的——必须写 `ML.clf.logisticRegression(...)`。
> - `Signals.fft(...)` 已经标记 `@Deprecated`，新代码应使用 `Signals.xform.fft(...)`。
> - 矩阵分解直接调用矩阵方法：`A.svd()`、`A.eigen()`、`A.qr()`、`A.lu()`、`A.cholesky()`，无需通过单独的分解工厂。

### 代码风格约定

**✅ 推荐：先工厂、再 fit、再取结果**
```java
var lr = ML.reg.linear();
lr.fit(X, y);                 // 训练
var coef  = lr.getCoef();     // 取回归系数
var pred  = lr.predict(XTest);
```

**✅ 推荐：使用 `var` 类型推断**
```java
var X  = Linalg.matrix(data);                    // 自动推断为 IMatrix<Double>
var yV = Linalg.vector(yArr);                    // 自动推断为 IVector<Double>
var lr = ML.reg.linear(0.0, 0.01);               // L2 正则化（α=0, λ=0.01）
```

**✅ 推荐：链式表达单步操作**
```java
double sim = Linalg.vector(a).cosineSimilarity(Linalg.vector(b));
var Z      = ML.dr.pca(2).fitTransform(X);
double p   = Stats.norm(0, 1).cdf(1.96);          // ≈ 0.975
```

**❌ 避免：把不存在的方法当作 API**
```java
// 这些写法在库中并不存在：
// ML.linearRegression(X, y).fit();        // 错：ML 顶层没有 linearRegression，要用 ML.reg.linear()
// ML.kNN(5);                              // 错：要用 ML.clf.kNN(5)
// new KMeansPlusPlus();                   // 错：要用 ML.clu.kMeans(k)
// new RerePCA();                          // 错：要用 ML.dr.pca(k)
// Stats.hTest(...);                        // 错：用 Stats.tester.testMeanEqualWithT(...)
// Signals.fft(signal);                     // 已弃用：用 Signals.xform.fft(...)
// new RereOnlineAdam(lr, b1, b2);          // 错：用 Opts.onlineAdam(lr, b1, b2)
```


## 这本书怎么组织的

```
第 1 章  线性代数     ← 表示语言，数据和模型的共同基础
第 2 章  DataFrame   ← 结构化数据处理，80% 分析师的真实工作
第 3 章  可视化       ← 让结论自己说话，图表是分析的终点也是起点
第 4 章  统计学       ← 不确定性量化，告诉你数据说的是真话还是假话
第 5 章  机器学习     ← 从数据中找规律，回归/分类/聚类/降维/预处理/度量学习
第 6 章  最优化       ← 机器学习的引擎，怎么让计算机找到最优解
第 7 章  自动微分   ← 让机器学会求导，反向传播的数学与工程
第 8 章  时序与信号   ← 和时间做朋友，预测/滤波/音频/音乐
```

**核心主线**：数据 → 清洗 → 表示 → 建模 → 优化 → 评估 → 可视化

每章开头都有一个真实场景：「学完这节能解决工作中的什么问题」，然后从直觉到数学到代码到应用——这条线和我们的实际工作流程一致。

---

## 为什么是 YiShape-Math，而不是 Python/Julia/NumPy

这不是一本「学会用 YiShape-Math」的书，而是一本「用 YiShape-Math 学懂数据分析」的书。工具会迭代，但数学原理和方法论不会。

选 YiShape-Math 的原因：
- **Java 生态**：国内金融、电商、企业软件的主流语言，不需要 Python 环境，不需要桥接，服务稳定
- **统一 API**：工厂类 + 接口，一致的设计语言，不用记十几种不同的调用方式
- **教学友好**：每个 API 都对应一个数学概念，学 API 的同时就是在学数学

但如果你已经有 Python 经验，这本书也能帮你把「NumPy 习惯」迁移到 Java 的 `IMatrix`/`IVector` 思维上——两种语言各有优势，我们不争论，只干活。

---

## 本书体例

每章每节尽量保持这个节奏：

1. **开场问题**：一个真实场景，让你知道为什么要学这个
2. **概念直觉**：这个东西在描述什么，不先给定义
3. **数学形式**：直觉之后，再看符号和公式
4. **代码验证**：YiShape-Math 代码跑一遍，用数字验证数学直觉
5. **产业应用**：这个东西在真实工作中怎么用
6. **API 速查**：本节涉及的类和方法，方便随时查阅

这五步不是每节都严格按顺序来——有时候先给算法再补直觉（工程导向），有时候先从应用出发再抽象定义（逆向动机）。但无论哪种顺序，每节你都应该能回答：**假设是什么？结论依赖哪些条件？代码引入什么近似？**

---

## 三种读法

**路径一：按顺序系统学**（适合学生）
第 1 → 4 → 5 → 6 → 7 章顺序推进，第 3 章穿插在统计和机器学习之后作为输出训练，第 8 章可在掌握回归与优化后独立切入。

**路径二：应用优先**（适合转行者）
从第 5 章机器学习或第 8 章时序进入，遇到不懂的矩阵记号或统计术语时，再回到第 1 章和第 4 章补——不用按顺序，适合有一定经验的人查漏补缺。

**路径三：工程迁移**（适合有 Python/NumPy 经验的工程师）
快速对照第 1 章和 `docs/zh/Matrix-Operations.md`，把「NumPy 习惯」迁移到 Java 接口上，然后直奔第 6 章性能相关小节和第 7 章自动微分。

---

## 和文档的关系

本书和 `docs/` 文档，分工不同：

| 读什么 | 回答什么问题 |
|--------|-------------|
| **本书** | 为什么用这个方法？假设是什么？和相邻概念怎么联系？ |
| **`docs/`** | 这个类怎么调用？参数是什么？边界情况怎么处理？ |
| **`docs/examples/`** | 跑起来什么样？改个参数会怎么变化？ |

三样同时开着读，效率最高。只读本书不查文档，容易在类名和包路径上绕路；只读文档不读本书，对模型假设和诊断方法就留有盲区。

---

## 我们的期望

数据分析的核心价值不是「跑出结果」，而是**支持更好的决策**。

一个分析师，如果只会调 API，那是一个可以被 AI 替代的岗位。
如果能问出好问题、理解模型假设、知道结论什么时候不可靠——这样的人，永远有市场。

我们希望读完这本书之后，你不只是多了一个工具，而是多了一层看世界的视角。

技术细节终将沉淀为背景，而**问题意识、批判思维和沟通能力**，会伴随你的职业生涯更久。

---

*祝学习顺利，用得开心。*


---

## 🎯 速查卡：一页纸掌握全教材

### 核心 API 速查

> 这些 API 均已与 `src/main/java/com/yishape/lab/math/` 下的实际源码核对过，复制即可编译。

| 场景         | YiShape-Math 调用                                                     | 说明 / 真实出处                                  |
|------------|---------------------------------------------------------------------|--------------------------------------------|
| **Linalg - 线性代数** | | |
| 创建向量       | `Linalg.vector(double[])`                                           | `Linalg.java` 工厂方法                         |
| 创建矩阵       | `Linalg.matrix(double[][])`                                         | `Linalg.java` 工厂方法                         |
| 单位/零/对角矩阵  | `Linalg.eye(n)`、`Linalg.zeros(r,c)`、`Linalg.diag(...)`              | `Linalg.java`                              |
| 矩阵乘法       | `A.mm(B)`                                                           | `IMatrix#mm`                               |
| 线性方程组      | `Linalg.solve(A, b)`、`A.solve(b)`                                   | `Linalg.java`、`IMatrix`                    |
| 最小二乘       | `Linalg.lstsq(A, b)`、`A.lstsq(b)`                                   | `Linalg.java`、`IMatrix`                    |
| SVD 分解     | `A.svd()`                                                           | `IMatrix#svd`                              |
| 特征分解       | `A.eigen()`                                                         | `IMatrix#eigen`                            |
| QR / LU / Cholesky | `A.qr()`、`A.lu()`、`A.cholesky()`                              | `IMatrix`                                  |
| **ML - 机器学习** | | |
| 线性回归       | `ML.reg.linear()` → `.fit(X,y)` → `.getCoef()`                      | `ML.reg`（RegWrapper）                       |
| 岭回归 / Lasso | `ML.reg.linear(0.0, 0.01)`（α=0 L2）/ `ML.reg.linear(1.0, 0.01)`（α=1 L1） | `RegWrapper#linear(double alpha,double lambda)` |
| 逻辑回归       | `ML.clf.logisticRegression(l1, l2)`                                 | `ML.clf`（ClfWrapper）                       |
| KNN        | `ML.clf.kNN(k)`                                                    | `ML.clf`                                   |
| 决策树        | `ML.clf.decisionTree()`                                             | `ML.clf`                                   |
| 线性 SVM     | `ML.clf.linearSvm(C)`                                               | `ML.clf`                                   |
| 随机森林       | `ML.clf.randomForest()` → `.fit(X, y)`                              | `ML.clf`                                   |
| XGBoost    | `ML.clf.xGboost()` → `.fit(X, y)`                                   | `ML.clf`（注意大小写：`xGboost`）                  |
| 集成分类器      | `ML.clf.ensembleClassifier(strategy, seed)`                         | `ML.clf`（EnsembleStrategy: BAGGING/BOOSTING/STACKING） |
| K-Means    | `ML.clu.kMeans(k).fit(X).getResult()`                               | `ML.clu`（CluWrapper）                       |
| GMM        | `ML.clu.gmm(k).fit(X)`                                              | `ML.clu`                                   |
| PCA 降维     | `ML.dr.pca(k).fitTransform(X)`                                      | `ML.dr`（DrWrapper）                         |
| t-SNE / UMAP | `ML.dr.tsne(k)` / `ML.dr.umap(k)`                                 | `ML.dr`                                    |
| 核 PCA      | `ML.dr.kernelPca(k)`                                                | `ML.dr`（支持 RBF/多项式等核函数）                 |
| NMF        | `ML.dr.nmf(k)`                                                     | `ML.dr`（非负矩阵分解）                           |
| 因子分析      | `ML.dr.fa(k)`                                                      | `ML.dr`（Factor Analysis）                 |
| 预处理（标准化）   | `ML.preproc.standardScaler()`                                       | `ML.preproc`（PreprocWrapper）              |
| 预处理（归一化）   | `ML.preproc.minMaxScaler()`                                         | `ML.preproc`                               |
| **Opts - 优化** | | |
| LP 求解      | `Opts.linProgSolver()` 或 `Opts.simplexLinProgSolver()`              | `Opts.java`                                |
| ILP 求解     | `Opts.intLinProgSolver()`                                           | 默认 HIGHS                                   |
| L-BFGS     | `Opts.lbfgs()`                                                      | 无约束二阶（拟牛顿）                                 |
| OWL-QN      | `Opts.owlqn()`                                                      | L1 正则化 L-BFGS                              |
| 共轭梯度      | `Opts.conjugateGradient()`                                          | 无约束一阶                                     |
| DFP        | `Opts.dfp()`                                                       | 拟牛顿法（较老）                                  |
| 最速下降      | `Opts.steepestDescent()`                                            | 最基础的梯度下降                                  |
| Adam       | `Opts.onlineAdam(lr, beta1, beta2)`                                 | 在线优化（自适应学习率）                              |
| AdamW      | `Opts.onlineAdamW(lr, beta1, beta2, weightDecay)`                   | 权重衰减版 Adam                                 |
| SGD        | `Opts.onlineSGD(lr)`                                               | 随机梯度下降                                     |
| RMSprop    | `Opts.onlineRMSprop(lr, alpha)`                                    | 自适应学习率                                     |
| 多目标 LP     | `Opts.mclp.weightedSumMclp(...)`                                   | 加权求和法                                      |
| 多目标 QP     | `Opts.mcqp.paretoQp(...)`                                          | Pareto 最优                                    |
| **Stats - 统计** | | |
| 假设检验（单样本均值） | `Stats.tester.testMeanEqualWithT(sample, mu0, alpha)`              | `Stats.tester` (`HypothesisTesting`)       |
| 方差检验       | `Stats.tester.testVarEqualWithChi2(h0, sample, confidence)`         | `Stats.tester`                              |
| 置信区间       | `Stats.estimator.estimateMeanIntevalWithT(sample, confidence)`      | `Stats.estimator` (`ParameterEstimation`)  |
| 正态 CDF/PDF | `Stats.norm(mu, sigma).cdf(x)` / `.pdf(x)`                          | `Stats#norm(double,double)`                |
| 相关系数      | `Stats.corr(vec1, vec2)`                                            | `Stats`（Pearson）                           |
| 协方差       | `Stats.cov(vec1, vec2)`                                             | `Stats`                                    |
| 单因素 ANOVA | `Stats.anova.performOneWayANOVA(group1, group2, ...)`               | `Stats.anova`（ANOVA）                      |
| 双因素 ANOVA | `Stats.anova.performTwoWayANOVA(data3d)`                            | `Stats.anova`                              |
| 正态性检验      | `Stats.anova.testNormality(sample)`                                 | `Stats.anova`（Shapiro-Wilk）              |
| Tukey HSD  | `Stats.anova.performTukeyHSD(group1, group2, ...)`                  | `Stats.anova`（事后比较）                       |
| **AD - 自动微分** | | |
| 创建变量      | `AD.vector(data)`                                                  | `AD`（叶子节点）                               |
| 创建矩阵      | `AD.matrix(data)`                                                 | `AD`（叶子矩阵）                               |
| 反向传播      | `loss.backward()`                                                 | `IDiffVector`（计算梯度）                        |
| 获取梯度      | `x.getGradient()`                                                | `IDiffVector`（获取累积梯度）                      |
| 符号梯度      | `AD.grad(y, x)`                                                  | `AD`（高阶微分用）                               |
| 高阶导数      | `MixedMode.hvp(fn, x, v)`                                         | `MixedMode`（Hessian-向量积）                    |
| 完整 Hessian | `MixedMode.hessian(fn, x)`                                        | `MixedMode`（n<100）                          |
| JVP        | `MixedMode.jvp(fn, x, v)`                                         | `MixedMode`（Jacobian-向量积）                    |
| Jacobian    | `AD.jacobian(fn, x)`                                              | `AD`（完整 Jacobian）                           |
| 算子融合      | `AD.fuse(x).add(1).sigmoid().compute()`                              | `AD`（Builder 模式）                             |
| 自动融合      | `AD.elementwise(x, fn)`                                            | `AD`（回退安全）                                 |
| 图优化       | `AD.optimize(x)`                                                  | `AD`（常量折叠）                                 |
| 图统计       | `AD.graphStats(x)`                                                 | `AD`（节点数、深度等）                             |
| 梯度检查点      | `AD.checkpoint(fn, x)`                                             | `AD`（节省显存）                                 |
| Neural ODE | `AD.odeint(dynamics, z0, t0, t1, dt)`                                | `AD`（RK4 + 伴随法）                             |
| vmap       | `AD.vmap(fn, xs)`                                                 | `AD`（批处理自动微分）                            |
| 梯度检查      | `AD.checkGradient(lossFn, x, tolerance)`                            | `AD`（数值校验）                               |
| 自定义算子      | `AD.op(new MyCustomOp(), inputs)`                                   | `AD`（推荐方式）                                 |
| GPU 执行      | `AD.tryGpuExecute(root)`                                           | `AD`（自动回退 CPU）                              |
| HPC 执行      | `AD.tryHpcExecute(root)`                                           | `AD`（Rust 原生加速）                             |
| **Signals - 信号处理** | | |
| FFT        | `Signals.xform.fft(complexArray)`                                  | `Signals.xform` (`XformWrapper`)           |
| IFFT       | `Signals.xform.ifft(complexArray)`                                 | `Signals.xform`                            |
| 幅度谱       | `Signals.xform.magnitudeSpectrum(complexArray)`                     | `Signals.xform`                            |
| Hilbert 变换 | `Signals.xform.hilbertTransform(signal)`                           | `Signals.xform`                            |
| 小波变换      | `Signals.xform.discreteWaveletTransform(signal, type, levels)`      | `Signals.xform`（支持 Haar/Db/Sym 等）         |
| 移动平均      | `Signals.filt.movingAverage(signal, windowSize)`                    | `Signals.filt` (`FiltWrapper`)             |
| 中值滤波      | `Signals.filt.medianFilter(signal, windowSize)`                     | `Signals.filt`                            |
| 巴特沃斯低通     | `Signals.filt.butterworthLowPass(signal, cutoff, sampleRate, order)` | `Signals.filt`                            |
| 卡尔曼滤波      | `Signals.filt.kalmanFilter(signal, q, r)`                           | `Signals.filt`                            |
| 维纳滤波      | `Signals.filt.wienerFilter(signal, sigPower, noisePower, len)`      | `Signals.filt`                            |
| 信号生成      | `Signals.gen.sineWave(len, freq, sampleRate, amp, phase)`           | `Signals.gen` (`GenWrapper`)               |
| 线性调频信号     | `Signals.gen.chirpSignal(len, startFreq, endFreq, sampleRate)`      | `Signals.gen`                             |
| 功率谱密度      | `Signals.analyze.powerSpectralDensity(signal, winSize, overlap, sr)` | `Signals.analyze` (`AnalyzeWrapper`)       |
| STFT      | `Signals.analyze.shortTimeFourierTransform(signal, winSize, hop, sr)` | `Signals.analyze`                          |
| 自相关       | `Signals.analyze.autocorrelation(signal)`                           | `Signals.analyze`                          |
| 互相关       | `Signals.analyze.crossCorrelation(sig1, sig2)`                      | `Signals.analyze`                          |
| SNR/PSNR  | `Signals.analyze.signalToNoiseRatio(sig, noise)`                    | `Signals.analyze`                          |
| **TSA - 时间序列** | | |
| 时序分析      | `TSA.analyzer.quickAnalyze()`                                       | `TSA`（TimeSeriesAnalyzer）                |
| ARIMA 拟合   | `TSA.forecast.arima(data, p, d, q)`                                 | `TSA.forecast`（ForecastWrapper）            |
| 指数平滑      | `TSA.forecast.exponentialSmoothing(data, method)`                   | `TSA.forecast`                            |
| 时序分解      | `TSA.decompose.additive(data, period)`                              | `TSA.decompose`（DecomposeWrapper）          |
| 时序滤波      | `TSA.filter.movingAverage(data, window)`                            | `TSA.filter`（FilterWrapper）               |
| 协整分析      | `TSA.cointegrate.engleGranger(y1, y2)`                             | `TSA.cointegrate`（CointegrateWrapper）      |
| **Plots - 可视化** | | |
| 折线图       | `Plots.line(x, y)`                                                 | `Plots`                                    |
| 散点图       | `Plots.scatter(x, y)`                                              | `Plots`                                    |
| 柱状图       | `Plots.bar(values, labels)`                                        | `Plots`                                    |
| 饼图        | `Plots.pie(values, labels)`                                        | `Plots`                                    |
| 直方图       | `Plots.hist(vec, fittingLine)`                                     | `Plots`                                    |
| 热力图       | `Plots.heatmap(matrix)`                                            | `Plots`                                    |
| 箱线图       | `Plots.boxplot(data)`                                              | `Plots`                                    |
| 小提琴图      | `Plots.violinplot(data)`                                           | `Plots`                                    |
| QQ 图       | `Plots.qqplot(data)`                                               | `Plots`                                    |
| 回归图       | `Plots.regplot(x, y)`                                              | `Plots`                                    |
| 核密度图      | `Plots.kdeplot(data)`                                              | `Plots`                                    |
| 雷达图       | `Plots.radar(values, labels)`                                      | `Plots`                                    |
| 蜡烛图       | `Plots.candlestick(ohlcData, dates)`                               | `Plots`（金融数据）                              |
| 桑基图       | `Plots.sankey(nodes, links)`                                       | `Plots`                                    |
| 旭日图       | `Plots.sunburst(data)`                                             | `Plots`                                    |
| **DataFrame** | | |
| 读取 CSV    | `DataFrame.readCsv(path)`                                          | `DataFrame`                                |
| 写入 CSV    | `DataFrame.toCsv(path)`                                            | `DataFrame`                                |
| 数据切片      | `df.slice("0:100", "0:5")`                                         | `DataFrame`（NumPy 风格）                      |
| 选择数值列      | `df.selectNumeric()`                                               | `DataFrame`                                |
| 缺失值处理      | `df.dropNa()` / `df.fillNaWithMean()`                               | `DataFrame`                                |
| 统计描述      | `df.describe()`                                                    | `DataFrame`                                |
| 转矩阵       | `df.toMatrix()`                                                    | `DataFrame`                                |
| 训练测试分割     | `df.trainTestSplit(0.8)`                                           | `DataFrame`                                |
| **VI - 向量索引** | | |
| HNSW 索引   | `VI.hnsw(dim)`                                                    | `VI`（Hierarchical Navigable Small World）  |
| LSH 索引    | `VI.lsh(dim)`                                                     | `VI`（Locality-Sensitive Hashing）        |
| KD-Tree    | `VI.kdTree(dim)`                                                  | `VI`（低维精确搜索）                              |
| PQ 索引     | `VI.productQuantization(dim, m, k)`                                | `VI`（Product Quantization，高维近似搜索）       |

> 📌 **音频 / 音乐**：YiShape-Math 当前版本未提供独立的 `Audio`、`Music` 模块；如需 MFCC 等谱特征请基于 `Signals.xform.fft` 与 STFT 自行组装（见 7.2 节示例）。

---

### 公式速查

**向量/矩阵**
- 内积：$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$
- 矩阵范数：$\|\mathbf{A}\|_F = \sqrt{\sum_{i,j}a_{ij}^2}$
- 条件数：$\kappa = \sigma_{\max}/\sigma_{\min}$（病态判定）

**统计**
- 样本均值：$\bar{X} = \frac{1}{n}\sum X_i$
- 样本方差：$s^2 = \frac{1}{n-1}\sum(X_i - \bar{X})^2$
- 中心极限定理：$\bar{X} \approx \mathcal{N}(\mu, \sigma^2/n)$
- p 值：假设 $H_0$ 为真时观察到当前或更极端结果的概率

**回归**
- 线性回归闭式解：$\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$
- 岭回归：$\hat{\boldsymbol{\beta}}_{\text{ridge}} = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$
- 逻辑回归梯度：$\nabla_{\mathbf{w}}\mathcal{L} = \sum_i (\hat{p}_i - y_i)\mathbf{x}_i$

**优化**
- 梯度下降：$\mathbf{x}_{k+1} = \mathbf{x}_k - \alpha_k \nabla f(\mathbf{x}_k)$
- L-BFGS：拟牛顿法，用历史梯度近似 Hessian 逆
- KKT 条件：$\nabla f(\mathbf{x}^*) = \sum \lambda_j \nabla g_j(\mathbf{x}^*) + \sum \mu_i \nabla h_i(\mathbf{x}^*)$

**信号处理**
- 离散傅里叶变换：$X[k] = \sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N}$
- 卷积：$y[n] = (x*h)[n] = \sum_k x[k]\,h[n-k]$
- FFT 卷积：$O(N\log N)$ vs 直接卷积 $O(N^2)$

---

### 算法选择决策树

```
起点：数据是什么类型？
├─ 有标签（监督学习）
│  ├─ 目标：预测数值 → 回归
│  │  ├─ 线性关系 → 线性回归 / 岭回归
│  │  └─ 非线性关系 → 随机森林 / XGBoost / GBDT
│  └─ 目标：预测类别 → 分类
│     ├─ 线性可分 → 逻辑回归 / SVM（线性核）
│     ├─ 特征少(<1000)、样本少 → KNN
│     └─ 表格数据、效果优先 → XGBoost / 随机森林
│
├─ 无标签（无监督学习）
│  ├─ 目标：分群 → 聚类
│  │  ├─ 球形簇，大数据 → K-Means
│  │  ├─ 任意形状、含噪声 → DBSCAN
│  │  └─ 概率输出、椭圆簇 → GMM
│  └─ 目标：压缩维度 → 降维
│     ├─ 线性、降维可解释 → PCA
│     └─ 非线性、可视化 → t-SNE
│
└─ 有时间维度 → 时序
   ├─ 单变量、线性 → ARIMA
   ├─ 多变量、线性 → VAR
   └─ 非线性/深度学习 → LSTM / Transformer
```

---

### 学习路径推荐

```
初学者（先读这四章）：
  Ch2(DataFrame) → Ch3(可视化) → Ch4.3(假设检验) → Ch5.1(回归)

想打 Kaggle 比赛：
  Ch5.1(回归) → Ch5.2(分类) → Ch5.5(XGBoost) → Ch5.4(降维)

想搞信号处理/音频：
  Ch1(线性代数) → Ch8.2(信号处理 / FFT / 滤波) → Ch8.3-8.4(频谱 / 时频特征工程)

想搞优化/运筹：
  Ch1(线代) → Ch6.1(无约束) → Ch6.2(LP) → Ch6.3(ILP) → Ch6.4(非凸)

想搞深度学习/自动微分：
  Ch1(线代) → Ch7(自动微分) → Ch6.1(优化) → Ch5(机器学习)
```

> **一页纸承诺**：这张速查卡涵盖了书中所有核心 API 和公式。读完全书后，这张卡就是你的随身参考——遇到新问题，先在这里找思路，再去对应章节深入。


---

## 附录 A：术语索引 / Terminology Index

> **用途**：快速查找本书出现的重要术语，中英文对照，方便复习和查阅。


**线性代数 / Linear Algebra**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 向量 | vector | — |
| 矩阵 | matrix | — |
| 特征值 | eigenvalue | — |
| 特征向量 | eigenvector | — |
| 奇异值 | singular value | — |
| 矩阵分解 | matrix decomposition | — |
| SVD | Singular Value Decomposition | — |
| LU分解 | LU Decomposition | — |
| QR分解 | QR Decomposition | — |
| Cholesky分解 | Cholesky Decomposition | — |
| 正交 | orthogonal | — |
| 行列式 | determinant | — |
| 矩阵的秩 | rank of a matrix | — |
| 范数 | norm | — |
| 内积 | inner product | — |
| 逆矩阵 | inverse matrix | — |
| 迹 | trace | — |

**统计学 / Statistics**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 均值 | mean | — |
| 方差 | variance | — |
| 标准差 | standard deviation | — |
| 协方差 | covariance | — |
| 相关系数 | correlation coefficient | — |
| 置信区间 | confidence interval | — |
| 假设检验 | hypothesis testing | — |
| p值 | p-value | — |
| t分布 | t-distribution | — |
| 正态分布 | normal distribution | — |
| 卡方分布 | chi-squared distribution | — |
| F分布 | F-distribution | — |
| 最大似然估计 | MLE, Maximum Likelihood Estimation | Ch5 |
| 矩估计 | method of moments | — |
| 中心极限定理 | CLT, Central Limit Theorem | Ch4 |
| 大数定律 | LLN, Law of Large Numbers | Ch4 |
| 贝叶斯定理 | Bayes' theorem | — |
| 先验分布 | prior distribution | Ch4 |
| 后验分布 | posterior distribution | Ch4 |
| I类错误 | Type I Error | — |
| II类错误 | Type II Error | — |
| 功效 | statistical power | — |

**机器学习 / Machine Learning**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 线性回归 | linear regression | — |
| 逻辑回归 | logistic regression | — |
| 对数几率 | log-odds | Ch5 |
| softmax | softmax | — |
| 梯度下降 | gradient descent | — |
| 随机梯度下降 | SGD, Stochastic Gradient Descent | Ch6 |
| Adam | Adam optimizer | — |
| 反向传播 | backpropagation | — |
| 过拟合 | overfitting | — |
| 欠拟合 | underfitting | — |
| 偏差-方差分解 | bias-variance decomposition | — |
| 正则化 | regularization | Ch5 |
| 岭回归 | ridge regression | — |
| Lasso | Lasso regression | — |
| 交叉验证 | cross-validation | — |
| K折交叉验证 | K-fold cross-validation | — |
| 混淆矩阵 | confusion matrix | — |
| 准确率 | accuracy | — |
| 精确率 | precision | Ch5 |
| 召回率 | recall | — |
| F1分数 | F1 score | — |
| AUC-ROC | AUC-ROC | — |
| 决策树 | decision tree | — |
| 随机森林 | random forest | — |
| XGBoost | eXtreme Gradient Boosting | — |
| AdaBoost | Adaptive Boosting | — |
| Bagging | Bagging | — |
| Stacking | stacking | — |
| K-Means | K-Means clustering | — |
| GMM | Gaussian Mixture Model | — |
| 轮廓系数 | silhouette coefficient | — |
| PCA | Principal Component Analysis | — |
| t-SNE | t-Distributed Stochastic Neighbor Embedding | — |
| Dropout | Dropout | — |
| 感知机 | perceptron | — |
| 支持向量机 | SVM, Support Vector Machine | — |

**优化 / Optimization**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 最优化 | optimization | — |
| 凸优化 | convex optimization | — |
| 线性规划 | LP, Linear Programming | — |
| 整数规划 | IP, Integer Programming | — |
| 单纯形法 | simplex method | Ch6 |
| L-BFGS | L-BFGS | — |
| 拟牛顿法 | quasi-Newton method | Ch6 |
| 梯度下降法 | gradient descent | — |
| 拉格朗日乘子 | Lagrange multiplier | — |
| 对偶 | duality | — |
| 影子价格 | shadow price | — |
| KKT条件 | KKT conditions | — |
| 约束优化 | constrained optimization | — |
| 无约束优化 | unconstrained optimization | — |

**时间序列 / Time Series**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 平稳性 | stationarity | — |
| ARIMA | AutoRegressive Integrated Moving Average | — |
| 自相关 | autocorrelation | — |
| 差分 | differencing | — |
| ACF | AutoCorrelation Function | — |
| PACF | Partial AutoCorrelation Function | — |
| ADF检验 | ADF test, Augmented Dickey-Fuller test | — |
| AIC | Akaike Information Criterion | — |
| BIC | Bayesian Information Criterion | — |
| 季节性 | seasonality | — |
| 趋势 | trend | — |
| 白噪声 | white noise | — |
| 移动平均 | moving average | — |
| 自回归 | autoregression | — |

**信号处理 / Signal Processing**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 傅里叶变换 | Fourier Transform | Ch7 |
| FFT | Fast Fourier Transform | — |
| 卷积 | convolution | — |
| 滤波器 | filter | — |
| 频谱 | spectrum | — |
| 采样 | sampling | — |
| 奈奎斯特频率 | Nyquist frequency | — |
| 短时傅里叶变换 | STFT, Short-Time Fourier Transform | Ch7 |
| 小波变换 | wavelet transform | — |
| MFCC | Mel-Frequency Cepstral Coefficients | — |

**自动微分 / Automatic Differentiation**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 自动微分 | AD, Automatic Differentiation | Ch7 |
| 计算图 | computational graph | Ch7 |
| 反向传播 | backpropagation | Ch7 |
| 前向模式 | forward mode | Ch7 |
| 正向模式 | JVP, Jacobian-Vector Product | Ch7 |
| Hessian-向量积 | HVP, Hessian-Vector Product | Ch7 |
| 算子融合 | operator fusion | Ch7 |
| 梯度检查点 | gradient checkpointing | Ch7 |
| Neural ODE | Neural ODE | Ch7 |
| vmap | vmap, vectorized map | Ch7 |
| 伴随法 | adjoint method | Ch7 |

**向量索引 / Vector Index**

| 中文术语 | 英文 / English | 首次出现 |
|----------|---------------|----------|
| 向量索引 | vector index | 附录 |
| HNSW | Hierarchical Navigable Small World | 附录 |
| LSH | Locality-Sensitive Hashing | 附录 |
| KD-Tree | K-Dimensional Tree | 附录 |
| PQ | Product Quantization | 附录 |
| 近似最近邻 | ANN, Approximate Nearest Neighbor | 附录 |

---
[→ 第一章：线性代数 / Linear Algebra](Chapter1_LinearAlgebra/introduction.md)
