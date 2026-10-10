# 机器学习算法

[English](../en/Machine-Learning.md) | **简体中文**

通过 `com.yishape.lab.math.ml` 包中的 `ML` 门面提供分类、回归、聚类与降维能力。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [选型指南](#选型指南)
- [算法列表](#算法列表)
  - [监督学习](#监督学习)
  - [无监督学习](#无监督学习)
  - [降维](#降维)
- [线性回归](#线性回归)
- [逻辑回归](#逻辑回归)
- [随机森林](#随机森林)
- [XGBoost 分类器](#xgboost-分类器)
- [集成分类器](#集成分类器)
- [聚类算法](#聚类算法)
- [降维算法](#降维算法)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

`com.yishape.lab.math.ml` 包提供完整的机器学习工具集：监督学习（回归与分类）、
无监督学习（聚类）以及降维。所有入口都通过 `ML` 门面暴露
（`ML.clf`、`ML.reg`、`ML.clu`、`ML.dr`、`ML.dml`、`ML.preproc`），
输入 `ML.` 后由 IDE 自动补全引导。

工厂方法返回接口类型（`IClassifier`、`IRegression`、`IClustering`、
`ITransform<Double>`）。具体 `Rere*` 实现类提供额外配置项，需要时再做类型转换。

## 快速上手

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;

public class MachineLearningQuickStart {
    public static void main(String[] args) throws Exception {
        // 分类：鸢尾花数据集
        var df = DataFrame.readCsv("datasets/iris.csv");
        // 特征 = 除最后一列外的全部列（4 个数值特征）
        var features = df.sliceColumn(0, -1).toMatrix();
        // 标签 = 最后一列
        var labels = df.getColumn(df.cols() - 1).toStringArray();

        // 逻辑回归（L1=0, L2=0 表示不加正则化）
        IClassifier clf = ML.clf.logisticRegression(0.0, 0.0);
        clf.fit(features, labels);

        var metrics = ML.clf.classificationMetrics(clf, features, labels);
        System.out.println("训练准确率: " + metrics.getAccuracy());   // 约为 0.987
        System.out.println("宏 F1: " + metrics.getMacroF1());          // 约为 0.987

        // 3 折交叉验证
        var cv = ML.clf.kFoldCrossValidation(clf, features, labels, 3);
        System.out.println("CV 平均准确率: " + cv.getMeanAccuracy());  // 约为 0.973
        double[] ci = cv.getAccuracy95Percentile();
        System.out.println("CV 95% 置信区间: [" + ci[0] + ", " + ci[1] + "]");  // 约为 [0.942, 0.999]

        // 回归：波士顿房价数据集
        var df2 = DataFrame.readCsv("datasets/boston_housing.csv");
        var Xreg = df2.sliceColumn(0, -1).toMatrix();
        var yreg = df2.getColumn(df2.cols() - 1).toVec();   // 最后一列是房价

        var lr = ML.reg.linear(0.0, 0.0);   // 无正则化
        lr.fit(Xreg, yreg);
        var regResult = lr.getResult();
        System.out.println("R²: " + regResult.getR2Score());              // 约为 0.716

        // 聚类：鸢尾花特征（无标签）
        var kmeans = ML.clu.kMeans(3);
        kmeans.fit(features);
        int cluster = kmeans.predict(features.getRow(0));
        System.out.println("第 1 条数据所属簇: " + cluster);           // 0
    }
}
```

## 选型指南

按下列决策树自上而下判断：

```
你的问题属于什么类型？
│
├─ 有标签 → 监督学习
│   │
│   ├─ 标签是连续值（房价、评分、温度…）→ 回归
│   │   └─ RereLinearRegression（Ridge / Lasso / ElasticNet）
│   │
│   └─ 标签是类别（垃圾邮件、信用等级、图片分类…）→ 分类
│       │
│       ├─ 二分类（是/否、垃圾/正常）→ 逻辑回归 / SVM / XGBoost
│       │   └─ 推荐先用 ML.clf.logisticRegression(0.0, 0.0)
│       │
│       └─ 多分类（Iris-setosa / versicolor / virginica）→ 逻辑回归 / RandomForest / XGBoost
│           └─ 推荐 ML.clf.logisticRegression(l1, l2) 或 ML.clf.randomForest()
│
├─ 无标签 → 无监督学习
│   │
│   ├─ 想把数据分组（客户分群、图像分割…）→ 聚类
│   │   └─ K-Means++（KMeansPlusPlus）或 GMM（GMMClustering）
│   │
│   └─ 想降低特征维度（可视化、去噪…）→ 降维
│       └─ PCA（RerePCA）或 t-SNE（RereTSNE）
│
└─ 想找异常点 → 异常检测（可结合 GMM 密度估计）
```

**快速选择表**

| 你的数据 | 推荐算法 | 工厂方法 |
|---------|---------|---------|
| 连续值预测 | 线性回归 | `ML.reg.linear(l1, l2)` |
| 二分类（线性边界） | 逻辑回归 | `ML.clf.logisticRegression(l1, l2)` |
| 多分类 / 复杂边界 | 随机森林 | `ML.clf.randomForest()` |
| 无标签分组 | K-Means++ | `ML.clu.kMeans(k)` |
| 概率软聚类 | GMM | `ML.clu.gmm(k)` |
| 降维 / 去噪 | PCA | `ML.dr.pca(nComponents)` |

## 算法列表

### 监督学习

#### 1. 线性回归
- **类名**：`RereLinearRegression`
- **包路径**：`com.yishape.lab.math.ml.reg`
- **功能**：连续值预测，支持 L1 / L2 / ElasticNet 正则化（设置会被保存；当前 `fit()` 不应用它们）
- **应用**：回归预测，特征重要性分析

#### 2. 逻辑回归
- **类名**：`RereLogisticRegression`
- **包路径**：`com.yishape.lab.math.ml.clf.lr`
- **功能**：二分类与多分类，支持概率输出
- **应用**：分类问题，概率预测

#### 3. 随机森林
- **类名**：`RereRandomForest`
- **包路径**：`com.yishape.lab.math.ml.clf.tree`
- **功能**：Bootstrap 装袋 + 随机特征子集的决策树集成
- **应用**：分类，特征重要性，袋外评估

#### 4. XGBoost 分类器
- **类名**：`RereXGboost`
- **包路径**：`com.yishape.lab.math.ml.clf.tree`
- **功能**：梯度提升决策树，支持二分类与多分类
- **应用**：高精度分类，特征重要性，模型解释

#### 5. 集成分类器
- **类名**：`EnsembleClassifier`
- **包路径**：`com.yishape.lab.math.ml.clf.ensemble`
- **功能**：通过投票或加权投票组合多个分类器
- **应用**：提升精度，模型融合，降低过拟合风险

### 无监督学习

#### 1. K-Means++ 聚类
- **类名**：`KMeansPlusPlus`
- **包路径**：`com.yishape.lab.math.ml.clu`
- **功能**：基于距离的聚类，k-means++ 初始化
- **应用**：数据分组，模式识别

#### 2. 高斯混合模型
- **核心类**：`GaussianMixtureModel`（`com.yishape.lab.math.stats.model`）
- **聚类接口**：`GMMClustering`（`com.yishape.lab.math.ml.clu`，封装核心类）
- **功能**：基于 EM 的概率软聚类
- **应用**：复杂分布建模，软划分

### 降维

#### 1. 主成分分析
- **类名**：`RerePCA`
- **包路径**：`com.yishape.lab.math.ml.dr`
- **功能**：向主方差方向的线性投影
- **应用**：特征降维，数据可视化

#### 2. 奇异值分解
- **类名**：`RereSVD`
- **包路径**：`com.yishape.lab.math.ml.dr`
- **功能**：低秩矩阵分解
- **应用**：推荐系统，数据压缩

#### 3. t-SNE
- **类名**：`RereTSNE`
- **包路径**：`com.yishape.lab.math.ml.dr`
- **功能**：保持局部结构的非线性嵌入
- **应用**：高维数据可视化，流形学习

#### 4. UMAP
- **类名**：`RereUMAP`
- **包路径**：`com.yishape.lab.math.ml.dr`
- **功能**：同时保持局部与全局结构的非线性嵌入
- **应用**：可视化，特征学习

---

# 线性回归

## 概述

`RereLinearRegression` 通过最小化均方误差拟合线性模型。训练使用 L-BFGS。
启用偏置项时，内部会为特征矩阵追加一列常数 1。

类上还提供 L1（Lasso）、L2（Ridge）与 ElasticNet 设置，但当前 `fit()`
优化的是纯 MSE，**不会**施加正则化项。λ1 / λ2 只被保存并通过
`getRegularizationDescription()` 展示，仅在已废弃的
`fitWithManualGradient()` 路径上生效。

## 核心类

### RereLinearRegression

实现 `IRegression`。创建方式：

```java
// 工厂方法（返回 IRegression）
IRegression lr = ML.reg.linear();                          // 有偏置，无正则化
IRegression lr = ML.reg.linear(0.0, 0.1);                  // 有偏置，L2 设置
IRegression lr = ML.reg.linear(true, 0.01, 0.1);           // ElasticNet 设置

// 三参数形式：includeBias、lambda1、lambda2
IRegression model = ML.reg.linear(true, 0.0, 0.1);
```

> **注意：** L1 / L2 / ElasticNet 参数会被保存，并由
> `getRegularizationDescription()` 展示，但当前 `fit()` 优化的是纯 MSE，
> **不会**施加正则化项。只有已废弃的 `fitWithManualGradient()` 路径会用到
> 它。在 `fit()` 下，任意 λ1 / λ2 训练出的权重都相同。

**注意**：`ML.reg.linear(...)` 返回 `IRegression`，该接口只暴露
`fit` / `predict` / `predictBatch` / `getResult` / `isTrained`。
`setRegularization`、`getRegularizationDescription`、`r2ScoreOn`、
`isIncludeBias` 等方法位于 `RereLinearRegression` 上。
需要这些方法时请把变量声明为 `RereLinearRegression`（或做强制转换）。

`includeBias` 通过构造函数
（`RereLinearRegression(boolean includeBias, double lambda1, double lambda2)`）
或工厂 `ML.reg.linear(boolean, double, double)` 设置。没有公开的
`setIncludeBias` 方法。

### 正则化类型

`RereLinearRegression.RegularizationType`：`NONE`、`L1`、`L2`、`ELASTIC_NET`。

双参数 `setRegularization(lambda1, lambda2)` 会自动推断类型
（没有 `setRegularizationType` 方法）：

| λ1 | λ2 | 推断类型 |
|----|----|---------|
| 0 | 0 | `NONE` |
| >0 | 0 | `L1`（Lasso） |
| 0 | >0 | `L2`（Ridge） |
| >0 | >0 | `ELASTIC_NET` |

```java
RereLinearRegression model = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.0);
model.setRegularization(0.0, 0.1);                                  // L2 正则
model.setRegularization(RereLinearRegression.RegularizationType.L2, 0.0, 0.1); // 显式指定
System.out.println(model.getRegularizationDescription());            // 输出形如 "L2 ..."
System.out.println(model.getLambda1() + ", " + model.getLambda2());
```

**实现细节**（阅读论文或对比 scikit-learn 时请注意）：
目标函数中 L2 项为 `(λ2/2)·‖w‖²`。偏置 / 截距**包含**在被正则化的参数向量中
——与 scikit-learn 的默认行为不同（后者排除截距）。

### IRegression 接口

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix feature, IVector labels);
    double[] fitPredict(IMatrix feature, IVector labels);
    double[] predictBatch(IMatrix features);
    double predict(IVector x);          // 返回 double，不是 float
    boolean isTrained();
    RegressionResult getResult();
}
```

### RegressionResult

- `getWeights()` → `IVector` 特征权重
- `getBias()` → `IVector` 偏置
- `getLoss()` → `double` 最终训练损失
- `getR2Score()` → `double` 训练集 R²
- `getRmse()` → `double` 训练集 RMSE

验证集指标请用 `RereLinearRegression.r2ScoreOn(X, y)` 与 `rmseOn(X, y)`。

## 算法原理

### 数学模型

```
y = w1*x1 + w2*x2 + ... + wn*xn + b
```

- `wi` — 第 i 个特征的权重
- `xi` — 第 i 个特征值
- `b` — 偏置（截距）
- `y` — 预测值

### 目标函数

均方误差加正则化：

```
J(w) = (1/2n) * ||Xw - y||^2 + R(w)
```

**L1（Lasso）**

```
R(w) = λ1 * ||w||1 = λ1 * Σ|wi|
```

产生稀疏解，适合特征筛选。

**L2（Ridge）**

```
R(w) = (λ2/2) * ||w||2 = (λ2/2) * Σ wi^2
```

权重衰减，提升泛化能力。

**ElasticNet**

```
R(w) = λ1 * ||w||1 + (λ2/2) * ||w||2
```

兼顾稀疏性与稳定性。

### 梯度计算

```
∇J(w) = (1/n) * X^T * (Xw - y) + ∇R(w)
```

- L1 梯度：`∇||w||1 = sign(w)`，`sign(wi) ∈ {-1, 0, 1}`
- L2 梯度：`∇||w||2 = 2w`
- ElasticNet：`∇R(w) = λ1 * sign(w) + λ2 * w`

## 使用示例

### 示例 1：基本线性回归

```java
double[][] featureData = {
    {1, 2, 3},
    {4, 5, 6},
    {7, 8, 9},
    {10, 11, 12}
};
double[] labelData = {14, 32, 50, 68};

IMatrix features = IMatrix.of(featureData);
IVector labels = IVector.of(labelData);

var lr = ML.reg.linear(0.0, 0.0);
lr.fit(features, labels);
var result = lr.getResult();

IVector weights = result.getWeights();
double loss = result.getLoss();
double r2 = result.getR2Score();
System.out.println("权重: " + weights);
System.out.println("损失: " + loss);
System.out.println("R²: " + r2);

// 预测（返回 double）
double prediction = lr.predict(IVector.of(new double[]{2, 3, 4}));
System.out.println("预测值: " + prediction);
```

### 示例 2：L2 正则化

需要 `setRegularization` / `getRegularizationDescription` 时使用
`RereLinearRegression`：

```java
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.0);
lr.setRegularization(0.0, 0.1);   // 仅 L2 正则，λ2 = 0.1
// 当前 fit() 路径下该设置不会改变训练出的权重（见核心类下的注意），
// 下面打印的描述只反映所保存的设置。
lr.fit(features, labels);

System.out.println("正则: " + lr.getRegularizationDescription());
System.out.println("λ2: " + lr.getLambda2());
System.out.println("损失: " + lr.getResult().getLoss());
```

### 示例 3：ElasticNet

```java
// λ1 > 0 且 λ2 > 0 → ElasticNet
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.01, 0.1);
System.out.println("类型: " + lr.getRegularizationType());   // 类型为 ELASTIC_NET
System.out.println("描述: " + lr.getRegularizationDescription());
// 描述反映的是所保存的设置；当前 fit() 不会施加这些设置。
```

### 示例 4：验证集评估

```java
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.1);
lr.fit(XTrain, yTrain);
double trainR2 = lr.getResult().getR2Score();
double valR2 = lr.r2ScoreOn(XVal, yVal);
double valRmse = lr.rmseOn(XVal, yVal);
```

### 示例 5：特征重要性

```java
var result = lr.getResult();
IVector weights = result.getWeights();
for (int i = 0; i < weights.length(); i++) {
    System.out.println("特征 " + i + ": " + weights.get(i));
}
// 绝对值最大的权重对应最关键的特征
int maxIndex = weights.argMax();
System.out.println("最重要特征索引: " + maxIndex);
```

`argMax()`（大写 M）返回最大分量的下标。需要标量最大值时用
`weights.maxValue()` —— `max()` 返回的是 `IVector` 而非标量。

### 示例 6：手工计算评估指标

`CrossValidation` 只支持分类器，没有回归交叉验证。请直接在留出集上计算：

```java
double[] predictions = lr.predictBatch(XVal);
double mse = 0.0, mae = 0.0;
for (int i = 0; i < predictions.length; i++) {
    double err = predictions[i] - (double) yVal.get(i);
    mse += err * err;
    mae += Math.abs(err);
}
mse /= predictions.length;
mae /= predictions.length;
System.out.println("MSE: " + mse);
System.out.println("MAE: " + mae);
// 同一留出集上的 R² / RMSE：
System.out.println("R²: " + lr.r2ScoreOn(XVal, yVal));
System.out.println("RMSE: " + lr.rmseOn(XVal, yVal));
```

## 注意事项

- 特征量纲差异大时先做标准化。
- L1 / L2 / ElasticNet 设置对当前 `fit()` 路径无效（只优化纯 MSE），
  不要指望用它们控制过拟合。逻辑回归与线性回归不同，其 `fit()`
  **会**施加 L1 / L2 项。
- 用留出集（以及补充数据 / 减少特征数）控制过拟合。
- 训练集 R² 在 `result.getR2Score()`，无需再传训练数据。

## 扩展性

`RereLinearRegression` 实现了 `IGradientFunction` 与 `IObjectiveFunction`，
可接入 `Opts` 中的优化器。自定义正则项可通过继承并重写正则化部分实现。

---

# 逻辑回归

## 概述

`RereLogisticRegression` 处理二分类与多分类。二分类使用 sigmoid 加二元
交叉熵；多分类使用 softmax 加类别交叉熵。正则化作用于完整参数向量，
其中**包含**偏置 `b`（与 scikit-learn 的默认行为不同，后者排除截距）。

## 核心类

### RereLogisticRegression

实现 `IClassifier`。通过门面创建：

```java
IClassifier clf = ML.clf.logisticRegression();        // 无正则化
IClassifier clf = ML.clf.logisticRegression(0.0, 0.1); // L2 正则
```

与线性回归不同，逻辑回归只提供
`setRegularization(double lambda1, double lambda2)` ——
**没有** `setRegularization(RegularizationType, ...)` 重载。
λ1/λ2 的类型推断规则与线性回归相同。

`predictProbability`、`predictProbabilities`、`getModelTypeDescription`、
`getNumClasses`、`getRegularizationDescription` 不在 `IClassifier` 上，
需要转换为 `RereLogisticRegression` 调用。

### IClassifier 接口

```java
public interface IClassifier extends ISerializableModel {
    IClassifier fit(IMatrix feature, String[] labels);
    String[] fitPredict(IMatrix feature, String[] labels);   // 默认实现
    String predict(IVector x);
    Map<String, Double> predictProb(IVector x);
    String[] predictBatch(IMatrix features);
    BatchPredResult predictBatchWithProbs(IMatrix features);
    boolean isTrained();
    ClassificationMetrics getMetrics();
    void setMetrics(ClassificationMetrics metrics);
    default ClfResult getResult() { return null; }   // 实现类可覆盖
}
```

### LRResult

`LRResult extends ClfResult`。当前实现下 `fit` 之后请从**模型**读取权重与
偏置，不要依赖 `getResult()`（见「注意事项」）：

- 二分类：`getWeights()` 是特征维向量
- 多分类：`getWeights()` 是权重矩阵展平后的向量

`ClfResult`（`LRResult`、`RandomForestResult`、`XGBoostResult`、
`EnsembleClassifier.EnsembleResult` 的公共基类）提供
`getLoss()`、`getTrainAccuracy()`、`getNumClasses()`、
`getFeatureImportance()`、`getLabelMapping()`、`getModelTypeDescription()`。
**不存在**名为 `ClassificationResult` 的类。

## 算法原理

### 数学模型

二分类使用 sigmoid：

```
σ(z) = 1 / (1 + exp(-z))
z = w·x + b
P(y=1|x) = σ(z)
```

多分类使用 softmax：

```
softmax(zi) = exp(zi) / Σ_j exp(zj)
```

### 目标函数

二元交叉熵：

```
J(w,b) = -(1/n) Σ [yi*log(pi) + (1-yi)*log(1-pi)] + R(W,b)
```

多类交叉熵：

```
J(W,b) = -(1/n) Σ_i Σ_k yik*log(pik) + R(W,b)
```

`R(W,b)` 是作用在完整参数向量上的 L1 / L2 / ElasticNet，其中包含偏置 `b`。

### 梯度计算

二分类：

```
∇W J = (1/n) * X^T * (p - y) + ∂R/∂W
∇b J = (1/n) * Σ (p - y) + ∂R/∂b
```

多分类：

```
∇W J = (1/n) * X^T * (P - Y) + ∂R/∂W
∇b J = (1/n) * Σ (P - Y) + ∂R/∂b
```

## 使用示例

### 示例 1：二分类

```java
double[][] featureData = {
    {1, 2}, {2, 3}, {3, 4}, {4, 5},
    {5, 6}, {6, 7}, {7, 8}, {8, 9}
};
String[] labelData = {
    "Positive", "Positive", "Positive", "Positive",
    "Negative", "Negative", "Negative", "Negative"
};
IMatrix features = IMatrix.of(featureData);

RereLogisticRegression clf = (RereLogisticRegression) ML.clf.logisticRegression(0.0, 0.0);
clf.fit(features, labelData);

// 权重 / 偏置从模型读取（fit 不会填充 getResult()）
IMatrix weights = clf.getWeights();
IVector bias = clf.getBias();
System.out.println("权重: " + weights);
System.out.println("偏置: " + bias);

IVector x = IVector.of(new double[]{2.5, 3.5});
String predicted = clf.predict(x);
double positiveProb = clf.predictProbability(x);   // 仅二分类可用
System.out.println("预测类别: " + predicted);
System.out.println("正类概率: " + positiveProb);
```

### 示例 2：多分类

```java
double[][] featureData = {
    {1, 2}, {2, 3}, {3, 4}, {4, 5},
    {5, 6}, {6, 7}, {7, 8}, {8, 9},
    {9, 10}, {10, 11}, {11, 12}, {12, 13}
};
String[] labelData = {
    "ClassA", "ClassA", "ClassA", "ClassA",
    "ClassB", "ClassB", "ClassB", "ClassB",
    "ClassC", "ClassC", "ClassC", "ClassC"
};
IMatrix features = IMatrix.of(featureData);

RereLogisticRegression clf = (RereLogisticRegression) ML.clf.logisticRegression(0.0, 0.0);
clf.fit(features, labelData);

System.out.println("模型类型: " + clf.getModelTypeDescription());
System.out.println("类别数: " + clf.getNumClasses());

double[] probs = clf.predictProbabilities(IVector.of(new double[]{2.5, 3.5}));
System.out.println("类别概率: " + java.util.Arrays.toString(probs));
```

### 示例 3：正则化

```java
RereLogisticRegression clf = (RereLogisticRegression) ML.clf.logisticRegression(0.0, 0.1);   // L2 正则
clf.fit(features, labels);
System.out.println("正则: " + clf.getRegularizationDescription());

IClassifier lasso = ML.clf.logisticRegression(0.01, 0.0); // L1 正则
IClassifier enet = ML.clf.logisticRegression(0.01, 0.1);  // ElasticNet 正则
```

### 示例 4：批量预测

```java
String[] predictions = clf.predictBatch(features);
for (int i = 0; i < predictions.length; i++) {
    System.out.println("样本 " + i + " → " + predictions[i]);
}
Map<String, Double> probs = clf.predictProb(IVector.of(new double[]{2.5, 3.5}));
```

### 示例 5：评估指标

```java
ClassificationMetrics metrics = ML.clf.classificationMetrics(clf, XTest, yTest);
System.out.println("准确率: " + metrics.getAccuracy());
System.out.println("宏精确率: " + metrics.getMacroPrecision());
System.out.println("宏召回率: " + metrics.getMacroRecall());
System.out.println("宏 F1: " + metrics.getMacroF1());
// 加权版本：getWeightedPrecision / getWeightedRecall / getWeightedF1
// 逐类别数组：getPrecisionPerClass / getRecallPerClass / getF1PerClass
```

`ClassificationMetrics` 没有 `getPrecision()` / `getRecall()` /
`getF1Score()` —— 请使用 `Macro*` 或 `Weighted*` 系列方法。

### 示例 6：交叉验证

```java
var cv = ML.clf.kFoldCrossValidation(clf, features, labels, 5);
System.out.println("平均准确率: " + cv.getMeanAccuracy());
System.out.println("准确率标准差: " + cv.getStdAccuracy());
System.out.println("各折分数: " + cv.getAccuracyScores());
System.out.println("总折数: " + cv.getTotalFolds());
```

`CrossValidationResult` 没有 `getFoldResults()`。各折准确率在
`getAccuracyScores()` 中。

## 注意事项

- 模型会根据标签集合自动检测二分类 / 多分类。
- 当前实现的 `fit()` 只填充模型参数（`getWeights`、`getBias`），
  **不会**填充 `getResult()` 或 `getMetrics()` —— 请从模型读取参数。
  （已知库层缺口，见常见问题。）
- 特征量纲差异大时先做标准化。
- 正则化强度应与样本量匹配；可从较小的 λ2 开始。

## 扩展性

`RereLogisticRegression` 实现了 `IGradientFunction` 与
`IObjectiveFunction`，可用 `Opts` 中的自定义优化器替换默认 L-BFGS。

---

# 随机森林

## 概述

`RereRandomForest` 构建决策树集成。每棵树在 bootstrap 样本上训练并随机
选择特征子集，最终按多数投票预测。袋外（OOB）样本提供免费的泛化评估，
不纯度下降给出特征重要性。

## 核心类

### RereRandomForest

```java
RereRandomForest rf = (RereRandomForest) ML.clf.randomForest();
rf.setnEstimators(100);            // 注意 setter 是 setnEstimators（小写 n）
rf.setMaxFeatures(-1);             // -1 = sqrt(n_features)
rf.setBootstrap(true);
rf.fit(features, labels);
```

setter 的实际名称是 `setnEstimators(int)`（小写 `n`）。

### 分裂准则

`RereRandomForest.setCriterion(RFTree.SplitCriterion)` 选择不纯度度量
（Gini / 熵等，见 `RFTree.SplitCriterion`）。

### RandomForestResult

`RandomForestResult extends ClfResult`：

- `getOobScore()` → `double`
- `getFeatureImportance()` → `IVector`（结果对象上）
- `getNEstimators()`、`getTrees()`

**模型**方法 `RereRandomForest.getFeatureImportance()` 返回 `double[]`。
按调用场景选择其一。

## 算法原理

### 投票

```
ŷ = mode{ h1(x), h2(x), ..., hT(x) }
```

### Bootstrap 采样

每棵树从训练集有放回抽取 `n` 个样本。约三分之一样本未被抽中（袋外），
用于 OOB 评分。

### 特征重要性

特征 `j` 在所有树上的平均不纯度下降：

```
importance(j) = (1/T) * Σ_t Σ_{使用 j 的节点} Δimpurity
```

## 使用示例

```java
double[][] featureData = {
    {1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12},
    {2, 3, 4}, {5, 6, 7}, {8, 9, 10}, {11, 12, 13}
};
String[] labelData = {"A", "A", "B", "B", "A", "A", "B", "B"};
IMatrix features = IMatrix.of(featureData);

RereRandomForest rf = (RereRandomForest) ML.clf.randomForest();
rf.setnEstimators(50);
rf.fit(features, labelData);

RandomForestResult result = rf.getResult();
System.out.println("袋外分数: " + result.getOobScore());
System.out.println("特征重要性: " + result.getFeatureImportance());
System.out.println("训练准确率: " + result.getTrainAccuracy());

String prediction = rf.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("预测类别: " + prediction);
```

用门面做交叉验证：

```java
var cv = ML.clf.kFoldCrossValidation(rf, features, labelData, 5);
System.out.println("平均准确率: " + cv.getMeanAccuracy());
System.out.println("准确率标准差: " + cv.getStdAccuracy());
```

---

# XGBoost 分类器

## 概述

`RereXGboost` 实现梯度提升决策树，支持叶权重的 L1 / L2 正则化、学习率
收缩以及可选的早停。适合高精度表格数据分类。

## 核心类

### RereXGboost

```java
RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
xgb.setNEstimators(100);            // setNumEstimators 是别名
xgb.setLearningRate(0.1);
xgb.setLambda(1.0);                 // L2 正则
xgb.setAlpha(0.0);                  // L1 正则
xgb.setGamma(0.0);                  // 最小分裂增益
xgb.setEarlyStoppingRounds(10);
xgb.setValidationFraction(0.1);
xgb.fit(features, labels);
```

### XGBoostResult

`XGBoostResult extends ClfResult`：

- `getLossHistory()` → `double[]` 每轮提升的训练损失
- `getFinalLoss()` → `double`
- `getFeatureImportance()` → `IVector`

没有返回 `List<Double>` 的 `getTrainLossHistory()` /
`getValidationLossHistory()` —— 只有 `double[]` 损失历史。

### XGBoostLossFunction

内置的 `XGBoostLossFunction` 暴露 `computeLoss` / `computeGradients` /
`computeHessians`，但损失类型由内部选定（二分类 logistic 或多分类
softmax）——**没有**自定义损失挂钩，也没有可实现的接口。

```java
// 方法名是复数
loss.computeLoss(IMatrix pred, IMatrix target);
loss.computeGradients(IMatrix pred, IMatrix target);
loss.computeHessians(IMatrix pred, IMatrix target);
```

## 算法原理

### 加法模型

```
F_m(x) = F_{m-1}(x) + η * h_m(x)
```

### 第 m 轮目标函数

```
Obj = Σ_i [g_i * f_m(x_i) + 0.5 * h_i * f_m(x_i)^2] + Ω(f_m)
Ω(f) = γT + α * Σ_j |w_j| + (λ/2) * Σ_j w_j^2
```

其中 `g_i`、`h_i` 是损失的一阶与二阶导数。L1 系数 `α` 由 `setAlpha` 暴露；
在本实现中它通过软阈值作用于叶子权重，并被排除在分裂增益公式之外。

## 使用示例

```java
RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
xgb.setNEstimators(50);
xgb.fit(features, labels);

XGBoostResult result = xgb.getResult();
System.out.println("特征重要性: " + result.getFeatureImportance());
double[] history = result.getLossHistory();
System.out.println("最终损失: " + result.getFinalLoss());
if (history != null && history.length > 0) {
    System.out.println("损失历史长度: " + history.length);
}

String prediction = xgb.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("预测类别: " + prediction);
```

---

# 集成分类器

## 概述

`EnsembleClassifier` 组合三个基分类器 —— 随机森林、逻辑回归、XGBoost ——
使用三种策略之一：`VOTING`、`WEIGHTED_VOTING` 或 `STACKING`。
当前实现**不提供**各基分类器准确率：准确率字段只是占位值（恒为 `0.0`；
`classifierAccuracies` 在 `fit` 之后为 `null`）。`STACKING` 是简化实现 ——
用集成权重合并各基分类器的概率（不会训练元学习器）。

## 核心类

### EnsembleClassifier

```java
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;

IClassifier ens = ML.clf.ensembleClassifier(
        EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
// 或加权投票并显式给出权重：
// ML.clf.ensembleClassifier(EnsembleStrategy.WEIGHTED_VOTING, weights, 42L);

ens.fit(features, labels);
```

权重通过构造函数 `double[]` 传入。没有 `setClassifierWeights` 或
`optimizeWeights` 方法。`VOTING` 完全不使用权重（简单多数 / 未加权平均）；
`STACKING` 按构造函数传入的权重使用；`WEIGHTED_VOTING` 会在 `fit()` 中
通过验证集划分重新估计（`adjustWeightsByValidation`）并**覆盖**构造函数传入的权重。

### EnsembleResult

`getResult()` 返回嵌套类型
`EnsembleClassifier.EnsembleResult extends ClfResult`，它使用**公有字段**
（不是 getter）：

| 字段 | 类型 | 含义 |
|------|------|------|
| `predictions` | `String[]` | 训练集预测 |
| `probabilities` | `IMatrix` | 类别概率 |
| `accuracy` | `double` | `predict` 构造时硬编码为 `0.0` 占位（从不计算） |
| `classifierAccuracies` | `Map<String,Double>` | 各基分类器准确率 —— `predict` 写入三个 `0.0` 占位；`fit` 之后为 `null` |
| `numEstimators` | `int` | 基分类器数量（3） |
| `ensembleStrategy` | `String` | 策略名 |

访问时需转换：

```java
EnsembleClassifier ec = (EnsembleClassifier) ens;
EnsembleClassifier.EnsembleResult er = ec.getResult();
System.out.println("策略: " + er.ensembleStrategy);
System.out.println("基分类器数: " + er.numEstimators);
System.out.println("预测: " + java.util.Arrays.toString(er.predictions));
System.out.println("基分类器权重: " + ec.getClassifierWeights());
```

## 算法原理

**多数投票**

```
ŷ = mode{ h1(x), h2(x), h3(x) }
```

**加权投票**

```
ŷ = argmax_k Σ_m w_m * p_m(k)
```

## 使用示例

```java
IClassifier ens = ML.clf.ensembleClassifier(
        EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
ens.fit(features, labels);

EnsembleClassifier ec = (EnsembleClassifier) ens;
EnsembleClassifier.EnsembleResult er = ec.getResult();
System.out.println("策略: " + er.ensembleStrategy);
System.out.println("权重: " + ec.getClassifierWeights());

String prediction = ens.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("预测类别: " + prediction);
```

---

# 聚类算法

## K-Means++

`KMeansPlusPlus` 用 k-means++ 初始化把样本划分为 `k` 个簇（多次初始化尝试，
默认 `DEFAULT_MAX_INIT_ATTEMPTS = 10`）。传入随机种子可复现结果。

```java
import com.yishape.lab.math.ml.clu.KMeansPlusPlus;

KMeansPlusPlus km = new KMeansPlusPlus(2, 42L);   // k=2, seed=42
km.fit(features);

int[] labels = km.getLabels();
double inertia = km.getInertia();
List<IVector<Double>> centers = km.getClusterCenters();
int iterations = km.getIterations();
boolean converged = km.isConverged();
System.out.println("算法: " + km.getAlgorithmName());   // 返回 "K-Means++"
System.out.println("k: " + km.getNumClusters() + ", 维度: " + km.getDimension());
```

没有 `setNumRuns` —— 重启次数由构造参数 `maxInitAttempts` 控制（默认 10）。
`getParameters()` 返回生效的超参数映射。

### 聚类质量指标

```java
ClusteringMetrics m = km.evaluateQuality(samples);   // 类型 List<IVector<Double>>
System.out.println("惯性: " + m.getInertia());
System.out.println("轮廓系数: " + m.getSilhouetteScore());
System.out.println("Calinski-Harabasz: " + m.getCalinskiHarabaszIndex());
System.out.println("Davies-Bouldin: " + m.getDaviesBouldinIndex());
```

静态工具：`ClusteringMetrics.compute(List data, List centers, int[] labels)`。
没有静态的 `silhouetteScore(...)` 或 `elbowMethod(...)`。

## 高斯混合模型

`GMMClustering`（包 `com.yishape.lab.math.ml.clu`）把
`GaussianMixtureModel`（`com.yishape.lab.math.stats.model`）封装为
`IClustering`。软划分来自后验概率。

```java
IClustering gmm = ML.clu.gmm(3);
gmm.fit(features);
int[] labels = gmm.getLabels();

GMMClustering g = (GMMClustering) gmm;
var posteriors = g.computePosteriorProbabilities(sampleList);
double ll = g.computeLogLikelihood(sampleList);
var core = g.getTrainedModel();   // 类型 com.yishape.lab.math.stats.model.GaussianMixtureModel
```

---

# 降维算法

所有降维算法实现 `ITransform<Double>`
（`com.yishape.lab.math.ml.preprocessing`）：

```java
public interface ITransform<T extends Number> extends Serializable {
    boolean ifTrained();
    ITransform<T> fit(IMatrix feature);
    default ITransform<T> fit(IMatrix feature, String[] labels) {
        return fit(feature);
    }
    IMatrix<T> transform(IMatrix feature);
    IMatrix<T> getFeature();
    default IMatrix<T> transform() {
        return this.transform(this.getFeature());
    }
    default IMatrix<T> fitTransform(IMatrix feature) {
        this.fit(feature);
        return this.transform(feature);
    }
}
```

在 `fit` 之前用 `setNComponents(int)` 设定目标维度，或直接使用带
`nComponents` 的工厂：

```java
ITransform<Double> pca = ML.dr.pca(2);
var reduced = pca.fitTransform(features);
```

可用工厂（`DrWrapper`）：`pca`、`svd`、`tsne`、`umap`、`fa`、`nmf`、
`kernelPca(int nComponents)`。

**PCA**（`RerePCA`）—— 向主方差方向的线性投影。
**SVD**（`RereSVD`）—— 低秩分解，用于压缩 / 推荐。
**t-SNE**（`RereTSNE`）—— 保持局部邻域的非线性嵌入，需要仔细调参。
**UMAP**（`RereUMAP`）—— 同时保持局部与全局结构，通常比 t-SNE 更快。

---

# 常见问题

### Q1：逻辑回归收敛慢或完全不收敛

**原因**：学习率（当前由 L-BFGS 自动调节）与正则化系数不匹配。

**解决**：
- 减小 λ1 / λ2（先用 `0.0, 0.0`）
- 对特征做标准化，使量纲可比
- 增大 `RereLogisticRegression` 的 `maxIterations`

### Q2：K-Means 每次运行结果不一样

**原因**：随机初始化可能落入不同的局部最优。

**解决**：
- 固定种子：`new KMeansPlusPlus(k, 42L)` 或 `ML.clu.kMeans(k, seed)`
- 通过构造参数 `maxInitAttempts` 增加重启次数
- 对比不同种子的 `getInertia()`，取最优

### Q3：训练集 R² 很高但预测 R² 很低

**原因**：过拟合 —— 模型记住了训练噪声。

**解决**：
- 用 `r2ScoreOn(XVal, yVal)` 在留出集上评估
- 补充数据或减少特征数
- **不要**指望 `ML.reg.linear(l1, l2)` 在此帮上忙：当前线性回归的
  `fit()` 只优化纯 MSE，会忽略 L1 / L2 项（见线性回归下的注意）。
  逻辑回归的 `fit()` **会**施加 L1 / L2 项，正则化在那里仍然有效。

### Q4：GMM 比 K-Means 慢很多

**原因**：GMM 是概率模型，EM 需反复估计协方差矩阵，参数更多。

**解决**：
- 用 K-Means 中心初始化
  （`GaussianMixtureModel.initializeWithKMeansPlusPlus`）
- 减小 `numRestarts` / `maxIterations`
- 簇形状接近球形时直接用 K-Means

### Q5：分类准确率为 0 或极低

**排查顺序**：
1. 标签列是否被误放进特征矩阵
2. 标签是否确实是字符串（而不是与特征重复的数字编码）
3. 量纲差异大时是否做了标准化
4. 类别是否严重不平衡 —— 尝试类别权重或换模型
5. 同时看 `metrics.getMacroF1()` 与准确率

### Q6：可视化用 PCA 还是 t-SNE？

| 判断维度 | PCA | t-SNE |
|---------|-----|-------|
| 速度 | 快 | 大数据上慢 |
| 保持结构 | 全局方差 | 局部邻域 |
| 可解释性 | 载荷有意义 | 坐标轴无直接含义 |
| 样本外 | `transform(newX)` | 能力有限 / 非主要用途 |
| 默认选择 | 先试 PCA | PCA 分不开时再用 |

---

## 示例

可直接运行的完整程序见
[Machine-Learning-Examples](examples/Machine-Learning-Examples.md)。

## 相关文档

- [统计运算](Statistics-Operations.md) —— 分布、假设检验、GMM 核心类
- [DataFrame 运算](DataFrame-Operations.md) —— 上文用到的 CSV 加载与切片
- [Machine-Learning-Examples](examples/Machine-Learning-Examples.md) —— 完整示例程序
- [优化算法](Optimization-Algorithms.md) —— `fit` 背后的 L-BFGS 等优化器
- [自动微分参考](Autodiff-Reference.md) —— 训练内部使用 AD
