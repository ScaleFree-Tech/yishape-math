# 距离度量学习示例

[English](../../en/examples/DML-Examples.md) | **简体中文**

`com.yishape.lab.math.ml.dml` 距离度量学习（DML）的可运行使用示例。API 指南见
[DML-Operations](../DML-Operations.md)。矩阵与向量推荐通过 `Linalg.matrix` /
`Linalg.vector` 创建，与库内其余文档一致。

## 目录

- [快速上手](#快速上手)
- [DDML 示例（自主研发）](#ddml-示例自主研发)
- [完整工作流示例](#完整工作流示例)
- [监督学习算法示例](#监督学习算法示例)
- [核方法示例](#核方法示例)
- [性能优化示例](#性能优化示例)
- [评估与验证](#评估与验证)
- [常见问题处理](#常见问题处理)
- [相关文档](#相关文档)

## 快速上手

门面工厂方法返回 `ISupervisedDml`，其上只有
`fit(features, labels) -> DmlMetric`。配置请用工厂重载，或用
`new 具体算法类().setXxx(...).fit(...)` 做深调参。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

public class DmlExamplesQuickStart {
    public static void main(String[] args) {
        double[][] X = {
            {1.0, 0.2, 0.1}, {1.1, 0.3, 0.0}, {0.9, 0.1, 0.2}, {1.2, 0.4, 0.1},
            {1.0, 0.2, 0.3}, {0.8, 0.3, 0.1}, {1.1, 0.1, 0.2}, {1.0, 0.4, 0.0},
            {3.0, 2.2, 2.1}, {3.1, 2.3, 2.0}, {2.9, 2.1, 2.2}, {3.2, 2.4, 2.1},
            {3.0, 2.2, 2.3}, {2.8, 2.3, 2.1}, {3.1, 2.1, 2.2}, {3.0, 2.4, 2.0},
            {5.0, 4.2, 4.1}, {5.1, 4.3, 4.0}, {4.9, 4.1, 4.2}, {5.2, 4.4, 4.1}
        };
        String[] y = {
            "A", "A", "A", "A", "A", "A", "A", "A",
            "B", "B", "B", "B", "B", "B", "B", "B",
            "C", "C", "C", "C"
        };
        IMatrix<Double> features = Linalg.matrix(X);

        // 弹性网 DDML（L1=0.1, L2=0.01）
        DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, y);

        // 逐特征权重即变换矩阵的对角元
        var w = metric.diagonalWeights();
        for (int i = 0; i < w.length(); i++) {
            System.out.printf("特征 %d: 权重=%.4f%n", i, w.get(i));
        }

        IMatrix<Double> transformed = metric.transform(features);
        System.out.println("变换后: " + transformed.getRowNum() + "x" + transformed.getColNum());
    }
}
```

---

## DDML 示例（自主研发）

### 信用评估 — 特征选择

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// 学习对角度量（弹性网）
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(creditFeatures, labels);

// 分析特征重要性：w_i = A[i, i]（就是逐特征缩放系数）
IVector<Double> weights = metric.diagonalWeights();
for (int i = 0; i < weights.length(); i++) {
    double w = weights.get(i);
    // 权重大 = 特征保留；接近 0 = 被 L1 丢弃
    System.out.printf("特征 %d: 权重=%.4f %s%n",
        i, w, w >= 0.01 ? "（保留）" : "（丢弃）");
}
```

### 弹性网正则化 — 平衡特征选择与稳定性

```java
// 纯 L1 正则化（激进的特征选择）
DmlMetric metricL1 = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// 纯 L2 正则化（稳定的缩放学习）
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);

// 弹性网（平衡）
DmlMetric metricElastic = ML.dml.diagDml(0.05, 0.05).fit(features, labels);
```

### 高级配置

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.ddml.RereDiagDml;

RereDiagDml ddml = ((RereDiagDml) ML.dml.diagDml())
    .setL1Weight(0.1)              // L1 正则化强度
    .setL2Weight(0.01)             // L2 正则化强度
    .setTau(256.0)                 // 约束尺度
    .setDistance("huber")          // Huber 损失
    .setUseAdmm(true)              // 使用 ADMM 求解器（L2/弹性网默认）
    .setMaxAdmmIterations(50)      // ADMM 迭代次数
    .setAdmmErrorTol(1e-5);        // ADMM 误差容忍度

DmlMetric metric = ddml.fit(features, labels);
```

---

## 完整工作流示例

### 分类任务：鸢尾花数据集

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// 1. 准备数据（示意；实际请加载完整 Iris）
double[][] irisFeatures = {
    {5.1, 3.5, 1.4, 0.2},
    {4.9, 3.0, 1.4, 0.2}
    // ... 完整数据
};
String[] irisLabels = {
    "setosa", "setosa"
    // ... 完整标签
};

IMatrix<Double> features = Linalg.matrix(irisFeatures);

// 2. 学习度量
DmlMetric metric = ML.dml.nca().fit(features, irisLabels);

// 3. 变换数据
IMatrix<Double> transformed = metric.transform(features);

// 4. 应用到 k-NN 分类（helper 由应用自行实现）
int k = 5;
IVector<Double> testPoint = transformed.getRow(0);
String predicted = knnPredict(transformed, irisLabels, testPoint, k);
```

### 聚类任务

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// 学习度量
DmlMetric metric = ML.dml.lmnn().fit(features, labels);

// 变换特征
IMatrix<Double> transformed = metric.transform(features);

// 在变换空间中聚类（KMeansPlusPlus 位于 com.yishape.lab.math.ml.clu）
var kmeans = ML.clu.kMeans(3);
kmeans.fit(transformed);
int cluster = kmeans.predict(transformed.getRow(0));
```

### 相似性检索

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// 学习度量
DmlMetric metric = ML.dml.ldmlPairwise().fit(features, labels);

// 查询点到数据库各行的平方距离
IMatrix<Double> database = features;
IVector<Double> query = features.getRow(0);
int dataSize = database.getRowNum();
double[] distances = new double[dataSize];
for (int i = 0; i < dataSize; i++) {
    distances[i] = metric.squaredDistance(query, database.getRow(i));
}

// 最相似的 top-k（helper 由应用自行实现）
int[] topK = argsort(distances, k);
```

---

## 监督学习算法示例

门面工厂返回 `ISupervisedDml`（只有 `fit`）。需要链式 setter 时，请直接构造
`com.yishape.lab.math.ml.dml.*` 下的具体类。

### NCA — 邻域成分分析

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// 基本用法（工厂）
DmlMetric metric = ML.dml.nca().fit(features, labels);

// 高级配置（具体类）
NcaDml nca = new NcaDml()
    .setRank(3)                    // 嵌入维度
    .setMaxIter(500)               // 更多迭代
    .setTolerance(1e-8)            // 更严格的收敛
    .setMaxBfgsIter(500)           // L-BFGS 迭代
    .setGradClip(2.0)              // 梯度裁剪
    .setConvergenceTol(1e-4)       // 启用早停（null 关闭）
    .setPatience(20);              // 连续 20 轮无足够改善则停止

DmlMetric metricNca = nca.fit(features, labels);
```

### LMNN — 大间隔最近邻

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.lmnn.LmnnDml;

// 基本用法
DmlMetric metric = ML.dml.lmnn().fit(features, labels);

// 高级配置
LmnnDml lmnn = new LmnnDml()
    .setRank(2)                    // 2 维嵌入
    .setTargetNeighbors(3)         // 每个样本 3 个目标邻居
    .setMargin(2.0)                // 更大的间隔
    .setMaxSteps(50)               // 更多优化步
    .setGradClip(3.0);

DmlMetric metricLmnn = lmnn.fit(features, labels);
```

### ITML — 信息理论度量学习

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.itml.ItmlDml;

// 基本用法
DmlMetric metric = ML.dml.itml().fit(features, labels);

// 高级配置
ItmlDml itml = new ItmlDml()
    .setGamma(0.5)                             // 约束松弛参数
    .setMaxIter(100)                           // 最大迭代
    .setPriorKind(ItmlDml.PriorKind.IDENTITY)  // 先验类型
    .setPriorL2Weight(1e-3);                   // 先验正则化

DmlMetric metricItml = itml.fit(features, labels);
```

### DML-eig — 特征值优化度量学习

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.dmleig.DmleigDml;

// 基本用法
DmlMetric metric = ML.dml.dmleig().fit(features, labels);

// 高级配置
DmleigDml dmleig = new DmleigDml()
    .setMu(1e-5)               // 更小的平滑参数
    .setMaxIter(50)            // 更多迭代
    .setTolerance(1e-7)        // 更严格的收敛
    .setMaxBfgsIter(300);      // L-BFGS 迭代

DmlMetric metricDmleig = dmleig.fit(features, labels);
```

---

## 核方法示例

核化 DML 类位于 `com.yishape.lab.math.ml.dml.*` 子包，具体类上提供
`setKernelType` / `setGamma`。`KernelType` 嵌套在 `KernelDmlUtils` 中。

### KLDA — 核线性判别分析

```java
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.KernelDmlUtils.KernelType;
import com.yishape.lab.math.ml.dml.llda.KLldaDml;

// 具体类深调参（包名：ml.dml.llda）
KLldaDml klda = new KLldaDml()
    .setKernelType(KernelType.RBF)
    .setGamma(0.1)
    .setNComponents(2);     // 投影维度
DmlMetric kldaMetric = klda.fit(features, labels);

// 等价工厂（配置核 / gamma / nComponents）
DmlMetric viaFactory = ML.dml.kllda(KernelType.RBF, 0.1, 2).fit(features, labels);
```

### KANMM — 核化近邻度量学习

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.KernelDmlUtils.KernelType;
import com.yishape.lab.math.ml.dml.anmm.KanmmDml;

KanmmDml kanmm = new KanmmDml()
    .setKernelType(KernelType.RBF)
    .setGamma(0.1)
    .setK(2)
    .setNumDims(2);
DmlMetric kanmmMetric = kanmm.fit(features, labels);

// 工厂形式（只设置 kernel/gamma/k；numDims 保持自动）
DmlMetric viaFactory = ML.dml.kanmm(KernelType.RBF, 0.1, 2).fit(features, labels);
```

### KDMLMJ — 核 Jeffrey 散度度量学习

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.KernelDmlUtils.KernelType;
import com.yishape.lab.math.ml.dml.dmlmj.KDmlmjDml;

KDmlmjDml kdmlmj = new KDmlmjDml()
    .setKernelType(KernelType.RBF)
    .setGamma(0.1)
    .setAlpha(0.5)          // 核混合权重（该类没有 setK）
    .setNumDims(2);
DmlMetric kdmlmjMetric = kdmlmj.fit(features, labels);
```

---

## 性能优化示例

### 大数据集处理

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import java.util.Random;

// 大数据集上可在随机子集上学习度量
public DmlMetric learnWithSampling(IMatrix<Double> features, String[] labels, int sampleSize) {
    int n = features.getRowNum();

    // 无放回随机采样
    int[] indices = new int[n];
    for (int i = 0; i < n; i++) indices[i] = i;
    Random rnd = new Random(42);
    for (int i = n - 1; i > 0; i--) {
        int j = rnd.nextInt(i + 1);
        int tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
    }

    double[][] sampledFeatures = new double[sampleSize][];
    String[] sampledLabels = new String[sampleSize];
    for (int i = 0; i < sampleSize; i++) {
        sampledFeatures[i] = features.getRow(indices[i]).toDoubleArray();
        sampledLabels[i] = labels[indices[i]];
    }

    return ML.dml.nca().fit(Linalg.matrix(sampledFeatures), sampledLabels);
}
```

### 在线/增量场景（ODML）

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.odml.OdmlDml;

// ODML 是在线更新算法；本实现通过 fit() 暴露，
// 超参数为学习率与 aggression。
OdmlDml odml = new OdmlDml()
    .setLearningRate(0.001)
    .setAggression(1.0)
    .setMaxIter(10);

DmlMetric metric = odml.fit(features, labels);

// 等价工厂形式
DmlMetric viaFactory = ML.dml.odml(0.001, 1.0).fit(features, labels);
```

---

## 评估与验证

### 变换后的 k-NN 准确率

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.dml.DmlMetric;

// helper：返回 k 个最近训练行的多数标签
// （由应用实现；标签比较用 equals，不要用 hashCode）
public String knnPredict(IMatrix<Double> train, String[] trainLabels,
                         IVector<Double> point, int k) {
    // ... 在变换空间中做 k-NN 查找 ...
    return trainLabels[0];
}

public double knnAccuracy(DmlMetric metric, IMatrix<Double> trainFeatures,
                         String[] trainLabels, IMatrix<Double> testFeatures,
                         String[] testLabels, int k) {
    IMatrix<Double> transformedTrain = metric.transform(trainFeatures);
    IMatrix<Double> transformedTest = metric.transform(testFeatures);

    int correct = 0;
    for (int i = 0; i < transformedTest.getRowNum(); i++) {
        String predicted = knnPredict(transformedTrain, trainLabels,
                                      transformedTest.getRow(i), k);
        if (predicted.equals(testLabels[i])) {
            correct++;
        }
    }
    return (double) correct / testLabels.length;
}
```

### 变换后的聚类质量

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

DmlMetric metric = ML.dml.nca().fit(features, labels);
IMatrix<Double> transformed = metric.transform(features);

// 应用自行实现的 silhouette / inertia helper，基于 `transformed` 计算
double silhouette = computeSilhouette(transformed, labels);
```

---

## 常见问题处理

### 1. 收敛困难

```java
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// 问题：算法不收敛
// 解决方案：

// 1. 放宽收敛容忍度
NcaDml nca = new NcaDml()
    .setTolerance(1e-3)          // 从 1e-6 放宽
    .setConvergenceTol(1e-2);

// 2. 增加迭代次数
nca.setMaxIter(500);
nca.setMaxBfgsIter(500);

// 3. 放宽梯度裁剪
nca.setGradClip(10.0);
```

### 2. 过拟合

```java
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// 问题：训练集表现好，测试集差
// 解决方案：

// 1. 使用早停
NcaDml nca = new NcaDml()
    .setConvergenceTol(1e-4)
    .setPatience(5);

// 2. 增加正则化（如 DDML 的 L2，或 NCA 学习率衰减）
// 3. 使用更小的嵌入维度
nca.setRank(Math.min(nca.getRank(), 2));
```

### 3. 数值不稳定

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// 问题：梯度爆炸或 NaN
// 解决方案：

// 1. 启用梯度裁剪
NcaDml nca = new NcaDml()
    .setGradClip(1.0);           // 更小的裁剪值

// 2. 数据标准化（应用自行实现的 helper）
IMatrix<Double> normalized = standardize(features);

// 3. 检查原始特征的动态范围
double maxVal = features.max();
double minVal = features.min();
if (maxVal - minVal > 1e6) {
    features = standardize(features);
}
```

---

## 相关文档

- [`../DML-Operations.md`](../DML-Operations.md) —— DML API 指南（算法列表、DDML 论文、选择指南）
- [`../Machine-Learning.md`](../Machine-Learning.md) —— `ML` 门面概述（分类、回归、聚类）
- [降维算法](../Machine-Learning.md#降维算法) —— `ML.dr` 中的 PCA / SVD / t-SNE / UMAP
- [Machine-Learning-Examples.md](Machine-Learning-Examples.md) —— 机器学习示例程序
- [`../Statistics-Operations.md`](../Statistics-Operations.md) —— 度量与假设检验
