# 机器学习示例

[English](../../en/examples/Machine-Learning-Examples.md) | **简体中文**

`com.yishape.lab.math.ml` 中 `ML` 门面的分类器、回归器、聚类器与降维变换的可运行示例。

## 目录

- [快速上手](#快速上手)
- [示例](#示例)
  - [线性回归](#线性回归)
  - [逻辑回归](#逻辑回归)
  - [随机森林](#随机森林)
  - [XGBoost](#xgboost)
  - [集成分类器](#集成分类器)
  - [聚类](#聚类)
  - [降维](#降维)
- [总结](#总结)
- [相关文档](#相关文档)

## 快速上手

最小完整示例——用三个点训练线性回归器并读取拟合权重：

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class QuickStartLinearRegression {
    public static void main(String[] args) {
        double[][] featureData = {
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
        };
        double[] labelData = {14, 32, 50};

        IMatrix<Double> features = Linalg.matrix(featureData);
        IVector<Double> labels = Linalg.vector(labelData);

        var lr = ML.reg.linear(0.0, 0.0);
        lr.fit(features, labels);
        var result = lr.getResult();

        System.out.println("权重 = " + result.getWeights());
        System.out.println("损失 = " + result.getLoss());
        System.out.println("R² = " + result.getR2Score());

        IVector<Double> newFeatures = Linalg.vector(new double[]{2, 3, 4});
        double prediction = lr.predict(newFeatures);
        System.out.println("预测值 = " + prediction);
    }
}
```

## 示例

下面每个类都是可直接复制运行的完整程序。API 参见
[`../Machine-Learning.md`](../Machine-Learning.md)。

### 线性回归

#### 基本线性回归

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.reg.RegressionResult;

public class BasicLinearRegressionExample {
    public static void main(String[] args) {
        // 准备训练数据（Linalg 统一入口；线性回归对类型一致敏感，推荐 double 全链路）
        double[][] featureData = {
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
        };
        double[] labelData = {14, 32, 50};

        IMatrix<Double> features = Linalg.matrix(featureData);
        IVector<Double> labels = Linalg.vector(labelData);

        // 创建并训练模型
        var lr = ML.reg.linear(0.0, 0.0);
        lr.fit(features, labels);
        RegressionResult result = lr.getResult();

        // 权重、偏置、损失；训练集 R² 为结果属性
        IVector weights = result.getWeights();
        double loss = result.getLoss();
        double r2 = result.getR2Score();

        System.out.println("权重 = " + weights);
        System.out.println("损失 = " + loss);
        System.out.println("R² = " + r2);
        // 验证集 R²：lr.r2ScoreOn(X_val, y_val)（RereLinearRegression）

        // 预测新样本
        IVector<Double> newFeatures = Linalg.vector(new double[]{2, 3, 4});
        double prediction = lr.predict(newFeatures);
        System.out.println("预测值 = " + prediction);
    }
}
```

#### 带正则化的线性回归

`ML.reg.linear(λ₁, λ₂)` 会按两系数**自动推断** L1 / L2 / ElasticNet / 无正则类型（见主题指南
[`../Machine-Learning.md`](../Machine-Learning.md)）。**不存在** `setRegularizationType` 方法。
`getRegularizationDescription()` / `getLambda2()` 在 `RereLinearRegression` 上，
若需在构造后查看已配置的正则化类型可使用。

> **注意：** `fit()` 优化的是纯 MSE，**不会**施加
> L1 / L2 / ElasticNet 项。λ 值仅被存储并由
> `getRegularizationDescription()` 展示；仅在已弃用的
> `fitWithManualGradient()` 路径上生效。`fit()` 下任意 λ₁ / λ₂
> 训练出的权重相同。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class RegularizedLinearRegressionExample {
    public static void main(String[] args) {
        double[][] featureData = {
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
        };
        double[] labelData = {14, 32, 50};
        IMatrix<Double> features = Linalg.matrix(featureData);
        IVector<Double> labels = Linalg.vector(labelData);

        // L2（Ridge）：λ₁=0, λ₂>0（类型由两系数自动推断）
        var lr = ML.reg.linear(0.0, 0.1);

        lr.fit(features, labels);
        var result = lr.getResult();

        // getRegularizationDescription() / getLambda2() 在 RereLinearRegression 上
        System.out.println("最终损失 = " + result.getLoss());
    }
}
```

### 逻辑回归

正则化类型推断与 `RereLinearRegression` 一致（双正 → ElasticNet、仅 L1、仅 L2、无正则）。详见
[`../Machine-Learning.md`](../Machine-Learning.md)。
`getRegularizationDescription()` 在 `RereLogisticRegression` 上，报告已配置的正则化类型与参数；
`fit()` 本身不产生任何控制台输出。

> **已知限制：** `RereLogisticRegression.fit()` 当前不会设置
> `getResult()` / `getMetrics()`（返回 `null`）。推理请使用模型自身的
> `predict*` 方法；结果对象在 `fitWithManualGradient()` 路径上可用。

#### 基本二分类

```java
import java.util.Map;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class BasicBinaryClassificationExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] labelData = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        var lr = ML.clf.logisticRegression(0.0, 0.0);
        lr.fit(features, labelData);
        var result = lr.getResult();

        if (result != null) {
            // getWeights() / getBias() 在 LRResult 上
            System.out.println("损失 = " + result.getLoss());
        }

        // 预测新样本
        IVector<Float> newFeatures = Linalg.vector(new float[]{2.5f, 3.5f});
        String prediction = lr.predict(newFeatures);
        System.out.println("预测类别 = " + prediction);

        // 预测类别概率
        Map<String, Double> probs = lr.predictProb(newFeatures);
        System.out.println("类别概率 = " + probs);
    }
}
```

#### 多分类

```java
import java.util.Map;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class MulticlassClassificationExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9},
                {9, 10}, {10, 11}, {11, 12}, {12, 13}
        };
        String[] labelData = {"classA", "classA", "classA", "classA",
                "classB", "classB", "classB", "classB",
                "classC", "classC", "classC", "classC"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        var lr = ML.clf.logisticRegression(0.0, 0.0);
        lr.fit(features, labelData);

        // getModelTypeDescription() / getNumClasses() 在 RereLogisticRegression 上

        IVector<Float> newFeatures = Linalg.vector(new float[]{2.5f, 3.5f});
        String prediction = lr.predict(newFeatures);
        System.out.println("预测类别 = " + prediction);

        Map<String, Double> probs = lr.predictProb(newFeatures);
        System.out.println("类别概率 = " + probs);
    }
}
```

#### 带正则化的逻辑回归

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class RegularizedLogisticRegressionExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] labelData = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        // λ₁、λ₂ 均 > 0 → ElasticNet
        var lr = ML.clf.logisticRegression(0.01, 0.1);

        lr.fit(features, labelData);
        var result = lr.getResult();

        // getRegularizationDescription() 在 RereLogisticRegression 上
        if (result != null) {
            System.out.println("最终损失 = " + result.getLoss());
        }
    }
}
```

#### 批量预测

```java
import java.util.Arrays;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class BatchPredictionExample {
    public static void main(String[] args) {
        float[][] trainData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] trainLabels = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Float> trainFeatures = Linalg.matrix(trainData);

        var lr = ML.clf.logisticRegression(0.0, 0.0);
        lr.fit(trainFeatures, trainLabels);

        float[][] testData = {
                {1.5f, 2.5f}, {2.5f, 3.5f}, {3.5f, 4.5f}
        };
        IMatrix<Float> testFeatures = Linalg.matrix(testData);

        String[] predictions = lr.predictBatch(testFeatures);
        System.out.println("批量预测结果 = " + Arrays.toString(predictions));
    }
}
```

#### 模型评估

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class ModelEvaluationExample {
    public static void main(String[] args) {
        float[][] trainData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] trainLabels = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Float> trainFeatures = Linalg.matrix(trainData);

        var lr = ML.clf.logisticRegression(0.0, 0.0);
        lr.fit(trainFeatures, trainLabels);

        float[][] testData = {
                {1.5f, 2.5f}, {2.5f, 3.5f}, {3.5f, 4.5f}, {4.5f, 5.5f}
        };
        String[] testLabels = {"positive", "positive", "negative", "negative"};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);

        String[] testPredictions = lr.predictBatch(testFeatures);

        int correct = 0;
        for (int i = 0; i < testLabels.length; i++) {
            if (testPredictions[i].equals(testLabels[i])) {
                correct++;
            }
        }
        double accuracy = (double) correct / testLabels.length;
        System.out.println("测试准确率 = " + accuracy);

        System.out.println("详细预测结果：");
        for (int i = 0; i < testLabels.length; i++) {
            System.out.println("样本 " + i + "：真实=" + testLabels[i]
                    + "，预测=" + testPredictions[i]
                    + "，正确=" + (testLabels[i].equals(testPredictions[i])));
        }
    }
}
```

#### 高级配置

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.lr.RereLogisticRegression;

public class AdvancedConfigurationExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] labelData = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        RereLogisticRegression lr = (RereLogisticRegression) ML.clf.logisticRegression(0.0, 0.0);
        lr.setLearningRate(0.01);
        lr.setMaxIterations(1000);
        lr.setTolerance(1e-6);
        lr.setRegularization(0.01, 0.1); // L1=0.01, L2=0.1

        lr.fit(features, labelData);

        System.out.println("模型配置：");
        System.out.println("学习率 = " + lr.getLearningRate());
        System.out.println("最大迭代次数 = " + lr.getMaxIterations());
        System.out.println("收敛阈值 = " + lr.getTolerance());
        System.out.println("正则化 = " + lr.getRegularizationDescription());
        var result = lr.getResult();
        if (result != null) {
            System.out.println("最终损失 = " + result.getLoss());
        }
    }
}
```

#### 交叉验证

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.metric.CrossValidation;

public class CrossValidationExample {
    public static void main(String[] args) {
        double[][] featureData = {
                {1, 2}, {2, 3}, {3, 4}, {4, 5},
                {5, 6}, {6, 7}, {7, 8}, {8, 9}
        };
        String[] labelData = {"positive", "positive", "positive", "positive",
                "negative", "negative", "negative", "negative"};

        IMatrix<Double> features = Linalg.matrix(featureData);

        var lr = ML.clf.logisticRegression(0.0, 0.0);

        var cvResult = CrossValidation.kFoldCrossValidation(lr, features, labelData, 5);

        System.out.println("交叉验证结果 = " + cvResult);
        System.out.println("平均准确率 = " + cvResult.getMeanAccuracy());
        System.out.println("准确率标准差 = " + cvResult.getStdAccuracy());
    }
}
```

### 随机森林

#### 基本随机森林分类

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

import java.util.Arrays;

public class BasicRandomForestExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12},
                {2, 3, 4}, {5, 6, 7}, {8, 9, 10}, {11, 12, 13},
                {3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {12, 13, 14}
        };
        String[] labelData = {"A", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        var rf = ML.clf.randomForest();
        rf.fit(features, labelData);
        var result = rf.getResult();

        // getOobScore() 在 RandomForestResult 上
        System.out.println("特征重要性 = " + result.getFeatureImportance());

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = rf.predict(newFeatures);
        System.out.println("预测类别 = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = rf.predictBatch(testFeatures);
        System.out.println("批量预测结果 = " + Arrays.toString(predictions));
    }
}
```

#### 配置随机森林参数

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.tree.RereRandomForest;
import com.yishape.lab.math.ml.clf.tree.RFTree;

public class ConfiguredRandomForestExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3, 4}, {4, 5, 6, 7}, {7, 8, 9, 10}, {10, 11, 12, 13},
                {2, 3, 4, 5}, {5, 6, 7, 8}, {8, 9, 10, 11}, {11, 12, 13, 14}
        };
        String[] labelData = {"classA", "classA", "classB", "classB",
                "classA", "classA", "classB", "classB"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        RereRandomForest rf = (RereRandomForest) ML.clf.randomForest();
        rf.setnEstimators(100);
        rf.setMaxDepth(10);
        rf.setMinSamplesSplit(2);
        rf.setCriterion(RFTree.SplitCriterion.GINI);
        rf.setMaxFeatures(-1); // -1 表示 sqrt(n_features)
        rf.setBootstrap(true);

        rf.fit(features, labelData);
        var result = rf.getResult();

        System.out.println("模型配置：");
        System.out.println("树的数量 = " + rf.getnEstimators());
        System.out.println("最大深度 = " + rf.getMaxDepth());
        System.out.println("分裂准则 = " + rf.getCriterion());
        System.out.println("Bootstrap 采样 = " + rf.isBootstrap());

        System.out.println("袋外分数 = " + result.getOobScore());
        System.out.println("特征重要性 = " + result.getFeatureImportance());
    }
}
```

#### 随机森林特征重要性排序

```java
import java.util.Arrays;
import java.util.Comparator;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class RandomForestFeatureImportanceExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3, 4, 5}, {4, 5, 6, 7, 8}, {7, 8, 9, 10, 11}, {10, 11, 12, 13, 14},
                {2, 3, 4, 5, 6}, {5, 6, 7, 8, 9}, {8, 9, 10, 11, 12}, {11, 12, 13, 14, 15}
        };
        String[] labelData = {"positive", "positive", "negative", "negative",
                "positive", "positive", "negative", "negative"};
        String[] featureNames = {"f1", "f2", "f3", "f4", "f5"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        // setnEstimators(50) 在 RereRandomForest 上（此处使用默认树数量）
        var rf = ML.clf.randomForest();
        rf.fit(features, labelData);
        var result = rf.getResult();

        IVector importance = result.getFeatureImportance();

        // 按重要性降序排列特征索引
        Integer[] sortedIndices = new Integer[importance.size()];
        for (int i = 0; i < sortedIndices.length; i++) {
            sortedIndices[i] = i;
        }
        Arrays.sort(sortedIndices, Comparator.comparingDouble(
                (Integer idx) -> importance.get(idx)).reversed());

        System.out.println("特征重要性排序：");
        for (int i = 0; i < sortedIndices.length; i++) {
            int featureIndex = sortedIndices[i];
            double importanceValue = importance.get(featureIndex);
            System.out.println((i + 1) + ". " + featureNames[featureIndex]
                    + ": " + String.format("%.4f", importanceValue));
        }

        int topK = 3;
        Integer[] topFeatures = Arrays.copyOf(sortedIndices, topK);
        System.out.println("前 " + topK + " 个最重要特征 = " + Arrays.toString(topFeatures));
    }
}
```

### XGBoost

#### 基本 XGBoost 分类

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

import java.util.Arrays;

public class BasicXGBoostExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12},
                {2, 3, 4}, {5, 6, 7}, {8, 9, 10}, {11, 12, 13},
                {3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {12, 13, 14}
        };
        String[] labelData = {"A", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        var xgb = ML.clf.xGboost();
        xgb.fit(features, labelData);
        var result = xgb.getResult();

        System.out.println("特征重要性 = " + result.getFeatureImportance());
        // getTrainLossHistory() 在 RereXGboost 上

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = xgb.predict(newFeatures);
        System.out.println("预测类别 = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = xgb.predictBatch(testFeatures);
        System.out.println("批量预测结果 = " + Arrays.toString(predictions));
    }
}
```

#### 配置 XGBoost 参数

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.tree.RereXGboost;

import java.util.List;

public class ConfiguredXGBoostExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3, 4}, {4, 5, 6, 7}, {7, 8, 9, 10}, {10, 11, 12, 13},
                {2, 3, 4, 5}, {5, 6, 7, 8}, {8, 9, 10, 11}, {11, 12, 13, 14}
        };
        String[] labelData = {"classA", "classA", "classB", "classB",
                "classA", "classA", "classB", "classB"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
        xgb.setLearningRate(0.1);
        xgb.setNEstimators(100);
        xgb.setMaxDepth(6);
        xgb.setAlpha(0.0);  // L1 正则化
        xgb.setLambda(1.0); // L2 正则化
        xgb.setEarlyStoppingRounds(10);
        xgb.setValidationFraction(0.1);

        xgb.fit(features, labelData);

        System.out.println("模型配置：");
        System.out.println("学习率 = " + xgb.getLearningRate());
        System.out.println("树的数量 = " + xgb.getNEstimators());
        System.out.println("最大深度 = " + xgb.getMaxDepth());
        System.out.println("L1（alpha） = " + xgb.getAlpha());
        System.out.println("L2（lambda） = " + xgb.getLambda());

        List<Float> trainLoss = xgb.getTrainLossHistory();
        List<Float> validLoss = xgb.getValidationLossHistory();
        System.out.println("训练轮数 = " + trainLoss.size());
        System.out.println("最终训练损失 = " + trainLoss.get(trainLoss.size() - 1));
        if (!validLoss.isEmpty()) {
            System.out.println("最终验证损失 = " + validLoss.get(validLoss.size() - 1));
        }
    }
}
```

#### XGBoost 早停

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.tree.RereXGboost;

import java.util.List;

public class XGBoostEarlyStoppingExample {
    public static void main(String[] args) {
        float[][] featureData = new float[100][5];
        String[] labelData = new String[100];

        for (int i = 0; i < 100; i++) {
            for (int j = 0; j < 5; j++) {
                featureData[i][j] = (float) (Math.random() * 10);
            }
            labelData[i] = (i % 2 == 0) ? "positive" : "negative";
        }

        IMatrix<Float> features = Linalg.matrix(featureData);

        RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
        xgb.setNEstimators(200); // 设置较大的树数量
        xgb.setLearningRate(0.1);
        xgb.setValidationFraction(0.2); // 20% 数据用于验证
        xgb.setEarlyStoppingRounds(10); // 10 轮无改善则停止

        xgb.fit(features, labelData);

        List<Float> trainLoss = xgb.getTrainLossHistory();
        List<Float> validLoss = xgb.getValidationLossHistory();

        System.out.println("实际训练轮数 = " + trainLoss.size());
        System.out.println("是否早停 = " + (trainLoss.size() < 200));

        System.out.println("损失变化：");
        int show = Math.min(10, Math.min(trainLoss.size(), validLoss.size()));
        for (int i = 0; i < show; i++) {
            System.out.println("轮次 " + (i + 1)
                    + " - 训练损失: " + String.format("%.4f", trainLoss.get(i))
                    + " - 验证损失: " + String.format("%.4f", validLoss.get(i)));
        }

        IVector importance = xgb.getResult().getFeatureImportance();
        System.out.println("特征重要性 = " + importance);
    }
}
```

### 集成分类器

#### 基本集成分类

`EnsembleClassifier.getResult()` 返回嵌套的
`EnsembleClassifier.EnsembleResult`，其分类器准确率和策略为公共字段。
模型本身提供 `getClassifierWeights()` 和 `getStrategy()`。`classifierAccuracies`
虽是公共字段，但 `fit()` 后为 `null`——当前实现不计算各基分类器准确率。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;

import java.util.Arrays;
import java.util.Map;

public class BasicEnsembleExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {10, 11, 12},
                {2, 3, 4}, {5, 6, 7}, {8, 9, 10}, {11, 12, 13},
                {3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {12, 13, 14}
        };
        String[] labelData = {"A", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        EnsembleClassifier ensemble = new EnsembleClassifier(
                EnsembleClassifier.EnsembleStrategy.WEIGHTED_VOTING, 42L);

        ensemble.fit(features, labelData);

        Map<String, Double> accuracies = ensemble.getResult().classifierAccuracies;
        IVector weights = ensemble.getClassifierWeights();

        System.out.println("分类器准确率 = " + accuracies);
        System.out.println("分类器权重 = " + weights);

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = ensemble.predict(newFeatures);
        System.out.println("预测类别 = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = ensemble.predictBatch(testFeatures);
        System.out.println("批量预测结果 = " + Arrays.toString(predictions));
    }
}
```

#### 比较集成策略

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;

public class EnsembleStrategyComparisonExample {
    public static void main(String[] args) {
        float[][] featureData = {
                {1, 2, 3, 4}, {4, 5, 6, 7}, {7, 8, 9, 10}, {10, 11, 12, 13},
                {2, 3, 4, 5}, {5, 6, 7, 8}, {8, 9, 10, 11}, {11, 12, 13, 14},
                {3, 4, 5, 6}, {6, 7, 8, 9}, {9, 10, 11, 12}, {12, 13, 14, 15}
        };
        String[] labelData = {"A", "A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B"};

        IMatrix<Float> features = Linalg.matrix(featureData);

        EnsembleClassifier.EnsembleStrategy[] strategies = {
                EnsembleClassifier.EnsembleStrategy.VOTING,
                EnsembleClassifier.EnsembleStrategy.WEIGHTED_VOTING,
                EnsembleClassifier.EnsembleStrategy.STACKING
        };

        for (EnsembleClassifier.EnsembleStrategy strategy : strategies) {
            System.out.println("=== " + strategy + " ===");

            EnsembleClassifier ensemble = new EnsembleClassifier(strategy, 42L);
            ensemble.fit(features, labelData);

            System.out.println("集成策略 = " + ensemble.getStrategy());
            System.out.println("分类器准确率 = "
                    + ensemble.getResult().classifierAccuracies);

            if (strategy != EnsembleClassifier.EnsembleStrategy.VOTING) {
                System.out.println("分类器权重 = " + ensemble.getClassifierWeights());
            }

            IVector<Float> testFeatures = Linalg.vector(new float[]{5, 6, 7, 8});
            String prediction = ensemble.predict(testFeatures);
            System.out.println("预测结果 = " + prediction);
        }
    }
}
```

#### 自定义初始权重的集成

`EnsembleClassifier(EnsembleStrategy, double[], long)` 构造函数可设置初始分类器权重。
仅 `WEIGHTED_VOTING` 会在 `fit()` 中覆盖权重（验证集重估
`adjustWeightsByValidation`）；`STACKING` 按构造函数给定的权重原样使用。
用 `getClassifierWeights()` 读取权重。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;

import java.util.Map;

public class EnsembleWeightExample {
    public static void main(String[] args) {
        float[][] featureData = new float[50][4];
        String[] labelData = new String[50];

        for (int i = 0; i < 50; i++) {
            for (int j = 0; j < 4; j++) {
                featureData[i][j] = (float) (Math.random() * 10);
            }
            labelData[i] = (i % 3 == 0) ? "classA"
                    : (i % 3 == 1) ? "classB" : "classC";
        }

        IMatrix<Float> features = Linalg.matrix(featureData);

        // 初始分类器权重：RF、LR、XGB
        EnsembleClassifier ensemble = new EnsembleClassifier(
                EnsembleClassifier.EnsembleStrategy.WEIGHTED_VOTING,
                new double[]{0.4, 0.3, 0.3}, 42L);

        System.out.println("初始权重 = " + ensemble.getClassifierWeights());

        ensemble.fit(features, labelData);

        System.out.println("优化后权重 = " + ensemble.getClassifierWeights());
        Map<String, Double> accuracies = ensemble.getResult().classifierAccuracies;
        System.out.println("分类器准确率 = " + accuracies);
    }
}
```

### 聚类

#### K-Means++ 聚类

```java
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clu.ClusteringMetrics;

public class KMeansExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0}, {1.5, 1.8}, {5.0, 8.0}, {8.0, 8.0},
                {1.0, 0.6}, {9.0, 11.0}, {8.0, 2.0}, {10.0, 2.0}
        };

        IMatrix<Double> dataMatrix = Linalg.matrix(data);

        // 构建行向量列表供质量评估使用（基于列表的 API）
        List<IVector<Double>> points = new ArrayList<>();
        for (int i = 0; i < dataMatrix.getRowNum(); i++) {
            points.add(dataMatrix.getRow(i));
        }

        var kmeans = ML.clu.kMeans();
        kmeans.setParameters(Map.of("numClusters", 3));
        kmeans.fit(dataMatrix);

        int[] labels = kmeans.getLabels();
        List<IVector<Double>> centers = kmeans.getClusterCenters();

        System.out.println("聚类标签 = " + java.util.Arrays.toString(labels));
        System.out.println("聚类中心数量 = " + centers.size());
        System.out.println("是否收敛 = " + kmeans.isConverged());
        System.out.println("迭代次数 = " + kmeans.getIterations());

        ClusteringMetrics metrics = kmeans.evaluateQuality(points);
        System.out.println("轮廓系数 = " + metrics.getSilhouetteScore());
        System.out.println("惯性 = " + metrics.getInertia());
    }
}
```

#### 高斯混合模型聚类

```java
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clu.GMMClustering;

public class GMMExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0}, {1.5, 1.8}, {5.0, 8.0}, {8.0, 8.0},
                {1.0, 0.6}, {9.0, 11.0}, {8.0, 2.0}, {10.0, 2.0}
        };

        IMatrix<Double> dataMatrix = Linalg.matrix(data);

        List<IVector<Double>> points = new ArrayList<>();
        for (int i = 0; i < dataMatrix.getRowNum(); i++) {
            points.add(dataMatrix.getRow(i));
        }

        // GMMClustering 提供 computePosteriorProbabilities / sample
        GMMClustering gmm = new GMMClustering();
        gmm.setParameters(Map.of(
                "numClusters", 3,
                "maxIterations", 100,
                "tolerance", 1e-6,
                "verbose", true
        ));

        gmm.fit(dataMatrix);

        int[] labels = gmm.getLabels();
        List<IVector<Double>> centers = gmm.getClusterCenters();

        System.out.println("聚类标签 = " + java.util.Arrays.toString(labels));
        System.out.println("聚类中心数量 = " + centers.size());

        List<IVector<Double>> posteriors = gmm.computePosteriorProbabilities(points);
        System.out.println("后验概率矩阵大小 = "
                + posteriors.size() + " x " + posteriors.get(0).size());

        double logLikelihood = gmm.computeLogLikelihood(points);
        System.out.println("对数似然 = " + logLikelihood);

        List<IVector<Double>> samples = gmm.sample(10);
        System.out.println("采样数据点数量 = " + samples.size());
    }
}
```

### 降维

#### PCA

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class PCAExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0, 3.0, 4.0, 5.0},
                {2.0, 3.0, 4.0, 5.0, 6.0},
                {3.0, 4.0, 5.0, 6.0, 7.0},
                {4.0, 5.0, 6.0, 7.0, 8.0},
                {5.0, 6.0, 7.0, 8.0, 9.0}
        };

        IMatrix<Double> originalData = Linalg.matrix(data);
        System.out.println("原始数据维度 = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        var pca = ML.dr.pca(2);
        IMatrix<Double> reducedData = pca.fitTransform(originalData);
        System.out.println("降维后数据维度 = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("降维后的数据：");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("样本 " + i + ": ["
                    + reducedData.get(i, 0) + ", " + reducedData.get(i, 1) + "]");
        }
    }
}
```

#### SVD

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class SVDExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0, 3.0, 4.0},
                {5.0, 6.0, 7.0, 8.0},
                {9.0, 10.0, 11.0, 12.0}
        };

        IMatrix<Double> originalData = Linalg.matrix(data);
        System.out.println("原始数据维度 = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        var svd = ML.dr.svd(2);
        IMatrix<Double> reducedData = svd.fitTransform(originalData);
        System.out.println("降维后数据维度 = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("SVD 降维后的数据：");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("样本 " + i + ": ["
                    + reducedData.get(i, 0) + ", " + reducedData.get(i, 1) + "]");
        }
    }
}
```

#### t-SNE

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class TSNEExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
                {2.0, 3.0, 4.0, 5.0, 6.0, 7.0},
                {3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                {4.0, 5.0, 6.0, 7.0, 8.0, 9.0},
                {5.0, 6.0, 7.0, 8.0, 9.0, 10.0}
        };

        IMatrix<Double> originalData = Linalg.matrix(data);
        System.out.println("原始数据维度 = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        // 默认超参数（困惑度 30、学习率 200）。如需调参，
        // 可转型为 RereTSNE 并用 fromParams 传入全部必需键。
        var tsne = ML.dr.tsne(2);
        IMatrix<Double> reducedData = tsne.fitTransform(originalData);
        System.out.println("降维后数据维度 = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("t-SNE 降维后的数据：");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("样本 " + i + ": ["
                    + reducedData.get(i, 0) + ", " + reducedData.get(i, 1) + "]");
        }
    }
}
```

#### UMAP

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;

public class UMAPExample {
    public static void main(String[] args) {
        double[][] data = {
                {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0},
                {3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0},
                {4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0},
                {5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0}
        };

        IMatrix<Double> originalData = Linalg.matrix(data);
        System.out.println("原始数据维度 = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        // 默认超参数（nNeighbors 15、minDist 0.1）。如需调参，
        // 可转型为 RereUMAP 并用 fromParams 传入全部必需键。
        var umap = ML.dr.umap(2);
        IMatrix<Double> reducedData = umap.fitTransform(originalData);
        System.out.println("降维后数据维度 = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("UMAP 降维后的数据：");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("样本 " + i + ": ["
                    + reducedData.get(i, 0) + ", " + reducedData.get(i, 1) + "]");
        }
    }
}
```

## 总结

这些示例覆盖了 `ML` 门面从线性模型到集成、聚类和降维的用法。实际使用时：

1. **根据数据特点选择正则化方法**——注意 `RereLinearRegression.fit()`
   当前不会施加 L1/L2 惩罚
2. **使用交叉验证**评估模型性能
3. **注意数据预处理和特征工程**
4. **根据类别数量选择合适的模型类型**
5. **使用概率预测**获得更详细的信息
6. **为聚类问题选择合适的算法和参数**
7. **根据数据结构选择线性或非线性降维**
8. **用质量指标**（轮廓系数、惯性）验证聚类效果
9. **降维后的数据**可用于可视化或进一步的特征学习

---

**机器学习示例**——从理论到实践。

## 相关文档

- [`../Machine-Learning.md`](../Machine-Learning.md) — 机器学习 API 指南（分类、回归、聚类）
- [DataFrame-Examples.md](DataFrame-Examples.md) — 从 CSV 准备特征矩阵
- [Statistics-Examples.md](Statistics-Examples.md) — 分布与假设检验
- [../Statistics-Operations.md](../Statistics-Operations.md) — 统计 API 参考
- [../DataFrame-Operations.md](../DataFrame-Operations.md) — 数据框 API 参考
