# Machine Learning Examples

**English** | [简体中文](../../zh/examples/Machine-Learning-Examples.md)

Runnable examples for the `ML` facade classifiers, regressors, clusterers and
dimensionality-reduction transforms in `com.yishape.lab.math.ml`.

## Table of Contents

- [Quick Start](#quick-start)
- [Examples](#examples)
  - [Linear Regression](#linear-regression)
  - [Logistic Regression](#logistic-regression)
  - [Random Forest](#random-forest)
  - [XGBoost](#xgboost)
  - [Ensemble Classifier](#ensemble-classifier)
  - [Clustering](#clustering)
  - [Dimensionality Reduction](#dimensionality-reduction)
- [Summary](#summary)
- [See Also](#see-also)

## Quick Start

The smallest complete example — train a linear regressor on three points and
read the fitted weights:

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

        System.out.println("weights = " + result.getWeights());
        System.out.println("loss = " + result.getLoss());
        System.out.println("R2 = " + result.getR2Score());

        IVector<Double> newFeatures = Linalg.vector(new double[]{2, 3, 4});
        double prediction = lr.predict(newFeatures);
        System.out.println("prediction = " + prediction);
    }
}
```

## Examples

Each class below is a complete program you can copy and run. For the API
reference, see [`../Machine-Learning.md`](../Machine-Learning.md).

### Linear Regression

#### Basic Linear Regression

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.reg.RegressionResult;

public class BasicLinearRegressionExample {
    public static void main(String[] args) {
        // Prepare training data (Linalg is the unified entry point;
        // linear regression is type-sensitive — prefer a double pipeline)
        double[][] featureData = {
                {1, 2, 3},
                {4, 5, 6},
                {7, 8, 9}
        };
        double[] labelData = {14, 32, 50};

        IMatrix<Double> features = Linalg.matrix(featureData);
        IVector<Double> labels = Linalg.vector(labelData);

        // Create and train model
        var lr = ML.reg.linear(0.0, 0.0);
        lr.fit(features, labels);
        RegressionResult result = lr.getResult();

        // Weights, bias, loss; training-set R2 is a property of the result
        IVector weights = result.getWeights();
        double loss = result.getLoss();
        double r2 = result.getR2Score();

        System.out.println("weights = " + weights);
        System.out.println("loss = " + loss);
        System.out.println("R2 = " + r2);
        // Hold-out R2: lr.r2ScoreOn(X_val, y_val)  (RereLinearRegression)

        // Predict a new sample
        IVector<Double> newFeatures = Linalg.vector(new double[]{2, 3, 4});
        double prediction = lr.predict(newFeatures);
        System.out.println("prediction = " + prediction);
    }
}
```

#### Linear Regression with Regularization

`ML.reg.linear(lambda1, lambda2)` infers the L1 / L2 / ElasticNet / none
type from the two coefficients (see the topic guide
[`../Machine-Learning.md`](../Machine-Learning.md)). There is **no**
`setRegularizationType` method. `getRegularizationDescription()` /
`getLambda2()` live on `RereLinearRegression` if you need to inspect the
configured type after construction.

> **Note:** `fit()` optimizes plain MSE and does **not**
> apply the L1 / L2 / ElasticNet term. The lambda values are stored and shown
> by `getRegularizationDescription()`; they take effect only on the deprecated
> `fitWithManualGradient()` path. Trained weights are identical for any
> lambda1 / lambda2 under `fit()`.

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

        // L2 (Ridge): lambda1=0, lambda2>0 (type inferred from the two coefficients)
        var lr = ML.reg.linear(0.0, 0.1);

        lr.fit(features, labels);
        var result = lr.getResult();

        // getRegularizationDescription() / getLambda2() live on RereLinearRegression
        System.out.println("final loss = " + result.getLoss());
    }
}
```

### Logistic Regression

Regularization type inference matches `RereLinearRegression` (both positive →
ElasticNet, L1-only, L2-only, none). See
[`../Machine-Learning.md`](../Machine-Learning.md).
`getRegularizationDescription()` lives on `RereLogisticRegression` and reports
the configured regularization type and parameters; `fit()` itself produces no
console output.

> **Known limitation:** `RereLogisticRegression.fit()` currently leaves
> `getResult()` / `getMetrics()` returning `null`. Use the model's own
> `predict*` methods for inference; result-object access is available on the
> `fitWithManualGradient()` path.

#### Basic Binary Classification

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
            // getWeights() / getBias() live on LRResult
            System.out.println("loss = " + result.getLoss());
        }

        // Predict a new sample
        IVector<Float> newFeatures = Linalg.vector(new float[]{2.5f, 3.5f});
        String prediction = lr.predict(newFeatures);
        System.out.println("predicted class = " + prediction);

        // Predict class probabilities
        Map<String, Double> probs = lr.predictProb(newFeatures);
        System.out.println("class probabilities = " + probs);
    }
}
```

#### Multiclass Classification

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

        // getModelTypeDescription() / getNumClasses() live on RereLogisticRegression

        IVector<Float> newFeatures = Linalg.vector(new float[]{2.5f, 3.5f});
        String prediction = lr.predict(newFeatures);
        System.out.println("predicted class = " + prediction);

        Map<String, Double> probs = lr.predictProb(newFeatures);
        System.out.println("class probabilities = " + probs);
    }
}
```

#### Logistic Regression with Regularization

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

        // both > 0 -> ElasticNet
        var lr = ML.clf.logisticRegression(0.01, 0.1);

        lr.fit(features, labelData);
        var result = lr.getResult();

        // getRegularizationDescription() lives on RereLogisticRegression
        if (result != null) {
            System.out.println("final loss = " + result.getLoss());
        }
    }
}
```

#### Batch Prediction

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
        System.out.println("batch predictions = " + Arrays.toString(predictions));
    }
}
```

#### Model Evaluation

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
        System.out.println("test accuracy = " + accuracy);

        System.out.println("detailed predictions:");
        for (int i = 0; i < testLabels.length; i++) {
            System.out.println("sample " + i + ": true=" + testLabels[i]
                    + ", predicted=" + testPredictions[i]
                    + ", correct=" + (testLabels[i].equals(testPredictions[i])));
        }
    }
}
```

#### Advanced Configuration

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

        System.out.println("model configuration:");
        System.out.println("learning rate = " + lr.getLearningRate());
        System.out.println("max iterations = " + lr.getMaxIterations());
        System.out.println("tolerance = " + lr.getTolerance());
        System.out.println("regularization = " + lr.getRegularizationDescription());
        var result = lr.getResult();
        if (result != null) {
            System.out.println("final loss = " + result.getLoss());
        }
    }
}
```

#### Cross Validation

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

        System.out.println("cross-validation result = " + cvResult);
        System.out.println("mean accuracy = " + cvResult.getMeanAccuracy());
        System.out.println("accuracy std = " + cvResult.getStdAccuracy());
    }
}
```

### Random Forest

#### Basic Random Forest Classification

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

        // getOobScore() lives on RandomForestResult
        System.out.println("feature importance = " + result.getFeatureImportance());

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = rf.predict(newFeatures);
        System.out.println("predicted class = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = rf.predictBatch(testFeatures);
        System.out.println("batch predictions = " + Arrays.toString(predictions));
    }
}
```

#### Configure Random Forest Parameters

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
        rf.setMaxFeatures(-1); // -1 means sqrt(n_features)
        rf.setBootstrap(true);

        rf.fit(features, labelData);
        var result = rf.getResult();

        System.out.println("model configuration:");
        System.out.println("num trees = " + rf.getnEstimators());
        System.out.println("max depth = " + rf.getMaxDepth());
        System.out.println("split criterion = " + rf.getCriterion());
        System.out.println("bootstrap = " + rf.isBootstrap());

        System.out.println("OOB score = " + result.getOobScore());
        System.out.println("feature importance = " + result.getFeatureImportance());
    }
}
```

#### Random Forest Feature Importance Ranking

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

        // setnEstimators(50) lives on RereRandomForest (default tree count used here)
        var rf = ML.clf.randomForest();
        rf.fit(features, labelData);
        var result = rf.getResult();

        IVector importance = result.getFeatureImportance();

        // Rank feature indices by importance, descending
        Integer[] sortedIndices = new Integer[importance.size()];
        for (int i = 0; i < sortedIndices.length; i++) {
            sortedIndices[i] = i;
        }
        Arrays.sort(sortedIndices, Comparator.comparingDouble(
                (Integer idx) -> importance.get(idx)).reversed());

        System.out.println("feature importance ranking:");
        for (int i = 0; i < sortedIndices.length; i++) {
            int featureIndex = sortedIndices[i];
            double importanceValue = importance.get(featureIndex);
            System.out.println((i + 1) + ". " + featureNames[featureIndex]
                    + ": " + String.format("%.4f", importanceValue));
        }

        int topK = 3;
        Integer[] topFeatures = Arrays.copyOf(sortedIndices, topK);
        System.out.println("top " + topK + " features = " + Arrays.toString(topFeatures));
    }
}
```

### XGBoost

#### Basic XGBoost Classification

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

        System.out.println("feature importance = " + result.getFeatureImportance());
        // getTrainLossHistory() lives on RereXGboost

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = xgb.predict(newFeatures);
        System.out.println("predicted class = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = xgb.predictBatch(testFeatures);
        System.out.println("batch predictions = " + Arrays.toString(predictions));
    }
}
```

#### Configure XGBoost Parameters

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
        xgb.setAlpha(0.0);  // L1 regularization
        xgb.setLambda(1.0); // L2 regularization
        xgb.setEarlyStoppingRounds(10);
        xgb.setValidationFraction(0.1);

        xgb.fit(features, labelData);

        System.out.println("model configuration:");
        System.out.println("learning rate = " + xgb.getLearningRate());
        System.out.println("num trees = " + xgb.getNEstimators());
        System.out.println("max depth = " + xgb.getMaxDepth());
        System.out.println("L1 (alpha) = " + xgb.getAlpha());
        System.out.println("L2 (lambda) = " + xgb.getLambda());

        List<Float> trainLoss = xgb.getTrainLossHistory();
        List<Float> validLoss = xgb.getValidationLossHistory();
        System.out.println("training rounds = " + trainLoss.size());
        System.out.println("final training loss = " + trainLoss.get(trainLoss.size() - 1));
        if (!validLoss.isEmpty()) {
            System.out.println("final validation loss = " + validLoss.get(validLoss.size() - 1));
        }
    }
}
```

#### XGBoost Early Stopping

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
        xgb.setNEstimators(200); // generous tree budget
        xgb.setLearningRate(0.1);
        xgb.setValidationFraction(0.2); // 20% held out for validation
        xgb.setEarlyStoppingRounds(10); // stop after 10 rounds without improvement

        xgb.fit(features, labelData);

        List<Float> trainLoss = xgb.getTrainLossHistory();
        List<Float> validLoss = xgb.getValidationLossHistory();

        System.out.println("actual training rounds = " + trainLoss.size());
        System.out.println("early stopped = " + (trainLoss.size() < 200));

        System.out.println("loss trace:");
        int show = Math.min(10, Math.min(trainLoss.size(), validLoss.size()));
        for (int i = 0; i < show; i++) {
            System.out.println("round " + (i + 1)
                    + " - train loss: " + String.format("%.4f", trainLoss.get(i))
                    + " - valid loss: " + String.format("%.4f", validLoss.get(i)));
        }

        IVector importance = xgb.getResult().getFeatureImportance();
        System.out.println("feature importance = " + importance);
    }
}
```

### Ensemble Classifier

#### Basic Ensemble Classification

`EnsembleClassifier.getResult()` returns the nested
`EnsembleClassifier.EnsembleResult`, whose classifier accuracies and strategy
are public fields. The model itself exposes `getClassifierWeights()` and
`getStrategy()`. `classifierAccuracies` is a public field but is `null` after
`fit()` — per-base accuracies are not computed in the current implementation.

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

        System.out.println("classifier accuracies = " + accuracies);
        System.out.println("classifier weights = " + weights);

        IVector<Float> newFeatures = Linalg.vector(new float[]{3, 4, 5});
        String prediction = ensemble.predict(newFeatures);
        System.out.println("predicted class = " + prediction);

        float[][] testData = {{2, 3, 4}, {8, 9, 10}};
        IMatrix<Float> testFeatures = Linalg.matrix(testData);
        String[] predictions = ensemble.predictBatch(testFeatures);
        System.out.println("batch predictions = " + Arrays.toString(predictions));
    }
}
```

#### Compare Ensemble Strategies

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

            System.out.println("ensemble strategy = " + ensemble.getStrategy());
            System.out.println("classifier accuracies = "
                    + ensemble.getResult().classifierAccuracies);

            if (strategy != EnsembleClassifier.EnsembleStrategy.VOTING) {
                System.out.println("classifier weights = " + ensemble.getClassifierWeights());
            }

            IVector<Float> testFeatures = Linalg.vector(new float[]{5, 6, 7, 8});
            String prediction = ensemble.predict(testFeatures);
            System.out.println("prediction = " + prediction);
        }
    }
}
```

#### Ensemble with Custom Initial Weights

The `EnsembleClassifier(EnsembleStrategy, double[], long)` constructor sets
initial classifier weights. Only `WEIGHTED_VOTING` overwrites them in `fit()`
(validation-split re-estimation via `adjustWeightsByValidation`); `STACKING`
keeps the constructor-supplied weights as given. Read the values with
`getClassifierWeights()`.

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

        // Initial classifier weights: RF, LR, XGB
        EnsembleClassifier ensemble = new EnsembleClassifier(
                EnsembleClassifier.EnsembleStrategy.WEIGHTED_VOTING,
                new double[]{0.4, 0.3, 0.3}, 42L);

        System.out.println("initial weights = " + ensemble.getClassifierWeights());

        ensemble.fit(features, labelData);

        System.out.println("optimized weights = " + ensemble.getClassifierWeights());
        Map<String, Double> accuracies = ensemble.getResult().classifierAccuracies;
        System.out.println("classifier accuracies = " + accuracies);
    }
}
```

### Clustering

#### K-Means++ Clustering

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

        // Build a row list for quality metrics (list-based API)
        List<IVector<Double>> points = new ArrayList<>();
        for (int i = 0; i < dataMatrix.getRowNum(); i++) {
            points.add(dataMatrix.getRow(i));
        }

        var kmeans = ML.clu.kMeans();
        kmeans.setParameters(Map.of("numClusters", 3));
        kmeans.fit(dataMatrix);

        int[] labels = kmeans.getLabels();
        List<IVector<Double>> centers = kmeans.getClusterCenters();

        System.out.println("cluster labels = " + java.util.Arrays.toString(labels));
        System.out.println("num centers = " + centers.size());
        System.out.println("converged = " + kmeans.isConverged());
        System.out.println("iterations = " + kmeans.getIterations());

        ClusteringMetrics metrics = kmeans.evaluateQuality(points);
        System.out.println("silhouette score = " + metrics.getSilhouetteScore());
        System.out.println("inertia = " + metrics.getInertia());
    }
}
```

#### Gaussian Mixture Model Clustering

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

        // GMMClustering exposes computePosteriorProbabilities / sample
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

        System.out.println("cluster labels = " + java.util.Arrays.toString(labels));
        System.out.println("num centers = " + centers.size());

        List<IVector<Double>> posteriors = gmm.computePosteriorProbabilities(points);
        System.out.println("posterior matrix size = "
                + posteriors.size() + " x " + posteriors.get(0).size());

        double logLikelihood = gmm.computeLogLikelihood(points);
        System.out.println("log-likelihood = " + logLikelihood);

        List<IVector<Double>> samples = gmm.sample(10);
        System.out.println("num samples = " + samples.size());
    }
}
```

### Dimensionality Reduction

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
        System.out.println("original shape = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        var pca = ML.dr.pca(2);
        IMatrix<Double> reducedData = pca.fitTransform(originalData);
        System.out.println("reduced shape = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("reduced data:");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("sample " + i + ": ["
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
        System.out.println("original shape = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        var svd = ML.dr.svd(2);
        IMatrix<Double> reducedData = svd.fitTransform(originalData);
        System.out.println("reduced shape = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("SVD-reduced data:");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("sample " + i + ": ["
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
        System.out.println("original shape = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        // Default hyper-parameters (perplexity 30, lr 200). For tuning,
        // cast to RereTSNE and use fromParams with all required keys.
        var tsne = ML.dr.tsne(2);
        IMatrix<Double> reducedData = tsne.fitTransform(originalData);
        System.out.println("reduced shape = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("t-SNE-reduced data:");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("sample " + i + ": ["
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
        System.out.println("original shape = "
                + originalData.getRowNum() + " x " + originalData.getColNum());

        // Default hyper-parameters (nNeighbors 15, minDist 0.1). For tuning,
        // cast to RereUMAP and use fromParams with all required keys.
        var umap = ML.dr.umap(2);
        IMatrix<Double> reducedData = umap.fitTransform(originalData);
        System.out.println("reduced shape = "
                + reducedData.getRowNum() + " x " + reducedData.getColNum());

        System.out.println("UMAP-reduced data:");
        for (int i = 0; i < reducedData.getRowNum(); i++) {
            System.out.println("sample " + i + ": ["
                    + reducedData.get(i, 0) + ", " + reducedData.get(i, 1) + "]");
        }
    }
}
```

## Summary

These examples cover the `ML` facade from linear models to ensembles,
clustering, and dimensionality reduction. In real use:

1. **Choose regularization by data characteristics** — but note that
   `RereLinearRegression.fit()` does not yet apply L1/L2 penalties
2. **Use cross-validation** to evaluate model performance
3. **Preprocess and engineer features** before training
4. **Pick the right model type** for the number of classes
5. **Use probability prediction** for more detailed output
6. **Choose clustering algorithms and parameters** to match the data
7. **Pick linear or nonlinear reduction** based on data structure
8. **Validate clusters** with quality metrics (silhouette, inertia)
9. **Use reduced data** for visualization or further feature learning

---

**Machine learning examples** — from theory to practice.

## See Also

- [`../Machine-Learning.md`](../Machine-Learning.md) — Machine learning API guide (classifiers, regressors, clustering)
- [DataFrame-Examples.md](DataFrame-Examples.md) — preparing feature matrices from CSV
- [Statistics-Examples.md](Statistics-Examples.md) — distributions and hypothesis tests
- [../Statistics-Operations.md](../Statistics-Operations.md) — statistics API reference
- [../DataFrame-Operations.md](../DataFrame-Operations.md) — DataFrame API reference
