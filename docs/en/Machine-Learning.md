# Machine Learning Algorithms

**English** | [简体中文](../zh/Machine-Learning.md)

Classification, regression, clustering, and dimensionality reduction through
the `ML` facade in `com.yishape.lab.math.ml`.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Algorithm Selection Guide](#algorithm-selection-guide)
- [Algorithm List](#algorithm-list)
  - [Supervised Learning](#supervised-learning)
  - [Unsupervised Learning](#unsupervised-learning)
  - [Dimensionality Reduction](#dimensionality-reduction)
- [Linear Regression](#linear-regression)
- [Logistic Regression](#logistic-regression)
- [Random Forest](#random-forest)
- [XGBoost Classifier](#xgboost-classifier)
- [Ensemble Classifier](#ensemble-classifier)
- [Clustering Algorithms](#clustering-algorithms)
- [Dimensionality Reduction Algorithms](#dimensionality-reduction-algorithms)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The `com.yishape.lab.math.ml` package provides a complete machine learning
toolkit: supervised learning (regression and classification), unsupervised
learning (clustering), and dimensionality reduction. All entry points go
through the `ML` facade (`ML.clf`, `ML.reg`, `ML.clu`, `ML.dr`, `ML.dml`,
`ML.preproc`), so discovery is IDE-driven after typing `ML.`.

Factory methods return interface types (`IClassifier`, `IRegression`,
`IClustering`, `ITransform<Double>`). Concrete `Rere*` implementations expose
extra configuration; cast only when you need those methods.

## Quick Start

```java
import com.yishape.lab.math.data.DataFrame;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;

public class MachineLearningQuickStart {
    public static void main(String[] args) throws Exception {
        // Classification: Iris dataset
        var df = DataFrame.readCsv("datasets/iris.csv");
        // Features = all columns except the last one (4 numeric features)
        var features = df.sliceColumn(0, -1).toMatrix();
        // Labels = last column
        var labels = df.getColumn(df.cols() - 1).toStringArray();

        // Logistic regression (L1=0, L2=0 means no regularization)
        IClassifier clf = ML.clf.logisticRegression(0.0, 0.0);
        clf.fit(features, labels);

        var metrics = ML.clf.classificationMetrics(clf, features, labels);
        System.out.println("Train accuracy: " + metrics.getAccuracy());   // ≈0.987
        System.out.println("Macro F1: " + metrics.getMacroF1());          // ≈0.987

        // 3-fold cross-validation
        var cv = ML.clf.kFoldCrossValidation(clf, features, labels, 3);
        System.out.println("CV mean accuracy: " + cv.getMeanAccuracy());  // ≈0.973
        double[] ci = cv.getAccuracy95Percentile();
        System.out.println("CV 95% CI: [" + ci[0] + ", " + ci[1] + "]");  // ≈[0.942, 0.999]

        // Regression: Boston housing dataset
        var df2 = DataFrame.readCsv("datasets/boston_housing.csv");
        var Xreg = df2.sliceColumn(0, -1).toMatrix();
        var yreg = df2.getColumn(df2.cols() - 1).toVec();   // last column = price

        var lr = ML.reg.linear(0.0, 0.0);   // no regularization
        lr.fit(Xreg, yreg);
        var regResult = lr.getResult();
        System.out.println("R2: " + regResult.getR2Score());              // ≈0.716

        // Clustering: Iris features without labels
        var kmeans = ML.clu.kMeans(3);
        kmeans.fit(features);
        int cluster = kmeans.predict(features.getRow(0));
        System.out.println("First sample cluster: " + cluster);           // 0
    }
}
```

## Algorithm Selection Guide

Work through the tree top-down:

```
What kind of problem do you have?
│
├─ Labeled data → Supervised learning
│   │
│   ├─ Continuous labels (price, rating, temperature…) → Regression
│   │   └─ RereLinearRegression (Ridge / Lasso / ElasticNet)
│   │
│   └─ Class labels (spam, credit grade, image class…) → Classification
│       │
│       ├─ Binary (yes/no, spam/ham) → Logistic regression / SVM / XGBoost
│       │   └─ Start with ML.clf.logisticRegression(0.0, 0.0)
│       │
│       └─ Multiclass (Iris-setosa / versicolor / virginica) → Logistic / RandomForest / XGBoost
│           └─ Try ML.clf.logisticRegression(l1, l2) or ML.clf.randomForest()
│
├─ Unlabeled data → Unsupervised learning
│   │
│   ├─ Group the data (customer segments, image segments…) → Clustering
│   │   └─ K-Means++ (KMeansPlusPlus) or GMM (GMMClustering)
│   │
│   └─ Reduce feature dimension (visualization, denoising…) → Dimensionality reduction
│       └─ PCA (RerePCA) or t-SNE (RereTSNE)
│
└─ Find outliers → Anomaly detection (combine with GMM density estimates)
```

**Quick selection table**

| Your data | Recommended algorithm | Factory method |
|-----------|----------------------|----------------|
| Continuous value prediction | Linear regression | `ML.reg.linear(l1, l2)` |
| Binary classification (linear boundary) | Logistic regression | `ML.clf.logisticRegression(l1, l2)` |
| Multiclass / complex boundary | Random forest | `ML.clf.randomForest()` |
| Unlabeled grouping | K-Means++ | `ML.clu.kMeans(k)` |
| Probabilistic soft clustering | GMM | `ML.clu.gmm(k)` |
| Dimensionality reduction / denoising | PCA | `ML.dr.pca(nComponents)` |

## Algorithm List

### Supervised Learning

#### 1. Linear Regression
- **Class**: `RereLinearRegression`
- **Package**: `com.yishape.lab.math.ml.reg`
- **Function**: continuous-value prediction with L1 / L2 / ElasticNet regularization (settings stored; current `fit()` does not apply them)
- **Applications**: regression, feature-importance analysis

#### 2. Logistic Regression
- **Class**: `RereLogisticRegression`
- **Package**: `com.yishape.lab.math.ml.clf.lr`
- **Function**: binary and multiclass classification with probability estimates
- **Applications**: classification, probability prediction

#### 3. Random Forest
- **Class**: `RereRandomForest`
- **Package**: `com.yishape.lab.math.ml.clf.tree`
- **Function**: bagged ensemble of decision trees with random feature subsets
- **Applications**: classification, feature importance, out-of-bag evaluation

#### 4. XGBoost Classifier
- **Class**: `RereXGboost`
- **Package**: `com.yishape.lab.math.ml.clf.tree`
- **Function**: gradient-boosted decision trees for binary and multiclass problems
- **Applications**: high-accuracy classification, feature importance, model explanation

#### 5. Ensemble Classifier
- **Class**: `EnsembleClassifier`
- **Package**: `com.yishape.lab.math.ml.clf.ensemble`
- **Function**: combines several classifiers by voting or weighted voting
- **Applications**: accuracy gains, model fusion, overfitting reduction

### Unsupervised Learning

#### 1. K-Means++ Clustering
- **Class**: `KMeansPlusPlus`
- **Package**: `com.yishape.lab.math.ml.clu`
- **Function**: distance-based clustering with k-means++ initialization
- **Applications**: data grouping, pattern recognition

#### 2. Gaussian Mixture Model
- **Core class**: `GaussianMixtureModel` (`com.yishape.lab.math.stats.model`)
- **Clustering interface**: `GMMClustering` (`com.yishape.lab.math.ml.clu`, wraps the core class)
- **Function**: probabilistic soft clustering trained with EM
- **Applications**: complex distribution modeling, soft assignments

### Dimensionality Reduction

#### 1. Principal Component Analysis
- **Class**: `RerePCA`
- **Package**: `com.yishape.lab.math.ml.dr`
- **Function**: linear projection onto principal variance directions
- **Applications**: feature reduction, visualization

#### 2. Singular Value Decomposition
- **Class**: `RereSVD`
- **Package**: `com.yishape.lab.math.ml.dr`
- **Function**: low-rank matrix factorization
- **Applications**: recommendation systems, compression

#### 3. t-SNE
- **Class**: `RereTSNE`
- **Package**: `com.yishape.lab.math.ml.dr`
- **Function**: nonlinear embedding that preserves local structure
- **Applications**: high-dimensional visualization, manifold learning

#### 4. UMAP
- **Class**: `RereUMAP`
- **Package**: `com.yishape.lab.math.ml.dr`
- **Function**: nonlinear embedding preserving both local and global structure
- **Applications**: visualization, feature learning

---

# Linear Regression

## Overview

`RereLinearRegression` fits a linear model by minimizing mean squared error.
Training uses L-BFGS. When a bias term is enabled, the feature matrix is
augmented with a column of ones internally.

The class also accepts L1 (Lasso), L2 (Ridge), and ElasticNet settings, but
the current `fit()` optimizes plain MSE and does **not** apply the
regularization term. The λ1 / λ2 values are stored and reported by
`getRegularizationDescription()`; they take effect only on the deprecated
`fitWithManualGradient()` path.

## Core Classes

### RereLinearRegression

Implements `IRegression`. Construction and factory methods:

```java
// Factory (returns IRegression)
IRegression lr = ML.reg.linear();                          // bias on, no regularization
IRegression lr = ML.reg.linear(0.0, 0.1);                  // bias on, L2 setting
IRegression lr = ML.reg.linear(true, 0.01, 0.1);           // ElasticNet settings

// Three-arg form: includeBias, lambda1, lambda2
IRegression model = ML.reg.linear(true, 0.0, 0.1);
```

> **Note:** the L1 / L2 / ElasticNet arguments are stored and shown by
> `getRegularizationDescription()`, but the current `fit()` optimizes plain
> MSE and does **not** apply the regularization term. Only the deprecated
> `fitWithManualGradient()` path uses it. Trained weights are identical for
> any λ1 / λ2 under `fit()`.

**Important**: `ML.reg.linear(...)` returns `IRegression`, which only exposes
`fit` / `predict` / `predictBatch` / `getResult` / `isTrained`. Methods such as
`setRegularization`, `getRegularizationDescription`, `r2ScoreOn`, and
`isIncludeBias` live on `RereLinearRegression`. Declare the variable as
`RereLinearRegression` (or cast) when you need them.

`includeBias` is set through the constructors
(`RereLinearRegression(boolean includeBias, double lambda1, double lambda2)`)
or the `ML.reg.linear(boolean, double, double)` factory. There is no public
`setIncludeBias` setter.

### Regularization Types

`RereLinearRegression.RegularizationType`: `NONE`, `L1`, `L2`, `ELASTIC_NET`.

The two-argument `setRegularization(lambda1, lambda2)` infers the type
automatically (there is no `setRegularizationType` method):

| λ1 | λ2 | Inferred type |
|----|----|---------------|
| 0 | 0 | `NONE` |
| >0 | 0 | `L1` (Lasso) |
| 0 | >0 | `L2` (Ridge) |
| >0 | >0 | `ELASTIC_NET` |

```java
RereLinearRegression model = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.0);
model.setRegularization(0.0, 0.1);                                  // L2
model.setRegularization(RereLinearRegression.RegularizationType.L2, 0.0, 0.1); // explicit
System.out.println(model.getRegularizationDescription());            // "L2 ..."
System.out.println(model.getLambda1() + ", " + model.getLambda2());
```

**Implementation note** (matters when comparing with papers or scikit-learn):
the L2 term in the objective is `(λ2/2)·‖w‖²`. The bias / intercept is
**included** in the regularized parameter vector — unlike scikit-learn's
default, which excludes the intercept.

### IRegression Interface

```java
public interface IRegression extends ISerializableModel {
    IRegression fit(IMatrix feature, IVector labels);
    double[] fitPredict(IMatrix feature, IVector labels);
    double[] predictBatch(IMatrix features);
    double predict(IVector x);          // returns double, not float
    boolean isTrained();
    RegressionResult getResult();
}
```

### RegressionResult

- `getWeights()` → `IVector` feature weights
- `getBias()` → `IVector` bias
- `getLoss()` → `double` final training loss
- `getR2Score()` → `double` training-set R²
- `getRmse()` → `double` training-set RMSE

For hold-out metrics use `RereLinearRegression.r2ScoreOn(X, y)` and
`rmseOn(X, y)`.

## Algorithm Principles

### Mathematical Model

```
y = w1*x1 + w2*x2 + ... + wn*xn + b
```

- `wi` — weight of feature i
- `xi` — value of feature i
- `b` — bias (intercept)
- `y` — predicted value

### Objective Function

Mean squared error plus regularization:

```
J(w) = (1/2n) * ||Xw - y||^2 + R(w)
```

**L1 (Lasso)**

```
R(w) = λ1 * ||w||1 = λ1 * Σ|wi|
```

Sparse solutions; useful when many features are irrelevant.

**L2 (Ridge)**

```
R(w) = (λ2/2) * ||w||2 = (λ2/2) * Σ wi^2
```

Weight decay; improves generalization.

**ElasticNet**

```
R(w) = λ1 * ||w||1 + (λ2/2) * ||w||2
```

Combines sparsity with stability.

### Gradient Calculation

```
∇J(w) = (1/n) * X^T * (Xw - y) + ∇R(w)
```

- L1 gradient: `∇||w||1 = sign(w)` with `sign(wi) ∈ {-1, 0, 1}`
- L2 gradient: `∇||w||2 = 2w`
- ElasticNet: `∇R(w) = λ1 * sign(w) + λ2 * w`

## Usage Examples

### Example 1: Basic Linear Regression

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
System.out.println("Weights: " + weights);
System.out.println("Loss: " + loss);
System.out.println("R2: " + r2);

// Predict (returns double)
double prediction = lr.predict(IVector.of(new double[]{2, 3, 4}));
System.out.println("Prediction: " + prediction);
```

### Example 2: L2 Regularization

Use `RereLinearRegression` when you need `setRegularization` /
`getRegularizationDescription`:

```java
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.0);
lr.setRegularization(0.0, 0.1);   // L2 only, λ2 = 0.1
// On the live fit() path this setting does not change the trained weights
// (see the Note under Core Classes); the description below reflects the
// stored settings only.
lr.fit(features, labels);

System.out.println("Regularization: " + lr.getRegularizationDescription());
System.out.println("lambda2: " + lr.getLambda2());
System.out.println("Loss: " + lr.getResult().getLoss());
```

### Example 3: ElasticNet

```java
// λ1 > 0 and λ2 > 0 → ElasticNet
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.01, 0.1);
System.out.println("Type: " + lr.getRegularizationType());   // ELASTIC_NET
System.out.println("Desc: " + lr.getRegularizationDescription());
// The description reports the stored settings; live fit() does not apply them.
```

### Example 4: Hold-out Evaluation

```java
RereLinearRegression lr = (RereLinearRegression) ML.reg.linear(true, 0.0, 0.1);
lr.fit(XTrain, yTrain);
double trainR2 = lr.getResult().getR2Score();
double valR2 = lr.r2ScoreOn(XVal, yVal);
double valRmse = lr.rmseOn(XVal, yVal);
```

### Example 5: Feature Importance

```java
var result = lr.getResult();
IVector weights = result.getWeights();
for (int i = 0; i < weights.length(); i++) {
    System.out.println("Feature " + i + ": " + weights.get(i));
}
// Largest-magnitude weight flags the most influential feature
int maxIndex = weights.argMax();
System.out.println("Most important feature index: " + maxIndex);
```

`argMax()` (capital M) returns the index of the maximum component. Use
`weights.maxValue()` when you need the scalar maximum — `max()` returns an
`IVector`, not a scalar.

### Example 6: Manual Evaluation Metrics

Regression cross-validation is not exposed through `CrossValidation`
(that class is classifier-only). Compute hold-out metrics directly:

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
// R² / RMSE on the same hold-out set:
System.out.println("R2: " + lr.r2ScoreOn(XVal, yVal));
System.out.println("RMSE: " + lr.rmseOn(XVal, yVal));
```

## Notes

- Standardize features before fitting when scales differ widely.
- The L1 / L2 / ElasticNet settings do not affect the current `fit()` path
  (plain MSE only) — do not rely on them to control overfitting here. Logistic
  regression, unlike linear regression, does apply its L1 / L2 term in `fit()`.
- Use a held-out split (and more data / fewer features) to control overfitting.
- Training-set R² is in `result.getR2Score()`; no need to re-pass training data.

## Extensibility

`RereLinearRegression` implements `IGradientFunction` and `IObjectiveFunction`,
so it plugs into the `Opts` optimizers. Custom regularizers can be added by
extending the class and overriding the regularization term.

---

# Logistic Regression

## Overview

`RereLogisticRegression` handles binary and multiclass classification. Binary
problems use the sigmoid link with binary cross-entropy; multiclass problems use
softmax with categorical cross-entropy. Regularization is applied to the full
parameter vector, which **includes** the bias `b` (unlike scikit-learn's
default, which excludes the intercept).

## Core Classes

### RereLogisticRegression

Implements `IClassifier`. Create through the facade:

```java
IClassifier clf = ML.clf.logisticRegression();        // no regularization
IClassifier clf = ML.clf.logisticRegression(0.0, 0.1); // L2
```

Unlike linear regression, logistic regression exposes only
`setRegularization(double lambda1, double lambda2)` — there is **no**
`setRegularization(RegularizationType, ...)` overload. Type inference follows
the same λ1/λ2 rules as linear regression.

Cast to `RereLogisticRegression` for `predictProbability`,
`predictProbabilities`, `getModelTypeDescription`, `getNumClasses`, and
`getRegularizationDescription` — these are not on `IClassifier`.

### IClassifier Interface

```java
public interface IClassifier extends ISerializableModel {
    IClassifier fit(IMatrix feature, String[] labels);
    String[] fitPredict(IMatrix feature, String[] labels);   // default
    String predict(IVector x);
    Map<String, Double> predictProb(IVector x);
    String[] predictBatch(IMatrix features);
    BatchPredResult predictBatchWithProbs(IMatrix features);
    boolean isTrained();
    ClassificationMetrics getMetrics();
    void setMetrics(ClassificationMetrics metrics);
    default ClfResult getResult() { return null; }   // overridden by implementations
}
```

### LRResult

`LRResult extends ClfResult`. After a successful `fit` on the current
implementation, read weights and bias from the **model**, not from
`getResult()` (see Notes):

- Binary: `getWeights()` is a feature-dimension vector
- Multiclass: `getWeights()` is the flattened weight matrix

`ClfResult` (the common base for `LRResult`, `RandomForestResult`,
`XGBoostResult`, `EnsembleClassifier.EnsembleResult`) provides
`getLoss()`, `getTrainAccuracy()`, `getNumClasses()`,
`getFeatureImportance()`, `getLabelMapping()`, `getModelTypeDescription()`.
There is no class named `ClassificationResult`.

## Algorithm Principles

### Mathematical Model

Binary classification uses the sigmoid function:

```
σ(z) = 1 / (1 + exp(-z))
z = w·x + b
P(y=1|x) = σ(z)
```

Multiclass classification uses softmax:

```
softmax(zi) = exp(zi) / Σ_j exp(zj)
```

### Objective Function

Binary cross-entropy:

```
J(w,b) = -(1/n) Σ [yi*log(pi) + (1-yi)*log(1-pi)] + R(W,b)
```

Multiclass cross-entropy:

```
J(W,b) = -(1/n) Σ_i Σ_k yik*log(pik) + R(W,b)
```

`R(W,b)` is L1 / L2 / ElasticNet on the full parameter vector, which includes
the bias `b`.

### Gradient Calculation

Binary:

```
∇W J = (1/n) * X^T * (p - y) + ∂R/∂W
∇b J = (1/n) * Σ (p - y) + ∂R/∂b
```

Multiclass:

```
∇W J = (1/n) * X^T * (P - Y) + ∂R/∂W
∇b J = (1/n) * Σ (P - Y) + ∂R/∂b
```

## Usage Examples

### Example 1: Binary Classification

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

// Weights / bias live on the model (getResult() is not populated by fit)
IMatrix weights = clf.getWeights();
IVector bias = clf.getBias();
System.out.println("Weights: " + weights);
System.out.println("Bias: " + bias);

IVector x = IVector.of(new double[]{2.5, 3.5});
String predicted = clf.predict(x);
double positiveProb = clf.predictProbability(x);   // binary only
System.out.println("Predicted class: " + predicted);
System.out.println("Positive probability: " + positiveProb);
```

### Example 2: Multiclass Classification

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

System.out.println("Model type: " + clf.getModelTypeDescription());
System.out.println("Number of classes: " + clf.getNumClasses());

double[] probs = clf.predictProbabilities(IVector.of(new double[]{2.5, 3.5}));
System.out.println("Class probabilities: " + java.util.Arrays.toString(probs));
```

### Example 3: Regularization

```java
RereLogisticRegression clf = (RereLogisticRegression) ML.clf.logisticRegression(0.0, 0.1);   // L2
clf.fit(features, labels);
System.out.println("Regularization: " + clf.getRegularizationDescription());

IClassifier lasso = ML.clf.logisticRegression(0.01, 0.0); // L1
IClassifier enet = ML.clf.logisticRegression(0.01, 0.1);  // ElasticNet
```

### Example 4: Batch Prediction

```java
String[] predictions = clf.predictBatch(features);
for (int i = 0; i < predictions.length; i++) {
    System.out.println("Sample " + i + " → " + predictions[i]);
}
Map<String, Double> probs = clf.predictProb(IVector.of(new double[]{2.5, 3.5}));
```

### Example 5: Evaluation Metrics

```java
ClassificationMetrics metrics = ML.clf.classificationMetrics(clf, XTest, yTest);
System.out.println("Accuracy: " + metrics.getAccuracy());
System.out.println("Macro precision: " + metrics.getMacroPrecision());
System.out.println("Macro recall: " + metrics.getMacroRecall());
System.out.println("Macro F1: " + metrics.getMacroF1());
// Weighted variants: getWeightedPrecision / getWeightedRecall / getWeightedF1
// Per-class arrays: getPrecisionPerClass / getRecallPerClass / getF1PerClass
```

`ClassificationMetrics` has no plain `getPrecision()` / `getRecall()` /
`getF1Score()` — use the `Macro*` or `Weighted*` accessors.

### Example 6: Cross-Validation

```java
var cv = ML.clf.kFoldCrossValidation(clf, features, labels, 5);
System.out.println("Mean accuracy: " + cv.getMeanAccuracy());
System.out.println("Std accuracy: " + cv.getStdAccuracy());
System.out.println("Per-fold scores: " + cv.getAccuracyScores());
System.out.println("Total folds: " + cv.getTotalFolds());
```

`CrossValidationResult` has no `getFoldResults()`. Per-fold accuracy is in
`getAccuracyScores()`.

## Notes

- The model auto-detects binary vs multiclass from the label set.
- `fit()` currently populates model parameters (`getWeights`, `getBias`) but
  does **not** fill `getResult()` or `getMetrics()` — read parameters from the
  model. (Known library gap; see FAQ.)
- Standardize features when scales differ.
- Regularization strength should match data size; start with small λ2.

## Extensibility

`RereLogisticRegression` implements `IGradientFunction` and
`IObjectiveFunction`, so custom optimizers from `Opts` can replace the default
L-BFGS.

---

# Random Forest

## Overview

`RereRandomForest` builds an ensemble of decision trees. Each tree is trained
on a bootstrap sample with a random feature subset; predictions are decided by
majority vote. Out-of-bag (OOB) samples give a free generalization estimate,
and impurity decrease yields feature importances.

## Core Classes

### RereRandomForest

```java
RereRandomForest rf = (RereRandomForest) ML.clf.randomForest();
rf.setnEstimators(100);            // note the lowercase 'n' in setnEstimators
rf.setMaxFeatures(-1);             // -1 = sqrt(n_features)
rf.setBootstrap(true);
rf.fit(features, labels);
```

`setnEstimators(int)` (lowercase `n`) is the actual setter name.

### Split Criteria

`RereRandomForest.setCriterion(RFTree.SplitCriterion)` selects the impurity
measure (e.g. Gini / entropy — see `RFTree.SplitCriterion`).

### RandomForestResult

`RandomForestResult extends ClfResult`:

- `getOobScore()` → `double`
- `getFeatureImportance()` → `IVector` (on the result)
- `getNEstimators()`, `getTrees()`

The **model** method `RereRandomForest.getFeatureImportance()` returns
`double[]`. Use whichever fits your call site.

## Algorithm Principles

### Voting

```
ŷ = mode{ h1(x), h2(x), ..., hT(x) }
```

### Bootstrap Sampling

Each tree draws `n` samples with replacement from the training set. Roughly
one third of samples are left out (out-of-bag) and used for OOB scoring.

### Feature Importance

Average impurity decrease of feature `j` over all trees:

```
importance(j) = (1/T) * Σ_t Σ_{nodes using j} Δimpurity
```

## Usage Examples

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
System.out.println("OOB score: " + result.getOobScore());
System.out.println("Feature importance: " + result.getFeatureImportance());
System.out.println("Train accuracy: " + result.getTrainAccuracy());

String prediction = rf.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("Prediction: " + prediction);
```

Cross-validation with the facade:

```java
var cv = ML.clf.kFoldCrossValidation(rf, features, labelData, 5);
System.out.println("Mean accuracy: " + cv.getMeanAccuracy());
System.out.println("Std accuracy: " + cv.getStdAccuracy());
```

---

# XGBoost Classifier

## Overview

`RereXGboost` implements gradient-boosted decision trees with L1 / L2
regularization on leaf weights, shrinkage (learning rate), and optional early
stopping. Suitable for high-accuracy tabular classification.

## Core Classes

### RereXGboost

```java
RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
xgb.setNEstimators(100);            // setNumEstimators is an alias
xgb.setLearningRate(0.1);
xgb.setLambda(1.0);                 // L2
xgb.setAlpha(0.0);                  // L1
xgb.setGamma(0.0);                  // min-split-loss
xgb.setEarlyStoppingRounds(10);
xgb.setValidationFraction(0.1);
xgb.fit(features, labels);
```

### XGBoostResult

`XGBoostResult extends ClfResult`:

- `getLossHistory()` → `double[]` training loss per boosting round
- `getFinalLoss()` → `double`
- `getFeatureImportance()` → `IVector`

There is no `getTrainLossHistory()` / `getValidationLossHistory()` returning
`List<Double>` — only the single `double[]` loss history.

### XGBoostLossFunction

The built-in `XGBoostLossFunction` exposes `computeLoss` / `computeGradients` /
`computeHessians`, but the loss type is selected internally (binary logistic or
multiclass softmax) — there is **no** custom-loss hook and no interface to
implement.

```java
// method names are plural
loss.computeLoss(IMatrix pred, IMatrix target);
loss.computeGradients(IMatrix pred, IMatrix target);
loss.computeHessians(IMatrix pred, IMatrix target);
```

## Algorithm Principles

### Additive Model

```
F_m(x) = F_{m-1}(x) + η * h_m(x)
```

### Objective at Round m

```
Obj = Σ_i [g_i * f_m(x_i) + 0.5 * h_i * f_m(x_i)^2] + Ω(f_m)
Ω(f) = γT + α * Σ_j |w_j| + (λ/2) * Σ_j w_j^2
```

where `g_i` and `h_i` are the first and second derivatives of the loss. The L1
coefficient `α` is exposed through `setAlpha`; in this implementation it acts on
the leaf weights via soft-thresholding and is excluded from the split-gain
formula.

## Usage Examples

```java
RereXGboost xgb = (RereXGboost) ML.clf.xGboost();
xgb.setNEstimators(50);
xgb.fit(features, labels);

XGBoostResult result = xgb.getResult();
System.out.println("Feature importance: " + result.getFeatureImportance());
double[] history = result.getLossHistory();
System.out.println("Final loss: " + result.getFinalLoss());
if (history != null && history.length > 0) {
    System.out.println("Loss history length: " + history.length);
}

String prediction = xgb.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("Prediction: " + prediction);
```

---

# Ensemble Classifier

## Overview

`EnsembleClassifier` combines three base classifiers — random forest, logistic
regression, and XGBoost — using one of three strategies: `VOTING`,
`WEIGHTED_VOTING`, or `STACKING`. Per-base accuracy is **not** available in the
current implementation: the accuracy fields are placeholders (always `0.0`;
`classifierAccuracies` is `null` after `fit`). The `STACKING` variant is a
simplified implementation — it combines base-classifier probabilities with the
ensemble weights (no meta-learner is trained).

## Core Classes

### EnsembleClassifier

```java
import com.yishape.lab.math.ml.clf.ensemble.EnsembleClassifier;

IClassifier ens = ML.clf.ensembleClassifier(
        EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
// or weighted voting with explicit weights:
// ML.clf.ensembleClassifier(EnsembleStrategy.WEIGHTED_VOTING, weights, 42L);

ens.fit(features, labels);
```

Weights are supplied through the constructor `double[]`. There is no
`setClassifierWeights` or `optimizeWeights` method. `VOTING` never uses the
weights (plain majority / unweighted average); `STACKING` uses the
constructor-supplied weights as given; `WEIGHTED_VOTING` overwrites them in
`fit()` via validation-split re-estimation (`adjustWeightsByValidation`).

### EnsembleResult

`getResult()` returns the nested type
`EnsembleClassifier.EnsembleResult extends ClfResult`, which has **public
fields** (not getters):

| Field | Type | Meaning |
|-------|------|---------|
| `predictions` | `String[]` | training-set predictions |
| `probabilities` | `IMatrix` | class probabilities |
| `accuracy` | `double` | `predict` constructs this with a hardcoded `0.0` placeholder (never computed) |
| `classifierAccuracies` | `Map<String,Double>` | per-base accuracy — `predict` writes three `0.0` placeholders; `null` after `fit` |
| `numEstimators` | `int` | number of base classifiers (3) |
| `ensembleStrategy` | `String` | strategy name |

Access with a cast:

```java
EnsembleClassifier ec = (EnsembleClassifier) ens;
EnsembleClassifier.EnsembleResult er = ec.getResult();
System.out.println("Strategy: " + er.ensembleStrategy);
System.out.println("Estimators: " + er.numEstimators);
System.out.println("Predictions: " + java.util.Arrays.toString(er.predictions));
System.out.println("Base weights: " + ec.getClassifierWeights());
```

## Algorithm Principles

**Majority voting**

```
ŷ = mode{ h1(x), h2(x), h3(x) }
```

**Weighted voting**

```
ŷ = argmax_k Σ_m w_m * p_m(k)
```

## Usage Examples

```java
IClassifier ens = ML.clf.ensembleClassifier(
        EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
ens.fit(features, labels);

EnsembleClassifier ec = (EnsembleClassifier) ens;
EnsembleClassifier.EnsembleResult er = ec.getResult();
System.out.println("Strategy: " + er.ensembleStrategy);
System.out.println("Weights: " + ec.getClassifierWeights());

String prediction = ens.predict(IVector.of(new double[]{3, 4, 5}));
System.out.println("Prediction: " + prediction);
```

---

# Clustering Algorithms

## K-Means++

`KMeansPlusPlus` partitions samples into `k` clusters with k-means++
initialization (multiple restart attempts, default
`DEFAULT_MAX_INIT_ATTEMPTS = 10`). Pass a seed for reproducibility.

```java
import com.yishape.lab.math.ml.clu.KMeansPlusPlus;

KMeansPlusPlus km = new KMeansPlusPlus(2, 42L);   // k=2, seed=42
km.fit(features);

int[] labels = km.getLabels();
double inertia = km.getInertia();
List<IVector<Double>> centers = km.getClusterCenters();
int iterations = km.getIterations();
boolean converged = km.isConverged();
System.out.println("Algorithm: " + km.getAlgorithmName());   // "K-Means++"
System.out.println("k: " + km.getNumClusters() + ", dim: " + km.getDimension());
```

There is no `setNumRuns` — restarts are controlled by the constructor
parameter `maxInitAttempts` (default 10). `getParameters()` returns the
effective hyperparameter map.

### Clustering Quality Metrics

```java
ClusteringMetrics m = km.evaluateQuality(samples);   // List<IVector<Double>>
System.out.println("Inertia: " + m.getInertia());
System.out.println("Silhouette: " + m.getSilhouetteScore());
System.out.println("Calinski-Harabasz: " + m.getCalinskiHarabaszIndex());
System.out.println("Davies-Bouldin: " + m.getDaviesBouldinIndex());
```

Static helpers: `ClusteringMetrics.compute(List data, List centers, int[] labels)`.
There are no static `silhouetteScore(...)` or `elbowMethod(...)` utilities.

## Gaussian Mixture Model

`GMMClustering` (package `com.yishape.lab.math.ml.clu`) wraps
`GaussianMixtureModel` (`com.yishape.lab.math.stats.model`) behind
`IClustering`. Soft assignments come from posterior probabilities.

```java
IClustering gmm = ML.clu.gmm(3);
gmm.fit(features);
int[] labels = gmm.getLabels();

GMMClustering g = (GMMClustering) gmm;
var posteriors = g.computePosteriorProbabilities(sampleList);
double ll = g.computeLogLikelihood(sampleList);
var core = g.getTrainedModel();   // com.yishape.lab.math.stats.model.GaussianMixtureModel
```

---

# Dimensionality Reduction Algorithms

All dimensionality-reduction algorithms implement `ITransform<Double>`
(`com.yishape.lab.math.ml.preprocessing`):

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

Set the target dimension with `setNComponents(int)` before `fit`, or use the
factory which takes `nComponents` directly:

```java
ITransform<Double> pca = ML.dr.pca(2);
var reduced = pca.fitTransform(features);
```

Available factories (`DrWrapper`): `pca`, `svd`, `tsne`, `umap`, `fa`, `nmf`,
`kernelPca(int nComponents)`.

**PCA** (`RerePCA`) — linear projection onto principal variance directions.
**SVD** (`RereSVD`) — low-rank factorization for compression / recommendation.
**t-SNE** (`RereTSNE`) — nonlinear embedding preserving local neighborhoods;
requires careful tuning.
**UMAP** (`RereUMAP`) — nonlinear embedding preserving local and global
structure; typically faster than t-SNE.

---

# FAQ

### Q1: Logistic regression converges slowly or not at all

**Cause**: learning rate (currently managed by L-BFGS) and regularization
coefficients are mismatched.

**Fix**:
- Reduce λ1 / λ2 (start with `0.0, 0.0`)
- Standardize features so scales are comparable
- Increase `maxIterations` on `RereLogisticRegression`

### Q2: K-Means results change between runs

**Cause**: random initialization can land in different local optima.

**Fix**:
- Pass a fixed seed: `new KMeansPlusPlus(k, 42L)` or `ML.clu.kMeans(k, seed)`
- Increase restart attempts via the constructor `maxInitAttempts`
- Inspect `getInertia()` across seeds and keep the best

### Q3: Training R² is high but prediction R² is low

**Cause**: overfitting — the model memorized training noise.

**Fix**:
- Evaluate on a held-out split with `r2ScoreOn(XVal, yVal)`
- Collect more data or reduce feature count
- Do **not** expect `ML.reg.linear(l1, l2)` to help here: the current linear
  `fit()` optimizes plain MSE and ignores the L1 / L2 term (see the Note under
  Linear Regression). For logistic regression the L1 / L2 term **is** applied
  in the live `fit()`, so regularization remains a valid lever there.

### Q4: GMM is much slower than K-Means

**Cause**: GMM is a probabilistic model — EM repeatedly estimates covariance
matrices and has more parameters.

**Fix**:
- Start from K-Means centers (`initializeWithKMeansPlusPlus` on
  `GaussianMixtureModel`)
- Reduce `numRestarts` / `maxIterations`
- Use K-Means when clusters are roughly spherical

### Q5: Classification accuracy is 0 or very low

**Check in order**:
1. Label column is not part of the feature matrix
2. Labels are strings (not accidentally numeric codes you also fit on)
3. Features are standardized when scales differ
4. Class balance — try class weights or a different model
5. Inspect `metrics.getMacroF1()` alongside accuracy

### Q6: PCA or t-SNE for visualization?

| Criterion | PCA | t-SNE |
|-----------|-----|-------|
| Speed | Fast | Slow on large data |
| Structure kept | Global variance | Local neighborhoods |
| Interpretability | Loadings are meaningful | Axes are not |
| Out-of-sample | `transform(newX)` | Limited / not primary use |
| Default choice | First try | When PCA fails to separate |

---

## Examples

Runnable end-to-end programs live in
[Machine-Learning-Examples](examples/Machine-Learning-Examples.md).

## See Also

- [Statistics Operations](Statistics-Operations.md) — distributions, hypothesis tests, GMM core
- [DataFrame Operations](DataFrame-Operations.md) — CSV loading and slicing used above
- [Machine-Learning-Examples](examples/Machine-Learning-Examples.md) — complete example programs
- [Optimization Algorithms](Optimization-Algorithms.md) — L-BFGS and other optimizers behind `fit`
- [Autodiff Reference](Autodiff-Reference.md) — training uses AD internally
