# Distance Metric Learning Examples

**English** | [简体中文](../../zh/examples/DML-Examples.md)

Runnable usage examples for Distance Metric Learning (DML) in
`com.yishape.lab.math.ml.dml`. The API guide is in
[DML-Operations](../DML-Operations.md). Prefer `Linalg.matrix` /
`Linalg.vector` for matrix/vector construction, consistent with other library
documentation.

## Table of Contents

- [Quick Start](#quick-start)
- [DDML Examples (Proprietary)](#ddml-examples-proprietary)
- [Complete Workflow Examples](#complete-workflow-examples)
- [Supervised Learning Algorithm Examples](#supervised-learning-algorithm-examples)
- [Kernel Method Examples](#kernel-method-examples)
- [Performance Optimization Examples](#performance-optimization-examples)
- [Evaluation and Verification](#evaluation-and-verification)
- [Troubleshooting](#troubleshooting)
- [See Also](#see-also)

## Quick Start

Facade factories return `ISupervisedDml`, whose only operation is
`fit(features, labels) -> DmlMetric`. Use factory overloads for configuration,
or `new ConcreteDml().setXxx(...).fit(...)` for deep tuning.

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

        // Elastic-net DDML (L1=0.1, L2=0.01)
        DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, y);

        // Per-feature weights are the diagonal of the transform matrix
        var w = metric.diagonalWeights();
        for (int i = 0; i < w.length(); i++) {
            System.out.printf("Feature %d: weight=%.4f%n", i, w.get(i));
        }

        IMatrix<Double> transformed = metric.transform(features);
        System.out.println("Transformed: " + transformed.getRowNum() + "x" + transformed.getColNum());
    }
}
```

---

## DDML Examples (Proprietary)

### Credit Evaluation — Feature Selection

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// Learn diagonal metric (elastic net)
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(creditFeatures, labels);

// Analyze feature importance: w_i = A[i, i] (already the per-feature scaling)
IVector<Double> weights = metric.diagonalWeights();
for (int i = 0; i < weights.length(); i++) {
    double w = weights.get(i);
    // Large weight = feature kept; near-zero weight = feature discarded by L1
    System.out.printf("Feature %d: weight=%.4f %s%n",
        i, w, w >= 0.01 ? "(kept)" : "(discarded)");
}
```

### Elastic Net — Balance Feature Selection and Stability

```java
// Pure L1 regularization (aggressive feature selection)
DmlMetric metricL1 = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// Pure L2 regularization (stable scaling)
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);

// Elastic Net (balanced)
DmlMetric metricElastic = ML.dml.diagDml(0.05, 0.05).fit(features, labels);
```

### Advanced Configuration

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.ddml.RereDiagDml;

RereDiagDml ddml = ((RereDiagDml) ML.dml.diagDml())
    .setL1Weight(0.1)              // L1 regularization strength
    .setL2Weight(0.01)             // L2 regularization strength
    .setTau(256.0)                 // Constraint scale
    .setDistance("huber")          // Huber loss
    .setUseAdmm(true)              // Use ADMM solver (default for L2 / elastic net)
    .setMaxAdmmIterations(50)      // ADMM iterations
    .setAdmmErrorTol(1e-5);        // ADMM error tolerance

DmlMetric metric = ddml.fit(features, labels);
```

---

## Complete Workflow Examples

### Classification: Iris Dataset

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// 1. Prepare data (abbreviated; load full Iris in real code)
double[][] irisFeatures = {
    {5.1, 3.5, 1.4, 0.2},
    {4.9, 3.0, 1.4, 0.2}
    // ... complete data
};
String[] irisLabels = {
    "setosa", "setosa"
    // ... complete labels
};

IMatrix<Double> features = Linalg.matrix(irisFeatures);

// 2. Learn metric
DmlMetric metric = ML.dml.nca().fit(features, irisLabels);

// 3. Transform data
IMatrix<Double> transformed = metric.transform(features);

// 4. Apply to k-NN classification (helper defined by the application)
int k = 5;
IVector<Double> testPoint = transformed.getRow(0);
String predicted = knnPredict(transformed, irisLabels, testPoint, k);
```

### Clustering Task

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// Learn metric
DmlMetric metric = ML.dml.lmnn().fit(features, labels);

// Transform features
IMatrix<Double> transformed = metric.transform(features);

// Cluster in transformed space (KMeansPlusPlus is in com.yishape.lab.math.ml.clu)
var kmeans = ML.clu.kMeans(3);
kmeans.fit(transformed);
int cluster = kmeans.predict(transformed.getRow(0));
```

### Similarity Retrieval

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

// Learn metric
DmlMetric metric = ML.dml.ldmlPairwise().fit(features, labels);

// Squared distance from the query to every database row
IMatrix<Double> database = features;
IVector<Double> query = features.getRow(0);
int dataSize = database.getRowNum();
double[] distances = new double[dataSize];
for (int i = 0; i < dataSize; i++) {
    distances[i] = metric.squaredDistance(query, database.getRow(i));
}

// Top-k most similar (helper defined by the application)
int[] topK = argsort(distances, k);
```

---

## Supervised Learning Algorithm Examples

Facade factories return `ISupervisedDml` (only `fit`). For chained setters,
construct the concrete class in `com.yishape.lab.math.ml.dml.*` directly.

### NCA — Neighborhood Components Analysis

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// Basic usage (factory)
DmlMetric metric = ML.dml.nca().fit(features, labels);

// Advanced configuration (concrete class)
NcaDml nca = new NcaDml()
    .setRank(3)                    // Embedding dimension
    .setMaxIter(500)               // More iterations
    .setTolerance(1e-8)            // Tighter convergence
    .setMaxBfgsIter(500)           // L-BFGS iterations
    .setGradClip(2.0)              // Gradient clipping
    .setConvergenceTol(1e-4)       // Enable early stopping (null disables)
    .setPatience(20);              // Stop after 20 rounds without sufficient improvement

DmlMetric metricNca = nca.fit(features, labels);
```

### LMNN — Large Margin Nearest Neighbors

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.lmnn.LmnnDml;

// Basic usage
DmlMetric metric = ML.dml.lmnn().fit(features, labels);

// Advanced configuration
LmnnDml lmnn = new LmnnDml()
    .setRank(2)                    // 2D embedding
    .setTargetNeighbors(3)         // 3 target neighbors per sample
    .setMargin(2.0)                // Larger margin
    .setMaxSteps(50)               // More optimization steps
    .setGradClip(3.0);

DmlMetric metricLmnn = lmnn.fit(features, labels);
```

### ITML — Information-Theoretic Metric Learning

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.itml.ItmlDml;

// Basic usage
DmlMetric metric = ML.dml.itml().fit(features, labels);

// Advanced configuration
ItmlDml itml = new ItmlDml()
    .setGamma(0.5)                             // Constraint relaxation
    .setMaxIter(100)                           // Max iterations
    .setPriorKind(ItmlDml.PriorKind.IDENTITY)  // Prior type
    .setPriorL2Weight(1e-3);                   // Prior regularization

DmlMetric metricItml = itml.fit(features, labels);
```

### DML-eig — Eigenvalue Optimization DML

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.dmleig.DmleigDml;

// Basic usage
DmlMetric metric = ML.dml.dmleig().fit(features, labels);

// Advanced configuration
DmleigDml dmleig = new DmleigDml()
    .setMu(1e-5)               // Smaller smoothing parameter
    .setMaxIter(50)            // More iterations
    .setTolerance(1e-7)        // Tighter convergence
    .setMaxBfgsIter(300);      // L-BFGS iterations

DmlMetric metricDmleig = dmleig.fit(features, labels);
```

---

## Kernel Method Examples

Kernel DML classes live in `com.yishape.lab.math.ml.dml.*` subpackages and
expose `setKernelType` / `setGamma` on the concrete class. `KernelType` is
nested in `KernelDmlUtils`.

### KLDA — Kernel Linear Discriminant Analysis

```java
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.KernelDmlUtils.KernelType;
import com.yishape.lab.math.ml.dml.llda.KLldaDml;

// Deep tuning on the concrete class (package: ml.dml.llda)
KLldaDml klda = new KLldaDml()
    .setKernelType(KernelType.RBF)
    .setGamma(0.1)
    .setNComponents(2);     // Projection dimension
DmlMetric kldaMetric = klda.fit(features, labels);

// Equivalent factory (configures kernel / gamma / nComponents)
DmlMetric viaFactory = ML.dml.kllda(KernelType.RBF, 0.1, 2).fit(features, labels);
```

### KANMM — Kernelized Adjacent Neighbor Metric Learning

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

// Factory form (sets kernel/gamma/k only; numDims stays automatic)
DmlMetric viaFactory = ML.dml.kanmm(KernelType.RBF, 0.1, 2).fit(features, labels);
```

### KDMLMJ — Kernel Jeffrey Divergence DML

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.KernelDmlUtils.KernelType;
import com.yishape.lab.math.ml.dml.dmlmj.KDmlmjDml;

KDmlmjDml kdmlmj = new KDmlmjDml()
    .setKernelType(KernelType.RBF)
    .setGamma(0.1)
    .setAlpha(0.5)          // kernel mixture weight (no setK on this class)
    .setNumDims(2);
DmlMetric kdmlmjMetric = kdmlmj.fit(features, labels);
```

---

## Performance Optimization Examples

### Large Dataset Processing

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import java.util.Random;

// For large datasets, learn the metric on a random subset
public DmlMetric learnWithSampling(IMatrix<Double> features, String[] labels, int sampleSize) {
    int n = features.getRowNum();

    // Random sampling without replacement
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

### Online / Incremental Setting (ODML)

```java
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.ml.dml.odml.OdmlDml;

// ODML is an online-update algorithm; this implementation exposes it
// through fit() with learning-rate / aggression hyper-parameters.
OdmlDml odml = new OdmlDml()
    .setLearningRate(0.001)
    .setAggression(1.0)
    .setMaxIter(10);

DmlMetric metric = odml.fit(features, labels);

// Equivalent factory form
DmlMetric viaFactory = ML.dml.odml(0.001, 1.0).fit(features, labels);
```

---

## Evaluation and Verification

### k-NN Accuracy After Transform

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.ml.dml.DmlMetric;

// Helper: return the majority label among k nearest training rows
// (application-defined; compare labels with equals, not hashCode)
public String knnPredict(IMatrix<Double> train, String[] trainLabels,
                         IVector<Double> point, int k) {
    // ... k-NN lookup in the transformed space ...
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

### Cluster Quality After Transform

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

DmlMetric metric = ML.dml.nca().fit(features, labels);
IMatrix<Double> transformed = metric.transform(features);

// Application-defined silhouette / inertia helper over `transformed`
double silhouette = computeSilhouette(transformed, labels);
```

---

## Troubleshooting

### 1. Convergence Difficulties

```java
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// Problem: algorithm not converging
// Solution:

// 1. Relax convergence tolerance
NcaDml nca = new NcaDml()
    .setTolerance(1e-3)          // relaxed from 1e-6
    .setConvergenceTol(1e-2);

// 2. Increase iterations
nca.setMaxIter(500);
nca.setMaxBfgsIter(500);

// 3. Relax gradient clipping
nca.setGradClip(10.0);
```

### 2. Overfitting

```java
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// Problem: train good, test bad
// Solution:

// 1. Use early stopping
NcaDml nca = new NcaDml()
    .setConvergenceTol(1e-4)
    .setPatience(5);

// 2. Increase regularization (e.g. DDML L2, or NCA learning-rate decay)
// 3. Use a smaller embedding dimension
nca.setRank(Math.min(nca.getRank(), 2));
```

### 3. Numerical Instability

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.ml.dml.nca.NcaDml;

// Problem: gradient explosion or NaN
// Solution:

// 1. Enable gradient clipping
NcaDml nca = new NcaDml()
    .setGradClip(1.0);           // smaller clip value

// 2. Standardize data (application-defined helper)
IMatrix<Double> normalized = standardize(features);

// 3. Check the dynamic range of raw features
double maxVal = features.max();
double minVal = features.min();
if (maxVal - minVal > 1e6) {
    features = standardize(features);
}
```

---

## See Also

- [`../DML-Operations.md`](../DML-Operations.md) — DML API guide (algorithm list, DDML paper, selection guide)
- [`../Machine-Learning.md`](../Machine-Learning.md) — `ML` facade overview (classification, regression, clustering)
- [Dimensionality Reduction Algorithms](../Machine-Learning.md#dimensionality-reduction-algorithms) — PCA / SVD / t-SNE / UMAP in `ML.dr`
- [Machine-Learning-Examples.md](Machine-Learning-Examples.md) — ML example programs
- [`../Statistics-Operations.md`](../Statistics-Operations.md) — metrics and hypothesis tests
