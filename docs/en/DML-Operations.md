# Distance Metric Learning

**English** | [简体中文](../zh/DML-Operations.md)

Distance metric learning (DML) through the `ML.dml` facade in
`com.yishape.lab.math.ml`. Learn a distance under which same-class samples
are close and different-class samples are far apart.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Proprietary Algorithm: DDML](#proprietary-algorithm-ddml)
- [Algorithm Overview](#algorithm-overview)
  - [Supervised Learning Algorithms](#supervised-learning-algorithms)
  - [Unsupervised / Dimensionality Reduction (Not DML)](#unsupervised--dimensionality-reduction-not-dml)
  - [Kernelized Algorithms](#kernelized-algorithms)
  - [Other Algorithms](#other-algorithms)
- [Core Concepts](#core-concepts)
- [Algorithm Selection Guide](#algorithm-selection-guide)
- [Performance Tuning](#performance-tuning)
- [References](#references)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

Distance metric learning (DML) is a family of techniques that learn an
optimal distance from data, so that same-class samples are as close as
possible and different-class samples are as far apart as possible.

**The core contribution of this library** is the proprietary regularized
diagonal distance metric learning (DDML) algorithm, published in the
INFORMS Journal on Computing (2024).

---

## Quick Start

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.dml.DmlMetric;

public class DmlQuickStart {
    public static void main(String[] args) {
        // 20 samples x 3 features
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

        // DDML: elastic net (L1=0.1, L2=0.01)
        DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, y);
        System.out.println(metric.describeTransformMatrix());

        // Per-feature scaling weights w_i = A[i, i]
        var w = metric.diagonalWeights();
        for (int i = 0; i < w.length(); i++) {
            System.out.printf("Feature %d: weight=%.4f%n", i, w.get(i));
        }

        // Apply the learned metric
        IMatrix<Double> z = metric.transform(features);
        System.out.println("Transformed shape: " + z.getRowNum() + "x" + z.getColNum());
    }
}
```

`fit` returns a `DmlMetric` (the fitted transform). `ISupervisedDml.fit`
accepts either an `IVector<?>` of labels or a `String[]`.

---

## Proprietary Algorithm: DDML

**Regularized diagonal distance metric learning (DDML)** is this library's
proprietary core algorithm, published in the INFORMS Journal on Computing
(UT-Dallas 24):

> Li, T., Kou, G., Peng, Y., & Yu, P. S. (2024). Feature Selection and Grouping Effect Analysis for Credit Evaluation via Regularized Diagonal Distance Metric Learning. *INFORMS Journal on Computing*. DOI: [10.1287/ijoc.2023.0322](https://doi.org/10.1287/ijoc.2023.0322)

### DDML Core Advantages

| Feature | DDML (proprietary) | Other DML algorithms |
|------|------------------|---------------|
| **Regularization** | L1 / L2 / elastic net + sparsity-driven feature selection | Usually none or L2 only |
| **Interpretability** | Diagonal weights reflect per-feature importance directly | Low-rank factorizations are harder to read |
| **Publication** | INFORMS Journal on Computing (SCI-indexed) | Reimplementations of others' algorithms |
| **Grouping effect** | Grouping-effect analysis in the paper above (feature co-movement); the library implements the regularized diagonal solver | Not available |

The DDML solver path implemented in `RereDiagDml` is: no regularization →
linear-program objective; pure L1 → single-stage LP (`DiagDmlLpSolver`); L2 or
elastic net → ADMM by default (`RereDiagDmlAdmmSolver`), or the augmented
Lagrangian (`RereDiagDmlSolverLangMul`) when `useAdmm=false`. The learned
vector is truncated to non-negative, square-rooted, and used as the
per-feature scaling, matching the Julia reference under `refs/ddml/julia_src/`.

### DDML Quick Usage

```java
// Credit evaluation scenario
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, labels);

// Feature selection (pure L1)
DmlMetric metricL1 = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// Stability-focused
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);
```

---

## Algorithm Overview

### Supervised Learning Algorithms

| Algorithm | Class | Core Idea | Use Case |
|------|------|----------|----------|
| **DDML** | `RereDiagDml` | L1/L2 regularization, feature selection, grouping-effect analysis (paper) | **Credit evaluation (published), high-dim feature selection** |
| NCA | `NcaDml` | Leave-one-out softmax neighborhood probability maximization | Low-rank metric learning |
| LMNN | `LmnnDml` | Triplet large-margin hinge loss | k-NN classification |
| LDML | `LdmlPairwiseDml` | Pairwise logistic cross-entropy | Face verification, metric retrieval |
| MCML | `McmlDml` | Ideal-distribution KL divergence | Low-rank metric learning |
| ITML | `ItmlDml` | Bregman divergence + LogDet | Constraint-driven metric learning |
| DML-eig | `DmleigDml` | Eigenvalue optimization | Full-rank PSD metric |
| MMC | `LsiMmcDml` | Projected-gradient constrained optimization | Full-rank PSD metric |
| NCMML | `NcmmlDml` | Nearest class mean log-likelihood | Class-mean modeling |
| NCMC | `NcmcDml` | Multi-center representation learning | Fine-grained classification |
| DMLMJ | `DmlmjDml` | Jeffrey divergence maximization | Pairwise constraint optimization |
| GMML | `GmmlDml` | Geodesic metric learning on manifolds | Manifold data |
| CMOML | `CmomlDml` | Class-mean metric learning | Class-mean modeling |
| ODML | `OdmlDml` | Online metric learning | Online / incremental learning |
| ANMM | `AnmmDml` | Adjacent-neighbor metric learning | Local metric |

### Unsupervised / Dimensionality Reduction (Not DML)

> **Note**: PCA, SVD, t-SNE, UMAP and related transforms live in
> `com.yishape.lab.math.ml.dr` (facade `ML.dr`), not in the DML package — see
> [Machine-Learning.md](Machine-Learning.md#dimensionality-reduction-algorithms).
> LDA has two homes: `RereLDA` (`ml.clf.lda`, classifier) and `LldaDml`
> (`ml.dml.llda`, supervised dimensionality reduction). The LPP entry below is
> the DML-package locality-preserving projection `LsiDml`.

| Algorithm | Class | Core Idea | Use Case |
|------|------|----------|----------|
| LPP | `LsiDml` | Preserve local manifold structure | Dimension reduction |
| LDA | `LldaDml` | Linear Discriminant Analysis | Supervised dimension reduction |
| PCA | `RerePCA` | Principal Component Analysis | Unsupervised dimension reduction |

### Kernelized Algorithms

| Algorithm | Class | Core Idea | Use Case |
|------|------|----------|----------|
| KLDA | `KLldaDml` | Kernel Linear Discriminant Analysis | Non-linear dim reduction |
| KANMM | `KanmmDml` | Kernelized adjacent-neighbor metric | Non-linear manifold |
| KDMLMJ | `KDmlmjDml` | Kernelized Jeffrey divergence | Kernel-space metric |
| KODML | `KodmlDml` | Kernelized online DML | Kernel online learning |
| KLMMNN | `KlmmnDml` | Kernel large-margin nearest neighbor | Kernel classification |
| KDA | `KdaDml` | Kernel Discriminant Analysis | Non-linear discrimination |

### Other Algorithms

| Algorithm | Class | Core Idea | Use Case |
|------|------|----------|----------|
| Fisher | `FisherDml` | Within-class whitening | Feature preprocessing |
| RCA | `RcaDml` | Chunklet whitening | Semi-supervised |
| WithinClass | `WithinClassDml` | Within-class variance scaling | Fast baseline |
| CNN | `CondensedNearestNeighbors` | Condensed nearest neighbors | Data compression |
| RNN | `ReducedNearestNeighbors` | Reduced nearest neighbors | Speed up retrieval |
| MultiDmlKnn | `MultiDmlKnn` | Multi-metric k-NN | Ensemble learning |

---

## Core Concepts

### Metric vs Whitening vs Diagonal

DML algorithms learn one of three metric output forms
(`MetricForm`: `DIAGONAL`, `FULL_WHITENING`, `LOW_RANK`). Items 1 and 3
below state the distance $d = \sqrt{\cdots}$; item 2 is written as the
squared distance $d^2 = \|W(x-y)\|^2$:

1. **Metric matrix (M)**: full-rank Mahalanobis distance
   $d_M(x,y) = \sqrt{(x-y)^T M (x-y)}$
2. **Whitening matrix (W)**: squared transformed distance $d^2 = \|W(x-y)\|^2$, with
   $M = W^T W$
3. **Diagonal matrix (DDML)**: sparse, interpretable per-dimension scaling
   $d_w(x,y) = \sqrt{\sum_i w_i^2 (x_i - y_i)^2}$

In squared form these all match `DmlMetric.squaredDistance`, which returns
$\|A(x-y)\|^2$ where `A = transformMatrix()` (the distance is its square
root).

The diagonal matrix produced by DDML is naturally **interpretable** — each
weight $w_i$ is exactly feature $i$'s scaling (and hence importance).

```java
// DDML outputs a diagonal matrix
DmlMetric metric = ML.dml.diagDml(0.1, 0.01).fit(features, labels);
IMatrix<Double> diagMatrix = metric.transformMatrix();  // d×d diagonal
IVector<Double> weights = metric.diagonalWeights();     // w_i = A[i, i]

// Print feature weights directly (no extra transform needed)
for (int i = 0; i < weights.length(); i++) {
    System.out.printf("Feature %d: weight=%.4f%n", i, weights.get(i));
}
```

`metric.precisionDiagonalMatrix()` returns the diagonal Mahalanobis precision
$M = A^T A$ (entries $w_i^2$) when `form()` is `DIAGONAL`.

---

## Algorithm Selection Guide

### By Task Type

```
What is your task?
│
├─ Need feature selection / interpretability
│   └─ DDML (proprietary, published paper)
│
├─ Need interpretable low-rank representation
│   └─ NCA (probabilistic) / LMNN (large-margin)
│
├─ Need full-rank PSD metric
│   └─ MMC (theoretical guarantee) / ITML (constraint-driven)
│
├─ Large data, need online learning
│   └─ ODML (online update)
│
├─ Non-Euclidean data, need kernels
│   └─ KANMM / KDMLMJ / KLDA
│
└─ Fast baseline, no labels needed
    └─ Fisher / WithinClass
```

### By Data Characteristics

| Feature Dim | Samples | Recommended |
|----------|----------|----------|
| Any | Any | **DDML** (proprietary) |
| Low (d < 20) | Any | MMC, ITML, DML-eig |
| Mid (20 ≤ d < 100) | Large | NCA, LMNN |
| Mid (20 ≤ d < 100) | Small | LDML, MCML |
| High (d ≥ 100) | Any | KLDA, KODML |
| Very high | Large | LMNN, LDML |

---

## Performance Tuning

### DDML Parameter Tuning

```java
// Feature selection focused (pure L1)
DmlMetric metric = ML.dml.diagDml(0.1, 0.0).fit(features, labels);

// Stability focused (pure L2)
DmlMetric metricL2 = ML.dml.diagDml(0.0, 0.01).fit(features, labels);

// Balanced mode (elastic net)
DmlMetric metricBalanced = ML.dml.diagDml(0.05, 0.05).fit(features, labels);
```

### Other Algorithm Parameter Tuning

```java
// NCA early stopping
NcaDml nca = new NcaDml()
    .setConvergenceTol(1e-4)  // enables early stopping (null disables)
    .setPatience(10)          // stop after 10 rounds without sufficient improvement
    .setGradClip(5.0);        // gradient clipping to prevent explosion

// LMNN large-margin config
LmnnDml lmnn = new LmnnDml()
    .setRank(2)
    .setTargetNeighbors(3)
    .setMargin(2.0)
    .setMaxSteps(50);
```

---

## References

### Proprietary Algorithm (Required Reading)

- **Li et al. (2024)**. Feature Selection and Grouping Effect Analysis for Credit Evaluation via Regularized Diagonal Distance Metric Learning. *INFORMS Journal on Computing*. DOI: [10.1287/ijoc.2023.0322](https://doi.org/10.1287/ijoc.2023.0322)

### Classic Algorithms

- Goldberger et al. (2005). Neighbourhood components analysis. *NeurIPS*
- Weinberger & Saul (2009). Distance metric learning for large margin nearest neighbor classification. *JMLR*
- Xing et al. (2002). Distance metric learning with application to clustering with side-information. *NeurIPS*
- Globerson & Roweis (2006). Metric learning by collapsing classes. *NeurIPS*
- Ying & Li (2012). Distance metric learning with eigenvalue optimization. *JMLR*

---

## Examples

Runnable end-to-end programs live in
[DML-Examples](examples/DML-Examples.md).

## See Also

- [Machine Learning](Machine-Learning.md) — `ML` facade overview (classification, regression, clustering)
- [Dimensionality Reduction Algorithms](Machine-Learning.md#dimensionality-reduction-algorithms) — PCA / SVD / t-SNE / UMAP in `ML.dr`
- [DML-Examples](examples/DML-Examples.md) — complete example programs
- [Optimization Algorithms](Optimization-Algorithms.md) — LP / ADMM / L-BFGS solvers behind `fit`
