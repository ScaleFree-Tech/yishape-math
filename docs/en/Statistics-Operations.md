# Statistics Operations

**English** | [简体中文](../zh/Statistics-Operations.md)

Probability distributions, hypothesis testing, parameter estimation, ANOVA,
and Gaussian mixture models through the `Stats` facade in
`com.yishape.lab.math.stats`.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
- [Main Features](#main-features)
  - [Probability Distribution Creation](#1-probability-distribution-creation)
  - [Probability Distribution Interface](#2-probability-distribution-interface)
  - [Detailed Distribution Classes](#3-detailed-distribution-classes)
  - [Hypothesis Testing](#4-hypothesis-testing)
  - [Parameter Estimation](#5-parameter-estimation)
  - [Multivariate Distributions](#6-multivariate-distributions)
  - [Gaussian Mixture Models](#7-gaussian-mixture-models)
  - [ANOVA](#8-anova)
- [Examples](#examples)
- [Numerical Precision and Algorithms](#numerical-precision-and-algorithms)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [Application Scenarios](#application-scenarios)
- [SciPy Functionality Comparison](#scipy-functionality-comparison)
- [Best Practices](#best-practices)
- [FAQ](#faq)
- [See Also](#see-also)

## Overview

The `Stats` facade and the related probability-distribution classes provide
comprehensive statistical computation: probability density / mass functions,
cumulative distribution functions, and random sampling. The module covers eight
continuous distributions (normal, Student's t, uniform, exponential,
chi-squared, F, Beta, Gamma) and six discrete distributions (Bernoulli,
binomial, Poisson, geometric, negative binomial, discrete uniform), plus
higher-level facilities for hypothesis testing, parameter estimation, ANOVA,
multivariate distributions, and Gaussian mixture models.

## Quick Start

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.testing.TestingResult;

import java.util.List;

public class StatisticsQuickStart {
    public static void main(String[] args) {
        // Standard normal distribution (mean 0, stdDev 1)
        NormalDistribution normal = Stats.norm(0.0, 1.0);
        double density = normal.pdf(0.0);      // ≈0.399
        double cdf = normal.cdf(1.96);         // ≈0.975
        double sample = normal.sample();       // one draw

        // One-sample t-test: third argument is the confidence level (0.95 = 95%)
        IVector<Double> data = IVector.of(new double[]{14.1, 14.5, 14.8, 14.6, 15.1});
        TestingResult result = Stats.tester.testMeanEqualWithT(14.0, data, 0.95);
        System.out.println("pass = " + result.pass + ", p = " + result.p);

        // GMM clustering (3 components, 2-D points)
        List<IVector<Double>> dataList = List.of(
                IVector.of(new double[]{1.0, 2.0}),
                IVector.of(new double[]{1.5, 2.5}),
                IVector.of(new double[]{5.0, 6.0})
        );
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
        EMAlgorithm em = new EMAlgorithm();
        EMAlgorithm.EMResult emResult = em.fit(dataList, gmm);
        IVector<Double> testVector = IVector.of(new double[]{1.2, 2.1});
        int cluster = gmm.predictComponent(testVector);   // most likely component
        System.out.println("converged = " + emResult.converged + ", cluster = " + cluster);
    }
}
```

## Core Classes

### Stats Class

`Stats` is the core factory for statistical operations. It exposes static
methods that create every supported probability-distribution object, plus three
sub-facades: `Stats.estimator` (parameter estimation), `Stats.tester`
(hypothesis testing), and `Stats.anova` (analysis of variance). It also
provides `corr` and `cov` for vector correlation / covariance.

### Hypothesis Testing Class

`HypothesisTesting` provides common hypothesis tests. Access it via the
`Stats.tester` static instance.

**Main methods:**
- `testMeanEqualWithT(h0, sample, confidence)` — one-sample t-test of the mean
- `testVarEqualWithChi2(h0, sample, confidence)` — chi-squared test of the variance

Both take `h0` as the hypothesized value and `confidence` as a confidence level
in `(0, 1)` (for example `0.95` for a 95% interval). They return a
`TestingResult`.

### Parameter Estimation Class

`ParameterEstimation` estimates confidence intervals for means and variances.
Access it via the `Stats.estimator` static instance.

**Main methods:**
- `estimateMeanIntevalWithZ(sample, confidence, sigma)` — mean interval with known population std. dev. (Z)
- `estimateMeanIntevalWithT(sample, confidence)` — mean interval with unknown population std. dev. (t)
- `estimateVarIntevalWithChi2(sample, confidence)` — variance interval (chi-squared)

Each method returns a `Tuple2<Double, Double>` whose public fields `_1` / `_2`
are the lower and upper bounds. Overloads without a `confidence` argument
default to 0.95. The `Inteval` spelling is the library's established name.

### Analysis of Variance (ANOVA) Classes

`ANOVA` provides one-way, two-way, and repeated-measures analysis of variance,
plus assumption checks. Access it via the `Stats.anova` static instance.

**Main methods:**
- `performOneWayANOVA(groups...)` — one-way ANOVA over two or more groups
- `performTwoWayANOVA(data)` — two-way ANOVA on a `double[][][]` of `[factorA][factorB][observations]`
- `performRepeatedMeasuresANOVA(data)` — repeated-measures ANOVA on a `double[][]` of `[subject][time]`
- `testNormality(group)` — simplified normality check via skewness and kurtosis
- `testHomogeneityOfVariance(groups...)` — simplified Levene-style variance check
- `performTukeyHSD(groups...)` — Tukey HSD multiple comparisons (prints the report)

### Multivariate Distribution Classes

`MultivariateDistributions` (package `com.yishape.lab.math.stats.distribution.multiv`)
is the factory for multivariate distributions over high-dimensional data.

**Supported multivariate distributions:**
- `MultivariateNormalDistribution` — multivariate normal
- `MultivariateTDistribution` — multivariate t
- `MultivariateUniformDistribution` — multivariate uniform
- `MultivariateExponentialDistribution` — multivariate exponential
- `MultivariateBetaDistribution` — multivariate Beta (Dirichlet)

### Gaussian Mixture Model Classes

`GaussianMixtureModel` (package `com.yishape.lab.math.stats.model`) implements
Gaussian mixture models for clustering and density estimation.

**Main features:**
- mixture of multivariate Gaussian components
- parameter estimation and model fitting
- clustering analysis
- density estimation
- posterior probability computation

### Expectation-Maximization Algorithm Class

`EMAlgorithm` (package `com.yishape.lab.math.stats.model`) implements the
Expectation-Maximization algorithm for Gaussian mixture parameter estimation.

**Main features:**
- iterative parameter optimization
- convergence detection
- optional parallel computation
- numerical-stability guards

Configure the iteration budget through the constructor — the fields are final
and there is no setter:

```java
// maxIterations, tolerance, verbose
EMAlgorithm em = new EMAlgorithm(100, 1e-6, false);
```

### Result Classes

#### TestingResult

Hypothesis-testing result. Public fields:
- `pass` (`Boolean`) — `true` when `h0` lies inside the confidence interval
  (do not reject H₀), `false` otherwise
- `p` (`double`) — two-sided p-value
- `criticalInteval` (`Tuple2<Double, Double>`) — the confidence interval used

#### ANOVAResult

One-way ANOVA result. Carries the sums of squares (`ssBetween`, `ssWithin`,
`ssTotal`), the F-statistic (`fStatistic`), and the p-value (`p`).

#### TwoWayANOVAResult

Two-way ANOVA result. Carries per-effect F-statistics and p-values: factor A
(`factorAF`, `factorAP`), factor B (`factorBF`, `factorBP`), and the
interaction (`interactionF`, `interactionP`).

#### RepeatedMeasuresANOVAResult

Repeated-measures ANOVA result. Carries the time-effect (`timeF`, `timeP`) and
subject-effect (`subjectF`, `subjectP`) statistics.

> Note: the ANOVA result classes currently expose these statistics as
> package-private fields (no public getters). Call the `perform*` methods to
> obtain the result objects; field access is available to code in
> `com.yishape.lab.math.stats.anova` (as the unit tests do).

## Main Features

### 1. Probability Distribution Creation

#### Continuous Distributions

```java
// Standard normal (mean 0, stdDev 1)
NormalDistribution standardNormal = Stats.norm();

// Custom normal: mean 5, stdDev 2
NormalDistribution normal = Stats.norm(5.0, 2.0);

// Student's t with 10 degrees of freedom
StudentDistribution tDist = Stats.t(10.0);

// Uniform on [0, 10]
UniformDistribution uniform = Stats.uniform(0.0, 10.0);

// Exponential with rate λ = 2
ExponentialDistribution exp = Stats.exponential(2.0);

// Chi-squared with 5 degrees of freedom
Chi2Distribution chi2 = Stats.chi2(5.0);

// F with numerator df 5, denominator df 10
FDistribution fDist = Stats.f(5.0, 10.0);

// Beta with shapes α = 2, β = 3
BetaDistribution beta = Stats.beta(2.0, 3.0);

// Gamma with shape α = 2, rate β = 1
GammaDistribution gamma = Stats.gamma(2.0, 1.0);
```

#### Discrete Distributions

```java
// Bernoulli with success probability 0.3
BernoulliDistribution bernoulli = Stats.bernoulli(0.3);

// Binomial: 10 trials, success probability 0.5
BinomialDistribution binomial = Stats.binomial(10, 0.5);

// Poisson with rate λ = 2.5
PoissonDistribution poisson = Stats.poisson(2.5);

// Geometric with success probability 0.2
GeometricDistribution geometric = Stats.geometric(0.2);

// Negative binomial: 3 successes, success probability 0.4
NegativeBinomialDistribution negBin = Stats.negativeBinomial(3, 0.4);

// Discrete uniform on {1, 2, ..., 6}
DiscreteUniformDistribution discreteUniform = Stats.discreteUniform(1, 6);
```

### 2. Probability Distribution Interface

All distributions implement one of two interfaces with a unified method surface:
- continuous distributions implement `IContinuousDistribution`
- discrete distributions implement `IDiscreteDistribution`

#### Basic Statistics

All of these return `double`:

```java
double mean = distribution.mean();           // mean
double variance = distribution.var();        // variance
double stdDev = distribution.std();          // standard deviation
double median = distribution.median();       // median
double mode = distribution.mode();           // mode
double q1 = distribution.q1();               // first quartile
double q3 = distribution.q3();               // third quartile
double skewness = distribution.skewness();   // skewness
double kurtosis = distribution.kurtosis();   // excess kurtosis
```

#### Probability Functions

**Continuous distributions:**
```java
double pdfValue = distribution.pdf(x);              // density
double cdfValue = distribution.cdf(x);              // cumulative probability
double ppfValue = distribution.ppf(probability);    // quantile (inverse CDF)
double sfValue = distribution.sf(x);                // survival function
double isfValue = distribution.isf(probability);    // inverse survival
```

**Discrete distributions** — `pmf` / `sf` take an `int` point, and `ppf` /
`isf` return an `int` quantile:

```java
double pmfValue = distribution.pmf(x);           // probability mass
double cdfValue = distribution.cdf(x);           // cumulative probability
int ppfValue = distribution.ppf(probability);    // quantile (inverse CDF)
double sfValue = distribution.sf(x);             // survival function
int isfValue = distribution.isf(probability);    // inverse survival
```

#### Random Sampling

**Continuous distributions:**
```java
double sample = distribution.sample();                 // one draw
double[] samples = distribution.sample(1000);          // 1000 draws
```

**Discrete distributions:**
```java
int sample = distribution.sample();                    // one draw
int[] samples = distribution.sample(1000);             // 1000 draws
```

### 3. Detailed Distribution Classes

#### NormalDistribution

The normal (Gaussian) distribution is the most widely used continuous
distribution in statistics.

**Probability density:**
```
f(x) = (1/(σ√(2π))) * e^(-(x-μ)²/(2σ²))
```

**Properties:**
- mean μ, variance σ², standard deviation σ
- skewness 0 (symmetric)
- excess kurtosis 0

**Application scenarios:** central limit theorem, hypothesis testing, quality
control, financial modeling.

#### StudentDistribution

The t-distribution supports inference with small samples and unknown population
variance.

**Properties:**
- mean 0 when df > 1
- variance df/(df-2) when df > 2
- converges to the normal distribution as df grows

**Application scenarios:** t-tests, confidence intervals, regression analysis.

#### UniformDistribution

Equal density across a specified interval.

**Probability density:**
```
f(x) = 1/(b-a) for a ≤ x ≤ b, else 0
```

**Properties:**
- mean (a+b)/2
- variance (b-a)²/12
- skewness 0 (symmetric)
- excess kurtosis -1.2

**Application scenarios:** random number generation, Monte Carlo simulation,
quality control.

#### ExponentialDistribution

Waiting times between events in a Poisson process, parameterized by rate λ > 0.

**Probability density:**
```
f(x) = λe^(-λx) for x ≥ 0, else 0
```

**Properties:**
- mean 1/λ
- variance 1/λ²
- standard deviation 1/λ
- skewness 2
- excess kurtosis 6

**Application scenarios:** reliability analysis, queueing theory, survival
analysis.

#### Chi2Distribution

Distribution of a sum of squared standard normal variables.

**Properties:**
- mean df
- variance 2·df
- skewness √(8/df)
- excess kurtosis 12/df

**Application scenarios:** chi-squared tests, analysis of variance, goodness of
fit.

#### FDistribution

Ratio of two independent chi-squared variables (each scaled by its degrees of
freedom).

**Properties:**
- mean d2/(d2-2) when d2 > 2
- variance 2·d2²(d1+d2-2)/(d1(d2-2)²(d2-4)) when d2 > 4

**Application scenarios:** F-tests, analysis of variance, regression analysis.

#### BetaDistribution

Continuous distribution on [0, 1] controlled by shape parameters α and β.

**Probability density:**
```
f(x) = (1/B(α,β)) * x^(α-1) * (1-x)^(β-1)
```

**Properties:**
- mean α/(α+β)
- variance αβ/((α+β)²(α+β+1))
- support [0, 1]

**Application scenarios:** Bayesian statistics, proportion modeling, priors,
machine learning.

#### GammaDistribution

Continuous distribution on [0, ∞) controlled by shape α > 0 and **rate** β > 0.
(`Stats.gamma(alpha, beta)` uses the rate form: the density contains `e^(-βx)`.)

**Probability density:**
```
f(x) = (β^α / Γ(α)) * x^(α-1) * e^(-βx)
```

**Properties** (rate parameterization):
- mean α/β
- variance α/β²
- support [0, ∞)

> **API note:** the mean and variance above are the mathematical properties of
> the rate-form density shown here. The current `GammaDistribution.mean()` /
> `var()` implementations return the **scale** form (`α·β`, `α·β²`) — for
> example `Stats.gamma(2, 3).mean()` returns `6`, not `2/3`. Compute the
> rate-form moments from α and β directly when you need values consistent with
> this density.

**Application scenarios:** waiting-time modeling, reliability analysis,
Bayesian statistics, machine learning.

#### BernoulliDistribution

Two outcomes: success (1) and failure (0).

**Probability mass:**
```
P(X=1) = p, P(X=0) = 1-p
```

**Properties:**
- mean p
- variance p(1-p)
- support {0, 1}

**Application scenarios:** binary classification, success/failure events,
random trials, quality control.

#### BinomialDistribution

Number of successes in n independent Bernoulli trials.

**Probability mass:**
```
P(X=k) = C(n,k) * p^k * (1-p)^(n-k)
```

**Properties:**
- mean np
- variance np(1-p)
- support {0, 1, ..., n}

**Application scenarios:** repeated trials, quality control, market research,
medical trials.

#### PoissonDistribution

Number of events in a fixed interval.

**Probability mass:**
```
P(X=k) = (λ^k * e^(-λ)) / k!
```

**Properties:**
- mean λ
- variance λ
- support {0, 1, 2, ...}

**Application scenarios:** event counting, queueing theory, reliability
analysis, biological modeling.

#### GeometricDistribution

Number of trials until the first success.

**Probability mass:**
```
P(X=k) = (1-p)^(k-1) * p, k = 1, 2, 3, ...
```

**Properties:**
- mean 1/p
- variance (1-p)/p²
- support {1, 2, 3, ...}

**Application scenarios:** waiting times, reliability analysis, time to first
success, queueing theory.

#### NegativeBinomialDistribution

Number of trials until the r-th success.

**Probability mass:**
```
P(X=k) = C(k-1, r-1) * p^r * (1-p)^(k-r), k = r, r+1, ...
```

**Properties:**
- mean r/p
- variance r(1-p)/p²
- support {r, r+1, r+2, ...}

**Application scenarios:** repeated trials, reliability analysis, count data,
over-dispersed data.

#### DiscreteUniformDistribution

Equal probability across a finite set of consecutive integers.

**Probability mass:**
```
P(X=k) = 1/n, k = a, a+1, ..., b   (n = b-a+1)
```

**Properties:**
- mean (a+b)/2
- variance ((b-a+1)²-1)/12
- support {a, a+1, ..., b}

**Application scenarios:** random selection, equal-probability choice,
simulation, game design.

### 4. Hypothesis Testing

#### Algorithm Principles

Hypothesis testing answers: **does this sample provide enough evidence to
reject the prior assumption?**

**Core idea:** assume the null hypothesis (H₀) is true, compute the probability
of observing data at least this extreme (the p-value). If p < α, reject H₀ at
significance level α.

**Two kinds of error:**
- **Type I (α):** H₀ is true but rejected — a false positive
- **Type II (β):** H₀ is false but retained — a false negative

α and β trade off; α = 0.05 is the usual compromise between false-positive risk
and power.

**Why reject at p < 0.05?** The p-value is the probability, under H₀, of the
observed data or something more extreme. p = 0.03 means that if H₀ were true,
about 3 draws in 100 would look this extreme — small enough to doubt H₀.

**t-test vs Z-test:** when the population std. dev. σ is unknown (almost
always), substitute the sample std. dev. s and use the t-distribution. As the
sample grows, the t-distribution approaches the normal.

**Usage tips:**

| Scenario | Method | When to use |
|----------|--------|-------------|
| σ known | Z-test | n > 30, or known distribution |
| σ unknown | t-test | any n; the usual choice |
| Test a variance | chi-squared test | compare sample variance to a target |
| Compare several means | ANOVA | 3 or more groups at once |

#### Mean Testing

```java
// One-sample t-test: is the sample mean equal to h0?
TestingResult result = Stats.tester.testMeanEqualWithT(h0, sample, 0.95);

if (result.pass) {
    System.out.println("Do not reject H0");
} else {
    System.out.println("Reject null hypothesis");
}
System.out.println("p-value: " + result.p);
System.out.println("Confidence interval: ["
        + result.criticalInteval._1 + ", " + result.criticalInteval._2 + "]");
```

#### Variance Testing

```java
// Chi-squared test: is the sample variance equal to h0?
TestingResult result = Stats.tester.testVarEqualWithChi2(h0, sample, 0.95);
```

### 5. Parameter Estimation

#### Algorithm Principles

Parameter estimation answers: **given the sample, what are the best estimates
of the population parameters?**

**Point vs interval estimation:**
- **point estimate** — a single value (for example `x̄ = 5.2`) with no error band
- **interval estimate** — a range (for example `[4.8, 5.6]`) plus a confidence
  level (for example 95%)

**Why n-1 in the denominator?** The sample variance
`s² = Σ(xi - x̄)² / (n-1)` uses n-1 degrees of freedom: once the mean is known,
only n-1 deviations are free. The n-1 choice makes s² an unbiased estimator of
the population variance.

**Interpreting a confidence interval:** "the 95% confidence interval is
[4.8, 5.6]" does **not** mean "the true mean has a 95% probability of lying in
[4.8, 5.6]". It means that if we repeated the sampling 100 times and built 100
intervals, about 95 of them would contain the true mean. Any single interval
either contains it or does not.

**Z vs t:**

| | Z distribution | t distribution |
|--|-----------------|----------------|
| when | σ known (rare) | σ unknown (usual) |
| denominator | σ/√n | s/√n |
| large n | ≈ t | ≈ Z |

In practice almost always use t, because the population σ is almost never
known.

#### Mean Estimation

```java
// Known population std. dev. sigma — Z interval
// Signature: estimateMeanIntevalWithZ(sample, confidence, sigma)
Tuple2<Double, Double> meanIntervalZ =
        Stats.estimator.estimateMeanIntevalWithZ(sample, 0.95, sigma);

// Unknown population std. dev. — t interval
Tuple2<Double, Double> meanIntervalT =
        Stats.estimator.estimateMeanIntevalWithT(sample, 0.95);
```

#### Variance Estimation

```java
// Chi-squared interval for the variance
Tuple2<Double, Double> varInterval =
        Stats.estimator.estimateVarIntevalWithChi2(sample, 0.95);
```

### 6. Multivariate Distributions

#### Multivariate Normal Distribution

```java
// Standard multivariate normal in 3 dimensions
MultivariateNormalDistribution stdMvn = MultivariateDistributions.standardNormal(3);

// Custom mean and covariance
double[] mean = {1.0, 2.0, 3.0};
double[][] covariance = {
    {1.0, 0.5, 0.2},
    {0.5, 1.0, 0.3},
    {0.2, 0.3, 1.0}
};
MultivariateNormalDistribution mvn = MultivariateDistributions.normal(mean, covariance);

// pdf and sample take / return IVector<Double>
IVector<Double> x = IVector.of(new double[]{1.5, 2.5, 3.5});
double pdfValue = mvn.pdf(x);

List<IVector<Double>> samples = mvn.sample(1000);   // List of 1000 vectors
IMatrix<Double> sampleMatrix = mvn.sampleMatrix(1000);  // n x dimension
```

#### Multivariate t-Distribution

```java
IVector<Double> location = Linalg.vector(new double[]{0.0, 0.0});
IMatrix<Double> scale = Linalg.eye(2);
MultivariateTDistribution mvt =
        MultivariateDistributions.t(location, scale, 5.0);  // df = 5

IVector<Double> x = IVector.of(new double[]{1.0, 2.0});
double pdfValue = mvt.pdf(x);
```

### 7. Gaussian Mixture Models

#### Algorithm Principles

A GMM views the data as generated by a **mixture of several Gaussians**, each
representing a latent cluster.

**EM algorithm** (two steps per iteration):
1. **E step (Expectation)** — given the current Gaussian parameters, compute
   each point's posterior probability of belonging to each cluster (soft
   assignment)
2. **M step (Maximization)** — given the soft assignment, re-estimate each
   Gaussian's mean, covariance, and weight

Repeat until convergence or the maximum iteration count.

**Why GMMs beat K-Means:** K-Means is a hard assignment (each point to exactly
one cluster); GMM is soft (probabilistic). Consequently GMMs can discover
clusters of different sizes and shapes, report per-point uncertainty, and model
covariance (elliptical rather than spherical clusters).

**Covariance choice** (total covariance free parameters across K components —
means and weights are extra):

| Type | Total covariance free parameters | Suitable for |
|------|----------------------------|--------------|
| spherical (isotropic) | K×1 | similar-sized, round clusters |
| diagonal | K×D | independent features, axis-aligned ellipses |
| full | K×D(D+1)/2 | arbitrary shapes, correlated features |

**Choosing K:** evaluate with BIC or AIC — `BIC = -2·log(L) + k·log(n)`,
smaller is better. `EMAlgorithm` exposes `computeBIC` and `computeAIC`.

#### Create and Train GMM

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;

import java.util.Arrays;
import java.util.List;

// 3 components, 2-D data
GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);

double[][] data = {
    {1.0, 2.0}, {1.5, 2.5}, {2.0, 3.0},
    {5.0, 6.0}, {5.5, 6.5}, {6.0, 7.0},
    {9.0, 10.0}, {9.5, 10.5}, {10.0, 11.0}
};
List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(IVector::of).toList();

EMAlgorithm em = new EMAlgorithm();          // default: 100 iterations, tol 1e-6
EMAlgorithm.EMResult result = em.fit(dataList, gmm);

System.out.println("Converged: " + result.converged);
System.out.println("Iterations: " + result.iterations);
System.out.println("Log-likelihood: " + result.logLikelihood);
```

#### Clustering and Density Estimation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;

import java.util.Arrays;
import java.util.List;

// predict / pdf / computePosteriors all take IVector<Double>
List<IVector<Double>> newDataList = Arrays.asList(
        Linalg.vector(new double[]{1.2, 2.3}),
        Linalg.vector(new double[]{5.8, 6.9}),
        Linalg.vector(new double[]{9.1, 10.2})
);

for (IVector<Double> v : newDataList) {
    int cluster = gmm.predictComponent(v);   // most likely component index
    System.out.println("Cluster: " + cluster);
}

double density = gmm.pdf(newDataList.get(0));              // double
IVector<Double> posteriors = gmm.computePosteriors(newDataList.get(0));
System.out.println("Posteriors: " + posteriors);
```

`predict(x)` is an alias for `computePosteriors(x)` and returns the posterior
probability vector; `predictComponent(x)` returns the arg-max component as an
`int`.

### 8. ANOVA

#### Algorithm Principles

ANOVA **splits the total variance** and asks whether between-group variation is
much larger than within-group variation.

**Intuition:** for three groups of student scores, each group has internal
spread (within-group variance) and the group averages differ (between-group
variance). If between-group spread is far larger than within-group spread, the
grouping factor is doing real work beyond random noise.

**F statistic:**

```
F = (between-group variance) / (within-group variance)
  = (SS_between / (k-1)) / (SS_within / (N-k))
```

- k = number of groups, N = total sample size
- SS = sum of squares
- larger F → smaller p → more evidence against H₀ (equal group means)

**Why not pairwise t-tests?** Repeated pairwise t-tests accumulate error (the
multiple-comparisons problem) and inflate the false-positive rate. ANOVA tests
all k groups at once; follow a significant ANOVA with Tukey HSD (or similar)
for specific pairs.

**Three kinds:**

| Type | When to use | Constraint |
|------|-------------|------------|
| One-way ANOVA | one grouping factor (e.g. dose A/B/C) | independent groups |
| Two-way ANOVA | two factors (e.g. drug + sex) | can model interaction |
| Repeated-measures ANOVA | same subjects over time | sphericity (Mauchly's test) |

#### One-Way ANOVA

```java
IDoubleVector group1 = IDoubleVector.of(new double[]{1.2, 2.3, 1.8, 3.1, 2.7});
IDoubleVector group2 = IDoubleVector.of(new double[]{2.1, 3.2, 2.8, 4.1, 3.5});
IDoubleVector group3 = IDoubleVector.of(new double[]{3.2, 4.1, 3.8, 5.2, 4.6});

ANOVAResult result = Stats.anova.performOneWayANOVA(group1, group2, group3);
// result carries ssBetween, ssWithin, ssTotal, fStatistic, and p
```

#### Two-Way ANOVA

```java
// data[factorA][factorB][observations] — must be double[][][]
double[][][] data = {
    {{1.2, 1.5, 1.8}, {2.1, 2.4, 2.7}},   // factor A = 0
    {{2.3, 2.6, 2.9}, {3.2, 3.5, 3.8}}    // factor A = 1
};

TwoWayANOVAResult result = Stats.anova.performTwoWayANOVA(data);
// result carries factorA/B and interaction F-statistics and p-values
```

#### Repeated Measures ANOVA

```java
// data[subject][time] — must be double[][]
double[][] data = {
    {1.2, 1.8, 2.1, 2.5},   // subject 1
    {1.5, 2.0, 2.3, 2.7},   // subject 2
    {1.8, 2.2, 2.5, 2.9}    // subject 3
};

RepeatedMeasuresANOVAResult result = Stats.anova.performRepeatedMeasuresANOVA(data);
// result carries time-effect and subject-effect F-statistics and p-values
```

#### Normality Test

```java
// Simplified check: |skewness| < 1 and |kurtosis| < 1
boolean isNormal = Stats.anova.testNormality(sample);
System.out.println("Data normality: " + (isNormal ? "Pass" : "Fail"));
```

#### Homogeneity of Variance Test

```java
// Simplified Levene-style check across groups
boolean isHomogeneous = Stats.anova.testHomogeneityOfVariance(group1, group2, group3);
System.out.println("Variance homogeneity: " + (isHomogeneous ? "Pass" : "Fail"));
```

#### Tukey HSD Multiple Comparisons

```java
// Prints the pairwise comparison report
Stats.anova.performTukeyHSD(group1, group2, group3);
```

## Examples

Runnable, topic-by-topic examples live in
[`examples/Statistics-Examples.md`](examples/Statistics-Examples.md) —
distribution sampling, hypothesis tests, parameter estimation, GMM clustering,
and ANOVA.

## Numerical Precision and Algorithms

### Normal Distribution Algorithms

- **PDF:** direct mathematical formula
- **CDF:** error-function approximation (Abramowitz and Stegun)
- **PPF:** Beasley-Springer-Moro approximation
- **Sampling:** Box-Muller transform

### Other Distribution Algorithms

- **t-distribution:** numerical integration and approximations
- **uniform:** direct formulas
- **exponential:** inverse-transform sampling
- **chi-squared:** Gamma-function approximation
- **F:** implemented via the Beta distribution
- **Beta:** Gamma function and numerical integration
- **Gamma:** approximation algorithms and lookup tables
- **discrete distributions:** inverse-transform and rejection sampling

## Performance Features

### Computational Efficiency

- efficient numerical implementations
- precomputed constants and lookup tables
- optimized random number generation

### Memory Usage

- minimal temporary object creation
- efficient array operations
- intelligent caching strategies

### Numerical Stability

- stable numerical algorithms
- boundary-case handling
- precision control

## Notes

1. **Parameter validation** — all distribution classes validate inputs and
   throw `IllegalArgumentException` on invalid parameters.
2. **Numerical precision** — calculations use `double`; watch floating-point
   limits near boundaries.
3. **Edge cases** — special values (`NaN`, infinity) are handled per method;
   check the Javadoc of the specific distribution.
4. **Randomness** — sampling is not seedable via a user-supplied `Random` on
   the distribution classes; most draws use `Math.random()` internally
   (`NormalDistribution.sample()` uses `ThreadLocalRandom`). The
   `GaussianMixtureModel(int, int, Random)` overload does accept a seeded
   generator for GMM work.
5. **Result visibility** — `TestingResult` fields are public; the ANOVA result
   fields are currently package-private (see [Result Classes](#result-classes)).
6. **Gamma `mean()` / `var()`** — `GammaDistribution.mean()` and `var()` return
   the scale-form moments (`α·β`, `α·β²`), which do not match the rate-form
   density documented above (`mean α/β`, `variance α/β²`). See
   [GammaDistribution](#gammadistribution).

## Extensibility

### Adding New Distributions

1. Implement `IContinuousDistribution` or `IDiscreteDistribution`.
2. Add a factory method on `Stats`.
3. Add corresponding unit tests.

### Custom Distributions

```java
public class CustomDistribution implements IContinuousDistribution {
    // Implement mean(), var(), std(), median(), mode(), q1(), q3(),
    // skewness(), kurtosis(), sample(), sample(int), pdf(double),
    // cdf(double), ppf(double), sf(double), isf(double), ...
}
```

## Application Scenarios

### Statistical Analysis

- descriptive statistics
- hypothesis testing
- confidence interval estimation
- regression analysis

### Data Science

- data modeling
- Monte Carlo simulation
- risk assessment
- quality control

### Machine Learning

- feature distribution analysis
- data preprocessing
- model validation
- uncertainty quantification

### Financial Engineering

- risk modeling
- option pricing
- portfolio optimization
- stress testing

## SciPy Functionality Comparison

| Category | Stats / distribution API | SciPy | Notes |
|----------|--------------------------|-------|-------|
| **Distribution creation** | | | |
| Normal | `Stats.norm(mean, std)` | `scipy.stats.norm(mean, std)` | create normal |
| t | `Stats.t(df)` | `scipy.stats.t(df)` | create t |
| Uniform | `Stats.uniform(a, b)` | `scipy.stats.uniform(a, b-a)` | create uniform |
| Exponential | `Stats.exponential(rate)` | `scipy.stats.expon(scale=1/rate)` | create exponential |
| Chi-squared | `Stats.chi2(df)` | `scipy.stats.chi2(df)` | create chi-squared |
| F | `Stats.f(df1, df2)` | `scipy.stats.f(df1, df2)` | create F |
| Beta | `Stats.beta(α, β)` | `scipy.stats.beta(α, β)` | create Beta |
| Gamma | `Stats.gamma(α, β)` (β = rate) | `scipy.stats.gamma(α, scale=1/β)` | create Gamma |
| **Discrete distributions** | | | |
| Bernoulli | `Stats.bernoulli(p)` | `scipy.stats.bernoulli(p)` | create Bernoulli |
| Binomial | `Stats.binomial(n, p)` | `scipy.stats.binom(n, p)` | create binomial |
| Poisson | `Stats.poisson(λ)` | `scipy.stats.poisson(λ)` | create Poisson |
| Geometric | `Stats.geometric(p)` | `scipy.stats.geom(p)` | create geometric |
| Negative binomial | `Stats.negativeBinomial(r, p)` | `scipy.stats.nbinom(r, p) + r` | trials until r-th success (scipy counts failures before; add `r`, or use `loc=r`) |
| Discrete uniform | `Stats.discreteUniform(a, b)` | `scipy.stats.randint(a, b+1)` | create discrete uniform |
| **Basic statistics** | | | |
| Mean | `dist.mean()` | `dist.mean()` | distribution mean |
| Variance | `dist.var()` | `dist.var()` | distribution variance |
| Std. dev. | `dist.std()` | `dist.std()` | distribution std. dev. |
| Median | `dist.median()` | `dist.median()` | distribution median |
| Mode | `dist.mode()` | `dist.mode()` | distribution mode |
| Skewness | `dist.skewness()` | `dist.stats(moments='s')` | distribution skewness |
| Kurtosis | `dist.kurtosis()` | `dist.stats(moments='k')` | distribution excess kurtosis |
| **Probability functions** | | | |
| PDF | `dist.pdf(x)` | `dist.pdf(x)` | density (continuous) |
| PMF | `dist.pmf(x)` | `dist.pmf(x)` | mass (discrete) |
| CDF | `dist.cdf(x)` | `dist.cdf(x)` | cumulative probability |
| PPF | `dist.ppf(p)` | `dist.ppf(p)` | quantile |
| Survival | `dist.sf(x)` | `dist.sf(x)` | survival function |
| Inverse survival | `dist.isf(p)` | `dist.isf(p)` | inverse survival |
| **Random sampling** | | | |
| Single sample | `dist.sample()` | `dist.rvs()` | one draw |
| Multiple samples | `dist.sample(n)` | `dist.rvs(n)` | n draws |
| **Quantiles** | | | |
| First quartile | `dist.q1()` | `dist.ppf(0.25)` | 25th percentile |
| Third quartile | `dist.q3()` | `dist.ppf(0.75)` | 75th percentile |
| Custom quantile | `dist.ppf(p)` | `dist.ppf(p)` | quantile at probability p |
| **Hypothesis testing** | | | |
| Mean t-test | `tester.testMeanEqualWithT(h0, sample, conf)` | `scipy.stats.ttest_1samp(sample, h0)` | one-sample mean test |
| Variance chi-squared test | `tester.testVarEqualWithChi2(h0, sample, conf)` | `(n-1)*s2/h0` vs `scipy.stats.chi2(n-1)` | single-variance χ² test (not `chisquare`) |
| **Parameter estimation** | | | |
| Mean Z-estimate | `estimator.estimateMeanIntevalWithZ(sample, conf, σ)` | `scipy.stats.norm.interval(conf, loc=mean, scale=σ/√n)` | known variance |
| Mean t-estimate | `estimator.estimateMeanIntevalWithT(sample, conf)` | `scipy.stats.t.interval(conf, df, loc=mean, scale=s/√n)` | unknown variance |
| Variance estimate | `estimator.estimateVarIntevalWithChi2(sample, conf)` | `scipy.stats.chi2.interval(conf, df, scale=s²)` | variance interval |
| **ANOVA** | | | |
| One-way | `Stats.anova.performOneWayANOVA(groups...)` | `scipy.stats.f_oneway(*groups)` | one-way ANOVA |
| Two-way | `Stats.anova.performTwoWayANOVA(data)` | `statsmodels` ANOVA | two-way ANOVA |
| Repeated measures | `Stats.anova.performRepeatedMeasuresANOVA(data)` | `statsmodels` AnovaRM | repeated-measures ANOVA |
| Normality | `Stats.anova.testNormality(sample)` | `scipy.stats.normaltest(sample)` | simplified skew/kurtosis check |
| Homogeneity of variance | `Stats.anova.testHomogeneityOfVariance(groups...)` | `scipy.stats.levene(*groups)` | simplified Levene check |
| Tukey HSD | `Stats.anova.performTukeyHSD(groups...)` | `scipy.stats.tukey_hsd(*groups)` | prints pairwise report |
| **Multivariate distributions** | | | |
| Multivariate normal | `MultivariateDistributions.normal(mean, cov)` | `scipy.stats.multivariate_normal(mean, cov)` | multivariate normal |
| Multivariate t | `MultivariateDistributions.t(location, scale, df)` | `scipy.stats.multivariate_t(mean, scale, df)` | multivariate t |
| Multivariate uniform | `MultivariateDistributions.uniform(low, high)` | — | no `scipy.stats` multivariate-uniform equivalent |
| **Gaussian mixture model** | | | |
| GMM creation | `new GaussianMixtureModel(nComponents, dimension)` | `sklearn.mixture.GaussianMixture(n_components)` | Gaussian mixture |
| EM training | `em.fit(data, gmm)` | `gmm.fit(data)` | EM training |
| Cluster prediction | `gmm.predictComponent(vector)` | `gmm.predict(data)` | most likely component |
| Probability density | `gmm.pdf(vector)` | `np.exp(gmm.score_samples(data))` | `score_samples` returns the **log** density |

## Best Practices

### Choosing an Appropriate Distribution

1. **normal** — central limit theorem, symmetric data
2. **t** — small samples, unknown variance
3. **uniform** — equal-probability outcomes
4. **exponential** — waiting times, lifetime data
5. **chi-squared** — variance tests, goodness of fit
6. **F** — variance comparison, regression analysis
7. **Beta** — proportion modeling, Bayesian statistics
8. **Gamma** — waiting times, reliability analysis
9. **Bernoulli** — binary outcomes
10. **binomial** — repeated trials
11. **Poisson** — event counts
12. **geometric** — time to first success
13. **negative binomial** — over-dispersed counts
14. **discrete uniform** — equal-probability discrete choice

### Numerical Computation

1. **Precision** — stay in `double`; mind floating-point limits.
2. **Boundaries** — handle extreme and special values deliberately.
3. **Parameter validation** — check inputs before constructing distributions.
4. **Exceptions** — catch `IllegalArgumentException` for invalid parameters.

### Performance

1. **Batch sampling** — use `sample(n)` rather than calling `sample()` in a loop.
2. **Cache results** — reuse computed values in hot loops.
3. **Memory** — release large sample arrays promptly.
4. **Algorithm choice** — pick the method that matches your accuracy needs.

## FAQ

### Q1: A very small p-value (< 0.01) — what does it mean?

p < 0.01 means that if H₀ were true, data this extreme would appear less than
1% of the time. That is strong evidence against H₀, but it is **not** proof
that H₀ is false — a rare event can still happen, and multiple comparisons can
produce false positives.

**Suggestions:**
- near the 0.05 boundary, report the exact p-value instead of a binary
  "significant / not significant"
- judge practical importance with an effect size, not the p-value alone

### Q2: Can I use a t-test on a small sample (n < 30)?

**Yes** — the t-test was designed for small samples (it substitutes the sample
std. dev. for the unknown population value). Requirements:
- the data are approximately normal (check with a Q-Q plot, or the simplified
  `Stats.anova.testNormality(sample)`)
- no extreme outliers (a box plot is a quick check)

If the data are severely non-normal, switch to a nonparametric test such as
Mann-Whitney U.

### Q3: With a huge sample, is the t-test always significant?

**Yes** — this is the large-n false-positive trap. As n grows the standard error
shrinks, so even a negligible mean difference (say 0.01) becomes significant.

**Mitigations:**
- always report an effect size (for example Cohen's d)
- use the confidence interval to judge practical importance
- predefine a minimum important difference as the practical-equivalence bound

### Q4: How does a normal confidence interval differ from a t-test interval?

**No essential difference.** The t-test builds its interval from the
t-distribution; at large n the t-distribution ≈ the normal and the intervals
coincide. The difference:
- Z (normal): use when σ is known
- t: use when σ is unknown (the usual case); the interval is slightly wider

### Q5: My GMM clustering converges very slowly

**Causes:**
1. too many components K for the data size
2. expensive full-rank covariance matrices
3. poor initialization causing premature convergence

**Fixes:**
1. seed the GMM with K-Means++ via
   `gmm.initializeWithKMeansPlusPlus(data)` (or
   `em.fit(data, numComponents, true)`)
2. prefer simpler covariance structures by constructing the components yourself
   (the model has no covariance-type switch)
3. cap iterations with `new EMAlgorithm(100, 1e-6, false)` and monitor the
   log-likelihood history

### Q6: After fitting several distributions, how do I pick the best one?

Do not rely on the p-value alone (passing a goodness-of-fit test ≠ best). Combine:
1. **AIC / BIC** — smaller is better; both penalize parameter count
2. **visualization** — Q-Q plots of fitted vs empirical distribution
3. **subject-matter knowledge** — match the data-generating mechanism (for
   example waiting times → exponential)

## See Also

- [`examples/Statistics-Examples.md`](examples/Statistics-Examples.md) — runnable statistics examples
- [Vector-Operations.md](Vector-Operations.md) — the `IVector` sample type used throughout
- [Matrix-Operations.md](Matrix-Operations.md) — the `IMatrix` covariance / scale type
- [Math-Utilities.md](Math-Utilities.md) — numeric helpers behind the distributions
- [DataFrame-Operations.md](DataFrame-Operations.md) — feed column values into tests and estimates
- [Machine-Learning.md](Machine-Learning.md) — `KMeansPlusPlus` and other clustering front-ends
