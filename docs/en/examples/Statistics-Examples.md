# Statistics Examples

**English** | [简体中文](../../zh/examples/Statistics-Examples.md)

Runnable examples for the `Stats` facade in `com.yishape.lab.math.stats` —
distributions, sampling, parameter estimation, hypothesis testing, ANOVA,
Monte Carlo simulation, and Gaussian mixture models.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Part 1: Beginner Level (Level 1 - Basic Introduction)](#part-1-beginner-level-level-1---basic-introduction)
  - [Environment Setup and Basic Concepts](#environment-setup-and-basic-concepts)
  - [Normal Distribution Basics](#normal-distribution-basics)
  - [Uniform Distribution Basics](#uniform-distribution-basics)
- [Part 2: Basic Applications (Level 2 - Basic Applications)](#part-2-basic-applications-level-2---basic-applications)
  - [Normal Distribution Applications](#normal-distribution-applications)
  - [Random Sampling Basics](#random-sampling-basics)
  - [Exponential Distribution Basics](#exponential-distribution-basics)
- [Part 3: Intermediate Applications (Level 3 - Intermediate Applications)](#part-3-intermediate-applications-level-3---intermediate-applications)
  - [t-Distribution Applications](#t-distribution-applications)
  - [Chi-Squared Distribution Applications](#chi-squared-distribution-applications)
  - [F-Distribution Applications](#f-distribution-applications)
  - [Poisson Distribution Applications](#poisson-distribution-applications)
- [Part 4: Advanced Applications (Level 4 - Advanced Applications)](#part-4-advanced-applications-level-4---advanced-applications)
  - [Parameter Estimation](#parameter-estimation)
  - [Hypothesis Testing](#hypothesis-testing)
  - [Binomial Distribution Applications](#binomial-distribution-applications)
- [Part 5: Professional Applications (Level 5 - Professional Applications)](#part-5-professional-applications-level-5---professional-applications)
  - [Quality Control Analysis](#quality-control-analysis)
  - [Financial Risk Assessment](#financial-risk-assessment)
  - [Reliability Analysis](#reliability-analysis)
  - [Experimental Design Analysis](#experimental-design-analysis)
  - [Analysis of Variance (ANOVA) Applications](#analysis-of-variance-anova-applications)
  - [Monte Carlo Simulation](#monte-carlo-simulation)
- [Part 6: Advanced Statistical Modeling (Level 6 - Advanced Statistical Modeling)](#part-6-advanced-statistical-modeling-level-6---advanced-statistical-modeling)
  - [Multivariate Distribution Applications](#multivariate-distribution-applications)
  - [Gaussian Mixture Model Applications](#gaussian-mixture-model-applications)
  - [EM Algorithm Advanced Applications](#em-algorithm-advanced-applications)
  - [Real-World Application Cases](#real-world-application-cases)
- [Learning Path Recommendations](#learning-path-recommendations)
  - [Beginner Path](#beginner-path)
  - [Intermediate Path](#intermediate-path)
  - [Advanced Path](#advanced-path)
  - [Professional Path](#professional-path)
- [Summary](#summary)
  - [New Feature Highlights](#new-feature-highlights)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

This document introduces the `Stats` factory and distributions/tests in order of complexity. Use `Linalg.vector(...)` for `IVector<Double>` data alongside statistics APIs.

---

## Quick Start

The smallest complete example — compute basic statistics on a vector of
sample data. For the full API, see [`../Statistics-Operations.md`](../Statistics-Operations.md).

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;

public class BasicStatisticsExample {
    public static void main(String[] args) {
        // Create sample data
        double[] data = {1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8};
        IVector<Double> vector = Linalg.vector(data);
        
        // Calculate basic statistics
        System.out.println("=== Basic statistics ===");
        System.out.println("Data: " + Arrays.toString(data));
        System.out.println("Mean: " + vector.meanValue());
        System.out.println("Median: " + vector.median());
        System.out.println("Standard deviation: " + vector.stdValue());
        System.out.println("Variance: " + vector.varValue());
        System.out.println("Minimum: " + vector.minValue());
        System.out.println("Maximum: " + vector.maxValue());
        System.out.println("Count: " + vector.length());
    }
}
```

## Part 1: Beginner Level (Level 1 - Basic Introduction)

### Environment Setup and Basic Concepts

#### Basic Statistics on Vectors

The [Quick Start](#quick-start) above is the smallest complete example of
basic vector statistics (`meanValue`, `median`, `stdValue`, `varValue`,
`minValue`, `maxValue`, `length`). The sections below build on those
primitives.

### Normal Distribution Basics

```java
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;

public class NormalDistributionBasicExample {
    public static void main(String[] args) {
        // Create standard normal distribution (mean=0, std=1)
        NormalDistribution standardNormal = Stats.norm();
        System.out.println("Standard normal distribution: " + standardNormal);
        
        // Basic statistics
        System.out.println("Mean: " + standardNormal.mean());
        System.out.println("Standard deviation: " + standardNormal.std());
        System.out.println("Variance: " + standardNormal.var());
        
        // Probability density function
        System.out.println("Probability density function values:");
        double[] xValues = {-2.0, -1.0, 0.0, 1.0, 2.0};
        for (double x : xValues) {
            System.out.printf("PDF(%.1f) = %.4f%n", x, standardNormal.pdf(x));
        }
        
        // Cumulative distribution function
        System.out.println("Cumulative distribution function values:");
        for (double x : xValues) {
            System.out.printf("CDF(%.1f) = %.4f%n", x, standardNormal.cdf(x));
        }
    }
}
```

### Uniform Distribution Basics

```java
import com.yishape.lab.math.stats.Stats;
import com.yishape.lab.math.stats.distribution.UniformDistribution;

public class UniformDistributionBasicExample {
    public static void main(String[] args) {
        // Create uniform distribution [0, 1]
        UniformDistribution uniform = Stats.uniform(0.0, 1.0);
        System.out.println("Uniform distribution [0,1]: " + uniform);
        
        // Basic statistics
        System.out.println("Mean: " + uniform.mean());
        System.out.println("Standard deviation: " + uniform.std());
        System.out.println("Variance: " + uniform.var());
        
        // Probability calculation
        System.out.println("Probability calculation:");
        System.out.println("P(X ≤ 0.5) = " + uniform.cdf(0.5));
        System.out.println("P(0.3 ≤ X ≤ 0.7) = " + (uniform.cdf(0.7) - uniform.cdf(0.3)));
        
        // Quantiles
        System.out.println("Quantiles:");
        System.out.println("50th percentile: " + uniform.ppf(0.5));
        System.out.println("90th percentile: " + uniform.ppf(0.9));
    }
}
```

---

## Part 2: Basic Applications (Level 2 - Basic Applications)

### Normal Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.Stats;
public class NormalDistributionApplicationExample {
    public static void main(String[] args) {
        // Create custom normal distribution (mean=10, std=2)
        NormalDistribution normal = Stats.norm(10.0, 2.0);
        System.out.println("Normal distribution (μ=10, σ=2): " + normal);
        
        // Basic statistics
        System.out.println("Mean: " + normal.mean());
        System.out.println("Standard deviation: " + normal.std());
        System.out.println("Variance: " + normal.var());
        
        // Probability calculation
        System.out.println("Probability calculation:");
        System.out.println("P(X ≤ 12) = " + normal.cdf(12.0));
        System.out.println("P(X > 8) = " + normal.sf(8.0));
        System.out.println("P(8 ≤ X ≤ 12) = " + (normal.cdf(12.0) - normal.cdf(8.0)));
        
        // Quantile calculation
        System.out.println("Quantiles:");
        double[] probabilities = {0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99};
        for (double p : probabilities) {
            System.out.printf("P=%.2f, quantile=%.4f%n", p, normal.ppf(p));
        }
    }
}
```

### Random Sampling Basics

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class RandomSamplingBasicExample {
    public static void main(String[] args) {
        // Normal distribution sampling
        NormalDistribution normal = Stats.norm(5.0, 2.0);
        
        // Generate single random sample
        double sample = normal.sample();
        System.out.println("Single random sample: " + sample);
        
        // Generate multiple random samples
        double[] samples = normal.sample(1000);
        System.out.println("Generated " + samples.length + " random samples");
        
        // Calculate sample statistics
        IVector<Double> sampleVector = Linalg.vector(samples);
        System.out.println("Sample statistics:");
        System.out.printf("Sample mean: %.4f (theoretical: %.4f)%n", sampleVector.meanValue(), normal.mean());
        System.out.printf("Sample std: %.4f (theoretical: %.4f)%n", sampleVector.stdValue(), normal.std());
        System.out.printf("Sample variance: %.4f (theoretical: %.4f)%n", sampleVector.varValue(), normal.var());
    }
}
```

### Exponential Distribution Basics

```java
import com.yishape.lab.math.stats.distribution.ExponentialDistribution;
import com.yishape.lab.math.stats.Stats;
public class ExponentialDistributionBasicExample {
    public static void main(String[] args) {
        // Create exponential distribution (λ = 0.5)
        ExponentialDistribution exp = Stats.exponential(0.5);
        System.out.println("Exponential distribution (λ=0.5): " + exp);
        
        // Basic statistics
        System.out.println("Mean: " + exp.mean());
        System.out.println("Standard deviation: " + exp.std());
        System.out.println("Variance: " + exp.var());
        
        // Probability calculation
        System.out.println("Probability calculation:");
        double[] times = {1.0, 2.0, 3.0, 5.0, 10.0};
        for (double t : times) {
            System.out.printf("P(X ≤ %.1f) = %.4f%n", t, exp.cdf(t));
            System.out.printf("P(X > %.1f) = %.4f%n", t, exp.sf(t));
        }
        
        // Survival function (reliability analysis)
        System.out.println("Survival function (equipment reliability):");
        for (double t : times) {
            System.out.printf("R(%.1f) = P(lifetime > %.1f) = %.4f%n", t, t, exp.sf(t));
        }
    }
}
```

---

## Part 3: Intermediate Applications (Level 3 - Intermediate Applications)

### t-Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.StudentDistribution;
import com.yishape.lab.math.stats.Stats;
public class TDistributionApplicationExample {
    public static void main(String[] args) {
        // Create t-distributions with different degrees of freedom
        StudentDistribution t5 = Stats.t(5.0);
        StudentDistribution t10 = Stats.t(10.0);
        StudentDistribution t30 = Stats.t(30.0);
        
        System.out.println("=== t-Distribution Comparison ===");
        System.out.println("t-distribution (5 df): " + t5);
        System.out.println("t-distribution (10 df): " + t10);
        System.out.println("t-distribution (30 df): " + t30);
        
        // Statistics comparison
        System.out.println("Statistics comparison:");
        System.out.printf("df=5 - Mean: %.4f, Std: %.4f%n", t5.mean(), t5.std());
        System.out.printf("df=10 - Mean: %.4f, Std: %.4f%n", t10.mean(), t10.std());
        System.out.printf("df=30 - Mean: %.4f, Std: %.4f%n", t30.mean(), t30.std());
        
        // Critical value calculation (for hypothesis testing)
        System.out.println("Critical value calculation (95% confidence level):");
        double alpha = 0.05;
        System.out.printf("t(5) critical value: %.4f%n", t5.ppf(1.0 - alpha/2.0));
        System.out.printf("t(10) critical value: %.4f%n", t10.ppf(1.0 - alpha/2.0));
        System.out.printf("t(30) critical value: %.4f%n", t30.ppf(1.0 - alpha/2.0));
    }
}
```

### Chi-Squared Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.Chi2Distribution;
import com.yishape.lab.math.stats.Stats;
public class ChiSquaredDistributionApplicationExample {
    public static void main(String[] args) {
        // Create chi-squared distributions with different degrees of freedom
        Chi2Distribution chi2_1 = Stats.chi2(1.0);
        Chi2Distribution chi2_5 = Stats.chi2(5.0);
        Chi2Distribution chi2_10 = Stats.chi2(10.0);
        
        System.out.println("=== Chi-Squared Distribution Comparison ===");
        System.out.println("Chi-squared distribution (1 df): " + chi2_1);
        System.out.println("Chi-squared distribution (5 df): " + chi2_5);
        System.out.println("Chi-squared distribution (10 df): " + chi2_10);
        
        // Statistics comparison
        System.out.println("Statistics comparison:");
        System.out.printf("df=1 - Mean: %.4f, Std: %.4f%n", chi2_1.mean(), chi2_1.std());
        System.out.printf("df=5 - Mean: %.4f, Std: %.4f%n", chi2_5.mean(), chi2_5.std());
        System.out.printf("df=10 - Mean: %.4f, Std: %.4f%n", chi2_10.mean(), chi2_10.std());
        
        // Critical value calculation
        System.out.println("Critical value calculation (95% confidence level):");
        double alpha = 0.05;
        System.out.printf("χ²(1) critical value: %.4f%n", chi2_1.ppf(1.0 - alpha));
        System.out.printf("χ²(5) critical value: %.4f%n", chi2_5.ppf(1.0 - alpha));
        System.out.printf("χ²(10) critical value: %.4f%n", chi2_10.ppf(1.0 - alpha));
    }
}
```

### F-Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.FDistribution;
import com.yishape.lab.math.stats.Stats;
public class FDistributionApplicationExample {
    public static void main(String[] args) {
        // Create F-distributions with different degrees of freedom
        FDistribution f1 = Stats.f(5.0, 10.0);
        FDistribution f2 = Stats.f(10.0, 5.0);
        FDistribution f3 = Stats.f(20.0, 20.0);
        
        System.out.println("=== F-Distribution Comparison ===");
        System.out.println("F-distribution (5,10 df): " + f1);
        System.out.println("F-distribution (10,5 df): " + f2);
        System.out.println("F-distribution (20,20 df): " + f3);
        
        // Statistics comparison
        System.out.println("Statistics comparison:");
        System.out.printf("F(5,10) - Mean: %.4f%n", f1.mean());
        System.out.printf("F(10,5) - Mean: %.4f%n", f2.mean());
        System.out.printf("F(20,20) - Mean: %.4f%n", f3.mean());
        
        // Critical value calculation
        System.out.println("Critical value calculation (95% confidence level):");
        double alpha = 0.05;
        System.out.printf("F(5,10) critical value: %.4f%n", f1.ppf(1.0 - alpha));
        System.out.printf("F(10,5) critical value: %.4f%n", f2.ppf(1.0 - alpha));
        System.out.printf("F(20,20) critical value: %.4f%n", f3.ppf(1.0 - alpha));
    }
}
```

### Poisson Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.PoissonDistribution;
import com.yishape.lab.math.stats.Stats;
public class PoissonDistributionApplicationExample {
    public static void main(String[] args) {
        // Create Poisson distribution (λ = 3)
        PoissonDistribution poisson = Stats.poisson(3.0);
        System.out.println("Poisson distribution (λ=3): " + poisson);
        
        // Basic statistics
        System.out.println("Mean: " + poisson.mean());
        System.out.println("Variance: " + poisson.var());
        System.out.println("Standard deviation: " + poisson.std());
        
        // Probability mass function
        System.out.println("Probability mass function:");
        for (int k = 0; k <= 10; k++) {
            System.out.printf("P(X = %d) = %.4f%n", k, poisson.pmf(k));
        }
        
        // Cumulative distribution function
        System.out.println("Cumulative distribution function:");
        for (int k = 0; k <= 10; k++) {
            System.out.printf("P(X ≤ %d) = %.4f%n", k, poisson.cdf(k));
        }
        
        // Random sampling
        System.out.println("Random sampling:");
        int[] samples = new int[1000];
        for (int i = 0; i < 1000; i++) {
            samples[i] = (int) poisson.sample();
        }
        
        // Calculate sample statistics
        double sampleMean = 0;
        for (int sample : samples) {
            sampleMean += sample;
        }
        sampleMean /= samples.length;
        
        System.out.printf("Sample mean: %.4f (theoretical: %.4f)%n", sampleMean, poisson.mean());
    }
}
```

---

## Part 4: Advanced Applications (Level 4 - Advanced Applications)

### Parameter Estimation

```java
import com.yishape.lab.math.stats.testing.ParameterEstimation;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.math.stats.Stats;
public class ParameterEstimationExample {
    public static void main(String[] args) {
        // Generate sample data
        NormalDistribution trueDist = Stats.norm(10.0, 2.0);
        double[] samples = trueDist.sample(100);
        IVector<Double> sampleVector = Linalg.vector(samples);
        
        System.out.println("=== Parameter Estimation Example ===");
        System.out.println("True parameters: μ=10.0, σ=2.0");
        System.out.println("Sample size: " + sampleVector.length());
        System.out.println("Sample mean: " + sampleVector.meanValue());
        System.out.println("Sample standard deviation: " + sampleVector.stdValue());
        
        // Parameter estimation
        ParameterEstimation estimator = new ParameterEstimation();
        
        // Mean confidence interval estimation (using t-distribution)
        Tuple2<Double, Double> meanCI = estimator.estimateMeanIntevalWithT(sampleVector, 0.95);
        System.out.println("Mean 95% confidence interval: [" + meanCI._1 + ", " + meanCI._2 + "]");
        
        // Variance confidence interval estimation (using chi-squared distribution)
        Tuple2<Double, Double> varCI = estimator.estimateVarIntevalWithChi2(sampleVector, 0.95);
        System.out.println("Variance 95% confidence interval: [" + varCI._1 + ", " + varCI._2 + "]");
        
        // Check if true parameters are within confidence intervals
        System.out.println("Parameter validation:");
        System.out.println("True mean in confidence interval: " + (meanCI._1 <= 10.0 && 10.0 <= meanCI._2));
        System.out.println("True variance in confidence interval: " + (varCI._1 <= 4.0 && 4.0 <= varCI._2));
    }
}
```

### Hypothesis Testing

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.testing.HypothesisTesting;
import com.yishape.lab.math.stats.testing.TestingResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class HypothesisTestingExample {
    public static void main(String[] args) {
        // Generate sample data
        NormalDistribution trueDist = Stats.norm(10.0, 2.0);
        double[] samples = trueDist.sample(50);
        IVector<Double> sampleVector = Linalg.vector(samples);
        
        System.out.println("=== Hypothesis Testing Example ===");
        System.out.println("Sample data:");
        System.out.println("Sample mean: " + sampleVector.meanValue());
        System.out.println("Sample standard deviation: " + sampleVector.stdValue());
        
        // Hypothesis testing
        HypothesisTesting tester = new HypothesisTesting();
        
        // Test if mean equals 10.0
        TestingResult meanTest = tester.testMeanEqualWithT(10.0, sampleVector, 0.95);
        System.out.println("Mean test (H0: μ = 10.0):");
        System.out.println("Test result: " + (meanTest.pass ? "Do not reject H0" : "Reject H0"));
        System.out.println("p-value: " + meanTest.p);
        System.out.println("Confidence interval: [" + meanTest.criticalInteval._1 + ", " + meanTest.criticalInteval._2 + "]");
        
        // Test if variance equals 4.0
        TestingResult varTest = tester.testVarEqualWithChi2(4.0, sampleVector, 0.95);
        System.out.println("Variance test (H0: σ² = 4.0):");
        System.out.println("Test result: " + (varTest.pass ? "Do not reject H0" : "Reject H0"));
        System.out.println("p-value: " + varTest.p);
        System.out.println("Confidence interval: [" + varTest.criticalInteval._1 + ", " + varTest.criticalInteval._2 + "]");
    }
}
```

### Binomial Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.BinomialDistribution;
import com.yishape.lab.math.stats.Stats;
public class BinomialDistributionApplicationExample {
    public static void main(String[] args) {
        // Create binomial distribution (n=100, p=0.3)
        BinomialDistribution binomial = Stats.binomial(100, 0.3);
        System.out.println("Binomial distribution (n=100, p=0.3): " + binomial);
        
        // Basic statistics
        System.out.println("Mean: " + binomial.mean());
        System.out.println("Variance: " + binomial.var());
        System.out.println("Standard deviation: " + binomial.std());
        
        // Probability mass function
        System.out.println("Probability mass function:");
        for (int k = 20; k <= 40; k += 5) {
            System.out.printf("P(X = %d) = %.4f%n", k, binomial.pmf(k));
        }
        
        // Cumulative distribution function
        System.out.println("Cumulative distribution function:");
        for (int k = 20; k <= 40; k += 5) {
            System.out.printf("P(X ≤ %d) = %.4f%n", k, binomial.cdf(k));
        }
        
        // Random sampling
        System.out.println("Random sampling:");
        int[] samples = new int[1000];
        for (int i = 0; i < 1000; i++) {
            samples[i] = (int) binomial.sample();
        }
        
        // Calculate sample statistics
        double sampleMean = 0;
        for (int sample : samples) {
            sampleMean += sample;
        }
        sampleMean /= samples.length;
        
        System.out.printf("Sample mean: %.4f (theoretical: %.4f)%n", sampleMean, binomial.mean());
    }
}
```

---

## Part 5: Professional Applications (Level 5 - Professional Applications)

### Quality Control Analysis

```java
import com.yishape.lab.math.stats.testing.ParameterEstimation;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.testing.HypothesisTesting;
import com.yishape.lab.math.stats.testing.TestingResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.math.stats.Stats;
public class QualityControlAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== Quality Control Statistical Analysis Example ===");
        
        // Simulate product weight data in production process
        // Assume product weight follows normal distribution with mean=100g, std=2g
        NormalDistribution targetDist = Stats.norm(100.0, 2.0);
        
        // Generate sample data (simulate actual measurement results)
        double[] measurements = targetDist.sample(50);
        IVector<Double> sample = Linalg.vector(measurements);
        
        System.out.println("Product weight measurement data:");
        System.out.println("Sample size: " + sample.length());
        System.out.println("Sample mean: " + sample.meanValue());
        System.out.println("Sample standard deviation: " + sample.stdValue());
        System.out.println("Minimum: " + sample.minValue());
        System.out.println("Maximum: " + sample.maxValue());
        
        // Parameter estimation
        ParameterEstimation estimator = new ParameterEstimation();
        Tuple2<Double, Double> meanCI = estimator.estimateMeanIntevalWithT(sample, 0.95);
        Tuple2<Double, Double> varCI = estimator.estimateVarIntevalWithChi2(sample, 0.95);
        
        System.out.println("Parameter estimation results:");
        System.out.println("Mean 95% confidence interval: [" + meanCI._1 + ", " + meanCI._2 + "]");
        System.out.println("Variance 95% confidence interval: [" + varCI._1 + ", " + varCI._2 + "]");
        
        // Hypothesis testing
        HypothesisTesting tester = new HypothesisTesting();
        
        // Test if mean equals target value 100g
        TestingResult meanTest = tester.testMeanEqualWithT(100.0, sample, 0.95);
        System.out.println("Mean test (H0: μ = 100g):");
        System.out.println("Test result: " + (meanTest.pass ? "✓ Production process normal" : "✗ Production process abnormal"));
        System.out.println("p-value: " + meanTest.p);
        
        // Test if variance equals target value 4.0
        TestingResult varTest = tester.testVarEqualWithChi2(4.0, sample, 0.95);
        System.out.println("Variance test (H0: σ² = 4.0):");
        System.out.println("Test result: " + (varTest.pass ? "✓ Process stability normal" : "✗ Process stability abnormal"));
        System.out.println("p-value: " + varTest.p);
        
        // Calculate defective product probability
        NormalDistribution estimatedDist = Stats.norm(sample.meanValue(), sample.stdValue());
        double lowerLimit = 95.0;  // Lower limit
        double upperLimit = 105.0; // Upper limit
        
        double probBelowLower = estimatedDist.cdf(lowerLimit);
        double probAboveUpper = 1.0 - estimatedDist.cdf(upperLimit);
        double defectProb = probBelowLower + probAboveUpper;
        
        System.out.println("Quality analysis:");
        System.out.println("Defect probability: " + (defectProb * 100) + "%");
        System.out.println("Below lower limit probability: " + (probBelowLower * 100) + "%");
        System.out.println("Above upper limit probability: " + (probAboveUpper * 100) + "%");
    }
}
```

### Financial Risk Assessment

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import com.yishape.lab.math.stats.Stats;
public class FinancialRiskAssessmentExample {
    public static void main(String[] args) {
        System.out.println("=== Financial Risk Assessment Example ===");
        
        // Simulate stock return data (assume normal distribution)
        NormalDistribution returnDist = Stats.norm(0.001, 0.02); // Daily return: mean 0.1%, std 2%
        double[] dailyReturns = returnDist.sample(252); // One year of trading day data
        IVector<Double> returns = Linalg.vector(dailyReturns);
        
        System.out.println("Stock return statistics:");
        System.out.println("Sample size: " + returns.length());
        System.out.println("Average daily return: " + (returns.meanValue() * 100) + "%");
        System.out.println("Return standard deviation: " + (returns.stdValue() * 100) + "%");
        System.out.println("Minimum daily return: " + (returns.minValue() * 100) + "%");
        System.out.println("Maximum daily return: " + (returns.maxValue() * 100) + "%");
        
        // Calculate VaR (Value at Risk)
        double[] sortedReturns = dailyReturns.clone();
        Arrays.sort(sortedReturns);
        
        int var95Index = (int) (sortedReturns.length * 0.05);
        int var99Index = (int) (sortedReturns.length * 0.01);
        
        double var95 = sortedReturns[var95Index];
        double var99 = sortedReturns[var99Index];
        
        System.out.println("Risk measures:");
        System.out.println("VaR 95%: " + (var95 * 100) + "%");
        System.out.println("VaR 99%: " + (var99 * 100) + "%");
        
        // Calculate theoretical VaR using normal distribution
        NormalDistribution estimatedDist = Stats.norm(returns.meanValue(), returns.stdValue());
        double theoreticalVar95 = estimatedDist.ppf(0.05);
        double theoreticalVar99 = estimatedDist.ppf(0.01);
        
        System.out.println("Theoretical VaR (based on normal distribution):");
        System.out.println("VaR 95%: " + (theoreticalVar95 * 100) + "%");
        System.out.println("VaR 99%: " + (theoreticalVar99 * 100) + "%");
        
        // Calculate maximum drawdown
        double maxDrawdown = calculateMaxDrawdown(dailyReturns);
        System.out.println("Maximum drawdown: " + (maxDrawdown * 100) + "%");
        
        // Calculate Sharpe ratio
        double riskFreeRate = 0.03 / 252; // Annual risk-free rate 3%, converted to daily rate
        double sharpeRatio = (returns.meanValue() - riskFreeRate) / returns.stdValue();
        System.out.println("Sharpe ratio: " + sharpeRatio);
    }
    
    private static double calculateMaxDrawdown(double[] returns) {
        double maxDrawdown = 0.0;
        double peak = 0.0;
        double cumulative = 0.0;
        
        for (double ret : returns) {
            cumulative += ret;
            if (cumulative > peak) {
                peak = cumulative;
            }
            double drawdown = peak - cumulative;
            if (drawdown > maxDrawdown) {
                maxDrawdown = drawdown;
            }
        }
        
        return maxDrawdown;
    }
}
```

### Reliability Analysis

```java
import com.yishape.lab.math.stats.distribution.ExponentialDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class ReliabilityAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== Reliability Analysis Example ===");
        
        // Simulate equipment failure time data (assume exponential distribution)
        ExponentialDistribution failureDist = Stats.exponential(0.01); // Failure rate λ=0.01/hour
        double[] failureTimes = failureDist.sample(100); // 100 failure time samples
        IVector<Double> failures = Linalg.vector(failureTimes);
        
        System.out.println("Equipment failure time statistics:");
        System.out.println("Sample size: " + failures.length());
        System.out.println("Average failure time: " + failures.meanValue() + " hours");
        System.out.println("Failure time std dev: " + failures.stdValue() + " hours");
        System.out.println("Shortest failure time: " + failures.minValue() + " hours");
        System.out.println("Longest failure time: " + failures.maxValue() + " hours");
        
        // Calculate reliability indicators
        double estimatedLambda = 1.0 / failures.meanValue();
        System.out.println("Reliability indicators:");
        System.out.println("Estimated failure rate: " + estimatedLambda + " /hour");
        System.out.println("Mean Time Between Failures (MTBF): " + failures.meanValue() + " hours");
        
        // Calculate reliability at different time points
        double[] timePoints = {10, 50, 100, 200, 500};
        System.out.println("Reliability function R(t) = e^(-λt):");
        for (double t : timePoints) {
            double reliability = (double) Math.exp(-estimatedLambda * t);
            System.out.println("  R(" + t + ") = " + reliability);
        }
        
        // Calculate failure probability density
        System.out.println("Failure probability density f(t) = λe^(-λt):");
        for (double t : timePoints) {
            double density = estimatedLambda * (double) Math.exp(-estimatedLambda * t);
            System.out.println("  f(" + t + ") = " + density);
        }
        
        // Calculate cumulative failure probability
        System.out.println("Cumulative failure probability F(t) = 1 - e^(-λt):");
        for (double t : timePoints) {
            double cumulativeProb = 1.0 - (double) Math.exp(-estimatedLambda * t);
            System.out.println("  F(" + t + ") = " + cumulativeProb);
        }
        
        // Calculate median failure time
        double medianTime = (double) (Math.log(2) / estimatedLambda);
        System.out.println("Median failure time: " + medianTime + " hours");
    }
}
```

### Experimental Design Analysis

```java
import com.yishape.lab.math.stats.distribution.BinomialDistribution;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.Stats;
public class ExperimentalDesignAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== Experimental Design Analysis Example ===");
        
        // Simulate A/B test data
        // Control group: 5% conversion rate
        BinomialDistribution controlDist = Stats.binomial(1000, 0.05);
        int controlConversions = (int) controlDist.sample();
        
        // Treatment group: 6% conversion rate
        BinomialDistribution treatmentDist = Stats.binomial(1000, 0.06);
        int treatmentConversions = (int) treatmentDist.sample();
        
        System.out.println("A/B test results:");
        System.out.println("Control group conversions: " + controlConversions + "/1000");
        System.out.println("Treatment group conversions: " + treatmentConversions + "/1000");
        System.out.println("Control group conversion rate: " + (controlConversions / 1000.0 * 100) + "%");
        System.out.println("Treatment group conversion rate: " + (treatmentConversions / 1000.0 * 100) + "%");
        
        // Calculate conversion rate difference
        double controlRate = controlConversions / 1000.0;
        double treatmentRate = treatmentConversions / 1000.0;
        double rateDifference = treatmentRate - controlRate;
        
        System.out.println("Conversion rate difference: " + (rateDifference * 100) + "%");
        
        // Calculate confidence interval
        double controlStdError = (double) Math.sqrt(controlRate * (1 - controlRate) / 1000);
        double treatmentStdError = (double) Math.sqrt(treatmentRate * (1 - treatmentRate) / 1000);
        double diffStdError = (double) Math.sqrt(controlStdError * controlStdError + treatmentStdError * treatmentStdError);
        
        // Use normal distribution approximation
        NormalDistribution diffDist = Stats.norm(rateDifference, diffStdError);
        double lowerBound = diffDist.ppf(0.025);
        double upperBound = diffDist.ppf(0.975);
        
        System.out.println("Conversion rate difference 95% confidence interval:");
        System.out.println("  [" + (lowerBound * 100) + "%, " + (upperBound * 100) + "%]");

        // Hypothesis test for H0: conversion rate difference = 0.
        // z-statistic = observed difference / SE(difference); |z| > 1.96
        // rejects at 95% confidence (equivalently, the 95% CI excludes 0).
        double zStat = rateDifference / diffStdError;
        System.out.println("Hypothesis test (H0: conversion rate difference = 0):");
        System.out.println("  z-statistic (standardized effect): " + zStat);
        System.out.println("  Decision: " + (Math.abs(zStat) > 1.96 ? "Reject H0" : "Do not reject H0"));
    }
}
```

### Analysis of Variance (ANOVA) Applications

```java
import com.yishape.lab.math.stats.anova.RepeatedMeasuresANOVAResult;
import com.yishape.lab.math.stats.anova.TwoWayANOVAResult;
import com.yishape.lab.math.stats.anova.ANOVAResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.Stats;
public class ANOVAApplicationExample {
    public static void main(String[] args) {
        System.out.println("=== Analysis of Variance (ANOVA) Application Example ===");
        
        // One-way ANOVA example
        demonstrateOneWayANOVA();
        
        // Two-way ANOVA example
        demonstrateTwoWayANOVA();
        
        // Repeated measures ANOVA example
        demonstrateRepeatedMeasuresANOVA();
        
        // Assumption tests example
        demonstrateAssumptionTests();
    }
    
    public static void demonstrateOneWayANOVA() {
        System.out.println("One-Way ANOVA Example ---");
        
        // Create data for three groups
        // Assume studying the impact of different teaching methods on student performance
        IVector<Double> traditionalMethod = Linalg.vector(new double[]{75, 78, 82, 85, 88, 90, 92, 95});
        IVector<Double> onlineMethod = Linalg.vector(new double[]{70, 73, 76, 79, 82, 85, 87, 90});
        IVector<Double> hybridMethod = Linalg.vector(new double[]{80, 83, 86, 89, 92, 95, 97, 100});
        
        System.out.println("Teaching method data:");
        System.out.println("Traditional method: " + traditionalMethod.meanValue() + " ± " + traditionalMethod.stdValue());
        System.out.println("Online method: " + onlineMethod.meanValue() + " ± " + onlineMethod.stdValue());
        System.out.println("Hybrid method: " + hybridMethod.meanValue() + " ± " + hybridMethod.stdValue());
        
        // Perform one-way ANOVA
        ANOVAResult result = Stats.anova.performOneWayANOVA(traditionalMethod, onlineMethod, hybridMethod);
        
        // Note: ANOVAResult fields (fStatistic, p, ssBetween, ssWithin, ssTotal)
        // are package-private with no public getters. See Statistics-Operations.md
        // for the API caveat.
        System.out.println("One-way ANOVA completed (result fields are package-private)");
        
        // Perform Tukey HSD multiple comparisons
        Stats.anova.performTukeyHSD(traditionalMethod, onlineMethod, hybridMethod);
    }
    
    public static void demonstrateTwoWayANOVA() {
        System.out.println("Two-Way ANOVA Example ---");
        
        // Create two-factor data [teaching method][learning style]
        // Factor A: Teaching method (Traditional vs Online)
        // Factor B: Learning style (Visual vs Auditory)
        double[][][] data = {
            // Traditional method
            {{85, 87, 89, 91}, {78, 80, 82, 84}},  // Visual, Auditory
            // Online method
            {{88, 90, 92, 94}, {81, 83, 85, 87}}   // Visual, Auditory
        };
        
        System.out.println("Two-factor experimental design:");
        System.out.println("Factor A: Teaching method (Traditional vs Online)");
        System.out.println("Factor B: Learning style (Visual vs Auditory)");
        
        // Perform two-way ANOVA
        TwoWayANOVAResult result = Stats.anova.performTwoWayANOVA(data);
        
        // Note: TwoWayANOVAResult fields are package-private with no public getters.
        System.out.println("Two-way ANOVA completed (result fields are package-private)");
    }
    
    public static void demonstrateRepeatedMeasuresANOVA() {
        System.out.println("Repeated Measures ANOVA Example ---");
        
        // Create repeated measures data [subjects][time points]
        // Study skill level changes before, during, and after training
        double[][] data = {
            {60, 65, 70, 75},  // Subject 1: Pre-training, During training, Post-training, Follow-up
            {55, 62, 68, 72},  // Subject 2
            {58, 64, 69, 74},  // Subject 3
            {62, 67, 72, 77},  // Subject 4
            {57, 63, 68, 73}   // Subject 5
        };
        
        System.out.println("Repeated measures experimental design:");
        System.out.println("Number of subjects: " + data.length);
        System.out.println("Number of time points: " + data[0].length);
        System.out.println("Time points: Pre-training, During training, Post-training, Follow-up");
        
        // Perform repeated measures ANOVA
        RepeatedMeasuresANOVAResult result = Stats.anova.performRepeatedMeasuresANOVA(data);
        
        // Note: RepeatedMeasuresANOVAResult fields are package-private with no public getters.
        System.out.println("Repeated measures ANOVA completed (result fields are package-private)");
    }
    
    public static void demonstrateAssumptionTests() {
        System.out.println("Assumption Tests Example ---");
        
        // Create sample data
        IVector<Double> sample1 = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7});
        IVector<Double> sample2 = Linalg.vector(new double[]{2.1, 3.2, 2.8, 4.1, 3.5});
        IVector<Double> sample3 = Linalg.vector(new double[]{3.2, 4.1, 3.8, 5.2, 4.6});
        
        System.out.println("Assumption tests:");
        
        // Normality test
        System.out.println("Normality Test:");
        boolean isNormal1 = Stats.anova.testNormality(sample1);
        boolean isNormal2 = Stats.anova.testNormality(sample2);
        boolean isNormal3 = Stats.anova.testNormality(sample3);
        
        System.out.println("Sample 1 normality: " + (isNormal1 ? "Pass" : "Fail"));
        System.out.println("Sample 2 normality: " + (isNormal2 ? "Pass" : "Fail"));
        System.out.println("Sample 3 normality: " + (isNormal3 ? "Pass" : "Fail"));
        
        // Homogeneity of variance test
        System.out.println("Homogeneity of Variance Test:");
        boolean isHomogeneous = Stats.anova.testHomogeneityOfVariance(sample1, sample2, sample3);
        System.out.println("Variance homogeneity: " + (isHomogeneous ? "Pass" : "Fail"));
        
        // Provide recommendations
        System.out.println("Analysis Recommendations:");
        if (isNormal1 && isNormal2 && isNormal3 && isHomogeneous) {
            System.out.println("All assumptions met, parametric tests can be used");
        } else {
            System.out.println("Some assumptions not met, non-parametric tests recommended");
        }
    }
}
```

### Monte Carlo Simulation

```java
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import java.util.Arrays;
import com.yishape.lab.math.stats.Stats;
public class MonteCarloSimulationExample {
    public static void main(String[] args) {
        System.out.println("=== Monte Carlo Simulation Example ===");
        
        // Option pricing simulation
        simulateOptionPricing();
        
        // Risk assessment simulation
        simulateRiskAssessment();
        
        // Quality control simulation
        simulateQualityControl();
    }
    
    public static void simulateOptionPricing() {
        System.out.println("Option Pricing Monte Carlo Simulation ---");
        
        // Parameter settings
        double S0 = 100.0;      // Current stock price
        double K = 105.0;       // Strike price
        double r = 0.05;        // Risk-free rate
        double sigma = 0.2;     // Volatility
        double T = 1.0;         // Time to maturity
        int nSimulations = 100000;
        
        // Create normal distribution
        NormalDistribution normal = Stats.norm();
        
        double[] payoffs = new double[nSimulations];
        
        // Monte Carlo simulation
        for (int i = 0; i < nSimulations; i++) {
            double z = normal.sample();
            double ST = S0 * (double) Math.exp((r - 0.5 * sigma * sigma) * T + sigma * (double) Math.sqrt(T) * z);
            payoffs[i] = Math.max(ST - K, 0.0); // Call option
        }
        
        // Calculate option price
        double optionPrice = calculateMean(payoffs) * (double) Math.exp(-r * T);
        
        System.out.printf("Number of simulations: %d%n", nSimulations);
        System.out.printf("Option price: %.4f%n", optionPrice);
        System.out.printf("Standard deviation: %.4f%n", calculateStd(payoffs));
    }
    
    public static void simulateRiskAssessment() {
        System.out.println("Risk Assessment Monte Carlo Simulation ---");
        
        // Portfolio parameters (annual)
        double[] weights = {0.4, 0.3, 0.3};       // Weights
        double[] annualMeans = {0.08, 0.12, 0.06}; // Annual expected returns
        double[] annualStds = {0.15, 0.25, 0.10};  // Annual standard deviations
        int nSimulations = 50000;
        int timeHorizon = 252; // Trading days

        // Daily parameters: mean scales by 1/252, volatility by 1/sqrt(252)
        NormalDistribution[] distributions = new NormalDistribution[3];
        for (int i = 0; i < 3; i++) {
            double dailyMean = annualMeans[i] / timeHorizon;
            double dailyStd = annualStds[i] / Math.sqrt(timeHorizon);
            distributions[i] = Stats.norm(dailyMean, dailyStd);
        }

        double[] portfolioDailyReturns = new double[nSimulations];

        // Monte Carlo simulation: one daily portfolio return per draw
        for (int sim = 0; sim < nSimulations; sim++) {
            double dailyReturn = 0.0;
            for (int i = 0; i < 3; i++) {
                dailyReturn += weights[i] * distributions[i].sample();
            }
            portfolioDailyReturns[sim] = dailyReturn;
        }

        // Calculate risk metrics on daily portfolio returns
        double meanReturn = calculateMean(portfolioDailyReturns);
        double stdReturn = calculateStd(portfolioDailyReturns);
        double var95 = calculatePercentile(portfolioDailyReturns, 0.05);
        double var99 = calculatePercentile(portfolioDailyReturns, 0.01);

        System.out.printf("Expected daily return: %.4f%n", meanReturn);
        System.out.printf("Daily return standard deviation: %.4f%n", stdReturn);
        System.out.printf("95%% daily VaR: %.4f%n", var95);
        System.out.printf("99%% daily VaR: %.4f%n", var99);
    }
    
    public static void simulateQualityControl() {
        System.out.println("Quality Control Monte Carlo Simulation ---");
        
        // Quality control parameters
        double targetMean = 100.0;     // Target mean
        double targetStd = 5.0;        // Target standard deviation
        double specLower = 90.0;       // Specification lower limit
        double specUpper = 110.0;      // Specification upper limit
        int nSimulations = 100000;
        int sampleSize = 30;
        
        // Create normal distribution
        NormalDistribution normal = Stats.norm(targetMean, targetStd);
        
        int defectCount = 0;
        
        // Monte Carlo simulation
        for (int sim = 0; sim < nSimulations; sim++) {
            double[] sample = normal.sample(sampleSize);
            
            // Check for defective products
            boolean hasDefect = false;
            for (double value : sample) {
                if (value < specLower || value > specUpper) {
                    hasDefect = true;
                    break;
                }
            }
            
            if (hasDefect) {
                defectCount++;
            }
        }
        
        double defectRate = (double) defectCount / nSimulations;
        System.out.printf("Number of simulations: %d%n", nSimulations);
        System.out.printf("Sample size: %d%n", sampleSize);
        System.out.printf("Defect rate: %.4f%%%n", defectRate * 100);
    }
    
    // Helper methods
    private static double calculateMean(double[] data) {
        double sum = 0;
        for (double value : data) {
            sum += value;
        }
        return sum / data.length;
    }
    
    private static double calculateStd(double[] data) {
        double mean = calculateMean(data);
        double sumSquaredDiff = 0;
        for (double value : data) {
            double diff = value - mean;
            sumSquaredDiff += diff * diff;
        }
        return (double) Math.sqrt(sumSquaredDiff / data.length);
    }
    
    private static double calculatePercentile(double[] data, double percentile) {
        double[] sorted = data.clone();
        Arrays.sort(sorted);
        int index = (int) (sorted.length * percentile);
        return sorted[index];
    }
}
```

---

## Part 6: Advanced Statistical Modeling (Level 6 - Advanced Statistical Modeling)

### Multivariate Distribution Applications

```java
import com.yishape.lab.math.stats.distribution.multiv.MultivariateUniformDistribution;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateNormalDistribution;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateDistributions;
import com.yishape.lab.math.stats.distribution.multiv.MultivariateTDistribution;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.List;
public class MultivariateDistributionExample {
    public static void main(String[] args) {
        System.out.println("=== Multivariate Distribution Application Example ===");
        
        // Multivariate normal distribution example
        demonstrateMultivariateNormal();
        
        // Multivariate t-distribution example
        demonstrateMultivariateT();
        
        // Multivariate uniform distribution example
        demonstrateMultivariateUniform();
    }
    
    public static void demonstrateMultivariateNormal() {
        System.out.println("Multivariate Normal Distribution Example ---");
        
        // Create 3D multivariate normal distribution
        double[] mean = {1.0, 2.0, 3.0};
        double[][] covariance = {
            {1.0, 0.5, 0.2},
            {0.5, 1.0, 0.3},
            {0.2, 0.3, 1.0}
        };
        
        MultivariateNormalDistribution mvn = MultivariateDistributions.normal(mean, covariance);
        
        System.out.println("Multivariate normal distribution parameters:");
        System.out.println("Mean vector: " + Arrays.toString(mean));
        System.out.println("Covariance matrix:");
        for (double[] row : covariance) {
            System.out.println("    " + Arrays.toString(row));
        }
        
        // Calculate probability density function
        double[] x = {1.5, 2.5, 3.5};
        double pdfValue = mvn.pdf(Linalg.vector(x));
        System.out.println("PDF value: " + pdfValue);
        
        // Generate random samples
        List<IVector<Double>> samples = mvn.sample(1000);
        System.out.println("Generated " + samples.size() + " random samples");
        
        // Calculate sample statistics
        IVector<Double> sample1 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(0)).toArray());
        IVector<Double> sample2 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(1)).toArray());
        IVector<Double> sample3 = Linalg.vector(samples.stream().mapToDouble(s -> s.get(2)).toArray());
        
        System.out.println("Sample statistics:");
        System.out.println("Dim 1 mean: " + sample1.meanValue() + " (theoretical: " + mean[0] + ")");
        System.out.println("Dim 2 mean: " + sample2.meanValue() + " (theoretical: " + mean[1] + ")");
        System.out.println("Dim 3 mean: " + sample3.meanValue() + " (theoretical: " + mean[2] + ")");
    }
    
    public static void demonstrateMultivariateT() {
        System.out.println("Multivariate t-Distribution Example ---");
        
        // Create 2D multivariate t-distribution
        IVector<Double> mean = Linalg.vector(new double[]{0.0, 0.0});
        IMatrix<Double> scale = Linalg.eye(2);
        double degreesOfFreedom = 5.0;
        
        MultivariateTDistribution mvt = MultivariateDistributions.t(mean, scale, degreesOfFreedom);
        
        System.out.println("Multivariate t-distribution parameters:");
        System.out.println("Degrees of freedom: " + degreesOfFreedom);
        
        // Calculate probability density function
        double[] x = {1.0, 2.0};
        double pdfValue = mvt.pdf(Linalg.vector(x));
        System.out.println("PDF value: " + pdfValue);
        
        // Generate random samples
        List<IVector<Double>> samples = mvt.sample(1000);
        System.out.println("Generated " + samples.size() + " random samples");
    }
    
    public static void demonstrateMultivariateUniform() {
        System.out.println("Multivariate Uniform Distribution Example ---");
        
        // Create 2D multivariate uniform distribution
        double[] low = {0.0, 0.0};
        double[] high = {1.0, 2.0};
        
        MultivariateUniformDistribution mvu = MultivariateDistributions.uniform(Linalg.vector(low), Linalg.vector(high));
        
        System.out.println("Multivariate uniform distribution parameters:");
        System.out.println("Lower bound: " + Arrays.toString(low));
        System.out.println("Upper bound: " + Arrays.toString(high));
        
        // Calculate probability density function
        double[] x = {0.5, 1.0};
        double pdfValue = mvu.pdf(Linalg.vector(x));
        System.out.println("PDF value: " + pdfValue);
        
        // Generate random samples
        List<IVector<Double>> samples = mvu.sample(1000);
        System.out.println("Generated " + samples.size() + " random samples");
    }
}
```

### Gaussian Mixture Model Applications

```java
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class GaussianMixtureModelExample {
    public static void main(String[] args) {
        System.out.println("=== Gaussian Mixture Model Application Example ===");
        
        // Create and train GMM
        demonstrateGMMTraining();
        
        // Clustering analysis
        demonstrateClustering();
        
        // Density estimation
        demonstrateDensityEstimation();
    }
    
    public static void demonstrateGMMTraining() {
        System.out.println("GMM Training Example ---");
        
        // Create simulated data
        double[][] data = generateSimulatedData();
        
        System.out.println("Training data: " + data.length + " samples, " + data[0].length + " dimensions");
        
        // Create GMM model
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2); // 3 components, 2-D data
        
        // Train model using EM algorithm
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        EMAlgorithm.EMResult result = em.fit(dataList, gmm);
        
        System.out.println("Training results:");
        System.out.println("Converged: " + result.converged);
        System.out.println("Iterations: " + result.iterations);
        System.out.println("Final log-likelihood: " + result.logLikelihood);
        
        // Display model parameters
        System.out.println("Model parameters:");
        for (int i = 0; i < gmm.getNumComponents(); i++) {
            System.out.println("Component " + i + " weight: " + gmm.getWeights().get(i));
        }
    }
    
    public static void demonstrateClustering() {
        System.out.println("Clustering Analysis Example ---");

        // Generate simulated data and train GMM before predicting
        double[][] data = generateSimulatedData();
        GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        em.fit(dataList, gmm);

        // Prepare test data
        double[][] testData = {
            {1.2, 2.3}, {1.5, 2.6}, {1.8, 2.9},
            {5.1, 6.2}, {5.4, 6.5}, {5.7, 6.8},
            {9.0, 10.1}, {9.3, 10.4}, {9.6, 10.7}
        };
        
        // Cluster new data
        int[] clusterAssignments = new int[testData.length];
        for (int i = 0; i < testData.length; i++) {
            clusterAssignments[i] = gmm.predictComponent(Linalg.vector(testData[i]));
        }

        System.out.println("Clustering results:");
        for (int i = 0; i < testData.length; i++) {
            System.out.println("Data point " + i + ": " + Arrays.toString(testData[i]) + " -> Cluster " + clusterAssignments[i]);
        }
        
        // Calculate posterior probabilities
        System.out.println("Posterior probabilities:");
        for (int i = 0; i < testData.length; i++) {
            IVector<Double> posteriors = gmm.computePosteriors(Linalg.vector(testData[i]));
            System.out.println("Data point " + i + ": " + posteriors);
        }
    }
    
    public static void demonstrateDensityEstimation() {
        System.out.println("Density Estimation Example ---");

        // Generate simulated data and train GMM before evaluating densities
        double[][] data = generateSimulatedData();
        GaussianMixtureModel gmm = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(dataList);
        em.fit(dataList, gmm);

        // Prepare test data
        double[][] testData = {
            {1.0, 2.0}, {1.5, 2.5}, {2.0, 3.0},
            {5.0, 6.0}, {5.5, 6.5}, {6.0, 7.0}
        };
        
        // Calculate probability density
        double[] densities = new double[testData.length];
        for (int i = 0; i < testData.length; i++) {
            densities[i] = gmm.pdf(Linalg.vector(testData[i]));
            System.out.println("Data point " + i + ": " + Arrays.toString(testData[i]) + " -> Density " + densities[i]);
        }
    }
    
    private static double[][] generateSimulatedData() {
        // Generate simulated clustering data
        double[][] data = new double[300][2];
        Random random = new Random(42);
        
        // First cluster
        for (int i = 0; i < 100; i++) {
            data[i][0] = 1.0 + random.nextGaussian() * 0.5;
            data[i][1] = 2.0 + random.nextGaussian() * 0.5;
        }
        
        // Second cluster
        for (int i = 100; i < 200; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 0.5;
            data[i][1] = 6.0 + random.nextGaussian() * 0.5;
        }
        
        // Third cluster
        for (int i = 200; i < 300; i++) {
            data[i][0] = 9.0 + random.nextGaussian() * 0.5;
            data[i][1] = 10.0 + random.nextGaussian() * 0.5;
        }
        
        return data;
    }
}
```

### EM Algorithm Advanced Applications

```java
import com.yishape.lab.math.stats.distribution.multiv.MultivariateNormalDistribution;
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import java.util.ArrayList;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class EMAlgorithmAdvancedExample {
    public static void main(String[] args) {
        System.out.println("=== EM Algorithm Advanced Application Example ===");
        
        // Parameter estimation example
        demonstrateParameterEstimation();
        
        // Model selection example
        demonstrateModelSelection();
        
        // Convergence analysis example
        demonstrateConvergenceAnalysis();
    }
    
    public static void demonstrateParameterEstimation() {
        System.out.println("Parameter Estimation Example ---");
        
        // Create GMM with known parameters
        List<MultivariateNormalDistribution> trueComponents = new ArrayList<>();
        List<Double> trueWeights = new ArrayList<>();
        
        // First component
        IVector<Double> mean1 = Linalg.vector(new double[]{1.0, 2.0});
        IMatrix<Double> cov1 = Linalg.eye(2);
        trueComponents.add(new MultivariateNormalDistribution(mean1, cov1));
        trueWeights.add(0.4);
        
        // Second component
        IVector<Double> mean2 = Linalg.vector(new double[]{5.0, 6.0});
        IMatrix<Double> cov2 = Linalg.eye(2);
        trueComponents.add(new MultivariateNormalDistribution(mean2, cov2));
        trueWeights.add(0.6);
        
        GaussianMixtureModel trueGMM = new GaussianMixtureModel(trueComponents, trueWeights);
        
        // Generate training data
        List<IVector<Double>> dataList = trueGMM.sample(1000);
        
        System.out.println("True model parameters:");
        for (int i = 0; i < trueGMM.getNumComponents(); i++) {
            System.out.println("Component " + i + " weight: " + trueWeights.get(i));
        }
        
        // Estimate parameters using EM algorithm
        GaussianMixtureModel estimatedGMM = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        estimatedGMM.initializeWithKMeansPlusPlus(dataList);
        EMAlgorithm.EMResult result = em.fit(dataList, estimatedGMM);
        
        System.out.println("Estimation results:");
        System.out.println("Converged: " + result.converged);
        System.out.println("Iterations: " + result.iterations);
        
        System.out.println("Estimated model parameters:");
        for (int i = 0; i < estimatedGMM.getNumComponents(); i++) {
            System.out.println("Component " + i + " weight: " + estimatedGMM.getWeights().get(i));
        }
    }
    
    public static void demonstrateModelSelection() {
        System.out.println("Model Selection Example ---");
        
        // Generate test data
        double[][] data = generateTestData();
        
        // Test different numbers of components
        int[] componentCounts = {1, 2, 3, 4, 5};
        double[] logLikelihoods = new double[componentCounts.length];
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();

        for (int i = 0; i < componentCounts.length; i++) {
            GaussianMixtureModel gmm = new GaussianMixtureModel(componentCounts[i], 2);
            EMAlgorithm em = new EMAlgorithm();
            gmm.initializeWithKMeansPlusPlus(dataList);
            EMAlgorithm.EMResult result = em.fit(dataList, gmm);
            logLikelihoods[i] = result.logLikelihood;
            
            System.out.println("Components: " + componentCounts[i] + ", Log-likelihood: " + logLikelihoods[i]);
        }
        
        // Use AIC for model selection
        double[] aicScores = new double[componentCounts.length];
        for (int i = 0; i < componentCounts.length; i++) {
            int k = componentCounts[i] * 6 - 1; // Number of parameters
            aicScores[i] = 2 * k - 2 * logLikelihoods[i];
        }
        
        int bestModel = 0;
        for (int i = 1; i < aicScores.length; i++) {
            if (aicScores[i] < aicScores[bestModel]) {
                bestModel = i;
            }
        }
        
        System.out.println("Best model: " + componentCounts[bestModel] + " components (AIC = " + aicScores[bestModel] + ")");
    }
    
    public static void demonstrateConvergenceAnalysis() {
        System.out.println("Convergence Analysis Example ---");
        
        // Create test data
        double[][] data = generateTestData();
        
        // Use different convergence thresholds
        double[] tolerances = {1e-3, 1e-4, 1e-5, 1e-6};
        List<IVector<Double>> dataList = Arrays.stream(data).<IVector<Double>>map(Linalg::vector).toList();

        for (double tolerance : tolerances) {
            GaussianMixtureModel gmm = new GaussianMixtureModel(3, 2);
            EMAlgorithm em = new EMAlgorithm(1000, tolerance, false, false, 4);
            gmm.initializeWithKMeansPlusPlus(dataList);
            EMAlgorithm.EMResult result = em.fit(dataList, gmm);
            
            System.out.println("Tolerance: " + tolerance + ", Iterations: " + result.iterations + ", Converged: " + result.converged);
        }
    }
    
    private static double[][] generateTestData() {
        // Generate test data
        double[][] data = new double[200][2];
        Random random = new Random(42);
        
        // Two clusters
        for (int i = 0; i < 100; i++) {
            data[i][0] = 1.0 + random.nextGaussian() * 0.5;
            data[i][1] = 2.0 + random.nextGaussian() * 0.5;
        }
        
        for (int i = 100; i < 200; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 0.5;
            data[i][1] = 6.0 + random.nextGaussian() * 0.5;
        }
        
        return data;
    }
}
```

### Real-World Application Cases

```java
import com.yishape.lab.math.stats.model.GaussianMixtureModel;
import com.yishape.lab.math.stats.model.EMAlgorithm;
import java.util.ArrayList;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import java.util.Arrays;
import java.util.Random;
import java.util.List;
public class RealWorldApplicationExample {
    public static void main(String[] args) {
        System.out.println("=== Real-World Application Cases ===");
        
        // Customer segmentation case
        demonstrateCustomerSegmentation();
        
        // Anomaly detection case
        demonstrateAnomalyDetection();
        
        // Image segmentation case
        demonstrateImageSegmentation();
    }
    
    public static void demonstrateCustomerSegmentation() {
        System.out.println("Customer Segmentation Case ---");
        
        // Simulate customer data (age, income, spending)
        double[][] customerData = generateCustomerData();
        
        System.out.println("Customer data: " + customerData.length + " customers, " + customerData[0].length + " features");
        
        // Use GMM for customer segmentation
        GaussianMixtureModel gmm = new GaussianMixtureModel(4, 3); // 4 customer segments, 3 features
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> customerList = Arrays.stream(customerData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(customerList);
        EMAlgorithm.EMResult result = em.fit(customerList, gmm);

        // Predict customer segments
        int[] segments = new int[customerData.length];
        for (int i = 0; i < customerData.length; i++) {
            segments[i] = gmm.predictComponent(Linalg.vector(customerData[i]));
        }
        
        // Analyze characteristics of each segment
        System.out.println("Customer segment analysis:");
        for (int segment = 0; segment < 4; segment++) {
            List<double[]> segmentData = new ArrayList<>();
            for (int i = 0; i < customerData.length; i++) {
                if (segments[i] == segment) {
                    segmentData.add(customerData[i]);
                }
            }
            
            if (!segmentData.isEmpty()) {
                double avgAge = segmentData.stream().mapToDouble(d -> d[0]).average().orElse(0);
                double avgIncome = segmentData.stream().mapToDouble(d -> d[1]).average().orElse(0);
                double avgSpending = segmentData.stream().mapToDouble(d -> d[2]).average().orElse(0);
                
                System.out.println("Segment " + segment + ": " + segmentData.size() + " customers");
                System.out.println("Average age: " + avgAge);
                System.out.println("Average income: " + avgIncome);
                System.out.println("Average spending: " + avgSpending);
            }
        }
    }
    
    public static void demonstrateAnomalyDetection() {
        System.out.println("Anomaly Detection Case ---");
        
        // Generate normal and anomalous data
        double[][] normalData = generateNormalData();
        double[][] anomalousData = generateAnomalousData();
        
        // Use GMM to model normal data
        GaussianMixtureModel gmm = new GaussianMixtureModel(2, 2);
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> normalList = Arrays.stream(normalData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(normalList);
        em.fit(normalList, gmm);

        // Calculate density threshold
        double[] normalDensities = new double[normalData.length];
        for (int i = 0; i < normalData.length; i++) {
            normalDensities[i] = gmm.pdf(Linalg.vector(normalData[i]));
        }
        double[] sortedDensities = Arrays.stream(normalDensities).sorted().toArray();
        double threshold = sortedDensities[Math.max(0, (int) Math.floor(sortedDensities.length * 0.05))]; // 5th percentile of normal densities
        
        System.out.println("Density threshold: " + threshold);
        
        // Detect anomalies
        double[] anomalousDensities = new double[anomalousData.length];
        for (int i = 0; i < anomalousData.length; i++) {
            anomalousDensities[i] = gmm.pdf(Linalg.vector(anomalousData[i]));
        }
        int anomalyCount = 0;
        
        for (int i = 0; i < anomalousData.length; i++) {
            if (anomalousDensities[i] < threshold) {
                anomalyCount++;
                System.out.println("Anomaly detected: " + Arrays.toString(anomalousData[i]) + " (density: " + anomalousDensities[i] + ")");
            }
        }
        
        System.out.println("Anomaly detection result: " + anomalyCount + "/" + anomalousData.length + " anomalies");
    }
    
    public static void demonstrateImageSegmentation() {
        System.out.println("Image Segmentation Case ---");
        
        // Simulate image pixel data (RGB values)
        double[][] pixelData = generatePixelData();
        
        System.out.println("Image data: " + pixelData.length + " pixels, " + pixelData[0].length + " color channels");
        
        // Use GMM for image segmentation
        GaussianMixtureModel gmm = new GaussianMixtureModel(5, 3); // 5 color regions, 3 RGB channels
        EMAlgorithm em = new EMAlgorithm();
        List<IVector<Double>> pixelList = Arrays.stream(pixelData).<IVector<Double>>map(Linalg::vector).toList();
        gmm.initializeWithKMeansPlusPlus(pixelList);
        em.fit(pixelList, gmm);

        // Predict pixel regions
        int[] regions = new int[pixelData.length];
        for (int i = 0; i < pixelData.length; i++) {
            regions[i] = gmm.predictComponent(Linalg.vector(pixelData[i]));
        }
        
        // Analyze color characteristics of each region
        System.out.println("Image region analysis:");
        for (int region = 0; region < 5; region++) {
            List<double[]> regionData = new ArrayList<>();
            for (int i = 0; i < pixelData.length; i++) {
                if (regions[i] == region) {
                    regionData.add(pixelData[i]);
                }
            }
            
            if (!regionData.isEmpty()) {
                double avgR = regionData.stream().mapToDouble(d -> d[0]).average().orElse(0);
                double avgG = regionData.stream().mapToDouble(d -> d[1]).average().orElse(0);
                double avgB = regionData.stream().mapToDouble(d -> d[2]).average().orElse(0);
                
                System.out.println("Region " + region + ": " + regionData.size() + " pixels");
                System.out.println("Average RGB: (" + avgR + ", " + avgG + ", " + avgB + ")");
            }
        }
    }
    
    private static double[][] generateCustomerData() {
        double[][] data = new double[1000][3];
        Random random = new Random(42);
        
        // Generate 4 different customer segments
        for (int i = 0; i < 250; i++) {
            data[i][0] = 25 + random.nextGaussian() * 5; // Age
            data[i][1] = 30000 + random.nextGaussian() * 5000; // Income
            data[i][2] = 500 + random.nextGaussian() * 100; // Spending
        }
        
        for (int i = 250; i < 500; i++) {
            data[i][0] = 35 + random.nextGaussian() * 5;
            data[i][1] = 60000 + random.nextGaussian() * 10000;
            data[i][2] = 1500 + random.nextGaussian() * 300;
        }
        
        for (int i = 500; i < 750; i++) {
            data[i][0] = 45 + random.nextGaussian() * 5;
            data[i][1] = 80000 + random.nextGaussian() * 15000;
            data[i][2] = 3000 + random.nextGaussian() * 500;
        }
        
        for (int i = 750; i < 1000; i++) {
            data[i][0] = 55 + random.nextGaussian() * 5;
            data[i][1] = 100000 + random.nextGaussian() * 20000;
            data[i][2] = 5000 + random.nextGaussian() * 1000;
        }
        
        return data;
    }
    
    private static double[][] generateNormalData() {
        double[][] data = new double[500][2];
        Random random = new Random(42);
        
        for (int i = 0; i < 500; i++) {
            data[i][0] = 5.0 + random.nextGaussian() * 1.0;
            data[i][1] = 5.0 + random.nextGaussian() * 1.0;
        }
        
        return data;
    }
    
    private static double[][] generateAnomalousData() {
        double[][] data = new double[50][2];
        Random random = new Random(123);
        
        for (int i = 0; i < 50; i++) {
            data[i][0] = 10.0 + random.nextGaussian() * 2.0; // Far from normal data
            data[i][1] = 10.0 + random.nextGaussian() * 2.0;
        }
        
        return data;
    }
    
    private static double[][] generatePixelData() {
        double[][] data = new double[10000][3];
        Random random = new Random(42);
        
        // Generate 5 different color regions
        for (int i = 0; i < 2000; i++) {
            data[i][0] = 100 + random.nextGaussian() * 20; // Red region
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 2000; i < 4000; i++) {
            data[i][0] = 50 + random.nextGaussian() * 10; // Green region
            data[i][1] = 150 + random.nextGaussian() * 20;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 4000; i < 6000; i++) {
            data[i][0] = 50 + random.nextGaussian() * 10; // Blue region
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 150 + random.nextGaussian() * 20;
        }
        
        for (int i = 6000; i < 8000; i++) {
            data[i][0] = 200 + random.nextGaussian() * 30; // Yellow region
            data[i][1] = 200 + random.nextGaussian() * 30;
            data[i][2] = 50 + random.nextGaussian() * 10;
        }
        
        for (int i = 8000; i < 10000; i++) {
            data[i][0] = 100 + random.nextGaussian() * 20; // Purple region
            data[i][1] = 50 + random.nextGaussian() * 10;
            data[i][2] = 150 + random.nextGaussian() * 20;
        }
        
        return data;
    }
}
```

---

## Learning Path Recommendations

### Beginner Path

1. Start with Part 1, master basic statistical calculations
2. Understand basic concepts of normal and uniform distributions
3. Learn simple random sampling and probability calculations

### Intermediate Path

1. Master statistical distributions like t-distribution, chi-squared, F-distribution
2. Learn parameter estimation and hypothesis testing methods
3. Understand application scenarios of different distributions

### Advanced Path

1. Master complex statistical analysis methods
2. Learn applications in real business scenarios
3. Understand principles and practice of statistical inference

### Professional Path

1. Master advanced methods like Monte Carlo simulation
2. Be able to design complex statistical analysis solutions
3. Be able to handle complex statistical problems in real business

---

## Summary

This document systematically introduces various functions of the statistics package in order from simple to complex. Through progressive learning, you can:

- **Master the basics**: Start with basic statistics and gradually build statistical foundations
- **Apply in practice**: Learn usage scenarios of different statistical methods through real cases
- **Advance and improve**: Master advanced statistical methods and professional applications
- **Use flexibly**: Choose appropriate statistical analysis methods based on actual needs

### New Feature Highlights

- **Analysis of Variance (ANOVA)**: Complete one-way, two-way, and repeated measures ANOVA functionality
- **Assumption Testing**: Normality tests and homogeneity of variance tests
- **Multiple Comparisons**: Tukey HSD multiple comparison methods
- **Bilingual Support**: Complete bilingual documentation support

---

**Statistics examples** — from basic distributions to mixture models, the working knowledge for statistical analysis.

## Examples

These snippets are the example companion to the topic guide
[`../Statistics-Operations.md`](../Statistics-Operations.md). Each class above is
a complete program you can copy and run.

## See Also

- [`../Statistics-Operations.md`](../Statistics-Operations.md) — Statistics API guide (`Stats` facade, distributions, tests)
- [DataFrame-Examples.md](DataFrame-Examples.md) — DataFrame examples for tabular data
- [Vector-Examples.md](Vector-Examples.md) — Vector examples (`IVector` used throughout these examples)