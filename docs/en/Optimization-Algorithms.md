# Optimization Algorithms

**English** | [简体中文](../zh/Optimization-Algorithms.md)

Mathematical optimization solvers through the `Opts` facade in `com.yishape.lab.math.optimize` — batch optimizers (L-BFGS, conjugate gradient, DFP, steepest descent), online optimizers (SGD, Adam), line search, linear/integer programming, and equality-constrained optimization.

## Table of Contents

- [Overview](#overview)
- [Algorithm Selection Guide](#algorithm-selection-guide)
- [Quick Start](#quick-start)
- [Package Structure](#package-structure)
- [Core Interfaces](#core-interfaces)
- [Main Algorithms](#main-algorithms)
- [Advanced Features](#advanced-features)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [Application Scenarios](#application-scenarios)
- [Autodiff Integration](#autodiff-integration)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The optimization package provides mathematical optimization solvers used for model training and scientific computing: L-BFGS, online optimizers (SGD, Adam and variants), line search, linear programming, integer programming, and equality-constrained optimization. Entry points are the `Opts` static facade (`Opts.lbfgs()`, `Opts.onlineAdam()`, `Opts.interPointLinProgSolver()`, …) plus the instance sub-facades `Opts.mclp` / `Opts.mcqp` for multi-objective LP/QP. The default LP path is HiGHS: `ILinProgSolver.of()` returns `HighsLinProgSolver`.

## Algorithm Selection Guide

### Choose by Problem Type

| Problem type | Constraints | Recommended algorithm |
|---------|---------|---------|
| Linear programming (LP) | Linear equality / inequality | `RereSimplexLinProgSolver` (simplex) |
| Linear programming (large scale) | Linear equality / inequality | `InteriorPointLinProgSolver` (interior point) |
| Quadratic programming (QP) | Linear constraints + quadratic objective | `IQpSolver` / `InteriorPointQpSolver` |
| Nonlinear programming (unconstrained) | none | `RereLBFGS` (first choice) or `RereSteepestDescent` |
| Nonlinear programming (equality constraints) | equality constraints | `LagrangeMultiplierSolver` |
| Integer / combinatorial optimization | integer variables | `RereIntegerProg` |
| Online / streaming optimization | one sample at a time | `RereOnlineSGD` / `RereOnlineAdam` |

### Choose by Scenario

| Scenario | Recommended | Why |
|------|------|------|
| Machine learning model training (general) | `RereLBFGS` | fast convergence, robust, good for small/medium scale |
| Deep learning style training (SGD/Adam) | `RereOnlineAdam` | large scale, sparse gradients, deep nets |
| Linear / logistic regression | `RereLBFGS` or `RereOnlineSGD` | standard statistical-learning setup |
| Support vector machines (SVM) | `RereOnlineSGD` | large-scale SVM training |
| Signal / image denoising | `RereSteepestDescent` | smooth L1/L2 regularization |
| Economics / finance optimization | `InteriorPointLinProgSolver` | large-scale LP, numerically stable |

### Quick Reference

| Class | Input | Output | Notes |
|----|------|------|------|
| `RereLBFGS` | `IVector → Double`, `IVector → IVector` | `OptResult` | quasi-Newton, fast convergence |
| `RereSteepestDescent` | `IVector → Double`, `IVector → IVector` | `OptResult` | gradient direction, simple |
| `RereOnlineSGD` | gradients via `step()` | `IVector` | online learning |
| `RereOnlineAdam` | gradients via `step()` | `IVector` | adaptive learning rate |
| `RereSimplexLinProgSolver` | LP standard form | `OptResult` | simplex, good for sparse LP |
| `InteriorPointLinProgSolver` | LP standard form | `OptResult` | interior point, large-scale LP |
| `RereIntegerProg` | MILP instance | `OptResult` | branch and bound |

## Quick Start

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.Opts;

public class OptimizationQuickStart {
    public static void main(String[] args) {
        // Linear program: min 2*x1 + 3*x2 subject to x1 + x2 = 5, x1 >= 0, x2 >= 0
        IVector<Double> c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix<Double> A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector<Double> b_eq = Linalg.vector(new double[]{5.0});

        OptResult lp = Opts.interPointLinProgSolver().solveEq(c, A_eq, b_eq);
        System.out.println("LP point: " + lp.getOptimalPoint()); // ≈[5.0, 0.0]
        System.out.println("LP value: " + lp.getOptimalValue()); // ≈10.0

        // Unconstrained quadratic: min x^2 + y^2 via the Opts facade
        IObjectiveFunction obj = x -> x.get(0) * x.get(0) + x.get(1) * x.get(1);
        IGradientFunction grd = x -> Linalg.vector(new double[]{2.0 * x.get(0), 2.0 * x.get(1)});
        OptResult nlp = Opts.lbfgs().optimize(Linalg.vector(new double[]{1.0, 2.0}), obj, grd);
        System.out.println("NLP point: " + nlp.getOptimalPoint()); // ≈[0.0, 0.0]
        System.out.println("NLP value: " + nlp.getOptimalValue()); // ≈0.0
    }
}
```

See [L-BFGS Optimizer](#l-bfgs-optimizer) for custom objective/gradient interfaces and the Main Algorithms section for every solver.

## Package Structure

The optimization package is split by responsibility:

- **`com.yishape.lab.math.optimize`**: core interfaces and shared utilities
  - Core interfaces: `IOptimizer`, `IOnlineOptimizer`, `IObjectiveFunction`, `IGradientFunction`, `ILinProgSolver`, `IQpSolver`
  - Line search: `RereLineSearch`
  - Results: `OptResult`
  - Facade: `Opts` (with `Opts.mclp` / `Opts.mcqp` sub-facades)
- **`com.yishape.lab.math.optimize.newton`**: quasi-Newton family and online optimizers
  - L-BFGS: `RereLBFGS` (plus `RustLBFGS`, `RustOWLQN` on the HPC path)
  - Online optimizers: `RereOnlineSGD`, `RereOnlineAdam`, and related variants
  - Other Newton-type methods: `RereConjugateGradient`, `RereDFP`, `RereSteepestDescent`
- **`com.yishape.lab.math.optimize.linpg`**: linear / integer programming
  - Interior point LP: `InteriorPointLinProgSolver`
  - Simplex LP: `RereSimplexLinProgSolver`
  - Lagrange-multiplier LP: `LangMultiplierLinProgSolver`
  - HiGHS backend (`highs/`): `HighsLinProgSolver` (default of `ILinProgSolver.of()`), `HighsIntegerProg`, `HighsNativeAdapt`
  - Integer programming: `RereIntegerProg` (`IIntegerProg`)
- **`com.yishape.lab.math.optimize.constraint`**: equality-constrained optimization
  - Lagrange multiplier solver: `LagrangeMultiplierSolver`
- **`com.yishape.lab.math.optimize.admm`**: consensus ADMM (`ConsensusAdmm`)

## Core Interfaces

### IOptimizer Interface

Batch optimizer interface for one-shot optimization problems.

```java
public interface IOptimizer {
    /**
     * Solve a mathematical optimization problem.
     * @param initX initial point
     * @param objFun objective function calculator
     * @param grdFun gradient calculator
     * @return optimization result: optimal value, optimal point, and detailed stats
     */
    public OptResult optimize(IVector initX, IObjectiveFunction objFun, IGradientFunction grdFun);

    /**
     * Convenience overload: automatic gradients via AD (uses Opts.lbfgs()).
     */
    public default OptResult optimize(IVector initX, Function<IDiffVector, IDiffVector> lossFun) {
        var res = AD.optimize(initX, lossFun, Opts.lbfgs());
        return res;
    }
}
```

### IOnlineOptimizer Interface

Online optimizer interface for incremental / streaming learning. Unlike `IOptimizer`, an online optimizer keeps internal state and accepts samples one step at a time.

```java
import com.yishape.lab.math.linalg.IVector;
import java.util.function.BiFunction;

public interface IOnlineOptimizer {
    /** Initialize optimizer state from the initial parameter vector. */
    void initialize(IVector initialParams);

    /**
     * Perform one optimization step.
     * @param gradient current gradient vector
     * @return updated parameter vector
     */
    IVector step(IVector gradient);

    /**
     * Perform one optimization step with a loss value (for logging only).
     * @param gradient current gradient vector
     * @param loss current loss value
     * @return updated parameter vector
     */
    default IVector step(IVector gradient, float loss) {
        return step(gradient);
    }

    /**
     * Perform one step from a single sample (numerical gradient).
     */
    default <T> IVector step(T sample, BiFunction<IVector, T, Double> lossFunction) {
        if (sample == null) {
            throw new IllegalArgumentException("Data sample cannot be null");
        }
        if (lossFunction == null) {
            throw new IllegalArgumentException("Loss function cannot be null");
        }

        // Loss at the current parameters
        IVector currentParams = getCurrentParams();
        float loss = lossFunction.apply(currentParams, sample).floatValue();

        // Numerical gradient
        IVector gradient = computeNumericalGradient(currentParams, sample, lossFunction);

        // One optimization step (gradient + loss)
        return step(gradient, loss);
    }

    /**
     * Perform one step from a batch of samples (average loss and numerical gradient).
     */
    default <T> IVector step(T[] samples, BiFunction<IVector, T, Double> lossFunction) {
        if (samples == null || samples.length == 0) {
            throw new IllegalArgumentException("Data sample array cannot be null or empty");
        }
        if (lossFunction == null) {
            throw new IllegalArgumentException("Loss function cannot be null");
        }

        IVector currentParams = getCurrentParams();

        // Mini-batch average loss and average gradient
        float totalLoss = 0.0f;
        IVector totalGradient = null;

        for (int i = 0; i < samples.length; i++) {
            T sample = samples[i];
            if (sample == null) {
                throw new IllegalArgumentException("Data sample array cannot contain null elements");
            }

            float loss = lossFunction.apply(currentParams, sample).floatValue();
            totalLoss += loss;

            IVector gradient = computeNumericalGradient(currentParams, sample, lossFunction);

            if (totalGradient == null) {
                totalGradient = gradient.copy();
            } else {
                totalGradient = totalGradient.add(gradient);
            }
        }

        float averageLoss = totalLoss / samples.length;
        IVector averageGradient = totalGradient.multiplyByScalar(1.0 / samples.length);

        return step(averageGradient, averageLoss);
    }

    /**
     * Central-difference numerical gradient.
     */
    default <T> IVector computeNumericalGradient(IVector params, T sample, BiFunction<IVector, T, Double> lossFunction) {
        float epsilon = 1e-6f;
        IVector gradient = params.copy().multiplyByScalar(0.0);

        // Partial derivative per parameter
        for (int i = 0; i < params.size(); i++) {
            float originalValue = (float) params.get(i);

            // f(x + ε)
            IVector paramsPlus = params.copy();
            paramsPlus.set(i, originalValue + epsilon);
            float lossPlus = lossFunction.apply(paramsPlus, sample).floatValue();

            // f(x - ε)
            IVector paramsMinus = params.copy();
            paramsMinus.set(i, originalValue - epsilon);
            float lossMinus = lossFunction.apply(paramsMinus, sample).floatValue();

            // (f(x + ε) - f(x - ε)) / (2 * ε)
            float grad = (float) ((lossPlus - lossMinus) / (2.0 * epsilon));
            gradient.set(i, grad);
        }

        return gradient;
    }

    IVector getCurrentParams();
    void setCurrentParams(IVector params);
    double getCurrentLearningRate();
    void setLearningRate(double learningRate);
    int getCurrentStep();
    void reset();
    boolean isInitialized();

    default String getStateInfo() {
        return String.format("Step: %d, LR: %.6f, Initialized: %b",
                           getCurrentStep(), getCurrentLearningRate(), isInitialized());
    }

    IOnlineOptimizer clone();
}
```

### IObjectiveFunction Interface

```java
public interface IObjectiveFunction {
    /**
     * Compute the objective function value.
     * @param x variable values
     * @return objective function value
     */
    public double computeObjective(IVector x);
}
```

### IGradientFunction Interface

```java
public interface IGradientFunction {
    /**
     * Compute the gradient.
     * @param x variable values
     * @return gradient vector
     */
    public IVector computeGradient(IVector x);
}
```

### ILinProgSolver Interface

Linear programming solver interface. All solve methods return `OptResult` (not a bare `IVector`).

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.OptResult;

public interface ILinProgSolver {
    /**
     * Solve an LP with inequality and equality constraints.
     * @param c objective coefficient vector
     * @param A_ub inequality constraint matrix
     * @param b_ub inequality constraint right-hand side
     * @param A_eq equality constraint matrix
     * @param b_eq equality constraint right-hand side
     * @param initX optional initial point
     * @return optimization result
     */
    OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX);

    default OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq) {
        IVector initX = Linalg.ones(c.length());
        return this.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
    }

    default OptResult solve(IVector c, IMatrix A_ub, IVector b_ub) {
        IVector initX = Linalg.ones(c.length());
        // Call the full solve; null means no equality constraints
        return this.solve(c, A_ub, b_ub, null, null, initX);
    }

    default OptResult solveEq(IVector c, IMatrix A_eq, IVector b_eq) {
        return this.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);
    }

    default OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq) {
        IVector initX = Linalg.ones(c.length());
        return this.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq, initX);
    }

    default OptResult solveWithNonNegativeEqualConstraints(IVector c, IMatrix A_eq, IVector b_eq, IVector initX) {
        return this.solve(c, null, null, A_eq, b_eq, initX);
    }
}
```

Factory methods (omitted above so the interface compiles standalone): `ILinProgSolver.of()` is `of(LpSolverType.Highs)` and returns `HighsLinProgSolver`; `ILinProgSolver.of(LpSolverType)` maps `Highs` → `HighsLinProgSolver` (default), `Simplex` → `RereSimplexLinProgSolver`, `InnerPoints` → `InteriorPointLinProgSolver` (null `LpSolverType` returns `null`).

## Main Algorithms

### L-BFGS Optimizer

The L-BFGS optimizer lives in `com.yishape.lab.math.optimize.newton`.

#### Algorithm Principles

L-BFGS (Limited-memory BFGS) is a quasi-Newton method that approximates the inverse Hessian to build search directions:

- **Memory efficient**: stores a limited number of vector pairs instead of the full Hessian
- **Convergence speed**: superlinear convergence, faster than gradient descent
- **Applicability**: suitable for large-scale optimization

#### Mathematical Principles

L-BFGS is the limited-memory variant of the BFGS formula:

1. **Search direction**:
   ```
   p_k = -H_k * ∇f(x_k)
   ```

2. **BFGS update**:
   ```
   H_{k+1} = (I - ρ_k * s_k * y_k^T) * H_k * (I - ρ_k * y_k * s_k^T) + ρ_k * s_k * s_k^T
   ```
   where:
   - `s_k = x_{k+1} - x_k`
   - `y_k = ∇f(x_{k+1}) - ∇f(x_k)`
   - `ρ_k = 1 / (y_k^T * s_k)`

3. **Limited-memory implementation**:
   - keeps only the most recent `m` vector pairs `(s_i, y_i)`
   - computes the search direction with a two-loop recursion

#### Class Parameters

```java
public class RereLBFGS implements IOptimizer {
    private int m = 10;                    // memory size (number of vector pairs)
    private double tolerance = 1e-6;       // convergence tolerance
    private int maxIterations = 1000;      // maximum iterations
    private boolean trackHistory = true;   // whether to track full history
}
```

#### Usage Examples

```java
// Create L-BFGS optimizer (tolerance, maxSteps)
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);
// Memory size m is fixed at 10 in Opts.lbfgs (no m overload)

// Define objective function
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        // Example: Rosenbrock function
        double x1 = x.get(0);
        double x2 = x.get(1);
        return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
    }
};

// Define gradient function
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);

        double[] grad = new double[2];
        grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
        grad[1] = 200 * (x2 - x1 * x1);

        return Linalg.vector(grad);
    }
};

// Initial point
IVector initX = Linalg.vector(new double[]{-1.0, -1.0});

// Execute optimization
OptResult result = optimizer.optimize(initX, objFun, grdFun);

// Get results
double optimalValue = result.getOptimalValue();
IVector optimalPoint = result.getOptimalPoint();

System.out.println("Optimal value: " + optimalValue);
System.out.println("Optimal point: " + optimalPoint);
```

### Online Stochastic Gradient Descent Optimizer

Online SGD lives in `com.yishape.lab.math.optimize.newton` and implements `IOnlineOptimizer`.

#### Algorithm Principles

Online SGD (Online Stochastic Gradient Descent) targets streaming data and incremental learning:

- **Online learning**: accepts samples step by step and updates parameters
- **Memory efficient**: keeps internal state for streaming processing
- **Momentum support**: optional momentum accelerates convergence
- **Weight decay**: optional L2 regularization

#### Mathematical Principles

Update rules:

1. **Basic SGD**:
   ```
   θ_{t+1} = θ_t - α * ∇f(θ_t)
   ```

2. **SGD with momentum**:
   ```
   v_t = μ * v_{t-1} + ∇f(θ_t)
   θ_{t+1} = θ_t - α * v_t
   ```

3. **SGD with weight decay**:
   ```
   θ_{t+1} = θ_t - α * (∇f(θ_t) + λ * θ_t)
   ```

where:
- `α` is the learning rate
- `μ` is the momentum coefficient
- `λ` is the weight-decay coefficient

#### Class Parameters

```java
public class RereOnlineSGD implements IOnlineOptimizer {
    private double learningRate = 0.01;      // learning rate
    private float momentum = 0.0f;           // momentum coefficient
    private float weightDecay = 0.0f;        // weight decay
    private float lrDecayRate = 0.0f;        // learning-rate decay rate
    private int lrDecayStep = 0;             // learning-rate decay step
    private boolean verbose = false;         // verbose output
}
```

#### Usage Examples

```java
// Create online SGD optimizer (learning rate, momentum, weight decay)
RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
optimizer.setLearningRate(0.01);              // was ctor args
optimizer.setMomentum(0.9f);                  // was ctor args
optimizer.setWeightDecay(0.0001f);            // was ctor args

// Optional: set parameters
optimizer.setVerbose(true);                    // verbose output
optimizer.setLrDecayRate(0.1f);               // learning-rate decay rate
optimizer.setLrDecayStep(1000);               // learning-rate decay step

// Initialize optimizer
IVector initialParams = Linalg.vector(new double[]{0.0, 0.0});
optimizer.initialize(initialParams);

// Online learning loop
for (int i = 0; i < numIterations; i++) {
    // Compute gradient
    IVector gradient = computeGradient(optimizer.getCurrentParams());

    // Compute loss
    float loss = (float) computeLoss(optimizer.getCurrentParams());

    // Perform one optimization step
    IVector updatedParams = optimizer.step(gradient, loss);

    // Check convergence
    if (loss < tolerance) {
        break;
    }
}

// Get final parameters
IVector finalParams = optimizer.getCurrentParams();
```

### Online Adam Optimizer

Online Adam lives in `com.yishape.lab.math.optimize.newton` and implements `IOnlineOptimizer`.

#### Algorithm Principles

Online Adam (Adaptive Moment Estimation) combines momentum with per-parameter adaptive learning rates:

- **Adaptive learning rate**: maintains a separate learning rate per parameter
- **Momentum mechanism**: first-moment estimate (EMA of gradients)
- **Second moment estimate**: EMA of squared gradients
- **Bias correction**: corrects both moment estimates

#### Mathematical Principles

Adam update rules:

1. **Gradient**:
   ```
   g_t = ∇f(θ_t)
   ```

2. **First moment**:
   ```
   m_t = β₁ * m_{t-1} + (1 - β₁) * g_t
   ```

3. **Second moment**:
   ```
   v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²
   ```

4. **Bias correction**:
   ```
   m̂_t = m_t / (1 - β₁ᵗ)
   v̂_t = v_t / (1 - β₂ᵗ)
   ```

5. **Parameter update**:
   ```
   θ_{t+1} = θ_t - α * m̂_t / (√v̂_t + ε)
   ```

where:
- `α` is the learning rate
- `β₁` is the first-moment decay rate (typically 0.9)
- `β₂` is the second-moment decay rate (typically 0.999)
- `ε` is the numerical-stability constant (typically 1e-8)

#### Class Parameters

```java
public class RereOnlineAdam implements IOnlineOptimizer {
    private double learningRate = 0.001;     // learning rate
    private float beta1 = 0.9f;              // first-moment decay rate
    private float beta2 = 0.999f;            // second-moment decay rate
    private float epsilon = 1e-8f;           // numerical stability constant
    private float weightDecay = 0.0f;        // weight decay
    private boolean amsgrad = false;         // whether to use the AMSGrad variant
    private float lrDecayRate = 0.0f;        // learning-rate decay rate
    private int lrDecayStep = 0;             // learning-rate decay step
    private boolean verbose = false;         // verbose output
}
```

#### Usage Examples

```java
// Create online Adam optimizer (lr, beta1, beta2, epsilon, weight decay)
RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam(0.001, 0.9f, 0.999f);
optimizer.setEpsilon(1e-8f);                  // was ctor args
optimizer.setWeightDecay(0.0001f);            // was ctor args

// Optional: set parameters
optimizer.setVerbose(true);                    // verbose output
optimizer.setAmsgrad(false);                   // whether to use AMSGrad
optimizer.setLrDecayRate(0.1f);               // learning-rate decay rate
optimizer.setLrDecayStep(1000);               // learning-rate decay step

// Initialize optimizer
IVector initialParams = Linalg.vector(new double[]{0.0, 0.0});
optimizer.initialize(initialParams);

// Online learning loop
for (int i = 0; i < numIterations; i++) {
    IVector gradient = computeGradient(optimizer.getCurrentParams());
    float loss = (float) computeLoss(optimizer.getCurrentParams());
    IVector updatedParams = optimizer.step(gradient, loss);
    if (loss < tolerance) {
        break;
    }
}

// Get final parameters
IVector finalParams = optimizer.getCurrentParams();
```

### Line Search

`RereLineSearch` lives in `com.yishape.lab.math.optimize`.

#### Algorithm Principles

Line search is a one-dimensional search that picks the step length along a search direction. Common variants:

- **Armijo line search**: sufficient decrease on the function value
- **Wolfe line search**: sufficient decrease plus a curvature condition
- **Goldstein line search**: simple decrease-based line search

#### Mathematical Principles

Find step length `α` satisfying:

1. **Armijo condition**:
   ```
   f(x + αp) ≤ f(x) + c₁α∇f(x)^T p
   ```

2. **Wolfe conditions**:
   ```
   f(x + αp) ≤ f(x) + c₁α∇f(x)^T p
   ∇f(x + αp)^T p ≥ c₂∇f(x)^T p
   ```
   with `0 < c₁ < c₂ < 1`

#### Class Parameters

```java
public class RereLineSearch {
    private double c1 = 1e-4;                  // Armijo condition parameter
    private double c2 = 0.9;                   // Wolfe condition parameter
    private double initialStepSize = 1.0;      // initial step size
    private int maxLineSearchIterations = 40;  // max line-search iterations
    private int maxZoomIterations = 30;        // max zoom iterations
    private boolean strongWolfeEnabled = true; // strong Wolfe conditions
}
```

#### Usage Examples

```java
// Create line searcher: c1, c2, initialStepSize
RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);

// Define objective function
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        // Example: quadratic function
        double x1 = x.get(0);
        double x2 = x.get(1);
        return x1 * x1 + x2 * x2;
    }
};

// Define gradient function
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return Linalg.vector(new double[]{2 * x1, 2 * x2});
    }
};

// Current point and search direction
IVector currentPoint = Linalg.vector(new double[]{2.0, 2.0});
IVector searchDirection = Linalg.vector(new double[]{-1.0, -1.0});
IVector currentGradient = grdFun.computeGradient(currentPoint);

// Execute line search
double optimalStep = lineSearcher.search(currentPoint, searchDirection, objFun, grdFun, currentGradient);

System.out.println("Optimal step size: " + optimalStep);

// New point
IVector newPoint = currentPoint.add(searchDirection.multiplyByScalar(optimalStep));
System.out.println("New point: " + newPoint);
System.out.println("Objective change: " + (objFun.computeObjective(newPoint) - objFun.computeObjective(currentPoint)));
```

### Constrained Optimization

Constrained optimization classes live in `com.yishape.lab.math.optimize.constraint`.

#### Lagrange Multiplier Method

The Lagrange multiplier method solves equality-constrained optimization problems by wrapping a base `IOptimizer`.

##### Algorithm Principles

For the constrained problem:

```
minimize f(x)
subject to g(x) = 0
```

the method turns it into an unconstrained problem:

```
L(x, λ) = f(x) + λ^T g(x)
```

##### Class Parameters

```java
public class LagrangeMultiplierSolver implements IOptimizer {
    private IOptimizer baseOptimizer;          // base optimizer
    private IMatrix A_eq;                      // linear equality constraint coefficients
    private IVector b_eq;                      // linear equality constraint values
    private double penaltyFactor = 1.0;        // penalty factor
    private double penaltyIncreaseRate = 10.0; // penalty factor increase rate
    private int maxPenaltyIterations = 100;    // maximum penalty iterations
}
```

##### Usage Examples

```java
// Constraint: x1 + x2 = 1
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{1.0});

// Create Lagrange multiplier solver
LagrangeMultiplierSolver solver = new LagrangeMultiplierSolver(A_eq, b_eq);

// Optional: set parameters
solver.setPenaltyFactor(1.0);         // penalty factor
solver.setPenaltyIncreaseRate(10.0);  // penalty factor increase rate
solver.setMaxPenaltyIterations(100);  // maximum penalty iterations

// Define objective function
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return x1 * x1 + x2 * x2;  // minimize x1^2 + x2^2
    }
};

// Define gradient function
IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return Linalg.vector(new double[]{2 * x1, 2 * x2});
    }
};

// Initial point
IVector initX = Linalg.vector(new double[]{0.5, 0.5});

// Execute constrained optimization
OptResult result = solver.optimize(initX, objFun, grdFun);

double optimalValue = result.getOptimalValue();
IVector optimalPoint = result.getOptimalPoint();

System.out.println("Optimal value: " + optimalValue);
System.out.println("Optimal point: " + optimalPoint);
```

### Linear Programming

Linear programming solvers live in `com.yishape.lab.math.optimize.linpg`.

#### Simplex Method

The simplex method is the classic LP algorithm.

##### Algorithm Principles

Standard-form LP:

```
minimize c^T x
subject to Ax = b, x ≥ 0
```

Simplex moves among vertices of the feasible polytope to find an optimum.

##### Class Parameters

```java
public class RereSimplexLinProgSolver implements ISimplexLinProgSolver { // ISimplexLinProgSolver extends ILinProgSolver
    private static final double DEFAULT_EPSILON = 1e-8;   // comparison epsilon
    private static final int DEFAULT_ULPS = 10;           // ULPs tolerance
    private static final double DEFAULT_CUT_OFF = 1e-12;  // pivot cut-off
    private static final int MAX_ITERATIONS = 10000;      // maximum iterations
}
```

##### Usage Examples

```java
// Create simplex solver
ILinProgSolver solver = Opts.simplexLinProgSolver();

// minimize 2*x1 + 3*x2
// subject to x1 + x2 = 5, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{2.0, 3.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{5.0});

// Solve
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("Optimal solution: " + optimalSolution);
System.out.println("Optimal value: " + optimalValue);
```

#### Interior Point Method

The interior point method is another efficient LP algorithm. It handles inequality constraints with a logarithmic barrier.

##### Class Parameters

```java
public class InteriorPointLinProgSolver implements ILinProgSolver {
    private static final double MU_DECAY = 0.9;        // barrier parameter decay
    private static final double MU_INITIAL = 1.0;      // initial barrier parameter
    private static final double MU_MIN = 1e-10;        // minimum barrier parameter
    private static final double TOLERANCE = 1e-6;      // convergence tolerance
    private static final int MAX_ITERATIONS = 100;     // maximum iterations
}
```

##### Usage Examples

```java
// Create interior point solver (Opts.interPointLinProgSolver() returns the same implementation)
InteriorPointLinProgSolver solver = new InteriorPointLinProgSolver();

// minimize 2*x1 + 3*x2
// subject to x1 + x2 = 5, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{2.0, 3.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{5.0});

// Solve
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("Optimal solution: " + optimalSolution);
System.out.println("Optimal value: " + optimalValue);
```

#### Lagrange Multiplier Linear Programming Solver

`LangMultiplierLinProgSolver` combines Lagrange multipliers with a barrier treatment of non-negativity.

##### Class Parameters

```java
public class LangMultiplierLinProgSolver implements ILinProgSolver {
    private static final double MU_DECAY = 0.9;        // barrier parameter decay
    private static final double MU_INITIAL = 1.0;      // initial barrier parameter
    private static final double MU_MIN = 1e-10;        // minimum barrier parameter
    private static final double TOLERANCE = 1e-8;      // convergence tolerance
    private static final int MAX_ITERATIONS = 100;     // maximum iterations
}
```

##### Usage Examples

```java
// Create Lagrange multiplier LP solver
LangMultiplierLinProgSolver solver = new LangMultiplierLinProgSolver();

// minimize x1 + 2*x2
// subject to x1 + x2 = 3, x1 >= 0, x2 >= 0
IVector c = Linalg.vector(new double[]{1.0, 2.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{3.0});

// Equality constraints use solveEq (the 3-arg solve is for A_ub / b_ub)
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("Optimal solution: " + optimalSolution);
System.out.println("Optimal value: " + optimalValue);
```

### Integer Programming

The integer programming solver lives in `com.yishape.lab.math.optimize.linpg`.

Integer programming extends linear programming by requiring some or all variables to be integer. This implementation uses branch and bound.

#### Algorithm Principles

Branch and bound:

1. **Relaxation**: solve the LP relaxation first
2. **Branching**: branch on fractional variables to create subproblems
3. **Bounding**: prune with lower bounds to shrink the search space
4. **Pruning strategies**:
   - depth pruning: limit search depth
   - bound pruning: lower bound exceeds the best known objective
   - optimality-gap pruning: gap within the configured tolerance

#### Class Parameters

```java
public class RereIntegerProg implements IIntegerProg {
    private static final double DEFAULT_TOLERANCE = 1e-6;      // default tolerance
    private static final int DEFAULT_MAX_ITERATIONS = 5000;    // default max iterations

    private ILinProgSolver baseSolver;                          // base LP solver
    private Set<Integer> integerVariables;                      // integer variable indices
    private Set<Integer> binaryVariables;                       // 0-1 variable indices
    private double tolerance = DEFAULT_TOLERANCE;               // convergence tolerance
    private int maxIterations = DEFAULT_MAX_ITERATIONS;         // maximum iterations
    private boolean verbose = false;                            // verbose output
    private double gapTolerance = 1e-3;                         // optimality gap tolerance
    private int maxDepth = 50;                                  // maximum search depth
}
```

#### Main Methods

##### Setting Integer Variables

```java
// Set a single integer variable
solver.setIntegerVariable(0);

// Add multiple integer variables
solver.addIntegerVariables(0, 1, 2);

// Set all variables as integer
solver.setAllVariablesInteger();
```

##### Setting Binary Variables

```java
// Set a single 0-1 variable
solver.setBinaryVariable(0);

// Add multiple 0-1 variables
solver.addBinaryVariables(0, 1, 2);

// Set all variables as 0-1
solver.setAllVariablesBinary();
```

##### Configure Algorithm Parameters

```java
// Convergence tolerance
solver.setTolerance(1e-8);

// Maximum iterations
solver.setMaxIterations(500);

// Verbose output
solver.setVerbose(true);

// Optimality gap tolerance
solver.setGapTolerance(1e-4);

// Maximum search depth
solver.setMaxDepth(30);
```

#### Usage Examples

##### Pure Integer Programming

```java
// Create integer programming solver
IIntegerProg solver = Opts.intLinProgSolver();

// minimize x1 + x2
// subject to x1 + x2 = 3, x1 >= 0, x2 >= 0, x1, x2 in Z
IVector c = Linalg.vector(new double[]{1.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{3.0});

// Mark both variables as integer
solver.addIntegerVariables(0, 1);

// Use solveEq for equality constraints; use solve for inequality constraints
OptResult result = solver.solveEq(c, A_eq, b_eq);

double optimalValue = result.getOptimalValue();
IVector optimalSolution = result.getOptimalPoint();

System.out.println("Optimal integer solution: " + optimalSolution);
System.out.println("Optimal value: " + optimalValue);
```

##### Mixed Integer Programming

```java
// Create mixed integer programming solver
IIntegerProg solver = Opts.intLinProgSolver();

// minimize 2*x1 + x2
// subject to x1 + x2 = 2.5, x1 >= 0, x2 >= 0, x1 in Z (x2 continuous)
IVector c = Linalg.vector(new double[]{2.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_eq = Linalg.vector(new double[]{2.5});

// Only x1 is integer
solver.setIntegerVariable(0);

// Configure solver parameters
solver.setVerbose(true);
// setMaxIterations is not exposed on IIntegerProg (branch-and-bound limit)

// Use solveEq for equality constraints; use solve for inequality constraints
OptResult result = solver.solveEq(c, A_eq, b_eq);

System.out.println("Mixed integer solution: " + result.getOptimalPoint());
System.out.println("Optimal value: " + result.getOptimalValue());
```

##### Complex Integer Programming Problem

```java
// Create integer programming solver
IIntegerProg solver = Opts.intLinProgSolver();

// minimize 3*x1 + 2*x2 + x3
// subject to: x1 + x2 + x3 = 4
//             2*x1 + x2 = 5
//             x1, x2, x3 >= 0, all integer
IVector c = Linalg.vector(new double[]{3.0, 2.0, 1.0});
IMatrix A_eq = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},
    {2.0, 1.0, 0.0}
});
IVector b_eq = Linalg.vector(new double[]{4.0, 5.0});

// All variables integer
solver.setAllVariablesInteger();

// Advanced parameters (tolerance / gapTolerance / maxDepth are not exposed on IIntegerProg)
solver.setVerbose(true);

// Solve
OptResult result = solver.solveEq(c, A_eq, b_eq);

System.out.println("Complex IP solution: " + result.getOptimalPoint());
System.out.println("Optimal value: " + result.getOptimalValue());
```

##### Using Different Base Solvers

```java
// Use interior point as the base LP solver
RereIntegerProg solver = Opts.integerProg(Opts.interPointLinProgSolver());

// Or use simplex (the default)
RereIntegerProg solver2 = Opts.integerProg(Opts.simplexLinProgSolver());

// Set integer variables and solve
solver.addIntegerVariables(0, 1);
OptResult result = solver.solveEq(c, A_eq, b_eq);
System.out.println("Optimal value: " + result.getOptimalValue());
System.out.println("Optimal point: " + result.getOptimalPoint());
```

##### Binary Integer Programming

```java
// Create 0-1 integer programming solver
IIntegerProg solver = Opts.intLinProgSolver();

// minimize -3*x1 - 2*x2 (equivalently maximize 3*x1 + 2*x2)
// subject to: x1 + x2 <= 1
//             x1, x2 in {0, 1}
IVector c = Linalg.vector(new double[]{-3.0, -2.0});
IMatrix A_ub = Linalg.matrix(new double[][]{{1.0, 1.0}});
IVector b_ub = Linalg.vector(new double[]{1.0});

// All variables binary
solver.setAllVariablesBinary();

// Configure solver parameters
solver.setVerbose(true);
// setMaxDepth is not exposed on IIntegerProg

// Solve (inequality form: A_ub, b_ub, optional A_eq, b_eq)
OptResult result = solver.solve(c, A_ub, b_ub, null, null);

System.out.println("0-1 IP solution: " + result.getOptimalPoint());
System.out.println("Optimal value: " + (-result.getOptimalValue())); // negate for the true max objective
```

#### Performance Features

##### Algorithm Optimizations

- **Smart branching**: largest fractional part selects the branch variable
- **Multiple pruning**: depth pruning, bound pruning, gap pruning
- **Priority queue**: nodes ordered by lower bound
- **Memory efficiency**: compact node storage and variable-bound management

##### Convergence Performance

- **Global optimum**: branch and bound finds a global optimum
- **Configurable precision**: custom tolerance and gap tolerance
- **Depth control**: prevents runaway search
- **Detailed monitoring**: optional verbose output

#### Application Scenarios

##### Operations Research

- Production planning optimization
- Resource allocation problems
- Scheduling problems
- Network flow optimization

##### Combinatorial Optimization

- Knapsack problems
- Traveling salesman problems
- Facility location problems
- Graph coloring problems

##### Financial Engineering

- Portfolio optimization
- Risk management
- Capital allocation
- Trading strategy optimization

### Conjugate Gradient Method

Conjugate gradient lives in `com.yishape.lab.math.optimize.newton`. It is efficient for large linear systems and quadratic optimization.

#### Algorithm Principles

CG builds conjugate directions to accelerate convergence:

```
p_{k+1} = -r_{k+1} + β_k p_k
```

where `r_k` is the residual and `β_k` is the conjugate coefficient.

#### Class Parameters

```java
public class RereConjugateGradient implements IOptimizer {
    private double tolerance = 1e-6;         // convergence tolerance
    private int maxIterations = 1000;        // maximum iterations
    private double restartThreshold = 0.5;   // adaptive-restart threshold
    private boolean useAdaptiveRestart = true;
}
```

#### Usage Examples

```java
// Create conjugate gradient optimizer
IOptimizer optimizer = Opts.conjugateGradient();
// Optional setters (maxIterations / tolerance / restartThreshold) match class defaults;
// Opts.conjugateGradient() has no parameter overload

// Quadratic objective: f(x) = 0.5 * x^T A x - b^T x
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        IVector Ax = A.mmul(x);
        return 0.5 * x.innerProductValue(Ax) - b.innerProductValue(x);
    }
};

IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        // ∇f(x) = A x - b
        return A.mmul(x).sub(b);
    }
};

// Initial point
IVector initX = Linalg.vector(new double[]{0.0, 0.0});

// Execute optimization
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("Optimal value: " + result.getOptimalValue());
System.out.println("Optimal point: " + result.getOptimalPoint());
```

### DFP Algorithm

DFP (Davidon-Fletcher-Powell) lives in `com.yishape.lab.math.optimize.newton` and is a quasi-Newton method that approximates the inverse Hessian.

#### Algorithm Principles

DFP inverse-Hessian update:

```
H_{k+1} = H_k + (s_k s_k^T)/(s_k^T y_k) - (H_k y_k y_k^T H_k)/(y_k^T H_k y_k)
```

where:
- `s_k = x_{k+1} - x_k` (position difference)
- `y_k = ∇f(x_{k+1}) - ∇f(x_k)` (gradient difference)
- `H_k` approximates the inverse Hessian

#### Class Parameters

```java
public class RereDFP implements IOptimizer {
    private double tolerance = 1e-6;        // convergence tolerance
    private int maxIterations = 1000;       // maximum iterations
}
```

#### Usage Examples

```java
// Create DFP optimizer
IOptimizer optimizer = Opts.dfp();
// Optional setters (maxIterations / tolerance) match class defaults;
// Opts.dfp() has no parameter overload

// Rosenbrock objective
IObjectiveFunction objFun = new IObjectiveFunction() {
    @Override
    public double computeObjective(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);
        return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
    }
};

IGradientFunction grdFun = new IGradientFunction() {
    @Override
    public IVector computeGradient(IVector x) {
        double x1 = x.get(0);
        double x2 = x.get(1);

        double[] grad = new double[2];
        grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
        grad[1] = 200 * (x2 - x1 * x1);

        return Linalg.vector(grad);
    }
};

// Initial point
IVector initX = Linalg.vector(new double[]{-1.0, -1.0});

// Execute optimization
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("Optimal value: " + result.getOptimalValue());
System.out.println("Optimal point: " + result.getOptimalPoint());
```

### Steepest Descent Method

Steepest descent lives in `com.yishape.lab.math.optimize.newton` and is the most basic gradient-descent algorithm.

#### Class Parameters

```java
public class RereSteepestDescent implements IOptimizer {
    private double tolerance = 1e-6;        // convergence tolerance
    private int maxIterations = 1000;       // maximum iterations
    private double initialStepSize = 1.0;   // initial step size
}
```

#### Usage Examples

```java
// Create steepest descent optimizer
IOptimizer optimizer = Opts.steepestDescent();
// Defaults: tolerance=1e-6, maxIterations=1000, initialStepSize=1.0
// Opts.steepestDescent() has no parameter overload

// Execute optimization (initX / objFun / grdFun defined as above)
OptResult result = optimizer.optimize(initX, objFun, grdFun);

System.out.println("Optimal value: " + result.getOptimalValue());
System.out.println("Optimal point: " + result.getOptimalPoint());
```

## Advanced Features

### Parameter Configuration

#### L-BFGS Parameters

```java
// Optimization parameters (tolerance, maxSteps)
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);
// Number of stored history pairs m is fixed at 10 in Opts.lbfgs
```

#### Online SGD Parameters

```java
RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();

// Basic parameters
optimizer.setLearningRate(0.01);         // learning rate (double)
optimizer.setMomentum(0.9f);             // momentum coefficient (float)
optimizer.setWeightDecay(0.0001f);       // weight decay (float)

// Learning-rate schedule
optimizer.setLrDecayRate(0.1f);          // decay rate (float)
optimizer.setLrDecayStep(1000);          // decay step (int)

// Output control
optimizer.setVerbose(true);              // verbose output
```

#### Online Adam Parameters

```java
RereOnlineAdam optimizer = (RereOnlineAdam) Opts.onlineAdam(0.001, 0.9f, 0.999f);

// Basic parameters
optimizer.setLearningRate(0.001);        // learning rate (double)
optimizer.setBeta1(0.9f);                // first-moment decay (float)
optimizer.setBeta2(0.999f);              // second-moment decay (float)
optimizer.setEpsilon(1e-8f);             // numerical stability constant (float)
optimizer.setWeightDecay(0.0001f);       // weight decay (float)

// Advanced parameters
optimizer.setAmsgrad(false);             // whether to use AMSGrad

// Learning-rate schedule
optimizer.setLrDecayRate(0.1f);          // decay rate (float)
optimizer.setLrDecayStep(1000);          // decay step (int)

// Output control
optimizer.setVerbose(true);              // verbose output
```

#### Line Search Parameters

```java
// c1: Armijo condition parameter (default: 1e-4)
// c2: Wolfe condition parameter (default: 0.9)
// initialStepSize: initial step size (default: 1.0)
RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);
```

### Convergence Monitoring

#### L-BFGS Convergence Monitoring

```java
// Create L-BFGS optimizer (tolerance, maxSteps)
IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);

// Execute optimization and monitor convergence
OptResult result = optimizer.optimize(initX, objFun, grdFun);

// Check final gradient norm (norm2() returns a 1-element IVector; use norm2Value())
IVector finalGradient = grdFun.computeGradient(result.getOptimalPoint());
double gradientNorm = finalGradient.norm2Value();
System.out.println("Final gradient norm: " + gradientNorm);
System.out.println("Converged: " + (gradientNorm < 1e-6));
```

#### Online Optimizer Convergence Monitoring

```java
// Create online optimizer
IOnlineOptimizer optimizer = Opts.onlineAdam();
optimizer.setLearningRate(0.001);
// setVerbose is not exposed on IOnlineOptimizer

// Initialize
optimizer.initialize(initialParams);

// Online learning loop
double previousLoss = Double.MAX_VALUE;
for (int i = 0; i < maxIterations; i++) {
    IVector gradient = computeGradient(optimizer.getCurrentParams());
    double currentLoss = computeLoss(optimizer.getCurrentParams());

    optimizer.step(gradient, (float) currentLoss);

    if (Math.abs(currentLoss - previousLoss) < 1e-8) {
        System.out.println("Loss converged at step " + i);
        break;
    }

    if (currentLoss < 1e-6) {
        System.out.println("Target loss reached at step " + i);
        break;
    }

    previousLoss = currentLoss;
}
```

### Custom Objective Functions

#### Linear Regression Objective Function

Note that `IVector` reductions such as `sum()`, `norm2()`, and `innerProduct()` return a one-element `IVector`. Use the scalar accessors `sumValue()`, `norm2Value()`, `meanValue()`, `innerProductValue()` when a `double` is needed. Element access is `x.get(i)` (primitive `double`); subtraction is `sub`, not `subtract`.

```java
public class LinearRegressionObjective implements IObjectiveFunction, IGradientFunction {
    private IMatrix X;
    private IVector y;
    private double lambda1;  // L1 regularization coefficient
    private double lambda2;  // L2 regularization coefficient

    public LinearRegressionObjective(IMatrix X, IVector y, double lambda1, double lambda2) {
        this.X = X;
        this.y = y;
        this.lambda1 = lambda1;
        this.lambda2 = lambda2;
    }

    @Override
    public double computeObjective(IVector w) {
        // Predictions
        IVector yPred = X.mmul(w);

        // Residuals (IVector.sub, not subtract)
        IVector residuals = yPred.sub(y);

        // Mean squared error (sum() returns IVector; use sumValue())
        double mse = residuals.square().sumValue() / (2 * X.getRowNum());

        // Regularization terms
        double l1Reg = lambda1 * w.abs().sumValue();
        double l2Reg = lambda2 * w.square().sumValue() / 2;

        return mse + l1Reg + l2Reg;
    }

    @Override
    public IVector computeGradient(IVector w) {
        IVector yPred = X.mmul(w);
        IVector residuals = yPred.sub(y);

        IVector grad = X.transpose().mmul(residuals).divideByScalar(X.getRowNum());

        if (lambda1 > 0) {
            IVector l1Grad = w.sign().multiplyByScalar(lambda1);
            grad = grad.add(l1Grad);
        }

        if (lambda2 > 0) {
            IVector l2Grad = w.multiplyByScalar(lambda2);
            grad = grad.add(l2Grad);
        }

        return grad;
    }
}

// Use the custom objective (this class implements both interfaces, so one instance is fine)
LinearRegressionObjective objFun = new LinearRegressionObjective(X, y, 0.01, 0.1);
IOptimizer optimizer = Opts.lbfgs();
OptResult result = optimizer.optimize(initW, objFun, objFun);
System.out.println("Optimal value: " + result.getOptimalValue());
System.out.println("Optimal point: " + result.getOptimalPoint());
```

## Performance Features

### Convergence Performance

- **L-BFGS**: superlinear convergence, good for large-scale problems
- **Online SGD**: linear convergence, good for online learning
- **Online Adam**: adaptive convergence, good for non-convex optimization
- **Line search**: guarantees decrease, improves optimization stability
- **Memory efficiency**: limited-memory implementation, good for high-dimensional problems

### Numerical Stability

- Gradient clipping on the AD path (`IDiffTensor.clipGradNorm` / `IDiffTensor.clipGradValue`) prevents gradient explosion
- Step-size control helps convergence
- Condition-number checks improve stability

### Parallelization Support

- Vector operation parallelization (SIMD)
- Matrix operation optimization (HPC GEMM where available)
- Multi-threading support (future version)

## Notes

1. **Initial point selection**: a good initial point helps convergence
2. **Parameter tuning**: adjust optimizer parameters to the problem
3. **Convergence criteria**: set tolerances sensibly
4. **Numerical precision**: watch floating-point precision limits

## Extensibility

The optimization package is designed for extension:

- new optimization algorithms (Adam, RMSprop, LAMB, … already ship as online optimizers)
- adaptive parameter adjustment
- distributed optimization support (`ConsensusAdmm`)
- GPU-accelerated optimization (removed in v0.3.7, may return in future versions)

## Application Scenarios

### Machine Learning

- Model parameter optimization
- Loss function minimization
- Feature selection optimization
- Online / incremental learning
- Streaming data processing

### Scientific Computing

- Function optimization
- Parameter estimation
- Numerical solving

### Engineering Optimization

- Design parameter optimization
- Control system optimization
- Resource allocation optimization

## Autodiff Integration

For problems that would otherwise need hand-written gradients, use `AD.optimize()` to derive gradients automatically:

```java
// Traditional path: hand-written objFun + grdFun (~30 lines)
// AD path: define only the loss (~5 lines)
var result = AD.optimize(w0,
    w -> Xc.matmul(w).sub(y).square().mean(),  // MSE loss
    Opts.lbfgs()
);
var optimal = result.getOptimalPoint();
```

`AD.optimize()` accepts every `IOptimizer` (L-BFGS, DFP, conjugate gradient, steepest descent). Online optimizers (SGD, Adam) integrate via `AD.autogradOptimizer()` and `AD.onlineLearn()`. See [Autodiff-Reference](Autodiff-Reference.md).

## FAQ

### Q1: Linear programming (LP) or nonlinear programming (NLP/UNLP)?

| Problem type | Constraints / objective | Recommended solver |
|---------|----------|-----------|
| Linear programming (LP) | linear constraints + linear objective | `RereSimplexLinProgSolver` (simplex) or `InteriorPointLinProgSolver` (interior point) |
| Integer programming (ILP) | LP + integer variables | `RereIntegerProg` |
| Nonlinear programming (NLP) | nonlinear constraints or objective | `RereLBFGS` / `RereSteepestDescent` |

**Rule of thumb**: if constraints and objective are degree-1 polynomials (lines / planes), it is LP; otherwise NLP.

### Q2: Simplex or interior point?

| Method | Good for | Notes |
|------|---------|------|
| **Simplex** | sparse matrices, medium scale | often fast, but worst-case exponential time |
| **Interior point** | large scale, dense matrices | polynomial-time convergence, stable |

**Practical advice**: start with interior point (`InteriorPointLinProgSolver`), unless you know the problem suits simplex and is small.

### Q3: L-BFGS or gradient descent?

**Almost always L-BFGS**:

- L-BFGS is quasi-Newton: it uses curvature history to approximate the Hessian and approaches second-order rates on strongly convex problems
- Gradient descent is strictly first order and converges more slowly

L-BFGS needs a differentiable objective (a gradient). If the objective is not differentiable, use `RereSteepestDescent` or SGD/Adam.

### Q4: What if optimization does not converge?

Check in this order:

1. **Initial point** → try another start (random, or from physical meaning)
2. **Gradient bug** → verify with finite differences: `RereMathUtil.allClose(givenGrad, numericalGrad, 1e-3, 1e-6)`
3. **Step size too large** → for online optimizers (`IOnlineOptimizer` only) lower the learning rate (`optimizer.setLearningRate(1e-4)`); for batch optimizers such as `Opts.lbfgs()` the step size is line-search-driven — tighten convergence with `Opts.lbfgs(tolerance, maxSteps)`
4. **Non-convex objective** → multi-start and keep the best result
5. **Constraint conflict** → check that a feasible region exists

### Q5: How do I handle constrained optimization?

Wrap a base optimizer with `LagrangeMultiplierSolver` for equality constraints. For harder cases:

1. **Equality constraints** → Lagrange multiplier method (`LagrangeMultiplierSolver` in `optimize.constraint`)
2. **LP equality constraints** → `ILinProgSolver.solveEq(...)` or `LangMultiplierLinProgSolver`
3. **Inequality constraints** → sequential quadratic programming (SQP) or penalty methods

## Examples

Runnable end-to-end programs live in [Optimization-Examples](examples/Optimization-Examples.md).

## See Also

- [Machine Learning](Machine-Learning.md) — `ML` facade training loops that consume these optimizers
- [Autodiff Reference](Autodiff-Reference.md) — `AD.optimize()` and automatic gradient derivation
- [Optimization Examples](examples/Optimization-Examples.md) — complete example programs
- [Matrix Operations](Matrix-Operations.md) — `Linalg` vectors and matrices used as optimizer inputs
