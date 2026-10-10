# Multi-Criteria Linear Programming (MCLP)

**English** | [简体中文](../zh/MCLP-Operations.md)

Multi-criteria linear programming (MCLP) through the `Opts.mclp` facade in
`com.yishape.lab.math.optimize`. Seven solvers turn conflicting objectives into
a decision-ready solution set: weighted sum, lexicographic, goal programming,
Pareto front generation, AHP, TOPSIS, and interactive STEM.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Interface](#core-interface)
  - [IMclpSolver](#imclpsolver)
  - [MclpResult](#mclpresult)
- [Algorithm Overview](#algorithm-overview)
  - [Supported Solvers](#supported-solvers)
- [Solver Details](#solver-details)
  - [1. Weighted Sum Method](#1-weighted-sum-method)
  - [2. Lexicographic Method](#2-lexicographic-method)
  - [3. Goal Programming](#3-goal-programming)
  - [4. Pareto Optimal Method](#4-pareto-optimal-method)
  - [5. Analytic Hierarchy Process (AHP)](#5-analytic-hierarchy-process-ahp)
  - [6. TOPSIS Method](#6-topsis-method)
  - [7. Interactive STEM Method](#7-interactive-stem-method)
- [Algorithm Selection Guide](#algorithm-selection-guide)
- [Performance Tuning](#performance-tuning)
- [References](#references)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

Multi-Criteria Linear Programming (MCLP) is a class of optimization problems
where multiple objective functions need to be optimized simultaneously, and
these objectives may conflict with each other. MCLP is widely used in resource
allocation, portfolio optimization, engineering design, and other scenarios
requiring trade-offs between multiple objectives.

**Entry point**: `Opts.mclp` (backs every MCLP solver through `MclpWrapper`).

---

## Quick Start

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;

public class MclpQuickStart {
    public static void main(String[] args) {
        // Three objectives over three variables
        IVector[] c = {
            Linalg.vector(1.0, 2.0, 3.0),
            Linalg.vector(2.0, 1.0, 2.0),
            Linalg.vector(1.0, 1.0, 1.0)
        };

        // Inequality constraints A x <= b
        IMatrix A_ub = Linalg.matrix(new double[][]{
            {1.0, 1.0, 1.0},
            {2.0, 1.0, 0.0},
            {0.0, 1.0, 1.0}
        });
        IVector b_ub = Linalg.vector(10.0, 8.0, 7.0);

        // Weighted-sum solver (weights 0.5 / 0.3 / 0.2)
        IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
        MclpResult result = solver.solve(c, A_ub, b_ub);

        System.out.println(result.getSummary());
        System.out.println("Selected solution: " + result.getSelectedSolution());
    }
}
```

---

## Core Interface

### IMclpSolver

```java
public interface IMclpSolver extends Serializable {
    /**
     * Solve an MCLP problem with the full constraint set.
     * A_eq / b_eq and initX may be null.
     */
    MclpResult solve(IVector[] c, IMatrix A_ub, IVector b_ub,
                     IMatrix A_eq, IVector b_eq, IVector initX);

    /** Inequality-only convenience overload (default method). */
    default MclpResult solve(IVector[] c, IMatrix A_ub, IVector b_ub) { ... }

    /** Equality-only convenience overload (default method). */
    default MclpResult solveEq(IVector[] c, IMatrix A_eq, IVector b_eq) { ... }

    String getName();
    default String getDescription() { return ""; }
    MclpSolverType getSolverType();
}
```

### MclpResult

```java
public class MclpResult implements Serializable {
    // Solution set
    int getNumSolutions();
    int getNumObjectives();
    List<IVector> getSolutions();              // optimal solution set
    List<double[]> getObjectiveValues();       // objective values per solution
    double[] getObjectiveValues(int index);    // objective values of one solution
    List<OptResult> getIndividualResults();    // per-priority OptResult (size may differ from getSolutions())

    // Preference inputs echoed back
    double[] getWeights();                     // preference weights (weighted methods)
    int[] getPriorityOrder();                  // priority order (lexicographic)
    double[] getGoals();                       // goal values (goal programming)

    // Ideal / nadir points
    double[] getIdealPoint();                  // cached ideal point (may be null)
    double[] getNadirPoint();                  // cached nadir point (may be null)
    double[] computeIdealPoint();              // recomputed from solution set
    double[] computeNadirPoint();              // recomputed from solution set

    // Pareto analysis
    List<Integer> getNonDominatedSolutions();  // indices of non-dominated solutions
    boolean isParetoOptimal(int index);

    // Final selection
    int getSelectedSolutionIndex();
    IVector getSelectedSolution();
    double[] getSelectedObjectiveValues();

    // Solver metadata
    MclpSolverType getSolverType();
    String getSolverName();
    boolean isConverged();
    String getConvergenceReason();
    int getTotalIterations();
    long getExecutionTimeMs();

    // Metrics and reporting
    double getParetoCoverage();
    double getDiversityMetric();
    double getHypervolume();                   // meaningful for bi-objective problems
    String getSummary();
    String getDetailedReport();
}
```

---

## Algorithm Overview

### Supported Solvers

| Solver | Class | Core Idea | Use Case |
|------|------|----------|----------|
| **Weighted Sum** | `RereWeightedSum` | Linear weighted sum → single objective | Convex Pareto front, weights known |
| **Lexicographic** | `RereLexicographic` | Optimize objectives in priority order | Clear priority order |
| **Goal Programming** | `RereGoalProgramming` | Minimize deviation from goal values | Goal values can be set |
| **Pareto Optimal** | `RereParetoOptimal` | Generate complete Pareto front | Need global trade-offs |
| **AHP** | `RereAHP` | Pairwise comparison matrix → weights | Complex decision problems |
| **TOPSIS** | `RereTopsis` | Rank by distance to ideal / anti-ideal | Multi-attribute decisions |
| **Interactive STEM** | `RereInteractive` | Decision-maker feedback loop | Human preference input needed |

---

## Solver Details

### 1. Weighted Sum Method

**Mathematical form**:

$$\min \sum_{i=1}^k w_i f_i(x) \quad \text{s.t.} \quad Ax \leq b$$

where $w_i \geq 0$ and $\sum w_i = 1$.

**Characteristics**:
- Simple and computationally efficient
- Works well on convex Pareto fronts
- Cannot reach optima in non-convex regions

```java
// Basic usage
IMclpSolver solver = Opts.mclp.weightedSumMclp();

// With weights
IMclpSolver weighted = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
```

### 2. Lexicographic Method

**Core idea**: optimize objectives one by one in priority order; a lower-priority
objective is considered only after the higher-priority one is optimal.

**Characteristics**:
- Fits scenarios with a clear priority order
- Never sacrifices a high-priority objective to improve a lower one
- Requires the decision maker to state priorities up front

```java
// Optimize by priority: objective 0, then 2, then 1
IMclpSolver solver = Opts.mclp.lexicographicMclp(new int[]{0, 2, 1});
```

### 3. Goal Programming

**Mathematical form**:

$$\min \sum_{i=1}^k d_i^+ + d_i^- \quad \text{s.t.} \quad f_i(x) + d_i^+ - d_i^- = g_i$$

where $g_i$ are goal values and $d_i^+, d_i^-$ are positive/negative deviation
variables.

**Characteristics**:
- Lets the decision maker set a goal value per objective
- Minimizes deviation between actual and goal values
- Supports weighted deviations and priorities

```java
// With goals
IMclpSolver solver = Opts.mclp.goalProgrammingMclp(new double[]{100, 200, 150});

// With goals and weights
IMclpSolver weightedGoals = Opts.mclp.goalProgrammingMclp(
    new double[]{100, 200, 150},  // goals
    new double[]{1.0, 0.8, 0.5}   // weights
);
```

### 4. Pareto Optimal Method

**Core idea**: systematically explore weight space and generate the complete
Pareto front so the decision maker can see the trade-offs between objectives.

**Characteristics**:
- Provides a global view of the optimal solution set
- Lets the decision maker pick a satisfactory solution
- Relatively expensive to compute

```java
// Generate Pareto frontier (100 sampled points)
IMclpSolver solver = Opts.mclp.paretoMclp(100);

// Default sampling count
IMclpSolver defaultSampling = Opts.mclp.paretoMclp();
```

### 5. Analytic Hierarchy Process (AHP)

**Core idea**: derive objective weights from a pairwise comparison matrix on
Saaty's 1–9 scale.

**Characteristics**:
- Suited to complex decision problems
- Models relative importance between objectives
- Requires the decision maker to perform pairwise comparisons

```java
// No comparison matrix: equal weights 1/n (no AHP derivation)
IMclpSolver solver = Opts.mclp.ahpMclp();

// With comparison matrix: AHP derives weights from pairwise comparisons
// comparisonMatrix[i][j] = importance of objective i relative to objective j
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 3.0, 5.0},
    {1.0/3.0, 1.0, 2.0},
    {1.0/5.0, 1.0/2.0, 1.0}
});
IMclpSolver ahp = Opts.mclp.ahpMclp(comparisonMatrix);
```

### 6. TOPSIS Method

**Core idea** (Technique for Order Preference by Similarity to Ideal Solution):
pick the alternative closest to the ideal solution and farthest from the
anti-ideal solution.

**Characteristics**:
- Geometric-distance ranking
- Intuitive and easy to explain
- Needs weight information

```java
// Basic usage
IMclpSolver solver = Opts.mclp.topsisMclp();

// With weights
IMclpSolver weightedTopsis = Opts.mclp.topsisMclp(new double[]{0.4, 0.3, 0.3});
```

### 7. Interactive STEM Method

**Core idea**: the decision maker interacts step by step, adjusting preferences
through feedback until a satisfactory solution is reached.

**Characteristics**:
- Iterative interaction
- Decision maker stays in the loop
- Fits complex preference structures

`RereInteractive.DecisionMakerCallback` declares two methods. `provideFeedback`
returns a `DecisionMakerResponse` (satisfied, adjust aspirations, or adjust
weights) and is invoked once per iteration whenever convergence is not already
satisfied. Initial aspiration levels come from the callback's
`getAspirationLevels()`, consulted once before the loop. If it returns null or
empty, the solver falls back to `setAspirationLevels(...)`; if that is also
unset, to the ideal point.

```java
// Decision-maker callback (anonymous class: two abstract methods)
RereInteractive solver = (RereInteractive) Opts.mclp.interactiveMclp(
    new RereInteractive.DecisionMakerCallback() {
        @Override
        public RereInteractive.DecisionMakerResponse provideFeedback(
                IVector currentSolution, double[] objectiveValues, int iteration) {
            // Called once per iteration until the decision maker is satisfied
            return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                new double[]{0.2, 0.8});
        }

        @Override
        public double[] getAspirationLevels() {
            // Consulted once before the main loop (initial aspiration levels)
            return new double[]{20.0, 20.0};
        }
    });

// Aspirations strictly worse than the ideal point so the loop runs
solver.setAspirationLevels(new double[]{20.0, 20.0});
solver.setWeights(new double[]{0.9, 0.1});
solver.setMaxIterations(5);

// Without a callback: solve() falls back to automatic weight adjustment.
// Aspiration / weight / iteration setters live on RereInteractive, not IMclpSolver.
IMclpSolver plain = Opts.mclp.interactiveMclp();
```

---

## Algorithm Selection Guide

```
What is your decision scenario?
│
├─ Clear priority order
│   └─ Lexicographic Method
│
├─ Know weights or can determine them
│   │
│   ├─ Weights precisely known
│   │   └─ Weighted Sum Method
│   │
│   └─ Need pairwise comparison
│       └─ AHP (Analytic Hierarchy Process)
│
├─ Have specific target values
│   └─ Goal Programming
│
├─ Need global trade-off view
│   └─ Pareto Optimal Method
│
├─ Rank by distance to ideal
│   └─ TOPSIS Method
│
└─ Need human interaction
    └─ Interactive STEM Method
```

---

## Performance Tuning

### Pareto Frontier Sampling

```java
// Increase samples for a more complete Pareto frontier
IMclpSolver solver = Opts.mclp.paretoMclp(500);  // 500 samples
```

### AHP Consistency

```java
// Ensure the pairwise comparison matrix has reasonable consistency.
// Saaty recommends CR < 0.1.
```

---

## References

- Saaty, T. L. (1980). The Analytic Hierarchy Process. *McGraw-Hill*.
- Hwang, C.L. & Yoon, K. (1981). Multiple Attribute Decision Making. *Springer*.
- Steuer, R. E. (1986). Multiple Criteria Optimization. *John Wiley & Sons*.

---

## Examples

Runnable end-to-end programs live in
[MCLP-Examples](examples/MCLP-Examples.md).

## See Also

- [MCLP-Examples](examples/MCLP-Examples.md) — complete example programs
- [Optimization Algorithms](Optimization-Algorithms.md) — LP solvers and single-objective optimizers used inside MCLP
- [Matrix Operations](Matrix-Operations.md) — `Linalg` vectors and matrices used as MCLP inputs
