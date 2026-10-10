# Multi-Criteria Quadratic Programming (MCQP)

**English** | [简体中文](../zh/MCQP-Operations.md)

Multi-criteria quadratic programming (MCQP) through the `Opts.mcqp` facade in
`com.yishape.lab.math.optimize`. Seven solvers turn conflicting quadratic
objectives into a decision-ready solution set: weighted sum, lexicographic, goal
programming, Pareto front generation, AHP, TOPSIS, and interactive STEM.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
  - [Bi-Objective Quick Solve](#bi-objective-quick-solve)
  - [Factory Methods](#factory-methods)
  - [Execute Solving](#execute-solving)
- [Core Interface](#core-interface)
  - [IMcqpSolver](#imcqpsolver)
  - [McqpResult](#mcqpresult)
- [Algorithm Overview](#algorithm-overview)
  - [Supported Solvers](#supported-solvers)
- [Relationship with MCLP](#relationship-with-mclp)
- [Algorithm Selection Guide](#algorithm-selection-guide)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

$$\min \; f_i(x) = \frac{1}{2} x^T Q_i x + c_i^T x \quad (i = 1, \dots, k)$$

Multi-Criteria Quadratic Programming (MCQP) extends MCLP to quadratic objective
functions. Each objective carries a symmetric positive-semidefinite matrix
$Q_i$ and a linear coefficient vector $c_i$. MCQP is widely used in portfolio
optimization (Markowitz mean-variance), engineering design, and resource
scheduling where quadratic cost or risk measures are involved.

**Entry point**: `Opts.mcqp` (backs every MCQP solver through `McqpWrapper`).

---

## Quick Start

### Bi-Objective Quick Solve

For the common bi-objective case, use the convenience method. It builds a
weighted-sum solver with weights `w` and `1 - w` and solves in one call:

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mcqp.McqpResult;

public class McqpQuickStart {
    public static void main(String[] args) {
        // Two objectives over two variables
        IMatrix Q1 = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c1 = Linalg.vector(0.0, 0.0);
        IMatrix Q2 = Linalg.matrix(new double[][]{{1.0, 0.0}, {0.0, 1.0}});
        IVector c2 = Linalg.vector(-2.0, -2.0);

        // Unconstrained bi-objective QP (weighted sum under the hood)
        McqpResult result = Opts.mcqp.solveBiObjective(
                Q1, c1, Q2, c2, null, null, 0.5);

        System.out.println(result.getSummary());
        System.out.println("Selected solution: " + result.getSelectedSolution());
    }
}
```

The `getSummary()` banner is library-side wording and is not localized. The
second line, reproduced from an actual run, is:

```
Selected solution: [1, 1]
```

The weighted objective at `w = 0.5` is $x^2/2 + y^2/2 - x - y$, whose unique
minimum is $(1, 1)$ — matching the run. `solveBiObjective` minimizes; it never
maximizes.

### Factory Methods

Every solver is created through `Opts.mcqp`. Unlike the MCLP facade, the MCQP
overloads require their arguments — there are no no-argument forms:

```java
// Weighted sum — weights are required
IMcqpSolver solver = Opts.mcqp.weightedSumQp(new double[]{0.5, 0.3, 0.2});

// Lexicographic — priority order is required (index into the objective array)
IMcqpSolver solver = Opts.mcqp.lexicographicQp(new int[]{0, 2, 1});

// Goal programming — both goals and weights are required
IMcqpSolver solver = Opts.mcqp.goalProgrammingQp(
    new double[]{100, 200, 150},  // goals
    new double[]{1.0, 0.8, 0.5}   // weights
);

// Pareto optimal — sample count is required
IMcqpSolver solver = Opts.mcqp.paretoQp(100);  // 100 samples

// AHP — pairwise comparison matrix is required
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 3.0, 5.0},
    {1.0 / 3.0, 1.0, 2.0},
    {1.0 / 5.0, 1.0 / 2.0, 1.0}
});
IMcqpSolver solver = Opts.mcqp.ahpQp(comparisonMatrix);

// TOPSIS — weights are required
IMcqpSolver solver = Opts.mcqp.topsisQp(new double[]{0.4, 0.3, 0.3});

// Interactive STEM — max iteration count is required.
// A decision-maker callback is ALSO required before solve() — see the note below.
IMcqpSolver solver = Opts.mcqp.interactiveQp(10);  // at most 10 rounds
```

Interactive STEM additionally requires a decision-maker callback.
`McqpWrapper.interactiveQp(int)` returns `IMcqpSolver`, which has no callback
method — obtain the concrete `RereInteractiveQp` and call `setCallback(...)`
before `solve(...)`, otherwise `solve` throws `IllegalStateException`.

### Execute Solving

```java
IMatrix[] Q = new IMatrix[]{Q1, Q2, Q3};
IVector[] c = new IVector[]{c1, c2, c3};

// Inequality-constrained form; pass A_eq / b_eq as null when unused
McqpResult result = solver.solve(Q, c, A_ub, b_ub);

// Final selection
IVector bestSolution = result.getSelectedSolution();
double[] objectives = result.getObjectiveValue(result.getSelectedSolutionIndex());
```

---

## Core Interface

### IMcqpSolver

```java
public interface IMcqpSolver extends Serializable {
    /**
     * Solve a multi-criteria quadratic program (full form).
     * initX may be null.
     */
    McqpResult solve(IMatrix[] Q, IVector[] c, IMatrix A_ub, IVector b_ub,
                     IMatrix A_eq, IVector b_eq, IVector initX);

    /** Inequality-constrained shorthand; A_eq / b_eq / initX become null. */
    default McqpResult solve(IMatrix[] Q, IVector[] c,
                             IMatrix A_ub, IVector b_ub);

    /** Equality-constrained shorthand. */
    default McqpResult solveEq(IMatrix[] Q, IVector[] c,
                               IMatrix A_eq, IVector b_eq);

    String getName();
    default String getDescription();
    McqpSolverType getSolverType();

    static IMcqpSolver of();                                  // weighted sum
    static IMcqpSolver of(McqpSolverType solverType);
}
```

The standard form minimizes each $f_i(x) = \frac{1}{2} x^T Q_i x + c_i^T x$
subject to `A_ub * x <= b_ub`, `A_eq * x = b_eq` (and `x >= 0` inside
`InteriorPointQpSolver`). There is no maximize entry point.

### McqpResult

```java
public class McqpResult implements Serializable {
    // Solution set
    int getNumSolutions();
    int getNumObjectives();
    List<IVector> getSolutions();              // candidate solution set
    List<double[]> getObjectiveValues();       // objective vector per solution
    double[] getObjectiveValue(int index);     // objective vector of one solution
    List<OptResult> getIndividualResults();    // solver-dependent detail (see note)

    // Preference inputs echoed back
    double[] getWeights();                     // preference weights (weighted methods)
    int[] getPriorityOrder();                  // priority order (lexicographic)
    double[] getGoals();                       // goal values (goal programming)

    // Ideal / nadir points
    double[] getIdealPoint();                  // best value per objective (may be null)
    double[] getNadirPoint();                  // worst value per objective (may be null)

    // Pareto analysis
    List<IVector> getParetoFront();            // non-dominated solutions
    static int paretoDominates(double[] a, double[] b);
    static int paretoDominates(double[] a, double[] b, double epsilon);

    // Final selection
    int getSelectedSolutionIndex();
    IVector getSelectedSolution();             // falls back to index 0 when unset
    void setSelectedSolutionIndex(int index);

    // Solver metadata
    McqpSolverType getSolverType();
    String getSolverName();
    boolean isConverged();
    String getConvergenceReason();
    int getTotalIterations();
    long getExecutionTimeMs();

    // Metrics and reporting
    double getParetoCoverage();
    double getDiversityMetric();
    double getHypervolume();                   // bi-objective metric; MCQP solvers leave it 0
    String getSummary();
}
```

`getIndividualResults()` is **not** guaranteed to line up with `getSolutions()`.
Its length is solver-dependent: size 1 for weighted sum / AHP / goal
programming, one entry per priority step for lexicographic (entries may be
`null` when a step fails), one entry per kept sample for Pareto, and empty for
TOPSIS and interactive STEM. Index it independently of the solution list.

---

## Algorithm Overview

### Supported Solvers

MCQP reuses every MCLP strategy, adapted to quadratic objectives. All seven
minimize.

| Solver | Class | Core Idea | Use Case |
|------|------|----------|----------|
| **Weighted Sum** | `RereWeightedSumQp` | Linear weighted sum → single-objective QP | Convex Pareto front, weights known |
| **Lexicographic** | `RereLexicographicQp` | Optimize objectives in priority order | Clear priority order |
| **Goal Programming** | `RereGoalProgrammingQp` | Minimize deviation from goal values | Goal values can be set |
| **Pareto Optimal** | `RereParetoQp` | Generate complete Pareto front | Need global trade-offs |
| **AHP** | `RereAhpQp` | Pairwise comparison matrix → weights | Complex decision problems |
| **TOPSIS** | `RereTopsisQp` | Rank by distance to ideal / anti-ideal | Multi-attribute decisions |
| **Interactive STEM** | `RereInteractiveQp` | Decision-maker feedback loop | Human preference input needed |

---

## Relationship with MCLP

MCQP and MCLP share the same seven-strategy framework. The differences are the
objective form and the facade / result surface:

| Feature | MCLP | MCQP |
|------|------|------|
| Objective | linear $c^T x$ | quadratic $\frac{1}{2} x^T Q x + c^T x$ |
| Use case | resource allocation, production planning | portfolio, risk optimization, structural design |
| Entry | `Opts.mclp` | `Opts.mcqp` |
| Solver strategies | 7 methods | 7 methods (same strategies) |
| Facade overloads | no-arg forms exist (`weightedSumMclp()`, `topsisMclp()`, …) | arguments required (`weightedSumQp(double[])`, `topsisQp(double[])`, …) |
| Bi-objective shortcut | — | `Opts.mcqp.solveBiObjective(...)` |
| Pareto query | `getNonDominatedSolutions()` → `List<Integer>` indices | `getParetoFront()` → `List<IVector>` solutions |
| Selected objectives | `getSelectedObjectiveValues()` | `getObjectiveValue(getSelectedSolutionIndex())` |
| Reporting | `getSummary()` and `getDetailedReport()` | `getSummary()` only |

When $Q_i = 0$ for every objective, MCQP degenerates to MCLP.

Both `IMclpSolver.solve` and `IMcqpSolver.solve` take an optional `initX`
initial point as the last argument of the full form.

---

## Algorithm Selection Guide

MCQP follows the same selection logic as MCLP. See the
[Algorithm Selection Guide](MCLP-Operations.md#algorithm-selection-guide)
section of MCLP-Operations.

---

## Examples

MCQP has no dedicated examples document. The Quick Start above is the complete
runnable MCQP sample. Runnable end-to-end programs for the seven shared solver
strategies (linear case) live in
[MCLP-Examples](examples/MCLP-Examples.md). The single-objective QP classes
(`IQpSolver` / `InteriorPointQpSolver`) that MCQP solvers delegate to are named
in the algorithm-selection table of
[Optimization Algorithms](Optimization-Algorithms.md).

## See Also

- [MCLP-Operations](MCLP-Operations.md) — multi-criteria linear programming; shared strategy framework
- [Optimization Algorithms](Optimization-Algorithms.md) — optimization package overview; names the QP interfaces MCQP solvers delegate to
- [Matrix Operations](Matrix-Operations.md) — `Linalg` vectors and matrices used as MCQP inputs
