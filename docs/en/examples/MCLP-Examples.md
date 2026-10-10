# Multi-Criteria Linear Programming Examples

**English** | [简体中文](../../zh/examples/MCLP-Examples.md)

Runnable usage examples for multi-criteria linear programming (MCLP) through
the `Opts.mclp` facade. The API guide is in
[MCLP-Operations](../MCLP-Operations.md). Prefer `Linalg.matrix` /
`Linalg.vector` for matrix/vector construction, consistent with other library
documentation.

## Table of Contents

- [Quick Start](#quick-start)
- [Complete Workflow Examples](#complete-workflow-examples)
  - [1. Weighted Sum Method](#1-weighted-sum-method)
  - [2. Lexicographic Method](#2-lexicographic-method)
  - [3. Goal Programming](#3-goal-programming)
- [Pareto Frontier Analysis](#pareto-frontier-analysis)
- [AHP Method](#ahp-method)
- [TOPSIS Method](#topsis-method)
- [Interactive STEM Method](#interactive-stem-method)
- [Result Analysis](#result-analysis)
- [Troubleshooting](#troubleshooting)
- [See Also](#see-also)

## Quick Start

Smallest complete example: three objectives, three inequality constraints,
weighted-sum solver.

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;

public class MclpExamplesQuickStart {
    public static void main(String[] args) {
        IVector[] c = {
            Linalg.vector(1.0, 2.0, 3.0),
            Linalg.vector(2.0, 1.0, 2.0),
            Linalg.vector(1.0, 1.0, 1.0)
        };
        IMatrix A_ub = Linalg.matrix(new double[][]{
            {1.0, 1.0, 1.0},
            {2.0, 1.0, 0.0},
            {0.0, 1.0, 1.0}
        });
        IVector b_ub = Linalg.vector(10.0, 8.0, 7.0);

        IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});
        MclpResult result = solver.solve(c, A_ub, b_ub);

        System.out.println(result.getSummary());
        System.out.println("Solution: " + result.getSelectedSolution());
        System.out.println("Objective values: " + java.util.Arrays.toString(
            result.getSelectedObjectiveValues()));
    }
}
```

---

## Complete Workflow Examples

### 1. Weighted Sum Method

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.IMclpSolver;
import com.yishape.lab.math.optimize.mclp.MclpResult;
import java.util.Arrays;

// Objective coefficients (3 objectives)
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0, 3.0}),  // objective 1: min x1 + 2*x2 + 3*x3
    Linalg.vector(new double[]{2.0, 1.0, 2.0}),  // objective 2: min 2*x1 + x2 + 2*x3
    Linalg.vector(new double[]{1.0, 1.0, 1.0})   // objective 3: min x1 + x2 + x3
};

// Inequality constraints Ax <= b
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},   // x1 + x2 + x3 <= 10
    {2.0, 1.0, 0.0},   // 2*x1 + x2 <= 8
    {0.0, 1.0, 1.0}    // x2 + x3 <= 7
});
IVector b_ub = Linalg.vector(new double[]{10, 8, 7});

// Weighted sum solver (weights: 0.5, 0.3, 0.2)
IMclpSolver solver = Opts.mclp.weightedSumMclp(new double[]{0.5, 0.3, 0.2});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println(result.getSummary());
IVector selectedSolution = result.getSelectedSolution();
double[] objValues = result.getSelectedObjectiveValues();
System.out.println("Solution: " + selectedSolution);
System.out.println("Objective Values: " + Arrays.toString(objValues));
```

### 2. Lexicographic Method

```java
// Objectives
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0}),   // objective 1 (highest priority)
    Linalg.vector(new double[]{0.0, 1.0}),   // objective 2 (next priority)
    Linalg.vector(new double[]{1.0, 1.0})    // objective 3 (lowest priority)
};

// Constraints
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 0.0},
    {0.0, 1.0},
    {1.0, 1.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 8, 12});

// Lexicographic solver: optimize objective 0, then 1, then 2
IMclpSolver solver = Opts.mclp.lexicographicMclp(new int[]{0, 1, 2});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println(result.getSummary());
System.out.println("Selected Solution: " + result.getSelectedSolution());
```

### 3. Goal Programming

```java
// Objectives
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0}),
    Linalg.vector(new double[]{2.0, 1.0})
};

// Constraints
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0},
    {2.0, 1.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 15});

// Goal values and weights
double[] goals = new double[]{5.0, 8.0};
double[] weights = new double[]{1.0, 0.5};

IMclpSolver solver = Opts.mclp.goalProgrammingMclp(goals, weights);

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("Goal Programming Result:");
System.out.println("Goals: " + Arrays.toString(result.getGoals()));
System.out.println("Solution: " + result.getSelectedSolution());
System.out.println("Objective Values: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

---

## Pareto Frontier Analysis

### Generate and analyze a Pareto frontier

The problem below has a genuine cost-quality trade-off: minimizing
`x1 + 4*x2` and maximizing `x1 + 4*x2` pull in opposite directions, and the
demand / resource constraints keep both extremes feasible.

```java
import java.util.Arrays;
import java.util.List;

// Pareto optimal solver (100 weight samples)
IMclpSolver solver = Opts.mclp.paretoMclp(100);

// Bi-objective problem with a real trade-off
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),    // cost (minimize)
    Linalg.vector(new double[]{-1.0, -4.0})   // quality (maximize x1+4*x2 -> negate)
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   (demand)
    {1.0, 2.0}      // x1 + 2*x2 <= 14 (resource)
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

MclpResult result = solver.solve(c, A_ub, b_ub);

// Pareto frontier
List<double[]> paretoFront = result.getObjectiveValues();
List<Integer> nonDominatedIndices = result.getNonDominatedSolutions();

System.out.println("=== Pareto Frontier Analysis ===");
System.out.println("Total Solutions: " + result.getNumSolutions());
System.out.println("Non-dominated Solutions: " + nonDominatedIndices.size());

// Print Pareto frontier points (quality printed as raw scale)
for (int idx : nonDominatedIndices) {
    double[] objVals = result.getObjectiveValues(idx);
    System.out.printf("Pareto Point: x=%s cost=%.4f quality=%.4f%n",
        result.getSolution(idx), objVals[0], -objVals[1]);
}

// Ideal and nadir points
double[] ideal = result.getIdealPoint();
double[] nadir = result.getNadirPoint();
System.out.println("Ideal Point: " + Arrays.toString(ideal));
System.out.println("Nadir Point: " + Arrays.toString(nadir));
```

Expected output (two distinct Pareto points, cost rises as quality rises):

```
=== Pareto Frontier Analysis ===
Total Solutions: 2
Non-dominated Solutions: 2
Pareto Point: x=[6, 0] cost=6.0000 quality=6.0000
Pareto Point: x=[0, 7] cost=28.0000 quality=28.0000
Ideal Point: [6.0, -28.0]
Nadir Point: [28.0, -6.0]
```

---

## AHP Method

### Derive weights with AHP

```java
// Pairwise comparison matrix (Saaty 1-9 scale)
// objective 1 vs 2: equally important (1)
// objective 1 vs 3: slightly more important (3)
// objective 2 vs 3: slightly more important (2)
IMatrix comparisonMatrix = Linalg.matrix(new double[][]{
    {1.0, 1.0, 3.0},
    {1.0, 1.0, 2.0},
    {1.0/3.0, 1.0/2.0, 1.0}
});

IMclpSolver solver = Opts.mclp.ahpMclp(comparisonMatrix);

// MCLP problem
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 2.0, 1.0}),
    Linalg.vector(new double[]{2.0, 1.0, 1.0}),
    Linalg.vector(new double[]{1.0, 1.0, 2.0})
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0, 1.0},
    {2.0, 1.0, 0.0}
});
IVector b_ub = Linalg.vector(new double[]{10, 8});

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("AHP-based MCLP Result:");
System.out.println("Solution: " + result.getSelectedSolution());
System.out.println("Weights (from AHP): " + Arrays.toString(result.getWeights()));
```

---

## TOPSIS Method

### Multi-attribute decision

All MCLP objectives are **minimized**. Negate the coefficients of a benefit
criterion so that larger raw values become smaller objective values; negate
the reported objective again to recover the raw scale.

```java
// Objectives (all minimized; quality is a benefit criterion → negated)
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),     // cost (minimize)
    Linalg.vector(new double[]{-1.0, -4.0}),   // quality (maximize → negate)
    Linalg.vector(new double[]{2.0, 2.0})      // time (minimize)
};

// Constraints (demand + resource limit)
IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   (demand)
    {1.0, 2.0}      // x1 + 2*x2 <= 14 (resource)
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

// Weights over cost / quality / time
double[] weights = new double[]{0.5, 0.3, 0.2};

IMclpSolver solver = Opts.mclp.topsisMclp(weights);
MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("TOPSIS Result:");
System.out.println("Selected Solution: " + result.getSelectedSolution());
System.out.println("Objective Values: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

Expected output for `weights = {0.5, 0.3, 0.2}`:

```
TOPSIS Result:
Selected Solution: [6, 0]
Objective Values: [6.0, -6.0, 12.0]
```

Different weight vectors select different points — the cost-quality trade-off
is visible as the weights shift from cost-heavy to quality-heavy (objective
values as returned, quality still negated):

| weights (cost, quality, time) | selected x | objectives |
|-------------------------------|-----------|------------|
| `[0.5, 0.3, 0.2]` | `[6, 0]` | `[6.0, -6.0, 12.0]` |
| `[0.2, 0.6, 0.2]` | `[0, 7]` | `[28.0, -28.0, 14.0]` |

The time objective is degenerate (its minimum is attained at multiple vertices),
so which time-optimal vertex enters the candidate set — and therefore some
selections — can depend on the LP backend. The rows above were verified under
both the HiGHS path and the Simplex fallback.

`RereTopsis.setMaximizationFlags(boolean[])` is an alternative to coefficient
negation when you keep the concrete class.

---

## Interactive STEM Method

### Decision-maker feedback loop

`RereInteractive.DecisionMakerCallback` declares two methods. `provideFeedback`
returns a `DecisionMakerResponse` and is invoked once per iteration whenever
convergence is not already satisfied. Initial aspiration levels come from the
callback's `getAspirationLevels()`, consulted once before the loop. If it
returns null or empty, the solver falls back to `setAspirationLevels(...)`;
if that is also unset, to the ideal point.

`Opts.mclp.interactiveMclp(...)` returns `IMclpSolver`. When you need the
aspiration / weight / iteration setters, cast the result to `RereInteractive`.

```java
import java.util.Arrays;

import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.mclp.RereInteractive;

// Problem with a cost-quality trade-off
IVector[] c = new IVector[]{
    Linalg.vector(new double[]{1.0, 4.0}),     // cost (minimize)
    Linalg.vector(new double[]{-1.0, -4.0})    // quality (maximize -> negate)
};

IMatrix A_ub = Linalg.matrix(new double[][]{
    {-1.0, -1.0},   // x1 + x2 >= 6   (demand)
    {1.0, 2.0}      // x1 + 2*x2 <= 14 (resource)
});
IVector b_ub = Linalg.vector(new double[]{-6, 14});

// Interactive solver with decision-maker callback
RereInteractive solver = (RereInteractive) Opts.mclp.interactiveMclp(
    new RereInteractive.DecisionMakerCallback() {
        @Override
        public RereInteractive.DecisionMakerResponse provideFeedback(
                IVector currentSolution, double[] objectiveValues, int iteration) {
            System.out.println("iter=" + iteration
                + " solution=" + currentSolution
                + " objectives=" + Arrays.toString(objectiveValues));

            // First iteration: cost-heavy weights pick the cheap point.
            // Adjust to quality-heavy weights to flip the selection.
            if (iteration == 0) {
                System.out.println("  decision maker adjusts weights -> [0.2, 0.8]");
                return RereInteractive.DecisionMakerResponse.notSatisfiedAdjustWeights(
                    new double[]{0.2, 0.8});
            }
            System.out.println("  decision maker satisfied");
            return RereInteractive.DecisionMakerResponse.satisfied();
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

MclpResult result = solver.solve(c, A_ub, b_ub);

System.out.println("Final weights: " + Arrays.toString(result.getWeights()));
System.out.println("Selected solution: " + result.getSelectedSolution());
System.out.println("Objectives: " + Arrays.toString(result.getSelectedObjectiveValues()));
```

Expected output — `provideFeedback` runs twice and the solution flips when the
weights change:

```
iter=0 solution=[6, 0] objectives=[6.0, -6.0]
  decision maker adjusts weights -> [0.2, 0.8]
iter=1 solution=[0, 7] objectives=[28.0, -28.0]
  decision maker satisfied
Final weights: [0.2, 0.8]
Selected solution: [0, 7]
Objectives: [28.0, -28.0]
```

---

## Result Analysis

### Compute multiple metrics

`getSolutions()` and `getObjectiveValues()` are parallel lists (same size).
`getIndividualResults()` is per-priority and may have a different length — do
not assume it matches `getSolutions().size()`.

```java
import java.util.Arrays;
import java.util.List;

// All solutions and their objective values
List<IVector> solutions = result.getSolutions();
List<double[]> objectiveValues = result.getObjectiveValues();

System.out.println("=== Solution Analysis ===");
System.out.println("Number of solutions: " + solutions.size());
System.out.println("Number of objectives: " + result.getNumObjectives());

// Inspect each solution
for (int i = 0; i < solutions.size(); i++) {
    double[] objs = objectiveValues.get(i);
    IVector sol = solutions.get(i);
    boolean isPareto = result.isParetoOptimal(i);

    System.out.printf("Solution %d:%n", i);
    System.out.printf("  x = %s%n", sol);
    System.out.printf("  f(x) = %s%n", Arrays.toString(objs));
    System.out.printf("  Pareto Optimal: %s%n", isPareto);
}

// Ideal and nadir points recomputed from the solution set
double[] ideal = result.computeIdealPoint();
double[] nadir = result.computeNadirPoint();
System.out.println("Ideal Point: " + Arrays.toString(ideal));
System.out.println("Nadir Point: " + Arrays.toString(nadir));

// Diversity and hypervolume (hypervolume is meaningful for bi-objective problems)
System.out.printf("Diversity Metric: %.4f%n", result.getDiversityMetric());
System.out.printf("Hypervolume: %.4f%n", result.getHypervolume());
```

### Print a detailed report

```java
// Summary
System.out.println(result.getSummary());

// Detailed report
System.out.println(result.getDetailedReport());
```

---

## Troubleshooting

### 1. Conflicting constraints

```java
// Problem: no feasible solution

// Solution: relax the constraints or check their settings
IMatrix A_ub = Linalg.matrix(new double[][]{
    {1.0, 1.0},    // original constraint was too tight
    {2.0, 1.5}     // adjusted to a looser row
});
IVector b_ub = Linalg.vector(new double[]{15, 20});  // relaxed right-hand side
```

### 2. Difficulty choosing weights

```java
// Problem: uncertain how to set weights

// Solution: use AHP or the Pareto method
IMclpSolver solver = Opts.mclp.ahpMclp();  // equal weights 1/n (pass a comparison matrix for AHP derivation)
// or
IMclpSolver pareto = Opts.mclp.paretoMclp(200);  // 200 weight samples
```

### 3. Difficulty interpreting results

```java
// Use Pareto frontier analysis
MclpResult result = Opts.mclp.paretoMclp(100).solve(c, A_ub, b_ub);

List<Integer> paretoIndices = result.getNonDominatedSolutions();
System.out.println("Pareto Optimal Solutions:");
for (int idx : paretoIndices) {
    double[] objs = result.getObjectiveValues(idx);
    System.out.printf("Index %d: [%s]%n", idx, Arrays.toString(objs));
}
```

---

## See Also

- [MCLP-Operations](../MCLP-Operations.md) — MCLP API guide (solver list, selection guide, references)
- [Optimization Algorithms](../Optimization-Algorithms.md) — LP solvers and single-objective optimizers used inside MCLP
- [Optimization-Examples.md](Optimization-Examples.md) — `Opts` batch/online optimizer examples
