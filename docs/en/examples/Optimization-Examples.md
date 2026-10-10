# Optimization Algorithm Examples

**English** | [简体中文](../../zh/examples/Optimization-Examples.md)

Runnable optimization examples for the `Opts` facade in `com.yishape.lab.math.optimize` — batch optimizers (L-BFGS, conjugate gradient, DFP, steepest descent), online optimizers (SGD, Adam), linear and integer programming, line search, and `AD.optimize()` autodiff integration. The API guide is in [Optimization-Algorithms](../Optimization-Algorithms.md).

## Table of Contents

- [Quick Start](#quick-start)
- [Basic Optimization Examples](#basic-optimization-examples)
- [Advanced Optimization Examples](#advanced-optimization-examples)
- [Autodiff Optimization Examples](#autodiff-optimization-examples)
- [Line Search Algorithm Examples](#line-search-algorithm-examples)
- [Summary](#summary)
- [See Also](#see-also)

## Quick Start

Minimize a quadratic with `Opts.lbfgs()` — the facade entry for the L-BFGS
batch optimizer. Gradients are supplied by hand; see
[Autodiff Optimization Examples](#autodiff-optimization-examples) to drop them.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.OptResult;

public class OptimizationExamplesQuickStart {
    public static void main(String[] args) {
        // f(x) = (x1-1)^2 + (x2-2)^2, minimum at (1, 2)
        IObjectiveFunction objective = x -> Math.pow(x.get(0) - 1, 2)
                + Math.pow(x.get(1) - 2, 2);
        IGradientFunction gradient = x -> Linalg.vector(
                2 * (x.get(0) - 1), 2 * (x.get(1) - 2));

        IOptimizer optimizer = Opts.lbfgs();
        OptResult result = optimizer.optimize(
                Linalg.vector(-1.0, -1.0), objective, gradient);

        System.out.println("Optimal point: " + result.getOptimalPoint());
        System.out.println("Optimal value: " + result.getOptimalValue());
    }
}
```


---

## Basic Optimization Examples

### Basic L-BFGS Optimizer Usage

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class BasicLBFGSExample {
    public static void main(String[] args) {
        System.out.println("=== Basic L-BFGS Optimization Example ===");

        // Create L-BFGS optimizer (tolerance, maxIterations; m=10 memory default)
        IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);

        System.out.println("Optimizer configured");

        // Define objective function: Rosenbrock function
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (1-x1)² + 100(x2-x1²)²
                return Math.pow(1 - x1, 2) + 100 * Math.pow(x2 - x1 * x1, 2);
            }
        };

        // Define gradient function
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double[] grad = new double[2];
                // ∂f/∂x1 = -2(1-x1) - 400x1(x2-x1²)
                grad[0] = -2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1);
                // ∂f/∂x2 = 200(x2-x1²)
                grad[1] = 200 * (x2 - x1 * x1);

                return Linalg.vector(grad);
            }
        };

        // Set initial point
        IVector initX = Linalg.vector(new double[]{-1.0, -1.0});
        System.out.println("Initial point: " + initX);
        System.out.println("Initial objective: " + objFun.computeObjective(initX));

        // Execute optimization
        System.out.println("\nStarting optimization...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        // Output results
        System.out.println("Optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Theoretical optimal point: [1.0, 1.0]");

        // Verify results
        double error = optimalPoint.sub(Linalg.vector(new double[]{1.0, 1.0})).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Online SGD Optimizer Usage

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.newton.RereOnlineSGD;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class OnlineSGDExample {
    public static void main(String[] args) {
        System.out.println("=== Online SGD Optimization Example ===");

        // Create online SGD optimizer
        RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
        optimizer.setLearningRate(0.1); // was ctor args
        optimizer.setMomentum(0.9f); // was ctor args
        optimizer.setWeightDecay(0.0001f); // was ctor args

        // Configure optimizer parameters
        optimizer.setVerbose(true);  // Verbose output
        optimizer.setLrDecayRate(0.1f);  // Learning rate decay rate
        optimizer.setLrDecayStep(1000);  // Learning rate decay step

        // Define objective function: quadratic function
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (x1-2)² + (x2-3)²
                return Math.pow(x1 - 2.0, 2) + Math.pow(x2 - 3.0, 2);
            }
        };

        // Define gradient function
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                float[] grad = new float[2];
                // ∂f/∂x1 = 2(x1-2)
                grad[0] = (float) (2.0 * (x1 - 2.0));
                // ∂f/∂x2 = 2(x2-3)
                grad[1] = (float) (2.0 * (x2 - 3.0));

                return Linalg.vector(grad);
            }
        };

        // Initialize optimizer
        IVector initialParams = Linalg.vector(new float[]{0.0f, 0.0f});
        optimizer.initialize(initialParams);

        System.out.println("Initial params: " + initialParams);
        System.out.println("Initial loss: " + objFun.computeObjective(initialParams));

        // Online learning loop
        System.out.println("\nStarting online learning...");

        int maxIterations = 100;
        double tolerance = 1e-6;

        for (int i = 0; i < maxIterations; i++) {
            // Compute gradient and loss
            IVector currentParams = optimizer.getCurrentParams();
            IVector gradient = grdFun.computeGradient(currentParams);
            double loss = objFun.computeObjective(currentParams);

            // Perform one optimization step
            IVector updatedParams = optimizer.step(gradient, (float) loss);

            // Check convergence
            if (loss < tolerance) {
                System.out.println("Online SGD converged at step " + (i + 1) + "");
                break;
            }

            // Output progress every 10 steps
            if ((i + 1) % 10 == 0) {
                System.out.printf("step %d: loss = %.6f, lr = %.6f\n",
                        i + 1, loss, optimizer.getCurrentLearningRate());
            }
        }

        // Output final results
        IVector finalParams = optimizer.getCurrentParams();
        double finalLoss = objFun.computeObjective(finalParams);

        System.out.println("\nOnline learning completed!");
        System.out.println("Final params: " + finalParams);
        System.out.println("Final loss: " + finalLoss);
        System.out.println("Total steps: " + optimizer.getCurrentStep());
        System.out.println("Theoretical optimal solution: [2.0, 3.0]");

        // Verify results
        double error = finalParams.sub(Linalg.vector(new float[]{2.0f, 3.0f})).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Online Adam Optimizer Usage

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOnlineOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class OnlineAdamExample {
    public static void main(String[] args) {
        System.out.println("=== Online Adam Optimization Example ===");

        // Create online Adam optimizer (learning rate, beta1, beta2)
        // Opts.onlineAdam has no epsilon/weightDecay overloads — epsilon defaults
        // to 1e-8; weightDecay stays 0. Verbose / AMSGrad / LR-decay setters are
        // concrete-only and omitted here.
        IOnlineOptimizer optimizer = Opts.onlineAdam(0.001, 0.9, 0.999);

        // Define objective function: Rosenbrock function
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (1-x1)² + 100(x2-x1²)²
                return Math.pow(1 - x1, 2) + 100 * Math.pow(x2 - x1 * x1, 2);
            }
        };

        // Define gradient function
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                float[] grad = new float[2];
                // ∂f/∂x1 = -2(1-x1) - 400x1(x2-x1²)
                grad[0] = (float) (-2 * (1 - x1) - 400 * x1 * (x2 - x1 * x1));
                // ∂f/∂x2 = 200(x2-x1²)
                grad[1] = (float) (200 * (x2 - x1 * x1));

                return Linalg.vector(grad);
            }
        };

        // Initialize optimizer
        IVector initialParams = Linalg.vector(new float[]{-1.0f, -1.0f});
        optimizer.initialize(initialParams);

        System.out.println("Initial params: " + initialParams);
        System.out.println("Initial loss: " + objFun.computeObjective(initialParams));

        // Online learning loop
        System.out.println("\nStarting online learning...");

        int maxIterations = 200;
        double tolerance = 1e-6;

        for (int i = 0; i < maxIterations; i++) {
            // Compute gradient and loss
            IVector currentParams = optimizer.getCurrentParams();
            IVector gradient = grdFun.computeGradient(currentParams);
            double loss = objFun.computeObjective(currentParams);

            // Perform one optimization step
            IVector updatedParams = optimizer.step(gradient, (float) loss);

            // Check convergence
            if (loss < tolerance) {
                System.out.println("Online Adam converged at step " + (i + 1) + "");
                break;
            }

            // Output progress every 20 steps
            if ((i + 1) % 20 == 0) {
                System.out.printf("step %d: loss = %.6f, lr = %.6f\n",
                        i + 1, loss, optimizer.getCurrentLearningRate());
            }
        }

        // Output final results
        IVector finalParams = optimizer.getCurrentParams();
        double finalLoss = objFun.computeObjective(finalParams);

        System.out.println("\nOnline learning completed!");
        System.out.println("Final params: " + finalParams);
        System.out.println("Final loss: " + finalLoss);
        System.out.println("Total steps: " + optimizer.getCurrentStep());
        System.out.println("Theoretical optimal solution: [1.0, 1.0]");

        // Verify results
        double error = finalParams.sub(Linalg.vector(new float[]{1.0f, 1.0f})).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Multi-modal Function Optimization

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class MultiModalOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== Multi-modal Function Optimization Example ===");

        // Define multi-modal function: Himmelblau function
        // f(x,y) = (x²+y-11)² + (x+y²-7)²
        IObjectiveFunction himmelblauFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double term1 = x1 * x1 + x2 - 11;
                double term2 = x1 + x2 * x2 - 7;

                return term1 * term1 + term2 * term2;
            }
        };

        IGradientFunction himmelblauGrad = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double[] grad = new double[2];

                // ∂f/∂x1 = 2(x1²+x2-11)(2x1) + 2(x1+x2²-7)
                grad[0] = 2 * (x1 * x1 + x2 - 11) * (2 * x1) + 2 * (x1 + x2 * x2 - 7);
                // ∂f/∂x2 = 2(x1²+x2-11) + 2(x1+x2²-7)(2x2)
                grad[1] = 2 * (x1 * x1 + x2 - 11) + 2 * (x1 + x2 * x2 - 7) * (2 * x2);

                return Linalg.vector(grad);
            }
        };

        // Four global minima of Himmelblau function
        double[][] globalMinima = {
                {3.0, 2.0},  // Global minimum point 1
                {-2.805118, 3.131312},  // Global minimum point 2
                {-3.779310, -3.283186},  // Global minimum point 3
                {3.584428, -1.848126}  // Global minimum point 4
        };

        IOptimizer optimizer = Opts.lbfgs(1e-5, 500);  // tolerance, maxIterations

        // Start optimization from different initial points
        double[][] initialPoints = {
                {0.0, 0.0},  // Origin
                {5.0, 5.0},  // Upper right
                {-5.0, -5.0},  // Lower left
                {5.0, -5.0},  // Lower right
                {-5.0, 5.0}  // Upper left
        };

        System.out.println("Optimize Himmelblau from different initial points");
        System.out.println("Theoretical global minimum: 0.0\n");

        for (int i = 0; i < initialPoints.length; i++) {
            IVector initPoint = Linalg.vector(initialPoints[i]);
            System.out.println("Initial point " + (i + 1) + ": " + initPoint);

            OptResult result = optimizer.optimize(initPoint, himmelblauFun, himmelblauGrad);

            double optimalValue = result.getOptimalValue();
            IVector optimalPoint = result.getOptimalPoint();

            System.out.println("  Optimal point: " + optimalPoint);
            System.out.println("  Optimal value: " + optimalValue);

            // Find nearest global minimum point
            double minDistance = Double.MAX_VALUE;
            int nearestMinIndex = -1;

            for (int j = 0; j < globalMinima.length; j++) {
                double distance = optimalPoint.sub(Linalg.vector(globalMinima[j])).norm2Value();
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestMinIndex = j;
                }
            }

            System.out.println("  Converged to global minimum " + (nearestMinIndex + 1) +
                    " (distance: " + minDistance + ")");
            System.out.println();
        }
    }
}
```

---

## Advanced Optimization Examples

### Lagrange Multiplier Constrained Optimization

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.constraint.LagrangeMultiplierSolver;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class LagrangeMultiplierExample {
    public static void main(String[] args) {
        System.out.println("=== Lagrange Multiplier Constrained Optimization Example ===");

        // Define equality constraint: x1 + x2 = 1
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{1.0});

        // Create Lagrange multiplier solver
        LagrangeMultiplierSolver solver = new LagrangeMultiplierSolver(A_eq, b_eq);

        // Optional: Set parameters
        solver.setPenaltyFactor(1000.0);  // Penalty factor
        solver.setMaxPenaltyIterations(100);  // Maximum penalty iterations
        solver.setPenaltyIncreaseRate(10.0);  // Penalty increase rate

        // Define objective function: minimize x1² + x2²
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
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

        // Initial point
        IVector initX = Linalg.vector(new double[]{0.5, 0.5});

        System.out.println("Objective: minimize x1² + x2²");
        System.out.println("Constraint: x1 + x2 = 1");
        System.out.println("Initial point: " + initX);
        System.out.println("Initial objective: " + objFun.computeObjective(initX));

        // Execute constrained optimization
        System.out.println("\nStarting constrained optimization...");

        OptResult result = solver.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nConstrained optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Theoretical optimal solution: [0.5, 0.5]");
        System.out.println("Theoretical optimal value: 0.5");

        // Verify constraint satisfaction
        double constraintValue = optimalPoint.get(0) + optimalPoint.get(1);
        System.out.println("Constraint check x1 + x2 = " + constraintValue + " (should equal 1)");

        // Verify results
        double error = Math.abs(optimalValue - 0.5);
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Linear Programming Examples


**Important note:**
- The linear programming solver in this library solves **minimization problems**
- To solve a maximization problem, negate the objective coefficients
- Negate the returned optimal value as well to recover the true maximum

#### Simplex Method Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.OptResult;

public class SimplexLinProgExample {
    public static void main(String[] args) {
        System.out.println("=== Simplex Method Linear Programming Example ===");

        // Create simplex solver
        ILinProgSolver solver = Opts.simplexLinProgSolver();

        // Define linear programming problem
        // minimize 2x1 + 3x2
        // subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0
        IVector c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{5.0});

        System.out.println("Linear program:");
        System.out.println("minimize 2x1 + 3x2");
        System.out.println("subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0");

        // Solve
        System.out.println("\nStarting simplex method...");

        OptResult result = solver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);

        double optimalValue = result.getOptimalValue();
        IVector solution = result.getOptimalPoint();

        System.out.println("\nSimplex method completed!");
        System.out.println("Optimal solution: " + solution);
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Theoretical optimal solution: [5.0, 0.0]");
        System.out.println("Theoretical optimal value: 10.0");

        // Verify constraint satisfaction
        double constraintValue = solution.get(0) + solution.get(1);
        System.out.println("Constraint check x1 + x2 = " + constraintValue + " (should equal 5)");
        System.out.println("Non-negativity: x1 = " + solution.get(0) + " ≥ 0, x2 = " + solution.get(1) + " ≥ 0");
    }
}
```

#### Interior Point Method Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.linpg.InteriorPointLinProgSolver;
import com.yishape.lab.math.optimize.OptResult;

public class InteriorPointLinProgExample {
    public static void main(String[] args) {
        System.out.println("=== Interior Point Method Linear Programming Example ===");

        // Create interior point solver
        InteriorPointLinProgSolver solver = new InteriorPointLinProgSolver();

        // Define linear programming problem
        // Express the inequality constraints in equality form
        // minimize 2x1 + 3x2
        // subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0
        IVector c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{5.0});

        System.out.println("Linear program:");
        System.out.println("minimize 2x1 + 3x2");
        System.out.println("subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0");

        // Solve
        System.out.println("\nStarting interior point method...");

        OptResult result = solver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);

        double optimalValue = result.getOptimalValue();
        IVector solution = result.getOptimalPoint();

        System.out.println("\nInterior point method completed!");
        System.out.println("Optimal solution: " + solution);
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Theoretical optimal solution: [5.0, 0.0]");
        System.out.println("Theoretical optimal value: 10.0");

        // Verify constraint satisfaction
        double constraint = solution.get(0) + solution.get(1);
        System.out.println("Constraint check:");
        System.out.println("  x1 + x2 = " + constraint + " (should equal 5.0)");
        System.out.println("  x1 = " + solution.get(0) + " ≥ 0, x2 = " + solution.get(1) + " ≥ 0");
    }
}
```

### Integer Programming Examples

#### Pure Integer Programming Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class PureIntegerProgrammingExample {
    public static void main(String[] args) {
        // Problem Description:
        // Maximize: 3x1 + 2x2
        // Subject to:
        // x1 + x2 ≤ 4
        // 2x1 + x2 ≤ 6
        // x1, x2 ≥ 0 and integers

        // Construct objective (maximize converted to minimization)
        // The solver minimizes, so negate the objective coefficients
        IVector c = Linalg.vector(new double[]{-3.0, -2.0});

        // Construct constraint matrix
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {1.0, 1.0},  // x1 + x2 ≤ 4
                {2.0, 1.0}  // 2x1 + x2 ≤ 6
        });

        // Construct constraint right-hand side
        IVector b_ub = Linalg.vector(new double[]{4.0, 6.0});

        // Create integer programming solver
        RereIntegerProg solver = Opts.integerProg(Opts.simplexLinProgSolver());

        // Set all variables as integer variables
        solver.setAllVariablesInteger();

        // Set algorithm parameters
        solver.setMaxDepth(20);
        solver.setGapTolerance(1e-6);
        solver.setTolerance(1e-9);

        // Solve
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);
        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // Convert back to the true maximum

        // Output results
        System.out.println("=== Pure Integer Programming Example ===");
        System.out.println("Optimal solution: " + solution);
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Theoretical optimal solution: [2.0, 2.0]");
        System.out.println("Theoretical optimal value: 10.0");

        // Verify integer constraints
        System.out.println("\nConstraint verification:");
        for (int i = 0; i < solution.length(); i++) {
            double value = solution.get(i);
            boolean isInteger = Math.abs(value - Math.round(value)) < 1e-9;
            System.out.println("  x" + (i + 1) + " = " + value + " (integer: " + isInteger + ")");
        }

        // Verify linear constraints
        IVector Ax = A_ub.mmul(solution);
        System.out.println("\nLinear constraint verification:");
        for (int i = 0; i < Ax.length(); i++) {
            boolean satisfied = Ax.get(i) <= b_ub.get(i) + 1e-9;
            System.out.println("  constraint " + (i + 1) + ": " + Ax.get(i) + " ≤ " + b_ub.get(i) + " (" + satisfied + ")");
        }
    }
}
```

#### Mixed Integer Programming Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class MixedIntegerProgrammingExample {
    public static void main(String[] args) {
        // Problem Description:
        // Maximize: 4x1 + 3x2 + 2x3
        // Subject to:
        // 2x1 + x2 + x3 ≤ 8
        // x1 + 2x2 + x3 ≤ 7
        // x1, x2 ≥ 0 and integers
        //   x3 ≥ 0 (continuous variable)

        // Construct objective (maximize converted to minimization)
        // The solver minimizes, so negate the objective coefficients
        IVector c = Linalg.vector(new double[]{-4.0, -3.0, -2.0});

        // Construct constraint matrix
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {2.0, 1.0, 1.0},  // 2x1 + x2 + x3 ≤ 8
                {1.0, 2.0, 1.0}  // x1 + 2x2 + x3 ≤ 7
        });

        // Construct constraint right-hand side
        IVector b_ub = Linalg.vector(new double[]{8.0, 7.0});

        // Create integer programming solver (simplex as base solver)
        RereIntegerProg solver = Opts.integerProg(Opts.simplexLinProgSolver());

        // Set only the first two variables as integer variables, the third as continuous
        solver.addIntegerVariables(0, 1);

        // Set algorithm parameters
        solver.setMaxDepth(25);
        solver.setGapTolerance(1e-8);
        solver.setTolerance(1e-10);

        // Solve
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);
        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // Convert back to the true maximum

        // Output results
        System.out.println("=== Mixed Integer Programming Example ===");
        System.out.println("Optimal solution: " + solution);
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Theoretical optimal solution: [3.0, 2.0, 0.0]");
        System.out.println("Theoretical optimal value: 18.0");

        // Verify variable types
        System.out.println("\nVariable type verification:");
        System.out.println("  x1 = " + solution.get(0) + " (integer variable)");
        System.out.println("  x2 = " + solution.get(1) + " (integer variable)");
        System.out.println("  x3 = " + solution.get(2) + " (continuous variable)");

        // Verify integer constraints
        System.out.println("\nInteger constraint verification:");
        for (int i = 0; i < 2; i++) {  // Only check first two variables
            double value = solution.get(i);
            boolean isInteger = Math.abs(value - Math.round(value)) < 1e-9;
            System.out.println("  x" + (i + 1) + " is integer: " + isInteger);
        }

        // Verify linear constraints
        IVector Ax = A_ub.mmul(solution);
        System.out.println("\nLinear constraint verification:");
        for (int i = 0; i < Ax.length(); i++) {
            boolean satisfied = Ax.get(i) <= b_ub.get(i) + 1e-9;
            System.out.println("  constraint " + (i + 1) + ": " + Ax.get(i) + " ≤ " + b_ub.get(i) + " (" + satisfied + ")");
        }
    }
}
```

#### Complex Integer Programming Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.IIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class ComplexIntegerProgrammingExample {
    public static void main(String[] args) {
        System.out.println("=== 0-1 Integer Programming Example ===");

        // Simplified knapsack problem
        // Item values: [3, 4, 5]
        // Item weights: [2, 3, 4]
        // Knapsack capacity: 5
        // Objective: maximize value

        // Build objective (maximize value converted to minimization)
        // The solver minimizes, so negate the value coefficients
        IVector c = Linalg.vector(new double[]{-3.0, -4.0, -5.0});

        // Build constraint matrix (weight constraint)
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {2.0, 3.0, 4.0}  // Weight constraint
        });

        // Build constraint right-hand side (knapsack capacity)
        IVector b_ub = Linalg.vector(new double[]{5.0});

        // Create integer programming solver
        IIntegerProg solver = Opts.intLinProgSolver();

        // Mark all variables as binary (0-1)
        solver.setAllVariablesBinary();

        // Branch-and-bound tuning (maxDepth / gapTolerance / tolerance) is not
        // exposed on IIntegerProg; defaults apply.

        System.out.println("Solving integer program...");
        System.out.println("Objective: maximize 3*x1 + 4*x2 + 5*x3");
        System.out.println("Constraint: 2*x1 + 3*x2 + 4*x3 <= 5");
        System.out.println("Variables: x1, x2, x3 are 0-1");

        // Solve
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);

        if (result == null) {
            System.out.println("No feasible solution found");
            return;
        }

        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // Convert back to a positive value

        // Output results
        System.out.println("Optimal solution: " + solution);
        System.out.println("Optimal value: " + optimalValue);

        // Interpret the solution
        System.out.println("\nSolution analysis:");
        String[] items = {"item1", "item2", "item3"};
        double[] values = {3.0, 4.0, 5.0};
        double[] weights = {2.0, 3.0, 4.0};

        double totalWeight = 0;
        double totalValue = 0;

        for (int i = 0; i < solution.length(); i++) {
            int selected = (int) Math.round(solution.get(i));
            if (selected == 1) {
                System.out.println("  select " + items[i] + " (value: " + values[i] + ", weight: " + weights[i] + ")");
                totalWeight += weights[i];
                totalValue += values[i];
            }
        }

        System.out.println("\nTotal weight: " + totalWeight + " <= 5");
        System.out.println("Total value: " + totalValue);

        // Verify constraints
        IVector Ax = A_ub.mmul(solution);
        boolean feasible = Ax.get(0) <= b_ub.get(0) + 1e-9;
        System.out.println("Feasible: " + feasible);

        // Verify 0-1 constraints
        System.out.println("\n0-1 constraint check:");
        boolean allBinary = true;
        for (int i = 0; i < solution.length(); i++) {
            double value = solution.get(i);
            boolean isBinary = Math.abs(value) < 1e-9 || Math.abs(value - 1.0) < 1e-9;
            allBinary &= isBinary;
            System.out.println("  x" + (i + 1) + " = " + value + " (binary: " + isBinary + ")");
        }
        System.out.println("All variables are binary: " + allBinary);
    }
}
```

#### Solver Performance Comparison Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class SolverPerformanceComparisonExample {
    public static void main(String[] args) {
        // Define test problem
        IVector c = Linalg.vector(new double[]{5.0, 3.0, 4.0, 2.0});
        IMatrix A = Linalg.matrix(new double[][]{
                {2.0, 1.0, 1.0, 3.0},
                {1.0, 3.0, 2.0, 1.0},
                {3.0, 1.0, 2.0, 2.0}
        });
        IVector b = Linalg.vector(new double[]{12.0, 11.0, 15.0});
        int[] integerVars = {0, 1, 2, 3};

        System.out.println("=== Solver Performance Comparison Example ===");

        // Test Simplex method as base solver
        testSolver("Simplex Method",
                Opts.integerProg(Opts.simplexLinProgSolver()),
                c, A, b, integerVars);

        System.out.println();

        // Test Interior-point method as base solver
        testSolver("Interior-Point Method",
                Opts.integerProg(Opts.interPointLinProgSolver()),
                c, A, b, integerVars);
    }

    private static void testSolver(String solverName, RereIntegerProg solver,
                                   IVector c, IMatrix A, IVector b, int[] integerVars) {
        System.out.println("--- " + solverName + " ---");

        // Set integer variables
        solver.addIntegerVariables(integerVars);

        // Set algorithm parameters
        solver.setMaxDepth(25);
        solver.setGapTolerance(1e-6);
        solver.setTolerance(1e-9);

        // Record start time
        long startTime = System.nanoTime();

        try {
            // Solve
            OptResult result = solver.solve(c, A, b);
            IVector solution = result.getOptimalPoint();
            double optimalValue = result.getOptimalValue();

            // Record end time
            long endTime = System.nanoTime();
            double elapsedTime = (endTime - startTime) / 1_000_000.0;  // Convert to milliseconds

            // Output results
            System.out.println("Solving time: " + String.format("%.2f", elapsedTime) + " ms");
            System.out.println("Optimal solution: " + solution);
            System.out.println("Optimal value: " + optimalValue);

            // Verify solution quality
            boolean isInteger = true;
            for (int i : integerVars) {
                double value = solution.get(i);
                if (Math.abs(value - Math.round(value)) > 1e-9) {
                    isInteger = false;
                    break;
                }
            }
            System.out.println("Integer constraints satisfied: " + isInteger);

        } catch (Exception e) {
            long endTime = System.nanoTime();
            double elapsedTime = (endTime - startTime) / 1_000_000.0;
            System.out.println("Solving failed: " + e.getMessage());
            System.out.println("Failure time: " + String.format("%.2f", elapsedTime) + " ms");
        }
    }
}
```

### Conjugate Gradient Method Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class ConjugateGradientExample {
    public static void main(String[] args) {
        System.out.println("=== Conjugate Gradient Method Optimization Example ===");

        // Create conjugate gradient optimizer (defaults;
        // Opts.conjugateGradient has no parameter overload)
        IOptimizer optimizer = Opts.conjugateGradient();

        // Define positive definite matrix A
        IMatrix A = Linalg.matrix(new double[][]{
                {4.0, 1.0},
                {1.0, 3.0}
        });

        // Define vector b
        IVector b = Linalg.vector(new double[]{1.0, 2.0});

        // Define quadratic objective function: f(x) = 0.5 * x^T * A * x - b^T * x
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                IVector Ax = A.mmul(x);
                return 0.5 * x.innerProductValue(Ax) - b.innerProductValue(x);
            }
        };

        // Define gradient function: ∇f(x) = A * x - b
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                return A.mmul(x).sub(b);
            }
        };

        // Initial point
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("Quadratic objective: f(x) = 0.5 * x^T * A * x - b^T * x");
        System.out.println("Matrix A: " + A);
        System.out.println("Vector b: " + b);
        System.out.println("Initial point: " + initX);
        System.out.println("Initial objective: " + objFun.computeObjective(initX));

        // Execute optimization
        System.out.println("\nStarting conjugate gradient optimization...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nConjugate gradient optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Optimal point: " + optimalPoint);

        // Theoretical optimal solution: x* = A^(-1) * b
        IVector theoreticalSolution = A.inv().mmul(b);
        double theoreticalValue = objFun.computeObjective(theoreticalSolution);

        System.out.println("Theoretical optimal solution: " + theoreticalSolution);
        System.out.println("Theoretical optimal value: " + theoreticalValue);

        // Verify results
        double error = optimalPoint.sub(theoreticalSolution).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### DFP Algorithm Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class DFPExample {
    public static void main(String[] args) {
        System.out.println("=== DFP Algorithm Optimization Example ===");

        // Create DFP optimizer (defaults; Opts.dfp has no parameter overload)
        IOptimizer optimizer = Opts.dfp();

        // Define Rosenbrock function
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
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

        System.out.println("Rosenbrock: f(x1, x2) = (1-x1)² + 100(x2-x1²)²");
        System.out.println("Initial point: " + initX);
        System.out.println("Initial objective: " + objFun.computeObjective(initX));

        // Execute optimization
        System.out.println("\nStarting DFP algorithm optimization...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nDFP algorithm optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Theoretical optimal solution: [1.0, 1.0]");
        System.out.println("Theoretical optimal value: 0.0");

        // Verify results
        double error = optimalPoint.sub(Linalg.vector(new double[]{1.0, 1.0})).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Steepest Descent Method Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class SteepestDescentExample {
    public static void main(String[] args) {
        System.out.println("=== Steepest Descent Method Optimization Example ===");

        // Create steepest descent optimizer (defaults;
        // Opts.steepestDescent has no parameter overload)
        IOptimizer optimizer = Opts.steepestDescent();

        // Define quadratic function
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return (x1 - 2) * (x1 - 2) + (x2 - 3) * (x2 - 3);
            }
        };

        // Define gradient function
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double[] grad = new double[2];
                grad[0] = 2 * (x1 - 2);
                grad[1] = 2 * (x2 - 3);

                return Linalg.vector(grad);
            }
        };

        // Initial point
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("Quadratic: f(x1, x2) = (x1-2)² + (x2-3)²");
        System.out.println("Initial point: " + initX);
        System.out.println("Initial objective: " + objFun.computeObjective(initX));

        // Execute optimization
        System.out.println("\nStarting steepest descent optimization...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nSteepest descent optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Theoretical optimal solution: [2.0, 3.0]");
        System.out.println("Theoretical optimal value: 0.0");

        // Verify results
        double error = optimalPoint.sub(Linalg.vector(new double[]{2.0, 3.0})).norm2Value();
        System.out.println("Error vs theoretical optimum: " + error);
    }
}
```

### Mixed Optimization Examples

#### Multi-objective Optimization Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class MultiObjectiveOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== Multi-objective Optimization Example ===");

        // Create L-BFGS optimizer (optional: Opts.lbfgs(tolerance, maxSteps)
        // for non-default settings; defaults m=10, tolerance=1e-6, maxIterations=1000)
        IOptimizer optimizer = Opts.lbfgs();

        // Weight coefficients
        double w1 = 0.6;  // Weight for first objective
        double w2 = 0.4;  // Weight for second objective

        // Define multi-objective optimization: minimize w1*(x1-1)² + w2*(x2-2)²
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double obj1 = (x1 - 1) * (x1 - 1);  // First objective
                double obj2 = (x2 - 2) * (x2 - 2);  // Second objective

                return w1 * obj1 + w2 * obj2;  // Weighted combination
            }
        };

        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double grad1 = w1 * 2 * (x1 - 1);
                double grad2 = w2 * 2 * (x2 - 2);

                return Linalg.vector(new double[]{grad1, grad2});
            }
        };

        // Initial point
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("Multi-objective problem:");
        System.out.println("Objective 1: (x1-1)², weight: " + w1);
        System.out.println("Objective 2: (x2-2)², weight: " + w2);
        System.out.println("Initial point: " + initX);

        // Execute optimization
        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nMulti-objective optimization completed!");
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Weighted objective: " + optimalValue);
        System.out.println("Theoretical optimal solution: [1.0, 2.0]");
    }
}
```

#### Robust Optimization Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

import java.util.Random;

public class RobustOptimizationExample {
    private static final Random random = new Random(42);

    public static void main(String[] args) {
        System.out.println("=== Robust Optimization Example ===");

        // Create L-BFGS optimizer (optional: Opts.lbfgs(tolerance, maxSteps)
        // for non-default settings; defaults m=10, tolerance=1e-6, maxIterations=1000)
        IOptimizer optimizer = Opts.lbfgs();

        // Uncertainty parameters
        double noiseLevel = 0.1;
        int numScenarios = 100;

        // Define robust optimization: minimize expected objective value
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double expectedValue = 0.0;

                // Monte Carlo sampling for expected value
                for (int i = 0; i < numScenarios; i++) {
                    // Add noise
                    double noise1 = random.nextGaussian() * noiseLevel;
                    double noise2 = random.nextGaussian() * noiseLevel;

                    double x1_noisy = x1 + noise1;
                    double x2_noisy = x2 + noise2;

                    // Calculate noisy objective value
                    double scenarioValue = (x1_noisy - 1) * (x1_noisy - 1) + (x2_noisy - 1) * (x2_noisy - 1);
                    expectedValue += scenarioValue;
                }

                return expectedValue / numScenarios;
            }
        };

        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double grad1 = 0.0;
                double grad2 = 0.0;

                // Numerical gradient calculation
                double h = 1e-6;

                IVector xPlus1 = Linalg.vector(new double[]{x1 + h, x2});
                IVector xMinus1 = Linalg.vector(new double[]{x1 - h, x2});
                grad1 = (objFun.computeObjective(xPlus1) - objFun.computeObjective(xMinus1)) / (2 * h);

                IVector xPlus2 = Linalg.vector(new double[]{x1, x2 + h});
                IVector xMinus2 = Linalg.vector(new double[]{x1, x2 - h});
                grad2 = (objFun.computeObjective(xPlus2) - objFun.computeObjective(xMinus2)) / (2 * h);

                return Linalg.vector(new double[]{grad1, grad2});
            }
        };

        // Initial point
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("Robust optimization problem:");
        System.out.println("Objective: E[(x1+ε1-1)² + (x2+ε2-1)²]");
        System.out.println("Noise level: " + noiseLevel);
        System.out.println("Scenarios: " + numScenarios);
        System.out.println("Initial point: " + initX);

        // Execute optimization
        System.out.println("\nStarting robust optimization...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nRobust optimization completed!");
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Expected objective: " + optimalValue);
        System.out.println("Theoretical optimal solution: [1.0, 1.0]");
    }
}
```

### Constrained Optimization Problems

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class ConstrainedOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== Constrained Optimization Example ===");

        // Define constrained objective function
        // minimize f(x,y) = x² + y²
        // subject to x + y >= 1, x >= 0, y >= 0
        IObjectiveFunction constrainedFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                // Basic objective function
                double objective = x1 * x1 + x2 * x2;

                // Penalty function method for constraints
                double penalty = 0;

                // Constraint 1: x + y >= 1
                if (x1 + x2 < 1) {
                    penalty += 1000 * (1 - x1 - x2) * (1 - x1 - x2);
                }

                // Constraint 2: x >= 0
                if (x1 < 0) {
                    penalty += 1000 * x1 * x1;
                }

                // Constraint 3: y >= 0
                if (x2 < 0) {
                    penalty += 1000 * x2 * x2;
                }

                return objective + penalty;
            }
        };

        IGradientFunction constrainedGrad = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double[] grad = new double[2];

                // Basic gradient
                grad[0] = 2 * x1;
                grad[1] = 2 * x2;

                // Constraint gradients
                if (x1 + x2 < 1) {
                    grad[0] += 2000 * (x1 + x2 - 1);
                    grad[1] += 2000 * (x1 + x2 - 1);
                }

                if (x1 < 0) {
                    grad[0] += 2000 * x1;
                }

                if (x2 < 0) {
                    grad[1] += 2000 * x2;
                }

                return Linalg.vector(grad);
            }
        };

        // Create L-BFGS optimizer (optional: Opts.lbfgs(tolerance, maxSteps)
        // for non-default settings; defaults m=10, tolerance=1e-6, maxIterations=1000)
        IOptimizer optimizer = Opts.lbfgs();

        // Start optimization from feasible point
        IVector initPoint = Linalg.vector(new double[]{0.5, 0.5});
        System.out.println("Initial point: " + initPoint);
        System.out.println("Initial objective: " + constrainedFun.computeObjective(initPoint));

        OptResult result = optimizer.optimize(initPoint, constrainedFun, constrainedGrad);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nOptimization results:");
        System.out.println("Optimal point: " + optimalPoint);
        System.out.println("Optimal value: " + optimalValue);

        // Verify constraint satisfaction
        System.out.println("\nConstraint verification:");
        System.out.println("x + y >= 1: " + (optimalPoint.get(0) + optimalPoint.get(1)) + " >= 1");
        System.out.println("x >= 0: " + optimalPoint.get(0) + " >= 0");
        System.out.println("y >= 0: " + optimalPoint.get(1) + " >= 0");

        // Theoretical optimal solution: (0.5, 0.5)
        double theoreticalOptimal = 0.5 * 0.5 + 0.5 * 0.5;
        System.out.println("Theoretical optimal value: " + theoreticalOptimal);
        System.out.println("Error: " + Math.abs(optimalValue - theoreticalOptimal));
    }
}
```

### Large-scale Optimization Problems

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.OptResult;

public class LargeScaleOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== Large-scale Optimization Example ===");

        // Define large-scale quadratic function
        // f(x) = 0.5 * x^T * A * x + b^T * x
        int dimension = 1000;

        // Create random positive definite matrix A
        double[][] A = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = 0; j < dimension; j++) {
                if (i == j) {
                    A[i][j] = 1.0 + Math.random() * 9.0;  // Diagonal elements
                } else {
                    A[i][j] = Math.random() * 0.1 - 0.05;  // Off-diagonal elements
                }
            }
        }

        // Create random vector b
        double[] b = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            b[i] = Math.random() * 2.0 - 1.0;
        }

        IMatrix AMatrix = Linalg.matrix(A);
        IVector bVector = Linalg.vector(b);

        // Define objective function
        IObjectiveFunction largeScaleFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                // f(x) = 0.5 * x^T * A * x + b^T * x
                IVector Ax = AMatrix.mmul(x);
                double quadraticTerm = x.innerProductValue(Ax) * 0.5;
                double linearTerm = bVector.innerProductValue(x);

                return quadraticTerm + linearTerm;
            }
        };

        // Define gradient function
        IGradientFunction largeScaleGrad = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                // ∇f(x) = A * x + b
                return AMatrix.mmul(x).add(bVector);
            }
        };

        // Create L-BFGS optimizer (optional: Opts.lbfgs(tolerance, maxSteps)
        // for non-default settings; m is fixed at 10 in that overload)
        IOptimizer optimizer = Opts.lbfgs();

        // Random initial point
        double[] initArray = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            initArray[i] = Math.random() * 2.0 - 1.0;
        }
        IVector initPoint = Linalg.vector(initArray);

        System.out.println("Dimension: " + dimension);
        System.out.println("Initial objective: " + largeScaleFun.computeObjective(initPoint));
        System.out.println("Starting large-scale optimization...");

        long startTime = System.currentTimeMillis();
        OptResult result = optimizer.optimize(initPoint, largeScaleFun, largeScaleGrad);
        long endTime = System.currentTimeMillis();

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("Optimization completed!");
        System.out.println("Optimal value: " + optimalValue);
        System.out.println("Elapsed: " + (endTime - startTime) + " ms");

        // Verify optimality conditions
        IVector gradient = largeScaleGrad.computeGradient(optimalPoint);
        double gradientNorm = gradient.norm2Value();
        System.out.println("Gradient norm: " + gradientNorm);
        System.out.println("First-order optimal: " + (gradientNorm < 1e-6));
    }
}
```

---

## Autodiff Optimization Examples

### Replace Hand-Written Gradients with Autodiff

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.autodiff.AD;

public class AutodiffOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== Autodiff Optimization Example ===");

        // Objective: minimize f(w) = Σ(w_i - target_i)²
        // No hand-written gradient - AD.optimize derives it
        double[] targetData = {1.0, 1.0};
        var initX = Linalg.vector(new double[]{-1.0, -1.0});
        var result = AD.optimize(initX,
            w -> w.sub(AD.vector(targetData)).square().sum(),
            Opts.lbfgs()
        );

        System.out.println("Optimal value: " + result.getOptimalValue());
        System.out.println("Optimal point: " + result.getOptimalPoint());
    }
}
```

### Online Learning with Autodiff

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import java.util.List;

public class OnlineAutodiffExample {
    public static void main(String[] args) {
        System.out.println("=== Online Learning with Autodiff ===");

        // Wrap an online Adam optimizer with AD
        // No hand-written gradient - the loss definition yields it
        var optimizer = Opts.onlineAdam(0.001, 0.9, 0.999);

        // Each sample is a target vector; loss = ||w - target||²
        List<double[]> data = List.of(
            new double[]{1, 2, 3, 4, 5},
            new double[]{2, 3, 4, 5, 6}
        );

        var learned = AD.onlineLearn(
            Linalg.zeros(5),
            data,
            (w, target) -> w.sub(AD.vector(target)).square().sum(),
            optimizer,
            2  // epochs
        );

        System.out.println("Learned params: " + learned);
    }
}
```

---

## Line Search Algorithm Examples

### Armijo Line Search

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.RereLineSearch;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class LineSearchExample {
    public static void main(String[] args) {
        System.out.println("=== Line Search Algorithm Example ===");

        // Create line searcher
        RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);  // c1, c2, initialStepSize

        // Define search direction
        IVector searchDirection = Linalg.vector(new double[]{-1.0, -1.0});

        // Define objective and gradient functions
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return x1 * x1 + x2 * x2;
            }
        };

        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return Linalg.vector(new double[]{2 * x1, 2 * x2});
            }
        };

        // Current point
        IVector currentPoint = Linalg.vector(new double[]{2.0, 2.0});
        IVector currentGradient = grdFun.computeGradient(currentPoint);

        System.out.println("Current point: " + currentPoint);
        System.out.println("Current gradient: " + currentGradient);
        System.out.println("Search direction: " + searchDirection);

        // Execute line search
        double stepSize = lineSearcher.search(currentPoint, searchDirection,
                objFun, grdFun, currentGradient);

        System.out.println("Step size: " + stepSize);

        // Calculate new point
        IVector newPoint = currentPoint.add(searchDirection.multiplyByScalar(stepSize));
        System.out.println("New point: " + newPoint);
        System.out.println("Objective change: " + (objFun.computeObjective(newPoint) - objFun.computeObjective(currentPoint)));
    }
}
```

---

## Summary

This document walks through the `yishape-math` optimization package:

### 1. Basic Optimization Algorithms
- **L-BFGS** — large-scale unconstrained problems, superlinear convergence
- **Online SGD** — online learning and large data, with momentum and weight decay
- **Online Adam** — momentum plus adaptive learning rate

### 2. Constrained Optimization Algorithms
- **Lagrange multiplier method** — classic handling of equality constraints
- **Penalty function method** — turns constrained problems into unconstrained ones

### 3. Linear Programming Algorithms
- **Simplex method** — classic LP algorithm
- **Interior-point method** — core of modern LP solvers

### 4. Newton-type Methods
- **Conjugate gradient** — large-scale quadratic problems
- **DFP** — quasi-Newton method for medium-scale nonlinear optimization
- **Steepest descent** — simple first-order method

### 5. Advanced Optimization Techniques
- **Multi-objective optimization** — several objective functions at once
- **Robust optimization** — accounts for uncertainty
- **Large-scale optimization** — high-dimensional problems
- **Line search** — precise step-size control
- **Autodiff optimization** — `AD.optimize()` replaces hand-written gradients; online learning + autodiff

### 6. Algorithm Selection Guide
- **Unconstrained** — L-BFGS (medium/large), conjugate gradient (large quadratic), DFP (medium)
- **Constrained** — Lagrange multiplier (equality), penalty method (general)
- **Linear programming** — simplex (small/medium), interior-point (large)
- **Online** — Online SGD (simple/fast), Online Adam (adaptive rate)

### 7. Practical Application Recommendations

#### Algorithm Selection
- Pick the algorithm that matches problem size, constraint type, and function properties
- For large problems prefer memory-efficient algorithms (L-BFGS, conjugate gradient)
- For non-convex problems try several starting points

#### Parameter Setting
- Set learning rate, tolerance, and iteration limits deliberately
- For online learning use incremental algorithms (Online SGD, Online Adam)
- Tune the convergence tolerance to the numerics of the problem

#### Constraint Handling
- Choose a constraint-handling method that fits the problem
- Prefer the Lagrange multiplier method for equality constraints
- Consider penalty methods for complicated constraints

#### Convergence Monitoring
- Monitor the run and confirm convergence to a sensible solution
- Watch numerical stability and conditioning
- A good starting point often matters more than algorithm choice

### 8. Performance Optimization Tips
- For large problems use memory-efficient algorithms
- For LP, interior-point is usually faster than simplex
- For quadratic problems, conjugate gradient is the best choice
- For general nonlinear optimization, L-BFGS is the first choice

These examples give a complete tour of the optimization API, from basic to advanced scenarios.

---

## See Also

- [Optimization-Algorithms](../Optimization-Algorithms.md) — API guide for the `Opts` facade, algorithm selection, and autodiff integration
- [Machine-Learning](../Machine-Learning.md) — `ML` facade training loops that consume these optimizers
- [Matrix-Operations](../Matrix-Operations.md) — `Linalg` vectors and matrices used as optimizer inputs
- [Math-Utilities-Examples](Math-Utilities-Examples.md) — numerical helpers used in the examples
