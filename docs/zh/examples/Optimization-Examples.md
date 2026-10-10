# 优化算法示例

[English](../../en/examples/Optimization-Examples.md) | **简体中文**

`com.yishape.lab.math.optimize` 的 `Opts` 门面可运行优化示例——批量优化器（L-BFGS、共轭梯度、DFP、最速下降）、在线优化器（SGD、Adam）、线性规划与整数规划、线搜索，以及 `AD.optimize()` 自动微分集成。API 指南见 [Optimization-Algorithms](../Optimization-Algorithms.md)。

## 目录

- [快速上手](#快速上手)
- [基础优化示例](#基础优化示例)
- [高级优化示例](#高级优化示例)
- [自动微分优化示例](#自动微分优化示例)
- [线搜索算法示例](#线搜索算法示例)
- [总结](#总结)
- [相关文档](#相关文档)

## 快速上手

用 `Opts.lbfgs()` 最小化一个二次函数——门面入口返回 L-BFGS 批量优化器。
梯度由手写给出；若想省掉梯度，见
[自动微分优化示例](#自动微分优化示例)。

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
        // f(x) = (x1-1)^2 + (x2-2)^2，最小值点 (1, 2)
        IObjectiveFunction objective = x -> Math.pow(x.get(0) - 1, 2)
                + Math.pow(x.get(1) - 2, 2);
        IGradientFunction gradient = x -> Linalg.vector(
                2 * (x.get(0) - 1), 2 * (x.get(1) - 2));

        IOptimizer optimizer = Opts.lbfgs();
        OptResult result = optimizer.optimize(
                Linalg.vector(-1.0, -1.0), objective, gradient);

        System.out.println("最优点: " + result.getOptimalPoint());
        System.out.println("最优值: " + result.getOptimalValue());
    }
}
```


---

## 基础优化示例

### L-BFGS 优化器基础使用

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
        System.out.println("=== L-BFGS基础优化示例 ===");

        // 1. 创建L-BFGS优化器（tolerance, maxIterations；m=10 为内存默认值）
        IOptimizer optimizer = Opts.lbfgs(1e-6, 1000);

        System.out.println("优化器配置完成");

        // 2. 定义目标函数：Rosenbrock函数
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (1-x1)² + 100(x2-x1²)²
                return Math.pow(1 - x1, 2) + 100 * Math.pow(x2 - x1 * x1, 2);
            }
        };

        // 3. 定义梯度函数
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

        // 4. 设置初始点
        IVector initX = Linalg.vector(new double[]{-1.0, -1.0});
        System.out.println("初始点: " + initX);
        System.out.println("初始函数值: " + objFun.computeObjective(initX));

        // 5. 执行优化
        System.out.println("\n开始优化...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        // 6. 输出结果
        System.out.println("优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("最优点: " + optimalPoint);
        System.out.println("理论最优点: [1.0, 1.0]");

        // 7. 验证结果
        double error = optimalPoint.sub(Linalg.vector(new double[]{1.0, 1.0})).norm2Value();
        System.out.println("与理论最优点的误差: " + error);
    }
}
```

### 在线 SGD 优化器使用

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.newton.RereOnlineSGD;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class OnlineSGDExample {
    public static void main(String[] args) {
        System.out.println("=== 在线SGD优化示例 ===");

        // 1. 创建在线SGD优化器
        RereOnlineSGD optimizer = (RereOnlineSGD) Opts.onlineSGD();
        optimizer.setLearningRate(0.1); // 原构造参数
        optimizer.setMomentum(0.9f); // 原构造参数
        optimizer.setWeightDecay(0.0001f); // 原构造参数

        // 2. 配置优化器参数
        optimizer.setVerbose(true);  // 详细输出
        optimizer.setLrDecayRate(0.1f);  // 学习率衰减率
        optimizer.setLrDecayStep(1000);  // 学习率衰减步长

        // 3. 定义目标函数：二次函数
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (x1-2)² + (x2-3)²
                return Math.pow(x1 - 2.0, 2) + Math.pow(x2 - 3.0, 2);
            }
        };

        // 4. 定义梯度函数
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

        // 5. 初始化优化器
        IVector initialParams = Linalg.vector(new float[]{0.0f, 0.0f});
        optimizer.initialize(initialParams);

        System.out.println("初始参数: " + initialParams);
        System.out.println("初始损失: " + objFun.computeObjective(initialParams));

        // 6. 在线学习循环
        System.out.println("\n开始在线学习...");

        int maxIterations = 100;
        double tolerance = 1e-6;

        for (int i = 0; i < maxIterations; i++) {
            // 计算梯度和损失
            IVector currentParams = optimizer.getCurrentParams();
            IVector gradient = grdFun.computeGradient(currentParams);
            double loss = objFun.computeObjective(currentParams);

            // 执行一步优化
            IVector updatedParams = optimizer.step(gradient, (float) loss);

            // 检查收敛
            if (loss < tolerance) {
                System.out.println("在线SGD在第" + (i + 1) + "步收敛");
                break;
            }

            // 每10步输出一次进度
            if ((i + 1) % 10 == 0) {
                System.out.printf("步骤 %d: 损失 = %.6f, 学习率 = %.6f\n",
                        i + 1, loss, optimizer.getCurrentLearningRate());
            }
        }

        // 7. 输出最终结果
        IVector finalParams = optimizer.getCurrentParams();
        double finalLoss = objFun.computeObjective(finalParams);

        System.out.println("\n在线学习完成!");
        System.out.println("最终参数: " + finalParams);
        System.out.println("最终损失: " + finalLoss);
        System.out.println("总步数: " + optimizer.getCurrentStep());
        System.out.println("理论最优解: [2.0, 3.0]");

        // 8. 验证结果
        double error = finalParams.sub(Linalg.vector(new float[]{2.0f, 3.0f})).norm2Value();
        System.out.println("与理论最优解的误差: " + error);
    }
}
```

### 在线 Adam 优化器使用

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.IOnlineOptimizer;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class OnlineAdamExample {
    public static void main(String[] args) {
        System.out.println("=== 在线Adam优化示例 ===");

        // 1. 创建在线Adam优化器（学习率、beta1、beta2）
        // Opts.onlineAdam 没有 epsilon/weightDecay 重载——epsilon 默认 1e-8，
        // weightDecay 保持 0。verbose / AMSGrad / 学习率衰减 setter 仅在具体类上，已省略。
        IOnlineOptimizer optimizer = Opts.onlineAdam(0.001, 0.9, 0.999);

        // 2. 定义目标函数：Rosenbrock函数
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                // f(x1, x2) = (1-x1)² + 100(x2-x1²)²
                return Math.pow(1 - x1, 2) + 100 * Math.pow(x2 - x1 * x1, 2);
            }
        };

        // 3. 定义梯度函数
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

        // 4. 初始化优化器
        IVector initialParams = Linalg.vector(new float[]{-1.0f, -1.0f});
        optimizer.initialize(initialParams);

        System.out.println("初始参数: " + initialParams);
        System.out.println("初始损失: " + objFun.computeObjective(initialParams));

        // 5. 在线学习循环
        System.out.println("\n开始在线学习...");

        int maxIterations = 200;
        double tolerance = 1e-6;

        for (int i = 0; i < maxIterations; i++) {
            // 计算梯度和损失
            IVector currentParams = optimizer.getCurrentParams();
            IVector gradient = grdFun.computeGradient(currentParams);
            double loss = objFun.computeObjective(currentParams);

            // 执行一步优化
            IVector updatedParams = optimizer.step(gradient, (float) loss);

            // 检查收敛
            if (loss < tolerance) {
                System.out.println("在线Adam在第" + (i + 1) + "步收敛");
                break;
            }

            // 每20步输出一次进度
            if ((i + 1) % 20 == 0) {
                System.out.printf("步骤 %d: 损失 = %.6f, 学习率 = %.6f\n",
                        i + 1, loss, optimizer.getCurrentLearningRate());
            }
        }

        // 6. 输出最终结果
        IVector finalParams = optimizer.getCurrentParams();
        double finalLoss = objFun.computeObjective(finalParams);

        System.out.println("\n在线学习完成!");
        System.out.println("最终参数: " + finalParams);
        System.out.println("最终损失: " + finalLoss);
        System.out.println("总步数: " + optimizer.getCurrentStep());
        System.out.println("理论最优解: [1.0, 1.0]");

        // 7. 验证结果
        double error = finalParams.sub(Linalg.vector(new float[]{1.0f, 1.0f})).norm2Value();
        System.out.println("与理论最优解的误差: " + error);
    }
}
```

### 多峰函数优化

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
        System.out.println("=== 多峰函数优化示例 ===");

        // 定义多峰函数：Himmelblau函数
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

        // Himmelblau函数的四个全局最小值点
        double[][] globalMinima = {
                {3.0, 2.0},  // 全局最小值点1
                {-2.805118, 3.131312},  // 全局最小值点2
                {-3.779310, -3.283186},  // 全局最小值点3
                {3.584428, -1.848126}  // 全局最小值点4
        };

        IOptimizer optimizer = Opts.lbfgs(1e-5, 500);  // 收敛容差、最大迭代次数

        // 从不同初始点开始优化
        double[][] initialPoints = {
                {0.0, 0.0},  // 原点
                {5.0, 5.0},  // 右上角
                {-5.0, -5.0},  // 左下角
                {5.0, -5.0},  // 右下角
                {-5.0, 5.0}  // 左上角
        };

        System.out.println("从不同初始点优化Himmelblau函数");
        System.out.println("理论全局最小值: 0.0\n");

        for (int i = 0; i < initialPoints.length; i++) {
            IVector initPoint = Linalg.vector(initialPoints[i]);
            System.out.println("初始点 " + (i + 1) + ": " + initPoint);

            OptResult result = optimizer.optimize(initPoint, himmelblauFun, himmelblauGrad);

            double optimalValue = result.getOptimalValue();
            IVector optimalPoint = result.getOptimalPoint();

            System.out.println("  最优点: " + optimalPoint);
            System.out.println("  最优值: " + optimalValue);

            // 找到最近的全局最小值点
            double minDistance = Double.MAX_VALUE;
            int nearestMinIndex = -1;

            for (int j = 0; j < globalMinima.length; j++) {
                double distance = optimalPoint.sub(Linalg.vector(globalMinima[j])).norm2Value();
                if (distance < minDistance) {
                    minDistance = distance;
                    nearestMinIndex = j;
                }
            }

            System.out.println("  收敛到全局最小值点 " + (nearestMinIndex + 1) +
                    " (距离: " + minDistance + ")");
            System.out.println();
        }
    }
}
```

---

## 高级优化示例

### 拉格朗日乘数法约束优化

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
        System.out.println("=== 拉格朗日乘数法约束优化示例 ===");

        // 定义等式约束：x1 + x2 = 1
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{1.0});

        // 创建拉格朗日乘数求解器
        LagrangeMultiplierSolver solver = new LagrangeMultiplierSolver(A_eq, b_eq);

        // 可选：设置参数
        solver.setPenaltyFactor(1000.0);  // 惩罚因子
        solver.setMaxPenaltyIterations(100);  // 最大惩罚迭代次数
        solver.setPenaltyIncreaseRate(10.0);  // 惩罚增长率

        // 定义目标函数：最小化 x1² + x2²
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return x1 * x1 + x2 * x2;
            }
        };

        // 定义梯度函数
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return Linalg.vector(new double[]{2 * x1, 2 * x2});
            }
        };

        // 初始点
        IVector initX = Linalg.vector(new double[]{0.5, 0.5});

        System.out.println("目标函数: minimize x1² + x2²");
        System.out.println("约束条件: x1 + x2 = 1");
        System.out.println("初始点: " + initX);
        System.out.println("初始函数值: " + objFun.computeObjective(initX));

        // 执行约束优化
        System.out.println("\n开始约束优化...");

        OptResult result = solver.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n约束优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("最优点: " + optimalPoint);
        System.out.println("理论最优解: [0.5, 0.5]");
        System.out.println("理论最优值: 0.5");

        // 验证约束满足情况
        double constraintValue = optimalPoint.get(0) + optimalPoint.get(1);
        System.out.println("约束验证 x1 + x2 = " + constraintValue + " (应该等于1)");

        // 验证结果
        double error = Math.abs(optimalValue - 0.5);
        System.out.println("与理论最优值的误差: " + error);
    }
}
```

### 线性规划示例


**重要提示**
- 本库的线性规划求解器求解的是**最小化问题**
- 如果要求解最大化问题，需要将目标函数系数取负数
- 求解器返回的最优值也需要取负数才是真正的最大值

#### 单纯形法示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.OptResult;

public class SimplexLinProgExample {
    public static void main(String[] args) {
        System.out.println("=== 单纯形法线性规划示例 ===");

        // 创建单纯形法求解器
        ILinProgSolver solver = Opts.simplexLinProgSolver();

        // 定义线性规划问题
        // minimize 2x1 + 3x2
        // subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0
        IVector c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{5.0});

        System.out.println("线性规划问题:");
        System.out.println("minimize 2x1 + 3x2");
        System.out.println("subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0");

        // 求解
        System.out.println("\n开始单纯形法求解...");

        OptResult result = solver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);

        double optimalValue = result.getOptimalValue();
        IVector solution = result.getOptimalPoint();

        System.out.println("\n单纯形法求解完成!");
        System.out.println("最优解: " + solution);
        System.out.println("最优值: " + optimalValue);
        System.out.println("理论最优解: [5.0, 0.0]");
        System.out.println("理论最优值: 10.0");

        // 验证约束满足情况
        double constraintValue = solution.get(0) + solution.get(1);
        System.out.println("约束验证 x1 + x2 = " + constraintValue + " (应该等于5)");
        System.out.println("非负约束验证: x1 = " + solution.get(0) + " ≥ 0, x2 = " + solution.get(1) + " ≥ 0");
    }
}
```

#### 内点法示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.linpg.InteriorPointLinProgSolver;
import com.yishape.lab.math.optimize.OptResult;

public class InteriorPointLinProgExample {
    public static void main(String[] args) {
        System.out.println("=== 内点法线性规划示例 ===");

        // 创建内点法求解器
        InteriorPointLinProgSolver solver = new InteriorPointLinProgSolver();

        // 定义线性规划问题
        // 将不等式约束转换为等式约束形式
        // minimize 2x1 + 3x2
        // subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0
        IVector c = Linalg.vector(new double[]{2.0, 3.0});
        IMatrix A_eq = Linalg.matrix(new double[][]{{1.0, 1.0}});
        IVector b_eq = Linalg.vector(new double[]{5.0});

        System.out.println("线性规划问题:");
        System.out.println("minimize 2x1 + 3x2");
        System.out.println("subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0");

        // 求解
        System.out.println("\n开始内点法求解...");

        OptResult result = solver.solveWithNonNegativeEqualConstraints(c, A_eq, b_eq);

        double optimalValue = result.getOptimalValue();
        IVector solution = result.getOptimalPoint();

        System.out.println("\n内点法求解完成!");
        System.out.println("最优解: " + solution);
        System.out.println("最优值: " + optimalValue);
        System.out.println("理论最优解: [5.0, 0.0]");
        System.out.println("理论最优值: 10.0");

        // 验证约束满足情况
        double constraint = solution.get(0) + solution.get(1);
        System.out.println("约束验证:");
        System.out.println("  x1 + x2 = " + constraint + " (应等于 5.0)");
        System.out.println("  x1 = " + solution.get(0) + " ≥ 0, x2 = " + solution.get(1) + " ≥ 0");
    }
}
```

### 整数规划示例

#### 纯整数规划示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class PureIntegerProgrammingExample {
    public static void main(String[] args) {
        // 问题描述
        // 最大化：3x1 + 2x2
        // 约束条件
        // x1 + x2 ≤ 4
        // 2x1 + x2 ≤ 6
        // x1, x2 ≥ 0 且为整数

        // 构造目标函数（最大化转换为最小化）
        // 求解器执行最小化，因此目标系数取负
        IVector c = Linalg.vector(new double[]{-3.0, -2.0});

        // 构造约束矩阵
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {1.0, 1.0},  // x1 + x2 ≤ 4
                {2.0, 1.0}  // 2x1 + x2 ≤ 6
        });

        // 构造约束右端向量
        IVector b_ub = Linalg.vector(new double[]{4.0, 6.0});

        // 创建整数规划求解器
        RereIntegerProg solver = Opts.integerProg(Opts.simplexLinProgSolver());

        // 设置所有变量为整数变量
        solver.setAllVariablesInteger();

        // 设置算法参数
        solver.setMaxDepth(20);
        solver.setGapTolerance(1e-6);
        solver.setTolerance(1e-9);

        // 求解
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);
        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // 还原为真正的最大值

        // 输出结果
        System.out.println("=== 纯整数规划示例 ===");
        System.out.println("最优解: " + solution);
        System.out.println("最优值: " + optimalValue);
        System.out.println("理论最优解: [2.0, 2.0]");
        System.out.println("理论最优值: 10.0");

        // 验证整数约束
        System.out.println("\n约束验证:");
        for (int i = 0; i < solution.length(); i++) {
            double value = solution.get(i);
            boolean isInteger = Math.abs(value - Math.round(value)) < 1e-9;
            System.out.println("  x" + (i + 1) + " = " + value + " (整数: " + isInteger + ")");
        }

        // 验证线性约束
        IVector Ax = A_ub.mmul(solution);
        System.out.println("\n线性约束验证:");
        for (int i = 0; i < Ax.length(); i++) {
            boolean satisfied = Ax.get(i) <= b_ub.get(i) + 1e-9;
            System.out.println("  约束 " + (i + 1) + ": " + Ax.get(i) + " ≤ " + b_ub.get(i) + " (" + satisfied + ")");
        }
    }
}
```

#### 混合整数规划示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class MixedIntegerProgrammingExample {
    public static void main(String[] args) {
        // 问题描述
        // 最大化：4x1 + 3x2 + 2x3
        // 约束条件
        // 2x1 + x2 + x3 ≤ 8
        // x1 + 2x2 + x3 ≤ 7
        // x1, x2 ≥ 0 且为整数
        // x3 ≥ 0（连续变量）

        // 构造目标函数（最大化转换为最小化）
        // 求解器执行最小化，因此目标系数取负
        IVector c = Linalg.vector(new double[]{-4.0, -3.0, -2.0});

        // 构造约束矩阵
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {2.0, 1.0, 1.0},  // 2x1 + x2 + x3 ≤ 8
                {1.0, 2.0, 1.0}  // x1 + 2x2 + x3 ≤ 7
        });

        // 构造约束右端向量
        IVector b_ub = Linalg.vector(new double[]{8.0, 7.0});

        // 创建整数规划求解器（使用单纯形法作为基础求解器）
        RereIntegerProg solver = Opts.integerProg(Opts.simplexLinProgSolver());

        // 只设置前两个变量为整数变量，第三个变量为连续变量
        solver.addIntegerVariables(0, 1);

        // 设置算法参数
        solver.setMaxDepth(25);
        solver.setGapTolerance(1e-8);
        solver.setTolerance(1e-10);

        // 求解
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);
        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // 还原为真正的最大值

        // 输出结果
        System.out.println("=== 混合整数规划示例 ===");
        System.out.println("最优解: " + solution);
        System.out.println("最优值: " + optimalValue);
        System.out.println("理论最优解: [3.0, 2.0, 0.0]");
        System.out.println("理论最优值: 18.0");

        // 验证变量类型
        System.out.println("\n变量类型验证:");
        System.out.println("  x1 = " + solution.get(0) + "（整数变量）");
        System.out.println("  x2 = " + solution.get(1) + "（整数变量）");
        System.out.println("  x3 = " + solution.get(2) + "（连续变量）");

        // 验证整数约束
        System.out.println("\n整数约束验证:");
        for (int i = 0; i < 2; i++) {  // 只检查前两个变量
            double value = solution.get(i);
            boolean isInteger = Math.abs(value - Math.round(value)) < 1e-9;
            System.out.println("  x" + (i + 1) + " 是整数: " + isInteger);
        }

        // 验证线性约束
        IVector Ax = A_ub.mmul(solution);
        System.out.println("\n线性约束验证:");
        for (int i = 0; i < Ax.length(); i++) {
            boolean satisfied = Ax.get(i) <= b_ub.get(i) + 1e-9;
            System.out.println("  约束 " + (i + 1) + ": " + Ax.get(i) + " ≤ " + b_ub.get(i) + " (" + satisfied + ")");
        }
    }
}
```

#### 复杂整数规划示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.IIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class ComplexIntegerProgrammingExample {
    public static void main(String[] args) {
        System.out.println("=== 0-1整数规划示例 ===");

        // 简化的背包问题示例
        // 物品价值: [3, 4, 5]
        // 物品重量: [2, 3, 4]
        // 背包容量: 5
        // 目标：最大化价值

        // 构造目标函数（最大化价值转换为最小化问题）
        // 由于求解器是最小化问题，需要将价值系数取负数
        IVector c = Linalg.vector(new double[]{-3.0, -4.0, -5.0});

        // 构造约束矩阵（重量约束）
        IMatrix A_ub = Linalg.matrix(new double[][]{
                {2.0, 3.0, 4.0}  // 重量约束
        });

        // 构造约束右端向量（背包容量）
        IVector b_ub = Linalg.vector(new double[]{5.0});

        // 创建整数规划求解器
        IIntegerProg solver = Opts.intLinProgSolver();

        // 设置所有变量为整数变量（0-1变量）
        solver.setAllVariablesBinary();

        // 分支定界调参（maxDepth / gapTolerance / tolerance）未在 IIntegerProg 上暴露，使用默认值。

        System.out.println("正在求解整数规划问题...");
        System.out.println("目标函数: maximize 3*x1 + 4*x2 + 5*x3");
        System.out.println("约束条件: 2*x1 + 3*x2 + 4*x3 <= 5");
        System.out.println("变量约束: x1, x2, x3 为 0-1 变量");

        // 求解
        OptResult result = solver.solve(c, A_ub, b_ub, null, null);

        if (result == null) {
            System.out.println("未找到可行解");
            return;
        }

        IVector solution = result.getOptimalPoint();
        double optimalValue = -result.getOptimalValue();  // 转换回正值

        // 输出结果
        System.out.println("最优解: " + solution);
        System.out.println("最优值: " + optimalValue);

        // 分析解的含义
        System.out.println("\n解的分析:");
        String[] items = {"物品1", "物品2", "物品3"};
        double[] values = {3.0, 4.0, 5.0};
        double[] weights = {2.0, 3.0, 4.0};

        double totalWeight = 0;
        double totalValue = 0;

        for (int i = 0; i < solution.length(); i++) {
            int selected = (int) Math.round(solution.get(i));
            if (selected == 1) {
                System.out.println("  选择 " + items[i] + " (价值: " + values[i] + ", 重量: " + weights[i] + ")");
                totalWeight += weights[i];
                totalValue += values[i];
            }
        }

        System.out.println("\n总重量: " + totalWeight + " <= 5");
        System.out.println("总价值: " + totalValue);

        // 验证约束
        IVector Ax = A_ub.mmul(solution);
        boolean feasible = Ax.get(0) <= b_ub.get(0) + 1e-9;
        System.out.println("约束满足: " + feasible);

        // 验证0-1约束
        System.out.println("\n0-1约束验证:");
        boolean allBinary = true;
        for (int i = 0; i < solution.length(); i++) {
            double value = solution.get(i);
            boolean isBinary = Math.abs(value) < 1e-9 || Math.abs(value - 1.0) < 1e-9;
            allBinary &= isBinary;
            System.out.println("  x" + (i + 1) + " = " + value + " (0-1变量: " + isBinary + ")");
        }
        System.out.println("所有变量都是0-1变量: " + allBinary);
    }
}
```

#### 求解器性能比较示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.linpg.RereIntegerProg;
import com.yishape.lab.math.optimize.OptResult;

public class SolverPerformanceComparisonExample {
    public static void main(String[] args) {
        // 定义测试问题
        IVector c = Linalg.vector(new double[]{5.0, 3.0, 4.0, 2.0});
        IMatrix A = Linalg.matrix(new double[][]{
                {2.0, 1.0, 1.0, 3.0},
                {1.0, 3.0, 2.0, 1.0},
                {3.0, 1.0, 2.0, 2.0}
        });
        IVector b = Linalg.vector(new double[]{12.0, 11.0, 15.0});
        int[] integerVars = {0, 1, 2, 3};

        System.out.println("=== 求解器性能比较示例 ===");

        // 测试单纯形法作为基础求解器
        testSolver("单纯形法",
                Opts.integerProg(Opts.simplexLinProgSolver()),
                c, A, b, integerVars);

        System.out.println();

        // 测试内点法作为基础求解器
        testSolver("内点法",
                Opts.integerProg(Opts.interPointLinProgSolver()),
                c, A, b, integerVars);
    }

    private static void testSolver(String solverName, RereIntegerProg solver,
                                   IVector c, IMatrix A, IVector b, int[] integerVars) {
        System.out.println("--- " + solverName + " ---");

        // 设置整数变量
        solver.addIntegerVariables(integerVars);

        // 设置算法参数
        solver.setMaxDepth(25);
        solver.setGapTolerance(1e-6);
        solver.setTolerance(1e-9);

        // 记录开始时间
        long startTime = System.nanoTime();

        try {
            // 求解
            OptResult result = solver.solve(c, A, b);
            IVector solution = result.getOptimalPoint();
            double optimalValue = result.getOptimalValue();

            // 记录结束时间
            long endTime = System.nanoTime();
            double elapsedTime = (endTime - startTime) / 1_000_000.0;  // 转换为毫秒

            // 输出结果
            System.out.println("求解时间: " + String.format("%.2f", elapsedTime) + " ms");
            System.out.println("最优解: " + solution);
            System.out.println("最优值: " + optimalValue);

            // 验证解的质量
            boolean isInteger = true;
            for (int i : integerVars) {
                double value = solution.get(i);
                if (Math.abs(value - Math.round(value)) > 1e-9) {
                    isInteger = false;
                    break;
                }
            }
            System.out.println("整数约束满足: " + isInteger);

        } catch (Exception e) {
            long endTime = System.nanoTime();
            double elapsedTime = (endTime - startTime) / 1_000_000.0;
            System.out.println("求解失败: " + e.getMessage());
            System.out.println("失败时间: " + String.format("%.2f", elapsedTime) + " ms");
        }
    }
}
```

### 共轭梯度法示例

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
        System.out.println("=== 共轭梯度法优化示例 ===");

        // 创建共轭梯度优化器（默认参数；Opts.conjugateGradient 无参数重载）
        IOptimizer optimizer = Opts.conjugateGradient();

        // 定义正定矩阵A
        IMatrix A = Linalg.matrix(new double[][]{
                {4.0, 1.0},
                {1.0, 3.0}
        });

        // 定义向量b
        IVector b = Linalg.vector(new double[]{1.0, 2.0});

        // 定义二次目标函数：f(x) = 0.5 * x^T * A * x - b^T * x
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                IVector Ax = A.mmul(x);
                return 0.5 * x.innerProductValue(Ax) - b.innerProductValue(x);
            }
        };

        // 定义梯度函数：∇f(x) = A * x - b
        IGradientFunction grdFun = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                return A.mmul(x).sub(b);
            }
        };

        // 初始点
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("二次目标函数: f(x) = 0.5 * x^T * A * x - b^T * x");
        System.out.println("矩阵A: " + A);
        System.out.println("向量b: " + b);
        System.out.println("初始点: " + initX);
        System.out.println("初始函数值: " + objFun.computeObjective(initX));

        // 执行优化
        System.out.println("\n开始共轭梯度法优化...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n共轭梯度法优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("最优点: " + optimalPoint);

        // 理论最优解：x* = A^(-1) * b
        IVector theoreticalSolution = A.inv().mmul(b);
        double theoreticalValue = objFun.computeObjective(theoreticalSolution);

        System.out.println("理论最优解: " + theoreticalSolution);
        System.out.println("理论最优值: " + theoreticalValue);

        // 验证结果
        double error = optimalPoint.sub(theoreticalSolution).norm2Value();
        System.out.println("与理论最优解的误差: " + error);
    }
}
```

### DFP 算法示例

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
        System.out.println("=== DFP算法优化示例 ===");

        // 创建DFP优化器（默认参数；Opts.dfp 无参数重载）
        IOptimizer optimizer = Opts.dfp();

        // 定义Rosenbrock函数
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return (1 - x1) * (1 - x1) + 100 * (x2 - x1 * x1) * (x2 - x1 * x1);
            }
        };

        // 定义梯度函数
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

        // 初始点
        IVector initX = Linalg.vector(new double[]{-1.0, -1.0});

        System.out.println("Rosenbrock函数: f(x1, x2) = (1-x1)² + 100(x2-x1²)²");
        System.out.println("初始点: " + initX);
        System.out.println("初始函数值: " + objFun.computeObjective(initX));

        // 执行优化
        System.out.println("\n开始DFP算法优化...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\nDFP算法优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("最优点: " + optimalPoint);
        System.out.println("理论最优解: [1.0, 1.0]");
        System.out.println("理论最优值: 0.0");

        // 验证结果
        double error = optimalPoint.sub(Linalg.vector(new double[]{1.0, 1.0})).norm2Value();
        System.out.println("与理论最优解的误差: " + error);
    }
}
```

### 最速下降法示例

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
        System.out.println("=== 最速下降法优化示例 ===");

        // 创建最速下降优化器（默认参数；Opts.steepestDescent 无参数重载）
        IOptimizer optimizer = Opts.steepestDescent();

        // 定义二次函数
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);
                return (x1 - 2) * (x1 - 2) + (x2 - 3) * (x2 - 3);
            }
        };

        // 定义梯度函数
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

        // 初始点
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("二次函数: f(x1, x2) = (x1-2)² + (x2-3)²");
        System.out.println("初始点: " + initX);
        System.out.println("初始函数值: " + objFun.computeObjective(initX));

        // 执行优化
        System.out.println("\n开始最速下降法优化...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n最速下降法优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("最优点: " + optimalPoint);
        System.out.println("理论最优解: [2.0, 3.0]");
        System.out.println("理论最优值: 0.0");

        // 验证结果
        double error = optimalPoint.sub(Linalg.vector(new double[]{2.0, 3.0})).norm2Value();
        System.out.println("与理论最优解的误差: " + error);
    }
}
```

### 混合优化示例

#### 多目标优化示例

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
        System.out.println("=== 多目标优化示例 ===");

        // 创建L-BFGS优化器（可选：Opts.lbfgs(tolerance, maxSteps) 可传非默认参数；
        // 默认 m=10、tolerance=1e-6、maxIterations=1000）
        IOptimizer optimizer = Opts.lbfgs();

        // 权重系数
        double w1 = 0.6;  // 第一个目标的权重
        double w2 = 0.4;  // 第二个目标的权重

        // 定义多目标优化问题：最小化 w1*(x1-1)² + w2*(x2-2)²
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double obj1 = (x1 - 1) * (x1 - 1);  // 第一个目标
                double obj2 = (x2 - 2) * (x2 - 2);  // 第二个目标

                return w1 * obj1 + w2 * obj2;  // 加权组合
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

        // 初始点
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("多目标优化问题:");
        System.out.println("目标1: (x1-1)², 权重: " + w1);
        System.out.println("目标2: (x2-2)², 权重: " + w2);
        System.out.println("初始点: " + initX);

        // 执行优化
        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n多目标优化完成!");
        System.out.println("最优点: " + optimalPoint);
        System.out.println("加权目标函数值: " + optimalValue);
        System.out.println("理论最优解: [1.0, 2.0]");
    }
}
```

#### 鲁棒优化示例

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
        System.out.println("=== 鲁棒优化示例 ===");

        // 创建L-BFGS优化器（可选：Opts.lbfgs(tolerance, maxSteps) 可传非默认参数；
        // 默认 m=10、tolerance=1e-6、maxIterations=1000）
        IOptimizer optimizer = Opts.lbfgs();

        // 不确定性参数
        double noiseLevel = 0.1;
        int numScenarios = 100;

        // 定义鲁棒优化问题：最小化期望目标函数值
        IObjectiveFunction objFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                double expectedValue = 0.0;

                // 蒙特卡洛采样计算期望值
                for (int i = 0; i < numScenarios; i++) {
                    // 添加噪声
                    double noise1 = random.nextGaussian() * noiseLevel;
                    double noise2 = random.nextGaussian() * noiseLevel;

                    double x1_noisy = x1 + noise1;
                    double x2_noisy = x2 + noise2;

                    // 计算带噪声的目标函数值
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

                // 数值梯度计算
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

        // 初始点
        IVector initX = Linalg.vector(new double[]{0.0, 0.0});

        System.out.println("鲁棒优化问题:");
        System.out.println("目标函数: E[(x1+ε1-1)² + (x2+ε2-1)²]");
        System.out.println("噪声水平: " + noiseLevel);
        System.out.println("场景数量: " + numScenarios);
        System.out.println("初始点: " + initX);

        // 执行优化
        System.out.println("\n开始鲁棒优化...");

        OptResult result = optimizer.optimize(initX, objFun, grdFun);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n鲁棒优化完成!");
        System.out.println("最优点: " + optimalPoint);
        System.out.println("期望目标函数值: " + optimalValue);
        System.out.println("理论最优解: [1.0, 1.0]");
    }
}
```

### 约束优化问题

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
        System.out.println("=== 约束优化问题示例 ===");

        // 定义带约束的目标函数
        // 最小化 f(x,y) = x² + y²
        // 约束条件: x + y >= 1, x >= 0, y >= 0
        IObjectiveFunction constrainedFun = new IObjectiveFunction() {
            @Override
            public double computeObjective(IVector x) {
                double x1 = x.get(0);
                double x2 = x.get(1);

                // 基础目标函数
                double objective = x1 * x1 + x2 * x2;

                // 惩罚函数方法处理约束
                double penalty = 0;

                // 约束1: x + y >= 1
                if (x1 + x2 < 1) {
                    penalty += 1000 * (1 - x1 - x2) * (1 - x1 - x2);
                }

                // 约束2: x >= 0
                if (x1 < 0) {
                    penalty += 1000 * x1 * x1;
                }

                // 约束3: y >= 0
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

                // 基础梯度
                grad[0] = 2 * x1;
                grad[1] = 2 * x2;

                // 约束梯度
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

        // 创建L-BFGS优化器（可选：Opts.lbfgs(tolerance, maxSteps) 可传非默认参数；
        // 默认 m=10、tolerance=1e-6、maxIterations=1000）
        IOptimizer optimizer = Opts.lbfgs();

        // 从可行域内的点开始优化
        IVector initPoint = Linalg.vector(new double[]{0.5, 0.5});
        System.out.println("初始点: " + initPoint);
        System.out.println("初始函数值: " + constrainedFun.computeObjective(initPoint));

        OptResult result = optimizer.optimize(initPoint, constrainedFun, constrainedGrad);

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("\n优化结果:");
        System.out.println("最优点: " + optimalPoint);
        System.out.println("最优值: " + optimalValue);

        // 验证约束满足情况
        System.out.println("\n约束验证:");
        System.out.println("x + y >= 1: " + (optimalPoint.get(0) + optimalPoint.get(1)) + " >= 1");
        System.out.println("x >= 0: " + optimalPoint.get(0) + " >= 0");
        System.out.println("y >= 0: " + optimalPoint.get(1) + " >= 0");

        // 理论最优解: (0.5, 0.5)
        double theoreticalOptimal = 0.5 * 0.5 + 0.5 * 0.5;
        System.out.println("理论最优值: " + theoreticalOptimal);
        System.out.println("误差: " + Math.abs(optimalValue - theoreticalOptimal));
    }
}
```

### 大规模优化问题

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
        System.out.println("=== 大规模优化问题示例 ===");

        // 定义大规模二次函数
        // f(x) = 0.5 * x^T * A * x + b^T * x
        int dimension = 1000;

        // 创建随机正定矩阵A
        double[][] A = new double[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = 0; j < dimension; j++) {
                if (i == j) {
                    A[i][j] = 1.0 + Math.random() * 9.0;  // 对角线元素
                } else {
                    A[i][j] = Math.random() * 0.1 - 0.05;  // 非对角线元素
                }
            }
        }

        // 创建随机向量b
        double[] b = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            b[i] = Math.random() * 2.0 - 1.0;
        }

        IMatrix AMatrix = Linalg.matrix(A);
        IVector bVector = Linalg.vector(b);

        // 定义目标函数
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

        // 定义梯度函数
        IGradientFunction largeScaleGrad = new IGradientFunction() {
            @Override
            public IVector computeGradient(IVector x) {
                // ∇f(x) = A * x + b
                return AMatrix.mmul(x).add(bVector);
            }
        };

        // 创建L-BFGS优化器（可选：Opts.lbfgs(tolerance, maxSteps) 可传非默认参数；
        // 该重载的 m 固定为 10）
        IOptimizer optimizer = Opts.lbfgs();

        // 随机初始点
        double[] initArray = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            initArray[i] = Math.random() * 2.0 - 1.0;
        }
        IVector initPoint = Linalg.vector(initArray);

        System.out.println("问题维度: " + dimension);
        System.out.println("初始函数值: " + largeScaleFun.computeObjective(initPoint));
        System.out.println("开始大规模优化...");

        long startTime = System.currentTimeMillis();
        OptResult result = optimizer.optimize(initPoint, largeScaleFun, largeScaleGrad);
        long endTime = System.currentTimeMillis();

        double optimalValue = result.getOptimalValue();
        IVector optimalPoint = result.getOptimalPoint();

        System.out.println("优化完成!");
        System.out.println("最优值: " + optimalValue);
        System.out.println("优化时间: " + (endTime - startTime) + " ms");

        // 验证最优性条件
        IVector gradient = largeScaleGrad.computeGradient(optimalPoint);
        double gradientNorm = gradient.norm2Value();
        System.out.println("梯度范数: " + gradientNorm);
        System.out.println("是否满足一阶最优性条件: " + (gradientNorm < 1e-6));
    }
}
```

---

## 自动微分优化示例

### 使用自动微分替代手写梯度

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.autodiff.AD;

public class AutodiffOptimizationExample {
    public static void main(String[] args) {
        System.out.println("=== 自动微分优化示例 ===");

        // 定义目标：minimize f(w) = Σ(w_i - target_i)²
        // 无需手写梯度！AD.optimize 自动推导
        double[] targetData = {1.0, 1.0};
        var initX = Linalg.vector(new double[]{-1.0, -1.0});
        var result = AD.optimize(initX,
            w -> w.sub(AD.vector(targetData)).square().sum(),
            Opts.lbfgs()
        );

        System.out.println("最优值: " + result.getOptimalValue());
        System.out.println("最优点: " + result.getOptimalPoint());
    }
}
```

### 在线学习 + 自动微分

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import java.util.List;

public class OnlineAutodiffExample {
    public static void main(String[] args) {
        System.out.println("=== 在线学习 + 自动微分 ===");

        // 使用 AD 包装在线 Adam 优化器
        // 无需手写梯度，loss 定义即梯度推导
        var optimizer = Opts.onlineAdam(0.001, 0.9, 0.999);

        // 每个样本是目标向量；损失 = ||w - target||²
        List<double[]> data = List.of(
            new double[]{1, 2, 3, 4, 5},
            new double[]{2, 3, 4, 5, 6}
        );

        var learned = AD.onlineLearn(
            Linalg.zeros(5),
            data,
            (w, target) -> w.sub(AD.vector(target)).square().sum(),
            optimizer,
            2  // 训练轮数
        );

        System.out.println("学到的参数: " + learned);
    }
}
```

---

## 线搜索算法示例

### Armijo 线搜索

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;
import com.yishape.lab.math.optimize.RereLineSearch;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.IGradientFunction;

public class LineSearchExample {
    public static void main(String[] args) {
        System.out.println("=== 线搜索算法示例 ===");

        // 创建线搜索器
        RereLineSearch lineSearcher = Opts.lineSearch(1e-4, 0.9, 1.0);  // c1、c2、初始步长

        // 定义搜索方向
        IVector searchDirection = Linalg.vector(new double[]{-1.0, -1.0});

        // 定义目标函数和梯度函数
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

        // 当前点
        IVector currentPoint = Linalg.vector(new double[]{2.0, 2.0});
        IVector currentGradient = grdFun.computeGradient(currentPoint);

        System.out.println("当前点: " + currentPoint);
        System.out.println("当前梯度: " + currentGradient);
        System.out.println("搜索方向: " + searchDirection);

        // 执行线搜索
        double stepSize = lineSearcher.search(currentPoint, searchDirection,
                objFun, grdFun, currentGradient);

        System.out.println("步长: " + stepSize);

        // 计算新点
        IVector newPoint = currentPoint.add(searchDirection.multiplyByScalar(stepSize));
        System.out.println("新点: " + newPoint);
        System.out.println("函数值变化: " + (objFun.computeObjective(newPoint) - objFun.computeObjective(currentPoint)));
    }
}
```

---

## 总结

本文档带您通览 `yishape-math` 优化算法包：

### 1. 基础优化算法
- **L-BFGS**：适用于大规模无约束优化问题，具有超线性收敛速度
- **Online SGD**：适用于在线学习和大数据场景，支持动量和权重衰减
- **Online Adam**：结合动量和自适应学习率的在线优化算法

### 2. 约束优化算法
- **拉格朗日乘数法**：处理等式约束优化问题的经典方法
- **惩罚函数方法**：将约束优化转换为无约束优化问题

### 3. 线性规划算法
- **单纯形法**：求解线性规划问题的经典算法
- **内点法**：现代线性规划求解器的核心算法

### 4. 牛顿类方法
- **共轭梯度法**：适用于大规模二次优化问题
- **DFP算法**：拟牛顿方法，适用于中等规模非线性优化
- **最速下降法**：简单的一阶优化方法

### 5. 高级优化技术
- **多目标优化**：处理多个目标函数的优化问题
- **鲁棒优化**：考虑不确定性的优化方法
- **大规模优化**：处理高维优化问题
- **线搜索**：精确控制步长选择
- **自动微分优化**：使用 `AD.optimize()` 替代手写梯度；在线学习 + 自动微分

### 6. 算法选择指南
- **无约束优化**：L-BFGS（中大规模）、共轭梯度法（大规模二次问题）、DFP（中等规模）
- **约束优化**：拉格朗日乘数法（等式约束）、惩罚函数法（一般约束）
- **线性规划**：单纯形法（小中规模）、内点法（大规模）
- **在线优化**：Online SGD（简单快速）、Online Adam（自适应学习率）

### 7. 实际应用建议

#### 算法选择
- 根据问题特性（规模、约束类型、函数性质）选择最适合的优化算法
- 对于大规模问题，优先考虑内存效率高的算法（如L-BFGS、共轭梯度法）
- 对于非凸问题，尝试多个不同的初始点

#### 参数设置
- 合理设置学习率、容差、最大迭代次数等参数
- 对于在线学习场景，使用增量式算法（Online SGD、Online Adam）
- 根据问题的数值特性调整收敛容差

#### 约束处理
- 对于约束优化问题，选择合适的约束处理方法
- 等式约束优先使用拉格朗日乘数法
- 复杂约束可以考虑惩罚函数方法

#### 收敛监控
- 监控优化过程，确保算法收敛到合理解
- 注意数值稳定性和条件数问题
- 合适的初始点往往比算法选择更重要

### 8. 性能优化提示
- 对于大规模问题，使用内存高效的算法
- 对于线性规划问题，内点法通常比单纯形法更快
- 对于二次优化问题，共轭梯度法是最佳选择
- 对于一般非线性优化，L-BFGS是首选算法

这些示例完整展示了优化 API，覆盖从基础到高级的各种场景。

---

## 相关文档

- [Optimization-Algorithms](../Optimization-Algorithms.md) —— `Opts` 门面 API 指南、算法选择与自动微分集成
- [Machine-Learning](../Machine-Learning.md) —— `ML` 门面中调用这些优化器的训练循环
- [Matrix-Operations](../Matrix-Operations.md) —— 作为优化器输入的 `Linalg` 向量与矩阵
- [Math-Utilities-Examples](Math-Utilities-Examples.md) —— 示例中用到的数值工具
