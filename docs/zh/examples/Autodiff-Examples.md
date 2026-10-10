# 自动微分示例

[English](../../en/examples/Autodiff-Examples.md) | **简体中文**

覆盖 `AD` 全部主要能力的完整可运行示例：反向/前向模式、混合模式（HVP/Hessian）、VJP/vmap、ML 训练、算子融合、Neural ODE、混合精度、稀疏/复数/张量自动微分。

## 目录

- [快速上手](#快速上手)
- [基础示例](#基础示例)
- [高级激活函数](#高级激活函数)
- [ML 训练：一行代码](#ml-训练一行代码)
- [前向模式 AD](#前向模式-ad)
- [混合模式 AD：HVP 与 Hessian](#混合模式-adhvp-与-hessian)
- [自定义操作](#自定义操作)
- [VJP 与 vmap](#vjp-与-vmap)
- [算子融合](#算子融合)
- [Neural ODE 示例](#neural-ode-示例)
- [高阶微分](#高阶微分)
- [矩阵 AD 进阶](#矩阵-ad-进阶)
- [稀疏自动微分示例](#稀疏自动微分示例)
- [复数自动微分示例](#复数自动微分示例)
- [混合精度示例](#混合精度示例)
- [张量自动微分示例](#张量自动微分示例)
- [图工具示例](#图工具示例)
- [检查点](#检查点)
- [在线学习 + Autodiff](#在线学习--autodiff)
- [总结](#总结)
- [相关文档](#相关文档)

## 快速上手

最小完整示例 — 创建变量、定义损失、反向传播：

```java
import com.yishape.lab.math.autodiff.AD;

public class BasicAutodiffExample {
    public static void main(String[] args) {
        // 创建可微变量
        var x = AD.vector(new double[]{3.0, 4.0});

        // 定义计算：f(x) = x₀² + x₁²
        var loss = x.pow(2).sum();

        // 反向传播梯度
        loss.backward();

        // ∂f/∂x = 2x ≈ [6.0, 8.0]
        var grad = x.getGradient();
        System.out.println("梯度: " + grad);
    }
}
```

## 基础示例

### 反向模式梯度计算

```java
import com.yishape.lab.math.autodiff.AD;

public class BasicAutodiffExample {
    public static void main(String[] args) {
        // 创建可微变量
        var x = AD.vector(new double[]{3.0, 4.0});

        // 定义计算：f(x) = x₀² + x₁²
        var loss = x.pow(2).sum();

        // 反向传播梯度
        loss.backward();

        // ∂f/∂x = 2x ≈ [6.0, 8.0]
        var grad = x.getGradient();
        System.out.println("梯度: " + grad);
    }
}
```

### 简单梯度下降

```java
import com.yishape.lab.math.autodiff.AD;

public class GradientDescentAD {
    public static void main(String[] args) {
        // 最小化 f(x) = x² - 2，理论最优 x=0, f=-2
        var x = AD.vector(new double[]{3.0});
        for (int i = 0; i < 50; i++) {
            x.zeroGradient();
            var loss = x.pow(2).sub(2);       // f(x) = x² - 2
            loss.backward();                   // ∂f/∂x = 2x → [6.0] → [0.0]
            double step = 0.1 * x.getGradient().get(0);
            x = AD.vector(x.getValue().get(0) - step);
        }
        System.out.println("最优 x: " + x.getValue().get(0));    // 约等于 0
    }
}
```

### reuseNode 原地更新

```java
import com.yishape.lab.math.autodiff.AD;

public class ReuseNodeExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{3.0, 4.0});

        for (int i = 0; i < 100; i++) {
            x.zeroGradient();
            var loss = x.pow(2).sum();
            loss.backward();

            double[] grad = x.getGradient().toDoubleArray();
            float[] newData = new float[x.getValue().size()];
            for (int j = 0; j < newData.length; j++) {
                newData[j] = (float) (x.getValue().get(j) - 0.01 * grad[j]);
            }

            // 原地更新叶子数据，避免重建计算图节点
            x = AD.reuseNode(x, newData);
        }
        System.out.println("收敛值: " + x.getValue());
    }
}
```

## 高级激活函数

```java
import com.yishape.lab.math.autodiff.AD;

public class AdvancedActivationsAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{-2.0, -0.5, 0.0, 0.5, 2.0});

        // GELU: x * Φ(x)（高斯误差线性单元）
        var geluOut = x.gelu();
        geluOut.sum().backward();
        System.out.println("GELU 梯度: " + x.getGradient());

        x.zeroGradient();
        // SiLU / Swish: x * σ(x)
        var siluOut = x.silu();
        siluOut.sum().backward();
        System.out.println("SiLU 梯度: " + x.getGradient());

        x.zeroGradient();
        // Mish: x * tanh(softplus(x))
        var mishOut = x.mish();
        mishOut.sum().backward();
        System.out.println("Mish 梯度: " + x.getGradient());

        x.zeroGradient();
        // 带泄漏线性整流：max(αx, x)
        var lreluOut = x.leakyRelu(0.01f);
        lreluOut.sum().backward();
        System.out.println("LeakyReLU 梯度: " + x.getGradient());

        x.zeroGradient();
        // ELU: x>0 时为 x，否则 α(exp(x)-1)
        var eluOut = x.elu(1.0f);
        eluOut.sum().backward();
        System.out.println("ELU 梯度: " + x.getGradient());

        x.zeroGradient();
        // Softplus: log(1+exp(βx))/β
        var spOut = x.softplus(1.0f);
        spOut.sum().backward();
        System.out.println("Softplus 梯度: " + x.getGradient());

        x.zeroGradient();
        // SELU: 缩放 ELU
        var seluOut = x.selu();
        seluOut.sum().backward();
        System.out.println("SELU 梯度: " + x.getGradient());

        x.zeroGradient();
        // 截断
        var clampOut = x.clamp(-0.5f, 0.5f);
        clampOut.sum().backward();
        System.out.println("Clamp 梯度: " + x.getGradient());
    }
}
```

### 融合层归一化

```java
import com.yishape.lab.math.autodiff.AD;

public class LayerNormAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        var gamma = AD.vector(new double[]{1.0, 1.0, 1.0, 1.0});
        var beta  = AD.vector(new double[]{0.0, 0.0, 0.0, 0.0});

        // 融合 LayerNorm: (x - mean) / sqrt(var + eps) * gamma + beta
        var normed = x.layerNorm(gamma, beta, 1e-5f);
        var loss = normed.square().sum();
        loss.backward();

        System.out.println("x 梯度: " + x.getGradient());
        System.out.println("gamma 梯度: " + gamma.getGradient());
        System.out.println("beta 梯度: " + beta.getGradient());
    }
}
```

## ML 训练：一行代码

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;

public class MLAutodiffExample {
    public static void main(String[] args) {
        // 生成数据
        var X = Linalg.randn(100, 5);
        var y = Linalg.randn(100);
        // 加 bias 列
        var Xc = X.addColumn(Linalg.ones(100));

        // 包装为 autodiff 类型
        var Xm = AD.matrix(Xc.toDoubleArray());
        var yConst = AD.constant(IFloatVector.of(y.toDoubleArray()));

        var w0 = Linalg.zeros(6);
        // 只需定义 loss，无需手写梯度！
        var result = AD.optimize(w0,
            w -> Xm.matmul(w).sub(yConst).square().mean(),  // 均方误差
            Opts.lbfgs()
        );

        System.out.println("最优参数: " + result.getOptimalPoint());
        System.out.println("最优损失: " + result.getOptimalValue());
    }
}
```

### 带正则的逻辑回归

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;

public class LogisticRegressionAD {
    public static IDiffVector sigmoid(IDiffVector z) {
        return z.mul(-1).exp().add(1).rdiv(1);  // 1 / (1 + exp(-z))
    }

    public static void main(String[] args) {
        var X = Linalg.randn(200, 10);
        double[] yRaw = new double[200];
        for (int i = 0; i < 200; i++) yRaw[i] = Math.random() < 0.5 ? 0.0 : 1.0;
        var y = Linalg.vector(yRaw);

        var Xc = X.addColumn(Linalg.ones(200));
        var Xm = AD.matrix(Xc.toDoubleArray());
        var yConst = AD.constant(IFloatVector.of(y.toDoubleArray()));

        var w0 = Linalg.zeros(11);
        float lambda = 0.01f;

        var result = AD.optimize(w0, w -> {
            var logits = Xm.matmul(w);
            var probs = sigmoid(logits);
            // 二元交叉熵: -mean(y*log(p) + (1-y)*log(1-p))
            var bce = yConst.mul(probs.log())
                .add(yConst.rsub(1).mul(probs.rsub(1).log()))
                .mean().mul(-1);
            return bce.add(w.pow(2).sum().mul(lambda));  // + L2 惩罚
        }, Opts.lbfgs());

        System.out.println("训练完成");
        System.out.println("最优参数: " + result.getOptimalPoint());
    }
}
```

### Softmax 交叉熵分类

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.optimize.Opts;

public class SoftmaxCEExample {
    public static void main(String[] args) {
        // 数据：100 样本 × 5 特征 → 3 类
        var X = Linalg.randn(100, 5);
        var Xc = X.addColumn(Linalg.ones(100));       // [100, 6]
        var Xm = AD.matrix(Xc.toDoubleArray());

        // One-hot 标签 [100, 3]
        float[][] Ydata = new float[100][3];
        for (int i = 0; i < 100; i++) Ydata[i][(int)(Math.random() * 3)] = 1.0f;
        var Y = IFloatTensor.tensor(Ydata);

        // 6 特征 → 3 类：展平的 6×3 权重矩阵
        var result = AD.optimize(Linalg.zeros(18), w -> {
            var wMat = w.asTensor(6, 3);               // [6, 3]
            var logits = Xm.asTensor().mmul(wMat);     // [100, 3]
            // 融合 Softmax + CrossEntropy（数值稳定）
            return logits.softmaxCrossEntropy(Y, 1).flattenValue();
        }, Opts.lbfgs());

        System.out.println("最优损失: " + result.getOptimalValue());
    }
}
```

## 前向模式 AD

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.Arrays;

public class ForwardModeADExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // 雅可比矩阵 ∂fᵢ/∂xⱼ
        var J = AD.jacobian(
            z -> z.mul(z).exp(),  // f(z) = exp(z⊙z)
            x
        );
        System.out.println("Jacobian:\n" + Arrays.deepToString(J.getData()));

        // 梯度检查（先清零叶子梯度——检查器会累积写入叶子）
        x.zeroGradient();
        boolean ok = AD.checkGradient(
            z -> z.pow(3).sum(), x, 1e-4
        );
        System.out.println("梯度正确: " + ok);

        // 详细梯度检查
        x.zeroGradient();
        var detail = AD.checkGradientDetailed(
            z -> z.pow(3).sum(), x, 1e-4
        );
        System.out.println(detail.detailedReport());
    }
}
```

## 混合模式 AD：HVP 与 Hessian

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.MixedMode;
import com.yishape.lab.math.linalg.IFloatVector;
import java.util.Arrays;

public class MixedModeExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // Hessian-vector product: H·v（tape-of-tape 实现）
        var v = IFloatVector.of(new double[]{1.0, 0.0, 0.0});
        float[] hvp = MixedMode.hvp(
            z -> z.pow(3).sum(),  // f(z) = z₀³ + z₁³ + z₂³
            x, v
        );
        // H = diag(6x₀, 6x₁, 6x₂), H·v = [6x₀, 0, 0] ≈ [6, 0, 0]
        System.out.println("H·v: [" + hvp[0] + ", " + hvp[1] + ", " + hvp[2] + "]");

        // Jacobian-vector product: J·v（前向模式 AD）
        float[] jvp = MixedMode.jvp(
            z -> z.pow(2),  // f(z) = z²
            x, v
        );
        // J = diag(2x₀, 2x₁, 2x₂), J·v = [2x₀, 0, 0] ≈ [2, 0, 0]
        System.out.println("J·v: [" + jvp[0] + ", " + jvp[1] + ", " + jvp[2] + "]");

        // 向量-Jacobian 积: J^T·g
        var g = IFloatVector.of(new double[]{1.0, 1.0, 1.0});
        float[] vjp = MixedMode.vjp(z -> z.pow(2), x, g);
        // J^T·g = [2x₀, 2x₁, 2x₂] ≈ [2, 4, 6]
        System.out.println("J^T·g: [" + vjp[0] + ", " + vjp[1] + ", " + vjp[2] + "]");

        // 完整 Hessian（仅小维度，n<100）
        var H = MixedMode.hessian(z -> z.pow(3).sum(), x);
        System.out.println("Hessian:\n" + Arrays.deepToString(H.getData()));

        // 完整 Jacobian
        var Jfull = MixedMode.jacobianFull(z -> z.pow(2), x);
        System.out.println("Full Jacobian:\n" + Arrays.deepToString(Jfull.getData()));
    }
}
```

## 自定义操作

### CustomOp 示例

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.CustomOp;
import com.yishape.lab.math.linalg.IFloatVector;

public class CustomOpExample {
    public static void main(String[] args) {
        // 定义自定义操作：f(x) = clip(x, -1, 1) 的平滑近似
        var smoothClip = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] rawInputs) {
                var x = rawInputs[0];
                double[] data = x.toDoubleArray();
                double[] out = new double[data.length];
                for (int i = 0; i < data.length; i++) {
                    out[i] = Math.tanh(data[i]);  // 平滑 clip
                }
                // context 存储输出值供 backward 使用
                return new ForwardResult(
                    IFloatVector.of(out),
                    out  // context = 前向输出
                );
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                double[] fwdOut = (double[]) ctx;
                double[] gradIn = gradOutput.toDoubleArray();
                double[] gradX = new double[fwdOut.length];
                for (int i = 0; i < fwdOut.length; i++) {
                    // d/dx tanh(x) = 1 - tanh²(x) = 1 - f²
                    gradX[i] = gradIn[i] * (1.0 - fwdOut[i] * fwdOut[i]);
                }
                return new IFloatVector[]{
                    IFloatVector.of(gradX)
                };
            }
        };

        var x = AD.vector(new double[]{-2.0, -0.5, 0.0, 0.5, 2.0});
        var y = AD.op(smoothClip, x);
        var loss = y.square().sum();
        loss.backward();

        System.out.println("x 梯度: " + x.getGradient());
    }
}
```

## VJP 与 vmap

### VJP：可复用梯度算子

```java
import com.yishape.lab.math.autodiff.AD;

public class VjpExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // 计算 VJP 变换，返回可复用算子
        var result = AD.vjp(z -> z.pow(2).exp(), x);

        System.out.println("前向输出 y: " + result.y().getValue());

        // 用不同上游梯度反复调用 vjpFn，无需重建图
        var grad1 = result.vjpFn().apply(AD.vector(new double[]{1.0, 1.0, 1.0}));
        System.out.println("J^T·[1,1,1]: " + grad1.getValue());

        var grad2 = result.vjpFn().apply(AD.vector(new double[]{1.0, 0.0, 0.0}));
        System.out.println("J^T·[1,0,0]: " + grad2.getValue());
    }
}
```

### 批量 VJP

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.List;

public class BatchVjpExample {
    public static void main(String[] args) {
        var x1 = AD.vector(new double[]{1.0, 2.0});
        var x2 = AD.vector(new double[]{3.0, 4.0});
        var x3 = AD.vector(new double[]{5.0, 6.0});

        var batchResult = AD.batchVjp(
            z -> z.pow(2),
            List.of(x1, x2, x3)
        );

        System.out.println("批量大小: " + batchResult.batchSize());

        // 所有样本用同一上游梯度
        var upstream = AD.vector(new double[]{1.0, 1.0});
        var grads = batchResult.applyAll(upstream);
        for (int i = 0; i < grads.length; i++) {
            System.out.println("样本" + i + " 梯度: " + grads[i].getValue());
        }

        // 梯度累加
        var sumGrad = batchResult.sumGradients(upstream);
        System.out.println("梯度累加: " + sumGrad.getValue());

        // 梯度平均
        var meanGrad = batchResult.meanGradients(upstream);
        System.out.println("梯度平均: " + meanGrad.getValue());
    }
}
```

### vmap：自动批处理

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.List;

public class VmapExample {
    public static void main(String[] args) {
        var xs = List.of(
            AD.vector(new double[]{1.0, 2.0, 3.0}),
            AD.vector(new double[]{4.0, 5.0, 6.0}),
            AD.vector(new double[]{7.0, 8.0, 9.0})
        );

        // 对每个样本独立执行 fn（独立计算图）
        var results = AD.vmap(
            z -> z.pow(2).exp().sum(),
            xs
        );
        for (int i = 0; i < results.length; i++) {
            System.out.println("样本 " + i + ": " + results[i].getValue());
        }

        // vmap + 求和：自动累加损失
        var totalLoss = AD.vmapSum(
            z -> z.pow(2).exp().sum(),
            xs
        );
        System.out.println("总损失: " + totalLoss.getValue());
    }
}
```

## 算子融合

### 显式融合链

```java
import com.yishape.lab.math.autodiff.AD;

public class FusedTensorExample {
    public static void main(String[] args) {
        var x = AD.tensor(new double[]{1.0, 2.0, 3.0}, 3);

        // 显式融合链：exp(x) * 2 + 2 → tanh → 单个融合图节点
        var fused = AD.fuseTensor(x)
            .exp()              // 指数
            .mul(2.0)           // 乘 2
            .add(2.0)           // 加 2
            .tanh()             // 双曲正切
            .done();            // 物化为单个图节点

        var loss = fused.sum();
        loss.backward();
        System.out.println("x 梯度: " + x.grad());
    }
}
```

旧版 `AD.fuse` / `FusedOps` 已弃用：它以链式 SIMD 解释器方式求值，并非 JIT 单一内核。请改用上例中的 `AD.fuseTensor`。

### 自动融合

```java
import com.yishape.lab.math.autodiff.AD;

public class AutoFusionExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // AD.elementwise 尝试追踪并融合，不可融合时回退 eager
        var y = AD.elementwise(x, z ->
            z.exp().mul(2).add(1).tanh()
        );

        var loss = y.sum();
        loss.backward();
        System.out.println("x 梯度: " + x.getGradient());
    }
}
```

## Neural ODE 示例

```java
import com.yishape.lab.math.autodiff.AD;

public class NeuralODEExample {
    public static void main(String[] args) {
        // 定义动力学 dz/dt = tanh(z)
        var z0 = AD.vector(new double[]{1.0, 0.5});

        // 通过 ODE 积分 + adjoint 反向传播
        var z1 = AD.odeint(
            z -> z.tanh(),   // dz/dt = tanh(z)
            z0, 0.0, 2.0, 0.1
        );

        var loss = z1.square().sum();
        loss.backward();  // 梯度自动穿过 ODE 求解器（伴随法）
        var grad = z0.getGradient();
        System.out.println("dL/dz₀: " + grad);
    }
}
```

## 高阶微分

```java
import com.yishape.lab.math.autodiff.AD;

public class HigherOrderAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{2.0, 3.0});

        // 一阶梯度：f(x) = x₀³ + x₁³，∇f = [3x₀², 3x₁²]
        var y = x.pow(3).sum();
        var grads = AD.grad(y, x);            // grads[0] = 完整梯度向量 [12, 27]
        System.out.println("一阶梯度: " + grads[0].getValue());

        // 二阶：对可微梯度反向传播。
        // Σᵢ ∂f/∂xᵢ = 3x₀² + 3x₁²，故 ∂(Σᵢ ∂f/∂xᵢ)/∂x = [6x₀, 6x₁]
        x.zeroGradient();
        grads[0].sum().backward();
        var secondGrad = x.getGradient();
        System.out.println("∂²f/∂x₀²: " + secondGrad.get(0));   // 6x₀ = 12
        System.out.println("∂²f/∂x₁²: " + secondGrad.get(1));   // 6x₁ = 18
    }
}
```

## 矩阵 AD 进阶

### 矩阵乘法与轴归约

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.Arrays;

public class MatrixADAdvanced {
    public static void main(String[] args) {
        // 矩阵乘法 + bias 广播
        var W = AD.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}});
        var x = AD.vector(new double[]{0.5, -0.5});
        var b = AD.vector(new double[]{0.1, 0.2, 0.3});

        var z = W.matmul(x).add(b);  // Wx + b
        var loss = z.square().sum();
        loss.backward();

        System.out.println("W 梯度:\n" + Arrays.deepToString(W.getGradient().getData()));
        System.out.println("x 梯度: " + x.getGradient());
        System.out.println("b 梯度: " + b.getGradient());
    }

    public static void axisReductions() {
        var M = AD.matrix(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});

        // 沿轴归约
        var colSums = M.sum(0);  // [5, 7, 9] — 列方向求和
        var rowSums = M.sum(1);  // [6, 15] — 行方向求和

        colSums.square().sum().backward();
        System.out.println("列求和梯度:\n" + Arrays.deepToString(M.getGradient().getData()));
    }

    public static void broadcastArithmetic() {
        var M = AD.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        var bias = AD.vector(new double[]{0.1, 0.2});

        // 沿 axis=0 广播减法（每列减对应 bias）
        var centered = M.sub(bias, 0);
        var loss = centered.square().sum();
        loss.backward();

        System.out.println("M 梯度:\n" + Arrays.deepToString(M.getGradient().getData()));
        System.out.println("bias 梯度: " + bias.getGradient());
    }
}
```

## 稀疏自动微分示例

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;

public class SparseAutodiffExample {
    public static void main(String[] args) {
        // 创建稀疏矩阵
        int[] rows = {0, 1, 2};
        int[] cols = {0, 1, 2};
        double[] vals = {1.0, 2.0, 3.0};
        var sparse = Linalg.sparseFromCOO(rows, cols, vals, 3, 3);

        var A = AD.sparse(sparse);
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        var y = A.matmul(x);  // 稀疏 @ 稠密
        var loss = y.square().sum();
        loss.backward();

        System.out.println("稀疏梯度: " + A.getGradient());
    }
}
```

## 复数自动微分示例

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;

public class ComplexAutodiffExample {
    public static void main(String[] args) {
        // 创建复数变量
        var real = new double[]{1.0, 2.0};
        var imag = new double[]{0.5, -0.3};
        var complexVec = Linalg.complexVector(real, imag);

        var z = AD.complex(complexVec);

        // Wirtinger 导数自动处理
        var w = z.exp().mul(z.conjugate());
        var loss = w.sum();
        loss.backward();

        System.out.println("复数梯度: " + z.getGradient());
    }
}
```

## 混合精度示例

```java
import com.yishape.lab.math.autodiff.AD;

public class MixedPrecisionExample {
    public static void main(String[] args) {
        // FP32 前向 + FP32 梯度累积
        var x = AD.diffFloat(new float[]{1.5f, 2.5f, 3.5f});

        var loss = x.square().sum();
        loss.backward();

        // 梯度以 FP32 精度累积
        System.out.println("FP32 输入 / FP32 梯度: " + x.getGradient());
    }
}
```

## 张量自动微分示例

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;

public class TensorAutodiffExample {
    public static void main(String[] args) {
        // 创建 2×3 可微张量
        var t = AD.tensor(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 2, 3);

        // Softmax 沿最后一维
        var probs = t.softmax(1);
        // 对数似然损失
        var loss = probs.log().sum();
        loss.backward();

        System.out.println("梯度:\n" + t.grad());

        // 矩阵乘法（可微）
        t.zeroGradient();
        var W = AD.tensor(new double[]{0.1, -0.1, 0.2, -0.2, 0.3, -0.3}, 3, 2);
        var out = t.mmul(W);  // [2,3] @ [3,2] = [2,2]
        var loss2 = out.square().sum();
        loss2.backward();

        System.out.println("t 梯度 (mmul):\n" + t.grad());
        System.out.println("W 梯度 (mmul):\n" + W.grad());

        // 批量矩阵乘法
        var batch = AD.tensor(new double[]{
            1, 2, 3, 4, 5, 6,
            7, 8, 9, 10, 11, 12
        }, 2, 3, 2);
        var batchOut = batch.bmm(
            IFloatTensor.tensor(new float[]{
                0.1f, -0.1f, 0.2f, -0.2f,
                0.3f, -0.3f, 0.4f, -0.4f
            }, 2, 2, 2)
        );
        System.out.println("Batch MM 输出形状: " + java.util.Arrays.toString(batchOut.shape()));
    }
}
```

## 图工具示例

```java
import com.yishape.lab.math.autodiff.AD;

public class GraphToolsExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0});
        var y = x.pow(2).add(x.mul(3)).exp();  // exp(x² + 3x)

        // DOT 格式可视化
        String dot = AD.render(y);
        System.out.println("Graphviz DOT:\n" + dot);

        // JSON 调试导出（检查用；执行路径使用二进制 YSGP 协议）
        String json = AD.dumpGraphJson(y);

        // 图优化（常量折叠）
        var optimized = AD.optimize(y);
        var stats = AD.graphStats(optimized);
        System.out.println("总节点: " + stats.totalNodes());
        System.out.println("叶子节点: " + stats.leafNodes());
        System.out.println("可融合链: " + stats.fusibleChains());

        // 尝试 GPU 执行（失败返回 false；不会自行运行 CPU）
        boolean gpuOk = AD.tryGpuExecute(y);
        System.out.println("GPU 执行: " + (gpuOk ? "成功" : "不可用（CPU 路径走 backward()）"));
    }
}
```

## 检查点

```java
import com.yishape.lab.math.autodiff.AD;

public class CheckpointExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // 深层网络用检查点减少内存：前向只存段输入，反向时重计算中间激活
        var y = AD.checkpoint(
            z -> z.pow(2).exp().tanh().square(),
            x
        );

        var loss = y.sum();
        loss.backward();
        System.out.println("梯度: " + x.getGradient());
    }
}
```

## 在线学习 + Autodiff

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;

public class OnlineLearningADExample {
    public static void main(String[] args) {
        // 包装在线优化器，自动求梯度
        var baseOpt = Opts.onlineAdam(0.001, 0.9, 0.999);
        var autoOpt = AD.autogradOptimizer(baseOpt,
            (IDiffVector w, IDiffVector target) -> w.sub(target).square().sum()
        );

        // 初始化
        autoOpt.initialize(Linalg.vector(new double[]{0.0, 0.0}));

        // 每个 sample 通过捕获的 lossBuilder 自动计算梯度。
        // 第二参数（lossFunction）被 autogradOptimizer 忽略。
        var target1 = AD.constant(IFloatVector.of(new double[]{1.0, 2.0}));
        var target2 = AD.constant(IFloatVector.of(new double[]{3.0, 4.0}));
        autoOpt.step(target1, (params, sample) -> 0.0);
        autoOpt.step(target2, (params, sample) -> 0.0);

        System.out.println("学到的参数: " + autoOpt.getCurrentParams());
    }

    public static void onlineLearnExample() {
        // 一站式训练循环
        var initParams = Linalg.vector(new double[]{0.0, 0.0});
        var data = java.util.List.of(
            Linalg.vector(new double[]{1.0, 2.0}),
            Linalg.vector(new double[]{3.0, 4.0}),
            Linalg.vector(new double[]{5.0, 6.0})
        );

        var result = AD.onlineLearn(initParams, data,
            (w, sample) -> w.sub(AD.constant(
                IFloatVector.of(sample.toDoubleArray())
            )).square().sum(),
            Opts.onlineSGD(),
            10  // 训练轮数
        );

        System.out.println("训练结果: " + result);
    }
}
```

## 总结

| 模式 | 入口 | 适用场景 |
|------|------|---------|
| **反向模式** | `AD.vector()` → `loss.backward()` → `getGradient()` | 标量损失 → 多参数梯度 |
| **ML 训练** | `AD.optimize(w0, loss, optimizer)` | 一行代码替代手写梯度 |
| **前向模式** | `AD.tangent()` / `AD.jacobian()` | 少输入 → 多输出 Jacobian |
| **混合模式** | `MixedMode.hvp()` / `MixedMode.hessian()` | Hessian-vector product、二阶优化 |
| **VJP** | `AD.vjp()` → `vjpFn.apply(g)` | 可复用向量-Jacobian 积 |
| **vmap** | `AD.vmap()` / `AD.vmapSum()` | 自动批处理 |
| **融合** | `AD.fuseTensor()` / `AD.elementwise()` | 逐元素链物化为单个融合图节点 |
| **检查点** | `AD.checkpoint()` | 深层网络节省内存 |
| **Neural ODE** | `AD.odeint()` + `loss.backward()` | 微分方程可微积分 |
| **稀疏/复数** | `AD.sparse()` / `AD.complex()` | 稀疏矩阵 / Wirtinger 微积分 |
| **混合精度** | `AD.diffFloat()` | FP32 前向 + FP32 梯度累积 |
| **Tensor** | `IDiffTensor` | 多维张量自动微分 |
| **自定义操作** | `CustomOp` / `AD.op()` | 自定义前向/反向核 |
| **图工具** | `AD.render()` / `AD.dumpGraphJson()` / `AD.optimize()` | 可视化、调试导出、优化 |
| **在线学习** | `AD.autogradOptimizer()` / `AD.onlineLearn()` | 在线优化 + 自动梯度 |

---

**自动微分示例** — 从反向传播到 Neural ODE，全面掌握自动微分！

## 相关文档

- [Autodiff-Reference](../Autodiff-Reference.md) — `AD` 门面完整 API 参考
- [Optimization-Algorithms](../Optimization-Algorithms.md) — `AD.optimize()` 与在线学习集成
- [Machine-Learning](../Machine-Learning.md) — 内部使用 AD 的训练循环
- [Complex-Operations](../Complex-Operations.md) — `AD.complex` 与 Wirtinger 梯度
- [Sparse-Operations](../Sparse-Operations.md) — `AD.sparse` 与稀疏梯度
