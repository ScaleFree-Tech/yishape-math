# Autodiff Examples

**English** | [简体中文](../../zh/examples/Autodiff-Examples.md)

Runnable end-to-end examples covering every major `AD` capability: reverse/forward mode, mixed-mode (HVP/Hessian), VJP/vmap, ML training, operator fusion, Neural ODE, mixed precision, and sparse/complex/tensor autodiff.

## Table of Contents

- [Quick Start](#quick-start)
- [Basic Examples](#basic-examples)
- [Advanced Activation Functions](#advanced-activation-functions)
- [ML Training: One-Liner](#ml-training-one-liner)
- [Forward-mode AD](#forward-mode-ad)
- [Mixed-Mode AD: HVP & Hessian](#mixed-mode-ad-hvp--hessian)
- [Custom Operations](#custom-operations)
- [VJP & vmap](#vjp--vmap)
- [Operator Fusion](#operator-fusion)
- [Neural ODE Example](#neural-ode-example)
- [Higher-Order Differentiation](#higher-order-differentiation)
- [Matrix AD Advanced](#matrix-ad-advanced)
- [Sparse Autodiff Example](#sparse-autodiff-example)
- [Complex Autodiff Example](#complex-autodiff-example)
- [Mixed Precision Example](#mixed-precision-example)
- [Tensor Autodiff Example](#tensor-autodiff-example)
- [Graph Tools Example](#graph-tools-example)
- [Checkpointing](#checkpointing)
- [Online Learning with Autodiff](#online-learning-with-autodiff)
- [Summary](#summary)
- [See Also](#see-also)

## Quick Start

The smallest complete example — create a variable, define a loss, backpropagate:

```java
import com.yishape.lab.math.autodiff.AD;

public class BasicAutodiffExample {
    public static void main(String[] args) {
        // Create differentiable variables
        var x = AD.vector(new double[]{3.0, 4.0});

        // Define computation: f(x) = x₀² + x₁²
        var loss = x.pow(2).sum();

        // Backpropagate gradients
        loss.backward();

        // ∂f/∂x = 2x ≈ [6.0, 8.0]
        var grad = x.getGradient();
        System.out.println("Gradient: " + grad);
    }
}
```

## Basic Examples

### Reverse-mode Gradient Computation

```java
import com.yishape.lab.math.autodiff.AD;

public class BasicAutodiffExample {
    public static void main(String[] args) {
        // Create differentiable variables
        var x = AD.vector(new double[]{3.0, 4.0});

        // Define computation: f(x) = x₀² + x₁²
        var loss = x.pow(2).sum();

        // Backpropagate gradients
        loss.backward();

        // ∂f/∂x = 2x ≈ [6.0, 8.0]
        var grad = x.getGradient();
        System.out.println("Gradient: " + grad);
    }
}
```

### Simple Gradient Descent

```java
import com.yishape.lab.math.autodiff.AD;

public class GradientDescentAD {
    public static void main(String[] args) {
        // Minimize f(x) = x² - 2; theoretical optimum x=0, f=-2
        var x = AD.vector(new double[]{3.0});
        for (int i = 0; i < 50; i++) {
            x.zeroGradient();
            var loss = x.pow(2).sub(2);       // f(x) = x² - 2
            loss.backward();                   // ∂f/∂x = 2x → [6.0] → [0.0]
            double step = 0.1 * x.getGradient().get(0);
            x = AD.vector(x.getValue().get(0) - step);
        }
        System.out.println("Optimal x: " + x.getValue().get(0));    // ≈ 0
    }
}
```

### reuseNode for In-Place Updates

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

            // Update leaf data in place, avoiding graph node rebuild
            x = AD.reuseNode(x, newData);
        }
        System.out.println("Converged value: " + x.getValue());
    }
}
```

## Advanced Activation Functions

```java
import com.yishape.lab.math.autodiff.AD;

public class AdvancedActivationsAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{-2.0, -0.5, 0.0, 0.5, 2.0});

        // GELU: x * Φ(x) (Gaussian Error Linear Unit)
        var geluOut = x.gelu();
        geluOut.sum().backward();
        System.out.println("GELU gradient: " + x.getGradient());

        x.zeroGradient();
        // SiLU / Swish: x * σ(x)
        var siluOut = x.silu();
        siluOut.sum().backward();
        System.out.println("SiLU gradient: " + x.getGradient());

        x.zeroGradient();
        // Mish: x * tanh(softplus(x))
        var mishOut = x.mish();
        mishOut.sum().backward();
        System.out.println("Mish gradient: " + x.getGradient());

        x.zeroGradient();
        // Leaky ReLU: max(αx, x)
        var lreluOut = x.leakyRelu(0.01f);
        lreluOut.sum().backward();
        System.out.println("LeakyReLU gradient: " + x.getGradient());

        x.zeroGradient();
        // ELU: x if x>0 else α(exp(x)-1)
        var eluOut = x.elu(1.0f);
        eluOut.sum().backward();
        System.out.println("ELU gradient: " + x.getGradient());

        x.zeroGradient();
        // Softplus: log(1+exp(βx))/β
        var spOut = x.softplus(1.0f);
        spOut.sum().backward();
        System.out.println("Softplus gradient: " + x.getGradient());

        x.zeroGradient();
        // SELU: scaled ELU
        var seluOut = x.selu();
        seluOut.sum().backward();
        System.out.println("SELU gradient: " + x.getGradient());

        x.zeroGradient();
        // Clamp
        var clampOut = x.clamp(-0.5f, 0.5f);
        clampOut.sum().backward();
        System.out.println("Clamp gradient: " + x.getGradient());
    }
}
```

### Fused Layer Normalization

```java
import com.yishape.lab.math.autodiff.AD;

public class LayerNormAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0, 4.0});
        var gamma = AD.vector(new double[]{1.0, 1.0, 1.0, 1.0});
        var beta  = AD.vector(new double[]{0.0, 0.0, 0.0, 0.0});

        // Fused LayerNorm: (x - mean) / sqrt(var + eps) * gamma + beta
        var normed = x.layerNorm(gamma, beta, 1e-5f);
        var loss = normed.square().sum();
        loss.backward();

        System.out.println("x gradient: " + x.getGradient());
        System.out.println("gamma gradient: " + gamma.getGradient());
        System.out.println("beta gradient: " + beta.getGradient());
    }
}
```

## ML Training: One-Liner

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;

public class MLAutodiffExample {
    public static void main(String[] args) {
        // Generate data
        var X = Linalg.randn(100, 5);
        var y = Linalg.randn(100);
        // Add bias column
        var Xc = X.addColumn(Linalg.ones(100));

        // Wrap as autodiff types
        var Xm = AD.matrix(Xc.toDoubleArray());
        var yConst = AD.constant(IFloatVector.of(y.toDoubleArray()));

        var w0 = Linalg.zeros(6);
        // Just define the loss — no hand-written gradients!
        var result = AD.optimize(w0,
            w -> Xm.matmul(w).sub(yConst).square().mean(),  // MSE
            Opts.lbfgs()
        );

        System.out.println("Optimal parameters: " + result.getOptimalPoint());
        System.out.println("Optimal loss: " + result.getOptimalValue());
    }
}
```

### Logistic Regression with Regularization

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
            // Binary cross-entropy: -mean(y*log(p) + (1-y)*log(1-p))
            var bce = yConst.mul(probs.log())
                .add(yConst.rsub(1).mul(probs.rsub(1).log()))
                .mean().mul(-1);
            return bce.add(w.pow(2).sum().mul(lambda));  // + L2 penalty
        }, Opts.lbfgs());

        System.out.println("Training complete");
        System.out.println("Optimal parameters: " + result.getOptimalPoint());
    }
}
```

### Softmax CrossEntropy Classification

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.optimize.Opts;

public class SoftmaxCEExample {
    public static void main(String[] args) {
        // Data: 100 samples × 5 features → 3 classes
        var X = Linalg.randn(100, 5);
        var Xc = X.addColumn(Linalg.ones(100));       // [100, 6]
        var Xm = AD.matrix(Xc.toDoubleArray());

        // One-hot labels [100, 3]
        float[][] Ydata = new float[100][3];
        for (int i = 0; i < 100; i++) Ydata[i][(int)(Math.random() * 3)] = 1.0f;
        var Y = IFloatTensor.tensor(Ydata);

        // 6 features → 3 classes: flattened 6×3 weight matrix
        var result = AD.optimize(Linalg.zeros(18), w -> {
            var wMat = w.asTensor(6, 3);               // [6, 3]
            var logits = Xm.asTensor().mmul(wMat);     // [100, 3]
            // Fused softmax + cross-entropy (numerically stable)
            return logits.softmaxCrossEntropy(Y, 1).flattenValue();
        }, Opts.lbfgs());

        System.out.println("Optimal loss: " + result.getOptimalValue());
    }
}
```

## Forward-mode AD

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.Arrays;

public class ForwardModeADExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // Jacobian ∂fᵢ/∂xⱼ
        var J = AD.jacobian(
            z -> z.mul(z).exp(),  // f(z) = exp(z⊙z)
            x
        );
        System.out.println("Jacobian:\n" + Arrays.deepToString(J.getData()));

        // Gradient check (zero leaf grads first — checkers accumulate into them)
        x.zeroGradient();
        boolean ok = AD.checkGradient(
            z -> z.pow(3).sum(), x, 1e-4
        );
        System.out.println("Gradient correct: " + ok);

        // Detailed gradient check
        x.zeroGradient();
        var detail = AD.checkGradientDetailed(
            z -> z.pow(3).sum(), x, 1e-4
        );
        System.out.println(detail.detailedReport());
    }
}
```

## Mixed-Mode AD: HVP & Hessian

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.MixedMode;
import com.yishape.lab.math.linalg.IFloatVector;
import java.util.Arrays;

public class MixedModeExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // Hessian-vector product: H·v (tape-of-tape implementation)
        var v = IFloatVector.of(new double[]{1.0, 0.0, 0.0});
        float[] hvp = MixedMode.hvp(
            z -> z.pow(3).sum(),  // f(z) = z₀³ + z₁³ + z₂³
            x, v
        );
        // H = diag(6x₀, 6x₁, 6x₂), H·v = [6x₀, 0, 0] ≈ [6, 0, 0]
        System.out.println("H·v: [" + hvp[0] + ", " + hvp[1] + ", " + hvp[2] + "]");

        // Jacobian-vector product: J·v (forward-mode AD)
        float[] jvp = MixedMode.jvp(
            z -> z.pow(2),  // f(z) = z²
            x, v
        );
        // J = diag(2x₀, 2x₁, 2x₂), J·v = [2x₀, 0, 0] ≈ [2, 0, 0]
        System.out.println("J·v: [" + jvp[0] + ", " + jvp[1] + ", " + jvp[2] + "]");

        // Vector-Jacobian product: J^T·g
        var g = IFloatVector.of(new double[]{1.0, 1.0, 1.0});
        float[] vjp = MixedMode.vjp(z -> z.pow(2), x, g);
        // J^T·g = [2x₀, 2x₁, 2x₂] ≈ [2, 4, 6]
        System.out.println("J^T·g: [" + vjp[0] + ", " + vjp[1] + ", " + vjp[2] + "]");

        // Full Hessian (small dimensions only, n<100)
        var H = MixedMode.hessian(z -> z.pow(3).sum(), x);
        System.out.println("Hessian:\n" + Arrays.deepToString(H.getData()));

        // Full Jacobian
        var Jfull = MixedMode.jacobianFull(z -> z.pow(2), x);
        System.out.println("Full Jacobian:\n" + Arrays.deepToString(Jfull.getData()));
    }
}
```

## Custom Operations

### CustomOp Example

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.CustomOp;
import com.yishape.lab.math.linalg.IFloatVector;

public class CustomOpExample {
    public static void main(String[] args) {
        // Define a custom op: smooth approximation of clip(x, -1, 1)
        var smoothClip = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] rawInputs) {
                var x = rawInputs[0];
                double[] data = x.toDoubleArray();
                double[] out = new double[data.length];
                for (int i = 0; i < data.length; i++) {
                    out[i] = Math.tanh(data[i]);  // smooth clip
                }
                // Context stores output values for backward
                return new ForwardResult(
                    IFloatVector.of(out),
                    out  // context = forward output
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

        System.out.println("x gradient: " + x.getGradient());
    }
}
```

## VJP & vmap

### VJP: Reusable Gradient Operator

```java
import com.yishape.lab.math.autodiff.AD;

public class VjpExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // Compute VJP transform, returns a reusable operator
        var result = AD.vjp(z -> z.pow(2).exp(), x);

        System.out.println("Forward output y: " + result.y().getValue());

        // Repeatedly call vjpFn with different upstream gradients, no graph rebuild
        var grad1 = result.vjpFn().apply(AD.vector(new double[]{1.0, 1.0, 1.0}));
        System.out.println("J^T·[1,1,1]: " + grad1.getValue());

        var grad2 = result.vjpFn().apply(AD.vector(new double[]{1.0, 0.0, 0.0}));
        System.out.println("J^T·[1,0,0]: " + grad2.getValue());
    }
}
```

### Batch VJP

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

        System.out.println("Batch size: " + batchResult.batchSize());

        // All samples share the same upstream gradient
        var upstream = AD.vector(new double[]{1.0, 1.0});
        var grads = batchResult.applyAll(upstream);
        for (int i = 0; i < grads.length; i++) {
            System.out.println("Sample " + i + " gradient: " + grads[i].getValue());
        }

        // Gradient summation
        var sumGrad = batchResult.sumGradients(upstream);
        System.out.println("Gradient sum: " + sumGrad.getValue());

        // Gradient averaging
        var meanGrad = batchResult.meanGradients(upstream);
        System.out.println("Gradient mean: " + meanGrad.getValue());
    }
}
```

### vmap: Automatic Batching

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

        // Execute fn independently per sample (independent computation graphs)
        var results = AD.vmap(
            z -> z.pow(2).exp().sum(),
            xs
        );
        for (int i = 0; i < results.length; i++) {
            System.out.println("Sample " + i + ": " + results[i].getValue());
        }

        // vmap + summation: automatically accumulate loss
        var totalLoss = AD.vmapSum(
            z -> z.pow(2).exp().sum(),
            xs
        );
        System.out.println("Total loss: " + totalLoss.getValue());
    }
}
```

## Operator Fusion

### Explicit Fusion Chain

```java
import com.yishape.lab.math.autodiff.AD;

public class FusedTensorExample {
    public static void main(String[] args) {
        var x = AD.tensor(new double[]{1.0, 2.0, 3.0}, 3);

        // Explicit fusion chain: exp(x) * 2 + 2 → tanh → single fused graph node
        var fused = AD.fuseTensor(x)
            .exp()              // exp(x)
            .mul(2.0)           // * 2
            .add(2.0)           // + 2
            .tanh()             // tanh
            .done();            // materialize as a single graph node

        var loss = fused.sum();
        loss.backward();
        System.out.println("x gradient: " + x.grad());
    }
}
```

Legacy `AD.fuse` / `FusedOps` is deprecated: it evaluates the chain as a chained SIMD-interpreter sequence, not a JIT single kernel. Use `AD.fuseTensor` as shown above.

### Automatic Fusion

```java
import com.yishape.lab.math.autodiff.AD;

public class AutoFusionExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // AD.elementwise attempts trace-and-fuse; falls back to eager when not fusible
        var y = AD.elementwise(x, z ->
            z.exp().mul(2).add(1).tanh()
        );

        var loss = y.sum();
        loss.backward();
        System.out.println("x gradient: " + x.getGradient());
    }
}
```

## Neural ODE Example

```java
import com.yishape.lab.math.autodiff.AD;

public class NeuralODEExample {
    public static void main(String[] args) {
        // Define dynamics dz/dt = tanh(z)
        var z0 = AD.vector(new double[]{1.0, 0.5});

        // Integrate via ODE solver + adjoint backpropagation
        var z1 = AD.odeint(
            z -> z.tanh(),   // dz/dt = tanh(z)
            z0, 0.0, 2.0, 0.1
        );

        var loss = z1.square().sum();
        loss.backward();  // gradients flow through the ODE solver (adjoint method)
        var grad = z0.getGradient();
        System.out.println("dL/dz₀: " + grad);
    }
}
```

## Higher-Order Differentiation

```java
import com.yishape.lab.math.autodiff.AD;

public class HigherOrderAD {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{2.0, 3.0});

        // First-order gradient: f(x) = x₀³ + x₁³, ∇f = [3x₀², 3x₁²]
        var y = x.pow(3).sum();
        var grads = AD.grad(y, x);            // grads[0] = full gradient vector [12, 27]
        System.out.println("First-order gradient: " + grads[0].getValue());

        // Second-order: backpropagate through the differentiable gradient.
        // Σᵢ ∂f/∂xᵢ = 3x₀² + 3x₁², so ∂(Σᵢ ∂f/∂xᵢ)/∂x = [6x₀, 6x₁]
        x.zeroGradient();
        grads[0].sum().backward();
        var secondGrad = x.getGradient();
        System.out.println("∂²f/∂x₀²: " + secondGrad.get(0));   // 6x₀ = 12
        System.out.println("∂²f/∂x₁²: " + secondGrad.get(1));   // 6x₁ = 18
    }
}
```

## Matrix AD Advanced

### Matrix Multiplication and Axis Reduction

```java
import com.yishape.lab.math.autodiff.AD;
import java.util.Arrays;

public class MatrixADAdvanced {
    public static void main(String[] args) {
        // Matrix multiplication + bias broadcast
        var W = AD.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}});
        var x = AD.vector(new double[]{0.5, -0.5});
        var b = AD.vector(new double[]{0.1, 0.2, 0.3});

        var z = W.matmul(x).add(b);  // Wx + b
        var loss = z.square().sum();
        loss.backward();

        System.out.println("W gradient:\n" + Arrays.deepToString(W.getGradient().getData()));
        System.out.println("x gradient: " + x.getGradient());
        System.out.println("b gradient: " + b.getGradient());
    }

    public static void axisReductions() {
        var M = AD.matrix(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});

        // Reduce along axes
        var colSums = M.sum(0);  // [5, 7, 9] — column-wise sum
        var rowSums = M.sum(1);  // [6, 15] — row-wise sum

        colSums.square().sum().backward();
        System.out.println("Column-sum gradient:\n" + Arrays.deepToString(M.getGradient().getData()));
    }

    public static void broadcastArithmetic() {
        var M = AD.matrix(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        var bias = AD.vector(new double[]{0.1, 0.2});

        // Broadcast subtraction along axis=0 (subtract bias from each column)
        var centered = M.sub(bias, 0);
        var loss = centered.square().sum();
        loss.backward();

        System.out.println("M gradient:\n" + Arrays.deepToString(M.getGradient().getData()));
        System.out.println("bias gradient: " + bias.getGradient());
    }
}
```

## Sparse Autodiff Example

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;

public class SparseAutodiffExample {
    public static void main(String[] args) {
        // Create sparse matrix
        int[] rows = {0, 1, 2};
        int[] cols = {0, 1, 2};
        double[] vals = {1.0, 2.0, 3.0};
        var sparse = Linalg.sparseFromCOO(rows, cols, vals, 3, 3);

        var A = AD.sparse(sparse);
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        var y = A.matmul(x);  // sparse @ dense
        var loss = y.square().sum();
        loss.backward();

        System.out.println("Sparse gradient: " + A.getGradient());
    }
}
```

## Complex Autodiff Example

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.linalg.Linalg;

public class ComplexAutodiffExample {
    public static void main(String[] args) {
        // Create complex variables
        var real = new double[]{1.0, 2.0};
        var imag = new double[]{0.5, -0.3};
        var complexVec = Linalg.complexVector(real, imag);

        var z = AD.complex(complexVec);

        // Wirtinger derivatives handled automatically
        var w = z.exp().mul(z.conjugate());
        var loss = w.sum();
        loss.backward();

        System.out.println("Complex gradient: " + z.getGradient());
    }
}
```

## Mixed Precision Example

```java
import com.yishape.lab.math.autodiff.AD;

public class MixedPrecisionExample {
    public static void main(String[] args) {
        // FP32 forward + FP32 gradient accumulation
        var x = AD.diffFloat(new float[]{1.5f, 2.5f, 3.5f});

        var loss = x.square().sum();
        loss.backward();

        // Gradients accumulate in FP32 precision
        System.out.println("FP32 input / FP32 gradient: " + x.getGradient());
    }
}
```

## Tensor Autodiff Example

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;

public class TensorAutodiffExample {
    public static void main(String[] args) {
        // Create 2×3 differentiable tensor
        var t = AD.tensor(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 2, 3);

        // Softmax along the last dimension
        var probs = t.softmax(1);
        // Log-likelihood loss
        var loss = probs.log().sum();
        loss.backward();

        System.out.println("Gradient:\n" + t.grad());

        // Differentiable matrix multiplication
        t.zeroGradient();
        var W = AD.tensor(new double[]{0.1, -0.1, 0.2, -0.2, 0.3, -0.3}, 3, 2);
        var out = t.mmul(W);  // [2,3] @ [3,2] = [2,2]
        var loss2 = out.square().sum();
        loss2.backward();

        System.out.println("t gradient (mmul):\n" + t.grad());
        System.out.println("W gradient (mmul):\n" + W.grad());

        // Batched matrix multiplication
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
        System.out.println("Batch MM output shape: " + java.util.Arrays.toString(batchOut.shape()));
    }
}
```

## Graph Tools Example

```java
import com.yishape.lab.math.autodiff.AD;

public class GraphToolsExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0});
        var y = x.pow(2).add(x.mul(3)).exp();  // exp(x² + 3x)

        // DOT-format visualization
        String dot = AD.render(y);
        System.out.println("Graphviz DOT:\n" + dot);

        // JSON debug export (inspection only; execution uses the binary YSGP protocol)
        String json = AD.dumpGraphJson(y);

        // Graph optimization (constant folding)
        var optimized = AD.optimize(y);
        var stats = AD.graphStats(optimized);
        System.out.println("Total nodes: " + stats.totalNodes());
        System.out.println("Leaf nodes: " + stats.leafNodes());
        System.out.println("Fusible chains: " + stats.fusibleChains());

        // Attempt GPU execution (returns false on failure; does not run CPU itself)
        boolean gpuOk = AD.tryGpuExecute(y);
        System.out.println("GPU execution: " + (gpuOk ? "succeeded" : "not available (CPU path via backward())"));
    }
}
```

## Checkpointing

```java
import com.yishape.lab.math.autodiff.AD;

public class CheckpointExample {
    public static void main(String[] args) {
        var x = AD.vector(new double[]{1.0, 2.0, 3.0});

        // Checkpointing saves memory in deep networks: forward stores only segment
        // input, backward recomputes intermediate activations
        var y = AD.checkpoint(
            z -> z.pow(2).exp().tanh().square(),
            x
        );

        var loss = y.sum();
        loss.backward();
        System.out.println("Gradient: " + x.getGradient());
    }
}
```

## Online Learning with Autodiff

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.Opts;

public class OnlineLearningADExample {
    public static void main(String[] args) {
        // Wrap an online optimizer; gradients computed automatically
        var baseOpt = Opts.onlineAdam(0.001, 0.9, 0.999);
        var autoOpt = AD.autogradOptimizer(baseOpt,
            (IDiffVector w, IDiffVector target) -> w.sub(target).square().sum()
        );

        // Initialize
        autoOpt.initialize(Linalg.vector(new double[]{0.0, 0.0}));

        // Gradient computed automatically per sample via the captured lossBuilder.
        // The second argument (lossFunction) is unused by autogradOptimizer.
        var target1 = AD.constant(IFloatVector.of(new double[]{1.0, 2.0}));
        var target2 = AD.constant(IFloatVector.of(new double[]{3.0, 4.0}));
        autoOpt.step(target1, (params, sample) -> 0.0);
        autoOpt.step(target2, (params, sample) -> 0.0);

        System.out.println("Learned parameters: " + autoOpt.getCurrentParams());
    }

    public static void onlineLearnExample() {
        // One-stop training loop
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
            10  // epochs
        );

        System.out.println("Training result: " + result);
    }
}
```

## Summary

| Mode | Entry Point | Use Case |
|------|-------------|----------|
| **Reverse-mode** | `AD.vector()` → `loss.backward()` → `getGradient()` | Scalar loss → multi-parameter gradients |
| **ML training** | `AD.optimize(w0, loss, optimizer)` | One-liner replaces hand-written gradients |
| **Forward-mode** | `AD.tangent()` / `AD.jacobian()` | Few inputs → multi-output Jacobian |
| **Mixed-mode** | `MixedMode.hvp()` / `MixedMode.hessian()` | Hessian-vector product, second-order optimization |
| **VJP** | `AD.vjp()` → `vjpFn.apply(g)` | Reusable vector-Jacobian product |
| **vmap** | `AD.vmap()` / `AD.vmapSum()` | Automatic batching |
| **Fusion** | `AD.fuseTensor()` / `AD.elementwise()` | Element-wise chain materialized as a single fused graph node |
| **Checkpointing** | `AD.checkpoint()` | Memory savings for deep networks |
| **Neural ODE** | `AD.odeint()` + `loss.backward()` | Differentiable ODE integration |
| **Sparse/Complex** | `AD.sparse()` / `AD.complex()` | Sparse matrices / Wirtinger calculus |
| **Mixed precision** | `AD.diffFloat()` | FP32 forward + FP32 gradient accumulation |
| **Tensor** | `IDiffTensor` | Multi-dimensional tensor autodiff |
| **Custom ops** | `CustomOp` / `AD.op()` | Custom forward/backward kernels |
| **Graph tools** | `AD.render()` / `AD.dumpGraphJson()` / `AD.optimize()` | Visualization, debug export, optimization |
| **Online learning** | `AD.autogradOptimizer()` / `AD.onlineLearn()` | Online optimization + autodiff |

---

**Autodiff Examples** — from backpropagation to Neural ODE, master automatic differentiation end to end.

## See Also

- [Autodiff-Reference](../Autodiff-Reference.md) — complete API reference for the `AD` facade
- [Optimization-Algorithms](../Optimization-Algorithms.md) — `AD.optimize()` and online learning integration
- [Machine-Learning](../Machine-Learning.md) — training loops that use AD internally
- [Complex-Operations](../Complex-Operations.md) — `AD.complex` and Wirtinger gradients
- [Sparse-Operations](../Sparse-Operations.md) — `AD.sparse` and sparse gradients
