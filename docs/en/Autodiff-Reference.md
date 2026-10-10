# Autodiff API Reference

**English** | [简体中文](../zh/Autodiff-Reference.md)

The `AD` facade of `yishape-math` provides reverse-mode, forward-mode, and mixed-mode automatic differentiation with VJP/vmap, operator fusion, Neural ODE, and sparse/complex/mixed-precision/tensor support.

## Table of Contents

- [Overview](#overview)
- [Core Interface Hierarchy](#core-interface-hierarchy)
- [Core Concepts](#core-concepts)
- [Quick Start](#quick-start)
- [AD Facade Method Reference](#ad-facade-method-reference)
- [Mixed-Mode AD](#mixed-mode-ad)
- [IDiffVector Interface](#idiffvector-interface)
- [IDiffMatrix Interface](#idiffmatrix-interface)
- [IDiffSparseMatrix Interface](#idiffsparsematrix-interface)
- [IDiffComplex Interface](#idiffcomplex-interface)
- [IDiffTensor Interface](#idifftensor-interface)
- [Integration with Optimizers](#integration-with-optimizers)
- [Performance Characteristics](#performance-characteristics)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

`AD` is the automatic differentiation facade class in `com.yishape.lab.math.autodiff`. It provides reverse-mode AD (tape-of-tape higher-order derivatives), forward-mode AD (Jacobian/JVP), mixed-mode AD (HVP/Hessian), VJP/vmap, operator fusion, Neural ODE, and sparse / complex / mixed-precision / tensor autodiff.

## Core Interface Hierarchy

```
IDiffVector        — differentiable vector (reverse-mode AD), extends IFloatVector
IDiffMatrix        — differentiable matrix, extends IFloatMatrix
IDiffSparseMatrix  — differentiable sparse matrix
IDiffComplex       — differentiable complex vector (Wirtinger calculus)
IDiffTensor        — differentiable tensor, extends IFloatTensor
```

In the `vjp` subpackage:
- `VjpFunction` — reusable VJP operator: `f(g) = J^T @ g`
- `VjpResult` — VJP result: `(y, vjpFn)`
- `BatchVjpResult` — batch VJP result

In the `graph` subpackage: `GraphOptimizer`, `GraphRenderer`, `GraphExporter`, `GpuGraphExecutor`, `TensorGraphExporter`, `TensorGraphOptimizer`.

## Core Concepts

### Reverse-mode AD

```java
var x = AD.vector(new double[]{3.0, 4.0});
var loss = x.pow(2.0f).sum();  // f(x) = Σ x_i²
loss.backward();               // computes ∂f/∂x = 2x
var grad = x.getGradient();    // ≈ [6.0, 8.0]
```

Gradients propagate backward from the output node to the leaf variables in topological order. The computation graph is a directed acyclic graph (DAG) of `RereDiffTensor` nodes (`RereDiffVector` is a thin proxy over a rank-1 tensor). `ThreadLocal` topological sorting supports concurrent backward passes.

### Forward-mode AD

```java
// Jacobian-vector product (dual-number propagation)
var tangent = AD.tangent(primal, tangentVec);

// Full Jacobian matrix (built from n JVP passes)
var J = AD.jacobian(fn, x);  // m×n Jacobian
```

### Higher-order Differentiation

Tape-of-tape architecture: call `grad()` on the result of `AD.grad()` to obtain derivatives of any order. Implementation relies on the `symbolicBackwardFn` field on each node.

## Quick Start

```java
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;

public class AutodiffQuickStart {
    public static void main(String[] args) {
        // Leaf variable x = [3.0, 4.0]
        IDiffVector x = AD.vector(new double[]{3.0, 4.0});

        // Scalar loss f(x) = Σ x_i²
        IDiffVector loss = x.pow(2.0f).sum();

        // Reverse-mode AD: propagate ∂f/∂x = 2x
        loss.backward();

        float[] grad = x.getGradient().getData();
        System.out.println("grad[0] = " + grad[0]); // ≈ 6.0
        System.out.println("grad[1] = " + grad[1]); // ≈ 8.0
    }
}
```

## AD Facade Method Reference

### Variable Factories

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.vector(float... data)` | `IDiffVector` | Leaf vector from raw float array |
| `AD.vector(double... data)` | `IDiffVector` | Leaf vector from raw double array (widened to float) |
| `AD.vector(IFloatVector data)` | `IDiffVector` | Leaf vector from `IFloatVector` (copy) |
| `AD.vector(float scalar)` | `IDiffVector` | Scalar leaf variable |
| `AD.zeros(int size)` | `IDiffVector` | Zero vector |
| `AD.ones(int size)` | `IDiffVector` | All-ones vector |
| `AD.matrix(double[][] data)` | `IDiffMatrix` | Leaf matrix from 2D array |
| `AD.matrix(IFloatMatrix data)` | `IDiffMatrix` | Leaf matrix from `IFloatMatrix` (copy) |
| `AD.matrixZeros(int rows, int cols)` | `IDiffMatrix` | Zero matrix |
| `AD.matrixOnes(int rows, int cols)` | `IDiffMatrix` | All-ones matrix |
| `AD.sparse(ISparseMatrix data)` | `IDiffSparseMatrix` | Sparse matrix leaf variable |
| `AD.complex(IComplexVector data)` | `IDiffComplex` | Complex vector leaf variable (Wirtinger derivatives) |
| `AD.diffFloat(float[] data)` | `IDiffVector` | FP32 forward + FP32 gradient accumulation (memory-saving float32 path) |
| `AD.diffFloat(IFloatVector data)` | `IDiffVector` | Mixed-precision vector from `IFloatVector` |
| `AD.constant(IFloatVector value)` | `IDiffVector` | Constant node (no gradient propagation) |
| `AD.constant(double scalar)` | `IDiffVector` | Scalar constant |
| `AD.reuseNode(IDiffVector leaf, float[] newData)` | `IDiffVector` | Update leaf data in place, avoiding graph rebuild |

### Custom Operations

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.op(CustomOp op, IDiffVector... inputs)` | `IDiffVector` | Apply a custom differentiable op (recommended) |
| `AD.registerGradient(String, Function<IFloatVector, IFloatVector[]>)` | `void` | Deprecated — use `CustomOp` instead |
| `AD.custom(String, Function<IDiffVector[], IDiffVector>, IDiffVector...)` | `IDiffVector` | Deprecated |
| `AD.unregisterGradient(String)` | `void` | Deprecated |

`CustomOp` is a self-contained abstract class that embeds its backward function directly in the graph node:

```java
var op = new CustomOp() {
    protected ForwardResult forward(IFloatVector[] rawInputs) { ... }
    protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) { ... }
};
var y = AD.op(op, x1, x2);
```

`TensorCustomOp` is similar but operates on `IFloatTensor` (with shape):

```java
var op = new TensorCustomOp() {
    protected ForwardResult forward(IFloatTensor[] rawInputs) { ... }
    protected IFloatTensor[] backward(IFloatTensor gradOutput, Object ctx) { ... }
};
var y = op.apply(t1, t2);  // returns IDiffTensor
```

### Higher-Order Gradients

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.grad(IDiffVector output, IDiffVector... inputs)` | `IDiffVector[]` | Symbolic gradient (tape-of-tape, returns differentiable nodes) |

### Operator Fusion

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.fuseTensor(IDiffTensor t)` | `TensorFusedOps` | Start an element-wise fusion chain (tensor-native, preferred) |
| `AD.fuseMatrix(IDiffMatrix x)` | `FusedMatrixOps` | Start an element-wise fusion chain (matrix) |
| `AD.elementwise(IDiffVector x, Function<IDiffVector, IDiffVector> fn)` | `IDiffVector` | Auto-fuse: trace and fuse if possible, fall back to eager otherwise |
| ~~`AD.fuse(IDiffVector x)`~~ | ~~`FusedOps`~~ | **Deprecated** — legacy vector chain kept for compatibility; use `AD.fuseTensor` |

`TensorFusedOps` supports chained calls terminated by `done()`: `AD.fuseTensor(t).exp().add(2).mul(2).done()`. Legacy `FusedOps` (via deprecated `AD.fuse`) supports chained calls ending in `compute()`: `AD.fuse(x).exp().add(y).mul(2).compute()`, with 36 `OpType` values: EXP, LOG, SQRT, SQUARE, SIGMOID, TANH, RELU, ABS, NEG, SIN, COS, TAN, GELU, ERF, RECIPROCAL, POW, ADD_C, SUB_C, MUL_C, DIV_C, RSUB_C, RDIV_C, CLAMP, ADD_V, SUB_V, MUL_V, DIV_V, MAX_V, MIN_V, LEAKY_RELU, ELU, SELU, SILU, MISH, SOFTPLUS, HARDTANH.

### Gradient Checkpointing

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.checkpoint(Function<IDiffVector, IDiffVector> fn, IDiffVector x)` | `IDiffVector` | Forward discards intermediate activations (only the segment input is kept); backward recomputes them |

### Neural ODE

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.odeint(Function<IDiffVector, IDiffVector> dynamics, IDiffVector z0, double t0, double t1, double dt)` | `IDiffVector` | RK4 forward integration + adjoint backward |

### Forward-Mode Methods

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.tangent(IDiffVector primal, IDiffVector tangent)` | `IDiffVector` | Seed forward-mode AD (JVP propagation) |
| `AD.jacobian(Function<IDiffVector, IDiffVector> fn, IDiffVector x)` | `IFloatMatrix` | Full Jacobian (via n JVP passes) |

### VJP (Vector-Jacobian Product)

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.vjp(Function<IDiffVector, IDiffVector> fn, IDiffVector x)` | `VjpResult` | Compute the VJP transform, returning a reusable `VjpFunction` |
| `AD.batchVjp(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs)` | `BatchVjpResult` | Batch VJP |

`VjpResult` contains `y` (forward output) and `vjpFn` (reusable VJP operator). `BatchVjpResult` contains `ys[]`, `vjpFns[]`, and provides `applyAll(g)`, `sumGradients(g)`, `meanGradients(g)` convenience methods.

### vmap (Automatic Batching)

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.vmap(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs)` | `IDiffVector[]` | Apply fn to each sample (independent graphs) |
| `AD.vmapSum(Function, List)` | `IDiffVector` | vmap + summed loss |
| `AD.vmapMean(Function, List)` | `IDiffVector` | vmap + mean loss |
| `AD.vmapT(Function<IDiffTensor, IDiffTensor>, List)` | `IDiffTensor[]` | Tensor version of vmap |
| `AD.vmapSumT(Function, List)` | `IDiffTensor` | Tensor vmap + sum |
| `AD.vmapMeanT(Function, List)` | `IDiffTensor` | Tensor vmap + mean |

### Graph Tools

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.render(IDiffVector root)` | `String` | Graphviz DOT visualization of the computation graph |
| `AD.render(IDiffMatrix root)` | `String` | Matrix computation graph in DOT format |
| `AD.dumpGraphJson(IDiffVector root)` | `String` | JSON debug export (inspection only; execution uses the binary YSGP protocol) |
| `AD.tryGpuExecute(IDiffVector root)` | `boolean` | Attempt GPU graph execution |
| `AD.optimize(IDiffVector x)` | `IDiffVector` | Graph optimization pass (constant folding: x+0→x, x×1→x, x×0→0, etc.) |
| `AD.graphStats(IDiffVector x)` | `GraphOptimizer.GraphStats` | Graph statistics: `totalNodes`, `leafNodes`, `nonLeafNodes`, `fusibleChains` |

### Gradient Checking

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.checkGradient(Function<IDiffVector, IDiffVector> lossFn, IDiffVector x, double tolerance)` | `boolean` | Central-difference gradient check (pass/fail) |
| `AD.checkGradientDetailed(Function<IDiffVector, IDiffVector> lossFn, IDiffVector x, double tolerance)` | `GradientCheckResult` | Detailed check report |

`GradientCheckResult` records: `passed`, `maxAbsoluteError`, `maxRelativeError`, `meanAbsoluteError`, `suspiciousIndices`, `analyticalGrad`, `numericalGrad`. Provides `toString()` for a one-line summary and `detailedReport()` for a per-element comparison.

### Optimizer Integration

| Method | Return type | Description |
|--------|-------------|-------------|
| `AD.optimize(IVector initX, Function<IDiffVector, IDiffVector> lossBuilder, IOptimizer optimizer)` | `OptResult` | One-liner: loss definition + autodiff + batch optimization |
| `AD.autogradOptimizer(IOnlineOptimizer base, BiFunction<IDiffVector, T, IDiffVector> lossBuilder)` | `IOnlineOptimizer` | Wrap an online optimizer to auto-compute gradients |
| `AD.onlineLearn(IVector initParams, List<T> data, BiFunction, IOnlineOptimizer, int epochs)` | `IVector` | Online learning + autodiff one-stop training loop |

## Mixed-Mode AD

`com.yishape.lab.math.autodiff.MixedMode` provides forward-over-reverse mixed-mode AD:

| Method | Return type | Description |
|--------|-------------|-------------|
| `MixedMode.hvp(Function<IDiffVector, IDiffVector> fn, IDiffVector x, IFloatVector v)` | `float[]` | Hessian-vector product: H·v (tape-of-tape) |
| `MixedMode.jvp(Function<IDiffVector, IDiffVector> fn, IDiffVector x, IFloatVector v)` | `float[]` | Jacobian-vector product: J·v (forward-mode AD) |
| `MixedMode.vjp(Function<IDiffVector, IDiffVector> fn, IDiffVector x, IFloatVector upstreamGradient)` | `float[]` | Vector-Jacobian product: J^T·g (via `AD.vjp()`) |
| `MixedMode.hessian(Function<IDiffVector, IDiffVector> fn, IDiffVector x)` | `IFloatMatrix` | Full Hessian (n HVP calls; practical only for n < 100) |
| `MixedMode.jacobianFull(Function<IDiffVector, IDiffVector> fn, IDiffVector x)` | `IFloatMatrix` | Full Jacobian (n JVP calls; practical only for n < 100) |

## IDiffVector Interface

```java
// === Core AD methods ===
v.backward()                                  // backpropagate (unit initial gradient)
v.backward(IFloatVector initialGradient)      // backpropagate (custom upstream gradient)
v.zeroGradient()                              // zero accumulated gradients
v.getValue() → IFloatVector                   // forward value
v.getGradient() → IFloatVector                // accumulated gradient (null if not yet computed)
v.isLeaf() → boolean                          // leaf node?
v.grad() → IDiffVector                        // gradient as a differentiable node (tape-of-tape)
v.copy() → IDiffVector                        // deep copy

// === Element-wise binary ops (differentiable variables) ===
v.add(IDiffVector other) / v.sub(other) / v.mul(other) / v.div(other)

// === Scalar ops ===
v.add(float scalar) / v.sub(float scalar) / v.mul(float scalar) / v.div(float scalar)
v.rsub(float scalar)         // scalar - v (reverse subtraction)
v.rdiv(float scalar)         // scalar / v (reverse division)

// === Element-wise unary ops ===
v.neg() / v.exp() / v.log() / v.sqrt() / v.square() / v.abs()
v.sin() / v.cos() / v.tan() / v.tanh() / v.sigmoid() / v.relu()
v.pow(float n)

// === Advanced activations ===
v.softmax()                   // Softmax
v.logSoftmax()                // Log-Softmax (numerically stable)
v.gelu()                      // Gaussian Error Linear Unit
v.leakyRelu(float alpha)      // Leaky ReLU
v.elu(float alpha)            // Exponential Linear Unit
v.selu()                      // Scaled ELU
v.silu()                      // Sigmoid Linear Unit (Swish)
v.mish()                      // Mish activation
v.softplus(float beta)        // Softplus: log(1+exp(beta*x))/beta
v.hardtanh(float minVal, float maxVal)  // Hard Tanh
v.clamp(float min, float max)           // Clamp / clip
v.dropout(float p)            // Dropout (randomly zero elements during training)

// === Fused layer normalization ===
v.layerNorm(IDiffVector gamma, IDiffVector beta, float eps)

// === Vector ops ===
v.dot(IDiffVector other) → IDiffVector     // dot product
v.broadcast(int n) → IDiffVector           // broadcast scalar to length n
v.slice(int start, int end) → IDiffVector  // differentiable slice

// === Reductions ===
v.sum() → IDiffVector                      // sum reduction (with pattern fusion: square().sum(), exp().sum(), etc.)
v.mean() → IDiffVector                     // mean reduction (with square().mean() fusion)

// === In-place ops (leaf variables only) ===
v.addInPlace(IDiffVector other)            // in-place addition
v.mulInPlace(float scalar)                 // in-place scalar multiplication
v.divideInPlace(double alpha)              // in-place division
```

## IDiffMatrix Interface

```java
// === Core AD methods ===
M.backward() / M.backward(IFloatMatrix initialGradient)
M.zeroGradient() / M.getValue() / M.getGradient() / M.isLeaf() / M.grad()

// === Matrix multiplication ===
M.matmul(IDiffMatrix other) → IDiffMatrix  // matrix-matrix multiply
M.matmul(IDiffVector v) → IDiffVector      // matrix-vector multiply

// === Shape ops ===
M.transpose() → IDiffMatrix                // transpose
M.flatten() → IDiffVector                  // flatten to vector
M.reshape(int rows, int cols) → IDiffMatrix // reshape

// === Element-wise ops (differentiable matrices) ===
M.add(IDiffMatrix) / M.sub(IDiffMatrix) / M.mul(IDiffMatrix) / M.div(IDiffMatrix)

// === Scalar ops ===
M.add(double) / M.sub(double) / M.mul(double) / M.div(double)
M.rsub(double) / M.rdiv(double)

// === Element-wise unary ops ===
M.neg() / M.pow(double n)
M.exp() / M.log() / M.sigmoid() / M.relu() / M.tanh() / M.sqrt() / M.square() / M.abs()

// === Reductions ===
M.sum() → IDiffMatrix                      // full-matrix sum (with pattern fusion)
M.mean() → IDiffMatrix                     // full-matrix mean
M.sum(int axis) → IDiffVector              // sum along axis (axis=0: columns, axis=1: rows)
M.max(int axis) → IDiffVector              // max along axis

// === Broadcast ops ===
M.sub(IDiffVector vec, int axis) → IDiffMatrix  // broadcast subtraction along axis (e.g. bias)
M.div(IDiffVector vec, int axis) → IDiffMatrix  // broadcast division along axis

// === Fused loss ===
M.softmaxCrossEntropy(IDiffMatrix oneHotLabels) → IDiffVector  // fused Softmax + cross-entropy (numerically stable)

// === In-place ops (leaf variables only) ===
M.addInPlace(IDiffMatrix) / M.mulInPlace(double)
```

## IDiffSparseMatrix Interface

```java
// === Core AD methods ===
A.backward() / A.backward(ISparseMatrix initialGradient)
A.zeroGradient() / A.getValue() / A.getGradient() / A.isLeaf() / A.grad()

// === Sparse ops ===
A.matmul(IDiffVector v) → IDiffVector      // sparse @ dense vector (core operation)
A.add(IDiffSparseMatrix other)             // element-wise addition
A.mul(double scalar)                       // scalar multiplication
A.transpose()                              // transpose

// === Reductions ===
A.sum() → IDiffVector                      // sum reduction
A.mean() → IDiffVector                     // mean reduction
```

## IDiffComplex Interface

```java
// === Core AD methods ===
z.backward() / z.backward(IComplexVector initialGradient)
z.zeroGradient() / z.getValue() / z.getGradient() / z.isLeaf() / z.grad()

// === Complex ops ===
z.add(IDiffComplex) / z.sub(IDiffComplex) / z.mul(IDiffComplex) / z.div(IDiffComplex)
z.scale(Complex scalar)                    // scalar multiplication
z.conjugate()                              // conjugate

// === Element-wise math ops ===
z.exp() / z.log() / z.sin() / z.cos() / z.tan()
z.tanh() / z.sigmoid() / z.relu()
z.abs() / z.sqrt() / z.square() / z.neg() / z.pow(double n)

// === Reductions and inner product ===
z.sum() → IDiffComplex                          // sum
z.innerProduct(IDiffComplex other) → IDiffComplex  // inner product
```

Wirtinger derivatives are handled automatically: `∂f/∂z = (∂f/∂x - i·∂f/∂y)/2`. Conjugate-symmetric backward rules apply (e.g. `mul` backward uses `conjugate()`).

## IDiffTensor Interface

A differentiable tensor combining an `IDiffVector` (flat values) with an `IFloatTensor` (shape metadata). All AD operations delegate to the underlying flat vector.

```java
// === Core AD methods ===
t.backward() / t.backward(IFloatTensor gradient)
t.zeroGradient() / t.requiresGrad() / t.setRequiresGrad(boolean)
t.detach() → IDiffTensor                    // detach from the computation graph
t.grad() → IFloatTensor                     // gradient
t.flattenGrad() → IDiffVector               // flat gradient (for optimizers)
t.flattenValue() → IDiffVector              // flat value (for optimizers)

// === Factory methods ===
IDiffTensor.fromDiffVector(IDiffVector vec, int... shape)
IDiffTensor.fromTensor(IFloatTensor tensor, boolean requiresGrad)

// === Shape / view ops (share the underlying vector) ===
t.reshape(int...) / t.permute(int...) / t.transpose(int, int)
t.squeeze(int... dims) / t.unsqueeze(int dim)
t.slice(int dim, long start, long end) / t.narrow(int dim, long start, long length)
t.select(int dim, long index)
t.expand(int...) / t.flatten(int startDim, int endDim) / t.contiguous() / t.tile(int...) / t.broadcastTo(int...)

// === Element-wise ops (all differentiable) ===
t.add(IFloatTensor) / t.sub / t.mul / t.div
t.add(float) / t.sub(float) / t.mul(float) / t.div(float)
t.neg() / t.abs() / t.sqrt() / t.exp() / t.log()
t.sin() / t.cos() / t.tan()
t.tanh() / t.silu() / t.gelu() / t.softplus(float)
t.mish() / t.elu(float) / t.leakyRelu(float) / t.selu() / t.hardtanh(float, float)
t.sigmoid() / t.relu() / t.square() / t.pow(float) / t.clamp(float, float)
t.dropout(float p)

// === Softmax ===
t.softmax(int dim)                         // softmax along dimension (numerically stable)
t.logSoftmax(int dim)                      // Log-Softmax

// === Reductions (differentiable; dim + keepdim) ===
t.sum(int dim, boolean keepdim) / t.mean(int dim, boolean keepdim)
t.max(int dim, boolean keepdim) / t.min(int dim, boolean keepdim)
t.prod(int dim, boolean keepdim)
t.cumsum(int dim) / t.cumprod(int dim)
t.argmax(int dim) / t.argmin(int dim)
t.std(int dim, boolean keepdim) / t.var(int dim, boolean keepdim)

// === Non-differentiable scalar reductions (return float) ===
t.sumAll() / t.meanAll() / t.maxAll() / t.minAll() / t.prodAll()

// === Linear algebra ===
t.mmul(IFloatTensor other) → IDiffTensor  // 2D matrix multiply (differentiable)
t.bmm(IFloatTensor other) → IDiffTensor   // 3D batched matrix multiply (differentiable)

// === Concatenation ===
t.cat(int dim, IFloatTensor... others) → IDiffTensor  // concatenate along dimension (differentiable)

// === In-place ops ===
t.add_(IFloatTensor) / t.sub_ / t.mul_ / t.div_
t.fill_(float) / t.copy_(IFloatTensor)
```

The following ops build differentiable nodes when their inputs require grad and propagate gradients normally: `gather`, `scatter`, `scatterAdd`, `where`, `topk`, `pad`, `unfold`, `maskedSelect`, `maskedFill`, `stack`, `normalize`, `einsum`. Only `nonzero` returns a non-differentiable result (it unconditionally detaches, because its output shape depends on the data).

## Integration with Optimizers

`AD.optimize()` supports all batch optimizers (`Opts.lbfgs()`, `Opts.conjugateGradient()`, `Opts.dfp()`, `Opts.steepestDescent()`) and online optimizers (via `AD.autogradOptimizer()` / `AD.onlineLearn()` wrapping `Opts.onlineAdam()`, `Opts.onlineSGD()`, etc.).

## Performance Characteristics

- **Pattern fusion**: `square().sum()`, `exp().sum()`, `pow(N).sum()`, `mul(x).sum()`, `square().mean()` are automatically detected and fused into a single backward node in `RereDiffVector`/`RereDiffMatrix` `sum()`/`mean()`
- **Element-wise fusion**: `AD.fuseTensor()` chains element-wise ops and materializes them as one fused graph node (legacy `AD.fuse`/`FusedOps` is deprecated — it runs a SIMD-interpreter chain, not a JIT single kernel)
- **Auto-fusion**: `AD.elementwise()` traces operations, fuses when possible, and falls back to eager otherwise
- **Mixed precision**: `AD.diffFloat()` provides FP32 forward + FP32 gradient accumulation, a memory-saving float32 path for memory-constrained scenarios
- **Checkpointing**: `AD.checkpoint()` trades recomputation for memory — forward discards intermediate activations (only the segment input is kept), and backward recomputes them
- **Native graph execution**: `AD.tryGpuExecute()` sends the computation graph over the binary YSGP protocol to the Rust GPU executor (`GpuGraphExecutor`) and returns a `boolean`; it does not fall back on its own. On `false`, run `root.backward()` for the CPU path, or use `AD.backwardWithNativeFallback()` which applies the GPU → CPU chain automatically. Debug export via `AD.dumpGraphJson()` (JSON is inspection-only; execution uses the binary path)
- **Concurrency safety**: `ThreadLocal` topological sorting supports multi-threaded backward passes

---

**Autodiff** — stop writing gradients by hand; let differentiation take care of itself!

## Examples

Runnable end-to-end programs live in
[Autodiff-Examples](examples/Autodiff-Examples.md).

## See Also

- [Optimization-Algorithms](Optimization-Algorithms.md) — `AD.optimize()` and online learning integration
- [Machine-Learning](Machine-Learning.md) — training loops that use AD internally
- [Complex-Operations](Complex-Operations.md) — `AD.complex` and Wirtinger gradients
- [Sparse-Operations](Sparse-Operations.md) — `AD.sparse` and sparse gradients
- [Autodiff-Examples](examples/Autodiff-Examples.md) — runnable end-to-end programs
