package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.vjp.BatchVjpResult;
import com.yishape.lab.math.autodiff.vjp.VjpFunction;
import com.yishape.lab.math.autodiff.vjp.VjpResult;
import com.yishape.lab.math.autodiff.vmap.VMapTransform;
import com.yishape.lab.util.Messages;
import com.yishape.lab.util.YishapeLogger;
import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;
import java.util.function.Consumer;
import java.util.function.Function;

import com.yishape.lab.math.linalg.IDoubleMatrix;
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.optimize.IGradientFunction;
import com.yishape.lab.math.optimize.IOnlineOptimizer;
import com.yishape.lab.math.optimize.IOptimizer;
import com.yishape.lab.math.optimize.IObjectiveFunction;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.autodiff.impl.CheckpointVariable;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.linalg.sparse.ISparseMatrix;
import com.yishape.lab.math.linalg.complex.IComplexMatrix.IComplexVector;
import com.yishape.lab.math.autodiff.impl.FloatDiffTensor;
import com.yishape.lab.math.autodiff.impl.FloatDiffVector;
import com.yishape.lab.math.autodiff.impl.FusedMatrixOps;
import com.yishape.lab.math.autodiff.impl.FusedOps;
import com.yishape.lab.math.autodiff.impl.FusedReductionOps;
import com.yishape.lab.math.autodiff.impl.ODEDiffVector;
import com.yishape.lab.math.autodiff.impl.TensorFusedOps;
import com.yishape.lab.math.autodiff.impl.TensorFusedReductionOps;
import com.yishape.lab.math.autodiff.graph.GraphExporter;
import com.yishape.lab.math.autodiff.graph.GraphOptimizer;
import com.yishape.lab.math.autodiff.graph.TensorGraphExporter;
import com.yishape.lab.math.autodiff.graph.TensorGraphOptimizer;
import com.yishape.lab.math.autodiff.graph.GpuGraphExecutor;
import com.yishape.lab.math.autodiff.graph.GraphRenderer;
import com.yishape.lab.math.autodiff.impl.RereDiffComplex;
import com.yishape.lab.math.autodiff.impl.RereDiffMatrix;
import com.yishape.lab.math.autodiff.impl.RereDiffSparseMatrix;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.autodiff.impl.TangentDiffVector;
import com.yishape.lab.math.autodiff.impl.TracerDiffVector;
import com.yishape.lab.math.autodiff.vjp.VjpFunctionImpl;
import com.yishape.lab.math.autodiff.IDiffComplex;
import com.yishape.lab.math.autodiff.IDiffSparseMatrix;

/**
 * Automatic differentiation facade.
 * 自动微分门面类。
 *
 * <p>Provides factory methods for differentiable variables (vector, matrix, sparse, complex),
 * reverse-mode and forward-mode AD, Neural ODE integration, gradient checkpointing,
 * operator fusion, computation-graph tools, gradient checking, and optimizer integration.
 *
 * <p>提供可微变量（向量、矩阵、稀疏、复数）工厂、反向/正向模式自动微分、Neural ODE 积分、
 * 梯度检查点、算子融合、计算图工具、梯度校验以及与优化器的集成。</p>
 *
 * <p>Typical usage: {@code var loss = x.pow(2).sum(); loss.backward(); var grad = x.getGradient();}</p>
 *
 * @author lteb2
 * @see IDiffVector
 * @see IDiffMatrix
 */
public class AD {

    private static final YishapeLogger log = YishapeLogger.getLogger(AD.class);

    private AD() {
    }

    // ==================== Debug mode ====================

    /**
     * Thread-local debug flag. When enabled, AD operations perform extra
     * safety checks and emit warnings for common mistakes:
     * <ul>
     *   <li>{@link #vector(double...)} logs a warning with stack trace —
     *       helps catch accidental leaf-node creation inside
     *       {@code Module.forward()}</li>
     *   <li>{@code RereDiffTensor.reshape()} logs when it takes the
     *       non-contiguous path (potential performance regression)</li>
     * </ul>
     */
    private static final ThreadLocal<Boolean> DEBUG_MODE = ThreadLocal.withInitial(() -> false);

    /** Enable or disable debug mode for the current thread. */
    public static void setDebugMode(boolean enabled) {
        DEBUG_MODE.set(enabled);
    }

    /** Check whether debug mode is enabled for the current thread. */
    public static boolean isDebugMode() {
        return DEBUG_MODE.get();
    }

    // ---- vector factories ----

    /**
     * Creates a leaf differentiable vector from a raw array. / 从原始数组创建叶子可微向量。
     *
     * <p><b>⚠️ DO NOT USE INSIDE {@code Module.forward()}.</b>
     * This creates a leaf node with no backward connection to upstream
     * computation. If used in the middle of a forward pass (e.g., to create
     * a temporary tensor from raw data), it <b>breaks the gradient chain</b>
     * — upstream parameters will receive zero gradients.</p>
     *
     * <p><b>Valid uses:</b> initial hidden state (h/c in RNN), initial KV cache,
     * standalone numerical experiments. <b>Invalid:</b> converting intermediate
     * results back to differentiable form (use tensor-level ops instead).</p>
     */
    public static IDiffVector vector(float... data) {
        return new RereDiffVector(data);
    }

    public static IDiffVector vector(double... data) {
        if (DEBUG_MODE.get()) {
            // Emit stack trace to help identify leaf-node creation inside Module.forward().
            // Filtered to show only caller frames (skip AD.<clinit>/<init> noise).
            StackTraceElement[] trace = Thread.currentThread().getStackTrace();
            int callerIdx = 0;
            for (int i = 0; i < trace.length; i++) {
                String cn = trace[i].getClassName();
                if (!cn.startsWith("com.yishape.lab.math.autodiff.AD")
                    && !cn.startsWith("java.lang.Thread")) {
                    callerIdx = i;
                    break;
                }
            }
            if (log.isDebugEnabled()) {
                log.debug("AD.vector() called at {}", trace[callerIdx]);
                if (callerIdx + 2 < trace.length) {
                    log.debug("           from {}", trace[callerIdx + 1]);
                }
            }
        }
        return new RereDiffVector(data);
    }

    /**
     * Reuses an existing leaf node by updating its data in-place.
     * Avoids recreating the computation graph node.
     * Only valid on leaf nodes created by {@link #vector(double[])}.
     */
    public static IDiffVector reuseNode(IDiffVector leaf, float[] newData) {
        if (!(leaf instanceof RereDiffVector rdv)) {
            throw new IllegalArgumentException(
                "reuseNode requires RereDiffVector, got: " + leaf.getClass().getSimpleName());
        }
        rdv.updateData(newData);
        return leaf;
    }

    /**
     * Refresh a tensor leaf's forward data in place, reusing the same leaf object. The
     * tensor-leaf counterpart to {@link #reuseNode(IDiffVector, double[])}: keeps the
     * {@code RereDiffTensor} identity stable across steps so retained refs (Phase 6.6a
     * graph traces) re-read current data at serialize time instead of going stale.
     *
     * @param leaf    a tensor leaf created by {@link #leafTensor(double[], int...)}
     * @param newData the current forward data (length must match the leaf's total size,
     *                unless the leaf's shape changed — then the leaf is rebuilt)
     */
    public static IDiffTensor refreshLeafTensor(IDiffTensor leaf, float[] newData) {
        if (!(leaf instanceof com.yishape.lab.math.autodiff.impl.RereDiffTensor rt)) {
            throw new IllegalArgumentException(
                "refreshLeafTensor requires RereDiffTensor, got: " + leaf.getClass().getSimpleName());
        }
        rt.refreshLeafData(newData);
        return leaf;
    }

    public static IDiffVector vector(IFloatVector data) {
        IFloatVector copy = data.copy();
        return new RereDiffVector(copy.getData());
    }

    public static IDiffVector vector(float scalar) {
        return new RereDiffVector(new float[]{scalar});
    }

    public static IDiffVector zeros(int size) {
        return new RereDiffVector(new float[size]);
    }

    public static IDiffVector ones(int size) {
        float[] ones = new float[size];
        java.util.Arrays.fill(ones, 1.0f);
        return new RereDiffVector(ones);
    }

    // ---- tensor factories (float-native, tensor-first) ----

    /** Create a differentiable tensor leaf from float[] data (preferred for f32 training). */
    public static IDiffTensor tensor(float[] data, int... shape) {
        return new RereDiffTensor(data.clone(), shape);
    }

    /** @deprecated Use {@link #tensor(float[], int...)} for f32 training. */
    @Deprecated
    public static IDiffTensor tensor(double[] data, int... shape) {
        float[] fData = new float[data.length];
        for (int i = 0; i < data.length; i++) fData[i] = (float) data[i];
        return new RereDiffTensor(fData, shape);
    }

    /** Create a tensor-native differentiable leaf from float[] data (preferred for f32 training). */
    public static IDiffTensor leafTensor(float[] data, int... shape) {
        return new RereDiffTensor(data.clone(), shape);
    }

    /** @deprecated Use {@link #leafTensor(float[], int...)} for f32 training. */
    @Deprecated
    public static IDiffTensor leafTensor(double[] data, int... shape) {
        float[] fData = new float[data.length];
        for (int i = 0; i < data.length; i++) fData[i] = (float) data[i];
        return new RereDiffTensor(fData, shape);
    }

    /** Create a tensor-native constant (non-differentiable) from float[] data. */
    public static IDiffTensor constantTensor(float[] data, int... shape) {
        RereDiffTensor t = new RereDiffTensor(data.clone(), shape);
        t.setRequiresGrad(false);
        return t;
    }

    /** @deprecated Use {@link #constantTensor(float[], int...)} for f32 training. */
    @Deprecated
    public static IDiffTensor constantTensor(double[] data, int... shape) {
        float[] fData = new float[data.length];
        for (int i = 0; i < data.length; i++) fData[i] = (float) data[i];
        RereDiffTensor t = new RereDiffTensor(fData, shape);
        t.setRequiresGrad(false);
        return t;
    }

    /** Create a zero-filled differentiable tensor (tensor-first, no vector bridge). */
    public static IDiffTensor zerosTensor(int... shape) {
        long total = 1;
        for (int s : shape) total *= s;
        return new RereDiffTensor(new float[Math.toIntExact(total)], shape);
    }

    /** Create an all-ones differentiable tensor (tensor-first, no vector bridge). */
    public static IDiffTensor onesTensor(int... shape) {
        long total = 1;
        for (int s : shape) total *= s;
        float[] data = new float[Math.toIntExact(total)];
        java.util.Arrays.fill(data, 1.0f);
        return new RereDiffTensor(data, shape);
    }

    /** Create a constant-fill differentiable tensor (tensor-first, no vector bridge). */
    public static IDiffTensor fullTensor(float value, int... shape) {
        long total = 1;
        for (int s : shape) total *= s;
        float[] data = new float[Math.toIntExact(total)];
        java.util.Arrays.fill(data, value);
        return new RereDiffTensor(data, shape);
    }

    public static IDiffVector arange(double start, double end, double step) {
        int n = (int) Math.ceil((end - start) / step);
        float[] data = new float[Math.max(n, 0)];
        for (int i = 0; i < data.length; i++) data[i] = (float)(start + i * step);
        return vector(data);
    }

    public static IDiffVector arange(double start, double end) {
        return arange(start, end, 1.0);
    }

    public static IDiffVector arange(int end) {
        return arange(0, end, 1.0);
    }

    public static IDiffTensor eye(int n) {
        float[] data = new float[(int)((long) n * n)];  // cast to long to avoid int overflow for n > 46340
        for (int i = 0; i < n; i++) data[i * n + i] = 1.0f;
        return new RereDiffTensor(data, n, n);
    }

    // ---- matrix factories ----

    public static IDiffMatrix matrix(double[][] data) {
        float[][] fdata = new float[data.length][];
        for (int i = 0; i < data.length; i++) {
            fdata[i] = new float[data[i].length];
            for (int j = 0; j < data[i].length; j++) {
                fdata[i][j] = (float) data[i][j];
            }
        }
        return new RereDiffMatrix(IFloatMatrix.of(fdata));
    }

    public static IDiffMatrix matrix(IFloatMatrix data) {
        return new RereDiffMatrix(data.copy());
    }

    public static IDiffMatrix matrixZeros(int rows, int cols) {
        return new RereDiffMatrix(IFloatMatrix.zeros(rows, cols));
    }

    public static IDiffMatrix matrixOnes(int rows, int cols) {
        return new RereDiffMatrix(IFloatMatrix.ones(rows, cols));
    }

    // ---- sparse factories ----

    public static IDiffSparseMatrix sparse(ISparseMatrix data) {
        return new RereDiffSparseMatrix(data);
    }

    // ---- complex factories ----

    public static IDiffComplex complex(IComplexVector data) {
        return new RereDiffComplex(data);
    }

    // ---- mixed-precision factories ----

    public static IDiffVector diffFloat(float[] data) {
        return new FloatDiffVector(data);
    }

    public static IDiffVector diffFloat(IFloatVector data) {
        return new FloatDiffVector(data);
    }

    public static IDiffTensor diffFloatTensor(float[] data, int... shape) {
        return new FloatDiffTensor(data, shape);
    }

    // ---- autocast (AMP) ----

    /**
     * Enter automatic mixed precision (AMP) context.
     *
     * <p>Within the autocast block, tensor operations automatically use FP32
     * precision where supported. Gradient accumulation remains FP64.</p>
     *
     * <pre>{@code
     *   try (AutocastContext ctx = AD.autocast()) {
     *       IDiffTensor loss = model.forward(x);
     *       loss.backward();
     *       // optimizer.step() after ctx.close()
     *   }
     * }</pre>
     *
     * @return AutoCloseable context; closes to exit AMP
     */
    public static com.yishape.lab.math.autodiff.support.AutocastContext autocast() {
        return new com.yishape.lab.math.autodiff.support.AutocastContext();
    }

    // ---- constant factories (for tape-of-tape) ----

    public static IDiffVector constant(IFloatVector value) {
        IFloatVector copy = value.copy();
        // NOTE: returns a leaf variable with requiresGrad=true intentionally.
        // This is correct for tape-of-tape higher-order AD where constants carry
        // forward values through symbolic backward functions without introducing
        // spurious gradient paths to original variables.
        // opTag="constant" is set so GraphOptimizer can distinguish true constants
        // from trainable variables (both have requiresGrad=true and isLeaf=true).
        RereDiffVector v = new RereDiffVector(copy.getData());
        v.tensor.setOpTag("constant");
        return v;
    }

    public static IDiffVector constant(double scalar) {
        RereDiffVector v = new RereDiffVector(new float[]{(float) scalar});
        v.tensor.setOpTag("constant");
        return v;
    }

    // ---- tape-of-tape higher-order differentiation ----

    /**
     * Symbolic gradient of {@code output} w.r.t. {@code inputs} (returns differentiable nodes).
     * 对 {@code inputs} 求 {@code output} 的符号梯度（返回可微节点，用于高阶微分）。
     */
    public static IDiffVector[] grad(IDiffVector output, IDiffVector... inputs) {
        return RereDiffVector.grad(output, inputs);
    }

    /**
     * Higher-order gradient computation on tensor graph.
     * Computes gradients of {@code output} w.r.t. each {@code input} using the
     * symbolic backward functions stored on each tensor node.
     * The returned gradients are themselves differentiable tensors,
     * enabling second-order computations like Hessian-vector products.
     */
    public static IDiffTensor[] grad(IDiffTensor output, IDiffTensor... inputs) {
        RereDiffTensor out = (RereDiffTensor) output;
        List<RereDiffTensor> order = new ArrayList<>();
        java.util.HashSet<RereDiffTensor> visited = new java.util.HashSet<>();
        out.buildTopo(order, visited);

        // Create differentiable seed gradient (ones)
        int seedN = (int) out.value().totalSize();
        float[] onesData = new float[seedN];
        java.util.Arrays.fill(onesData, 1.0f);
        RereDiffTensor seedGrad = new RereDiffTensor(onesData, out.shape());
        seedGrad.setRequiresGrad(true);

        java.util.Map<RereDiffTensor, IDiffTensor> nodeGrads = new java.util.HashMap<>();
        nodeGrads.put(out, seedGrad);

        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor node = order.get(i);
            IDiffTensor nodeGrad = nodeGrads.get(node);
            if (nodeGrad != null && node.symbolicBackwardFn() != null) {
                IDiffTensor[] localGrads = node.symbolicBackwardFn().apply(nodeGrad);
                List<RereDiffTensor> nodeInputs = node.inputs();
                if (nodeInputs != null) {
                    for (int j = 0; j < nodeInputs.size() && j < localGrads.length; j++) {
                    RereDiffTensor inputNode = nodeInputs.get(j);
                    IDiffTensor existing = nodeGrads.get(inputNode);
                    if (existing == null) {
                        nodeGrads.put(inputNode, localGrads[j]);
                    } else {
                        nodeGrads.put(inputNode, existing.add(localGrads[j]));
                    }
                }
            }
            }
        }

        @SuppressWarnings("unchecked")
        IDiffTensor[] result = new IDiffTensor[inputs.length];
        for (int k = 0; k < inputs.length; k++) {
            RereDiffTensor in = (RereDiffTensor) inputs[k];
            IDiffTensor g = nodeGrads.get(in);
            result[k] = g != null ? g : new RereDiffTensor(
                new float[(int) in.value().totalSize()], in.shape()).fill_(0);
        }
        return result;
    }

    // ---- operator fusion ----

    /**
     * Starts a fused element-wise op chain on vector {@code x}.
     * 在向量 {@code x} 上构建融合逐元素算子链。
     *
     * @deprecated Use {@link #fuseTensor(IDiffTensor)} for tensor-native fused chains.
     * {@code FusedOps} is retained for compatibility only: it evaluates the chain as a
     * SIMD-interpreter sequence, not a JIT-compiled single kernel.
     */
    @Deprecated
    public static FusedOps fuse(IDiffVector x) {
        return new FusedOps(x);
    }

    /**
     * Starts a fused element-wise op chain on tensor {@code t}.
     * Returns a {@link TensorFusedOps} that chains operations on a single buffer
     * and creates one fused graph node at {@link com.yishape.lab.math.autodiff.impl.TensorFusedOps#done()}.
     */
    public static TensorFusedOps fuseTensor(IDiffTensor t) {
        if (!(t instanceof com.yishape.lab.math.autodiff.impl.RereDiffTensor rt)) {
            throw new IllegalArgumentException("fuseTensor requires RereDiffTensor, got " + t.getClass().getSimpleName());
        }
        return new TensorFusedOps(rt);
    }

    /**
     * Starts a fused element-wise + reduction op chain on vector {@code x}.
     * The chain may include element-wise ops followed by a reduction terminator
     * (softmax, normalize, layerNorm, sum, mean). Ops run as a chained
     * SIMD-interpreter sequence over one buffer (not a JIT single kernel).
     *
     * <pre>{@code
     *   IDiffVector y = AD.fuseReduce(x).exp().relu().softmax();
     * }</pre>
     */
    public static FusedReductionOps fuseReduce(IDiffVector x) {
        return new FusedReductionOps((RereDiffVector) x);
    }

    /**
     * Starts a fused element-wise + reduction op chain on tensor {@code t}.
     * The chain may include element-wise ops followed by an N-D reduction terminator
     * (softmax, sum, mean over a specific dimension or all elements).
     * Ops are materialized as one fused graph node at done().
     *
     * <pre>{@code
     *   IDiffTensor y = AD.fuseReduceTensor(t).exp().relu().sum(dim);
     * }</pre>
     */
    public static TensorFusedReductionOps fuseReduceTensor(IDiffTensor t) {
        com.yishape.lab.math.autodiff.impl.RereDiffTensor rt;
        if (t instanceof com.yishape.lab.math.autodiff.impl.RereDiffTensor r) {
            rt = r;
        } else if (t instanceof com.yishape.lab.math.autodiff.impl.ConstantDiffTensor ct) {
            // Wrap constant data in a non-differentiable RereDiffTensor leaf.
            // The fused chain computes eagerly on the data; buildFusedNode()
            // detects !requiresGrad and returns a ConstantDiffTensor directly.
            rt = new com.yishape.lab.math.autodiff.impl.RereDiffTensor(
                t.toFloatArray(), t.shape());
            rt.setRequiresGrad(false);
        } else {
            throw new IllegalArgumentException(
                "fuseReduceTensor requires RereDiffTensor or ConstantDiffTensor, got "
                + t.getClass().getSimpleName());
        }
        return new TensorFusedReductionOps(rt);
    }

    public static FusedMatrixOps fuseMatrix(IDiffMatrix x) {
        return new FusedMatrixOps(x);
    }

    // ---- auto-fusion ----

    /**
     * Tries to fuse element-wise ops inside {@code fn}; falls back to eager evaluation if not fusible.
     * 尝试融合 {@code fn} 内逐元素运算；不可融合时回退为逐算子求值。
     */
    public static IDiffVector elementwise(IDiffVector x, Function<IDiffVector, IDiffVector> fn) {
        RereDiffVector rx;
        if (x instanceof RereDiffVector r) {
            rx = r;
        } else {
            // Unwrap any non-Rere IDiffVector to its underlying tensor
            rx = RereDiffVector.resolveToRere(x);
        }
        TracerDiffVector tracer = new TracerDiffVector(rx);
        try {
            fn.apply(tracer);
            if (tracer.isFusible()) {
                return tracer.buildFused();
            }
        } catch (RuntimeException e) {
            // MED-8: do not swallow silently — a real bug (NPE/shape error) hiding here
            // is indistinguishable from "op not fusible". Warn, then fall back.
            // NOTE: the fallback below re-invokes fn; fn must be side-effect-free.
            log.warn("AD.elementwise: fusion attempt threw ({}), falling back to non-fused path — "
                + "if fn has side effects (BN EMA/dropout RNG) they will run twice", e.toString());
        }
        return fn.apply(x);
    }

    // ---- custom gradient registration ----

    /**
     * @deprecated Use {@link CustomOp} and {@link #op(CustomOp, IDiffVector...)} instead.
     *             CustomOp embeds the backward function and auto-manages lifecycle, preventing
     *             registry-based memory leaks.
     */
    @Deprecated
    public static void registerGradient(String name,
            java.util.function.Function<IFloatVector, IFloatVector[]> backwardFn) {
        CustomGradientRegistry.register(name, backwardFn);
    }

    /**
     * @deprecated Use {@link CustomOp} and {@link #op(CustomOp, IDiffVector...)} instead.
     */
    @Deprecated
    public static void unregisterGradient(String name) {
        CustomGradientRegistry.unregister(name);
    }

    /**
     * @deprecated Use {@link CustomOp} and {@link #op(CustomOp, IDiffVector...)} instead.
     *             CustomOp eliminates the need for manual nodeId management and forward-data caching.
     */
    @Deprecated
    public static IDiffVector custom(String name,
            java.util.function.Function<IDiffVector[], IDiffVector> forwardFn, IDiffVector... inputs) {
        java.util.function.Function<IFloatVector, IFloatVector[]> gradFn = CustomGradientRegistry.get(name);
        if (gradFn == null) {
            throw new IllegalArgumentException(
                "No gradient registered for '" + name + "'. Call AD.registerGradient() first.");
        }
        // Resolve inputs and run forward
        RereDiffVector[] rvInputs = new RereDiffVector[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            rvInputs[i] = RereDiffVector.resolveToRere(inputs[i]);
        }
        IDiffVector result = forwardFn.apply(inputs);
        RereDiffVector rvResult = RereDiffVector.resolveToRere(result);
        float[] outputData = rvResult.getValue().getData();
        int n = outputData.length;
        // Build tensor-native graph node with gradient from CustomGradientRegistry
        List<RereDiffTensor> tensorInputs = new ArrayList<>();
        for (RereDiffVector rv : rvInputs) tensorInputs.add(rv.tensor);
        Consumer<RereDiffTensor> tensorBackwardFn = (self) -> {
            IFloatVector[] grads = gradFn.apply(IFloatVector.of(self.gradData()));
            // H12: fail loudly on short/mismatched gradient arrays.
            if (grads == null || grads.length != tensorInputs.size()) {
                throw new IllegalStateException("AD.custom '" + name + "' backward returned "
                        + (grads == null ? 0 : grads.length) + " gradient(s) for " + tensorInputs.size()
                        + " input(s) — must match exactly.");
            }
            for (int j = 0; j < tensorInputs.size(); j++) {
                if (grads[j] != null) {
                    tensorInputs.get(j).accGrad(grads[j].getData());
                }
            }
        };
        RereDiffTensor resultTensor = new RereDiffTensor(outputData, new int[]{n},
            tensorInputs, tensorBackwardFn, name);
        RereDiffVector rv = new RereDiffVector(resultTensor);
        return rv;
    }

    /**
     * Apply a {@link CustomOp} to the given vector inputs.
     * No global registration, no memory leaks — the backward function is embedded in the op.
     *
     * <p>Internally unwraps vector inputs to rank-1 tensors, calls
     * {@link CustomOp#forward}, and builds a pure tensor-graph node.
     * The returned {@link IDiffVector} wraps a tensor node — gradients flow
     * entirely within the tensor graph (no vector bridge).</p>
     */
    public static IDiffVector op(CustomOp op, IDiffVector... inputs) {
        RereDiffVector[] rvInputs = new RereDiffVector[inputs.length];
        IFloatVector[] raw = new IFloatVector[inputs.length];
        RereDiffTensor[] tensorInputs = new RereDiffTensor[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            rvInputs[i] = RereDiffVector.resolveToRere(inputs[i]);
            tensorInputs[i] = rvInputs[i].tensor;
            raw[i] = IFloatVector.of(rvInputs[i].getValue().getData());
        }
        // Forward pass — gets output data and context for backward
        CustomOp.ForwardResult fr = op.forward(raw);
        long id = op.fwdCounter.incrementAndGet();
        op.putCache(id, fr.context());
        // Build tensor-native graph node with CustomOp backward embedded
        float[] outputData = fr.output().getData();
        int n = outputData.length;
        List<RereDiffTensor> insList = java.util.Arrays.asList(tensorInputs);
        final String opTag = op.graphOpTag != null ? op.graphOpTag : "CustomOp";
        java.util.function.Consumer<RereDiffTensor> tensorBackwardFn = (self) -> {
            Object ctx = op.getCache(id);
            // NEW-H4/HIGH-13: MISSING cache entry (not a null-valued one!) means the
            // context was evicted or consumed by a prior backward. Ops that legitimately
            // forward null context (recompute from saved tensors) still pass.
            if (!op.hasCache(id)) {
                throw new IllegalStateException(
                    "AD.op backward: forward context for id=" + id + " is gone — "
                    + "fwdCache was evicted or the graph was reused after release. "
                    + "retainGraph=true with CustomOp is not supported yet; re-run forward before backward.");
            }
            IFloatVector[] grads = op.backward(IFloatVector.of(self.gradData()), ctx);
            if (grads == null || grads.length != tensorInputs.length) {
                throw new IllegalStateException(
                    "AD.op '" + opTag + "' backward returned " + (grads == null ? 0 : grads.length)
                    + " gradient(s) for " + tensorInputs.length + " input(s) — must match exactly.");
            }
            for (int j = 0; j < tensorInputs.length; j++) {
                if (grads[j] != null) {
                    tensorInputs[j].accGrad(grads[j].getData());
                }
            }
        };
        String tag = opTag;
        RereDiffTensor resultTensor = new RereDiffTensor(outputData, new int[]{n}, insList, tensorBackwardFn, tag);
        if (op.graphOpTag != null) {
            if (!Double.isNaN(op.graphScalarParam)) resultTensor.setScalarParam( op.graphScalarParam);
            if (!Double.isNaN(op.graphScalarParam2)) resultTensor.setScalarParam2( op.graphScalarParam2);
        }
        RereDiffVector rv2 = new RereDiffVector(resultTensor);
        return rv2;
    }

    // ---- gradient checkpointing ----

    /**
     * Gradient checkpointing: stores forward value only; recomputes forward during backward to save memory.
     * 梯度检查点：仅保存前向值，反向时重算前向以节省显存。
     */
    public static IDiffVector checkpoint(Function<IDiffVector, IDiffVector> fn, IDiffVector x) {
        if (!(x instanceof RereDiffVector rx)) {
            throw new IllegalArgumentException(
                "checkpoint requires RereDiffVector input, got: " + x.getClass().getSimpleName());
        }
        IDiffVector result = fn.apply(x);
        if (!(result instanceof RereDiffVector out)) {
            throw new IllegalArgumentException(
                "checkpoint function must return RereDiffVector, got: " + result.getClass().getSimpleName());
        }
        return new CheckpointVariable(out.getValue().copy(), fn, rx);
    }

    /**
     * Tensor-level gradient checkpointing (IC2, Phase 6.5): the tensor analog of
     * {@link #checkpoint(Function, IDiffVector)}. Stores only the forward output value;
     * recomputes the forward subgraph during backward to save activation memory at the
     * cost of a second forward pass.
     *
     * <p>The input is held by reference so its gradient flows back through the recomputed
     * graph; the {@code fn} closure's captured weight leaves receive gradients directly.
     * See {@link com.yishape.lab.math.autodiff.impl.CheckpointTensor} for the weight-staleness
     * and shared-leaf caveats.</p>
     *
     * @param fn forward function (must return a {@link com.yishape.lab.math.autodiff.impl.RereDiffTensor})
     * @param x input tensor (must be a {@link com.yishape.lab.math.autodiff.impl.RereDiffTensor})
     * @return a checkpointed tensor whose backward recomputes {@code fn}
     */
    public static IDiffTensor checkpointTensor(Function<IDiffTensor, IDiffTensor> fn, IDiffTensor x) {
        if (!(x instanceof com.yishape.lab.math.autodiff.impl.RereDiffTensor rx)) {
            throw new IllegalArgumentException(
                "checkpointTensor requires RereDiffTensor input, got: " + x.getClass().getSimpleName());
        }
        IDiffTensor result = fn.apply(x);
        if (!(result instanceof com.yishape.lab.math.autodiff.impl.RereDiffTensor out)) {
            throw new IllegalArgumentException(
                "checkpointTensor function must return RereDiffTensor, got: "
                + (result == null ? "null" : result.getClass().getSimpleName()));
        }
        return new com.yishape.lab.math.autodiff.impl.CheckpointTensor(
            new com.yishape.lab.math.linalg.tensor.RereFloatTensor(out.toFloatArray(), out.shape()), fn, rx);
    }

    // ---- neural ODE ----

    /**
     * Differentiable ODE integration (Neural ODE): dz/dt = dynamics(z), RK4 forward + adjoint backward.
     * 可微 ODE 积分（Neural ODE）：RK4 前向 + 伴随法反向。
     */
    public static IDiffVector odeint(Function<IDiffVector, IDiffVector> dynamics, IDiffVector z0,
            double t0, double t1, double dt) {
        return new ODEDiffVector(dynamics, z0, t0, t1, dt);
    }

    /**
     * Neural ODE integration with configurable solver.
     *
     * @param dynamics dz/dt = f(z, t)
     * @param z0       initial state
     * @param t0       start time
     * @param t1       end time
     * @param dt       step size (for RK4 only; ignored by Dopri5)
     * @param config   solver configuration (see {@link OdeintConfig})
     * @return final state z1 with gradient tape attached
     */
    public static IDiffVector odeint(Function<IDiffVector, IDiffVector> dynamics, IDiffVector z0,
            double t0, double t1, double dt,
            com.yishape.lab.math.autodiff.support.OdeintConfig config) {
        return new ODEDiffVector(dynamics, z0, t0, t1, dt, config);
    }

    // ---- computation graph visualization ----

    /** Renders vector DAG as Graphviz DOT. / 将向量计算图渲染为 Graphviz DOT。 */
    public static String render(IDiffVector root) {
        if (!(root instanceof RereDiffVector rdv)) {
            throw new IllegalArgumentException(
                "render requires RereDiffVector, got: " + root.getClass().getSimpleName());
        }
        return GraphRenderer.renderVector(rdv);
    }

    public static String render(IDiffMatrix root) {
        if (!(root instanceof RereDiffMatrix rdm)) {
            throw new IllegalArgumentException(
                "render requires RereDiffMatrix, got: " + root.getClass().getSimpleName());
        }
        return GraphRenderer.renderMatrix(rdm);
    }

    /** Renders tensor DAG as Graphviz DOT. / 将张量计算图渲染为 Graphviz DOT。 */
    public static String render(IDiffTensor root) {
        if (!(root instanceof RereDiffTensor rdt)) {
            throw new IllegalArgumentException(
                "render requires RereDiffTensor, got: " + root.getClass().getSimpleName());
        }
        java.util.List<RereDiffTensor> order = new java.util.ArrayList<>();
        java.util.HashSet<RereDiffTensor> visited = new java.util.HashSet<>();
        rdt.buildTopo(order, visited);
        StringBuilder sb = new StringBuilder();
        sb.append("digraph AD_Tensor {\n");
        sb.append("  rankdir=BT;\n");
        sb.append("  node [shape=box, style=filled, fontname=\"Courier\"];\n");
        for (int idx = 0; idx < order.size(); idx++) {
            RereDiffTensor v = order.get(idx);
            String id = "n" + System.identityHashCode(v);
            String label = v.opTag() != null ? v.opTag() : (v.isLeaf() ? "leaf" : "?");
            int[] shape = v.shape();
            StringBuilder shapeStr = new StringBuilder("[");
            for (int s = 0; s < shape.length; s++) {
                if (s > 0) shapeStr.append("x");
                shapeStr.append(shape[s]);
            }
            shapeStr.append("]");
            sb.append("  ").append(id).append(" [label=\"").append(label).append("\\n").append(shapeStr).append("\"");
            sb.append(v.isLeaf() ? ", fillcolor=lightgreen" : ", fillcolor=lightyellow");
            sb.append("];\n");
            if (v.inputs() != null) {
                for (RereDiffTensor inp : v.inputs()) {
                    if (inp != null) {
                        String inpId = "n" + System.identityHashCode(inp);
                        sb.append("  ").append(inpId).append(" -> ").append(id).append(";\n");
                    }
                }
            }
        }
        sb.append("}\n");
        return sb.toString();
    }

    // ---- graph optimization ----

    public static IDiffVector optimize(IDiffVector x) {
        return GraphOptimizer.optimize(x);
    }

    /** Optimizes a tensor-based computation graph (constant folding). / 优化张量计算图（常量折叠）。 */
    public static IDiffTensor optimize(IDiffTensor x) {
        return TensorGraphOptimizer.optimize(x);
    }

    public static GraphOptimizer.GraphStats graphStats(IDiffVector x) {
        return GraphOptimizer.stats(x);
    }

    /** Returns stats for a tensor-based computation graph. / 返回张量计算图的统计信息。 */
    public static TensorGraphOptimizer.GraphStats graphStats(IDiffTensor x) {
        return TensorGraphOptimizer.stats(x);
    }

    // ---- HPC bridge ----

    /**
     * Dumps the computation graph as human-readable JSON for debugging/inspection only.
     * Execution uses the binary YSGP protocol (via tryGpuExecute).
     * 导出 JSON 计算图供调试/检查使用（执行路径使用二进制 YSGP 协议）。
     */
    public static String dumpGraphJson(IDiffVector root) {
        if (!(root instanceof RereDiffVector rdv)) {
            throw new IllegalArgumentException(
                "dumpGraphJson requires RereDiffVector, got: " + root.getClass().getSimpleName());
        }
        return GraphExporter.toJson(rdv);
    }

    /**
     * Dumps the tensor computation graph as human-readable JSON for debugging/inspection only.
     * Execution uses the binary YSGP protocol (via tryGpuExecute).
     * 导出张量计算图 JSON 供调试/检查使用（执行路径使用二进制 YSGP 协议）。
     */
    public static String dumpGraphJson(IDiffTensor root) {
        if (!(root instanceof RereDiffTensor rdt)) {
            throw new IllegalArgumentException(
                "dumpGraphJson requires RereDiffTensor, got: " + root.getClass().getSimpleName());
        }
        return TensorGraphExporter.toJson(rdt);
    }

    /**
     * Attempts GPU graph execution. On success, leaf gradients are populated
     * and the loss value is stored in the root node's value.
     *
     * @param root the computation graph root
     * @return true if GPU execution succeeded and gradients were applied
     */
    public static boolean tryGpuExecute(IDiffVector root) {
        if (!(root instanceof RereDiffVector rdv)) return false;
        return !Double.isNaN(GpuGraphExecutor.tryExecute(rdv));
    }

    /**
     * Attempts GPU execution of a tensor computation graph.
     * On success, leaf gradients are populated and the loss value is stored in the root node's value.
     *
     * @param root the tensor computation graph root
     * @return true if GPU execution succeeded
     */
    public static boolean tryGpuExecute(IDiffTensor root) {
        if (!(root instanceof RereDiffTensor rdt)) return false;
        return !Double.isNaN(GpuGraphExecutor.tryExecute(rdt));
    }

    /**
     * Unified backward pass with GPU → CPU fallback chain.
     * (HPC DL/AD 裁撤 2026-10-01：HPC 图执行阶段已移除，见 hpc-dl-ad-removal-plan.md；
     * HPC 仍服务于线性代数/LP/优化原语，不经此入口。)
     *
     * @param root the computation graph root (loss scalar)
     * @return the backend that executed the backward pass
     */
    public static Backend backwardWithNativeFallback(IDiffVector root) {
        if (tryGpuExecute(root)) return Backend.GPU;
        root.backward();
        return Backend.CPU;
    }

    /**
     * Unified backward pass for tensor-based computation graphs.
     * @see #backwardWithNativeFallback(IDiffVector)
     */
    public static Backend backwardWithNativeFallback(IDiffTensor root) {
        if (tryGpuExecute(root)) return Backend.GPU;
        root.backward();
        return Backend.CPU;
    }

    /** Backend that executed the backward pass. */
    public enum Backend { GPU, CPU }

    // ---- infrastructure ----

    /**
     * Reset all per-thread resources held by the autodiff subsystem.
     * Safe to call from web container shutdown hooks or {@code finalize()} guards.
     * Clears ThreadLocal collections and buffer pools to prevent ClassLoader leaks.
     */
    public static void resetThreadLocals() {
        RereDiffTensor.resetThreadLocals();
    }

    // ---- activation memory & checkpoint policy ----

    /**
     * Checkpoint policy for activation memory management.
     */
    public enum CheckpointPolicy {
        /** Never checkpoint — keep all activations. Fastest, highest memory. */
        NONE,
        /** Checkpoint largest activations when memory budget is exceeded. */
        AUTO,
        /** Checkpoint every node except leaves. Lowest memory, slowest. */
        AGGRESSIVE
    }

    /**
     * Memory statistics for a computation graph.
     * @param nodeCount         total graph nodes (ops + leaves)
     * @param leafCount         number of leaf (parameter) nodes
     * @param activationBytes   total bytes consumed by intermediate activation values
     * @param largestNodeBytes  size of the single largest activation tensor
     * @param largestNodeOp     op tag of the largest activation node
     * @param estimatedPeakBytes estimated peak memory during training (activations + gradients)
     */
    public record GraphMemoryStats(
        int nodeCount,
        int leafCount,
        long activationBytes,
        long largestNodeBytes,
        String largestNodeOp,
        long estimatedPeakBytes
    ) {
        /** Human-readable summary. */
        public String toText() {
            return String.format(
                "Graph: %d nodes (%d leaves), activations: %.1f MB, largest: %.1f MB (%s), peak est: %.1f MB",
                nodeCount, leafCount,
                activationBytes / (1024.0 * 1024.0),
                largestNodeBytes / (1024.0 * 1024.0),
                largestNodeOp != null ? largestNodeOp : "leaf",
                estimatedPeakBytes / (1024.0 * 1024.0)
            );
        }
    }

    /**
     * Analyze memory usage of a tensor computation graph.
     * Walks the graph to count nodes, measure activation sizes, and estimate peak memory.
     * Useful for deciding checkpoint policy and memory budget.
     */
    public static GraphMemoryStats graphMemoryStats(IDiffTensor root) {
        if (!(root instanceof RereDiffTensor rdt)) {
            throw new IllegalArgumentException(
                "graphMemoryStats requires RereDiffTensor, got: " + root.getClass().getSimpleName());
        }
        // BFS walk to collect all reachable nodes
        java.util.ArrayList<RereDiffTensor> order = new java.util.ArrayList<>();
        java.util.HashSet<RereDiffTensor> visited = new java.util.HashSet<>();
        java.util.ArrayDeque<RereDiffTensor> queue = new java.util.ArrayDeque<>();
        queue.add(rdt);
        while (!queue.isEmpty()) {
            RereDiffTensor node = queue.pollFirst();
            if (!visited.add(node)) continue;
            order.add(node);
            java.util.List<RereDiffTensor> nodeInputs = node.inputs();
            if (nodeInputs != null) {
                for (RereDiffTensor in : nodeInputs) {
                    if (!visited.contains(in)) queue.addLast(in);
                }
            }
        }

        int nodeCount = order.size();
        int leafCount = 0;
        long activationBytes = 0;
        long largestBytes = 0;
        String largestOp = null;

        for (RereDiffTensor node : order) {
            long size = node.activationBytes();
            if (!node.isLeaf()) {
                activationBytes += size;
                if (size > largestBytes) {
                    largestBytes = size;
                    largestOp = node.opTag();
                }
            } else {
                leafCount++;
            }
        }

        // Peak estimate: activations + gradient storage (same size as activations for non-leaves)
        long estimatedPeakBytes = activationBytes * 2 + leafCount * 8L; // leaves have param + grad

        return new GraphMemoryStats(nodeCount, leafCount, activationBytes,
            largestBytes, largestOp, estimatedPeakBytes);
    }

    /**
     * Analyze memory usage of a vector computation graph.
     * @see #graphMemoryStats(IDiffTensor)
     */
    public static GraphMemoryStats graphMemoryStats(IDiffVector root) {
        if (!(root instanceof RereDiffVector rdv)) {
            throw new IllegalArgumentException(
                "graphMemoryStats requires RereDiffVector, got: " + root.getClass().getSimpleName());
        }
        return graphMemoryStats((IDiffTensor) rdv.tensor);
    }

    // ---- numerical gradient checker ----

    /** Returns true if analytical gradient matches central differences within {@code tolerance}. / 梯度校验是否通过。 */
    public static boolean checkGradient(Function<IDiffVector, IDiffVector> lossFn, IDiffVector x, double tolerance) {
        return checkGradientDetailed(lossFn, x, tolerance).passed();
    }

    /**
     * Absolute-error floor for gradient checks (f32-aware). Relative error is meaningless
     * at near-zero gradients under float32 finite-difference noise; a coordinate passes
     * when EITHER relErr <= tolerance OR absErr <= ABS_TOL.
     */
    private static final double ABS_TOL = 1e-4;

    public static GradientCheckResult checkGradientDetailed(Function<IDiffVector, IDiffVector> lossFn,
            IDiffVector x, double tolerance) {
        // f32 precision: use larger epsilon for reliable finite-difference gradient
        // Optimal eps for f32 central differences ~ sqrt(1.19e-7) ≈ 3.4e-4
        double epsilon = 1e-3;
        if (!(x instanceof RereDiffVector rx)) {
            throw new IllegalArgumentException(
                "checkGradient requires RereDiffVector input, got: " + x.getClass().getSimpleName());
        }
        IFloatVector xVal = rx.getValue();
        int n = xVal.size();

        IDiffVector y = lossFn.apply(x);
        if (!(y instanceof RereDiffVector ry)) {
            throw new IllegalArgumentException(
                "checkGradient loss function must return RereDiffVector, got: " + y.getClass().getSimpleName());
        }
        // backward() accumulates into leaf grads; clear the checked input first so a
        // repeated checkGradientDetailed on the same leaf does not double-count stale
        // gradients from a prior analytic pass (register item 41).
        x.zeroGradient();
        ry.backward();
        IFloatVector analytical = rx.getGradient();
        if (analytical == null) {
            return new GradientCheckResult(false, Double.NaN, Double.NaN, Double.NaN,
                    new int[0], new double[0], new double[0]);
        }
        float[] aGradF = analytical.getData();

        double[] aGrad = new double[n];
        for (int i = 0; i < n; i++) aGrad[i] = aGradF[i];

        double[] nGrad = new double[n];
        double maxAbsError = 0;
        double maxRelError = 0;
        double sumAbsError = 0;
        int suspiciousCount = 0;
        int[] suspiciousTemp = new int[n];

        for (int i = 0; i < n; i++) {
            double orig = xVal.get(i);
            float[] xpData = xVal.getData().clone();
            xpData[i] = (float) (orig + epsilon);
            IDiffVector xp = new RereDiffVector(xpData);
            double fp = lossFn.apply(xp).getValue().get(0);

            float[] xmData = xVal.getData().clone();
            xmData[i] = (float) (orig - epsilon);
            IDiffVector xm = new RereDiffVector(xmData);
            double fm = lossFn.apply(xm).getValue().get(0);

            nGrad[i] = (fp - fm) / (2.0 * epsilon);
            double absErr = Math.abs(aGrad[i] - nGrad[i]);
            double relErr = absErr / (Math.max(Math.abs(aGrad[i]), Math.abs(nGrad[i])) + 1e-15);
            maxAbsError = Math.max(maxAbsError, absErr);
            maxRelError = Math.max(maxRelError, relErr);
            sumAbsError += absErr;

            // M14: dual threshold — at near-zero gradients (saturated units, dead zones,
            // symmetric points) relative error is meaningless under f32 finite-difference
            // noise; accept when EITHER the relative or the absolute error is within bounds.
            boolean nanMismatch = Double.isNaN(aGrad[i]) != Double.isNaN(nGrad[i]);
            if ((relErr > tolerance && absErr > ABS_TOL) || nanMismatch) {
                suspiciousTemp[suspiciousCount++] = i;
            }
        }

        int[] suspicious = java.util.Arrays.copyOf(suspiciousTemp, suspiciousCount);
        double meanAbsError = sumAbsError / n;
        boolean passed = suspiciousCount == 0;

        return new GradientCheckResult(passed, maxAbsError, maxRelError, meanAbsError,
                suspicious, aGrad, nGrad);
    }

    // ---- forward-mode AD (Jacobian) ----

    /** Seeds forward-mode AD with primal and tangent direction. / 以前向值与切向量播种正向模式 AD。 */
    public static IDiffVector tangent(IDiffVector primal, IDiffVector tangent) {
        if (!(primal instanceof RereDiffVector rp)) {
            throw new IllegalArgumentException(
                "tangent requires RereDiffVector primal, got: " + primal.getClass().getSimpleName());
        }
        if (!(tangent instanceof RereDiffVector rt)) {
            throw new IllegalArgumentException(
                "tangent requires RereDiffVector tangent, got: " + tangent.getClass().getSimpleName());
        }
        return TangentDiffVector.seed(rp, IFloatVector.of(rt.getValue().getData()));
    }

    /** Jacobian of {@code fn} at {@code x} via forward-mode AD (column = J·e_j). / 正向模式求 Jacobian。 */
    public static IFloatMatrix jacobian(Function<IDiffVector, IDiffVector> fn, IDiffVector x) {
        if (!(x instanceof RereDiffVector rx)) {
            throw new IllegalArgumentException(
                "jacobian requires RereDiffVector input, got: " + x.getClass().getSimpleName());
        }
        int n = rx.getValue().size();
        IDiffVector y0 = fn.apply(rx);
        if (!(y0 instanceof RereDiffVector ry0)) {
            throw new IllegalArgumentException(
                "jacobian function must return RereDiffVector, got: " + y0.getClass().getSimpleName());
        }
        int m = ry0.getValue().size();
        float[][] jac = new float[m][n];
        for (int j = 0; j < n; j++) {
            IFloatVector e = IFloatVector.zeros(n);
            e.getData()[j] = 1.0f;
            TangentDiffVector tv = TangentDiffVector.seed(rx, IFloatVector.of(e.getData()));
            IDiffVector result = fn.apply(tv);
            IFloatVector jvp = IFloatVector.of(((TangentDiffVector) result).getTangent().getData());
            for (int i = 0; i < m; i++) {
                jac[i][j] = (float) jvp.get(i);
            }
        }
        return IFloatMatrix.of(jac);
    }

    // ---- optimizer integration ----

    /**
     * Bridge: optimizer package works in double ({@link IVector}), the AD graph is float.
     * Converts any IVector into a fresh float-backed diff vector leaf.
     */
    private static IDiffVector diffVectorFromIVector(IVector src) {
        if (src instanceof IFloatVector fv) return new RereDiffVector(fv);
        int n = src.length();
        float[] f = new float[n];
        if (src instanceof IDoubleVector dv) {
            double[] d = dv.getData();
            for (int i = 0; i < n; i++) f[i] = (float) d[i];
        } else {
            for (int i = 0; i < n; i++) f[i] = (float) src.get(i);
        }
        return new RereDiffVector(f);
    }

    /** Bridge: convert an AD float gradient back to the double vector the optimizers consume. */
    private static IDoubleVector toDoubleVector(IFloatVector src) {
        if (src == null) return null;
        float[] f = src.getData();
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return IDoubleVector.of(d);
    }

    /**
     * Minimizes scalar loss built from {@code lossBuilder} using {@code optimizer} and autodiff gradients.
     * 用自动微分梯度配合 {@code optimizer} 最小化 {@code lossBuilder} 定义的标量损失。
     */
    public static OptResult optimize(IVector initX, Function<IDiffVector, IDiffVector> lossBuilder,
            IOptimizer optimizer) {
        IObjectiveFunction objFun = x -> {
            IDiffVector var = diffVectorFromIVector(x);
            return lossBuilder.apply(var).getValue().get(0);
        };

        IGradientFunction grdFun = x -> {
            IDiffVector var = diffVectorFromIVector(x);
            IDiffVector loss = lossBuilder.apply(var);
            backwardWithNativeFallback(loss);
            IFloatVector g = var.getGradient();
            return g == null ? IDoubleVector.zeros(x.length()) : toDoubleVector(g);
        };

        return optimizer.optimize(initX, objFun, grdFun);
    }

    // ---- online learning integration ----

    public static <T> IOnlineOptimizer autogradOptimizer(IOnlineOptimizer base,
            BiFunction<IDiffVector, T, IDiffVector> lossBuilder) {
        return new IOnlineOptimizer() {
            private T lastSample;

            @Override public void initialize(IVector initialParams) { base.initialize(initialParams); }
            @Override public IVector step(IVector gradient) { return base.step(gradient); }
            @Override public IVector step(IVector gradient, float loss) { return base.step(gradient, loss); }

            @Override
            public <S> IVector step(S sample, BiFunction<IVector, S, Double> lossFunction) {
                @SuppressWarnings("unchecked")
                T t = (T) sample;
                lastSample = t;
                IVector params = base.getCurrentParams();
                IDiffVector var = diffVectorFromIVector(params);
                IDiffVector loss = lossBuilder.apply(var, t);
                // GPU → CPU fallback chain (HPC DL 裁撤)
                if (!tryGpuExecute(loss)) {
                    loss.backward();
                }
                IFloatVector g = var.getGradient();
                // CRITICAL FIX: keep as IFloatVector — IOnlineOptimizer.step() casts to IFloatVector.
                // Converting to IDoubleVector via toDoubleVector() causes ClassCastException.
                if (g == null) {
                    log.warn("AD.autogradOptimizer: gradient is null — backward/GPU produced no gradient, optimizer stepping with zero gradient");
                }
                return base.step(g == null ? IFloatVector.zeros(params.length()) : g);
            }

            @Override public IVector getCurrentParams() { return base.getCurrentParams(); }
            @Override public void setCurrentParams(IVector params) { base.setCurrentParams(params); }
            @Override public double getCurrentLearningRate() { return base.getCurrentLearningRate(); }
            @Override public void setLearningRate(double learningRate) { base.setLearningRate(learningRate); }
            @Override public int getCurrentStep() { return base.getCurrentStep(); }
            @Override public void reset() { base.reset(); }
            @Override public boolean isInitialized() { return base.isInitialized(); }
            @Override public IOnlineOptimizer clone() { return base.clone(); }
        };
    }

    public static <T> IVector onlineLearn(IVector initParams, List<T> data,
            BiFunction<IDiffVector, T, IDiffVector> lossBuilder, IOnlineOptimizer optimizer, int epochs) {
        optimizer.initialize(initParams);
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (T sample : data) {
                IVector params = optimizer.getCurrentParams();
                IDiffVector var = diffVectorFromIVector(params);
                IDiffVector loss = lossBuilder.apply(var, sample);
                // GPU → CPU fallback chain (HPC DL 裁撤)
                if (!tryGpuExecute(loss)) {
                    loss.backward();
                }
                IFloatVector g = var.getGradient();
                // CRITICAL FIX: keep as IFloatVector — IOnlineOptimizer.step() casts to IFloatVector.
                if (g == null) {
                    log.warn("AD.onlineLearn: gradient is null — backward/GPU produced no gradient, optimizer stepping with zero gradient");
                }
                optimizer.step(g == null ? IFloatVector.zeros(params.length()) : g,
                        (float) loss.getValue().get(0));
            }
        }
        return optimizer.getCurrentParams();
    }

    // ---- VJP (Vector-Jacobian Product) ----

    /**
     * Computes the Vector-Jacobian Product transform of {@code fn} at {@code x}.
     *
     * <p>Returns both the forward output {@code y = fn(x)} and a reusable
     * {@link VjpFunction} that computes J<sup>T</sup> @ g for arbitrary
     * upstream gradients g without rebuilding the computation graph.
     *
     * <p>计算 {@code fn} 在 {@code x} 处的 VJP 变换。
     * 返回前向输出 y = fn(x) 和可重用的 VJP 算子。
     *
     * @param fn  vector-valued function R^n → R^m
     * @param x   input leaf variable
     * @return VjpResult containing y and the reusable VJP function
     */
    public static VjpResult vjp(Function<IDiffVector, IDiffVector> fn, IDiffVector x) {
        IDiffVector y = fn.apply(x);
        if (!(y instanceof RereDiffVector ry)) {
            throw new IllegalArgumentException(
                "vjp function must return RereDiffVector, got: " + y.getClass().getSimpleName());
        }
        if (!(x instanceof RereDiffVector rx)) {
            throw new IllegalArgumentException(
                "vjp requires RereDiffVector input, got: " + x.getClass().getSimpleName());
        }
        return new VjpResult(y, new VjpFunctionImpl(ry, rx));
    }

    /**
     * Batch VJP: computes VJP for each input in the list.
     *
     * <p>对一批输入计算每个样本的 VJP。比分别调用 N 次 vjp 更方便，
     * 并提供 sumGradients / meanGradients 便捷方法。
     *
     * @param fn  vector-valued function R^n → R^m
     * @param xs  list of input leaf variables
     * @return BatchVjpResult containing all forward outputs and VJP functions
     */
    public static BatchVjpResult batchVjp(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs) {
        int n = xs.size();
        if (n == 0) {
            throw new IllegalArgumentException("batchVjp requires non-empty input list");
        }
        IDiffVector[] ys = new IDiffVector[n];
        VjpFunction[] vjpFns = new VjpFunction[n];
        for (int i = 0; i < n; i++) {
            VjpResult result = vjp(fn, xs.get(i));
            ys[i] = result.y();
            vjpFns[i] = result.vjpFn();
        }
        return new BatchVjpResult(ys, vjpFns);
    }

    // ---- vmap (automatic batching) ----

    /**
     * Vectorized map: stacks inputs into a single flat vector, executes
     * {@code fn} once on a {@link BatchedDiffVector}, then unstacks the result.
     *
     * <p>Uses <strong>single-graph batched execution</strong>: all N samples share
     * one computation graph. Reductions ({@code sum()}, {@code mean()}) inside
     * {@code fn} are automatically applied per-sample over the inner dimension.
     * Element-wise operations are shape-agnostic and work unchanged on the
     * flattened representation.
     *
     * <p><strong>Supported operations inside {@code fn}:</strong>
     * <ul>
     *   <li>Element-wise: {@code add, sub, mul, div, pow, exp, log, sin, cos,
     *       tanh, sigmoid, relu, gelu, abs, sqrt, square}, and all activations</li>
     *   <li>Reductions: {@code sum(), mean()} (applied per-sample)</li>
     *   <li>{@code dropout(p)} (element-wise, seed-shared)</li>
     * </ul>
     *
     * <p><strong>Unsupported inside {@code fn}:</strong>
     * {@code slice, dot, broadcast, cat, softmax, layerNorm, batchNorm}
     * — these operations are incompatible with the batched flat representation.
     *
     * <p>对列表中每个样本独立应用 {@code fn}，使用单图批量执行。
     *
     * @param fn  function R^D → R^M operating on single elements (element-wise + sum/mean only)
     * @param xs  list of input vectors, all same length D
     * @return array of per-element outputs, each of length M
     */
    public static IDiffVector[] vmap(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs) {
        return VMapTransform.vmap(fn, xs);
    }

    /**
     * Convenience: apply fn to each element and sum the results.
     *
     * <p>Uses single-graph batched execution via {@link #vmap(Function, List)},
     * then sums across the batch dimension.
     *
     * <p>便捷方法：对每个样本应用 fn 并求和结果。
     */
    public static IDiffVector vmapSum(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs) {
        return VMapTransform.vmapSum(fn, xs);
    }

    /**
     * Convenience: apply fn to each element and return the mean.
     *
     * <p>Uses single-graph batched execution via {@link #vmap(Function, List)},
     * then averages across the batch dimension.
     *
     * <p>便捷方法：对每个样本应用 fn 并返回均值。
     */
    public static IDiffVector vmapMean(Function<IDiffVector, IDiffVector> fn, List<? extends IDiffVector> xs) {
        return VMapTransform.vmapMean(fn, xs);
    }

    // ==================== IDiffTensor vmap overloads ====================

    /**
     * JAX-style vmap over tensors. Stacks inputs along {@code inAxes},
     * executes {@code fn} once with single-graph batched execution, then
     * unstacks results along {@code outAxes}.
     *
     * <p>Supported operations inside {@code fn}:
     * <ul>
     *   <li>All element-wise unary ops (exp, log, sigmoid, tanh, relu, gelu, silu, etc.)</li>
     *   <li>All element-wise binary ops (add, sub, mul, div with tensor or scalar)</li>
     *   <li>Reductions: sum(dim), mean(dim), max(dim), prod(dim), std(dim), var(dim)</li>
     *   <li>Matrix ops: mmul (batched weight handled automatically), bmm, einsum</li>
     *   <li>Structural ops: reshape, permute, transpose, flatten, contiguous, squeeze, unsqueeze</li>
     *   <li>Advanced ops: gather, scatter, scatterAdd, indexSelect, where, pad, unfold, cat, stack</li>
     *   <li>Normalization: layerNorm, batchNorm, softmax, logSoftmax, softmaxCrossEntropy</li>
     *   <li>In-place ops: add_, sub_, mul_, div_, fill_, copy_</li>
     * </ul>
     *
     * @param fn      function to vectorize (receives BatchedDiffTensor with batch at dim 0)
     * @param xs      input tensors to stack along inAxes
     * @param inAxes  axis to stack inputs along (0 = leading batch dim, -1 = trailing)
     * @param outAxes axis in the output where the batch dim should appear
     * @return unstacked per-sample results
     */
    public static IDiffTensor[] vmapT(Function<IDiffTensor, IDiffTensor> fn,
                                      List<? extends IDiffTensor> xs,
                                      int inAxes, int outAxes) {
        return VMapTransform.vmapT(fn, xs, inAxes, outAxes);
    }

    /**
     * JAX-style vmap over tensors with default {@code outAxes = 0}.
     * Equivalent to {@code vmapT(fn, xs, 0, 0)}.
     *
     * <p>Stacks tensors along dim 0 into a single {@link BatchedDiffTensor},
     * executes {@code fn} once with single-graph batched execution, then
     * unstacks results along the batch dimension.
     *
     * <p>Supported operations inside {@code fn}: all element-wise ops,
     * reductions, matrix ops (mmul with auto-broadcast), structural ops,
     * advanced ops (gather, scatter, where, pad, unfold, cat, stack),
     * and normalization layers. Dimension-indexed operations have their
     * dim shifted by +1 transparently.
     */
    public static IDiffTensor[] vmapT(Function<IDiffTensor, IDiffTensor> fn, List<? extends IDiffTensor> xs) {
        return VMapTransform.vmapT(fn, xs);
    }

    /**
     * JAX-style vmap that returns a stacked (still-batched) result instead of
     * unstacking. This is the building block for nested vmap: the returned
     * {@link BatchedDiffTensor} can be used as input to another vmap call.
     *
     * <p>Example — nested vmap (per-class then per-sample):
     * <pre>{@code
     *   // Data shape: [numClasses, numSamples, featureDim]
     *   IDiffTensor data = AD.tensor(rawData, C, S, D);
     *
     *   // Outer vmap over classes
     *   IDiffTensor outer = AD.vmapStackedT(
     *       classData -> {  // classData shape: [S, D], BatchedDiffTensor
     *           // Inner vmap over samples within this class
     *           return AD.vmapStackedT(
     *               sample -> model.predict(sample),
     *               classData.unstack(0)  // unstack BatchedDiffTensor
     *           );
     *       },
     *       data.unstack(0)  // unstack by class
     *   );
     *   // outer shape: [C, S, outputDim] as BatchedDiffTensor(depth=2)
     * }</pre>
     *
     * @param fn     function receiving a BatchedDiffTensor (one per input list element)
     * @param xs     input tensors to stack and batch
     * @param inAxes axis along which to stack (0 = leading batch dim)
     * @return BatchedDiffTensor wrapping the stacked result (NOT unstacked)
     */
    public static IDiffTensor vmapStackedT(Function<IDiffTensor, IDiffTensor> fn,
                                            List<? extends IDiffTensor> xs,
                                            int inAxes) {
        return VMapTransform.vmapStackedT(fn, xs, inAxes);
    }

    /** Shorthand for {@code vmapStackedT(fn, xs, 0)}. */
    public static IDiffTensor vmapStackedT(Function<IDiffTensor, IDiffTensor> fn,
                                            List<? extends IDiffTensor> xs) {
        return VMapTransform.vmapStackedT(fn, xs);
    }

    /**
     * JAX-style multi-axis vmap: each input tensor can have its batch dimension
     * at a different axis. Each input is independently aligned to batch-dim-0,
     * wrapped in a {@link BatchedDiffTensor}, and passed to {@code fn}.
     *
     * <p>Example: per-sample prediction with features at different axes:
     * <pre>{@code
     *   IDiffTensor[] results = AD.vmapMultiT(
     *       inputs -> model.forward(inputs.get(0), inputs.get(1)),
     *       List.of(batchA, batchB),
     *       new int[]{0, 1},  // batchA dim 0, batchB dim 1
     *       0
     *   );
     * }</pre>
     *
     * <p><b>Constraints:</b> All inputs must have the same batch size at their
     * respective batch axes. The function receives a mutable list of
     * BatchedDiffTensors — one per original input — already aligned to dim 0.
     * Dimension-indexed operations (mmul, sum, softmax, etc.) inside fn have
     * their dim argument shifted by +1 transparently.
     *
     * @param fn      function receiving list of BatchedDiffTensors (one per input)
     * @param xs      input tensors, each with its own batch dim
     * @param inAxes  per-input batch axis (must match xs.size()); negative = from end
     * @param outAxes axis in the output where the batch dim should appear
     * @return unstacked per-sample results
     */
    public static IDiffTensor[] vmapMultiT(Function<List<IDiffTensor>, IDiffTensor> fn,
                                            List<? extends IDiffTensor> xs,
                                            int[] inAxes, int outAxes) {
        return VMapTransform.vmapMultiT(fn, xs, inAxes, outAxes);
    }

    /**
     * JAX-style vmap with sum reduction. Equivalent to summing
     * {@link #vmapT(Function, List, int, int)} across the batch dimension.
     *
     * <p>Useful for per-sample loss computation:
     * <pre>{@code
     *   IDiffTensor totalLoss = AD.vmapSumT(
     *       x -> lossFn(model.forward(x), label),
     *       samples
     *   );
     * }</pre>
     */
    public static IDiffTensor vmapSumT(Function<IDiffTensor, IDiffTensor> fn,
                                        List<? extends IDiffTensor> xs,
                                        int inAxes) {
        return VMapTransform.vmapSumT(fn, xs, inAxes);
    }

    /**
     * JAX-style vmap with sum reduction, default {@code inAxes = 0}.
     * Equivalent to {@code vmapSumT(fn, xs, 0)}.
     */
    public static IDiffTensor vmapSumT(Function<IDiffTensor, IDiffTensor> fn, List<? extends IDiffTensor> xs) {
        return VMapTransform.vmapSumT(fn, xs);
    }

    /**
     * JAX-style vmap with mean reduction. Equivalent to averaging
     * {@link #vmapT(Function, List, int, int)} across the batch dimension.
     */
    public static IDiffTensor vmapMeanT(Function<IDiffTensor, IDiffTensor> fn,
                                         List<? extends IDiffTensor> xs,
                                         int inAxes) {
        return VMapTransform.vmapMeanT(fn, xs, inAxes);
    }

    /**
     * JAX-style vmap with mean reduction, default {@code inAxes = 0}.
     * Equivalent to {@code vmapMeanT(fn, xs, 0)}.
     */
    public static IDiffTensor vmapMeanT(Function<IDiffTensor, IDiffTensor> fn, List<? extends IDiffTensor> xs) {
        return VMapTransform.vmapMeanT(fn, xs);
    }

    // ==================== vmap with multiple inputs ====================

    /**
     * JAX-style vmap with multiple input tensors and a rank-matching function.
     * Each input list is stacked along its own inAxes, and the function
     * receives a corresponding array of BatchedDiffTensors.
     *
     * <p>Example — per-sample gradients for a model parameterized by w:
     * <pre>{@code
     *   // Compute per-sample loss gradients w.r.t. w using vmap
     *   IDiffTensor[] perSampleGrads = AD.vmapMultiT(
     *       (tensors) -> {
     *           IDiffTensor x = tensors[0];  // single sample [D]
     *           IDiffTensor y = tensors[1];  // label
     *           IDiffTensor pred = model.forward(x, w); // w captured from outer scope
     *           return lossFn(pred, y);
     *       },
     *       samples,  // List of [D] tensors
     *       labels    // List of scalar tensors
     *   );
     * }</pre>
     *
     * @param fn       function receiving an array of BatchedDiffTensors
     * @param inAxes   per-input stacking axes (length must match inputs.length)
     * @param inputs   list-of-lists: inputs[i] is the list of tensors for the i-th argument
     * @return per-sample results
     */
    @SafeVarargs
    public static IDiffTensor[] vmapMultiT(Function<IDiffTensor[], IDiffTensor> fn,
                                            int[] inAxes,
                                            List<? extends IDiffTensor>... inputs) {
        return VMapTransform.vmapMultiT(fn, inAxes, inputs);
    }
}
