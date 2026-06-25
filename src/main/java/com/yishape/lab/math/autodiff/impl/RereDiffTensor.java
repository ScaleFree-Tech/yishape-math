package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorDecomp;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorSoftmax;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorSpatial;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorReduce;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorBinary;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorMatrix;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorExtOps;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorPooling;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorView;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorUnary;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorNormNN;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorTransform;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorLoss;
import com.yishape.lab.math.autodiff.impl.delegate.DiffTensorAdvanced;
import com.yishape.lab.math.autodiff.graph.GraphOpSchema;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedList;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;
import java.util.function.DoubleBinaryOperator;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.AutodiffBufferPool;
import com.yishape.lab.math.autodiff.impl.DiffTensorUtil.BinaryBackward;
import com.yishape.lab.math.compute.DoubleFlatGemm;
import com.yishape.lab.math.compute.DoubleVectorComputer;
import com.yishape.lab.math.compute.gpu.GpuActivation;
import com.yishape.lab.math.compute.gpu.GpuGroupNorm;
import com.yishape.lab.math.compute.gpu.GpuReduce;
import com.yishape.lab.math.compute.hpc.HpcCross;
import com.yishape.lab.math.compute.hpc.HpcGridSample;
import com.yishape.lab.math.compute.hpc.HpcIm2col;
import com.yishape.lab.math.compute.hpc.HpcLoss;
import com.yishape.lab.math.compute.hpc.HpcTrapezoidalScan;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.BinaryReduceOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.linalg.tensor.EinsumParser;
import com.yishape.lab.math.linalg.tensor.IDoubleTensor;
import com.yishape.lab.math.linalg.tensor.ITensor;
import com.yishape.lab.math.linalg.tensor.RereDoubleTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;

/**
 * Reverse-mode differentiable tensor with unified storage (PyTorch-style).
 *
 * <p>{@code RereDiffTensor} owns the computation graph directly. The underlying
 * {@link RereDoubleTensor} provides stride-aware storage, shape, and views.
 * Element-wise operations iterate via {@code linearGet/linearSet} for correct
 * access on non-contiguous views. View operations share the underlying data
 * array and use scatter-backward to map view positions back to parent positions.
 *
 * <p>Gradient storage ({@code grad}) is a flat {@code double[]} of length
 * {@code value.totalSize()} — the number of logical elements. This differs from
 * {@code value.getStorageData().length} for views whose storage is larger than
 * their logical shape.
 */
public class RereDiffTensor implements IDiffTensor {

    // ==================== Fields ====================

    public RereDoubleTensor value;
    public double[] grad;
    public List<RereDiffTensor> inputs;
    public Consumer<RereDiffTensor> backwardFn;
    public String opTag;
    public boolean requiresGrad = true;
    public boolean isLeaf;
    /**
     * Op-specific scalar parameter. Semantics depend on {@link #opTag()}:
     * <ul>
     *   <li>{@code pow/powSum/powMean} — exponent</li>
     *   <li>{@code rsubScalar/rdivScalar} — the scalar operand</li>
     *   <li>{@code div/mean} — divisor n</li>
     *   <li>activation variants — alpha/hardness parameter</li>
     * </ul>
     * <b>WARNING:</b> This is NOT batch size. Executors must NOT divide loss
     * or gradients by this value. Each GPU/HPC op must produce correctly-scaled results.
     */
    public double scalarParam = Double.NaN;
    /** Secondary scalar parameter (e.g. beta in activation variants). */
    public double scalarParam2 = Double.NaN;

    /**
     * Override shape in JSON export. When non-null, used instead of the tensor's own shape
     * for GPU/HPC graph export (e.g. fused pattern nodes where the logical shape differs).
     */
    public int[] exportShape;

    /**
     * Auxiliary backward data exported to GPU/HPC backends (e.g. MaxPool2d argmax indices).
     * When non-null, included in the binary/JSON graph serialization.
     */
    public int[] backwardIndices;

    /**
     * Dropout channel mask for TangentDiffTensor JVP.
     * Set by primal {@code dropout2d} forward, read by tangent forward to apply
     * the same mask to tangent data. Null for non-dropout nodes.
     * Layout: [N*C] channel-wise mask values (same mask applied across all spatial positions).
     */
    public double[] dropoutMask;

    /**
     * Symbolic backward function for higher-order AD.
     * Takes the output gradient (IDiffTensor) and returns gradients for each input.
     * When non-null, enables {@code AD.grad(output, inputs)} to build a new
     * computation graph whose nodes are themselves differentiable.
     */
    public java.util.function.Function<IDiffTensor, IDiffTensor[]> symbolicBackwardFn;

    // ==================== Accessors ====================

    public RereDoubleTensor value() { return value; }
    public void setValue(RereDoubleTensor v) { this.value = v; }

    /**
     * Refresh this leaf's forward data in place, reusing the same {@code RereDiffTensor}
     * object (and, when possible, the same storage array). This is the leaf-object-reuse
     * contract that Phase 6.6a's traced eager graph relies on: a recorded {@code GraphTrace}
     * retains live leaf refs and re-reads {@code value()} lazily at serialize time, so the
     * leaf OBJECT must stay constant across steps even as its data changes. Rebuilding a
     * new leaf (as {@code Parameter.asLeafTensor} previously did on every {@code markDirty})
     * orphans those retained refs and makes the trace serve stale data.
     *
     * <p>If the current value is a contiguous, zero-offset, owned array of matching length,
     * the new data is copied into it (no allocation). Otherwise the value is replaced with a
     * fresh contiguous tensor (e.g. after a shape change / re-init — the rare case where the
     * retained ref's structure itself changes, which the trace's stale-leaf check catches).
     */
    public void refreshLeafData(double[] newData) {
        if (value != null && value.isContiguous() && value.offset() == 0
                && value.getStorageData().length == newData.length) {
            System.arraycopy(newData, 0, value.getStorageData(), 0, newData.length);
        } else {
            value = new RereDoubleTensor(newData.clone(), value != null ? value.shape() : new int[]{newData.length});
        }
    }
    public double[] gradData() { return grad; }
    public void setGradData(double[] g) { this.grad = g; }
    public List<RereDiffTensor> inputs() { return inputs; }
    public void setInputs(List<RereDiffTensor> ins) { this.inputs = ins; }
    public Consumer<RereDiffTensor> backwardFn() { return backwardFn; }
    public void setBackwardFn(Consumer<RereDiffTensor> fn) { this.backwardFn = fn; }
    public String opTag() { return opTag; }
    public void setOpTag(String tag) { this.opTag = tag; }
    public boolean isLeaf() { return isLeaf; }
    public void setIsLeaf(boolean leaf) { this.isLeaf = leaf; }
    public double scalarParam() { return scalarParam; }
    public void setScalarParam(double sp) { this.scalarParam = sp; }
    public double scalarParam2() { return scalarParam2; }
    public void setScalarParam2(double sp2) { this.scalarParam2 = sp2; }
    public int[] exportShape() { return exportShape; }
    public void setExportShape(int[] es) { this.exportShape = es; }

    /**
     * Returns the shape for backend serialization (JSON / binary protocol).
     *
     * <p>Prefers {@link #exportShape()} whenever it is set — the module author
     * explicitly declares the logical shape for backend execution. This covers
     * both extra-dimensional metadata (e.g. maxpool2d uses
     * {@code [B,C,inH,inW,outH,outW]} 6D while {@link #shape()} is
     * {@code [B,C,outH,outW]} 4D) and dimensionality reduction (e.g. LayerNorm
     * reshapes {@code [B,seq,F]} 3D → {@code [B*seq,F]} 2D).</p>
     *
     * <p>All graph serializers ({@code TensorGraphExporter},
     * {@code TensorBinaryProtocol}, {@code ExportShapeValidator}) MUST use this
     * method — never bare {@link #shape()} — to avoid dimension-derivation bugs
     * in HPC/GPU backends.</p>
     *
     * @return the complete shape for backend execution (never null)
     */
    public int[] serializationShape() {
        int[] raw = shape();
        if (exportShape != null) {
            return exportShape;
        }
        return raw;
    }
    public int[] backwardIndices() { return backwardIndices; }
    public void setBackwardIndices(int[] bi) { this.backwardIndices = bi; }
    public java.util.function.Function<IDiffTensor, IDiffTensor[]> symbolicBackwardFn() { return symbolicBackwardFn; }
    public void setSymbolicBackwardFn(java.util.function.Function<IDiffTensor, IDiffTensor[]> fn) { this.symbolicBackwardFn = fn; }

    // ==================== ThreadLocal ====================

    private static final ThreadLocal<ArrayList<RereDiffTensor>> TOPO_LIST =
        ThreadLocal.withInitial(ArrayList::new);
    private static final ThreadLocal<HashSet<RereDiffTensor>> TOPO_SET =
        ThreadLocal.withInitial(HashSet::new);

    /** Guards against reentrant backwardImpl() — e.g., ODE adjoint computeVJP triggers
     *  nested backward() during the outer backwardImpl() loop. Reentrant calls use
     *  local collections to avoid corrupting the outer iteration. */
    private static final ThreadLocal<Boolean> IN_BACKWARD_IMPL =
        ThreadLocal.withInitial(() -> false);

    /**
     * Reset all ThreadLocal resources held by the autodiff subsystem.
     * Safe to call from web container shutdown hooks to prevent ClassLoader leaks.
     */
    public static void resetThreadLocals() {
        TOPO_LIST.remove();
        TOPO_SET.remove();
        IN_BACKWARD_IMPL.remove();
        AutodiffBufferPool.resetThreadLocals();
    }

    // ==================== Constructors ====================

    /** Leaf node from raw data and shape. Data is NOT copied — caller should not mutate it. */
    public RereDiffTensor(double[] data, int... shape) {
        this.value = new RereDoubleTensor(data, shape);
        this.isLeaf = true;
        this.inputs = new ArrayList<>();
    }

    /** Leaf node from an existing tensor (shares storage, no copy). */
    public RereDiffTensor(RereDoubleTensor tensor) {
        this.value = tensor;
        this.isLeaf = true;
        this.inputs = new ArrayList<>();
    }

    /** Intermediate computation node. */
    public RereDiffTensor(double[] data, int[] shape, List<RereDiffTensor> inputs,
                          Consumer<RereDiffTensor> bwdFn, String opTag) {
        this.value = new RereDoubleTensor(data, shape);
        this.isLeaf = false;
        this.inputs = inputs;
        this.backwardFn = bwdFn;
        this.opTag = opTag;
    }

    /** Intermediate node with scalar param. */
    public RereDiffTensor(double[] data, int[] shape, List<RereDiffTensor> inputs,
                   Consumer<RereDiffTensor> bwdFn, String opTag, double sParam) {
        this(data, shape, inputs, bwdFn, opTag);
        this.scalarParam = sParam;
    }

    /** Intermediate node with two scalar params. */
    public RereDiffTensor(double[] data, int[] shape, List<RereDiffTensor> inputs,
                   Consumer<RereDiffTensor> bwdFn, String opTag,
                   double sParam, double sParam2) {
        this(data, shape, inputs, bwdFn, opTag);
        this.scalarParam = sParam;
        this.scalarParam2 = sParam2;
    }

    /** View node — value is a pre-built RereDoubleTensor view sharing parent storage. */
    public RereDiffTensor(RereDoubleTensor val, List<RereDiffTensor> inputs,
                   Consumer<RereDiffTensor> bwdFn, String opTag) {
        this.value = val;
        this.isLeaf = false;
        this.inputs = inputs;
        this.backwardFn = bwdFn;
        this.opTag = opTag;
    }

    // ==================== Shape delegation ====================

    @Override public int rank() { return value.rank(); }
    @Override public int[] shape() { return value.shape(); }
    @Override public int dim(int axis) { return value.dim(axis); }
    @Override public long totalSize() { return value.totalSize(); }
    @Override public int[] strides() { return value.strides(); }
    @Override public int stride(int axis) { return value.stride(axis); }
    @Override public int offset() { return value.offset(); }
    @Override public boolean isContiguous() { return value.isContiguous(); }
    @Override public double item() { return value.item(); }
    @Override public double get(int... indices) { return value.get(indices); }
    @Override public ITensor set(double val, int... indices) { value.set(val, indices); return this; }
    @Override public ITensor fill(double val) { value.fill(val); return this; }
    @Override public IDoubleTensor copy() { return new RereDoubleTensor(value.toDoubleArray(), shape()); }

    // ==================== Gradient infrastructure ====================

    @Override
    public void backward() {
        backward(false);
    }

    @Override
    public void backward(boolean retainGraph) {
        if (!requiresGrad) return;
        int n = (int) value.totalSize();
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);
        this.grad = ones;
        backwardImpl(retainGraph);
        maybeAssertGrads();
    }

    @Override
    public void backward(IDoubleTensor gradient) {
        backward(gradient, false);
    }

    @Override
    public void backward(IDoubleTensor gradient, boolean retainGraph) {
        if (!requiresGrad) return;
        // Validate gradient shape against this tensor's value — a mismatch would
        // otherwise cause out-of-bounds reads or uninitialized-memory access inside
        // downstream backwardFn closures.
        long expect = value.totalSize();
        long got = gradient.totalSize();
        if (got != expect) {
            throw new IllegalArgumentException(
                "Gradient size mismatch: backward expects " + expect
                + " elements (shape " + java.util.Arrays.toString(shape())
                + ") but got " + got + " (shape "
                + java.util.Arrays.toString(gradient.shape()) + ")");
        }
        this.grad = gradient.toDoubleArray();
        backwardImpl(retainGraph);
    }

    void backwardImpl() {
        backwardImpl(false);
    }

    void backwardImpl(boolean retainGraph) {
        if (IN_BACKWARD_IMPL.get()) {
            backwardImplLocal(retainGraph);
            return;
        }
        IN_BACKWARD_IMPL.set(true);
        try {
            ArrayList<RereDiffTensor> order = TOPO_LIST.get();
            order.clear();
            HashSet<RereDiffTensor> visited = TOPO_SET.get();
            visited.clear();
            buildTopo(order, visited);
            // Zero intermediate gradients before accumulation
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                if (v != this) v.grad = null;
            }
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                if (v.grad != null && v.backwardFn != null) {
                    v.backwardFn.accept(v);
                }
            }
            // IC5: when the grad-assertion debug gate is on, suppress graph release so the
            // post-backward maybeAssertGrads() can traverse the live graph to inspect leaf
            // gradients. Hot path (gate off) is unaffected — still releases immediately.
            if (!retainGraph && !assertGradsEnabled()) {
                // Release graph references so GC can reclaim intermediate nodes immediately.
                // After backward, only gradient values matter — graph edges are stale.
                for (int i = order.size() - 1; i >= 0; i--) {
                    RereDiffTensor v = order.get(i);
                    if (v != this && !v.isLeaf) {
                        v.inputs = null;
                        v.backwardFn = null;
                        v.symbolicBackwardFn = null;
                    }
                }
            }
        } finally {
            IN_BACKWARD_IMPL.set(false);
            TOPO_LIST.get().clear();
            TOPO_SET.get().clear();
            AutodiffBufferPool.cleanupThread();
        }
    }

    /**
     * Phase 6.8 (IC7): subgraph-isolated backward. Propagates gradients from this root
     * down the topo order but <b>stops at the given nodes</b> — each {@code stopAt} node
     * receives its gradient from upstream (so it is readable after the call) but does NOT
     * propagate to its own inputs, acting as a leaf for this pass. The graph is retained
     * (this is a diagnostic tool, not a training hot path).
     *
     * <p>Enables per-layer gradient inspection without rerunning the whole graph: dl's
     * {@code GradientChainValidator} can validate each layer's boundary gradient in one
     * backward per boundary (O(depth)) instead of rerunning forward+backward from each
     * layer (O(depth²)). The root's gradient is seeded with ones (scalar-loss semantics);
     * to seed a custom gradient, set {@link #grad} before calling.</p>
     *
     * @param stopAt nodes where propagation halts (their inputs receive no gradient this
     *               pass); null or empty = standard full backward (retaining the graph)
     */
    public void backwardStopAt(java.util.Set<RereDiffTensor> stopAt) {
        if (!requiresGrad) return;
        int n = (int) value.totalSize();
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);
        this.grad = ones;
        boolean outer = !IN_BACKWARD_IMPL.get();
        if (outer) IN_BACKWARD_IMPL.set(true);
        try {
            ArrayList<RereDiffTensor> order = new ArrayList<>();
            HashSet<RereDiffTensor> visited = new HashSet<>();
            buildTopo(order, visited);
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                if (v != this) v.grad = null;
            }
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                // A stopAt node keeps the grad its consumer pushed into it, but does not
                // invoke its own backwardFn — so grad never reaches its inputs. The root
                // (this) always propagates even if mistakenly in stopAt.
                if (v != this && stopAt != null && stopAt.contains(v)) continue;
                if (v.grad != null && v.backwardFn != null) {
                    v.backwardFn.accept(v);
                }
            }
            // Retain graph — diagnostic tool, do not release inputs/backwardFn.
        } finally {
            if (outer) {
                IN_BACKWARD_IMPL.set(false);
                AutodiffBufferPool.cleanupThread();
            }
        }
    }

    /** Reentrant-safe backward using local collections — avoids corrupting the outer
     *  backwardImpl()'s ThreadLocal TOPO_LIST/TOPO_SET during nested backward(). */
    private void backwardImplLocal(boolean retainGraph) {
        try {
            ArrayList<RereDiffTensor> order = new ArrayList<>();
            HashSet<RereDiffTensor> visited = new HashSet<>();
            buildTopo(order, visited);
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                if (v != this) v.grad = null;
            }
            for (int i = order.size() - 1; i >= 0; i--) {
                RereDiffTensor v = order.get(i);
                if (v.grad != null && v.backwardFn != null) {
                    v.backwardFn.accept(v);
                }
            }
            // IC5: suppress release when the grad-assertion debug gate is on (see backwardImpl).
            if (!retainGraph && !assertGradsEnabled()) {
                // Release graph references to prevent cross-iteration memory accumulation.
                for (int i = order.size() - 1; i >= 0; i--) {
                    RereDiffTensor v = order.get(i);
                    if (v != this && !v.isLeaf) {
                        v.inputs = null;
                        v.backwardFn = null;
                        v.symbolicBackwardFn = null;
                    }
                }
            }
        } finally {
            AutodiffBufferPool.cleanupThread();
        }
    }

    /**
     * Propagate gradient backward through this tensor's sub-graph without zeroing
     * this tensor's own gradient. Uses local collections (not ThreadLocal).
     *
     * <p>Called by {@link ODEDiffTensor} during adjoint sensitivity computation.
     */
    public void propagateGrad() {
        if (this.grad == null || !requiresGrad) return;

        ArrayList<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        buildTopo(order, visited);

        // Zero intermediate gradients (skip root — its grad was set by the caller)
        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor v = order.get(i);
            if (v != this) v.grad = null;
        }
        // Propagate backward through sub-graph INCLUDING the root.
        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor v = order.get(i);
            if (v.grad != null && v.backwardFn != null) {
                v.backwardFn.accept(v);
            }
        }
        // Release graph references to prevent cross-iteration memory accumulation.
        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor v = order.get(i);
            if (v != this && !v.isLeaf) {
                v.inputs = null;
                v.backwardFn = null;
                v.symbolicBackwardFn = null;
            }
        }
    }

    /**
     * Debug hook (IC5): after {@code backward()}, assert every {@code requiresGrad} leaf
     * in this graph received a non-null, non-trivially-zero gradient. This is the math-side
     * detector for the "loss looks normal but the model isn't learning" failure mode — a
     * leaf whose gradient never arrived (broken backward chain, native exec that fell back
     * without writing grads, a broadcast-reduction bug) is surfaced here with the op-tag
     * chain from root to that leaf for context.
     *
     * <p>Traverses the live graph, so it requires the graph to still be intact: either call
     * it after {@code backward(true)}, or enable {@code -Dyishape.assert.grads=true} (which
     * suppresses graph release so the auto-run after {@code backward()} can traverse).</p>
     *
     * <p>The dl {@code DimensionIntegrityChecker} may delegate to this. Throws
     * {@link IllegalStateException} naming the offending leaf + root→leaf op chain.</p>
     *
     * @param zeroTolerance at 0.0 (default) only a {@code null} gradient fails; a positive
     *                      value additionally flags leaves whose gradient max-abs is
     *                      {@code <= zeroTolerance} (i.e. effectively all-zero)
     */
    public void assertAllLeavesHaveGrads(double zeroTolerance) {
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        buildTopo(order, visited);
        // parent map for root→leaf op-chain reconstruction (first parent wins = path from root).
        java.util.Map<RereDiffTensor, RereDiffTensor> parent = new java.util.HashMap<>();
        List<RereDiffTensor> leaves = new ArrayList<>();
        for (RereDiffTensor v : order) {
            if (v.isLeaf && v.requiresGrad) leaves.add(v);
            if (v.inputs != null) {
                for (RereDiffTensor inp : v.inputs) parent.putIfAbsent(inp, v);
            }
        }
        List<String> offenders = new ArrayList<>();
        for (RereDiffTensor v : leaves) {
            if (v.grad == null) {
                offenders.add(formatGradOffender(v, parent, "null gradient"));
                continue;
            }
            // Only run the all-zero check when a positive tolerance is given: at 0.0 a
            // legitimately-zero gradient (e.g. a leaf multiplied by zeros upstream) must
            // NOT be flagged — only a missing (null) gradient is a backward-chain bug.
            if (zeroTolerance > 0.0) {
                double maxAbs = 0.0;
                for (double g : v.grad) {
                    double a = Math.abs(g);
                    if (a > maxAbs) maxAbs = a;
                }
                if (maxAbs <= zeroTolerance) {
                    offenders.add(formatGradOffender(v, parent,
                        "all-zero gradient (maxAbs=" + maxAbs + ")"));
                }
            }
        }
        if (!offenders.isEmpty()) {
            throw new IllegalStateException(
                "assertAllLeavesHaveGrads FAILED for root op='"
                + (opTag != null ? opTag : "?")
                + "' shape=" + Arrays.toString(shape())
                + " — " + offenders.size() + " requiresGrad leaf/leaves missing gradient:\n  "
                + String.join("\n  ", offenders));
        }
    }

    /** Convenience: default zeroTolerance = 0.0 (only a null gradient fails). */
    public void assertAllLeavesHaveGrads() {
        assertAllLeavesHaveGrads(0.0);
    }

    /**
     * If {@code -Dyishape.assert.grads=true}, run {@link #assertAllLeavesHaveGrads()} after
     * every {@code backward()}. Off by default (graph-wide traversal is too costly for the
     * hot path). Read dynamically so it can be toggled without recompile.
     */
    private void maybeAssertGrads() {
        if (!assertGradsEnabled()) return;
        assertAllLeavesHaveGrads();
    }

    /**
     * Dynamic read of {@code -Dyishape.assert.grads} (default false). NOT baked into a
     * static final — baking would freeze the value at class-init and make runtime
     * {@code System.setProperty} ineffective (the same init-order footgun that broke
     * GPU/HPC/SIMD thresholds; see static-final-property-baking-init-order-bug memory).
     */
    private static boolean assertGradsEnabled() {
        return Boolean.parseBoolean(System.getProperty("yishape.assert.grads", "false"));
    }

    /** Build a human-readable root→leaf op-tag chain for an offending leaf. */
    private String formatGradOffender(RereDiffTensor leaf,
                                      java.util.Map<RereDiffTensor, RereDiffTensor> parent,
                                      String reason) {
        LinkedList<String> chain = new LinkedList<>();
        RereDiffTensor cur = leaf;
        java.util.HashSet<RereDiffTensor> seen = new java.util.HashSet<>();
        while (cur != null && seen.add(cur)) {
            chain.addFirst(cur.opTag != null ? cur.opTag : "?");
            cur = parent.get(cur);
        }
        return "leaf[shape=" + Arrays.toString(leaf.shape()) + "] op-chain "
            + String.join("→", chain) + " : " + reason;
    }

    /**
     * Runs backward propagation on a pre-built topological order without destroying the graph.
     * Used by {@link com.yishape.lab.math.autodiff.vjp.VjpFunctionImpl} for reentrant backward
     * calls where the computation graph must survive across multiple {@code apply()} invocations.
     *
     * <p>Unlike {@link #backwardImpl()}, this method does NOT nullify intermediate node
     * {@code inputs} and {@code backwardFn}, preserving the graph for reuse.</p>
     *
     * @param order pre-built topological order (leaves first, root last)
     */
    public static void runBackwardOnOrder(List<RereDiffTensor> order) {
        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor v = order.get(i);
            if (v.grad != null && v.backwardFn != null) {
                v.backwardFn.accept(v);
            }
        }
    }

    /** Iterative DFS post-order topological sort. */
    public void buildTopo(List<RereDiffTensor> order, HashSet<RereDiffTensor> visited) {
        // Primitive stack eliminates Object[] + Boolean boxing (was ~2-3µs per call for 55 nodes).
        // Initial capacity 64 covers most graphs without resize.
        RereDiffTensor[] stack = new RereDiffTensor[64];
        byte[] state = new byte[64];  // 0=pending, 1=children_pushed
        int sp = 0;  // stack pointer
        stack[sp] = this;
        state[sp] = 0;
        sp++;
        while (sp > 0) {
            RereDiffTensor node = stack[sp - 1];
            if (state[sp - 1] == 0) {
                state[sp - 1] = 1;
                if (!visited.add(node)) { sp--; continue; }
                var inputs = node.inputs;
                // Guard: inputs may be null if the graph was released after backward()
                // (see backwardImpl() lines 285-292). Nodes with null inputs are terminal
                // — they have no predecessors to traverse.
                if (inputs != null) {
                    for (int i = inputs.size() - 1; i >= 0; i--) {
                        RereDiffTensor inp = inputs.get(i);
                        if (!visited.contains(inp)) {
                            if (sp >= stack.length) {
                                stack = java.util.Arrays.copyOf(stack, stack.length * 2);
                                state = java.util.Arrays.copyOf(state, state.length * 2);
                            }
                            stack[sp] = inp;
                            state[sp] = 0;
                            sp++;
                        }
                    }
                }
            } else {
                sp--;
                order.add(node);
            }
        }
    }

    @Override
    public void zeroGradient() {
        this.grad = null;
        // Also release graph references so GC can reclaim intermediate nodes.
        if (!this.isLeaf) {
            this.inputs = null;
            this.backwardFn = null;
            this.symbolicBackwardFn = null;
        }
    }

    /**
     * Zero this tensor's own gradient value ONLY, preserving the computation graph.
     *
     * <p>Unlike {@link #zeroGradient()}, this does <em>not</em> release graph references
     * ({@code inputs}, {@code backwardFn}, {@code symbolicBackwardFn}). Use this when you
     * need to clear gradients between accumulation steps but intend to call
     * {@link #backward()} again on the same graph.</p>
     *
     * <p>Note: {@link #backwardImpl()} already destroys graph edges on non-leaf nodes
     * after each backward pass (lines 298-305). This method only zeroes the gradient
     * data without touching graph structure.</p>
     */
    public void zeroGradValue() {
        this.grad = null;
    }

    /**
     * Detach this tensor and all reachable non-leaf nodes from the computation graph.
     *
     * <p>After calling this method, {@link #backward()} will have no effect because all
     * graph edges ({@code inputs}, {@code backwardFn}, {@code symbolicBackwardFn}) have
     * been released. Use this to explicitly free graph memory before GC runs.</p>
     */
    public void detachGraph() {
        java.util.ArrayDeque<RereDiffTensor> queue = new java.util.ArrayDeque<>();
        java.util.HashSet<RereDiffTensor> seen = new java.util.HashSet<>();
        queue.add(this);
        while (!queue.isEmpty()) {
            RereDiffTensor node = queue.poll();
            if (!seen.add(node)) continue;
            if (node.inputs != null && !node.isLeaf) {
                for (RereDiffTensor inp : node.inputs) {
                    if (inp != null && !seen.contains(inp)) queue.add(inp);
                }
                node.inputs = null;
            }
            node.backwardFn = null;
            node.symbolicBackwardFn = null;
        }
    }

    @Override
    public void clipGradNorm(double maxNorm) {
        if (grad == null || !requiresGrad || maxNorm <= 0) return;
        double[] g = grad;
        // L2 norm via DOT(g, g) = Σ g[i]² — no temporary square array allocated.
        double norm = Math.sqrt(COMPUTER.binaryReduceOperate(g, g, BinaryReduceOperation.DOT));
        if (norm > maxNorm) {
            double scale = maxNorm / norm;
            // In-place scalar multiply: no temp array, no copy-back.
            COMPUTER.binaryOperateInPlace(g, scale, BinaryOperation.MULTIPLY);
        }
    }

    @Override
    public void clipGradValue(double maxValue) {
        if (grad == null || !requiresGrad || maxValue <= 0) return;
        COMPUTER.clampInPlace(grad, -maxValue, maxValue);
    }

    private static final DoubleVectorComputer COMPUTER = new DoubleVectorComputer();

    @Override
    public IDiffVector flattenGrad() {
        if (grad == null) return null;
        double[] g = grad.clone();
        return new RereDiffVector(new RereDiffTensor(g, new int[]{g.length}));
    }

    @Override
    public IDiffVector flattenValue() {
        return new RereDiffVector(this);
    }

    @Override
    public IDiffTensor detach() {
        RereDiffTensor detached = new RereDiffTensor(value.toDoubleArray(), shape());
        detached.setRequiresGrad(false);
        detached.opTag = "detach";
        return detached;
    }

    @Override
    public IDiffTensor clone() {
        if (!requiresGrad) return toNonDiff(new RereDoubleTensor(value.toDoubleArray(), shape()));
        RereDiffTensor cloned = new RereDiffTensor(value.toDoubleArray(), shape());
        cloned.requiresGrad = true;
        return cloned;
    }

    @Override
    public boolean requiresGrad() { return requiresGrad; }

    @Override
    public IDiffTensor setRequiresGrad(boolean requiresGrad) {
        this.requiresGrad = requiresGrad;
        if (!requiresGrad && isLeaf) this.grad = null;
        return this;
    }

    @Override
    public IDoubleTensor grad() {
        if (grad == null) return null;
        return new RereDoubleTensor(grad, shape());
    }

    /**
     * Accumulate gradient into this node.
     * On first call, clones the incoming array to prevent caller-side mutation
     * from silently corrupting the stored gradient (alias protection).
     * On subsequent calls, accumulates via in-place ADD (zero-allocation:
     * SIMD Vector API or SISD parallel loop writes directly into grad).
     */
    public void accGrad(double[] incoming) {
        // grad is authoritative-length = value.totalSize() (the logical element count,
        // NOT value.getStorageData().length, which is larger for views — see class
        // Javadoc). incoming may be a slab-padded pool buffer or a view's oversized
        // storage; slice/bound to the expected length to avoid OOB and the
        // binaryOperateInPlace length-mismatch crash (M15).
        int expected = (value != null) ? (int) value.totalSize() : incoming.length;
        if (grad == null) {
            grad = (incoming.length == expected)
                ? incoming.clone()
                : Arrays.copyOf(incoming, expected);
        } else {
            int n = Math.min(grad.length, incoming.length);
            COMPUTER.binaryOperateInPlace(grad, 0, incoming, 0, n, BinaryOperation.ADD);
        }
    }

    /**
     * Accumulate gradient from a pooled buffer, then release the buffer.
     * On first call, copies the buffer into a new owned array and releases the pooled buffer.
     * On subsequent calls, accumulates in-place and releases the pooled buffer.
     * Pattern: acquire from pool → fill → accGradFromPooled → auto release.
     */
    public void accGradFromPooled(double[] pooledBuf, int n) {
        if (grad != null) {
            double[] g = grad;
            // D3: avoid copyOf when buffer is already exact size; only slice when slab-aligned pool oversizes
            double[] sliced = (pooledBuf.length == n) ? pooledBuf : Arrays.copyOf(pooledBuf, n);
            AutodiffBufferPool.release(pooledBuf);
            grad = COMPUTER.binaryOperate(g, sliced, BinaryOperation.ADD);
        } else {
            double[] dx = new double[n];
            System.arraycopy(pooledBuf, 0, dx, 0, n);
            AutodiffBufferPool.release(pooledBuf);
            accGrad(dx);
        }
    }

    /**
     * Apply native-execution gradients to a set of leaves — the explicit grad-write
     * step paired with the pure (copy-on-execute) native executors
     * ({@code GpuGraphExecutor.tryExecutePure} / {@code HpcGraphExecutor.tryExecutePure}).
     *
     * <p>{@code leaves} and {@code grads} must be aligned 1:1 and were already
     * length-validated by the executor. The caller is responsible for grad
     * discipline: zero the leaves' grads first (e.g. {@code model.zeroGrad()}) when
     * a fresh accumulation is intended, since {@link #accGrad} ADDs in place on
     * subsequent calls. {@code accGrad} clones on first call, so the native-owned
     * grad arrays are not aliased into the leaves.
     *
     * @param leaves the leaves to accumulate onto
     * @param grads  per-leaf gradients, aligned 1:1 with {@code leaves}
     */
    public static void applyNativeGrads(java.util.List<RereDiffTensor> leaves, java.util.List<double[]> grads) {
        int n = Math.min(leaves.size(), grads.size());
        for (int i = 0; i < n; i++) {
            leaves.get(i).accGrad(grads.get(i));
        }
    }

    // ==================== toNonDiff ====================

    public IDiffTensor toNonDiff(IDoubleTensor t) {
        if (t instanceof RereDiffTensor rdt) return rdt;
        if (t instanceof ConstantDiffTensor cdt) return cdt;
        if (t instanceof RereDoubleTensor rdt) return new ConstantDiffTensor(rdt);
        return new ConstantDiffTensor(new RereDoubleTensor(t.toDoubleArray(), t.shape()));
    }

    // ==================== sum() — override default to avoid flattenValue cycle ====================

    @Override
    public IDiffTensor sum() {
        if (!requiresGrad) {
            // Scalar sum for non-differentiable tensors — delegate to value's sumAll
            double total = value.sumAll();
            return toNonDiff(new RereDoubleTensor(new double[]{total}, new int[]{1}));
        }
        // Pattern fusion: detect common unaryOp + sum patterns
        IDiffTensor fused = tryFuseSum();
        if (fused != null) return fused;

        double total = value.sumAll();
        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor input = self.inputs.get(0);
            int m = (int) input.value.totalSize();
            double[] inGrad = AutodiffBufferPool.acquire(m);
            Arrays.fill(inGrad, self.grad[0]);
            input.accGradFromPooled(inGrad, m);
        };
        RereDiffTensor result = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(this), bw, "sum");
        // tape-of-tape: d²(sum)/dx² = 0. Connect to input via mul(0) so
        // MixedMode.hvp() gradients can flow back (as zero) to primal variables.
        RereDiffTensor xRefSumResult = this;
        int[] sumShape = shape().clone();
        result.symbolicBackwardFn = g -> {
            double[] ones = new double[(int) xRefSumResult.value().totalSize()];
            java.util.Arrays.fill(ones, 1.0);
            return new IDiffTensor[]{
                g.mul(xRefSumResult.mul(0.0).add(IDiffTensor.constantTensor(ones, sumShape)))
            };
        };
        return result;
    }

    // ==================== mean() — full-reduce mean, reuses sum/mean fusion ====================

    /**
     * Mean of all elements → scalar tensor (shape [1]). The canonical graph
     * definition lives here so vector/matrix facades delegate instead of
     * reimplementing fusion. For rank-1 (the vector case) it reuses
     * {@link #tryFuseMeanDim(int, boolean)} which produces the same fused
single nodes the old vector-level mean() did (squareMean/expMean/…) and
the native "mean" op for the non-fused case — identical graph structure,
GPU/HPC dispatch unchanged.
     */
    @Override
    public IDiffTensor mean() {
        long n = value.totalSize();
        if (!requiresGrad) {
            return toNonDiff(new RereDoubleTensor(new double[]{value.sumAll() / n}, new int[]{1}));
        }
        // Rank-1: reuse canonical unary+mean fusion (squareMean/expMean/…).
        if (rank() == 1) {
            IDiffTensor fused = tryFuseMeanDim(0, false);
            if (fused != null) return fused;
            // Non-fused rank-1: single "mean" node (native GPU/HPC mean op),
            // NOT sum()+div(n) — backends expect "mean" to receive the raw tensor.
            int m = (int) n;
            double meanVal = value.sumAll() / n;
            double invN = 1.0 / n;
            Consumer<RereDiffTensor> bw = self -> {
                RereDiffTensor input = self.inputs.get(0);
                int mm = (int) input.value.totalSize();
                double[] inGrad = AutodiffBufferPool.acquire(mm);
                Arrays.fill(inGrad, 0, mm, self.grad[0] * invN);
                input.accGradFromPooled(inGrad, mm);
            };
            RereDiffTensor rt = new RereDiffTensor(new double[]{meanVal}, new int[]{1}, List.of(this), bw, "mean");
            rt.exportShape = new int[]{1};
            // tape-of-tape: d(mean)/dx = 1/n broadcast; required for AD.grad().
            double[] symFactor = new double[m];
            Arrays.fill(symFactor, invN);
            int[] shapeCopy = shape().clone();
            rt.symbolicBackwardFn = g -> new IDiffTensor[]{
                g.mul(IDiffTensor.constantTensor(symFactor, shapeCopy))
            };
            return rt;
        }
        // rank > 1 full-reduce: general fallback, still fused via sum().
        return sum().div(n);
    }

    /** Try to fuse unaryOp + sum into a single node. Returns null if no fusion pattern matches. */
    private IDiffTensor tryFuseSum() {
        if (inputs.size() != 1) return null;
        RereDiffTensor x = inputs.get(0);
        if (x == null) return null;
        if (!x.requiresGrad) return null;
        int m = (int) x.value.totalSize();
        double total = 0;
        for (int i = 0; i < m; i++) total += value.linearGet(i);
        double[] xData = x.value.toDoubleArray();

        // square().sum()
        if ("square".equals(opTag)) {
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = 2.0 * g * xData[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("square", "sum"));
            r.exportShape = x.shape();
            // Symbolic backward for tape-of-tape: d/dx 2*x = 2, use x_ref for
            // chain-rule propagation. 2.0 * g broadcast via scalar-op mul.
            RereDiffTensor xRefSq = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(2.0).mul(xRefSq)};
            return r;
        }
        // relu().sum()
        if ("relu".equals(opTag)) {
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = xData[i] > 0 ? g : 0;
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("relu", "sum"));
            r.exportShape = x.shape();
            double[] reluFactor = new double[m];
            for (int i = 0; i < m; i++) reluFactor[i] = xData[i] > 0 ? 1.0 : 0.0;
            // tape-of-tape: d²relu/dx² = 0. Connect factor to x via mul(0)
            // so gradient can flow (as zero) back to primal variables.
            double[] rfCopy = reluFactor;
            int[] rfShape = x.shape().clone();
            RereDiffTensor xRefRelu = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{
                g.mul(xRefRelu.mul(0.0).add(IDiffTensor.constantTensor(rfCopy, rfShape)))
            };
            return r;
        }
        // exp().sum()
        if ("exp".equals(opTag)) {
            double[] eData = value.toDoubleArray(); // already computed exp(x)
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * eData[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("exp", "sum"));
            r.exportShape = x.shape();
            // tape-of-tape: d²(exp(x)·sum)/dx² = exp(x). Use x.exp() to preserve
            // graph connection for MixedMode.hvp().
            RereDiffTensor xRefExp = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{ g.mul(xRefExp.exp()) };
            return r;
        }
        // sigmoid().sum()
        if ("sigmoid".equals(opTag)) {
            double[] sData = value.toDoubleArray(); // sigmoid(x)
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * sData[i] * (1.0 - sData[i]);
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("sigmoid", "sum"));
            r.exportShape = x.shape();
            // tape-of-tape: d²σ(x)/dx² = σ(x)(1-σ(x))(1-2σ(x)).
            // Use tensor ops on x so MixedMode.hvp() gradients flow back.
            RereDiffTensor xRefSig = x;
            r.symbolicBackwardFn = g -> {
                IDiffTensor s = xRefSig.sigmoid();
                return new IDiffTensor[]{ g.mul(s).mul(s.neg().add(1.0)) };
            };
            return r;
        }
        // abs().sum()
        if ("abs".equals(opTag)) {
            // sign(x): +1 for x>0, -1 for x<0, 0 for x=0 (subgradient at 0).
            // Computed ONCE at forward and reused by both backward and symbolic backward
            // (BUG-6: previously recomputed per backward pass and again for absFactor).
            double[] signArr = COMPUTER.universalOperate(xData, UniversalOperation.SIGN, 0);
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] grad = COMPUTER.binaryOperate(signArr, g, BinaryOperation.MULTIPLY);
                x.accGradFromPooled(grad, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("abs", "sum"));
            r.exportShape = x.shape();
            // d²abs/dx² = 0 (Dirac delta at x=0, zero everywhere else).
            // Zeroed via mul(0); factor values are irrelevant except x=0 convention.
            // tape-of-tape: d²abs/dx² = 0. Connect factor to x via mul(0).
            double[] afCopy = signArr;
            int[] afShape = x.shape().clone();
            RereDiffTensor xRefAbs = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{
                g.mul(xRefAbs.mul(0.0).add(IDiffTensor.constantTensor(afCopy, afShape)))
            };
            return r;
        }
        // tanh().sum()
        if ("tanh".equals(opTag)) {
            double[] tData = value.toDoubleArray(); // tanh(x)
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * (1.0 - tData[i] * tData[i]);
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("tanh", "sum"));
            r.exportShape = x.shape();
            // tape-of-tape: d²tanh(x)/dx² = -2·tanh(x)·(1-tanh²(x)).
            // Use tensor ops on x so MixedMode.hvp() gradients flow back.
            RereDiffTensor xRefTanh = x;
            r.symbolicBackwardFn = g -> {
                IDiffTensor t = xRefTanh.tanh();
                return new IDiffTensor[]{ g.mul(t.square().neg().add(1.0)) };
            };
            return r;
        }
        // silu().sum()
        if ("silu".equals(opTag)) {
            // d(silu)/dx = σ(x) + x·σ(x)·(1-σ(x)); compute the factor ONCE at forward
            // and reuse in backward (PERF-5: previously recomputed Math.exp per backward).
            double[] siluFactor = new double[m];
            for (int i = 0; i < m; i++) {
                double xi = xData[i];
                double sig = 1.0 / (1.0 + Math.exp(-xi));
                siluFactor[i] = sig + xi * sig * (1.0 - sig);
            }
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * siluFactor[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("silu", "sum"));
            r.exportShape = x.shape();
            // tape-of-tape: use tensor ops on x so MixedMode.hvp() gradients flow back.
            RereDiffTensor xRefSilu = x;
            r.symbolicBackwardFn = g -> {
                IDiffTensor s = xRefSilu.sigmoid();
                return new IDiffTensor[]{ g.mul(s.add(xRefSilu.mul(s).mul(s.neg().add(1.0)))) };
            };
            return r;
        }
        // log().sum()
        if ("log".equals(opTag)) {
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g / xData[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("log", "sum"));
            r.exportShape = x.shape();
            // tape-of-tape: d²log(x)/dx² = -1/x². Use x.reciprocal() so
            // MixedMode.hvp() gradients flow back through the symbolic graph.
            RereDiffTensor xRefLog = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{ g.mul(xRefLog.reciprocal()) };
            return r;
        }
        // pow(n).sum()
        // scalarParam = exponent n for pow, forwarded to GPU/HPC via JSON "scalar" field.
        // Backward: d/dx n · x^(n-1) per element, broadcast to input shape.
        double scalarP = scalarParam; // capture scalarParam (exponent n)
        if ("pow".equals(opTag) && !Double.isNaN(scalarP)) {
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * scalarP * Math.pow(xData[i], scalarP - 1);
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("pow", "sum"));
            r.exportShape = x.shape();
            r.scalarParam = scalarP;  // op parameter (exponent), NOT batchSize
            // Symbolic backward for tape-of-tape: d/dx n*x^(n-1)
            // Use the original input tensor x_ref so second derivatives flow back.
            RereDiffTensor xRefPw = x;
            double nCaptured = scalarP;
            if (nCaptured == 1.0) {
                r.symbolicBackwardFn = g -> new IDiffTensor[]{g};
            } else if (nCaptured == 2.0) {
                r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(2.0).mul(xRefPw)};
            } else if (nCaptured == 3.0) {
                r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(3.0).mul(xRefPw.pow(2))};
            } else {
                r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(nCaptured).mul(xRefPw.pow(nCaptured - 1))};
            }
            return r;
        }
        // -- gelu().sum() --
        if ("gelu".equals(opTag)) {
            // d(gelu)/dx factor computed ONCE at forward and reused in backward
            // (PERF-5: previously Math.tanh recomputed per backward pass).
            int[] geluShape = x.shape().clone();
            double[] geluFactor = new double[m];
            for (int i = 0; i < m; i++) {
                double xi = xData[i];
                double c = 0.7978845608028654; // sqrt(2/PI)
                double arg = c * (xi + 0.044715 * xi * xi * xi);
                double t = Math.tanh(arg);
                double dt = 1.0 - t * t;
                double darg = c * (1.0 + 3.0 * 0.044715 * xi * xi);
                geluFactor[i] = 0.5 * (1.0 + t) + 0.5 * xi * dt * darg;
            }
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * geluFactor[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("gelu", "sum"));
            r.exportShape = x.shape();
            RereDiffTensor xRefGelu = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefGelu.mul(0.0).add(IDiffTensor.constantTensor(geluFactor, geluShape)))};
            return r;
        }
        // -- mish().sum() --
        if ("mish".equals(opTag)) {
            // d(mish)/dx factor computed ONCE at forward and reused in backward
            // (PERF-5: previously log1p/exp/tanh recomputed per backward pass).
            int[] mishShape = x.shape().clone();
            double[] mishFactor = new double[m];
            for (int i = 0; i < m; i++) {
                double xi = xData[i];
                double sp = Math.log1p(Math.exp(xi));
                double t = Math.tanh(sp);
                double sig = 1.0 / (1.0 + Math.exp(-xi));
                mishFactor[i] = t + xi * (1.0 - t * t) * sig;
            }
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = g * mishFactor[i];
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("mish", "sum"));
            r.exportShape = x.shape();
            RereDiffTensor xRefMish = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefMish.mul(0.0).add(IDiffTensor.constantTensor(mishFactor, mishShape)))};
            return r;
        }
        // -- sin().sum() --
        if ("sin".equals(opTag)) {
            // d/dx sin(x) = cos(x); scale by upstream grad g. Accelerated via
            // universalOperate(COS) + binaryOperate(MULTIPLY) — no hand-written loop,
            // no forward-captured pool scratch (C4: each backward pass allocates its
            // own grad array, released by accGradFromPooled).
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] cosX = COMPUTER.universalOperate(xData, UniversalOperation.COS, 0);
                double[] grad = COMPUTER.binaryOperate(cosX, g, BinaryOperation.MULTIPLY);
                x.accGradFromPooled(grad, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("sin", "sum"));
            r.exportShape = x.shape();
            int[] sinShape = x.shape().clone();
            double[] sinFactor = new double[m];
            for (int i = 0; i < m; i++) sinFactor[i] = Math.cos(xData[i]);
            RereDiffTensor xRefSin = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefSin.mul(0.0).add(IDiffTensor.constantTensor(sinFactor, sinShape)))};
            return r;
        }
        // -- cos().sum() --
        if ("cos".equals(opTag)) {
            // d/dx cos(x) = -sin(x); scale by upstream grad g. Accelerated via
            // universalOperate(SIN) + binaryOperate(MULTIPLY by -g) — no hand-written
            // loop, no forward-captured pool scratch (C4).
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] sinX = COMPUTER.universalOperate(xData, UniversalOperation.SIN, 0);
                double[] grad = COMPUTER.binaryOperate(sinX, -g, BinaryOperation.MULTIPLY);
                x.accGradFromPooled(grad, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("cos", "sum"));
            r.exportShape = x.shape();
            int[] cosShape = x.shape().clone();
            double[] cosFactor = new double[m];
            for (int i = 0; i < m; i++) cosFactor[i] = -Math.sin(xData[i]);
            RereDiffTensor xRefCos = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefCos.mul(0.0).add(IDiffTensor.constantTensor(cosFactor, cosShape)))};
            return r;
        }
        // -- leakyRelu().sum() --
        if ("leakyRelu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 0.01 : scalarParam;
            double a = alpha;
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = xData[i] > 0 ? g : g * a;
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("leakyRelu", "sum"));
            r.exportShape = x.shape();
            int[] lrShape = x.shape().clone();
            double[] lrFactor = new double[m];
            for (int i = 0; i < m; i++) lrFactor[i] = xData[i] > 0 ? 1.0 : a;
            RereDiffTensor xRefLR = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefLR.mul(0.0).add(IDiffTensor.constantTensor(lrFactor, lrShape)))};
            return r;
        }
        // -- elu().sum() --
        if ("elu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 1.0 : scalarParam;
            double a = alpha;
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = xData[i] > 0 ? g : g * a * Math.exp(xData[i]);
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("elu", "sum"));
            r.exportShape = x.shape();
            int[] eluShape = x.shape().clone();
            double[] eluFactor = new double[m];
            for (int i = 0; i < m; i++) eluFactor[i] = xData[i] > 0 ? 1.0 : a * Math.exp(xData[i]);
            RereDiffTensor xRefElu = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefElu.mul(0.0).add(IDiffTensor.constantTensor(eluFactor, eluShape)))};
            return r;
        }
        // -- selu().sum() --
        if ("selu".equals(opTag)) {
            final double seluLambda = 1.0507009873554804934193349852946;
            final double seluAlpha = 1.6732632423543772848170429916717;
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++)
                    dxBuf[i] = xData[i] > 0 ? g * seluLambda : g * seluLambda * seluAlpha * Math.exp(xData[i]);
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("selu", "sum"));
            r.exportShape = x.shape();
            int[] seluShape = x.shape().clone();
            double[] seluFactor = new double[m];
            for (int i = 0; i < m; i++)
                seluFactor[i] = xData[i] > 0 ? seluLambda : seluLambda * seluAlpha * Math.exp(xData[i]);
            RereDiffTensor xRefSelu = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefSelu.mul(0.0).add(IDiffTensor.constantTensor(seluFactor, seluShape)))};
            return r;
        }
        // -- softplus().sum() --
        if ("softplus".equals(opTag)) {
            // d/dx softplus(x) = sigmoid(x); scale by upstream grad g. Accelerated
            // via universalOperate(SIGMOID) + binaryOperate(MULTIPLY) — no hand-written
            // loop, no forward-captured pool scratch (C4).
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] sig = COMPUTER.universalOperate(xData, UniversalOperation.SIGMOID, 0);
                double[] grad = COMPUTER.binaryOperate(sig, g, BinaryOperation.MULTIPLY);
                x.accGradFromPooled(grad, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("softplus", "sum"));
            r.exportShape = x.shape();
            int[] spShape = x.shape().clone();
            double[] spFactor = new double[m];
            for (int i = 0; i < m; i++) spFactor[i] = 1.0 / (1.0 + Math.exp(-xData[i]));
            RereDiffTensor xRefSP = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefSP.mul(0.0).add(IDiffTensor.constantTensor(spFactor, spShape)))};
            return r;
        }
        // -- hardtanh().sum() --
        if ("hardtanh".equals(opTag)) {
            double hmin = Double.isNaN(scalarParam) ? -1.0 : scalarParam;
            double hmax = Double.isNaN(scalarParam2) ? 1.0 : scalarParam2;
            double mn = hmin, mx = hmax;
            Consumer<RereDiffTensor> bw = self -> {
                double g = self.grad[0];
                double[] dxBuf = AutodiffBufferPool.acquire(m);
                for (int i = 0; i < m; i++) dxBuf[i] = (xData[i] >= mn && xData[i] <= mx) ? g : 0;
                x.accGradFromPooled(dxBuf, m);
            };
            RereDiffTensor r = new RereDiffTensor(new double[]{total}, new int[]{1}, List.of(x), bw, GraphOpSchema.FusedTag.of("hardtanh", "sum"));
            r.exportShape = x.shape();
            int[] htShape = x.shape().clone();
            double[] htFactor = new double[m];
            for (int i = 0; i < m; i++) htFactor[i] = (xData[i] >= mn && xData[i] <= mx) ? 1.0 : 0.0;
            RereDiffTensor xRefHT = x;
            r.symbolicBackwardFn = g -> new IDiffTensor[]{g.mul(xRefHT.mul(0.0).add(IDiffTensor.constantTensor(htFactor, htShape)))};
            return r;
        }
        return null;
    }

    /** Try to fuse unaryOp + sum(dim) into a single fused node. Returns null if no pattern matches. */
    public IDiffTensor tryFuseSumDim(int dim, boolean keepdim) {
        if (inputs.size() != 1) return null;
        RereDiffTensor x = inputs.get(0);
        if (x == null || !x.requiresGrad) return null;
        int[] s = shape();
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= s[i];
        int reduce = s[dim];
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= s[i];
        int total = outer * reduce * inner;
        int resultLen = outer * inner;
        double[] xData = x.value.toDoubleArray();
        double[] vals = value.toDoubleArray();

        int fOuter = outer, fReduce = reduce, fInner = inner;
        int[] resultShape = reducedShape(dim, keepdim);

        // Compute actual reduce-sum result from current value (already computed in forward)
        double[] result = new double[resultLen];
        for (int o = 0; o < fOuter; o++) {
            for (int i = 0; i < fInner; i++) {
                double sum = 0;
                for (int r = 0; r < fReduce; r++)
                    sum += vals[(o * fReduce + r) * fInner + i];
                result[o * fInner + i] = sum;
            }
        }

        // -- square().sum(dim) --
        if ("square".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("square", "sum"),
                (g, xv) -> g * 2.0 * xv, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- relu().sum(dim) --
        if ("relu".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("relu", "sum"),
                (g, xv) -> xv > 0 ? g : 0, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- exp().sum(dim) --
        if ("exp".equals(opTag)) {
            double[] eData = value.toDoubleArray();
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("exp", "sum"),
                (g, xv) -> g * Math.exp(xv), xData, fOuter, fReduce, fInner, total);
            // Override: use the exp(x) values for backward factor
            double[] expFactor = new double[total];
            for (int i = 0; i < total; i++) expFactor[i] = eData[i];
            r.symbolicBackwardFn = DiffTensorUtil.dimSumGradFn(x.shape(), dim, expFactor, x);
            return r;
        }
        // -- sigmoid().sum(dim) --
        if ("sigmoid".equals(opTag)) {
            double[] sigData = value.toDoubleArray();
            RereDiffTensor rt = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("sigmoid", "sum"),
                (g, xv) -> { double sv = 1.0/(1.0+Math.exp(-xv)); return g * sv * (1-sv); },
                xData, fOuter, fReduce, fInner, total);
            double[] sigFactor = new double[total];
            for (int i = 0; i < total; i++) { double sv = sigData[i]; sigFactor[i] = sv * (1-sv); }
            rt.symbolicBackwardFn = DiffTensorUtil.dimSumGradFn(x.shape(), dim, sigFactor, x);
            return rt;
        }
        // -- abs().sum(dim) --
        if ("abs".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("abs", "sum"),
                (g, xv) -> xv >= 0 ? g : -g, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- tanh().sum(dim) --
        if ("tanh".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("tanh", "sum"),
                (g, xv) -> { double t = Math.tanh(xv); return g * (1.0 - t*t); },
                xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- silu().sum(dim) --
        if ("silu".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("silu", "sum"),
                (g, xv) -> { double sig = 1.0/(1.0+Math.exp(-xv)); return g * (sig + xv * sig * (1-sig)); },
                xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- log().sum(dim) --
        if ("log".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("log", "sum"),
                (g, xv) -> g / xv, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- pow(n).sum(dim) --
        double sp = scalarParam;
        if ("pow".equals(opTag) && !Double.isNaN(sp)) {
            double param = sp;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("pow", "sum"),
                (g, xv) -> g * param * Math.pow(xv, param - 1), xData, fOuter, fReduce, fInner, total);
            r.scalarParam = param;
            return r;
        }
        // -- gelu().sum(dim) --
        if ("gelu".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("gelu", "sum"),
                (g, xv) -> {
                    double c = 0.7978845608028654;
                    double arg = c * (xv + 0.044715 * xv * xv * xv);
                    double t = Math.tanh(arg);
                    double dt = 1.0 - t * t;
                    double darg = c * (1.0 + 3.0 * 0.044715 * xv * xv);
                    return g * (0.5 * (1.0 + t) + 0.5 * xv * dt * darg);
                }, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- mish().sum(dim) --
        if ("mish".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("mish", "sum"),
                (g, xv) -> {
                    double sp_m = Math.log1p(Math.exp(xv));
                    double t = Math.tanh(sp_m);
                    double sig = 1.0 / (1.0 + Math.exp(-xv));
                    return g * (t + xv * (1.0 - t * t) * sig);
                }, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- sin().sum(dim) --
        if ("sin".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("sin", "sum"),
                (g, xv) -> g * Math.cos(xv), xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- cos().sum(dim) --
        if ("cos".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("cos", "sum"),
                (g, xv) -> g * (-Math.sin(xv)), xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- leakyRelu().sum(dim) --
        if ("leakyRelu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 0.01 : scalarParam;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("leakyRelu", "sum"),
                (g, xv) -> xv > 0 ? g : g * alpha, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- elu().sum(dim) --
        if ("elu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 1.0 : scalarParam;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("elu", "sum"),
                (g, xv) -> xv > 0 ? g : g * alpha * Math.exp(xv), xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- selu().sum(dim) --
        if ("selu".equals(opTag)) {
            final double seluL = 1.0507009873554804934193349852946;
            final double seluA = 1.6732632423543772848170429916717;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("selu", "sum"),
                (g, xv) -> xv > 0 ? g * seluL : g * seluL * seluA * Math.exp(xv), xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- softplus().sum(dim) --
        if ("softplus".equals(opTag)) {
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("softplus", "sum"),
                (g, xv) -> g / (1.0 + Math.exp(-xv)), xData, fOuter, fReduce, fInner, total);
            return r;
        }
        // -- hardtanh().sum(dim) --
        if ("hardtanh".equals(opTag)) {
            double hmin = Double.isNaN(scalarParam) ? -1.0 : scalarParam;
            double hmax = Double.isNaN(scalarParam2) ? 1.0 : scalarParam2;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("hardtanh", "sum"),
                (g, xv) -> (xv >= hmin && xv <= hmax) ? g : 0, xData, fOuter, fReduce, fInner, total);
            return r;
        }
        return null;
    }

    /** Build a fused unaryOp+sum(dim) graph node. Shared across all 9 patterns. */
    public RereDiffTensor buildFusedSumDim(RereDiffTensor x, double[] result, int[] resultShape,
                                             int dim, boolean keepdim, String tag,
                                             DoubleBinaryOperator gradFn, double[] xData,
                                             int outer, int reduce, int inner, int total) {
        Consumer<RereDiffTensor> bw = self -> {
            // Acquire scratch INSIDE the closure (released by accGradFromPooled) so
            // each backward pass owns its own buffer. Forward-time capture +
            // release-on-use caused use-after-free on graph reuse (VJP/retainGraph).
            double[] dxBuf = AutodiffBufferPool.acquire(total);
            for (int o = 0; o < outer; o++) {
                for (int r = 0; r < reduce; r++) {
                    for (int i = 0; i < inner; i++) {
                        int idx = (o * reduce + r) * inner + i;
                        dxBuf[idx] = gradFn.applyAsDouble(self.grad[o * inner + i], xData[idx]);
                    }
                }
            }
            x.accGradFromPooled(dxBuf, total);
        };
        RereDiffTensor node = new RereDiffTensor(result, resultShape, List.of(x), bw, tag);
        // exportShape = resultShape (the actual reduced shape), NOT x.shape().
        // Using x.shape() causes backends to allocate wrong buffer sizes for non-contiguous reductions.
        node.exportShape = resultShape;
        node.scalarParam = dim;
        node.scalarParam2 = keepdim ? 1.0 : 0.0;
        // Build symbolic backward factor for higher-order AD
        double[] factor = new double[total];
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < reduce; k++) {
                for (int i = 0; i < inner; i++) {
                    int idx = (o * reduce + k) * inner + i;
                    factor[idx] = gradFn.applyAsDouble(1.0, xData[idx]);
                }
            }
        }
        node.symbolicBackwardFn = DiffTensorUtil.dimSumGradFn(x.shape(), dim, factor, x);
        return node;
    }

    /** Try to fuse unaryOp + mean(dim) into a single fused node. Returns null if no pattern matches.
     *  Mirrors {@link #tryFuseSumDim(int, boolean)} but produces GraphOpSchema.FusedTag.of("relu", "mean") etc. tags
  and scales the backward gradient by 1/reduce. */
    public IDiffTensor tryFuseMeanDim(int dim, boolean keepdim) {
        if (inputs.size() != 1) return null;
        RereDiffTensor x = inputs.get(0);
        if (x == null || !x.requiresGrad) return null;
        int[] s = shape();
        int outer = 1;
        for (int i = 0; i < dim; i++) outer *= s[i];
        int reduce = s[dim];
        int inner = 1;
        for (int i = dim + 1; i < rank(); i++) inner *= s[i];
        double invR = 1.0 / reduce;
        double[] vals = value.toDoubleArray();
        double[] sumResult = new double[outer * inner];
        for (int o = 0; o < outer; o++)
            for (int i = 0; i < inner; i++) {
                double sum = 0;
                for (int r = 0; r < reduce; r++)
                    sum += vals[(o * reduce + r) * inner + i];
                sumResult[o * inner + i] = sum;
            }
        int[] resultShape = reducedShape(dim, keepdim);
        int total = outer * reduce * inner;
        double[] xData = x.value.toDoubleArray();
        double[] result = new double[sumResult.length];
        for (int i = 0; i < result.length; i++) result[i] = sumResult[i] * invR;

        // -- square().mean(dim) --
        if ("square".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("square", "mean"),
                (g, xv) -> g * invR * 2.0 * xv, xData, outer, reduce, inner, total);
        }
        // -- relu().mean(dim) --
        if ("relu".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("relu", "mean"),
                (g, xv) -> xv > 0 ? g * invR : 0, xData, outer, reduce, inner, total);
        }
        // -- exp().mean(dim) --
        if ("exp".equals(opTag)) {
            double[] eData = value.toDoubleArray();
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("exp", "mean"),
                (g, xv) -> g * invR * Math.exp(xv), xData, outer, reduce, inner, total);
            double[] expFactor = new double[total];
            for (int i = 0; i < total; i++) expFactor[i] = eData[i] * invR;
            r.symbolicBackwardFn = DiffTensorUtil.dimSumGradFn(x.shape(), dim, expFactor, x);
            return r;
        }
        // -- sigmoid().mean(dim) --
        if ("sigmoid".equals(opTag)) {
            double[] sigData = value.toDoubleArray();
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("sigmoid", "mean"),
                (g, xv) -> { double sv = 1.0/(1.0+Math.exp(-xv)); return g * invR * sv * (1-sv); },
                xData, outer, reduce, inner, total);
            double[] sigFactor = new double[total];
            for (int i = 0; i < total; i++) { double sv = sigData[i]; sigFactor[i] = sv * (1-sv) * invR; }
            r.symbolicBackwardFn = DiffTensorUtil.dimSumGradFn(x.shape(), dim, sigFactor, x);
            return r;
        }
        // -- abs().mean(dim) --
        if ("abs".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("abs", "mean"),
                (g, xv) -> xv >= 0 ? g * invR : -g * invR, xData, outer, reduce, inner, total);
        }
        // -- tanh().mean(dim) --
        if ("tanh".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("tanh", "mean"),
                (g, xv) -> { double t = Math.tanh(xv); return g * invR * (1.0 - t*t); },
                xData, outer, reduce, inner, total);
        }
        // -- silu().mean(dim) --
        if ("silu".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("silu", "mean"),
                (g, xv) -> { double sig = 1.0/(1.0+Math.exp(-xv)); return g * invR * (sig + xv * sig * (1-sig)); },
                xData, outer, reduce, inner, total);
        }
        // -- log().mean(dim) --
        if ("log".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("log", "mean"),
                (g, xv) -> g * invR / Math.max(Math.abs(xv), 1e-15), xData, outer, reduce, inner, total);
        }
        // -- pow(n).mean(dim) --
        double spp = scalarParam;
        if ("pow".equals(opTag) && !Double.isNaN(spp)) {
            double param = spp;
            RereDiffTensor r = buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("pow", "mean"),
                (g, xv) -> g * invR * param * Math.pow(xv, param - 1), xData, outer, reduce, inner, total);
            r.scalarParam = param;
            return r;
        }
        // -- gelu().mean(dim) --
        if ("gelu".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("gelu", "mean"),
                (g, xv) -> {
                    double c = 0.7978845608028654;
                    double arg = c * (xv + 0.044715 * xv * xv * xv);
                    double t = Math.tanh(arg);
                    double dt = 1.0 - t * t;
                    double darg = c * (1.0 + 3.0 * 0.044715 * xv * xv);
                    return g * invR * (0.5 * (1.0 + t) + 0.5 * xv * dt * darg);
                }, xData, outer, reduce, inner, total);
        }
        // -- mish().mean(dim) --
        if ("mish".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("mish", "mean"),
                (g, xv) -> {
                    double sp_m = Math.log1p(Math.exp(xv));
                    double t = Math.tanh(sp_m);
                    double sig = 1.0 / (1.0 + Math.exp(-xv));
                    return g * invR * (t + xv * (1.0 - t * t) * sig);
                }, xData, outer, reduce, inner, total);
        }
        // -- sin().mean(dim) --
        if ("sin".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("sin", "mean"),
                (g, xv) -> g * invR * Math.cos(xv), xData, outer, reduce, inner, total);
        }
        // -- cos().mean(dim) --
        if ("cos".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("cos", "mean"),
                (g, xv) -> g * invR * (-Math.sin(xv)), xData, outer, reduce, inner, total);
        }
        // -- leakyRelu().mean(dim) --
        if ("leakyRelu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 0.01 : scalarParam;
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("leakyRelu", "mean"),
                (g, xv) -> xv > 0 ? g * invR : g * invR * alpha, xData, outer, reduce, inner, total);
        }
        // -- elu().mean(dim) --
        if ("elu".equals(opTag)) {
            double alpha = Double.isNaN(scalarParam) ? 1.0 : scalarParam;
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("elu", "mean"),
                (g, xv) -> xv > 0 ? g * invR : g * invR * alpha * Math.exp(xv), xData, outer, reduce, inner, total);
        }
        // -- selu().mean(dim) --
        if ("selu".equals(opTag)) {
            final double seluL = 1.0507009873554804934193349852946;
            final double seluA = 1.6732632423543772848170429916717;
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("selu", "mean"),
                (g, xv) -> xv > 0 ? g * invR * seluL : g * invR * seluL * seluA * Math.exp(xv),
                xData, outer, reduce, inner, total);
        }
        // -- softplus().mean(dim) --
        if ("softplus".equals(opTag)) {
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("softplus", "mean"),
                (g, xv) -> g * invR / (1.0 + Math.exp(-xv)), xData, outer, reduce, inner, total);
        }
        // -- hardtanh().mean(dim) --
        if ("hardtanh".equals(opTag)) {
            double hmin = Double.isNaN(scalarParam) ? -1.0 : scalarParam;
            double hmax = Double.isNaN(scalarParam2) ? 1.0 : scalarParam2;
            return buildFusedSumDim(x, result, resultShape, dim, keepdim, GraphOpSchema.FusedTag.of("hardtanh", "mean"),
                (g, xv) -> (xv >= hmin && xv <= hmax) ? g * invR : 0, xData, outer, reduce, inner, total);
        }
        return null;
    }

    // ==================== Element-wise unary ops ====================

    @Override public IDiffTensor neg() { return DiffTensorUnary.neg(this); }
    @Override public IDiffTensor abs() { return DiffTensorUnary.abs(this); }
    @Override public IDiffTensor sqrt() { return DiffTensorUnary.sqrt(this); }
    @Override public IDiffTensor exp() { return DiffTensorUnary.exp(this); }
    @Override public IDiffTensor log() { return DiffTensorUnary.log(this); }
    @Override public IDiffTensor sin() { return DiffTensorUnary.sin(this); }
    @Override public IDiffTensor cos() { return DiffTensorUnary.cos(this); }
    @Override public IDiffTensor tan() { return DiffTensorUnary.tan(this); }
    @Override public IDiffTensor arcsin() { return DiffTensorUnary.arcsin(this); }
    @Override public IDiffTensor arccos() { return DiffTensorUnary.arccos(this); }
    @Override public IDiffTensor arctan() { return DiffTensorUnary.arctan(this); }
    @Override public IDiffTensor sinh() { return DiffTensorUnary.sinh(this); }
    @Override public IDiffTensor cosh() { return DiffTensorUnary.cosh(this); }
    @Override public IDiffTensor remainder(double divisor) { return DiffTensorUnary.remainder(this, divisor); }
    @Override public IDiffTensor sigmoid() { return DiffTensorUnary.sigmoid(this); }
    @Override public IDiffTensor relu() { return DiffTensorUnary.relu(this); }
    @Override public IDiffTensor square() { return DiffTensorUnary.square(this); }
    @Override public IDiffTensor pow(double n) { return DiffTensorUnary.pow(this, n); }
    @Override public IDiffTensor clamp(double min, double max) { return DiffTensorUnary.clamp(this, min, max); }
    @Override public IDiffTensor tanh() { return DiffTensorUnary.tanh(this); }
    @Override public IDiffTensor silu() { return DiffTensorUnary.silu(this); }
    @Override public IDiffTensor gelu() { return DiffTensorUnary.gelu(this); }
    @Override public IDiffTensor softplus(double beta) { return DiffTensorUnary.softplus(this, beta); }
    @Override public IDiffTensor mish() { return DiffTensorUnary.mish(this); }
    @Override public IDiffTensor elu(double alpha) { return DiffTensorUnary.elu(this, alpha); }
    @Override public IDiffTensor leakyRelu(double alpha) { return DiffTensorUnary.leakyRelu(this, alpha); }
    @Override public IDiffTensor selu() { return DiffTensorUnary.selu(this); }
    @Override public IDiffTensor erf() { return DiffTensorUnary.erf(this); }
    @Override public IDiffTensor round() { return DiffTensorUnary.round(this); }
    @Override public IDiffTensor floor() { return DiffTensorUnary.floor(this); }
    @Override public IDiffTensor ceil() { return DiffTensorUnary.ceil(this); }
    @Override public IDiffTensor sign() { return DiffTensorUnary.sign(this); }
    public IDiffTensor trunc() { return DiffTensorUnary.trunc(this); }
    @Override public IDiffTensor hardtanh(double minVal, double maxVal) { return DiffTensorUnary.hardtanh(this, minVal, maxVal); }
    @Override public IDiffTensor dropout(double p) { return DiffTensorUnary.dropout(this, p); }

    // ==================== Element-wise binary ops — scalar ====================

    @Override public IDiffTensor add(double scalar) { return DiffTensorBinary.add(this, scalar); }
    @Override public IDiffTensor sub(double scalar) { return DiffTensorBinary.sub(this, scalar); }
    @Override public IDiffTensor mul(double scalar) { return DiffTensorBinary.mul(this, scalar); }
    @Override public IDiffTensor div(double scalar) { return DiffTensorBinary.div(this, scalar); }
    @Override public IDiffTensor rsub(double scalar) { return DiffTensorBinary.rsub(this, scalar); }
    @Override public IDiffTensor rdiv(double scalar) { return DiffTensorBinary.rdiv(this, scalar); }
    @Override public IDiffTensor reciprocal() { return DiffTensorBinary.reciprocal(this); }

    // ==================== Element-wise binary ops — tensor ====================

    @Override public IDiffTensor add(IDoubleTensor other) { return DiffTensorBinary.add(this, other); }
    @Override public IDiffTensor sub(IDoubleTensor other) { return DiffTensorBinary.sub(this, other); }
    @Override public IDiffTensor mul(IDoubleTensor other) { return DiffTensorBinary.mul(this, other); }
    @Override public IDiffTensor div(IDoubleTensor other) { return DiffTensorBinary.div(this, other); }


    // ==================== View ops ====================

    @Override public IDiffTensor select(int dim, long index) { return DiffTensorView.select(this, dim, index); }
    @Override public IDiffTensor slice(int dim, long start, long end) { return DiffTensorView.slice(this, dim, start, end); }
    @Override public IDiffTensor narrow(int dim, long start, long length) { return slice(dim, start, start + length); }
    @Override public IDiffTensor permute(int... dims) { return DiffTensorView.permute(this, dims); }
    @Override public IDiffTensor transpose(int dim0, int dim1) { return DiffTensorView.transpose(this, dim0, dim1); }
    @Override public IDiffTensor transpose() { return DiffTensorView.transpose(this); }
    @Override public IDiffTensor squeeze(int... dims) { return DiffTensorView.squeeze(this, dims); }
    @Override public IDiffTensor unsqueeze(int dim) { return DiffTensorView.unsqueeze(this, dim); }
    @Override public IDiffTensor flatten(int startDim, int endDim) { return DiffTensorView.flatten(this, startDim, endDim); }
    @Override public IDiffTensor expand(int... targetShape) { return DiffTensorView.expand(this, targetShape); }
    @Override public IDiffTensor broadcastTo(int... targetShape) { return expand(targetShape); }
    @Override public IDiffTensor contiguous() { return DiffTensorView.contiguous(this); }
    @Override public IDiffTensor reshape(int... newShape) { return DiffTensorView.reshape(this, newShape); }
    @Override public IDiffTensor tile(int... repeats) { return DiffTensorView.tile(this, repeats); }

    // ==================== Reduction ops ====================

    @Override public IDiffTensor sum(int dim, boolean keepdim) { return DiffTensorReduce.sum(this, dim, keepdim); }
    @Override public IDiffTensor mean(int dim, boolean keepdim) { return DiffTensorReduce.mean(this, dim, keepdim); }
    @Override public IDiffTensor logSumExp(int dim, boolean keepdim) { return DiffTensorReduce.logSumExp(this, dim, keepdim); }
    @Override public IDiffTensor max(int dim, boolean keepdim) { return DiffTensorReduce.max(this, dim, keepdim); }
    @Override public IDiffTensor min(int dim, boolean keepdim) { return DiffTensorReduce.min(this, dim, keepdim); }
    @Override public IDiffTensor prod(int dim, boolean keepdim) { return DiffTensorReduce.prod(this, dim, keepdim); }
    /** Fused 2-input inner product (single "dot" node for GPU/HPC dispatch + HVP). */
    public IDiffTensor dot(IDiffTensor other) { return DiffTensorReduce.dot(this, other); }
    @Override public IDiffTensor std(int dim, boolean keepdim) { return DiffTensorReduce.std(this, dim, keepdim); }
    @Override public IDiffTensor var(int dim, boolean keepdim) { return DiffTensorReduce.var(this, dim, keepdim); }

    // ==================== Full reductions ====================

    @Override public double sumAll() { return value.sumAll(); }
    @Override public double meanAll() { return value.meanAll(); }
    @Override public double maxAll() { return value.maxAll(); }
    @Override public double minAll() { return value.minAll(); }
    @Override public double prodAll() { return value.prodAll(); }

    // ==================== Softmax / logSoftmax ====================

    @Override public IDiffTensor softmax(int dim) { return DiffTensorSoftmax.softmax(this, dim); }

    @Override public IDiffTensor logSoftmax(int dim) { return DiffTensorSoftmax.logSoftmax(this, dim); }

    @Override public IDiffTensor softmaxCrossEntropy(IDoubleTensor labels, int dim) { return DiffTensorSoftmax.softmaxCrossEntropy(this, labels, dim); }

    /**
     * Fused softmax + cross-entropy with sparse integer labels (class indices).
     * Memory: O(B*C) for softmax probabilities (required for backward), but avoids
     * allocating a [B, C] one-hot tensor. Saves 5 intermediate graph nodes vs
     * the manual logSumExp→sub→gather→sum→div→neg chain.
     *
     * @param labels integer class indices, length = outerSize * innerSize, each in [0, classSize)
     * @param dim    the class dimension
     * @return scalar loss = mean(-log(softmax[target]))
     */
    @Override public IDiffTensor softmaxCrossEntropySparse(int[] labels, int dim) { return DiffTensorSoftmax.softmaxCrossEntropySparse(this, labels, dim); }

    // ==================== cumsum / cumprod ====================

    @Override public IDiffTensor cumsum(int dim) { return DiffTensorSoftmax.cumsum(this, dim); }

    @Override public IDiffTensor cumprod(int dim) { return DiffTensorSoftmax.cumprod(this, dim); }

    // ==================== argmax / argmin ====================

    @Override public IDiffTensor argmax(int dim) { return DiffTensorSoftmax.argmax(this, dim); }

    @Override public IDiffTensor argmin(int dim) { return DiffTensorSoftmax.argmin(this, dim); }

    // ==================== Matrix ops ====================

    @Override public IDiffTensor mmul(IDoubleTensor other) { return DiffTensorMatrix.mmul(this, other); }

    @Override public IDiffTensor bmm(IDoubleTensor other) { return DiffTensorMatrix.bmm(this, other); }

    @Override public IDiffTensor einsum(String subscript, IDoubleTensor... others) { return DiffTensorMatrix.einsum(this, subscript, others); }

    private IDiffTensor einsumPair(String subscript, IDiffTensor other) {
        EinsumParser.EinsumSpec spec = EinsumParser.parse(subscript, shape(), other.shape());

        if (spec.contractAxes.isEmpty()) {
            // No contraction: treat as element-wise multiply with broadcasting
            return mul(other);
        }

        // Per-slice batch loop using DoubleFlatGemm for forward, custom backward for autodiff.
        // bmm([B*keptA,1,J]@[B,J,K]) doesn't work because bmm M=1 (not keptA).
        int B = 1, keptA = 1, K = 1;
        for (char c : spec.inputLabels[0].toCharArray()) {
            if (spec.batchAxes.contains(c)) B *= spec.axisSizes.get(c);
            else if (spec.contractAxes.contains(c)) { /* skip */ }
            else keptA *= spec.axisSizes.get(c);
        }
        for (char c : spec.inputLabels[1].toCharArray()) {
            if (spec.batchAxes.contains(c)) { /* already counted */ }
            else if (spec.contractAxes.contains(c)) { /* skip */ }
            else K *= spec.axisSizes.get(c);
        }
        int contractSize = 1;
        for (char c : spec.contractAxes) {
            contractSize *= spec.axisSizes.get(c);
        }

        double[] aData = value.toDoubleArray();
        IDoubleTensor bVal = (other instanceof RereDiffTensor rt) ? rt.value
            : (other instanceof IDiffTensor dt) ? dt.detach() : other;
        double[] bData = bVal.toDoubleArray();

        int outTotal = B * keptA * K;
        double[] outData = new double[outTotal];

        for (int bi = 0; bi < B * keptA; bi++) {
            int bj = B > 1 ? bi / keptA : 0;
            double[] aSlice = java.util.Arrays.copyOfRange(aData, bi * contractSize, (bi + 1) * contractSize);
            double[] bSlice = java.util.Arrays.copyOfRange(bData, bj * contractSize * K, (bj + 1) * contractSize * K);
            double[] cSlice = com.yishape.lab.math.compute.DoubleFlatGemm.flatMmul(
                aSlice, 0, 1, contractSize, bSlice, 0, K);
            System.arraycopy(cSlice, 0, outData, bi * K, K);
        }

        int[] outShape = spec.outputShape(shape(), other.shape());

        // Build custom backward — capture final copies for lambda
        final int fB = B, fKeptA = keptA, fK = K, fContractSize = contractSize;
        java.util.List<RereDiffTensor> inputs = new java.util.ArrayList<>();
        inputs.add(this);
        final RereDiffTensor fOtherNode = (other instanceof RereDiffTensor && ((RereDiffTensor) other).requiresGrad)
            ? (RereDiffTensor) other : null;
        if (fOtherNode != null) inputs.add(fOtherNode);

        java.util.function.Consumer<RereDiffTensor> bw = self -> {
            double[] dC = self.grad;
            double[] dA = new double[aData.length];
            double[] dB = new double[bData.length];

            for (int bi = 0; bi < fB * fKeptA; bi++) {
                int bj = fB > 1 ? bi / fKeptA : 0;
                double[] dCSlice = java.util.Arrays.copyOfRange(dC, bi * fK, (bi + 1) * fK);
                double[] bSlice = java.util.Arrays.copyOfRange(bData, bj * fContractSize * fK, (bj + 1) * fContractSize * fK);

                double[] bT = com.yishape.lab.math.compute.DoubleFlatGemm.flatTranspose(bSlice, fContractSize, fK);
                double[] dASlice = com.yishape.lab.math.compute.DoubleFlatGemm.flatMmul(dCSlice, 1, fK, bT, fContractSize);
                System.arraycopy(dASlice, 0, dA, bi * fContractSize, fContractSize);

                double[] aSlice = java.util.Arrays.copyOfRange(aData, bi * fContractSize, (bi + 1) * fContractSize);
                double[] aT = com.yishape.lab.math.compute.DoubleFlatGemm.flatTranspose(aSlice, 1, fContractSize);
                double[] dBSlice = com.yishape.lab.math.compute.DoubleFlatGemm.flatMmul(aT, fContractSize, 1, dCSlice, fK);
                int dBOff = bj * fContractSize * fK;
                for (int i = 0; i < fContractSize * fK; i++) {
                    dB[dBOff + i] += dBSlice[i];
                }
            }

            if (requiresGrad) accGrad(dA);
            if (fOtherNode != null && fOtherNode.requiresGrad) fOtherNode.accGrad(dB);
        };

        return new RereDiffTensor(outData, outShape, inputs, bw, "einsum");
    }

    private IDiffTensor einsumSingle(String subscript) {
        EinsumParser.EinsumSpec spec = EinsumParser.parse(subscript, shape());

        // Repeated labels within one input → diagonal/trace ("ii->i", "ii->").
        java.util.List<int[]> reps = EinsumParser.repeatedLabelPairs(spec.inputLabels[0]);
        if (!reps.isEmpty()) {
            return DiffTensorMatrix.einsumDiagonal(this, spec, reps);
        }

        if (!spec.contractAxes.isEmpty()) {
            // Summation or trace: sum over contract dims
            IDiffTensor result = this;
            // Sum over contract axes (highest dim first to avoid index shifts)
            int[] sortedDims = spec.contractAxes.stream()
                .mapToInt(c -> spec.inputLabels[0].indexOf(c))
                .sorted().toArray();
            for (int i = sortedDims.length - 1; i >= 0; i--) {
                result = result.sum(sortedDims[i], spec.outputLabels.indexOf(spec.inputLabels[0].charAt(sortedDims[i])) >= 0);
            }
            // C4: single fused sum over all dims instead of sequential per-dim sum nodes
            if (spec.outputLabels.isEmpty()) {
                result = result.sum();
            }
            return result;
        }

        // Pure permutation
        int[] perm = new int[spec.inputLabels[0].length()];
        for (int i = 0; i < spec.outputLabels.length(); i++) {
            char c = spec.outputLabels.charAt(i);
            perm[i] = spec.inputLabels[0].indexOf(c);
        }
        return permute(perm);
    }

    // ==================== Advanced ops ====================

    @Override public IDiffTensor gather(int dim, IDoubleTensor index) { return DiffTensorAdvanced.gather(this, dim, index); }

    @Override public IDiffTensor indexSelect(int dim, IDoubleTensor index) { return DiffTensorAdvanced.indexSelect(this, dim, index); }

    @Override public IDiffTensor argsort(int dim, boolean descending) { return DiffTensorAdvanced.argsort(this, dim, descending); }

    @Override public IDiffTensor scatter(int dim, IDoubleTensor index, IDoubleTensor source) { return DiffTensorAdvanced.scatter(this, dim, index, source); }

    @Override public IDiffTensor scatterAdd(int dim, IDoubleTensor index, IDoubleTensor source) { return DiffTensorAdvanced.scatterAdd(this, dim, index, source); }

    @Override public IDiffTensor where(IDoubleTensor condition, IDoubleTensor other) { return DiffTensorAdvanced.where(this, condition, other); }

    @Override public IDiffTensor topk(int k, int dim, boolean largest) { return DiffTensorAdvanced.topk(this, k, dim, largest); }

    @Override public IDiffTensor pad(int[][] padding, String mode, double padValue) { return DiffTensorAdvanced.pad(this, padding, mode, padValue); }

    @Override public IDiffTensor tril(int diagonal) { return DiffTensorAdvanced.tril(this, diagonal); }

    @Override public IDiffTensor triu(int diagonal) { return DiffTensorAdvanced.triu(this, diagonal); }

    @Override public IDiffTensor diag() { return DiffTensorAdvanced.diag(this); }

    @Override public IDiffTensor diagonal(int offset, int dim1, int dim2) { return DiffTensorAdvanced.diagonal(this, offset, dim1, dim2); }

    @Override public IDiffTensor trace() { return DiffTensorAdvanced.trace(this); }

    @Override public IDiffTensor unfold(int dim, int size, int stride, int dilation) { return DiffTensorAdvanced.unfold(this, dim, size, stride, dilation); }

    @Override public IDiffTensor nonzero() { return DiffTensorAdvanced.nonzero(this); }

    @Override public IDiffTensor maskedSelect(IDoubleTensor mask) { return DiffTensorAdvanced.maskedSelect(this, mask); }

    @Override public IDiffTensor maskedFill(IDoubleTensor mask, double fillValue) { return DiffTensorAdvanced.maskedFill(this, mask, fillValue); }

    @Override public IDiffTensor cat(int dim, IDoubleTensor... others) { return DiffTensorAdvanced.cat(this, dim, others); }

    @Override public IDiffTensor stack(int dim, IDoubleTensor... others) { return DiffTensorAdvanced.stack(this, dim, others); }

    @Override
    public IDiffTensor[] split(int splitSize, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        if (splitSize <= 0) throw new IllegalArgumentException("splitSize must be positive, got " + splitSize);
        java.util.ArrayList<Integer> sizes = new java.util.ArrayList<>();
        int remaining = dimSize;
        while (remaining > 0) {
            sizes.add(Math.min(splitSize, remaining));
            remaining -= splitSize;
        }
        int[] sizeArray = new int[sizes.size()];
        for (int i = 0; i < sizes.size(); i++) sizeArray[i] = sizes.get(i);
        return split(sizeArray, d);
    }

    @Override
    public IDiffTensor[] split(int[] splitSizes, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        int sumSizes = 0;
        for (int sz : splitSizes) sumSizes += sz;
        if (sumSizes != dimSize) {
            throw new IllegalArgumentException("split sizes sum to " + sumSizes + " but dim " + dim + " has size " + dimSize);
        }
        int n = splitSizes.length;
        IDiffTensor[] result = new IDiffTensor[n];
        int offset = 0;
        for (int i = 0; i < n; i++) {
            result[i] = narrow(d, offset, splitSizes[i]);
            offset += splitSizes[i];
        }
        return result;
    }

    @Override
    public IDiffTensor[] chunk(int chunks, int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        int chunkSize = (dimSize + chunks - 1) / chunks; // ceil division
        // ensure at most chunks pieces
        java.util.ArrayList<Integer> sizes = new java.util.ArrayList<>();
        int remaining = dimSize;
        for (int i = 0; i < chunks && remaining > 0; i++) {
            sizes.add(Math.min(chunkSize, remaining));
            remaining -= chunkSize;
        }
        int[] sizeArray = new int[sizes.size()];
        for (int i = 0; i < sizes.size(); i++) sizeArray[i] = sizes.get(i);
        return split(sizeArray, d);
    }

    @Override
    public IDiffTensor[] unbind(int dim) {
        int d = (dim < 0 ? dim + rank() : dim);
        int dimSize = dim(d);
        IDiffTensor[] result = new IDiffTensor[dimSize];
        for (int i = 0; i < dimSize; i++) {
            // slice(d, i, i+1) removes the dim, so squeeze back
            IDiffTensor sliced = narrow(d, i, 1);
            result[i] = sliced.squeeze(d);
        }
        return result;
    }

    @Override
    public List<IDoubleTensor> unstack(int dim) {
        return value.unstack(dim);
    }

    @Override public IDiffTensor normalize(double p, int dim) { return DiffTensorAdvanced.normalize(this, p, dim); }

    // ==================== Phase 2: flip, roll, repeatInterleave ====================

    @Override public IDiffTensor flip(int... dims) { return DiffTensorTransform.flip(this, dims); }

    @Override public IDiffTensor roll(int[] shifts, int[] dims) { return DiffTensorTransform.roll(this, shifts, dims); }

    @Override public IDiffTensor repeatInterleave(int repeats, int dim) { return DiffTensorTransform.repeatInterleave(this, repeats, dim); }

    // ==================== Phase 2: groupNorm ====================

    @Override public IDiffTensor groupNorm(int numGroups, IDiffTensor gamma, IDiffTensor beta, double eps) { return DiffTensorTransform.groupNorm(this, numGroups, gamma, beta, eps); }

    // ==================== Phase 3: Loss Functions ====================

    @Override public IDiffTensor smoothL1Loss(IDiffTensor target, double beta) { return DiffTensorLoss.smoothL1Loss(this, target, beta); }
    @Override public IDiffTensor bceLoss(IDiffTensor target) { return DiffTensorLoss.bceLoss(this, target); }
    @Override public IDiffTensor bceWithLogitsLoss(IDiffTensor target) { return DiffTensorLoss.bceWithLogitsLoss(this, target); }

    @Override public IDiffTensor focalLoss(IDiffTensor target, double alpha, double gamma) { return DiffTensorLoss.focalLoss(this, target, alpha, gamma); }

    @Override public IDiffTensor diceLoss(IDiffTensor target, double smooth) { return DiffTensorLoss.diceLoss(this, target, smooth); }

    @Override public IDiffTensor nllLoss(IDiffTensor target, int classDim) { return DiffTensorLoss.nllLoss(this, target, classDim); }

    // ==================== Phase 3: Pooling ====================

    @Override public IDiffTensor maxPool2d(int kH, int kW, int stride, int padding) { return DiffTensorPooling.maxPool2d(this, kH, kW, stride, padding); }

    @Override public IDiffTensor avgPool2d(int kH, int kW, int stride, int padding) { return DiffTensorPooling.avgPool2d(this, kH, kW, stride, padding); }

    @Override public IDiffTensor adaptiveAvgPool2d(int outH, int outW) { return DiffTensorPooling.adaptiveAvgPool2d(this, outH, outW); }

    @Override public IDiffTensor oneHot(int numClasses) { return DiffTensorPooling.oneHot(this, numClasses); }

    /** Build output shape for adaptiveAvgPool2d with non-standard input rank. */
    public static int[] buildOutShape(int[] inShape, int N, int C, int outH, int outW) {
        if (inShape.length <= 3) return new int[]{C, outH, outW};
        int prefixRank = inShape.length - 3;
        int prefix = 1;
        for (int i = 0; i < prefixRank; i++) prefix *= inShape[i];
        if (prefix != N) throw new IllegalStateException("Shape mismatch");
        int[] out = new int[inShape.length];
        for (int i = 0; i < prefixRank; i++) out[i] = inShape[i];
        out[prefixRank] = C;
        out[prefixRank + 1] = outH;
        out[prefixRank + 2] = outW;
        return out;
    }

    // ==================== Phase 5: instanceNorm ====================

    @Override public IDiffTensor instanceNorm(IDiffTensor gamma, IDiffTensor beta, double eps) { return DiffTensorExtOps.instanceNorm(this, gamma, beta, eps); }

    // ==================== Phase 5: diagEmbed ====================

    @Override public IDiffTensor diagEmbed(int offset, int dim1, int dim2) { return DiffTensorExtOps.diagEmbed(this, offset, dim1, dim2); }

    // ==================== Phase 5: dropout2d ====================

    @Override public IDiffTensor dropout2d(double p) { return DiffTensorExtOps.dropout2d(this, p); }

    // ==================== Phase 5: depthwiseConv1d ====================

    @Override public IDiffTensor depthwiseConv1d(IDiffTensor weight, int stride, int padding) { return DiffTensorExtOps.depthwiseConv1d(this, weight, stride, padding); }

    // ==================== Phase 5: interpolate ====================

    @Override public IDiffTensor interpolate(double scaleFactor, String mode) { return DiffTensorExtOps.interpolate(this, scaleFactor, mode); }

    // ==================== In-place ops ====================

    @Override
    public IDiffTensor add_(IDoubleTensor other) {
        return inPlaceBinaryOp(other, BinaryOperation.ADD);
    }

    @Override
    public IDiffTensor sub_(IDoubleTensor other) {
        return inPlaceBinaryOp(other, BinaryOperation.SUBTRACT);
    }

    @Override
    public IDiffTensor mul_(IDoubleTensor other) {
        return inPlaceBinaryOp(other, BinaryOperation.MULTIPLY);
    }

    @Override
    public IDiffTensor div_(IDoubleTensor other) {
        return inPlaceBinaryOp(other, BinaryOperation.DIVIDE);
    }

    private IDiffTensor inPlaceBinaryOp(IDoubleTensor other, BinaryOperation op) {
        if (!isLeaf) throw new IllegalStateException("In-place ops only allowed on leaf tensors");
        IDoubleTensor detOther = (other instanceof IDiffTensor dt) ? dt.detach() : other;
        if (Arrays.equals(shape(), other.shape())) {
            int n = (int) value.totalSize();
            double[] oData = detOther.toDoubleArray();
            // Fast path: contiguous leaf with exact-length backing — operate in place
            // through the GPU→SIMD→SISD acceleration chain (§7a). getStorageData()
            // returns the live backing array, so in-place writes mutate value directly.
            double[] backing = value.getStorageData();
            if (value.isContiguous() && value.offset() == 0 && backing.length == n) {
                COMPUTER.binaryOperateInPlace(backing, oData, op);
            } else {
                // Non-contiguous/strided view fallback: index-mapped, no vectorizable primitive.
                for (int i = 0; i < n; i++) {
                    value.linearSet(i, applyInPlaceOp(op, value.linearGet(i), oData[i]));
                }
            }
        } else {
            // Broadcast in-place: index-mapped scatter — no vectorizable primitive (§7a exception).
            int[] bc = TensorShape.broadcastShape(shape(), other.shape());
            long n = 1;
            for (int d : bc) n *= d;
            // C1: guard against (int) index truncation for large tensors (>2^31 elements)
            if (n > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("copy_ broadcast too large: " + n + " elements");
            }
            double[] oData = detOther.toDoubleArray();
            for (long i = 0; i < n; i++) {
                int[] bcIdx = DiffTensorUtil.unlinearizeInt((int) i, bc);
                int flatSelf = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, shape(), bc);
                int flatOther = DiffTensorUtil.flatIndexFromBroadcast(bcIdx, other.shape(), bc);
                value.linearSet(flatSelf, applyInPlaceOp(op, value.linearGet(flatSelf), oData[flatOther]));
            }
        }
        this.grad = null;
        return this;
    }

    private static double applyInPlaceOp(BinaryOperation op, double a, double b) {
        return switch (op) {
            case ADD -> a + b;
            case SUBTRACT -> a - b;
            case MULTIPLY -> a * b;
            case DIVIDE -> a / b;
            default -> throw new IllegalArgumentException("In-place op unsupported: " + op);
        };
    }

    @Override
    public IDiffTensor fill_(double val) {
        if (!isLeaf) throw new IllegalStateException("fill_ only allowed on leaf tensors");
        value.fill(val);
        this.grad = null;
        return this;
    }

    @Override
    public IDiffTensor copy_(IDoubleTensor src) {
        if (!isLeaf) throw new IllegalStateException("copy_ only allowed on leaf tensors");
        IDoubleTensor detSrc = (src instanceof IDiffTensor dt) ? dt.detach() : src;
        double[] sData = detSrc.toDoubleArray();
        long n = value.totalSize();
        if (sData.length != n) {
            throw new IllegalArgumentException(
                "copy_ source length " + sData.length + " != target size " + n);
        }
        for (long i = 0; i < n && i < sData.length; i++) value.linearSet(i, sData[(int) i]);
        this.grad = null;
        return this;
    }

    // ==================== Matrix Decomposition Ops ====================

    @Override public IDiffTensor logDet() { return DiffTensorDecomp.logDet(this); }

    @Override public IDiffTensor[] slogDet() { return DiffTensorDecomp.slogDet(this); }

    @Override public IDiffTensor nuclearNorm() { return DiffTensorDecomp.nuclearNorm(this); }

    @Override public IDiffTensor ctcLoss(IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths) { return DiffTensorDecomp.ctcLoss(this, targets, inputLengths, targetLengths); }

    // ==================== cross — 3D vector cross product ====================

    @Override public IDiffTensor cross(IDiffTensor other) { return DiffTensorSpatial.cross(this, other); }

    // ==================== gridSample — differentiable image warp ====================

    @Override public IDiffTensor gridSample(IDiffTensor grid, String mode, String paddingMode) { return DiffTensorSpatial.gridSample(this, grid, mode, paddingMode); }

    private static int clampCoord(int coord, int limit, String paddingMode) {
        return switch (paddingMode) {
            case "border" -> Math.clamp(coord, 0, limit - 1);
            case "reflection" -> {
                int r = Math.abs(coord) % (2 * limit);
                yield r >= limit ? 2 * limit - 1 - r : r;
            }
            default -> coord; // "zeros": return out-of-bounds as-is (handled as 0 in sampling)
        };
    }

    // ==================== trapezoidalScan — Mamba SSM ====================

    @Override public IDiffTensor trapezoidalScan(IDiffTensor delta, IDiffTensor A, IDiffTensor B,
                                        IDiffTensor C, IDiffTensor D) { return DiffTensorSpatial.trapezoidalScan(this, delta, A, B, C, D); }

    // ==================== Conversion ====================

    @Override public double[] toDoubleArray() { return value.toDoubleArray(); }
    @Override public IMatrix toMatrix() { return value.toMatrix(); }
    @Override public IDoubleVector toVector() { return value.toVector(); }
    @Override public IDoubleVector toVectorCopy() { return value.toVectorCopy(); }

    @Override
    public String toString() {
        return "RereDiffTensor(shape=" + Arrays.toString(shape()) + ", requiresGrad=" + requiresGrad + ")";
    }

    // ==================== Utility helpers ====================

    public int[] reducedShape(int dim, boolean keepdim) {
        return DiffTensorUtil.reducedShape(shape(), dim, keepdim);
    }

    // ==================== Layer/Batch Normalization ====================

    @Override public IDiffTensor layerNorm(IDiffTensor gamma, IDiffTensor beta, double eps) { return DiffTensorNormNN.layerNorm(this, gamma, beta, eps); }

    @Override public IDiffTensor batchNorm(IDiffTensor gamma, IDiffTensor beta, double eps) { return DiffTensorNormNN.batchNorm(this, gamma, beta, eps); }

    @Override public IDiffTensor rmsNorm(IDiffTensor gamma, double eps) { return DiffTensorNormNN.rmsNorm(this, gamma, eps); }

    @Override public IDiffTensor embedding(IDiffTensor indices) { return DiffTensorNormNN.embedding(this, indices); }

    /** Helper: compute output shape [*idxShape, embeddingDim]. */
    private static int[] outShape(int[] idxShape, int embeddingDim) {
        int[] outShape = new int[idxShape.length + 1];
        System.arraycopy(idxShape, 0, outShape, 0, idxShape.length);
        outShape[idxShape.length] = embeddingDim;
        return outShape;
    }

    @Override public IDiffTensor rope(int dim, int maxLen, double base) { return DiffTensorNormNN.rope(this, dim, maxLen, base); }

    @Override public IDiffTensor[] lstmCell(IDiffTensor x, IDiffTensor hPrev, IDiffTensor cPrev,
                                   IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) { return DiffTensorNormNN.lstmCell(this, x, hPrev, cPrev, wInput, wHidden, bias); }

    @Override public IDiffTensor gruCell(IDiffTensor x, IDiffTensor hPrev,
                               IDiffTensor wInput, IDiffTensor wHidden, IDiffTensor bias) { return DiffTensorNormNN.gruCell(this, x, hPrev, wInput, wHidden, bias); }

    @Override public IDiffTensor conv2d(IDiffTensor weight, IDiffTensor bias,
                               int stride, int padding, int dilation) { return DiffTensorNormNN.conv2d(this, weight, bias, stride, padding, dilation); }

    @Override public IDiffTensor scaledDotProductAttention(IDiffTensor key, IDiffTensor vTensor,
                                                  IDiffTensor mask, double dropout) { return DiffTensorNormNN.scaledDotProductAttention(this, key, vTensor, mask, dropout); }

}
