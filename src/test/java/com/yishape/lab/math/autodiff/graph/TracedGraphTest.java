package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import com.yishape.lab.math.autodiff.graph.trace.GraphTrace;
import com.yishape.lab.math.autodiff.graph.trace.GraphTracer;
import com.yishape.lab.math.autodiff.graph.trace.TraceCache;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.gpu.GpuSwitch;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.6a — traced eager graph. Locks the trace contract:
 *
 * <ol>
 *   <li><b>Byte-identity</b>: {@link TensorBinaryProtocol#serializeFromTrace} produces
 *       byte-identical output to {@link TensorBinaryProtocol#serializeGraph} for the same
 *       structure. This is the foundation — if the bytes differ, native execution would
 *       see a different graph than eager and all downstream guarantees are void.</li>
 *   <li><b>Structure-hash stability</b>: the 64-bit structure hash excludes leaf DATA, so
 *       it is invariant across training steps (only weights/input change) — the property
 *       that lets one trace key a topology across steps.</li>
 *   <li><b>Grad-identity</b>: replaying native execution from a trace yields the same
 *       loss + per-leaf grads as eager native execution AND as CPU backward (within
 *       f32-vs-f64 tolerance).</li>
 *   <li><b>Graceful null</b>: when the native backend is unavailable, the trace replay
 *       returns {@code null} (caller falls back to eager) — no exception, no mutation.</li>
 *   <li><b>TraceCache state machine</b>: warmup → trusted, leaf-staleness detection,
 *       permanent-disable on failure.</li>
 * </ol>
 *
 * <p>GPU/HPC-gated tests no-op when the native backend is unavailable; byte-identity,
 * hash-stability, and TraceCache tests always run.
 */
public class TracedGraphTest {

    private static boolean gpuPresent;
    private static boolean hpcPresent;

    @BeforeAll
    static void detect() {
        System.setProperty("yishape.gpu.minElements", "0");
        gpuPresent = GpuOptionalRuntime.isGpuAvailable();
        hpcPresent = HpcOptionalRuntime.isNativeRuntimeAvailable();
        GpuGraphExecutor.resetCooldown();
    }

    @BeforeEach
    void resetGpuCooldown() {
        GpuGraphExecutor.resetCooldown();
    }

    @AfterEach
    void restoreSwitch() {
        GpuSwitch.enable();
    }

    /** Barrier op so AD does not fuse {@code mul().sum()} into an unsupported fused op. */
    private IDiffVector noFusion(IDiffVector x) {
        return x.abs();
    }

    private RereDiffVector lossOf(IDiffVector w, IDiffVector x) {
        return (RereDiffVector) noFusion(w.mul(x)).sum();
    }

    /** Build the live topo order the same way the executors do, for byte comparison. */
    private ArrayList<RereDiffTensor> liveOrder(RereDiffTensor root) {
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        root.buildTopo(order, new HashSet<>());
        return order;
    }

    // ==================== Byte-identity (always runs) ====================

    /**
     * The foundational contract: a trace recorded from an intact graph re-serializes to
     * the exact same bytes as the eager {@code serializeGraph}. If this breaks, the trace
     * path silently diverges from eager and native sees a different graph.
     */
    @Test
    void traceSerializeByteIdenticalToLive() {
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor root = loss.tensor;

        GraphTrace trace = GraphTracer.record(root);
        assertNotNull(trace, "trace must record from an intact graph");

        ArrayList<RereDiffTensor> order = liveOrder(root);
        ByteBuffer liveBuf = TensorBinaryProtocol.serializeGraph(root, order);
        byte[] liveBytes = new byte[liveBuf.remaining()];
        liveBuf.get(liveBytes);

        byte[] traceBytes = TensorBinaryProtocol.serializeFromTrace(trace);
        assertArrayEquals(liveBytes, traceBytes,
            "serializeFromTrace must be byte-identical to serializeGraph");
    }

    // ==================== Structure-hash stability (always runs) ====================

    /**
     * The structure hash excludes leaf DATA values, so two graphs of identical topology
     * but different leaf data (the training-step scenario: only weights/input change)
     * share the same hash — and thus the same trace key.
     */
    @Test
    void structureHashStableAcrossLeafDataChange() {
        RereDiffVector loss1 = lossOf(
            AD.vector(new double[]{2, 2, 2}), AD.vector(new double[]{3, 4, 5}));
        RereDiffVector loss2 = lossOf(
            AD.vector(new double[]{99, 7, -4}), AD.vector(new double[]{-1, 10, 2}));

        GraphTrace t1 = GraphTracer.record(loss1.tensor);
        GraphTrace t2 = GraphTracer.record(loss2.tensor);
        assertEquals(t1.structureHash64(), t2.structureHash64(),
            "structure hash must be invariant to leaf DATA changes (same topology)");
    }

    // ==================== Grad-identity (GPU/HPC-gated) ====================

    /**
     * GPU-gated. Replaying native execution from a recorded trace yields the same loss
     * and per-leaf grads as eager native execution and CPU backward. Proves the trace
     * captures enough structure for native to reconstruct forward+backward without
     * touching live intermediates.
     *
     * <p>The trace path is <b>binary-only</b> (it skips the JSON fallback the eager path
     * has). On machines where the GPU binary path (process-isolated worker) is functional,
     * this asserts full grad-identity. Where the isolated worker is unavailable (the wgpu
     * 29.0.3 Storage::remove crash, common in dev envs), GPU graph execution falls back to
     * JSON eagerly but the trace path returns null — the test then skips, since grad-identity
     * is authoritatively covered by {@link #traceReplayGradIdentityHpc} (HPC binary is
     * stable) plus the byte-identity test (serialization correctness).
     */
    @Test
    void traceReplayGradIdentityGpu() {
        if (!gpuPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        GraphTrace trace = GraphTracer.record(loss.tensor);
        assertNotNull(trace);

        NativeGraphResult rTrace = GpuGraphExecutor.tryExecutePureFromTrace(trace);
        Assumptions.assumeTrue(rTrace != null,
            "GPU binary path unavailable for this op (isolated worker); skipping grad-identity");
        GpuGraphExecutor.resetCooldown();

        NativeGraphResult rEager = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(rEager, "eager GPU native should succeed");
        assertEquals(rEager.loss(), rTrace.loss(), 1e-4,
            "traced loss must match eager native loss");

        float[] eagerGradW = gradForLeaf(rEager, wT);
        float[] traceGradW = gradForLeaf(rTrace, wT);
        assertArrayEquals(eagerGradW, traceGradW, 1e-4f,
            "traced grads must match eager native grads");

        loss.backward();
        float[] cpuGradWF = wT.gradData();
        float[] cpuGradW = new float[cpuGradWF.length];
        for (int i = 0; i < cpuGradWF.length; i++) cpuGradW[i] = cpuGradWF[i];
        assertArrayEquals(cpuGradW, traceGradW, 1e-4f,
            "traced grads must match CPU backward");
        assertArrayEquals(new float[]{3, 4, 5}, traceGradW, 1e-4f);
    }

    /** HPC mirror of {@link #traceReplayGradIdentityGpu}. */
    @Test
    void traceReplayGradIdentityHpc() {
        if (!hpcPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        GraphTrace trace = GraphTracer.record(loss.tensor);
        assertNotNull(trace);

        NativeGraphResult rEager = HpcGraphExecutor.tryExecutePure(loss);
        if (rEager == null) return; // HPC graph path may decline this op set
        NativeGraphResult rTrace = HpcGraphExecutor.tryExecutePureFromTrace(trace);
        assertNotNull(rTrace, "traced HPC replay should succeed when eager did");
        assertEquals(rEager.loss(), rTrace.loss(), 1e-4);
        assertArrayEquals(gradForLeaf(rEager, wT), gradForLeaf(rTrace, wT), 1e-4f);
    }

    // ==================== Graceful null (always runs) ====================

    /**
     * When the native backend is unavailable, trace replay returns {@code null} (no
     * exception, no mutation) — the contract that lets the caller fall back to eager.
     * Unsupported-op fallback is handled at the Trainer warmup layer (mismatch → disable
     * topology); the executor itself just returns null on native failure.
     */
    @Test
    void traceReplayNullWhenGpuDisabled() {
        GpuSwitch.disable();
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        GraphTrace trace = GraphTracer.record(loss.tensor);
        NativeGraphResult r = GpuGraphExecutor.tryExecutePureFromTrace(trace);
        assertNull(r, "trace replay must return null when GPU disabled");
        assertNull(wT.gradData(), "trace replay must not write grads on null return");
    }

    // ==================== TraceCache state machine (always runs) ====================

    @Test
    void traceCacheWarmupTransitionsToTrusted() {
        TraceCache cache = new TraceCache();
        GraphTrace t = GraphTracer.record(lossOf(
            AD.vector(new double[]{1, 1}), AD.vector(new double[]{2, 2})).tensor);
        cache.store(t);
        assertFalse(cache.isTrusted(), "freshly stored trace is not trusted");
        assertEquals(3, cache.warmupStepsRemaining());
        assertFalse(cache.warmupStepPassed());
        assertEquals(2, cache.warmupStepsRemaining());
        assertFalse(cache.warmupStepPassed());
        assertEquals(1, cache.warmupStepsRemaining());
        assertTrue(cache.warmupStepPassed(), "third warmup step transitions to trusted");
        assertTrue(cache.isTrusted());
        assertEquals(0, cache.warmupStepsRemaining());
    }

    @Test
    void traceCacheHasTraceForChecksHashAndDisabled() {
        TraceCache cache = new TraceCache();
        GraphTrace t = GraphTracer.record(lossOf(
            AD.vector(new double[]{1, 1}), AD.vector(new double[]{2, 2})).tensor);
        cache.store(t);
        assertTrue(cache.hasTraceFor(t.structureHash64()));
        assertFalse(cache.hasTraceFor(t.structureHash64() + 1), "hash miss");
        cache.disable();
        assertFalse(cache.hasTraceFor(t.structureHash64()),
            "disabled topology never serves a trace");
        assertTrue(cache.isDisabled());
    }

    @Test
    void traceCacheLeafStalenessDetection() {
        TraceCache cache = new TraceCache();
        IDiffVector w = AD.vector(new double[]{1, 1});
        IDiffVector x = AD.vector(new double[]{2, 2});
        RereDiffVector loss = lossOf(w, x);
        GraphTrace t = GraphTracer.record(loss.tensor);
        cache.store(t);

        // Same leaf object at slot 0 → not stale.
        RereDiffTensor wT = ((RereDiffVector) w).tensor;
        assertFalse(cache.leafStale(0, wT));

        // A freshly allocated leaf (simulating Parameter re-init) → stale.
        RereDiffTensor newLeaf = ((RereDiffVector) AD.vector(new double[]{1, 1})).tensor;
        assertTrue(cache.leafStale(0, newLeaf), "a different leaf object is stale");

        // Out-of-range slot → not stale (no false positive).
        assertFalse(cache.leafStale(99, wT));
    }

    @Test
    void traceCacheInvalidateClearsForReRecord() {
        TraceCache cache = new TraceCache();
        GraphTrace t = GraphTracer.record(lossOf(
            AD.vector(new double[]{1, 1}), AD.vector(new double[]{2, 2})).tensor);
        cache.store(t);
        assertTrue(cache.hasTraceFor(t.structureHash64()));
        cache.invalidate();
        assertFalse(cache.hasTraceFor(t.structureHash64()));
        assertEquals(3, cache.warmupStepsRemaining(), "invalidate resets warmup");
    }

    // ==================== helpers ====================

    private static float[] gradForLeaf(NativeGraphResult r, RereDiffTensor leaf) {
        for (int i = 0; i < r.leaves().size(); i++) {
            if (r.leaves().get(i) == leaf) return r.grads().get(i);
        }
        throw new AssertionError("leaf not found in native result");
    }
}
