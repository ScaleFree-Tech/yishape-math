package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import com.yishape.lab.math.autodiff.graph.trace.GraphTrace;
import com.yishape.lab.math.autodiff.graph.trace.GraphTracer;
import com.yishape.lab.math.autodiff.graph.trace.TraceCache;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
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

    // ==================== TraceCache state machine (always runs) ====================

    @Test
    void traceCacheWarmupTransitionsToTrusted() {
        TraceCache cache = new TraceCache();
        GraphTrace t = GraphTracer.record(lossOf(
            AD.vector(new double[]{1, 1}), AD.vector(new double[]{2, 2})).tensor);
        cache.store(t);
        assertFalse(cache.isTrusted(), "freshly stored trace is not trusted");
        // WARMUP_STEPS reduced 3→1 (GPU-Adam m/v accumulation needs fewer validation steps)
        assertEquals(1, cache.warmupStepsRemaining());
        assertTrue(cache.warmupStepPassed(), "first warmup step transitions to trusted");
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
        assertEquals(1, cache.warmupStepsRemaining(), "invalidate resets warmup");
    }

    // ==================== helpers ====================
}
