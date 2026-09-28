package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.gpu.GpuSwitch;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.1 — copy-on-execute native graph execution. Locks the pure contract of
 * {@link GpuGraphExecutor#tryExecutePure} / {@link HpcGraphExecutor#tryExecutePure}:
 *
 * <ol>
 *   <li><b>Purity</b>: a native run does NOT write grads onto the live leaves
 *       ({@code accGrad} is a separate explicit step via
 *       {@link RereDiffTensor#applyNativeGrads}).</li>
 *   <li><b>No detach</b>: the live {@code RereDiffTensor} tree is left intact — a
 *       subsequent {@code loss.backward()} on the very same graph works and produces
 *       the same grads. This is the invariant the old apply-and-detach
 *       {@code tryExecute} broke, which forced the dl Trainer to gate native OFF
 *       (the C2 weakness).</li>
 *   <li><b>C2 regression</b>: the SAME graph can be executed native for N training
 *       steps without rebuilding — the exact scenario that stalled (detach nulls
 *       {@code backwardFn}/{@code inputs}, step 2 sees a truncated graph).</li>
 * </ol>
 *
 * <p>GPU/HPC-gated tests no-op when the native backend is unavailable; the
 * no-side-effect invariant is also asserted on the unavailable (null-return) path,
 * which always runs.
 */
public class CopyOnExecuteTest {

    private static boolean gpuPresent;
    private static boolean hpcPresent;

    @BeforeAll
    static void detect() {
        System.setProperty("yishape.gpu.minElements", "0");
        System.setProperty("yishape.gpu.minAvgNodeElems", "0");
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

    // ==================== Purity: no grad write, no detach ====================

    /**
     * Always runs. When the native backend is unavailable, {@code tryExecutePure}
     * must return {@code null} AND leave the live graph untouched — no grad write,
     * no detach. The unavailable path must be a pure no-op (the contract that makes
     * a native failure safe to fall back from with {@code loss.backward()}).
     */
    @Test
    void pureIsNoOpWhenGpuUnavailable() {
        GpuSwitch.disable();
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);

        NativeGraphResult r = GpuGraphExecutor.tryExecutePure(loss);

        assertNull(r, "tryExecutePure must return null when GPU is disabled");
        // Purity: no grad written onto leaves.
        assertNull(((RereDiffVector) w).tensor.gradData(), "pure run must not write w.grad");
        assertNull(((RereDiffVector) x).tensor.gradData(), "pure run must not write x.grad");
        // No detach: backward() on the untouched graph must still work.
        loss.backward();
        assertArrayEquals(new float[]{3, 4, 5}, ((RereDiffVector) w).tensor.gradData(), 1e-9f);
        assertArrayEquals(new float[]{2, 2, 2}, ((RereDiffVector) x).tensor.gradData(), 1e-9f);
    }

    /**
     * GPU-gated. The core 6.1 invariant: a successful native run returns correct
     * grads but does NOT write them onto the live leaves and does NOT detach —
     * proven by a subsequent {@code loss.backward()} on the same graph producing
     * the same grads (it would NPE or stall on a detached graph).
     */
    @Test
    void pureDoesNotWriteOrDetachOnSuccess() {
        if (!gpuPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        NativeGraphResult r = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(r, "GPU native run should succeed for abs(mul).sum()");
        assertEquals(24.0, r.loss(), 1e-4); // sum(|2*{3,4,5}|) = 6+8+10

        // Purity: native run did NOT write grads onto the live leaves.
        assertNull(wT.gradData(), "tryExecutePure must not accGrad onto leaves");

        // No detach: backward() on the SAME intact graph works and matches native grads.
        loss.backward();
        float[] cpuGradW = wT.gradData();
        assertNotNull(cpuGradW);
        // Find w's native grad (aligned 1:1 with r.leaves()) and compare to CPU backward.
        float[] nativeGradW = gradForLeaf(r, wT);
        assertArrayEquals(nativeGradW, cpuGradW, 1e-4f,
            "native grads must match CPU backward (intact-graph invariant)");
        assertArrayEquals(new float[]{3, 4, 5}, cpuGradW, 1e-4f);
    }

    /** HPC mirror of {@link #pureDoesNotWriteOrDetachOnSuccess}. */
    @Test
    void hpcPureDoesNotWriteOrDetachOnSuccess() {
        if (!hpcPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        NativeGraphResult r = HpcGraphExecutor.tryExecutePure(loss);
        if (r == null) return; // HPC graph path may decline this op set
        assertEquals(24.0, r.loss(), 1e-4);
        assertNull(wT.gradData(), "tryExecutePure must not accGrad onto leaves");
        loss.backward();
        float[] nativeGradW = gradForLeaf(r, wT);
        assertArrayEquals(nativeGradW, wT.gradData(), 1e-4f);
    }

    // ==================== C2 regression: reuse the same graph for N steps ====================

    /**
     * The C2 regression. Reuse the SAME graph for two consecutive native steps
     * (the training-loop scenario). The old apply-and-detach {@code tryExecute}
     * nulled {@code inputs}/{@code backwardFn} after step 1, so step 2's
     * {@code buildTopo} saw a truncated graph and stalled. The pure path detaches
     * nothing, so step 2 produces identical grads.
     */
    @Test
    void sameGraphReusableAcrossTwoNativeSteps() {
        if (!gpuPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x); // built ONCE, reused
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        // Step 1
        NativeGraphResult r1 = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(r1, "step 1 native run should succeed");
        RereDiffTensor.applyNativeGrads(r1.leaves(), r1.grads());
        float[] gradAfterStep1 = wT.gradData().clone();
        assertArrayEquals(new float[]{3, 4, 5}, gradAfterStep1, 1e-4f);

        // Simulate optimizer step: zero the leaf grad (leaf value unchanged here).
        wT.setGradData(null);

        // Step 2 — SAME graph, no rebuild. Old detach path would stall here.
        NativeGraphResult r2 = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(r2, "step 2 native run must succeed — graph was not detached by step 1");
        assertEquals(r1.loss(), r2.loss(), 1e-9, "same graph + same data → same loss");
        RereDiffTensor.applyNativeGrads(r2.leaves(), r2.grads());
        assertArrayEquals(gradAfterStep1, wT.gradData(), 1e-9f,
            "step 2 grads must equal step 1 (no detach-induced truncation)");
    }

    /**
     * A shared leaf used by two DIFFERENT loss graphs: each native run is pure, so
     * the shared leaf is never polluted by a detach side-effect and accumulates
     * correctly across both graphs.
     */
    @Test
    void sharedLeafAcrossTwoGraphsAccumulates() {
        if (!gpuPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2}); // shared leaf
        RereDiffTensor wT = ((RereDiffVector) w).tensor;
        IDiffVector x1 = AD.vector(new double[]{3, 4, 5});
        IDiffVector x2 = AD.vector(new double[]{1, 1, 1});

        NativeGraphResult r1 = GpuGraphExecutor.tryExecutePure(lossOf(w, x1));
        assertNotNull(r1);
        RereDiffTensor.applyNativeGrads(r1.leaves(), r1.grads());
        assertArrayEquals(new float[]{3, 4, 5}, wT.gradData(), 1e-4f);

        NativeGraphResult r2 = GpuGraphExecutor.tryExecutePure(lossOf(w, x2));
        assertNotNull(r2);
        // applyNativeGrads ADDs in place → shared leaf accumulates both graphs' grads.
        RereDiffTensor.applyNativeGrads(r2.leaves(), r2.grads());
        assertArrayEquals(new float[]{4, 5, 6}, wT.gradData(), 1e-4f);
    }

    // ==================== Validation mode (native-vs-CPU backward guard) ====================

    /**
     * §9.3 validation mode: {@link NativeGraphValidator} runs a native pass AND a
     * CPU backward on the same intact graph and compares per-leaf grads. On a
     * supported op set the native backward must match CPU within f32-vs-f64 tol.
     */
    @Test
    void nativeValidatorMatchesCpuBackward() {
        if (!gpuPresent) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);

        NativeGraphValidator.Result r = NativeGraphValidator.validate(loss, 1e-4);
        assertTrue(r.nativeRan(), "native run should succeed for abs(mul).sum()");
        assertTrue(r.gradMatch(),
            "native backward must match CPU within tol (maxAbsDiff=" + r.maxAbsDiff() + ")");
        assertTrue(r.maxAbsDiff() < 1e-4);
    }

    /** When the native backend is unavailable, the validator reports nativeRan=false. */
    @Test
    void nativeValidatorReportsUnavailable() {
        GpuSwitch.disable();
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);

        NativeGraphValidator.Result r = NativeGraphValidator.validate(loss, 1e-4);
        assertFalse(r.nativeRan());
        assertFalse(r.gradMatch());
    }

    // ==================== helpers ====================

    private static float[] gradForLeaf(NativeGraphResult r, RereDiffTensor leaf) {
        for (int i = 0; i < r.leaves().size(); i++) {
            if (r.leaves().get(i) == leaf) {
                float[] d = r.grads().get(i);
                float[] f = new float[d.length];
                for (int j = 0; j < d.length; j++) f[j] = (float) d[j];
                return f;
            }
        }
        throw new AssertionError("leaf not found in native result");
    }

    private static java.util.List<float[]> toFloatGrads(java.util.List<double[]> grads) {
        var result = new java.util.ArrayList<float[]>(grads.size());
        for (double[] d : grads) {
            float[] f = new float[d.length];
            for (int j = 0; j < d.length; j++) f[j] = (float) d[j];
            result.add(f);
        }
        return result;
    }
}
