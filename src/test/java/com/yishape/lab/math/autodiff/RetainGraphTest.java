package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 4.3 Step 2.8 — verifies the {@code backward(boolean retainGraph)} contract.
 *
 * <p>By default {@code backward()} releases the graph edges of intermediate nodes
 * (inputs / backwardFn / symbolicBackwardFn) so the JVM can reclaim them. With
 * {@code retainGraph=true} those edges are preserved, enabling re-running
 * backward and second-order AD (symbolicBackwardFn must survive).
 *
 * <p><b>Test-graph note.</b> The root node is never cleared (it must stay
 * backward-able), and a fused single-hop graph (e.g. {@code pow().sum()} → one
 * {@code powSum} node) lets the root's backwardFn reach the leaf directly. To
 * observe edge clearing we therefore use a <em>multi-hop</em> graph
 * {@code x.exp().sigmoid().sum()} where the {@code exp} node sits between the
 * root and the leaf — clearing it severs the path regardless of whether
 * {@code sigmoid().sum()} fuses.
 */
public class RetainGraphTest {

    private static final float TOL = 1e-12f;

    private static List<RereDiffTensor> topo(RereDiffTensor root) {
        List<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        root.buildTopo(order, visited);
        return order;
    }

    /** Non-root, non-leaf intermediate nodes (the ones edge-clearing targets). */
    private static List<RereDiffTensor> intermediates(RereDiffTensor root) {
        List<RereDiffTensor> out = new ArrayList<>();
        for (RereDiffTensor v : topo(root)) {
            if (!v.isLeaf() && v != root) out.add(v);
        }
        return out;
    }

    @Test
    void retainGraphTrue_allowsSecondBackward() {
        RereDiffTensor x = new RereDiffTensor(new double[]{1.0, 2.0, 3.0}, 3);
        x.setRequiresGrad(true);
        IDiffTensor f = x.pow(2).sum();   // df/dx = 2x

        f.backward(true);
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f}, x.gradData(), TOL);

        // WHY (documented in RereDiffTensor.backwardImpl): "PyTorch semantics: only
        // clear NON-LEAF gradients. Leaves accumulate across backward() calls
        // (micro-batch gradient accumulation); callers must invoke zeroGradient()/
        // zeroGrad() explicitly between accumulation windows." So the second
        // backward ADDS 2x again — it does not overwrite. Callers wanting a fresh
        // window must zero the leaf grads between passes.
        f.backward(true);
        assertArrayEquals(new float[]{4.0f, 8.0f, 12.0f}, x.gradData(), TOL,
            "retainGraph=true: leaves accumulate across backward() calls (2x + 2x = 4x)");
    }

    @Test
    void retainGraphTrue_preservesIntermediateEdges() {
        RereDiffTensor x = new RereDiffTensor(new double[]{0.5, 1.0, 1.5}, 3);
        x.setRequiresGrad(true);
        RereDiffTensor f = (RereDiffTensor) x.exp().sigmoid().sum();

        f.backward(true);

        List<RereDiffTensor> mids = intermediates(f);
        assertFalse(mids.isEmpty(), "test graph must have at least one intermediate");
        for (RereDiffTensor v : mids) {
            assertNotNull(v.inputs(), "retainGraph=true must preserve inputs: " + v.opTag());
            assertNotNull(v.symbolicBackwardFn(),
                "retainGraph=true must preserve symbolicBackwardFn: " + v.opTag());
        }
    }

    @Test
    void retainGraphFalse_clearsIntermediateEdges() {
        RereDiffTensor x = new RereDiffTensor(new double[]{0.5, 1.0, 1.5}, 3);
        x.setRequiresGrad(true);
        RereDiffTensor f = (RereDiffTensor) x.exp().sigmoid().sum();

        f.backward(false);

        List<RereDiffTensor> mids = intermediates(f);
        assertFalse(mids.isEmpty(), "test graph must have at least one intermediate");
        for (RereDiffTensor v : mids) {
            assertNull(v.inputs(), "retainGraph=false must null intermediate inputs: " + v.opTag());
            assertNull(v.symbolicBackwardFn(),
                "retainGraph=false must null symbolicBackwardFn: " + v.opTag());
        }
    }

    @Test
    void retainGraphFalse_seversPathToLeafOnSecondBackward() {
        // Multi-hop: root → (fused sigmoid/sum or sum) → exp → x.
        // After backward(false) the exp node's edges are cleared, so a second
        // backward cannot propagate grad through exp to x.
        RereDiffTensor x = new RereDiffTensor(new double[]{0.5, 1.0, 1.5}, 3);
        x.setRequiresGrad(true);
        RereDiffTensor f = (RereDiffTensor) x.exp().sigmoid().sum();

        f.backward(false);
        float[] g1 = x.gradData().clone();
        // sanity: first backward reached x
        assertTrue(g1[0] > 0.0 && g1[1] > 0.0 && g1[2] > 0.0);

        // WHY (documented in RereDiffTensor.assertGraphNotReleased, C4): the old
        // contract let a second backward silently no-op (skip released nodes, leave
        // stale/missing leaf grads). Production now fails LOUDLY instead —
        // "Cannot backward through a graph whose intermediate nodes were already
        // released by a previous backward(). Call backward(retainGraph=true) on the
        // first pass, or combine the losses into a single scalar before backward()."
        IllegalStateException ex = assertThrows(IllegalStateException.class,
            () -> f.backward(false),
            "after retainGraph=false, second backward must throw loudly (C4), not silently no-op");
        assertTrue(ex.getMessage().contains("already released"),
            "C4 message must say the graph was already released, got: " + ex.getMessage());
    }

    @Test
    void defaultBackward_clearsLikeRetainFalse() {
        RereDiffTensor x = new RereDiffTensor(new double[]{0.5, 1.0, 1.5}, 3);
        x.setRequiresGrad(true);
        RereDiffTensor f = (RereDiffTensor) x.exp().sigmoid().sum();

        f.backward();  // no-arg → retainGraph=false

        for (RereDiffTensor v : intermediates(f)) {
            assertNull(v.symbolicBackwardFn(),
                "default backward() must clear graph (== retainGraph=false): " + v.opTag());
        }
    }

    @Test
    void retainGraphTrue_preservesSymbolicBackwardFnForSecondOrder() {
        // The whole point for higher-order AD: symbolicBackwardFn survives the
        // first backward so AD.grad() can still traverse the tape-of-tape.
        RereDiffTensor x = new RereDiffTensor(new double[]{0.0, 1.0, 2.0}, 3);
        x.setRequiresGrad(true);
        RereDiffTensor f = (RereDiffTensor) x.exp().sum();

        f.backward(true);

        boolean symbolicSurvives = false;
        for (RereDiffTensor v : topo(f)) {
            if (!v.isLeaf() && v.symbolicBackwardFn() != null) {
                symbolicSurvives = true;
                break;
            }
        }
        assertTrue(symbolicSurvives,
            "retainGraph=true must preserve symbolicBackwardFn for second-order AD");
    }

    @Test
    void retainGraphTrue_worksOnVectorFacade() {
        IDiffVector x = AD.vector(new double[]{1.0, 2.0, 3.0});
        IDiffVector f = x.pow(2).sum();

        f.backward(true);
        assertArrayEquals(new float[]{2.0f, 4.0f, 6.0f}, x.getGradient().getData(), TOL);

        // WHY: same PyTorch leaf-accumulation semantics as retainGraphTrue_allowsSecondBackward
        // (see RereDiffTensor.backwardImpl) — the vector facade delegates to the tensor
        // graph, so the second backward accumulates 2x into the leaf rather than
        // overwriting. Zero the leaf grads to start a fresh accumulation window.
        f.backward(true);
        assertArrayEquals(new float[]{4.0f, 8.0f, 12.0f}, x.getGradient().getData(), TOL,
            "retainGraph must work through the vector facade (leaf grads accumulate)");
    }
}
