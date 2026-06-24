package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.8 (IC7): {@link RereDiffTensor#backwardStopAt(java.util.Set)} — subgraph-isolated
 * backward. A {@code stopAt} node receives its gradient from upstream but does not propagate
 * to its inputs, enabling per-layer gradient inspection without rerunning the whole graph.
 */
public class BackwardStopAtTest {

    /** Build x → a=2x → b=6x → loss=sum(b). Full backward: x.grad=6, a.grad=3, b.grad=1. */
    private static RereDiffTensor[] buildChain() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        RereDiffTensor a = (RereDiffTensor) x.mul(2.0);
        RereDiffTensor b = (RereDiffTensor) a.mul(3.0);
        RereDiffTensor loss = (RereDiffTensor) b.sum();
        return new RereDiffTensor[]{x, a, b, loss};
    }

    @Test
    void stopAtHaltsPropagationBeforeInputs() {
        RereDiffTensor[] c = buildChain();
        RereDiffTensor x = c[0], a = c[1], b = c[2], loss = c[3];
        loss.backwardStopAt(java.util.Set.of(a));
        // a received grad from b (b.grad=1, d b/d a=3 → a.grad=3) but did not propagate to x.
        assertArrayEquals(new double[]{3, 3, 3, 3}, a.grad, 1e-12,
            "stopAt node must still receive its gradient from upstream");
        assertNull(x.grad,
            "inputs of a stopAt node must receive NO gradient (propagation halted)");
        assertArrayEquals(new double[]{1, 1, 1, 1}, b.grad, 1e-12,
            "nodes above the stopAt boundary are unaffected");
    }

    @Test
    void stopAtMatchesFullBackwardAboveBoundary() {
        // Full backward reference.
        RereDiffTensor[] ref = buildChain();
        ref[3].backward();
        double[] aGradFull = ref[1].grad.clone();
        double[] bGradFull = ref[2].grad.clone();

        // stopAt at a: everything from loss down to a must match the full backward.
        RereDiffTensor[] c = buildChain();
        RereDiffTensor a = c[1], b = c[2], loss = c[3];
        loss.backwardStopAt(java.util.Set.of(a));
        assertArrayEquals(aGradFull, a.grad, 1e-12,
            "a.grad must match full backward (only the subgraph below a is skipped)");
        assertArrayEquals(bGradFull, b.grad, 1e-12);
    }

    @Test
    void stopAtAtLeafActsAsFullBackwardForThatLeaf() {
        // Stopping at the input leaf x: x receives grad but has no backwardFn anyway,
        // so this is equivalent to full backward (x.grad set, nothing below to skip).
        RereDiffTensor[] c = buildChain();
        RereDiffTensor x = c[0], loss = c[3];
        loss.backwardStopAt(java.util.Set.of(x));
        // Full backward would give x.grad = 6.
        assertArrayEquals(new double[]{6, 6, 6, 6}, x.grad, 1e-12,
            "stopping at the input leaf is equivalent to full backward for that leaf");
    }

    @Test
    void nullStopAtIsFullBackwardRetainingGraph() {
        RereDiffTensor[] c = buildChain();
        RereDiffTensor x = c[0], a = c[1], loss = c[3];
        loss.backwardStopAt(null);
        assertArrayEquals(new double[]{6, 6, 6, 6}, x.grad, 1e-12,
            "null stopAt = full backward");
        assertArrayEquals(new double[]{3, 3, 3, 3}, a.grad, 1e-12);
    }

    @Test
    void graphRetainedAfterStopAt() {
        // Diagnostic tool must retain the graph so it can be inspected/reused.
        RereDiffTensor[] c = buildChain();
        RereDiffTensor a = c[1], loss = c[3];
        loss.backwardStopAt(java.util.Set.of(a));
        assertNotNull(loss.inputs, "graph must be retained after backwardStopAt (diagnostic)");
        assertNotNull(a.inputs, "stopAt node's inputs must still be present (retained)");
    }
}
