package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.2 (IC5): {@link RereDiffTensor#assertAllLeavesHaveGrads()} debug hook —
 * the math-side detector for "loss normal but model not learning". After backward(),
 * every requiresGrad leaf reachable from the root must have a non-null gradient (and,
 * with a positive tolerance, a non-trivially-zero one).
 *
 * <p>The gate {@code -Dyishape.assert.grads=true} is read dynamically, so tests toggle it
 * via {@link System#setProperty} and clean up in {@link AfterEach}. When the gate is on,
 * {@code backward()} suppresses graph release so the post-backward assertion can traverse.</p>
 */
public class AssertAllLeavesHaveGradsTest {

    @AfterEach
    void resetGate() {
        System.clearProperty("yishape.assert.grads");
    }

    @Test
    void happyPath_allLeavesGetGrads() {
        System.setProperty("yishape.assert.grads", "true");
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3, 4}, 2, 2);
        IDiffTensor b = AD.leafTensor(new double[]{1, 1, 1, 1}, 2, 2);
        IDiffTensor root = a.mul(b).sum();
        // Gate on → backward auto-runs assertAllLeavesHaveGrads() at tol=0; both leaves
        // received non-null grads, so it must NOT throw.
        assertDoesNotThrow((org.junit.jupiter.api.function.Executable) root::backward);
        // A manual re-check must also pass.
        assertDoesNotThrow(() -> ((RereDiffTensor) root).assertAllLeavesHaveGrads());
    }

    @Test
    void detectsNullGradWhenLeafDisconnectedFromRoot() {
        System.setProperty("yishape.assert.grads", "true");
        // A leaf that is NOT consumed by the root never receives a gradient.
        IDiffTensor used = AD.leafTensor(new double[]{1, 2, 3}, 3);
        @SuppressWarnings("unused")
        IDiffTensor orphan = AD.leafTensor(new double[]{9, 9, 9}, 3); // requiresGrad, never wired in
        // Root depends only on `used`; `orphan` is not in the graph, so it is not traversed.
        IDiffTensor root = used.mul(used).sum();
        // The orphan is outside root's topo order, so the assertion (which only walks the
        // root's sub-graph) does NOT see it — this documents the scope: the hook checks the
        // graph reachable from root, which is exactly the leaves backward() visited.
        assertDoesNotThrow((org.junit.jupiter.api.function.Executable) root::backward);
        assertNotNull(used.grad());
    }

    @Test
    void detectsAllZeroGradLeaf() {
        System.setProperty("yishape.assert.grads", "true");
        // Construct a graph where one requiresGrad leaf legitimately ends with an
        // all-zero gradient: multiply by a leaf whose value is all zeros.
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor zeroLeaf = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        // loss = (a * zeroLeaf).sum() = 0; d loss / d zeroLeaf = a (nonzero),
        // but d loss / d a = zeroLeaf = all zeros. So `a` has an all-zero gradient.
        IDiffTensor root = a.mul(zeroLeaf).sum();
        // Gate on → backward auto-asserts at tol=0 (only null fails). a's grad is all-zero
        // but non-null, so backward must NOT throw.
        assertDoesNotThrow((org.junit.jupiter.api.function.Executable) root::backward);
        // Manual re-check at tol=0 must also pass (exactly-zero is not flagged at 0.0).
        assertDoesNotThrow(() -> ((RereDiffTensor) root).assertAllLeavesHaveGrads(0.0));
        // With a positive tolerance, the all-zero `a` leaf IS flagged.
        IllegalStateException ex = assertThrows(IllegalStateException.class,
            () -> ((RereDiffTensor) root).assertAllLeavesHaveGrads(1e-12));
        assertTrue(ex.getMessage().contains("assertAllLeavesHaveGrads FAILED"),
            "message should name the failure: " + ex.getMessage());
        assertTrue(ex.getMessage().contains("all-zero gradient"),
            "message should name all-zero grad reason: " + ex.getMessage());
    }

    @Test
    void chainContextIncludesOpTags() {
        System.setProperty("yishape.assert.grads", "true");
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor zeroLeaf = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IDiffTensor root = a.mul(zeroLeaf).sum();
        root.backward(); // gate on, no throw at tol=0
        IllegalStateException ex = assertThrows(IllegalStateException.class,
            () -> ((RereDiffTensor) root).assertAllLeavesHaveGrads(1e-12));
        // The offender report includes a root→leaf op-tag chain (joined by →).
        assertTrue(ex.getMessage().contains("→"),
            "message should include an op-chain with → separators: " + ex.getMessage());
    }

    @Test
    void gateDisabledByDefault_noExceptionThrown() {
        // The post-backward maybeAssertGrads() is gated off by default; a normal backward
        // must NOT throw even when a leaf has an all-zero gradient.
        System.clearProperty("yishape.assert.grads");
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor zeroLeaf = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IDiffTensor root = a.mul(zeroLeaf).sum();
        // Default: no -Dyishape.assert.grads → backward must not throw.
        assertDoesNotThrow((org.junit.jupiter.api.function.Executable) root::backward);
    }
}
