package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.4 (IC8, §10 item 2): {@link BatchedDiffTensor#assertBatchedContext} debug hook
 * — the math-side detector for a BatchedDiffTensor exit that leaks a degenerate parent
 * type (dropping the batch axis) or a reduction that collapses the batch dim.
 *
 * <p>The gate {@code -Dyishape.batch.assert=true} is read dynamically, so tests toggle it
 * via {@link System#setProperty} and clean up in {@link AfterEach}.</p>
 */
public class BatchedDiffTensorAssertTest {

    @AfterEach
    void resetGate() {
        System.clearProperty("yishape.batch.assert");
    }

    /** [3, 4] batched tensor, depth 1 — user-visible shape [4]. */
    private BatchedDiffTensor batched3x4() {
        double[] raw = new double[12];
        for (int i = 0; i < 12; i++) raw[i] = i + 1;
        RereDiffTensor data = new RereDiffTensor(raw, 3, 4);
        return new BatchedDiffTensor(data, 1);
    }

    @Test
    void gateOff_noExceptionOnExits() {
        System.clearProperty("yishape.batch.assert");
        BatchedDiffTensor bdt = batched3x4();
        // Default gate off — exits must not throw, and assertBatchedContext is a no-op.
        assertDoesNotThrow(() -> bdt.split(2, 0));
        assertDoesNotThrow(() -> bdt.chunk(3, 0));
        assertDoesNotThrow(() -> bdt.unbind(0));
        assertDoesNotThrow(() -> bdt.detach());
        // Calling the callback directly on a non-batched tensor with gate off = no-op.
        RereDiffTensor plain = new RereDiffTensor(new double[]{1, 2, 3, 4}, 4);
        assertDoesNotThrow(() -> BatchedDiffTensor.assertBatchedContext(plain, 1));
    }

    @Test
    void gateOn_splitPreservesBatchContext() {
        System.setProperty("yishape.batch.assert", "true");
        BatchedDiffTensor bdt = batched3x4();
        // split along user dim 0 (physical dim 1) of [3,4] → each half [3,2], still batched.
        IDiffTensor[] parts = bdt.split(2, 0);
        assertEquals(2, parts.length);
        for (IDiffTensor t : parts) {
            assertTrue(t.isBatched());
            assertEquals(1, t.batchDimCount());
        }
    }

    @Test
    void gateOn_detachPreservesBatchContext() {
        System.setProperty("yishape.batch.assert", "true");
        BatchedDiffTensor bdt = batched3x4();
        IDiffTensor d = bdt.detach();
        assertTrue(d.isBatched());
        assertEquals(1, d.batchDimCount());
    }

    @Test
    void gateOn_detectsLeakedParentType() {
        System.setProperty("yishape.batch.assert", "true");
        // A plain (non-batched) tensor passed to the callback with a positive expected
        // nesting depth is exactly the "exit leaked a degenerate parent type" signature.
        RereDiffTensor plain = new RereDiffTensor(new double[]{1, 2, 3, 4}, 4);
        IllegalStateException ex = assertThrows(IllegalStateException.class,
            () -> BatchedDiffTensor.assertBatchedContext(plain, 1));
        assertTrue(ex.getMessage().contains("batch-context lost"),
            "message should name the lost-context failure: " + ex.getMessage());
    }

    @Test
    void gateOn_detectsNestingDepthMismatch() {
        System.setProperty("yishape.batch.assert", "true");
        // A depth-1 batched tensor inspected as if it should be depth-2 → mismatch.
        BatchedDiffTensor bdt = batched3x4();
        IllegalStateException ex = assertThrows(IllegalStateException.class,
            () -> BatchedDiffTensor.assertBatchedContext(bdt, 2));
        assertTrue(ex.getMessage().contains("nestingDepth"),
            "message should name the nesting-depth mismatch: " + ex.getMessage());
    }

    @Test
    void gateOn_nullAndDisabledAreNoOps() {
        System.setProperty("yishape.batch.assert", "true");
        // null is a no-op even with the gate on.
        assertDoesNotThrow(() -> BatchedDiffTensor.assertBatchedContext(null, 1));
        // Turning the gate back off makes a non-batched tensor a no-op again.
        System.clearProperty("yishape.batch.assert");
        RereDiffTensor plain = new RereDiffTensor(new double[]{1, 2, 3, 4}, 4);
        assertDoesNotThrow(() -> BatchedDiffTensor.assertBatchedContext(plain, 1));
    }
}
