package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 6.5 (IC2): tensor-level gradient checkpointing ({@link CheckpointTensor} /
 * {@link AD#checkpointTensor}). Verifies the recomputed backward produces gradients
 * identical to the non-checkpointed forward, and that input + weight leaves both
 * receive correct gradients.
 */
public class CheckpointTensorTest {

    /** Element-wise mul then sum: loss = sum(x * w). d loss/d x = w, d loss/d w = x. */
    private static java.util.function.Function<IDiffTensor, IDiffTensor> mulFn(IDiffTensor w) {
        return t -> t.mul(w);
    }

    @Test
    void checkpointGradientsMatchNonCheckpointed() {
        // Reference (non-checkpointed)
        IDiffTensor xRef = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor wRef = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor lossRef = xRef.mul(wRef).sum();
        lossRef.backward();
        double[] xGradRef = xRef.grad().toDoubleArray();
        double[] wGradRef = wRef.grad().toDoubleArray();

        // Checkpointed — fresh leaves with the same values
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor w = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor cp = AD.checkpointTensor(mulFn(w), x);
        IDiffTensor loss = cp.sum();
        loss.backward();

        assertArrayEquals(xGradRef, x.grad().toDoubleArray(), 1e-12,
            "input gradient must match non-checkpointed reference");
        assertArrayEquals(wGradRef, w.grad().toDoubleArray(), 1e-12,
            "weight gradient must match non-checkpointed reference");
    }

    @Test
    void inputGradientFlowsThroughRecompute() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor w = AD.leafTensor(new double[]{2, 2, 2, 2}, 4);
        IDiffTensor cp = AD.checkpointTensor(mulFn(w), x);
        cp.sum().backward();
        // d sum(x*w)/dx = w
        assertArrayEquals(new double[]{2, 2, 2, 2}, x.grad().toDoubleArray(), 1e-12);
        // d sum(x*w)/dw = x
        assertArrayEquals(new double[]{1, 2, 3, 4}, w.grad().toDoubleArray(), 1e-12);
    }

    @Test
    void checkpointPreservesForwardValue() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        IDiffTensor w = AD.leafTensor(new double[]{5, 6, 7, 8}, 4);
        IDiffTensor cp = AD.checkpointTensor(mulFn(w), x);
        // Forward value = x*w (computed once at construction, cached).
        assertArrayEquals(new double[]{5, 12, 21, 32}, cp.toDoubleArray(), 1e-12);
    }

    @Test
    void deeperChainMatchesReference() {
        // loss = sum(relu(x * w + b)) checkpointed at the x*w+b stage.
        IDiffTensor xRef = AD.leafTensor(new double[]{1, -2, 3, -4}, 4);
        IDiffTensor wRef = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor bRef = AD.leafTensor(new double[]{0, 3, 0, 3}, 4);
        IDiffTensor lossRef = xRef.mul(wRef).add(bRef).relu().sum();
        lossRef.backward();
        double[] xGradRef = xRef.grad().toDoubleArray();
        double[] wGradRef = wRef.grad().toDoubleArray();
        double[] bGradRef = bRef.grad().toDoubleArray();

        IDiffTensor x = AD.leafTensor(new double[]{1, -2, 3, -4}, 4);
        IDiffTensor w = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor b = AD.leafTensor(new double[]{0, 3, 0, 3}, 4);
        // Checkpoint the linear stage; relu+sum is outside the checkpoint.
        IDiffTensor lin = AD.checkpointTensor(t -> t.mul(w).add(b), x);
        IDiffTensor loss = lin.relu().sum();
        loss.backward();

        assertArrayEquals(xGradRef, x.grad().toDoubleArray(), 1e-12,
            "x grad must match reference through checkpointed linear + relu");
        assertArrayEquals(wGradRef, w.grad().toDoubleArray(), 1e-12,
            "w grad must match reference");
        assertArrayEquals(bGradRef, b.grad().toDoubleArray(), 1e-12,
            "b grad must match reference");
    }
}
