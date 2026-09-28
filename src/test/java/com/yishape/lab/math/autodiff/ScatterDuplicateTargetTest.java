package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression for M17: {@code scatter} (assignment, last-write-wins) backward
 * must route the target's gradient ONLY to the last-writer source, not to
 * every source that mapped to the target.
 *
 * <p><b>Root cause.</b> Forward does {@code result[tgt] = src[srcFlat]} per
 * index entry — duplicate targets keep the LAST write. The old backward did
 * {@code dxSrc[srcFlat[i]] += grad[tgtFlat[i]]} for EVERY index entry i, so a
 * target written by k duplicate sources had its gradient added k times — once
 * to each writer, including the k-1 overwritten sources whose true derivative
 * is 0. That double-counted (and mis-routed) the source gradient.
 *
 * <p><b>Fix.</b> Compute {@code lastWriterSrc[tgt]} (srcFlat of the final index
 * entry writing to tgt) and route {@code dxSrc[lastWriterSrc[tgt]] += grad[tgt]}
 * only. Overwritten sources correctly receive 0 for that target.
 *
 * <p>Note: {@code scatterAdd} (accumulation) legitimately sums to all writers
 * and is unaffected — only {@code scatter} was wrong.
 */
public class ScatterDuplicateTargetTest {

    private static final double TOL = 1e-12;

    /** Two source elements scatter to the SAME target; only the last wins. */
    @Test
    void scatter_duplicateTarget_routesGradOnlyToLastWriter() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);   // requiresGrad
        IFloatTensor idx = IFloatTensor.tensor(new float[]{3f, 3f}, 2);       // both → position 3
        IDiffTensor src = AD.leafTensor(new double[]{10, 20}, 2);        // requiresGrad

        IDiffTensor result = self.scatter(0, idx, src);
        // Forward: result[3] = src[1] = 20 (last write wins; src[0]=10 overwritten).
        assertArrayEquals(new float[]{0, 0, 0, 20f}, result.toFloatArray(), (float) TOL,
            "forward: duplicate-target scatter keeps the last write");

        // loss = sum(result) → grad(result) = [1,1,1,1]
        IDiffTensor loss = result.sum();
        loss.backward();

        // Self grad: position 3 was overwritten → 0; others pass through.
        assertArrayEquals(new float[]{1, 1, 1, 0}, self.grad().toFloatArray(), (float) TOL,
            "self grad zeroed at overwritten target positions");

        // Source grad: only the last-writer (src[1]) receives grad[tgt=3]=1.
        // Pre-fix this was [1,1] (double-counted across both writers).
        assertArrayEquals(new float[]{0, 1}, src.grad().toFloatArray(), (float) TOL,
            "source grad must route only to the last writer, not double-count duplicates (M17)");
    }

    /** Three sources scatter to one target; only the last wins forward and backward. */
    @Test
    void scatter_tripleDuplicate_routesGradOnlyToLastWriter() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0}, 2);
        IFloatTensor idx = IFloatTensor.tensor(new float[]{1f, 1f, 1f}, 3);    // all → position 1
        IDiffTensor src = AD.leafTensor(new double[]{10, 20, 30}, 3);

        IDiffTensor result = self.scatter(0, idx, src);
        assertArrayEquals(new float[]{0, 30f}, result.toFloatArray(), (float) TOL,
            "forward: triple-duplicate keeps the last write (src[2]=30)");

        result.sum().backward();

        assertArrayEquals(new float[]{1, 0}, self.grad().toFloatArray(), (float) TOL);
        // Only src[2] (last writer) gets grad[tgt=1]=1; src[0],src[1] overwritten → 0.
        assertArrayEquals(new float[]{0, 0, 1}, src.grad().toFloatArray(), (float) TOL,
            "triple-duplicate: only last writer receives gradient (M17)");
    }

    /** Non-duplicate scatter still routes grad to each writer (sanity). */
    @Test
    void scatter_uniqueTargets_routesGradToEachWriter() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IFloatTensor idx = IFloatTensor.tensor(new float[]{0f, 3f}, 2);       // distinct targets
        IDiffTensor src = AD.leafTensor(new double[]{10, 20}, 2);

        IDiffTensor result = self.scatter(0, idx, src);
        assertArrayEquals(new float[]{10, 0, 0, 20}, result.toFloatArray(), (float) TOL);

        result.sum().backward();

        assertArrayEquals(new float[]{0, 1, 1, 0}, self.grad().toFloatArray(), (float) TOL);
        // Each writer gets its target's grad.
        assertArrayEquals(new float[]{1, 1}, src.grad().toFloatArray(), (float) TOL,
            "unique-target scatter routes grad to each writer (no regression)");
    }

    /** Numerical gradient check: d(sum(result))/d(src) matches last-write semantics. */
    @Test
    void scatter_duplicateTarget_matchesNumericalGradient() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IFloatTensor idx = IFloatTensor.tensor(new float[]{2f, 2f}, 2);       // both → position 2
        IDiffTensor src = AD.leafTensor(new double[]{7, 9}, 2);

        IDiffTensor result = self.scatter(0, idx, src);
        // result[2] = src[1] = 9; sum(result) = 9. d/d src[0] = 0, d/d src[1] = 1.
        result.sum().backward();
        assertArrayEquals(new float[]{0, 1}, src.grad().toFloatArray(), (float) TOL,
            "analytic grad matches last-write: src[0] overwritten (0), src[1] last writer (1)");
    }
}
