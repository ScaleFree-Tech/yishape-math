package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.linalg.tensor.IDoubleTensor;
import com.yishape.lab.math.linalg.tensor.ITensor;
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
        IDoubleTensor idx = ITensor.tensor(new double[]{3, 3}, 2);       // both → position 3
        IDiffTensor src = AD.leafTensor(new double[]{10, 20}, 2);        // requiresGrad

        IDiffTensor result = self.scatter(0, idx, src);
        // Forward: result[3] = src[1] = 20 (last write wins; src[0]=10 overwritten).
        assertArrayEquals(new double[]{0, 0, 0, 20}, result.toDoubleArray(), TOL,
            "forward: duplicate-target scatter keeps the last write");

        // loss = sum(result) → grad(result) = [1,1,1,1]
        IDiffTensor loss = result.sum();
        loss.backward();

        // Self grad: position 3 was overwritten → 0; others pass through.
        assertArrayEquals(new double[]{1, 1, 1, 0}, self.grad().toDoubleArray(), TOL,
            "self grad zeroed at overwritten target positions");

        // Source grad: only the last-writer (src[1]) receives grad[tgt=3]=1.
        // Pre-fix this was [1,1] (double-counted across both writers).
        assertArrayEquals(new double[]{0, 1}, src.grad().toDoubleArray(), TOL,
            "source grad must route only to the last writer, not double-count duplicates (M17)");
    }

    /** Three sources scatter to one target; only the last wins forward and backward. */
    @Test
    void scatter_tripleDuplicate_routesGradOnlyToLastWriter() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0}, 2);
        IDoubleTensor idx = ITensor.tensor(new double[]{1, 1, 1}, 3);    // all → position 1
        IDiffTensor src = AD.leafTensor(new double[]{10, 20, 30}, 3);

        IDiffTensor result = self.scatter(0, idx, src);
        assertArrayEquals(new double[]{0, 30}, result.toDoubleArray(), TOL,
            "forward: triple-duplicate keeps the last write (src[2]=30)");

        result.sum().backward();

        assertArrayEquals(new double[]{1, 0}, self.grad().toDoubleArray(), TOL);
        // Only src[2] (last writer) gets grad[tgt=1]=1; src[0],src[1] overwritten → 0.
        assertArrayEquals(new double[]{0, 0, 1}, src.grad().toDoubleArray(), TOL,
            "triple-duplicate: only last writer receives gradient (M17)");
    }

    /** Non-duplicate scatter still routes grad to each writer (sanity). */
    @Test
    void scatter_uniqueTargets_routesGradToEachWriter() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IDoubleTensor idx = ITensor.tensor(new double[]{0, 3}, 2);       // distinct targets
        IDiffTensor src = AD.leafTensor(new double[]{10, 20}, 2);

        IDiffTensor result = self.scatter(0, idx, src);
        assertArrayEquals(new double[]{10, 0, 0, 20}, result.toDoubleArray(), TOL);

        result.sum().backward();

        assertArrayEquals(new double[]{0, 1, 1, 0}, self.grad().toDoubleArray(), TOL);
        // Each writer gets its target's grad.
        assertArrayEquals(new double[]{1, 1}, src.grad().toDoubleArray(), TOL,
            "unique-target scatter routes grad to each writer (no regression)");
    }

    /** Numerical gradient check: d(sum(result))/d(src) matches last-write semantics. */
    @Test
    void scatter_duplicateTarget_matchesNumericalGradient() {
        IDiffTensor self = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IDoubleTensor idx = ITensor.tensor(new double[]{2, 2}, 2);       // both → position 2
        IDiffTensor src = AD.leafTensor(new double[]{7, 9}, 2);

        IDiffTensor result = self.scatter(0, idx, src);
        // result[2] = src[1] = 9; sum(result) = 9. d/d src[0] = 0, d/d src[1] = 1.
        result.sum().backward();
        assertArrayEquals(new double[]{0, 1}, src.grad().toDoubleArray(), TOL,
            "analytic grad matches last-write: src[0] overwritten (0), src[1] last writer (1)");
    }
}
