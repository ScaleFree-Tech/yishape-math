package com.yishape.lab.math.autodiff.vmap;

import com.yishape.lab.math.compute.ops.ReduceOperation;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * F-CRIT-6: parallel batchReduce must reduce each chunk's OWN row block.
 * The old reduceRowsSequential lacked a row offset, so every chunk reduced
 * rows [0, chunkLen) of the full array — rows past chunk 0 all received
 * chunk-0's result whenever the parallel path engaged (n ≥ 256, n·d ≥ 100 000).
 */
class SisdVMapParallelReduceTest {

    @Test
    void parallelBatchReduceUsesCorrectRowOffsets() {
        int n = 512, d = 256; // ≥ both parallel thresholds → parallel path engaged
        float[] flat = new float[n * d];
        for (int i = 0; i < flat.length; i++) flat[i] = (i % 7) + 1f;

        SisdVMap m = new SisdVMap();
        float[] out = m.batchReduce(flat, n, d, ReduceOperation.SUM);
        assertEquals(n, out.length);

        // expected sum for row r = Σ_j ((r*d + j) % 7) + 1
        for (int r : new int[]{0, 1, 100, 300, 511}) {
            double expected = 0;
            for (int j = 0; j < d; j++) expected += ((r * d + j) % 7) + 1;
            assertEquals((float) expected, out[r], 1e-2,
                "row " + r + " must reduce ITS OWN block (old bug: all rows got row-0's chunk result)");
        }
        // rows in different mod-7 phases must not all be identical
        assertNotEquals(out[0], out[1], 1e-6,
            "adjacent rows with different element phases must differ — identical values indicate the offset bug");
    }
}
