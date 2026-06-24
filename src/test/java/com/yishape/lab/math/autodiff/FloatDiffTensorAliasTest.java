package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.FloatDiffTensor;

import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.Test;

/**
 * Regression for C3: {@link FloatDiffTensor#syncFloatToDouble()} must give each
 * leaf an <b>exclusive</b> FP64 value array.
 *
 * <p>Root cause: {@code RereDoubleTensor(double[], shape)} holds a <i>reference</i>
 * to the passed array (it does not copy). The old {@code syncFloatToDouble} reused
 * a shared {@code ThreadLocal<double[]> SYNC_BUF}; for any two FP32 leaves of the
 * same length the buffer was not reallocated, so both leaves' value tensors backed
 * onto the same {@code double[]} — the second sync silently overwrote the first's
 * weights. In a real model many FP32 parameter leaves share a size (e.g. all bias
 * vectors of width {@code hiddenDim}), so this corrupted forward values and
 * gradients with no exception.
 */
public class FloatDiffTensorAliasTest {

    @Test
    void sameSizeLeavesDoNotAliasAfterSync() {
        FloatDiffTensor a = new FloatDiffTensor(new float[]{1.0f, 2.0f, 3.0f}, 3);
        FloatDiffTensor b = new FloatDiffTensor(new float[]{10.0f, 20.0f, 30.0f}, 3);
        a.syncFloatToDouble();
        b.syncFloatToDouble();

        double[] av = a.value().toDoubleArray();
        double[] bv = b.value().toDoubleArray();

        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, av, 1e-12,
            "A's value corrupted by B's sync (shared SYNC_BUF alias)");
        assertArrayEquals(new double[]{10.0, 20.0, 30.0}, bv, 1e-12,
            "B's value wrong after sync");

        // Re-syncing A must not disturb B's already-synced value.
        a.setFloatData(new float[]{7.0f, 8.0f, 9.0f});
        a.syncFloatToDouble();
        assertArrayEquals(new double[]{10.0, 20.0, 30.0}, b.value().toDoubleArray(), 1e-12,
            "B's value disturbed by A's re-sync (alias)");
        assertArrayEquals(new double[]{7.0, 8.0, 9.0}, a.value().toDoubleArray(), 1e-12,
            "A's re-synced value wrong");
    }

    @Test
    void manySameSizeLeavesAllIndependent() {
        // Stress: many same-sized leaves — the pattern that maximizes aliasing
        // under the old shared buffer (only one length bucket reused).
        int n = 8;
        FloatDiffTensor[] leaves = new FloatDiffTensor[n];
        for (int i = 0; i < n; i++) {
            leaves[i] = new FloatDiffTensor(new float[]{i, i + 0.5f, i * 2.0f}, 3);
        }
        for (FloatDiffTensor f : leaves) {
            f.syncFloatToDouble();
        }
        for (int i = 0; i < n; i++) {
            assertArrayEquals(new double[]{i, i + 0.5, i * 2.0},
                leaves[i].value().toDoubleArray(), 1e-12,
                "leaf " + i + " value aliased with another leaf");
        }
    }
}
