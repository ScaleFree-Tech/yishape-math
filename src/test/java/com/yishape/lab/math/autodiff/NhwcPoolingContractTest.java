package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * NHWC pooling contract: input [N,H,W,C] → output [N,outH,outW,C], computed
 * natively in NHWC with no layout conversion anywhere inside the ops.
 *
 * Covers:
 * <ul>
 *   <li>max-pool output cells + argmax-gradient scatter in NHWC indexing</li>
 *   <li>avg-pool window means + per-window gradient division</li>
 *   <li>adaptiveAvgPool2d 4→2 and 4→1 window math (floor/ceil unchanged)</li>
 *   <li>batch isolation for N=2</li>
 *   <li>maxPool2d vs deprecated maxPool2dNhwc alias bit-equality</li>
 * </ul>
 */
public class NhwcPoolingContractTest {

    /** [1,4,4,1] NHWC leaf with unique values 1..16 (flat order = row-major HWC). */
    private static IDiffTensor leaf16() {
        return AD.leafTensor(new float[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
    }

    // ==================== max-pool hand case ====================

    @Test
    void maxPoolHandCaseNhwCellsAndArgmaxScatter() {
        IDiffTensor x = leaf16();
        IDiffTensor y = x.maxPool2d(2, 2, 2, 0);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y.shape());

        // NHWC output cell ((n*outH+oh)*outW+ow)*C + c — maxima of the 2x2 windows
        float[] yv = y.toFloatArray();
        assertEquals(6f, yv[(0 * 2 + 0) * 1 + 0], 0f);   // window (0,0): max(1,2,5,6)
        assertEquals(8f, yv[(0 * 2 + 1) * 1 + 0], 0f);   // window (0,1): max(3,4,7,8)
        assertEquals(14f, yv[(1 * 2 + 0) * 1 + 0], 0f);  // window (1,0): max(9,10,13,14)
        assertEquals(16f, yv[(1 * 2 + 1) * 1 + 0], 0f);  // window (1,1): max(11,12,15,16)

        // 6D exportShape must be NHWC order {N,H,W,C,outH,outW}
        assertArrayEquals(new int[]{1, 4, 4, 1, 2, 2}, ((RereDiffTensor) y).exportShape);

        y.sum().backward();
        assertNotNull(x.grad());
        float[] g = x.grad().toFloatArray();
        int nonZero = 0;
        for (float v : g) if (v != 0f) nonZero++;
        assertEquals(4, nonZero, "max-pool backward must hit exactly the 4 argmax cells");
        // argmax cells in NHWC flat indexing: value 6→idx 5, 8→7, 14→13, 16→15
        assertEquals(1f, g[5], 0f);
        assertEquals(1f, g[7], 0f);
        assertEquals(1f, g[13], 0f);
        assertEquals(1f, g[15], 0f);
    }

    // ==================== avg-pool hand case ====================

    @Test
    void avgPoolHandCaseWindowMeansAndPerWindowDivide() {
        IDiffTensor x = leaf16();
        IDiffTensor y = x.avgPool2d(2, 2, 2, 0);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y.shape());

        float[] yv = y.toFloatArray();
        assertEquals(3.5f, yv[(0 * 2 + 0) * 1 + 0], 1e-6f);   // (1+2+5+6)/4
        assertEquals(5.5f, yv[(0 * 2 + 1) * 1 + 0], 1e-6f);   // (3+4+7+8)/4
        assertEquals(11.5f, yv[(1 * 2 + 0) * 1 + 0], 1e-6f);  // (9+10+13+14)/4
        assertEquals(13.5f, yv[(1 * 2 + 1) * 1 + 0], 1e-6f);  // (11+12+15+16)/4

        assertArrayEquals(new int[]{1, 4, 4, 1, 2, 2}, ((RereDiffTensor) y).exportShape);

        y.sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(16, g.length);
        // Non-overlapping 2x2 windows: each input cell receives grad/windowCount = 1/4
        for (int i = 0; i < g.length; i++) {
            assertEquals(0.25f, g[i], 1e-6f, "avg-pool grad at flat idx " + i);
        }
    }

    // ==================== adaptiveAvg 4→2 and 4→1 ====================

    @Test
    void adaptiveAvgPool4to2And4to1() {
        IDiffTensor x = leaf16();

        IDiffTensor y2 = x.adaptiveAvgPool2d(2, 2);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y2.shape());
        float[] v2 = y2.toFloatArray();
        assertEquals(3.5f, v2[(0 * 2 + 0) * 1 + 0], 1e-6f);
        assertEquals(5.5f, v2[(0 * 2 + 1) * 1 + 0], 1e-6f);
        assertEquals(11.5f, v2[(1 * 2 + 0) * 1 + 0], 1e-6f);
        assertEquals(13.5f, v2[(1 * 2 + 1) * 1 + 0], 1e-6f);

        IDiffTensor y1 = x.adaptiveAvgPool2d(1, 1);
        assertArrayEquals(new int[]{1, 1, 1, 1}, y1.shape());
        assertEquals(8.5f, y1.toFloatArray()[0], 1e-6f); // mean(1..16) = 136/16

        // backward through the 4→2 graph: non-overlapping 2x2 windows → 1/4 each
        y2.sum().backward();
        float[] g = x.grad().toFloatArray();
        for (int i = 0; i < g.length; i++) {
            assertEquals(0.25f, g[i], 1e-6f, "adaptive grad at flat idx " + i);
        }
    }

    // ==================== batched N=2 isolation ====================

    @Test
    void batchedMaxPoolN2Isolation() {
        // batch 1 = batch 0 + 100, shape [2,4,4,1] NHWC
        float[] data = new float[32];
        for (int i = 0; i < 16; i++) {
            data[i] = i + 1;
            data[16 + i] = i + 101;
        }
        IDiffTensor x = AD.leafTensor(data, 2, 4, 4, 1);
        IDiffTensor y = x.maxPool2d(2, 2, 2, 0);
        assertArrayEquals(new int[]{2, 2, 2, 1}, y.shape());

        float[] yv = y.toFloatArray();
        // batch 0 output occupies yv[0..3]
        assertEquals(6f, yv[0], 0f);
        assertEquals(8f, yv[1], 0f);
        assertEquals(14f, yv[2], 0f);
        assertEquals(16f, yv[3], 0f);
        // batch 1 output occupies yv[4..7], each exactly +100 — no cross-batch bleed
        assertEquals(106f, yv[4], 0f);
        assertEquals(108f, yv[5], 0f);
        assertEquals(114f, yv[6], 0f);
        assertEquals(116f, yv[7], 0f);

        y.sum().backward();
        float[] g = x.grad().toFloatArray();
        int nonZero = 0;
        for (float v : g) if (v != 0f) nonZero++;
        assertEquals(8, nonZero, "2 batches x 4 argmax cells");
        // batch 0 argmax cells only in [0,15]
        assertEquals(1f, g[5], 0f);
        assertEquals(1f, g[7], 0f);
        assertEquals(1f, g[13], 0f);
        assertEquals(1f, g[15], 0f);
        // batch 1 argmax cells only in [16,31] — batch offset = H*W*C = 16
        assertEquals(1f, g[16 + 5], 0f);
        assertEquals(1f, g[16 + 7], 0f);
        assertEquals(1f, g[16 + 13], 0f);
        assertEquals(1f, g[16 + 15], 0f);
    }

    // ==================== alias bit-equality ====================

    @Test
    @SuppressWarnings("deprecation")
    void maxPool2dAliasBitEquality() {
        // Two identical leaves so forward AND backward can be compared bit-for-bit
        // without double-accumulating grads on a single leaf.
        IDiffTensor x1 = leaf16();
        IDiffTensor x2 = leaf16();
        IDiffTensor plain = x1.maxPool2d(2, 2, 2, 0);
        IDiffTensor alias = x2.maxPool2dNhwc(2, 2, 2, 0);

        assertArrayEquals(plain.shape(), alias.shape());
        float[] pv = plain.toFloatArray();
        float[] av = alias.toFloatArray();
        assertEquals(pv.length, av.length);
        for (int i = 0; i < pv.length; i++) {
            assertEquals(Float.floatToIntBits(pv[i]), Float.floatToIntBits(av[i]),
                "forward bit mismatch at idx " + i);
        }

        plain.sum().backward();
        alias.sum().backward();
        float[] pg = x1.grad().toFloatArray();
        float[] ag = x2.grad().toFloatArray();
        assertEquals(pg.length, ag.length);
        for (int i = 0; i < pg.length; i++) {
            assertEquals(Float.floatToIntBits(pg[i]), Float.floatToIntBits(ag[i]),
                "backward bit mismatch at idx " + i);
        }
    }
}
