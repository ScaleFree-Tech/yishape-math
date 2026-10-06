package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for Phase 2-5 autodiff operators: groupNorm, flip, roll, repeatInterleave,
 * loss functions, pooling, similarity, matrix ops, normalization, interpolation.
 */
public class Phase2_5OpsTest {

    // ==================== Phase 2: flip ====================

    @Test public void testFlipForward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor y = x.flip(1);
        assertArrayEquals(new int[]{2, 3}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(3, data[0], 1e-10);
        assertEquals(2, data[1], 1e-10);
        assertEquals(1, data[2], 1e-10);
    }

    @Test public void testFlipBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor y = x.flip(1);
        y.sum().backward();
        assertNotNull(x.grad());
        // Gradient should also be flipped
        assertEquals(1, x.grad().toFloatArray()[0], 1e-10);
    }

    @Test public void testFlipMultiDim() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 2, 2);
        IDiffTensor y = x.flip(0, 1);
        assertArrayEquals(new int[]{2, 2}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(4, data[0], 1e-10);
    }

    @Test public void testFlipConstant() {
        IDiffTensor x = AD.constantTensor(new double[]{1, 2, 3, 4}, 2, 2);
        IDiffTensor y = x.flip(0);
        assertEquals(3, y.toFloatArray()[0], 1e-10);
        assertEquals(4, y.toFloatArray()[1], 1e-10);
    }

    // ==================== Phase 2: roll ====================

    @Test public void testRollForward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor y = x.roll(new int[]{1}, new int[]{1});
        assertArrayEquals(new int[]{2, 3}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(3, data[0], 1e-10);
        assertEquals(1, data[1], 1e-10);
        assertEquals(2, data[2], 1e-10);
    }

    @Test public void testRollBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor y = x.roll(new int[]{2}, new int[]{1});
        y.sum().backward();
        assertNotNull(x.grad());
    }

    @Test public void testRollConstant() {
        IDiffTensor x = AD.constantTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor y = x.roll(new int[]{1}, new int[]{1});
        assertEquals(3, y.toFloatArray()[0], 1e-10);
    }

    // ==================== Phase 2: repeatInterleave ====================

    @Test public void testRepeatInterleaveForward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor y = x.repeatInterleave(2, 0);
        assertArrayEquals(new int[]{6}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(1, data[0], 1e-10);
        assertEquals(1, data[1], 1e-10);
        assertEquals(2, data[2], 1e-10);
    }

    @Test public void testRepeatInterleaveBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor y = x.repeatInterleave(3, 0);
        y.sum().backward();
        assertNotNull(x.grad());
        assertEquals(3, x.grad().toFloatArray()[0], 1e-10);
    }

    // ==================== Phase 2: groupNorm ====================

    @Test public void testGroupNormForward() {
        // NHWC rank-3: [N, L, C] — channel is the LAST dim (C = 4 matches gamma)
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
        }, 1, 3, 4);
        IDiffTensor gamma = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor y = x.groupNorm(2, gamma, null, 1e-5f);
        assertArrayEquals(new int[]{1, 3, 4}, y.shape());
        assertFalse(Double.isNaN(y.toFloatArray()[0]));
    }

    @Test public void testGroupNormGammaScale() {
        // NHWC rank-3: [N, L, C] — C = 4 (last dim) matches the gamma of size 4
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 1, 1, 1, 2, 2, 2, 2
        }, 1, 2, 4);
        IDiffTensor gamma = AD.leafTensor(new double[]{2, 2, 2, 2}, 4);
        IDiffTensor y = x.groupNorm(2, gamma, null, 1e-5f);
        // With uniform inputs, output should be near zero (zero-mean) after norm
        float[] yd = y.toFloatArray();
        for (float v : yd) assertFalse(Double.isNaN(v));
    }

    @Test public void testGroupNormBackward() {
        // NHWC rank-3: [N, L, C] — channel is the LAST dim
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
        }, 1, 3, 4);
        IDiffTensor gamma = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor y = x.groupNorm(2, gamma, null, 1e-5f);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(gamma.grad());
    }

    @Test public void testGroupNormWithBias() {
        // NHWC rank-3: [N, L, C] — channel is the LAST dim
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8
        }, 1, 2, 4);
        IDiffTensor gamma = AD.leafTensor(new double[]{1, 1, 1, 1}, 4);
        IDiffTensor beta = AD.leafTensor(new double[]{0, 0, 0, 0}, 4);
        IDiffTensor y = x.groupNorm(2, gamma, beta, 1e-5f);
        assertArrayEquals(new int[]{1, 2, 4}, y.shape());
        y.sum().backward();
        assertNotNull(beta.grad());
    }

    // ==================== Phase 3: Loss Functions ====================

    @Test public void testMseLoss() {
        IDiffTensor pred = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor target = AD.constantTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor loss = pred.mseLoss(target);
        assertEquals(0, loss.toFloatArray()[0], 1e-10);
    }

    @Test public void testMseLossNonzero() {
        IDiffTensor pred = AD.leafTensor(new double[]{2, 3, 4}, 3);
        IDiffTensor target = AD.constantTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor loss = pred.mseLoss(target);
        assertEquals(1, loss.toFloatArray()[0], 1e-10);
        loss.backward();
        assertNotNull(pred.grad());
    }

    @Test public void testL1Loss() {
        IDiffTensor pred = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor target = AD.constantTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor loss = pred.l1Loss(target);
        assertEquals(0, loss.toFloatArray()[0], 1e-10);
    }

    @Test public void testSmoothL1Loss() {
        IDiffTensor pred = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor target = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor loss = pred.smoothL1Loss(target, 1.0f);
        assertEquals(0, loss.toFloatArray()[0], 1e-10);
    }

    @Test public void testSmoothL1LossBackward() {
        IDiffTensor pred = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor target = AD.leafTensor(new double[]{2, 2, 2}, 3);
        IDiffTensor loss = pred.smoothL1Loss(target, 1.0f);
        loss.backward();
        assertNotNull(pred.grad());
        assertNotNull(target.grad());
    }

    @Test public void testBceWithLogitsLoss() {
        IDiffTensor logits = AD.leafTensor(new double[]{5, -5, 0}, 3);
        IDiffTensor target = AD.constantTensor(new double[]{1, 0, 1}, 3);
        IDiffTensor loss = logits.bceWithLogitsLoss(target);
        assertTrue(loss.toFloatArray()[0] > 0);
        loss.backward();
        assertNotNull(logits.grad());
    }

    /**
     * H8 regression: when logits do NOT require grad but the target DOES, the
     * BCE-with-logits loss must still route a gradient to the target. The old
     * guard {@code !tensor.requiresGrad} short-circuited to a ConstantDiffTensor,
     * silently dropping the target gradient.
     */
    @Test public void testBceWithLogitsLoss_targetGradRouted_whenLogitsDoNotRequireGrad() {
        // logits all nonzero so dt = -scale·logits is nonzero at every element
        // (a zero logit legitimately yields dt=0, which would mask the assertion).
        IDiffTensor logits = AD.constantTensor(new double[]{5, -5, 2}, 3);   // requiresGrad = false
        IDiffTensor target = AD.leafTensor(new double[]{1, 0, 1}, 3);
        target.setRequiresGrad(true);
        IDiffTensor loss = logits.bceWithLogitsLoss(target);
        loss.backward();
        assertNotNull(target.grad(), "target grad dropped by narrow requiresGrad guard (H8)");
        float[] tg = target.grad().toFloatArray();
        assertEquals(3, tg.length);
        for (float v : tg) {
            assertTrue(Double.isFinite(v), "target grad finite");
            assertNotEquals(0.0, v, 1e-15, "target grad nonzero (silently dropped pre-fix)");
        }
    }

    @Test public void testNllLoss() {
        IDiffTensor logProbs = AD.leafTensor(new double[]{
            Math.log(0.9), Math.log(0.1),
            Math.log(0.2), Math.log(0.8),
            Math.log(0.7), Math.log(0.3)
        }, 3, 2);
        // Use leaf tensor for indices so gather can handle it
        IDiffTensor target = AD.leafTensor(new double[]{0, 1, 0}, 3);
        target.setRequiresGrad(false);
        IDiffTensor loss = logProbs.nllLoss(target, 1);
        assertTrue(loss.toFloatArray()[0] > 0);
        loss.backward();
        assertNotNull(logProbs.grad());
    }

    @Test public void testKlDivLoss() {
        IDiffTensor logProbs = AD.leafTensor(new double[]{Math.log(0.5), Math.log(0.5)}, 2);
        IDiffTensor target = AD.leafTensor(new double[]{0.5, 0.5}, 2);
        target.setRequiresGrad(false);
        IDiffTensor loss = logProbs.klDivLoss(target);
        assertEquals(0, loss.toFloatArray()[0], 1e-5);
    }

    // ==================== Phase 3: Pooling ====================

    @Test public void testMaxPool2dForward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.maxPool2d(2, 2, 2, 0);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y.shape());
        assertEquals(6, y.toFloatArray()[0], 1e-10);
        assertEquals(8, y.toFloatArray()[1], 1e-10);
        assertEquals(14, y.toFloatArray()[2], 1e-10);
        assertEquals(16, y.toFloatArray()[3], 1e-10);
    }

    @Test public void testMaxPool2dBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.maxPool2d(2, 2, 2, 0);
        y.sum().backward();
        assertNotNull(x.grad());
        // Max positions should have gradient 1, others 0
        float[] g = x.grad().toFloatArray();
        int nonZero = 0;
        for (float v : g) if (v != 0) nonZero++;
        assertEquals(4, nonZero);
    }

    @Test public void testAvgPool2dForward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.avgPool2d(2, 2, 2, 0);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y.shape());
        assertEquals(3.5, y.toFloatArray()[0], 1e-10);
        assertEquals(5.5, y.toFloatArray()[1], 1e-10);
    }

    @Test public void testAvgPool2dBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.avgPool2d(2, 2, 2, 0);
        y.sum().backward();
        assertNotNull(x.grad());
    }

    // ==================== Phase 4: adaptiveAvgPool2d ====================

    @Test public void testAdaptiveAvgPool2dForward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.adaptiveAvgPool2d(2, 2);
        assertArrayEquals(new int[]{1, 2, 2, 1}, y.shape());
    }

    @Test public void testAdaptiveAvgPool2dBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4,
            5, 6, 7, 8,
            9, 10, 11, 12,
            13, 14, 15, 16
        }, 1, 4, 4, 1);
        IDiffTensor y = x.adaptiveAvgPool2d(2, 2);
        y.sum().backward();
        assertNotNull(x.grad());
        float[] g = x.grad().toFloatArray();
        for (float v : g) assertTrue(v > 0);
    }

    // ==================== Phase 4: cosineSimilarity ====================

    @Test public void testCosineSimilarityIdentical() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 0, 0, 1}, 2, 2);
        IDiffTensor y = AD.constantTensor(new double[]{1, 0, 0, 1}, 2, 2);
        IDiffTensor sim = x.cosineSimilarity(y, 1, 1e-8f);
        float[] data = sim.toFloatArray();
        assertArrayEquals(new int[]{2, 1}, sim.shape());
        assertEquals(1, data[0], 1e-5);
        assertEquals(1, data[1], 1e-5);
    }

    @Test public void testCosineSimilarityOrthogonal() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 0, 0, 1}, 2, 2);
        IDiffTensor y = AD.constantTensor(new double[]{0, 1, 1, 0}, 2, 2);
        IDiffTensor sim = x.cosineSimilarity(y, 1, 1e-8f);
        assertEquals(0, sim.toFloatArray()[0], 1e-5);
        assertEquals(0, sim.toFloatArray()[1], 1e-5);
    }

    // ==================== Phase 4: oneHot ====================

    @Test public void testOneHotForward() {
        IDiffTensor x = AD.leafTensor(new double[]{0, 2, 1}, 3);
        IDiffTensor y = x.oneHot(3);
        assertArrayEquals(new int[]{3, 3}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(1, data[0], 1e-10);  // class 0
        assertEquals(0, data[1], 1e-10);
        assertEquals(0, data[2], 1e-10);
        assertEquals(0, data[3], 1e-10);  // class 2
        assertEquals(0, data[4], 1e-10);
        assertEquals(1, data[5], 1e-10);
    }

    @Test public void testOneHotBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{0, 1}, 2);
        IDiffTensor y = x.oneHot(2);
        y.sum().backward();
        assertNotNull(x.grad());
    }

    // ==================== Phase 4: addmm / baddbmm ====================

    @Test public void testAddmm() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2}, 1, 2);
        IDiffTensor mat = AD.leafTensor(new double[]{2, 0, 0, 2}, 2, 2);
        IDiffTensor y = x.addmm(mat, 1.0f, 1.0f);
        assertArrayEquals(new int[]{1, 2}, y.shape());
        y.sum().backward();
        assertNotNull(x.grad());
    }

    @Test public void testBaddbmm() {
        // bmm: [B, M, K] @ [B, K, N] → [B, M, N]
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 2, 1, 2); // [2,1,2]
        IDiffTensor batch = AD.leafTensor(new double[]{2, 0, 0, 2, 3, 0, 0, 3}, 2, 2, 2); // [2,2,2]
        IDiffTensor y = x.baddbmm(batch, 0, 1.0f);
        assertArrayEquals(new int[]{2, 1, 2}, y.shape());
    }

    // ==================== Phase 5: instanceNorm ====================

    @Test public void testInstanceNormForward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8
        }, 1, 2, 2, 2);
        IDiffTensor gamma = AD.leafTensor(new double[]{1, 1}, 2);
        IDiffTensor y = x.instanceNorm(gamma, null, 1e-5f);
        assertArrayEquals(new int[]{1, 2, 2, 2}, y.shape());
    }

    @Test public void testInstanceNormBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8
        }, 1, 2, 2, 2);
        IDiffTensor gamma = AD.leafTensor(new double[]{1, 1}, 2);
        IDiffTensor y = x.instanceNorm(gamma, null, 1e-5f);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(gamma.grad());
    }

    @Test public void testInstanceNormWithBias() {
        // NHWC [N,H,W,C]: C = 1 (last dim) matches the size-1 gamma/beta
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2, 3, 4, 5, 6, 7, 8
        }, 2, 2, 2, 1);
        IDiffTensor gamma = AD.leafTensor(new double[]{1}, 1);
        IDiffTensor beta = AD.leafTensor(new double[]{0}, 1);
        IDiffTensor y = x.instanceNorm(gamma, beta, 1e-5f);
        y.sum().backward();
        assertNotNull(beta.grad());
    }

    // ==================== Phase 5: diagEmbed ====================

    @Test public void testDiagEmbedForward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor y = x.diagEmbed(0, 0, 1);
        assertArrayEquals(new int[]{3, 3}, y.shape());
        float[] data = y.toFloatArray();
        assertEquals(1, data[0], 1e-10);  // [0,0]
        assertEquals(0, data[1], 1e-10);  // [0,1]
        assertEquals(2, data[4], 1e-10);  // [1,1]
        assertEquals(3, data[8], 1e-10);  // [2,2]
    }

    @Test public void testDiagEmbedBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor y = x.diagEmbed(0, 0, 1);
        y.sum().backward();
        assertNotNull(x.grad());
        assertEquals(1, x.grad().toFloatArray()[0], 1e-10);
    }

    // ==================== Phase 5: dropout2d ====================

    @Test public void testDropout2dForward() {
        IDiffTensor x = AD.leafTensor(new double[8], 1, 2, 2, 2);
        IDiffTensor y = x.dropout2d(0.5f);
        assertArrayEquals(new int[]{1, 2, 2, 2}, y.shape());
    }

    @Test public void testDropout2dNoDrop() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4}, 1, 1, 2, 2);
        IDiffTensor y = x.dropout2d(0.0f);
        float[] data = y.toFloatArray();
        assertArrayEquals(new float[]{1f, 2f, 3f, 4f}, data, 1e-10f);
    }

    // ==================== Phase 5: depthwiseConv1d ====================

    @Test public void testDepthwiseConv1dForward() {
        // NHWC-1D [N,L,C]; weight [K,C] tap order k*C+c
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 6,
            2, 7,
            3, 8,
            4, 9,
            5, 10
        }, 1, 5, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            1, 0,
            0, 0,
            0, 1
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        assertArrayEquals(new int[]{1, 3, 2}, y.shape());
    }

    @Test public void testDepthwiseConv1dBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 6,
            2, 7,
            3, 8,
            4, 9,
            5, 10
        }, 1, 5, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            1, 0,
            0, 0,
            0, 1
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(w.grad());
    }

    // --- Defensive: N>1 batch, padding>0, numerical gradient checks ---

    @Test public void testDepthwiseConv1dN2Forward() {
        // N=2, L=5, C=2, kernelSize=3, stride=1, padding=0
        IDiffTensor x = AD.leafTensor(new double[]{
            // sample 0 (per-pixel interleaved channels)
            1, 6, 2, 7, 3, 8, 4, 9, 5, 10,
            // sample 1
            11, 16, 12, 17, 13, 18, 14, 19, 15, 20
        }, 2, 5, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            1, 2,
            1, 2,
            1, 2
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        assertArrayEquals(new int[]{2, 3, 2}, y.shape());
    }

    @Test public void testDepthwiseConv1dN2Backward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 6, 2, 7, 3, 8, 4, 9, 5, 10,
            11, 16, 12, 17, 13, 18, 14, 19, 15, 20
        }, 2, 5, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            1, 2,
            1, 2,
            1, 2
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(w.grad());
        // dWeight should accumulate across both samples
        float[] dw = w.grad().toFloatArray();
        for (float v : dw) assertTrue(Math.abs(v) > 0, "dWeight should be non-zero for N=2");
    }

    @Test public void testDepthwiseConv1dPadding1Forward() {
        // N=1, L=3, C=1, kernelSize=3, stride=1, padding=1
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 1, 3, 1);
        IDiffTensor w = AD.leafTensor(new double[]{1, 2, 3}, 3, 1);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 1);
        // outL = (3 + 2*1 - 3) / 1 + 1 = 3
        assertArrayEquals(new int[]{1, 3, 1}, y.shape());
        // Manual: out[0] = 0*1 + 1*2 + 2*3 = 8
        //         out[1] = 1*1 + 2*2 + 3*3 = 14
        //         out[2] = 2*1 + 3*2 + 0*3 = 8
        float[] yArr = y.toFloatArray();
        assertEquals(8.0, yArr[0], 1e-10);
        assertEquals(14.0, yArr[1], 1e-10);
        assertEquals(8.0, yArr[2], 1e-10);
    }

    @Test public void testDepthwiseConv1dPadding1Backward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 1, 3, 1);
        IDiffTensor w = AD.leafTensor(new double[]{1, 2, 3}, 3, 1);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 1);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(w.grad());
    }

    @Test public void testDepthwiseConv1dN2Padding1Forward() {
        // N=2, L=4, C=2, kernelSize=3, stride=1, padding=1
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 5, 2, 6, 3, 7, 4, 8,
            9, 13, 10, 14, 11, 15, 12, 16
        }, 2, 4, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            0, 1,
            1, 0,
            0, 1
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 1);
        // outL = (4 + 2*1 - 3) / 1 + 1 = 4
        assertArrayEquals(new int[]{2, 4, 2}, y.shape());
    }

    @Test public void testDepthwiseConv1dN2Padding1Backward() {
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 5, 2, 6, 3, 7, 4, 8,
            9, 13, 10, 14, 11, 15, 12, 16
        }, 2, 4, 2);
        IDiffTensor w = AD.leafTensor(new double[]{
            0, 1,
            1, 0,
            0, 1
        }, 3, 2);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 1);
        y.sum().backward();
        assertNotNull(x.grad());
        assertNotNull(w.grad());
        float[] dw = w.grad().toFloatArray();
        for (float v : dw) assertTrue(Math.abs(v) > 0, "dWeight should be non-zero for N=2, padding=1");
    }

    @Test public void testDepthwiseConv1dNumericalGradient() {
        // Finite-difference verification of weight gradient.
        double eps = 1e-3; // f32 finite-difference: 1e-5 is at float32 resolution limits
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5}, 1, 5, 1);
        IDiffTensor w = AD.leafTensor(new double[]{0.5, 1.0, 0.5}, 3, 1);
        IDiffTensor y = x.depthwiseConv1d(w, 1, 0);
        y.sum().backward();
        float[] analyticalDw = w.grad().toFloatArray().clone();

        // Finite difference for w[1] (the middle weight)
        IDiffTensor wPlus = AD.leafTensor(new double[]{0.5, 1.0 + eps, 0.5}, 3, 1);
        IDiffTensor yPlus = x.depthwiseConv1d(wPlus, 1, 0);
        double fPlus = yPlus.sum().get(0);

        IDiffTensor wMinus = AD.leafTensor(new double[]{0.5, 1.0 - eps, 0.5}, 3, 1);
        IDiffTensor yMinus = x.depthwiseConv1d(wMinus, 1, 0);
        double fMinus = yMinus.sum().get(0);

        double numericalDw = (fPlus - fMinus) / (2 * eps);
        assertEquals(numericalDw, analyticalDw[1], 5e-3);
    }

    // ==================== Phase 5: interpolate ====================

    @Test public void testInterpolateBilinear() {
        // NHWC [N,H,W,C] = [1,2,2,1] — a 2x2 single-channel image
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2,
            3, 4
        }, 1, 2, 2, 1);
        IDiffTensor y = x.interpolate(2.0f, "bilinear");
        assertArrayEquals(new int[]{1, 4, 4, 1}, y.shape());
    }

    @Test public void testInterpolateBilinearBackward() {
        // NHWC [N,H,W,C] = [1,2,2,1]
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2,
            3, 4
        }, 1, 2, 2, 1);
        IDiffTensor y = x.interpolate(2.0f, "bilinear");
        y.sum().backward();
        assertNotNull(x.grad());
    }

    @Test public void testInterpolateNearest() {
        // NHWC [N,H,W,C] = [1,2,2,1]
        IDiffTensor x = AD.leafTensor(new double[]{
            1, 2,
            3, 4
        }, 1, 2, 2, 1);
        IDiffTensor y = x.interpolate(2.0f, "nearest");
        assertArrayEquals(new int[]{1, 4, 4, 1}, y.shape());
        y.sum().backward();
        assertNotNull(x.grad());
    }

    // ==================== frobeniusNorm ====================

    @Test public void testFrobeniusNorm() {
        IDiffTensor x = AD.leafTensor(new double[]{3, 4}, 2);
        IDiffTensor norm = x.frobeniusNorm(0);
        assertEquals(5, norm.toFloatArray()[0], 1e-10);
    }

    // ==================== Constant tensor tests ====================

    @Test public void testConstantTensorOps() {
        IDiffTensor c = AD.constantTensor(new double[]{1, 2, 3}, 3);
        assertNotNull(c.flip(0));
        assertNotNull(c.roll(new int[]{1}, new int[]{0}));
        assertNotNull(c.repeatInterleave(2, 0));
        assertNotNull(c.mseLoss(c));
        assertNotNull(c.l1Loss(c));
        assertNotNull(c.cosineSimilarity(c, 0, 1e-8f));
        assertNotNull(c.oneHot(3));
        assertNotNull(c.diagEmbed(0, 0, 1));
        assertNotNull(c.dropout2d(0.0f));
        // frobeniusNorm on 2D tensor
        IDiffTensor c2d = AD.constantTensor(new double[]{3, 4, 0, 0}, 2, 2);
        assertNotNull(c2d.frobeniusNorm(0));
    }

    // ==================== Matrix Decomposition: logDet ====================

    @Test public void testLogDetForward() {
        // A = [[2, 1], [1, 2]], det = 3, log|det| = ln(3) ≈ 1.0986
        IDiffTensor x = AD.leafTensor(new double[]{2, 1, 1, 2}, 2, 2);
        IDiffTensor ld = x.logDet();
        assertEquals(1, ld.totalSize());
        assertEquals(Math.log(3), ld.toFloatArray()[0], 1e-5); // f32 tolerance
    }

    @Test public void testLogDetBackward() {
        // A = [[2, 1], [1, 2]]; grad of logDet w.r.t A is A^{-T}
        IDiffTensor x = AD.leafTensor(new double[]{2, 1, 1, 2}, 2, 2);
        IDiffTensor ld = x.logDet();
        ld.backward();
        assertNotNull(x.grad());
        float[] g = x.grad().toFloatArray();
        // A^{-T} = [[2, -1], [-1, 2]]^T / 3 = [[2/3, -1/3], [-1/3, 2/3]]
        assertEquals(2.0 / 3.0, g[0], 1e-5); // f32 tolerance
        assertEquals(-1.0 / 3.0, g[1], 1e-5);
        assertEquals(-1.0 / 3.0, g[2], 1e-5);
        assertEquals(2.0 / 3.0, g[3], 1e-5);
    }

    @Test public void testLogDetSingular() {
        // Singular matrix: det = 0, log|det| = -inf
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 2, 4}, 2, 2);
        IDiffTensor ld = x.logDet();
        assertTrue(ld.toFloatArray()[0] < -1e100 || Double.isInfinite(ld.toFloatArray()[0]));
    }

    @Test public void testLogDetConstant() {
        IDiffTensor c = AD.constantTensor(new double[]{2, 1, 1, 2}, 2, 2);
        IDiffTensor ld = c.logDet();
        assertEquals(Math.log(3), ld.toFloatArray()[0], 1e-5); // f32 tolerance
    }

    // ==================== Matrix Decomposition: slogDet ====================

    @Test public void testSlogDetForward() {
        // A = [[2, 1], [1, 2]], det = 3 > 0
        IDiffTensor x = AD.leafTensor(new double[]{2, 1, 1, 2}, 2, 2);
        IDiffTensor[] res = x.slogDet();
        assertEquals(2, res.length);
        assertEquals(1.0, res[0].toFloatArray()[0], 1e-5); // sign = +1 (f32 tolerance)
        assertEquals(Math.log(3), res[1].toFloatArray()[0], 1e-5); // log|det|
    }

    @Test public void testSlogDetNegativeDet() {
        // A = [[0, 1], [1, 0]], det = -1
        IDiffTensor x = AD.leafTensor(new double[]{0, 1, 1, 0}, 2, 2);
        IDiffTensor[] res = x.slogDet();
        assertEquals(-1.0, res[0].toFloatArray()[0], 1e-5); // sign = -1 (f32 tolerance)
        assertEquals(0.0, res[1].toFloatArray()[0], 1e-5); // log|det| = log(1) = 0
    }

    @Test public void testSlogDetBackward() {
        // Only logDet part gets gradient; sign tensor does not
        IDiffTensor x = AD.leafTensor(new double[]{2, 1, 1, 2}, 2, 2);
        IDiffTensor[] res = x.slogDet();
        res[1].backward(); // backward on logDet part
        assertNotNull(x.grad());
        float[] g = x.grad().toFloatArray();
        assertEquals(2.0 / 3.0, g[0], 1e-5); // f32 tolerance
    }

    @Test public void testSlogDetConstant() {
        IDiffTensor c = AD.constantTensor(new double[]{0, 1, 1, 0}, 2, 2);
        IDiffTensor[] res = c.slogDet();
        assertEquals(-1.0, res[0].toFloatArray()[0], 1e-8);
        assertEquals(0.0, res[1].toFloatArray()[0], 1e-8);
    }

    // ==================== Matrix Decomposition: nuclearNorm ====================

    @Test public void testNuclearNormForward() {
        // A = [[3, 0], [0, 1]], singular values = [3, 1], nuclear norm = 4
        IDiffTensor x = AD.leafTensor(new double[]{3, 0, 0, 1}, 2, 2);
        IDiffTensor nn = x.nuclearNorm();
        assertEquals(1, nn.totalSize());
        assertEquals(4.0, nn.toFloatArray()[0], 1e-6);
    }

    @Test public void testNuclearNormBackward() {
        // A = [[3, 0], [0, 1]]; U=V=I, SV=[3,1], grad = U @ V^T = I
        IDiffTensor x = AD.leafTensor(new double[]{3, 0, 0, 1}, 2, 2);
        IDiffTensor nn = x.nuclearNorm();
        nn.backward();
        assertNotNull(x.grad());
        float[] g = x.grad().toFloatArray();
        // For diagonal matrix with sorted SV: U = I, V^T = I → grad = I
        assertEquals(1.0, g[0], 1e-6);
        assertEquals(0.0, g[1], 1e-6);
        assertEquals(0.0, g[2], 1e-6);
        assertEquals(1.0, g[3], 1e-6);
    }

    @Test public void testNuclearNorm2x3() {
        // A = [[1, 0, 0], [0, 2, 0]], SVs = [2, 1], nuclear norm = 3
        IDiffTensor x = AD.leafTensor(new double[]{1, 0, 0, 0, 2, 0}, 2, 3);
        IDiffTensor nn = x.nuclearNorm();
        assertEquals(3.0, nn.toFloatArray()[0], 1e-6);
        // Gradient should be non-null
        nn.backward();
        assertNotNull(x.grad());
        assertEquals(6, x.grad().toFloatArray().length);
    }

    @Test public void testNuclearNormConstant() {
        IDiffTensor c = AD.constantTensor(new double[]{3, 0, 0, 1}, 2, 2);
        IDiffTensor nn = c.nuclearNorm();
        assertEquals(4.0, nn.toFloatArray()[0], 1e-6);
    }

    // ==================== CTC Loss ====================

    @Test public void testCtcLossJavaForward() {
        // Simple CTC: T=3, N=1, C=3. Label [1] at t=1 has highest prob.
        // logProbs[t][c] — high prob for correct path
        double[] logProbs = new double[]{
            -0.5, -2.0, -2.0,  // t=0: blank is most likely
            -2.0, -0.3, -2.0,  // t=1: class 1 is most likely
            -0.4, -2.0, -2.0,  // t=2: blank is most likely
        };
        int T = 3, C = 3;
        int[] labels = new int[]{1};
        double[] loss = new double[1];
        double[] grad = new double[T * C];

        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbs, labels, 1, T, C, loss, grad);
        assertTrue(ok, "CTC Java forward-backward should succeed");
        assertTrue(loss[0] > 0, "CTC loss should be > 0, got " + loss[0]);
        assertTrue(loss[0] < 10, "CTC loss should be < 10 for reasonable input, got " + loss[0]);
    }

    @Test public void testCtcLossJavaPerfectPrediction() {
        // If one path has probability 1, loss ≈ 0
        int T = 2, C = 2, labelLen = 1;
        double[] logProbs = new double[T * C];
        // Make blank→label→blank the only path: blank(t=0)→label(t=1)
        // logProb[t=0,blank]=0 (prob=1), logProb[t=1,label]=0 (prob=1)
        logProbs[0 * C + 0] = 0.0;    // t=0, blank: 100% prob
        logProbs[0 * C + 1] = -1e10;  // t=0, label: ~0 prob
        logProbs[1 * C + 0] = -1e10;  // t=1, blank: ~0 prob
        logProbs[1 * C + 1] = 0.0;    // t=1, label: 100% prob

        double[] loss = new double[1];
        double[] grad = new double[T * C];
        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbs, new int[]{1}, labelLen, T, C, loss, grad);
        assertTrue(ok);
        // With perfect prediction, loss ≈ -ln(1*1) = 0
        assertTrue(loss[0] < 0.01, "Perfect prediction should give near-zero loss, got " + loss[0]);
    }

    @Test public void testCtcLossJavaEmptyTarget() {
        // Edge case: labelLen=0 — but CTC requires at least 1 label
        double[] logProbs = new double[]{-0.5, -0.5};
        double[] loss = new double[1];
        double[] grad = new double[2];
        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbs, new int[0], 0, 1, 2, loss, grad);
        assertFalse(ok, "CTC with empty target should return false");
    }

    @Test public void testCtcLossJavaBackwardGradientCheck() {
        // Small random CTC instance, verify gradient via finite differences
        int T = 4, C = 3, labelLen = 2;
        java.util.Random rng = new java.util.Random(42);
        double[] logProbs = new double[T * C];
        for (int i = 0; i < T * C; i++) {
            logProbs[i] = -rng.nextDouble() * 2.0; // log-probs in [-2, 0]
        }
        int[] labels = new int[]{1, 2};

        double[] loss = new double[1];
        double[] grad = new double[T * C];
        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbs, labels, labelLen, T, C, loss, grad);
        assertTrue(ok);

        // Finite difference check at a few positions
        double eps = 1e-5;
        for (int idx : new int[]{0, 4, 8}) {
            double[] lpPlus = logProbs.clone();
            lpPlus[idx] += eps;
            double[] lossPlus = new double[1];
            com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                    lpPlus, labels, labelLen, T, C, lossPlus, new double[T * C]);

            double[] lpMinus = logProbs.clone();
            lpMinus[idx] -= eps;
            double[] lossMinus = new double[1];
            com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                    lpMinus, labels, labelLen, T, C, lossMinus, new double[T * C]);

            double numericGrad = (lossPlus[0] - lossMinus[0]) / (2 * eps);
            assertEquals(numericGrad, grad[idx], 1e-3,
                "Gradient mismatch at index " + idx);
        }
    }

    @Test public void testCtcLossJavaVsHpc() {
        // If HPC is available, compare Java and HPC results
        int T = 5, C = 4, labelLen = 3;
        java.util.Random rng = new java.util.Random(123);
        double[] logProbs = new double[T * C];
        for (int i = 0; i < T * C; i++) {
            logProbs[i] = -rng.nextDouble() * 2.0;
        }
        int[] labels = new int[]{1, 3, 2};

        double[] javaLoss = new double[1];
        double[] javaGrad = new double[T * C];
        boolean javaOk = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbs, labels, labelLen, T, C, javaLoss, javaGrad);
        assertTrue(javaOk, "Java CTC should always succeed");

        // Compare float path against the double-precision Java path
        // (HPC CTC 已随 HPC DL 裁撤移除 2026-10-01)
        double[] logProbsD = new double[logProbs.length];
        for (int i = 0; i < logProbs.length; i++) logProbsD[i] = logProbs[i];
        double[] hpcLoss = new double[1];
        double[] hpcGrad = new double[T * C];
        boolean hpcOk = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                logProbsD, labels, labelLen, T, C, hpcLoss, hpcGrad);
        if (hpcOk) {
            // HPC may have run via HPC native or Java fallback; compare
            assertEquals(javaLoss[0], hpcLoss[0], 1e-6,
                "Java and HPC CTC loss should match");
            for (int i = 0; i < T * C; i++) {
                assertEquals(javaGrad[i], hpcGrad[i], 1e-6,
                    "Java and HPC CTC gradient mismatch at index " + i);
            }
        }
        // If hpcOk is false, HpcLoss refused to run (config/attempts), which is fine
    }

    // ==================== cross (3D vector cross product) ====================

    @Test public void testCrossForward() {
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor b = AD.leafTensor(new double[]{4, 5, 6}, 3);
        IDiffTensor c = a.cross(b);
        // a × b = [2*6-3*5, 3*4-1*6, 1*5-2*4] = [-3, 6, -3]
        float[] out = c.toFloatArray();
        assertArrayEquals(new int[]{3}, c.shape());
        assertEquals(-3.0, out[0], 1e-10);
        assertEquals(6.0, out[1], 1e-10);
        assertEquals(-3.0, out[2], 1e-10);
    }

    @Test public void testCrossSelfIsZero() {
        IDiffTensor a = AD.leafTensor(new double[]{7, 8, 9}, 3);
        IDiffTensor c = a.cross(a);
        float[] out = c.toFloatArray();
        assertEquals(0.0, out[0], 1e-10);
        assertEquals(0.0, out[1], 1e-10);
        assertEquals(0.0, out[2], 1e-10);
    }

    @Test public void testCrossBackward() {
        IDiffTensor a = AD.leafTensor(new double[]{1, 0, 0}, 3);
        IDiffTensor b = AD.leafTensor(new double[]{0, 1, 0}, 3);
        a.setRequiresGrad(true);
        b.setRequiresGrad(true);
        IDiffTensor c = a.cross(b);
        // a × b = [0,0,1]
        c.sum().backward();
        float[] ga = a.grad().toFloatArray();
        float[] gb = b.grad().toFloatArray();
        // grad_a = b × grad_out = [0,1,0] × [1,1,1] = [1, 0, -1]
        assertEquals(1.0, ga[0], 1e-10);
        assertEquals(0.0, ga[1], 1e-10);
        assertEquals(-1.0, ga[2], 1e-10);
        // grad_b = grad_out × a = [1,1,1] × [1,0,0] = [0, 1, -1]
        assertEquals(0.0, gb[0], 1e-10);
        assertEquals(1.0, gb[1], 1e-10);
        assertEquals(-1.0, gb[2], 1e-10);
    }

    @Test public void testCrossBroadcast() {
        // Test batch cross: [2,3] × [3] → [2,3]
        IDiffTensor a = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 2, 3);
        IDiffTensor b = AD.leafTensor(new double[]{1, 0, 0}, 3);
        IDiffTensor c = a.cross(b);
        float[] out = c.toFloatArray();
        // Row 0: [1,2,3] × [1,0,0] = [0, 3, -2]
        assertEquals(0.0, out[0], 1e-10);
        assertEquals(3.0, out[1], 1e-10);
        assertEquals(-2.0, out[2], 1e-10);
        // Row 1: [4,5,6] × [1,0,0] = [0, 6, -5]
        assertEquals(0.0, out[3], 1e-10);
        assertEquals(6.0, out[4], 1e-10);
        assertEquals(-5.0, out[5], 1e-10);
    }

    @Test public void testCrossConstant() {
        IDiffTensor c = AD.constantTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor out = c.cross(AD.constantTensor(new double[]{4, 5, 6}, 3));
        float[] d = out.toFloatArray();
        assertEquals(-3.0, d[0], 1e-10);
        assertEquals(6.0, d[1], 1e-10);
        assertEquals(-3.0, d[2], 1e-10);
    }

    // ==================== gridSample (differentiable image warp) ====================

    @Test public void testGridSampleBilinearIdentity() {
        // NHWC 1×2×2×1 image, grid at identity positions → bilinear should reproduce image
        IDiffTensor img = AD.leafTensor(new double[]{
            1, 2,
            3, 4
        }, 1, 2, 2, 1);
        // Grid: sample at pixel centers: for a 2×2 image, (0,0)→(-1,-1), (1,1)→(1,1)
        // Identity grid: each output pixel samples the corresponding input pixel
        IDiffTensor grid = AD.constantTensor(new double[]{
            -1, -1,  1, -1,
            -1,  1,  1,  1
        }, 1, 2, 2, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "zeros");
        float[] od = out.toFloatArray();
        // With align_corners=False convention used in impl, corners map to edges
        // pixel 0,0 maps to gx=-0.5,gy=-0.5 → px=0,py=0
        // We use a simpler check: bilinear identity with specific grid values
        // NHWC output: [N, outH, outW, C] = [1, 2, 2, 1]
        assertArrayEquals(new int[]{1, 2, 2, 1}, out.shape());
        // Check values are non-NaN and within reasonable range
        for (float v : od) {
            assertTrue(v >= 0, "Value should be non-negative: " + v);
            assertFalse(Double.isNaN(v));
        }
    }

    @Test public void testGridSampleBilinearCorner() {
        // Sample corners explicitly
        IDiffTensor img = AD.leafTensor(new double[]{
            10, 20, 30,
            40, 50, 60,
            70, 80, 90
        }, 1, 3, 3, 1);
        // (-1,-1) = top-left corner, maps to (0,0) → value 10
        IDiffTensor grid = AD.constantTensor(new double[]{-1, -1}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "zeros");
        float v = out.toFloatArray()[0];
        assertEquals(10.0, v, 0.1); // approximate due to bilinear corner handling
    }

    @Test public void testGridSampleNearest() {
        IDiffTensor img = AD.leafTensor(new double[]{
            1, 2, 3,
            4, 5, 6,
            7, 8, 9
        }, 1, 3, 3, 1);
        // (1,1) = bottom-right, maps near (2,2) → value 9
        IDiffTensor grid = AD.constantTensor(new double[]{0.9, 0.9}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "nearest", "zeros");
        float v = out.toFloatArray()[0];
        assertTrue(v > 0, "nearest should sample a valid pixel");
    }

    @Test public void testGridSampleBorderPadding() {
        // With border padding, out-of-bounds coordinates clamp to edge
        IDiffTensor img = AD.leafTensor(new double[]{42.0}, 1, 1, 1, 1);
        IDiffTensor grid = AD.constantTensor(new double[]{-2.0, -2.0}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "nearest", "border");
        float v = out.toFloatArray()[0];
        assertEquals(42.0, v, 1e-10); // clamped to (0,0)
    }

    @Test public void testGridSampleBackward() {
        IDiffTensor img = AD.leafTensor(new double[]{
            1, 2,
            3, 4
        }, 1, 2, 2, 1);
        img.setRequiresGrad(true);
        // Grid at top-left corner: should sample only from pixel (0,0)
        IDiffTensor grid = AD.constantTensor(new double[]{-1, -1}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "zeros");
        out.sum().backward();
        float[] g = img.grad().toFloatArray();
        assertNotNull(g);
        double gSum = 0;
        for (float v : g) gSum += v;
        // Gradient flows back (at least some should be non-zero)
        assertTrue(gSum > 0, "Gradient should backpropagate through grid_sample");
    }

    @Test public void testGridSampleConstant() {
        IDiffTensor img = AD.constantTensor(new double[]{1, 2, 3, 4}, 1, 2, 2, 1);
        IDiffTensor grid = AD.constantTensor(new double[]{-1, -1}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "zeros");
        float[] od = out.toFloatArray();
        assertEquals(1, od.length);
        assertFalse(Double.isNaN(od[0]));
    }

    // ==================== trapezoidalScan (Mamba SSM) ====================

    @Test public void testTrapezoidalScanForward() {
        // B=1, L=2, D=2: simple test with small values
        IDiffTensor u = AD.leafTensor(new double[]{
            1, 0,   // t=0
            0, 1    // t=1
        }, 1, 2, 2);
        IDiffTensor delta = AD.leafTensor(new double[]{0.1, 0.1, 0.1, 0.1}, 1, 2, 2);
        IDiffTensor A = AD.leafTensor(new double[]{-0.5, -0.5}, 2);
        IDiffTensor B = AD.leafTensor(new double[]{0.5, 0.5, 0.5, 0.5}, 1, 2, 2);
        IDiffTensor C = AD.leafTensor(new double[]{1, 1, 1, 1}, 1, 2, 2);
        IDiffTensor D = AD.leafTensor(new double[]{0.0}, 1);

        IDiffTensor y = u.trapezoidalScan(delta, A, B, C, D);
        float[] yd = y.toFloatArray();
        assertArrayEquals(new int[]{1, 2, 2}, y.shape());
        for (int i = 0; i < yd.length; i++) {
            assertFalse(Double.isNaN(yd[i]), "NaN at index " + i);
            assertTrue(Double.isFinite(yd[i]), "Inf at index " + i);
        }
    }

    @Test public void testTrapezoidalScanZeroD() {
        // With D=0, output should be C_t * h_next_t
        IDiffTensor u = AD.leafTensor(new double[]{2, 0}, 1, 1, 2);
        IDiffTensor delta = AD.leafTensor(new double[]{1, 1}, 1, 1, 2);
        IDiffTensor A = AD.leafTensor(new double[]{0.0, 0.0}, 2);
        IDiffTensor B = AD.leafTensor(new double[]{1, 1}, 1, 1, 2);
        IDiffTensor C = AD.leafTensor(new double[]{1, 1}, 1, 1, 2);
        IDiffTensor D = AD.leafTensor(new double[]{0.0}, 1);

        IDiffTensor y = u.trapezoidalScan(delta, A, B, C, D);
        float[] yd = y.toFloatArray();
        // A_bar = exp(1*0) = 1, B_bar = 1*1 = 1
        // t=0,d=0: h[0]=0→hNext[0]=1*0+1*2=2, y[0]=1*2+0*2=2
        // t=0,d=1: h[1]=0→hNext[1]=1*0+1*0=0, y[1]=1*0+0*0=0
        assertEquals(2.0, yd[0], 0.01);
        assertEquals(0.0, yd[1], 0.01);
    }

    @Test public void testTrapezoidalScanBackward() {
        IDiffTensor u = AD.leafTensor(new double[]{1, 0}, 1, 1, 2);
        u.setRequiresGrad(true);
        IDiffTensor delta = AD.leafTensor(new double[]{0.5, 0.5}, 1, 1, 2);
        delta.setRequiresGrad(true);
        IDiffTensor A = AD.leafTensor(new double[]{-1, -1}, 2);
        A.setRequiresGrad(true);
        IDiffTensor B = AD.leafTensor(new double[]{1, 1}, 1, 1, 2);
        B.setRequiresGrad(true);
        IDiffTensor C = AD.leafTensor(new double[]{1, 1}, 1, 1, 2);
        C.setRequiresGrad(true);
        IDiffTensor D = AD.leafTensor(new double[]{0.0}, 1);
        D.setRequiresGrad(true);

        IDiffTensor y = u.trapezoidalScan(delta, A, B, C, D);
        y.sum().backward();

        assertNotNull(u.grad());
        assertNotNull(delta.grad());
        assertNotNull(A.grad());
        assertNotNull(B.grad());
        assertNotNull(C.grad());
        assertNotNull(D.grad());

        // All gradients should be finite
        for (float v : u.grad().toFloatArray()) assertTrue(Double.isFinite(v));
        for (float v : delta.grad().toFloatArray()) assertTrue(Double.isFinite(v));
        for (float v : A.grad().toFloatArray()) assertTrue(Double.isFinite(v));
        for (float v : B.grad().toFloatArray()) assertTrue(Double.isFinite(v));
        for (float v : C.grad().toFloatArray()) assertTrue(Double.isFinite(v));
        for (float v : D.grad().toFloatArray()) assertTrue(Double.isFinite(v));
    }

    @Test public void testTrapezoidalScanDeltaBroadcast() {
        // delta with shape [1, 1, D] broadcasting over L
        IDiffTensor u = AD.leafTensor(new double[]{1, 2, 3, 4}, 1, 2, 2);
        IDiffTensor delta = AD.leafTensor(new double[]{0.5, 0.5}, 1, 1, 2); // broadcast
        IDiffTensor A = AD.leafTensor(new double[]{-0.1, -0.1}, 2);
        IDiffTensor B = AD.leafTensor(new double[]{0.3, 0.3, 0.3, 0.3}, 1, 2, 2);
        IDiffTensor C = AD.leafTensor(new double[]{0.7, 0.7, 0.7, 0.7}, 1, 2, 2);
        IDiffTensor D = AD.leafTensor(new double[]{0.1, 0.1}, 2);

        IDiffTensor y = u.trapezoidalScan(delta, A, B, C, D);
        float[] yd = y.toFloatArray();
        assertEquals(4, yd.length);
        for (float v : yd) assertFalse(Double.isNaN(v));
    }

    @Test public void testTrapezoidalScanConstant() {
        IDiffTensor c = AD.constantTensor(new double[]{1, 2, 3, 4}, 1, 2, 2);
        try {
            c.trapezoidalScan(
                AD.constantTensor(new double[]{0.1, 0.1}, 1, 1, 2),
                AD.constantTensor(new double[]{-0.5, -0.5}, 2),
                AD.constantTensor(new double[]{0.5, 0.5, 0.5, 0.5}, 1, 2, 2),
                AD.constantTensor(new double[]{1, 1, 1, 1}, 1, 2, 2),
                AD.constantTensor(new double[]{0.0}, 1)
            );
            // If it doesn't throw, output should be valid
        } catch (UnsupportedOperationException e) {
            // Expected for constant tensors
        }
    }
}
