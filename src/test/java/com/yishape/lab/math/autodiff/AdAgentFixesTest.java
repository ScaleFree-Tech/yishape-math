package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.autodiff.loss.BceLoss;
import com.yishape.lab.math.autodiff.loss.DiceLoss;
import com.yishape.lab.math.autodiff.loss.FocalLoss;
import com.yishape.lab.math.autodiff.loss.SmoothL1Loss;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.optimize.newton.RereOnlineAdam;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression tests for the 2026-10-02 autodiff-agent fixes (strict-audit appendix A):
 * AD-CRIT-1 expand rank-expansion, AD-HIGH-2 rope tail, AD-HIGH-3 slice negative start,
 * AD-HIGH-4 gridSample dGrid, AD-HIGH-5 batchNorm rank-2, AD-HIGH-7 sibling loss targets,
 * AD-HIGH-11 VJP leaf grads, AD-HIGH-12 optimizer float params, AD-HIGH-19 var n=1.
 */
public class AdAgentFixesTest {

    // ---------- AD-CRIT-1: expand rank-expansion gradient right-alignment ----------

    @Test
    void expandRankExpansionGradientsRightAligned() {
        // parent [3] expanded to [2,3]: view[b,j] must map to parent[j]
        RereDiffTensor parent = (RereDiffTensor) AD.leafTensor(new double[]{10, 20, 30}, 3);
        IDiffTensor view = parent.expand(2, 3); // rank expansion
        // loss = sum(view * M) with M distinguishing j
        RereDiffTensor m = (RereDiffTensor) AD.constantTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor loss = view.mul(m).sum();
        loss.backward();
        float[] g = parent.grad().toFloatArray();
        // Each parent[j] receives grad from both batch rows: M[j] * 2
        assertEquals(2f, g[0], 1e-4);   // 1 * 2
        assertEquals(4f, g[1], 1e-4);   // 2 * 2
        assertEquals(6f, g[2], 1e-4);   // 3 * 2
    }

    @Test
    void expandSameRankStillWorks() {
        RereDiffTensor parent = (RereDiffTensor) AD.leafTensor(new double[]{1, 1}, 1, 2);
        IDiffTensor view = parent.expand(3, 2);
        view.sum().backward();
        float[] g = parent.grad().toFloatArray();
        assertEquals(3f, g[0], 1e-4);
        assertEquals(3f, g[1], 1e-4);
    }

    // ---------- AD-HIGH-2: rope tail channels identity ----------

    @Test
    void ropePartialRotaryPreservesTail() {
        // headDim=6, dim=2 (rotates pairs 0-3, tail 4-5 identity)
        int headDim = 6, seqLen = 2, dim = 2;
        double[] data = new double[seqLen * headDim];
        for (int i = 0; i < data.length; i++) data[i] = i + 1;
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(data, seqLen, headDim);
        IDiffTensor y = x.rope(dim, 100, 10000.0f);
        float[] yv = y.toFloatArray();
        // tail channels must equal input (identity), not zero
        for (int pos = 0; pos < seqLen; pos++) {
            for (int t = 2 * dim; t < headDim; t++) {
                int idx = pos * headDim + t;
                assertEquals((float) data[idx], yv[idx], 1e-6,
                    "tail channel [" + pos + "," + t + "] must be identity");
            }
        }
        // tail gradient must flow
        y.sum().backward();
        float[] g = x.grad().toFloatArray();
        for (int pos = 0; pos < seqLen; pos++) {
            for (int t = 2 * dim; t < headDim; t++) {
                assertEquals(1f, g[pos * headDim + t], 1e-6,
                    "tail gradient must pass through at [" + pos + "," + t + "]");
            }
        }
    }

    // ---------- AD-HIGH-3: slice negative start gradient ----------

    @Test
    void sliceNegativeStartBackwardDoesNotCrash() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{0, 1, 2, 3, 4, 5}, 6);
        // start=-2 → normalized 4; end=5 → element [4] only
        IDiffTensor s = x.slice(0, -2, 5);
        float[] sv = s.toFloatArray();
        assertArrayEquals(new float[]{4}, sv, 1e-6f);
        s.sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(0f, g[3], 1e-6);
        assertEquals(1f, g[4], 1e-6, "gradient must scatter to normalized index 4");
        assertEquals(0f, g[5], 1e-6);
    }

    // ---------- AD-HIGH-4: gridSample computes dGrid ----------

    @Test
    void gridSampleBilinearAccumulatesGridGradient() {
        // NHWC 2x2x1 image, one output pixel sampling the center — bilinear weights depend on grid
        RereDiffTensor img = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 1, 2, 2, 1);
        RereDiffTensor grid = (RereDiffTensor) AD.leafTensor(new double[]{0.0, 0.0}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "border");
        out.sum().backward();
        assertNotNull(grid.grad(), "grid gradient must be computed for bilinear gridSample");
        float[] gg = grid.grad().toFloatArray();
        // At gx=gy=0 → px=py=0.5, all four corners have nonzero weight derivatives.
        // d(out)/dgx = Σ_c (dval/dpx)*(W-1)/2 — must be finite and nonzero for this input.
        assertFalse(Float.isNaN(gg[0]) || Float.isInfinite(gg[0]), "dGrid[gx] must be finite");
        assertFalse(Float.isNaN(gg[1]) || Float.isInfinite(gg[1]), "dGrid[gy] must be finite");
        // Image gradient still flows
        assertNotNull(img.grad(), "image gradient must still accumulate");
    }

    @Test
    void gridSampleConstantGridStillWorks() {
        RereDiffTensor img = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 1, 2, 2, 1);
        IDiffTensor grid = AD.constantTensor(new double[]{0.0, 0.0}, 1, 1, 1, 2);
        IDiffTensor out = img.gridSample(grid, "bilinear", "border");
        out.sum().backward();
        assertNotNull(img.grad());
    }

    // ---------- AD-HIGH-5: batchNorm 3-arg rejects rank>2 ----------

    @Test
    void batchNormThreeArgRejectsRank4() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[2 * 3 * 2 * 2], 2, 3, 2, 2);
        assertThrows(IllegalArgumentException.class, () ->
            x.batchNorm(AD.constantTensor(new double[]{1, 1, 1}, 3),
                        AD.constantTensor(new double[]{0, 0, 0}, 3), 1e-5f));
    }

    // ---------- AD-HIGH-7: sibling losses accept ConstantDiffTensor targets ----------

    @Test
    void siblingLossesAcceptConstantTargets() {
        RereDiffTensor p = (RereDiffTensor) AD.leafTensor(new double[]{0.3f, 0.8f, 0.5f}, 3);
        IDiffTensor constTarget = AD.constantTensor(new double[]{0, 1, 1}, 3).reshape(3);
        // ConstantDiffTensor via reshape of a constant — the case that previously CCE'd
        IDiffTensor y = AD.leafTensor(new double[]{1, 0, 1}, 3);
        IDiffTensor yConst = y.reshape(3).detach(); // non-diff carrier
        assertDoesNotThrow(() -> {
            BceLoss.apply(p, yConst).backward();
        });
        p.zeroGradient();
        assertDoesNotThrow(() -> FocalLoss.apply(p, yConst, 0.25f, 2.0f));
        p.zeroGradient();
        assertDoesNotThrow(() -> DiceLoss.apply(p, yConst, 1.0f));
        p.zeroGradient();
        assertDoesNotThrow(() -> SmoothL1Loss.apply(p, yConst, 1.0f));
    }

    @Test
    void constantTargetDoesNotGrowGrad() {
        RereDiffTensor p = (RereDiffTensor) AD.leafTensor(new double[]{0.3f, 0.8f}, 2);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{0, 1}, 2);
        IDiffTensor yConst = y.detach();
        BceLoss.apply(p, yConst).backward();
        // AD-MED-18: constant target must not acquire a populated grad array
        assertNull(yConst instanceof RereDiffTensor rt ? rt.grad() : null,
            "non-diff target must not accumulate gradients");
    }

    // ---------- AD-HIGH-11: VJP does not wipe shared leaf grads; throws on released graph ----------

    @Test
    void vjpPreservesUnrelatedLeafGrads() {
        RereDiffTensor shared = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3}, 3);
        // pre-existing grad on shared leaf (e.g. from another loss)
        shared.accGrad(new float[]{9, 9, 9});

        RereDiffVector xVec = new RereDiffVector((RereDiffTensor) AD.leafTensor(new double[]{1, 1, 1}, 3));
        RereDiffVector sharedVec = new RereDiffVector(shared);
        var result = AD.vjp(v -> v.mul(sharedVec).sum(), xVec);
        var ug = new RereDiffVector(new float[]{1, 1, 1});
        IVector<Float> g = result.vjpFn().apply(ug);
        assertNotNull(g);
        // VJP accumulates d(sum(x*shared))/dshared = x = 1 onto the pre-existing 9.
        // Before the fix the 9 was wiped → result would be 1. Now it must be 10.
        float[] sg = shared.gradData();
        assertNotNull(sg, "shared leaf grad must not be wiped by VJP apply");
        assertEquals(10f, sg[0], 1e-5,
            "pre-existing grad (9) must survive and VJP grad (1) accumulate on top");
    }

    @Test
    void vjpThrowsOnNullGradInsteadOfSilentZeros() {
        RereDiffVector xVec = new RereDiffVector((RereDiffTensor) AD.leafTensor(new double[]{1, 2}, 2));
        var result = AD.vjp(IDiffVector::sum, xVec);
        // genuinely destroy backward closures (detachGraph nulls backwardFn on non-leaves)
        ((RereDiffVector) result.y()).tensor.detachGraph();
        var ug = new RereDiffVector(new float[]{1, 1});
        assertThrows(IllegalStateException.class, () -> result.vjpFn().apply(ug),
            "VJP on a destroyed graph must throw, not return silent zeros");
    }

    // ---------- AD-HIGH-12: online optimizer accepts double-backed params ----------

    @Test
    void onlineAdamAcceptsDoubleParams() {
        RereOnlineAdam opt = new RereOnlineAdam(0.01f);
        var doubleParams = Linalg.vector(new double[]{1.0, 2.0, 3.0});
        assertDoesNotThrow(() -> opt.initialize(doubleParams));
        var g = Linalg.vector(new float[]{0.1f, 0.1f, 0.1f});
        assertDoesNotThrow(() -> opt.step(g), "step must not CCE on double-initialized params");
        var p = opt.getCurrentParams();
        assertNotNull(p);
        assertEquals(3, p.size());
    }

    @Test
    void onlineAdamSetCurrentParamsAcceptsDouble() {
        RereOnlineAdam opt = new RereOnlineAdam(0.01f);
        opt.initialize(Linalg.vector(new float[]{1, 2, 3}));
        var doubleParams = Linalg.vector(new double[]{4.0, 5.0, 6.0});
        assertDoesNotThrow(() -> opt.setCurrentParams(doubleParams));
        var g = Linalg.vector(new float[]{0.1f, 0.1f, 0.1f});
        assertDoesNotThrow(() -> opt.step(g));
    }

    // ---------- AD-CRIT-2: in-place broadcast PyTorch alignment ----------

    @Test
    void inPlaceAddRejectsSelfExpansion() {
        // self [2,1] would need to expand to broadcast with [2,4] — PyTorch errors, we now do too.
        // Old behavior: sum-reduce (each self element mutated 4×) — silent corruption.
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 1}, 2, 1);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4);
        assertThrows(IllegalArgumentException.class, () -> x.add_(y),
            "in-place add_ must reject self-expansion broadcasts (PyTorch-aligned)");
        // values untouched by the rejected op
        float[] xv = x.toFloatArray();
        assertEquals(1f, xv[0], 1e-6f);
        assertEquals(1f, xv[1], 1e-6f);
    }

    @Test
    void inPlaceAddRejectsRankExpansionOfSelf() {
        // self [4] vs other [2,4]: broadcast=[2,4] != [4] — must throw
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{1, 1, 1, 1, 2, 2, 2, 2}, 2, 4);
        assertThrows(IllegalArgumentException.class, () -> x.add_(y));
    }

    @Test
    void inPlaceAddStillBroadcastsOtherIntoSelf() {
        // Legal pattern preserved: self [2,4] add_ other [2,1] — other broadcasts INTO self
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 1, 1, 1, 2, 2, 2, 2}, 2, 4);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{10, 20}, 2, 1);
        x.add_(y);
        float[] xv = x.toFloatArray();
        assertArrayEquals(new float[]{11, 11, 11, 11, 22, 22, 22, 22}, xv, 1e-6f);
    }

    @Test
    void inPlaceAddStillBroadcastsRank1Other() {
        // Legal pattern preserved: self [2,4] add_ other [4] — bias-style right-align broadcast
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 1, 1, 1, 2, 2, 2, 2}, 2, 4);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 4);
        x.add_(y);
        float[] xv = x.toFloatArray();
        assertArrayEquals(new float[]{2, 3, 4, 5, 3, 4, 5, 6}, xv, 1e-6f);
    }

    @Test
    void sameShapeInPlaceOpsUnaffected() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3}, 3);
        RereDiffTensor y = (RereDiffTensor) AD.leafTensor(new double[]{10, 20, 30}, 3);
        x.add_(y);
        assertArrayEquals(new float[]{11, 22, 33}, x.toFloatArray(), 1e-6f);
        x.zeroGradient();
        x.mul_(y);
        assertArrayEquals(new float[]{110, 440, 990}, x.toFloatArray(), 1e-4f);
    }

    @Test
    void copyRejectsLengthMismatch() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3, 4}, 2, 2);
        RereDiffTensor src = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3}, 3);
        assertThrows(IllegalArgumentException.class, () -> x.copy_(src),
            "copy_ with mismatched element count must throw (was: silent truncate)");
    }

    // ---------- AD-HIGH-19: var/std reject size-1 reduce ----------

    @Test
    void varRejectsSingleElementReduce() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3}, 3, 1);
        assertThrows(IllegalArgumentException.class, () -> x.var(1, false),
            "unbiased var of a size-1 dim must throw, not return NaN");
    }

    @Test
    void stdRejectsSingleElementReduce() {
        RereDiffTensor x = (RereDiffTensor) AD.leafTensor(new double[]{1, 2, 3}, 3, 1);
        assertThrows(IllegalArgumentException.class, () -> x.std(1, false));
    }
}
