package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.loss.FocalLoss;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.support.GradScaler;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression locks for the 2026-10-01 AD audit fixes.
 * Each test pins a defect that previously produced silent wrong gradients
 * (audit checklist: private_docs/2026.10.1/autodiff-audit-checklist-2026-10-01.md).
 */
class Audit20261001FixesTest {

    // ---------- C1: FocalLoss backward sign errors ----------

    @Test
    void focalLossPositiveClassGradientSign() {
        // L = α(1-p)^γ(-log p); dL/dp = -α[γ(1-p)^{γ-1}(-log p) + (1-p)^γ/p]
        RereDiffTensor p = (RereDiffTensor) AD.leafTensor(new double[]{0.5}, 1);
        var loss = FocalLoss.apply(p, AD.constantTensor(new double[]{1.0}, 1), 1.0f, 1.0f);
        loss.backward();
        // γ=1, p=0.5: -(1*1*(-log0.5) + 0.5/0.5) = -(0.6931+1) = -1.6931
        assertEquals(-1.693147, p.grad().toFloatArray()[0], 1e-4);
    }

    @Test
    void focalLossNegativeClassGradientSign() {
        // γ=0 must reduce to BCE: dL/dp = (1-α)/(1-p) > 0 for y=0
        RereDiffTensor p = (RereDiffTensor) AD.leafTensor(new double[]{0.3}, 1);
        var loss = FocalLoss.apply(p, AD.constantTensor(new double[]{0.0}, 1), 0.25f, 0.0f);
        loss.backward();
        assertEquals(0.75 / 0.7, p.grad().toFloatArray()[0], 1e-4);
    }

    @Test
    void focalLossNumericalGradientCentralDifference() {
        double[] ps = {0.2, 0.5, 0.9};
        double[] ys = {1, 0, 1};
        for (int i = 0; i < ps.length; i++) {
            RereDiffTensor t = (RereDiffTensor) AD.leafTensor(new double[]{ps[i]}, 1);
            FocalLoss.apply(t, AD.constantTensor(new double[]{ys[i]}, 1), 0.6f, 2.0f).backward();
            double ana = t.grad().toFloatArray()[0];
            double eps = 1e-3;
            double fp = focalRef(ps[i] + eps, ys[i], 0.6, 2.0);
            double fm = focalRef(ps[i] - eps, ys[i], 0.6, 2.0);
            double num = (fp - fm) / (2 * eps);
            assertEquals(num, ana, 2e-2, "focal grad mismatch at p=" + ps[i] + " y=" + ys[i]);
        }
    }

    private static double focalRef(double p, double y, double alpha, double gamma) {
        double eps = 1e-7;
        p = Math.max(eps, Math.min(1 - eps, p));
        double pT = y > 0.5 ? p : 1 - p;
        double aT = y > 0.5 ? alpha : 1 - alpha;
        return aT * Math.pow(1 - pT, gamma) * (-Math.log(pT));
    }

    // ---------- C2: rdiv / reciprocal signed clamp ----------

    @Test
    void reciprocalNegativeInput() {
        IDiffTensor x = AD.leafTensor(new double[]{-2.0, 0.5}, 2);
        x.reciprocal().sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(-0.25, g[0], 1e-6);  // d(1/x)/dx = -1/x² at x=-2
        assertEquals(-4.0, g[1], 1e-6);
        // forward keeps the sign
        IDiffTensor y = AD.leafTensor(new double[]{-2.0}, 1).reciprocal();
        assertEquals(-0.5, y.toFloatArray()[0], 1e-6);
    }

    @Test
    void rdivNegativeInput() {
        IDiffTensor x = AD.leafTensor(new double[]{-2.0, 0.5}, 2);
        x.rdiv(3.0f).sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(-0.75, g[0], 1e-6);  // d(3/x)/dx = -3/x²
        assertEquals(-12.0, g[1], 1e-6);
    }

    // ---------- C3: PyTorch accumulation semantics ----------

    @Test
    void backwardAccumulatesAcrossSeparateGraphs() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        x.square().sum().backward();          // g = 2x = [2,4,6]
        x.mul(3.0f).sum().backward();         // g += 3   -> [5,7,9]
        float[] g = x.grad().toFloatArray();
        assertEquals(5f, g[0], 1e-6);
        assertEquals(7f, g[1], 1e-6);
        assertEquals(9f, g[2], 1e-6);
    }

    @Test
    void zeroGradientResetsAccumulatedGrads() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2}, 2);
        x.square().sum().backward();
        x.zeroGradient();
        assertNull(x.grad());
        x.mul(3.0f).sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(3f, g[0], 1e-6);
    }

    // ---------- C4: released-graph reuse fails loudly ----------

    @Test
    void secondBackwardOnSharedReleasedGraphThrows() {
        IDiffTensor w = AD.leafTensor(new double[]{2, 3}, 2);
        var trunk = w.mul(w);                       // non-fused intermediate
        var lossA = trunk.sum();
        var lossB = trunk.mul(2.0f).sum();
        lossA.backward();                           // releases trunk edges
        assertThrows(IllegalStateException.class, lossB::backward);
    }

    @Test
    void retainGraphAllowsSecondBackward() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2}, 2);
        var loss = x.mul(3.0f).sum();
        loss.backward(true);
        loss.backward(true);                        // accumulate, no release
        float[] g = x.grad().toFloatArray();
        // elementwise y=3x, sum loss: dL/dx = 3 per element per pass → [3,3]+[3,3]
        assertEquals(6f, g[0], 1e-6);
        assertEquals(6f, g[1], 1e-6);
    }

    // ---------- C5: optimizer bridge ----------

    @Test
    void adOptimizeConvergesWithoutClassCast() {
        var result = AD.optimize(
                com.yishape.lab.math.linalg.IDoubleVector.of(3.0),
                x -> x.pow(2).sub(2),
                com.yishape.lab.math.optimize.Opts.lbfgs());
        assertEquals(0.0, result.getOptimalPoint().get(0), 1e-5);
        assertEquals(-2.0, result.getOptimalValue(), 1e-5);
    }

    // ---------- H3: constant-first operands keep trainable gradients ----------

    @Test
    void catConstantHeadRoutesGradientToTrainableTail() {
        IDiffTensor c = AD.constantTensor(new double[]{100, 200}, 2);
        IDiffTensor p = AD.leafTensor(new double[]{1, 2}, 2);
        c.cat(0, p).sum().backward();
        float[] g = p.grad().toFloatArray();
        assertEquals(1f, g[0], 1e-6);
        assertEquals(1f, g[1], 1e-6);
    }

    @Test
    void whereConstantSelfRoutesGradientToTrainableOther() {
        IDiffTensor c = AD.constantTensor(new double[]{0, 0}, 2);
        IDiffTensor p = AD.leafTensor(new double[]{1, 2}, 2);
        // condition all-false → output = other (trainable)
        c.where(AD.constantTensor(new double[]{0, 0}, 2), p).sum().backward();
        float[] g = p.grad().toFloatArray();
        assertEquals(1f, g[0], 1e-6);
        assertEquals(1f, g[1], 1e-6);
    }

    @Test
    void constantReceiverMulKeepsRightSideGradient() {
        IDiffTensor c = AD.constantTensor(new double[]{2, 3}, 2);
        IDiffTensor p = AD.leafTensor(new double[]{4, 5}, 2);
        c.mul(p).sum().backward();     // L = sum(2*4 + 3*5) -> dp = [2,3]
        float[] g = p.grad().toFloatArray();
        assertEquals(2f, g[0], 1e-6);
        assertEquals(3f, g[1], 1e-6);
    }

    // ---------- H4: BatchedDiffTensor mean scales by non-batch dims ----------

    @Test
    void batchedMeanGradientIsPerSampleOneOverD() {
        var s0 = AD.leafTensor(new double[]{1, 2, 3}, 3);
        var s1 = AD.leafTensor(new double[]{4, 5, 6}, 3);
        var batched = new BatchedDiffTensor(s0.stack(0, s1));
        batched.mean().sum().backward();     // per-sample mean over D=3
        float[] g0 = s0.grad().toFloatArray();
        assertEquals(1f / 3f, g0[0], 1e-5);
        assertEquals(1f / 3f, g0[2], 1e-5);
    }

    // ---------- H5: unstack keeps graph edges ----------

    @Test
    void unstackRoutesGradientToParent() {
        IDiffTensor t = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 3, 2);
        IDiffTensor sum = null;
        for (IFloatTensor part : t.unstack(0)) {
            IDiffTensor pd = (IDiffTensor) part;
            IDiffTensor sq = pd.square().sum();
            sum = sum == null ? sq : sum.add(sq);
        }
        sum.backward();
        float[] g = t.grad().toFloatArray();
        assertEquals(2f, g[0], 1e-6);     // d(x²)/dx = 2x at x=1
        assertEquals(12f, g[5], 1e-6);    // at x=6
    }

    // ---------- N1: rmsNorm dx with non-uniform gamma ----------

    @Test
    void rmsNormNonUniformGammaInputGradient() {
        float[] X = {1, 2, 3, 4};
        float[] G = {1.5f, -0.5f, 2.0f, 0.5f};
        IDiffTensor x = AD.leafTensor(toD(X), 4);
        IDiffTensor g = AD.leafTensor(toD(G), 4);
        x.rmsNorm(g, 1e-5f).sum().backward();
        float[] dx = x.grad().toFloatArray();
        // dx_k = γ_k·g_k/r − x_k·(Σ gγx)/(n·r³) with g=1
        double ss = 0; for (float v : X) ss += v * v;
        double r = Math.sqrt(ss / 4 + 1e-5);
        double s = 0; for (int i = 0; i < 4; i++) s += G[i] * X[i];
        double scale = s / (r * r * r * 4);
        for (int i = 0; i < 4; i++) {
            double ref = G[i] / r - X[i] * scale;
            assertEquals(ref, dx[i], 1e-3, "rmsNorm dx[" + i + "]");
        }
    }

    // ---------- N2: instanceNorm backward stays finite without native stats ----------

    @Test
    void instanceNormBackwardFinite() {
        // NHWC [N,H,W,C] = [1,1,3,2] — channel is the LAST dim (C=2 matches gamma/beta)
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 2, 4, 6}, 1, 1, 3, 2);
        IDiffTensor gam = AD.leafTensor(new double[]{1.5f, 0.5f}, 2);
        IDiffTensor bet = AD.leafTensor(new double[]{0.1f, -0.1f}, 2);
        x.instanceNorm(gam, bet, 1e-5f).sum().backward();
        float[] dx = x.grad().toFloatArray();
        assertNotNull(dx);
        for (float v : dx) {
            assertFalse(Float.isNaN(v) || Float.isInfinite(v), "instanceNorm dx contains " + v);
        }
    }

    // ---------- M1/M3: fused activation boundary conditions ----------

    @Test
    void fusedEluAtZeroGradientIsOne() {
        IDiffTensor t = AD.leafTensor(new double[]{0.0, -1.0}, 2);
        t.elu(1.0f).sum().backward();
        float[] g = t.grad().toFloatArray();
        assertEquals(1f, g[0], 1e-6);                    // x=0 on the >= branch
        assertEquals(Math.exp(-1.0), g[1], 1e-5);
    }

    @Test
    void vectorFusedHardtanhBoundaryInclusive() {
        var v = AD.vector(new double[]{-2.0, -1.0, 0.5, 1.0, 2.0});
        var out = AD.fuse(v).hardtanh(-1.0, 1.0).compute();
        out.sum().backward();
        float[] g = v.getGradient().getData();
        // outside → 0, boundaries -1/+1 → 1 (inclusive), inside → 1
        assertEquals(0f, g[0], 1e-6);
        assertEquals(1f, g[1], 1e-6);
        assertEquals(1f, g[2], 1e-6);
        assertEquals(1f, g[3], 1e-6);
        assertEquals(0f, g[4], 1e-6);
    }

    @Test
    void vectorFusedGeluPairsTanhForward() {
        var v = AD.vector(new double[]{1.3});
        var out = AD.fuse(v).gelu().compute();
        out.sum().backward();
        // tanh-approx derivative at x=1.3 ≈ 1.1259 (exact-Gaussian pdf pairing gave ~1.126 too
        // but at other x diverges; pin the tanh-variant value)
        assertEquals(1.125878, v.getGradient().getData()[0], 1e-3);
    }

    // ---------- H10: fused softplus overflow stays finite ----------

    @Test
    void fusedSoftplusOverflowFiniteGradient() {
        var v = AD.vector(new double[]{100.0, 0.5});
        var out = AD.fuseReduce(v).softplus(1.0).sum();
        out.backward();
        float[] g = v.getGradient().getData();
        assertFalse(Float.isNaN(g[0]) || Float.isInfinite(g[0]));
        assertEquals(1f, g[0], 1e-4);                    // softplus' → 1 for large x
        assertEquals(1f / (1f + (float) Math.exp(-0.5)), g[1], 1e-4);
    }

    // ---------- H11: MAX tie routes gradient to first operand only ----------

    @Test
    void maxTieDoesNotDoubleGradient() {
        var a = AD.vector(new double[]{2.0, 3.0});
        var b = AD.vector(new double[]{2.0, 1.0});      // tie at index 0
        AD.fuse(a).maximum(b).compute().sum().backward();
        float ga0 = a.getGradient().getData()[0];
        float gb0 = b.getGradient().getData()[0];
        assertEquals(1f, ga0 + gb0, 1e-6);              // conservation: total = g
    }

    // ---------- H12: CustomOp short gradient array fails loudly ----------

    @Test
    void customOpShortGradientArrayThrows() {
        var op = new CustomOp() {
            @Override
            protected ForwardResult forwardTensor(IDiffTensor[] in, int[] outShape) {
                float[] d0 = in[0].toFloatArray();
                float[] o = {d0[0] * 2, d0[1] * 2};
                return new ForwardResult(com.yishape.lab.math.linalg.IFloatVector.of(o), new Object());
            }

            @Override
            protected com.yishape.lab.math.linalg.IFloatVector[] backward(
                    com.yishape.lab.math.linalg.IFloatVector gradOut, Object ctx) {
                return new com.yishape.lab.math.linalg.IFloatVector[]{
                        com.yishape.lab.math.linalg.IFloatVector.of(new float[]{1f})};
            }
        };
        var x1 = AD.leafTensor(new double[]{1, 2}, 2);
        var x2 = AD.leafTensor(new double[]{3, 4}, 2);
        var out = op.tensorApply(new int[]{2}, x1, x2);
        assertThrows(IllegalStateException.class, () -> out.sum().backward());
    }

    // ---------- H14: GradScaler handles BatchedDiffTensor parameters ----------

    @Test
    void gradScalerUnscalesBatchedParameter() {
        var s0 = AD.leafTensor(new double[]{1, 2, 3}, 3);
        var s1 = AD.leafTensor(new double[]{4, 5, 6}, 3);
        var batched = new BatchedDiffTensor(s0.stack(0, s1));
        batched.square().sum().backward();               // grads = 2x
        var scaler = new GradScaler(65536.0f, 2.0f, 0.5f, 2000);
        assertFalse(scaler.unscaleAndCheck(List.of(batched)));
        float[] g = batched.grad().toFloatArray();
        assertEquals(2f / 65536f, g[0], 1e-9);
    }

    // ---------- H15: autocast maybeCast does not cut the graph ----------

    @Test
    void autocastMaybeCastPreservesGraph() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        IDiffTensor c;
        try (var ctx = AD.autocast()) {
            c = com.yishape.lab.math.autodiff.support.AutocastContext.maybeCast(x);
        }
        assertSame(x, c, "requires-grad tensor must be returned unchanged");
        x.square().sum().backward();
        assertEquals(2f, x.grad().toFloatArray()[0], 1e-6);
    }

    // ---------- M12: refreshLeafData clears stale gradients ----------

    @Test
    void refreshLeafDataClearsStaleGradient() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        x.square().sum().backward();
        assertNotNull(x.grad());
        ((RereDiffTensor) x).refreshLeafData(new float[]{4, 5, 6});
        assertNull(x.grad(), "stale gradient must not survive a data refresh");
    }

    // ---------- H13: GradientAccumulator cycle ----------

    @Test
    void gradientAccumulatorCycleScalesAndSignals() {
        IDiffTensor w = AD.leafTensor(new double[]{1, 1}, 2);
        var acc = new com.yishape.lab.math.autodiff.support.GradientAccumulator(List.of(w), 2);
        w.mul(3.0f).sum().backward();
        assertFalse(acc.step(null));
        w.mul(5.0f).sum().backward();                    // accumulates to 8
        assertTrue(acc.step(null));
        assertTrue(acc.shouldStep());
        assertEquals(4f, w.grad().toFloatArray()[0], 1e-5); // mean over 2 steps
        acc.zeroGrads();
        assertNull(w.grad());
        assertFalse(acc.shouldStep());
    }

    // ---------- M14: checkGradient passes smooth zero-gradient points ----------

    @Test
    void checkGradientPassesSmoothZeroGradientPoint() {
        assertTrue(AD.checkGradient(v -> v.square().sum(), AD.vector(new double[]{0.0, 1.0}), 1e-3));
    }

    // ---------- H18: CTC float path stays finite on moderate sequences ----------

    @Test
    void ctcFloatModerateSequenceFinite() {
        int T = 8, C = 4, L = 3;
        float[] logProbs = new float[T * C];
        for (int i = 0; i < logProbs.length; i++) logProbs[i] = -1.5f - 0.01f * (i % 5);
        float[] loss = new float[1];
        float[] grad = new float[T * C];
        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackwardFloat(
                logProbs, new int[]{1, 2, 3}, L, T, C, loss, grad);
        assertTrue(ok);
        assertFalse(Float.isInfinite(loss[0]) || Float.isNaN(loss[0]));
        for (float gv : grad) assertFalse(Float.isNaN(gv) || Float.isInfinite(gv));
    }

    private static double[] toD(float[] f) {
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return d;
    }

    // ==================== 2026-10-01 part 2: H9 / H16 / M5 / M10 / N3 ====================

    @Test
    void h9Rank1BroadcastFirstDimMatchRightAligns() {
        // [3] + [3,4]: size matches dim0 but NOT the last dim — §7e says the rank-1
        // operand right-aligns to the last dim and tiles (j % 3), never left-aligns.
        IDiffTensor m = AD.leafTensor(new double[]{
                1, 2, 3, 4,
                5, 6, 7, 8,
                9, 10, 11, 12}, 3, 4);
        IDiffTensor b = AD.leafTensor(new double[]{10, 20, 30}, 3);
        var out = m.add(b);
        float[] o = out.toFloatArray();
        // out[i,j] = m[i,j] + b[j % 3]
        assertEquals(1 + 10, o[0], 1e-6);
        assertEquals(2 + 20, o[1], 1e-6);
        assertEquals(3 + 30, o[2], 1e-6);
        assertEquals(4 + 10, o[3], 1e-6);   // j=3 tiles to b[0]
        assertEquals(19, o[8], 1e-6);       // row2 col0 → 9 + b[0]=10
        out.sum().backward();
        float[] db = b.grad().toFloatArray();
        // cols j=0..3 map to b[j%3]: b0←{0,3}(2 cols), b1←{1}, b2←{2}; × 3 rows
        assertEquals(6f, db[0], 1e-5);
        assertEquals(3f, db[1], 1e-5);
        assertEquals(3f, db[2], 1e-5);
    }

    @Test
    void h9Rank1BroadcastNonDivisibleLastDimTiles() {
        // [2] + [4,4]: tiles [a,b,a,b] along the last dim
        IDiffTensor m = AD.leafTensor(new double[16], 4, 4);
        for (int i = 0; i < 16; i++) m.toFloatArray()[i] = i; // values unused for grad check
        IDiffTensor m2 = AD.leafTensor(new double[]{
                0, 0, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 0,
                0, 0, 0, 0}, 4, 4);
        IDiffTensor v = AD.leafTensor(new double[]{10, 20}, 2);
        var out = m2.add(v);
        float[] o = out.toFloatArray();
        assertEquals(10, o[0], 1e-6);
        assertEquals(20, o[1], 1e-6);
        assertEquals(10, o[2], 1e-6);
        assertEquals(20, o[3], 1e-6);
        out.sum().backward();
        float[] dv = v.grad().toFloatArray();
        assertEquals(8f, dv[0], 1e-5); // 4 rows × cols{0,2}
        assertEquals(8f, dv[1], 1e-5);
    }

    @Test
    void h16EinsumPermutedSubscriptMatchesMatmul() {
        // "ji,jk->ik" = Aᵀ @ B with A [3,2], B [3,4] → out [2,4]
        double[][] aD = {{1, 2}, {3, 4}, {5, 6}};          // A[j,i] j=0..2, i=0..1 (row-major [3,2])
        double[][] bD = {{1, 0, 0, 1}, {0, 1, 1, 0}, {1, 1, 0, 0}}; // B[j,k]
        IDiffTensor A = AD.leafTensor(toD(flat(aD)), 3, 2);
        IDiffTensor B = AD.leafTensor(toD(flat(bD)), 3, 4);
        var y = A.einsum("ji,jk->ik", B);
        // reference: out[i,k] = Σ_j A[j,i]·B[j,k]
        double[] ref = new double[8];
        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 4; k++) {
                double s = 0;
                for (int j = 0; j < 3; j++) s += aD[j][i] * bD[j][k];
                ref[i * 4 + k] = s;
            }
        }
        float[] got = y.toFloatArray();
        for (int n = 0; n < 8; n++) assertEquals(ref[n], got[n], 1e-4, "out[" + n + "]");
        y.sum().backward();
        // dA[j,i] = Σ_k B[j,k]·g[i,k] with g=ones → rowSums(B) per j
        float[] dA = A.grad().toFloatArray();
        for (int j = 0; j < 3; j++) {
            double rs = 0;
            for (int k = 0; k < 4; k++) rs += bD[j][k];
            assertEquals(rs, dA[j * 2 + 0], 1e-4);
            assertEquals(rs, dA[j * 2 + 1], 1e-4);
        }
        float[] dB = B.grad().toFloatArray();
        // dB[j,k] = Σ_i A[j,i]·1 = rowSums(A) per j
        for (int j = 0; j < 3; j++) {
            double rs = aD[j][0] + aD[j][1];
            for (int k = 0; k < 4; k++) assertEquals(rs, dB[j * 4 + k], 1e-4);
        }
    }

    @Test
    void h16EinsumTransposeElementwise() {
        // "ij,ji->ij": out[i,j] = X[i,j]·Y[j,i]
        double[] x = {1, 2, 3, 4, 5, 6};   // [2,3]
        double[] yv = {1, 2, 3, 4, 5, 6};  // [3,2]
        IDiffTensor X = AD.leafTensor(x.clone(), 2, 3);
        IDiffTensor Y = AD.leafTensor(yv.clone(), 3, 2);
        var out = X.einsum("ij,ji->ij", Y);
        float[] o = out.toFloatArray();
        // out[i,j] = X[i,j] * Y[j,i]; Y flat {1,2,3,4,5,6} = Y[j,i]
        assertEquals(1 * 1, o[0], 1e-5);  // X[0,0]*Y[0,0]
        assertEquals(2 * 3, o[1], 1e-5);  // X[0,1]*Y[1,0]
        assertEquals(3 * 5, o[2], 1e-5);  // X[0,2]*Y[2,0]
        assertEquals(4 * 2, o[3], 1e-5);  // X[1,0]*Y[0,1]
        out.sum().backward();
        // dX[i,j] = Y[j,i]; dY[j,i] = X[i,j]
        float[] dX = X.grad().toFloatArray();
        float[] dY = Y.grad().toFloatArray();
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(yv[j * 2 + i], dX[i * 3 + j], 1e-5, "dX[" + i + "," + j + "]");
                assertEquals(x[i * 3 + j], dY[j * 2 + i], 1e-5, "dY[" + j + "," + i + "]");
            }
        }
    }

    @Test
    void m5DropoutEvalModeIsIdentity() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 6);
        var y = x.dropout(0.5f, false);   // eval
        float[] yv = y.toFloatArray();
        for (int i = 0; i < 6; i++) assertEquals(i + 1, yv[i], 1e-6);
        // graph intact: gradients flow through the eval dropout
        y.sum().backward();
        float[] g = x.grad().toFloatArray();
        for (int i = 0; i < 6; i++) assertEquals(1f, g[i], 1e-6);
        // train mode still drops (some elements zero for p high enough — check scale semantics)
        IDiffTensor x2 = AD.leafTensor(new double[]{1, 1, 1, 1, 1, 1, 1, 1}, 8);
        var y2 = x2.dropout(0.99f, true);
        float[] y2v = y2.toFloatArray();
        int zeros = 0;
        for (float v : y2v) if (v == 0f) zeros++;
        assertTrue(zeros >= 6, "train-mode dropout(0.99) should drop most elements, zeros=" + zeros);
    }

    @Test
    void m10CloneKeepsGradientEdge() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3}, 3);
        var c = x.clone();
        float[] cv = c.toFloatArray();
        assertEquals(1, cv[0], 1e-6);
        c.square().sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(2f, g[0], 1e-5);  // d(x²)/dx = 2x at x=1 → 2
        assertEquals(6f, g[2], 1e-5);  // at x=3 → 6
    }

    @Test
    void n3BatchNormTrainUpdatesRunningStats() {
        IDiffTensor x = AD.leafTensor(new double[]{1, 2, 3, 4, 5, 6}, 3, 2); // [N=3, F=2]
        float[] rm = {0f, 0f};
        float[] rv = {1f, 1f};
        x.batchNorm(AD.constantTensor(new double[]{1, 1}, 2),
                AD.constantTensor(new double[]{0, 0}, 2), 1e-5f, rm, rv, 0.1f, true);
        // feature0 {1,3,5}: mean=3, sumSq=8; feature1 {2,4,6}: mean=4, sumSq=8
        // BN-1 (2026-10-02): running_var EMA uses UNBIASED var ÷(N-1) matching PyTorch;
        // forward normalization still uses biased ÷N. N=3 → unbiased=8/2=4.
        assertEquals(0.1f * 3f, rm[0], 1e-4);
        assertEquals(0.9f * 1f + 0.1f * (8f / 2f), rv[0], 1e-4);
        assertEquals(0.1f * 4f, rm[1], 1e-4);
        assertEquals(0.9f * 1f + 0.1f * (8f / 2f), rv[1], 1e-4);
    }

    @Test
    void n3BatchNormEvalUsesRunningStats() {
        // batch=1: with running stats the output must NOT collapse to β
        IDiffTensor x = AD.leafTensor(new double[]{3, 4}, 1, 2);
        float[] rm = {1f, 1f};
        float[] rv = {4f, 4f}; // σ=2
        var y = x.batchNorm(AD.constantTensor(new double[]{2, 2}, 2),
                AD.constantTensor(new double[]{10, 20}, 2), 1e-5f, rm, rv, 0.9f, false);
        float[] yv = y.toFloatArray();
        // y = γ*(x-μ)/σ + β = 2*(3-1)/2+10 = 12 ; 2*(4-1)/2+20 = 23
        assertEquals(12f, yv[0], 1e-4);
        assertEquals(23f, yv[1], 1e-4);
        // eval buffers untouched
        assertEquals(1f, rm[0], 1e-6);
        assertEquals(4f, rv[0], 1e-6);
        // eval gradient: dx = g·γ/σ
        y.sum().backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(2f / 2f, g[0], 1e-5);
        assertEquals(2f / 2f, g[1], 1e-5);
    }

    @Test
    void n3BatchNormRankGuard() {
        IDiffTensor x = AD.leafTensor(new double[8], 1, 2, 2, 2);
        assertThrows(IllegalArgumentException.class, () ->
                x.batchNorm(AD.constantTensor(new double[]{1}, 2), AD.constantTensor(new double[]{0}, 2),
                        1e-5f, new float[2], new float[2], 0.9f, true));
    }

    private static float[] flat(double[][] a) {
        float[] f = new float[a.length * a[0].length];
        int k = 0;
        for (double[] row : a) for (double v : row) f[k++] = (float) v;
        return f;
    }
}
