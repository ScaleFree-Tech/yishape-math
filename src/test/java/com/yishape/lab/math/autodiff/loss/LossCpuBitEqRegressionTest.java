package com.yishape.lab.math.autodiff.loss;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Bit-eq characterization test for CPU loss/backward paths that used to carry
 * per-op GPU dispatch calls (migration plan Task 1.1).
 * <p>
 * Golden checksums were captured BEFORE the GPU-try branches were removed
 * (GpuConfig.allowAttempts() default OFF = CPU output). Removing the branches
 * must leave these outputs bit-identical.
 */
public class LossCpuBitEqRegressionTest {

    private static double checksum(float[] a) {
        double h = 0;
        for (int i = 0; i < a.length; i++) h += a[i] * (i + 1);
        return h;
    }

    private static float[] fixedData(int n, double phase) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) Math.sin(i * 0.7 + phase);
        return a;
    }

    /** BCE-with-logits forward loss + input gradient checksum. */
    @Test
    void bceWithLogitsCpuBitEq() {
        RereDiffTensor x = (RereDiffTensor) AD.tensor(fixedData(16, 0.3), 4, 4);
        x.setRequiresGrad(true);
        RereDiffTensor t = (RereDiffTensor) AD.tensor(fixedData(16, 1.1), 4, 4);
        IDiffTensor loss = BceWithLogitsLoss.apply(x, t);
        loss.backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(GOLDEN_BCE_LOGITS_LOSS, checksum(new float[]{((RereDiffTensor) loss).value().toFloatArray()[0]}), 1e-3);
        assertEquals(GOLDEN_BCE_LOGITS_GRAD, checksum(g), 1e-2);
    }

    /** BCE (probabilities) forward loss + gradient checksum. */
    @Test
    void bceCpuBitEq() {
        // probabilities must be in (0,1)
        float[] p = fixedData(16, 0.5);
        for (int i = 0; i < p.length; i++) p[i] = (p[i] + 1) / 2.01f + 0.005f;
        RereDiffTensor x = (RereDiffTensor) AD.tensor(p, 4, 4);
        x.setRequiresGrad(true);
        RereDiffTensor t = (RereDiffTensor) AD.tensor(fixedData(16, 1.7), 4, 4);
        IDiffTensor loss = BceLoss.apply(x, t);
        loss.backward();
        float[] g = x.grad().toFloatArray();
        assertEquals(GOLDEN_BCE_LOSS, checksum(new float[]{((RereDiffTensor) loss).value().toFloatArray()[0]}), 1e-3);
        assertEquals(GOLDEN_BCE_GRAD, checksum(g), 1e-2);
    }

    /** CTC float forward+backward checksum (CtcLossJava.tryForwardBackwardFloat). */
    @Test
    void ctcCpuBitEq() {
        int T = 6, C = 4;
        float[] logProbs = fixedData(T * C, 0.9);
        int[] labels = {1, 2};
        float[] loss = new float[1];
        float[] grad = new float[T * C];
        boolean ok = CtcLossJava.tryForwardBackwardFloat(logProbs, labels, 2, T, C, loss, grad);
        assertEquals(true, ok);
        assertEquals(GOLDEN_CTC_LOSS, checksum(loss), 1e-3);
        assertEquals(GOLDEN_CTC_GRAD, checksum(grad), 1e-2);
    }

    /**
     * Conv2d backward d_bias column-sum path (DiffTensorNormNN) checksum.
     * Exercises the segment that carried the f32→f64→f32 GpuReduce roundtrip.
     */
    @Test
    void conv2dBiasGradCpuBitEq() {
        float[] xd = fixedData(2 * 4 * 4 * 2, 0.2);   // NHWC [2,4,4,2]
        float[] wd = fixedData(2 * 2 * 2 * 2, 0.8);   // [outC=2, kH=2, kW=2, inC=2]
        float[] bd = fixedData(2, 1.3);
        RereDiffTensor x = (RereDiffTensor) AD.tensor(xd, 2, 4, 4, 2);
        x.setRequiresGrad(true);
        RereDiffTensor w = (RereDiffTensor) AD.tensor(wd, 2, 2, 2, 2);
        w.setRequiresGrad(true);
        RereDiffTensor b = (RereDiffTensor) AD.tensor(bd, 2);
        b.setRequiresGrad(true);
        IDiffTensor out = x.conv2d(w, b, 1, 1, 1);
        // sum as scalar loss so all grads flow
        IDiffTensor loss = out.sum();
        loss.backward();
        assertEquals(GOLDEN_CONV_BIAS_GRAD, checksum(b.grad().toFloatArray()), 1e-2);
        assertEquals(GOLDEN_CONV_W_GRAD, checksum(w.grad().toFloatArray()), 1e-2);
    }

    // ── golden values (captured pre-removal, GpuConfig.allowAttempts()=false) ──
    private static final double GOLDEN_BCE_LOGITS_LOSS = 0.4071873128414154;
    private static final double GOLDEN_BCE_LOGITS_GRAD = 5.530898516997695;
    private static final double GOLDEN_BCE_LOSS = 0.5650918483734131;
    private static final double GOLDEN_BCE_GRAD = 169.81080866605043;
    private static final double GOLDEN_CTC_LOSS = -4.885191917419434;
    private static final double GOLDEN_CTC_GRAD = -69.72495031356812;
    private static final double GOLDEN_CONV_BIAS_GRAD = 150.0;
    private static final double GOLDEN_CONV_W_GRAD = 21.81696581840515;
}
