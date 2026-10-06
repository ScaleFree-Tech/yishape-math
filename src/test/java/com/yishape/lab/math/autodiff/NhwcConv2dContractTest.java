package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * NHWC contract tests for IDiffTensor.conv2d().
 *
 * Contract under test:
 *   input  [N, H, W, C]   — channel last
 *   weight [M, kH, kW, C] — yishape-dl Parameter layout, tap flat order (kh*kW+kw)*C+c
 *   bias   [M]            — per output channel
 *   output [N, outH, outW, M] — NHWC
 *   exportShape = {N, H, W, C, outH, outW}
 *
 * No layout conversion happens inside: everything is gathered/scattered in NHWC.
 */
public class NhwcConv2dContractTest {

    // =====================================================================
    // 1. Hand-computed 1-sample case: [1,3,3,1] x [1,3,3,1] all-ones -> sum
    // =====================================================================

    @Test
    void testSingleSampleFullKernelSum() {
        // Input [1,3,3,1] (NHWC) with unique values 1..9
        double[] xData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        RereDiffTensor x = new RereDiffTensor(xData, 1, 3, 3, 1);

        // Weight [1,3,3,1] all ones — sums the full 3x3 window
        double[] wData = new double[9];
        java.util.Arrays.fill(wData, 1.0);
        RereDiffTensor w = new RereDiffTensor(wData, 1, 3, 3, 1);

        // Bias 0
        RereDiffTensor b = new RereDiffTensor(new double[]{0.0}, 1);

        // stride 1, pad 0, dilation 1 → outH = outW = 1
        IDiffTensor out = x.conv2d(w, b, 1, 0, 1);

        // Output shape [N, outH, outW, M] = [1,1,1,1]
        assertArrayEquals(new int[]{1, 1, 1, 1}, out.shape(),
            "NHWC output must be [N,outH,outW,M]");

        // Output value = sum of all 9 elements = 45
        assertEquals(45.0, out.sum().item(), 1e-5,
            "full-kernel all-ones conv must equal the 9-element sum");

        // exportShape is the 6D NHWC tuple {N, H, W, C, outH, outW}
        assertArrayEquals(new int[]{1, 3, 3, 1, 1, 1},
            ((RereDiffTensor) out).exportShape(),
            "exportShape must be {N,H,W,C,outH,outW}");
    }

    // =====================================================================
    // 2. [1,4,4,2] channel separation: weight taps per channel distinct
    // =====================================================================

    @Test
    void testChannelSeparationAndTapOrder() {
        // Input [1,4,4,2]: value at (h,w,c) = (h*4+w)*2 + c + 1
        // → ch0 plane = 1,3,5,...,31 ; ch1 plane = 2,4,6,...,32 (NHWC interleaved)
        double[] xData = new double[32];
        for (int i = 0; i < 32; i++) xData[i] = i + 1;
        RereDiffTensor x = new RereDiffTensor(xData, 1, 4, 4, 2);

        // Weight [M=1, kH=2, kW=2, C=2], flat order (kh,kw,c):
        //   (0,0,c0)=1  (0,0,c1)=10
        //   (0,1,c0)=2  (0,1,c1)=20
        //   (1,0,c0)=4  (1,0,c1)=40
        //   (1,1,c0)=8  (1,1,c1)=80
        // Every (kh,kw,c) tap is distinct → both channel order and tap order are pinned.
        double[] wData = {1, 10, 2, 20, 4, 40, 8, 80};
        RereDiffTensor w = new RereDiffTensor(wData, 1, 2, 2, 2);

        // stride 2, pad 0 → out [1,2,2,1]
        IDiffTensor out = x.conv2d(w, null, 2, 0, 1);
        assertArrayEquals(new int[]{1, 2, 2, 1}, out.shape(),
            "NHWC output must be [N,outH,outW,M] with M=1");

        // Hand-computed expected values (see tap table above):
        //   (0,0): 1*1+2*10 + 3*2+4*20 + 9*4+10*40 + 11*8+12*80     = 21+86+436+1048   = 1591
        //   (0,1): 5*1+6*10 + 7*2+8*20 + 13*4+14*40 + 15*8+16*80    = 65+174+612+1400  = 2251
        //   (1,0): 17*1+18*10 + 19*2+20*20 + 25*4+26*40 + 27*8+28*80 = 197+438+1140+2456 = 4231
        //   (1,1): 21*1+22*10 + 23*2+24*20 + 29*4+30*40 + 31*8+32*80 = 241+526+1316+2808 = 4891
        float[] y = out.toFloatArray();
        assertEquals(4, y.length, "output element count");
        assertEquals(1591.0f, y[0], 1e-3, "out[0,0]");
        assertEquals(2251.0f, y[1], 1e-3, "out[0,1]");
        assertEquals(4231.0f, y[2], 1e-3, "out[1,0]");
        assertEquals(4891.0f, y[3], 1e-3, "out[1,1]");
    }

    /**
     * Channel isolation variant: ch0-only weight must see only the ch0 plane.
     */
    @Test
    void testChannelIsolation() {
        // ch0 plane = 10,20,...,160 ; ch1 plane = 1000,2000,... (huge, would corrupt
        // the result if the channel axis were misread)
        double[] xData = new double[32];
        for (int i = 0; i < 32; i++) {
            xData[i] = (i % 2 == 0) ? ((i / 2) + 1) * 10.0 : 100000.0;
        }
        RereDiffTensor x = new RereDiffTensor(xData, 1, 4, 4, 2);

        // Weight [1,3,3,2] taps ONLY channel 0 (all ones), channel 1 = 0
        double[] wData = new double[18];
        for (int t = 0; t < 9; t++) wData[t * 2] = 1.0;      // (kh,kw,c=0)
        // wData[t*2+1] = 0 (c=1 taps)
        RereDiffTensor w = new RereDiffTensor(wData, 1, 3, 3, 2);

        IDiffTensor out = x.conv2d(w, null, 1, 0, 1);
        assertArrayEquals(new int[]{1, 2, 2, 1}, out.shape());

        // out(oh,ow) = sum of ch0 plane in the 3x3 window (ch1 must contribute 0)
        // ch0 value at p=(h,w): ((h*4+w)+1)*10
        float[] y = out.toFloatArray();
        double[][] ch0 = new double[4][4];
        for (int h = 0; h < 4; h++)
            for (int ww = 0; ww < 4; ww++)
                ch0[h][ww] = (h * 4 + ww + 1) * 10.0;
        for (int oh = 0; oh < 2; oh++) {
            for (int ow = 0; ow < 2; ow++) {
                double expect = 0;
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++)
                        expect += ch0[oh + kh][ow + kw];
                assertEquals(expect, y[oh * 2 + ow], 1e-3,
                    "out[" + oh + "," + ow + "] must see ONLY channel 0");
            }
        }
    }

    // =====================================================================
    // 3. Numerical gradient check (finite differences vs analytic backward)
    // =====================================================================

    @Test
    void testNumericalGradientSmallRandom() {
        double eps = 1e-3; // f32 precision requires larger epsilon
        Random rng = new Random(42);

        // Input [1,3,3,2], weight [2,2,2,2] (M=2,kH=2,kW=2,C=2), bias [2]
        int[] xShape = {1, 3, 3, 2};
        int[] wShape = {2, 2, 2, 2};
        double[] xBase = new double[18];
        double[] wBase = new double[16];
        for (int i = 0; i < xBase.length; i++) xBase[i] = rng.nextFloat() - 0.5f;
        for (int i = 0; i < wBase.length; i++) wBase[i] = rng.nextFloat() - 0.5f;
        double[] bBase = {0.25, -0.5};

        // Analytic gradients
        RereDiffTensor x = new RereDiffTensor(xBase.clone(), xShape);
        x.setRequiresGrad(true);
        RereDiffTensor w = new RereDiffTensor(wBase.clone(), wShape);
        w.setRequiresGrad(true);
        RereDiffTensor b = new RereDiffTensor(bBase.clone(), 2);
        b.setRequiresGrad(true);

        IDiffTensor out = x.conv2d(w, b, 1, 0, 1);
        assertArrayEquals(new int[]{1, 2, 2, 2}, out.shape(),
            "NHWC output [N,outH,outW,M] = [1,2,2,2]");
        out.sum().backward();

        float[] xGrad = x.gradData();
        float[] wGrad = w.gradData();
        float[] bGrad = b.gradData();

        // Central finite differences: (L(+eps) - L(-eps)) / (2*eps) vs analytic
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "x", 0, eps, xGrad[0]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "x", 7, eps, xGrad[7]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "x", 15, eps, xGrad[15]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "w", 0, eps, wGrad[0]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "w", 9, eps, wGrad[9]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "w", 15, eps, wGrad[15]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "b", 0, eps, bGrad[0]);
        assertCentralDiff(xBase, wBase, bBase, xShape, wShape, "b", 1, eps, bGrad[1]);
    }

    /** Perturbs {@code which} buffer at {@code idx} by ±eps and compares the central difference to {@code analytic}. */
    private static void assertCentralDiff(double[] xBase, double[] wBase, double[] bBase,
                                          int[] xShape, int[] wShape,
                                          String which, int idx, double eps, float analytic) {
        double plus = convSum(perturb(which, xBase, wBase, bBase, idx, +eps), xBase, wBase, bBase,
                              xShape, wShape, which);
        double minus = convSum(perturb(which, xBase, wBase, bBase, idx, -eps), xBase, wBase, bBase,
                               xShape, wShape, which);
        double numeric = (plus - minus) / (2.0 * eps);
        assertEquals(numeric, analytic, 5e-2,
            "numerical gradient mismatch at " + which + "[" + idx + "]");
    }

    private static double[] perturb(String which, double[] xBase, double[] wBase, double[] bBase,
                                    int idx, double delta) {
        double[] base = switch (which) {
            case "x" -> xBase;
            case "w" -> wBase;
            case "b" -> bBase;
            default -> throw new IllegalArgumentException("unknown buffer " + which);
        };
        double[] copy = base.clone();
        copy[idx] += delta;
        return copy;
    }

    /**
     * sum(conv2d(x, w, b)) where exactly one of x/w/b is replaced by a perturbed copy
     * (the {@code which} buffer), the other two come from the base arrays.
     */
    private static double convSum(double[] whichBuf, double[] xBase, double[] wBase, double[] bBase,
                                  int[] xShape, int[] wShape, String which) {
        double[] x = "x".equals(which) ? whichBuf : xBase;
        double[] w = "w".equals(which) ? whichBuf : wBase;
        double[] b = "b".equals(which) ? whichBuf : bBase;
        RereDiffTensor xt = new RereDiffTensor(x.clone(), xShape);
        RereDiffTensor wt = new RereDiffTensor(w.clone(), wShape);
        RereDiffTensor bt = new RereDiffTensor(b.clone(), b.length);
        return xt.conv2d(wt, bt, 1, 0, 1).sum().item();
    }

    // =====================================================================
    // 4. Batched N=2 case
    // =====================================================================

    @Test
    void testBatchedTwoSamples() {
        // Input [2,3,3,1] (NHWC) — batch 0: values 1..9, batch 1: values 10..18
        double[] xData = new double[18];
        for (int i = 0; i < 18; i++) xData[i] = i + 1;
        RereDiffTensor x = new RereDiffTensor(xData, 2, 3, 3, 1);

        // Weight [1,3,3,1] all ones → each batch collapses to its plane sum
        double[] wData = new double[9];
        java.util.Arrays.fill(wData, 1.0);
        RereDiffTensor w = new RereDiffTensor(wData, 1, 3, 3, 1);

        IDiffTensor out = x.conv2d(w, null, 1, 0, 1);
        assertArrayEquals(new int[]{2, 1, 1, 1}, out.shape(),
            "batched NHWC output must be [N,outH,outW,M] = [2,1,1,1]");

        float[] y = out.toFloatArray();
        // sum(batch0) = 1+..+9 = 45 ; sum(batch1) = 10+..+18 = 126
        assertEquals(45.0f, y[0], 1e-4, "batch 0 result");
        assertEquals(126.0f, y[1], 1e-4, "batch 1 result");

        // Backward through the batched case
        RereDiffTensor xb = new RereDiffTensor(xData.clone(), 2, 3, 3, 1);
        xb.setRequiresGrad(true);
        RereDiffTensor wb = new RereDiffTensor(wData.clone(), 1, 3, 3, 1);
        wb.setRequiresGrad(true);
        RereDiffTensor bb = new RereDiffTensor(new double[]{0.0}, 1);
        bb.setRequiresGrad(true);
        xb.conv2d(wb, bb, 1, 0, 1).sum().backward();

        float[] xg = xb.gradData();
        assertEquals(18, xg.length);
        for (float v : xg) assertEquals(1.0f, v, 1e-5,
            "dInput must be 1.0 for every element (each feeds exactly one window)");
        assertEquals(2.0f, bb.gradData()[0], 1e-4,
            "dBias = sum of loss-gradient over NHWC output = one '1' per output element"
                + " (N*outH*outW*M = 2), NOT the sum of output values");
        float[] wg = wb.gradData();
        double wgSum = 0;
        for (float v : wg) wgSum += v;
        assertEquals(171.0, wgSum, 1e-4,
            "dWeight sum = total input sum = 45+126 (each element feeds exactly one window)");
    }

    // =====================================================================
    // 5. Contract guards: OIHW weight / NCHW input must be rejected
    // =====================================================================

    @Test
    void testRejectsNonNhwcShapes() {
        RereDiffTensor xNhwc = new RereDiffTensor(new double[18], 1, 3, 3, 2);

        // OIHW weight [M=2, inC=1, kH=3, kW=3]: wShape[3]=3 != C=2 → reject
        RereDiffTensor wOihw = new RereDiffTensor(new double[18], 2, 1, 3, 3);
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
            () -> xNhwc.conv2d(wOihw, null, 1, 0, 1),
            "OIHW weight must be rejected by the NHWC contract");
        assertTrue(ex.getMessage().contains("[M,kH,kW,C]"),
            "error message must state the NHWC weight contract: " + ex.getMessage());

        // rank-3 input → reject
        RereDiffTensor xRank3 = new RereDiffTensor(new double[18], 3, 3, 2);
        IllegalArgumentException ex2 = assertThrows(IllegalArgumentException.class,
            () -> xRank3.conv2d(new RereDiffTensor(new double[18], 1, 3, 3, 2), null, 1, 0, 1),
            "rank-3 input must be rejected");
        assertTrue(ex2.getMessage().contains("[N,H,W,C]"),
            "error message must state the NHWC input contract: " + ex2.getMessage());
    }

    // =====================================================================
    // helpers
    // =====================================================================
    // (perturb / convSum / assertCentralDiff are defined next to the gradient test)
}
