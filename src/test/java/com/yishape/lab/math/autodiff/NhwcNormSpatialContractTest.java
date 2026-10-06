package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * NHWC contract for the norm / spatial autodiff ops: rank-4 tensors are
 * [N, H, W, C], the channel axis is the LAST dim (s[rank-1]), and a channel-c
 * element lives at base + ((n*H+h)*W+w)*C + c. The ops must compute natively in
 * NHWC with no layout conversion inside.
 *
 * Covers:
 * <ul>
 *   <li>instanceNorm rank-4 [2,2,3,2] with per-channel offset data —
 *       channel-axis isolation (normalizing channel 0 must not read channel 1)</li>
 *   <li>groupNorm same shape/numGroups — group view reads channel-last elements</li>
 *   <li>dropout2d mask axis: one mask entry per (batch, channel); a dropped
 *       channel is zero across ALL its spatial cells, kept channels are untouched</li>
 *   <li>interpolate nearest 2x — output shape and per-cell nearest mapping</li>
 *   <li>gridSample identity grid on unique per-cell values returns them at the
 *       right NHWC cells</li>
 * </ul>
 */
public class NhwcNormSpatialContractTest {

    // Shared fixture: [N=2, H=2, W=3, C=2] = 24 elements.
    // Channel 0 is a per-sample constant (7.0) — if any code path reads channel-1
    // values while normalizing channel 0 (NCHW-plane style mixing), channel 0 can
    // no longer come out at exactly beta. Channel 1 carries a strictly varying
    // offset pattern so its expected output is reproducible independently.
    private static final int N = 2, H = 2, W = 3, C = 2;
    private static final int SPATIAL = H * W;

    private static double[] offsetData() {
        double[] d = new double[N * H * W * C];
        for (int n = 0; n < N; n++)
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    int base = ((n * H + h) * W + w) * C;
                    d[base] = 7.0;                                  // ch0: constant per sample
                    d[base + 1] = 100.0 + n * 10 + h * 3 + w;       // ch1: offset pattern
                }
        return d;
    }

    // ==================== instanceNorm ====================

    @Test
    void instanceNormChannelAxisIsolation() {
        double[] data = offsetData();
        IDiffTensor x = AD.leafTensor(data, N, H, W, C);
        IDiffTensor gamma = AD.leafTensor(new double[]{2.0, 3.0}, C);
        IDiffTensor beta = AD.leafTensor(new double[]{0.5, -0.5}, C);

        IDiffTensor y = x.instanceNorm(gamma, beta, 1e-5f);
        assertArrayEquals(new int[]{N, H, W, C}, y.shape());
        float[] yd = y.toFloatArray();

        // Channel 0 is constant → centered is exactly 0 → output = beta[0] exactly.
        // Any cross-channel read would pull channel-1 values into the mean and break this.
        for (int i = 0; i < N * SPATIAL; i++) {
            assertEquals(0.5f, yd[i * C], 0f,
                "instanceNorm ch0 cell " + i + " must be exactly beta[0] (constant channel)");
        }

        // Channel 1: recompute the per-sample normalization independently (double)
        // from channel-1 values only, and compare with the NHWC-indexed outputs.
        for (int n = 0; n < N; n++) {
            double sum = 0;
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++)
                    sum += data[((n * H + h) * W + w) * C + 1];
            double mean = sum / SPATIAL;
            double var = 0;
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    double d = data[((n * H + h) * W + w) * C + 1] - mean;
                    var += d * d;
                }
            double sigma = Math.sqrt(var / SPATIAL + 1e-5);
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    double xc = data[((n * H + h) * W + w) * C + 1];
                    double expected = (xc - mean) / sigma * 3.0 - 0.5;  // gamma[1]=3, beta[1]=-0.5
                    int idx = ((n * H + h) * W + w) * C + 1;
                    assertEquals(expected, yd[idx], 1e-3,
                        "instanceNorm ch1[" + n + "," + h + "," + w + "]");
                }
        }
    }

    @Test
    void instanceNormChannel0NeverReadsChannel1() {
        double[] data = offsetData();
        IDiffTensor gamma = AD.leafTensor(new double[]{2.0, 3.0}, C);
        IDiffTensor beta = AD.leafTensor(new double[]{0.5, -0.5}, C);
        float[] y1 = AD.leafTensor(data, N, H, W, C)
            .instanceNorm(gamma, beta, 1e-5f).toFloatArray();

        // Poison channel 1 with garbage — channel-0 outputs must be bit-identical.
        double[] poisoned = data.clone();
        for (int i = 1; i < poisoned.length; i += 2) poisoned[i] = -1.0e9;
        float[] y2 = AD.leafTensor(poisoned, N, H, W, C)
            .instanceNorm(gamma, beta, 1e-5f).toFloatArray();

        for (int i = 0; i < N * SPATIAL; i++) {
            assertEquals(y1[i * C], y2[i * C], 0f,
                "instanceNorm ch0 must be independent of ch1 values");
        }
    }

    // ==================== groupNorm ====================

    @Test
    void groupNormChannelAxisIsolation() {
        // numGroups = C → each group is exactly one channel: group stats must be
        // computed from channel-last elements of that channel only.
        double[] data = offsetData();
        IDiffTensor x = AD.leafTensor(data, N, H, W, C);
        IDiffTensor gamma = AD.leafTensor(new double[]{2.0, 3.0}, C);
        IDiffTensor beta = AD.leafTensor(new double[]{0.5, -0.5}, C);

        IDiffTensor y = x.groupNorm(2, gamma, beta, 1e-5f);
        assertArrayEquals(new int[]{N, H, W, C}, y.shape());
        float[] yd = y.toFloatArray();

        // Constant channel 0 → x̂ = 0 → output = beta[0] exactly (any leak of
        // channel-1 values into the group would destroy the zero mean).
        for (int i = 0; i < N * SPATIAL; i++) {
            assertEquals(0.5f, yd[i * C], 0f,
                "groupNorm ch0 cell " + i + " must be exactly beta[0]");
        }

        // Channel 1 (its own group): expected = ((x - mean) / sigma) * gamma[1] + beta[1]
        for (int n = 0; n < N; n++) {
            double sum = 0;
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++)
                    sum += data[((n * H + h) * W + w) * C + 1];
            double mean = sum / SPATIAL;
            double var = 0;
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    double d = data[((n * H + h) * W + w) * C + 1] - mean;
                    var += d * d;
                }
            double sigma = Math.sqrt(var / SPATIAL + 1e-5);
            for (int h = 0; h < H; h++)
                for (int w = 0; w < W; w++) {
                    double xc = data[((n * H + h) * W + w) * C + 1];
                    double expected = (xc - mean) / sigma * 3.0 - 0.5;
                    int idx = ((n * H + h) * W + w) * C + 1;
                    assertEquals(expected, yd[idx], 1e-3,
                        "groupNorm ch1[" + n + "," + h + "," + w + "]");
                }
        }
    }

    @Test
    void groupNormChannel0NeverReadsChannel1() {
        double[] data = offsetData();
        IDiffTensor gamma = AD.leafTensor(new double[]{2.0, 3.0}, C);
        IDiffTensor beta = AD.leafTensor(new double[]{0.5, -0.5}, C);
        float[] y1 = AD.leafTensor(data, N, H, W, C)
            .groupNorm(2, gamma, beta, 1e-5f).toFloatArray();

        double[] poisoned = data.clone();
        for (int i = 1; i < poisoned.length; i += 2) poisoned[i] = -1.0e9;
        float[] y2 = AD.leafTensor(poisoned, N, H, W, C)
            .groupNorm(2, gamma, beta, 1e-5f).toFloatArray();

        for (int i = 0; i < N * SPATIAL; i++) {
            assertEquals(y1[i * C], y2[i * C], 0f,
                "groupNorm ch0 must be independent of ch1 values");
        }
    }

    // ==================== dropout2d ====================

    /**
     * dropout2d mask axis (NHWC): one Bernoulli draw per (batch, channel) — mask
     * length = N*C — expanding to EVERY spatial cell of that channel. A dropped
     * channel is zero across all its spatial cells; kept channels are untouched
     * (scaled by 1/(1-p)).
     *
     * The impl draws from an unseeded {@code java.util.Random}, so determinism is
     * obtained structurally: with N*C = 64 masks at p=0.5 the probability that all
     * draws land on the same side is 2^-63 (~1e-19) — negligible — and every
     * assertion below is exact for whatever draw occurred.
     */
    @Test
    void dropout2dMaskIsPerChannelAcrossAllSpatialCells() {
        final int n = 8, h = 2, w = 2, c = 8;   // 64 masks, 4 spatial cells each
        final int spatial = h * w;
        double[] data = new double[n * h * w * c];
        for (int i = 0; i < data.length; i++) data[i] = i + 1;   // unique positive cells

        IDiffTensor x = AD.leafTensor(data, n, h, w, c);
        RereDiffTensor y = (RereDiffTensor) x.dropout2d(0.5f);

        assertArrayEquals(new int[]{n, h, w, c}, y.shape(), "dropout2d must keep NHWC shape");

        // Mask axis check: exactly one entry per (batch, channel) — not per row,
        // not per plane: length must be N*C, NOT N*C*H or total element count.
        float[] mask = y.dropoutMask;
        assertNotNull(mask, "dropout2d must expose its mask");
        assertEquals(n * c, mask.length,
            "dropout2d mask must have one entry per (batch, channel)");

        float[] yd = y.toFloatArray();
        float scale = 2.0f; // 1 / (1 - 0.5)
        int dropped = 0, kept = 0;
        for (int ni = 0; ni < n; ni++) {
            for (int ci = 0; ci < c; ci++) {
                float m = mask[ni * c + ci];
                assertTrue(m == 0f || m == scale,
                    "mask entry must be 0 or 1/(1-p), got " + m);
                if (m == 0f) dropped++; else kept++;
                // Every spatial cell of this channel follows the SAME mask decision.
                for (int sp = 0; sp < spatial; sp++) {
                    int idx = (ni * spatial + sp) * c + ci;
                    float expected = (float) data[idx] * m;
                    assertEquals(expected, yd[idx], 0f,
                        "cell (" + ni + "," + sp + "," + ci + ") must follow its channel mask");
                    if (m == 0f) {
                        assertEquals(0f, yd[idx], 0f,
                            "dropped channel must be zero across ALL its spatial cells");
                    }
                }
            }
        }
        assertTrue(dropped >= 1, "at least one channel must be dropped (p=0.5, 64 masks)");
        assertTrue(kept >= 1, "at least one channel must be kept untouched (p=0.5, 64 masks)");
    }

    // ==================== interpolate ====================

    @Test
    void interpolateNearest2xShapeAndCells() {
        // NHWC [1,2,2,2] with unique values per (h,w,c) → nearest 2x → [1,4,4,2]
        double[] data = new double[1 * 2 * 2 * 2];
        for (int i = 0; i < data.length; i++) data[i] = i + 1;   // 1..8
        IDiffTensor x = AD.leafTensor(data, 1, 2, 2, 2);
        IDiffTensor y = x.interpolate(2.0f, "nearest");
        assertArrayEquals(new int[]{1, 4, 4, 2}, y.shape());
        float[] yd = y.toFloatArray();

        // nearest coordinate mapping for scale=2: src = (oh + 0.5)/2 - 0.5, rounded
        // and clamped → out row/col 0,1 → src 0; out row/col 2,3 → src 1.
        int[] src = {0, 0, 1, 1};
        for (int oh = 0; oh < 4; oh++) {
            for (int ow = 0; ow < 4; ow++) {
                for (int cc = 0; cc < 2; cc++) {
                    float expected = (float) data[((src[oh] * 2) + src[ow]) * 2 + cc];
                    int idx = ((0 * 4 + oh) * 4 + ow) * 2 + cc;   // NHWC output cell
                    assertEquals(expected, yd[idx], 0f,
                        "nearest cell (" + oh + "," + ow + "," + cc + ")");
                }
            }
        }
    }

    // ==================== gridSample ====================

    @Test
    void gridSampleIdentityGridReturnsCellsAtRightPositions() {
        // NHWC [1,2,3,2] with a unique value in EVERY (h, w, c) cell.
        final int h = 2, w = 3, c = 2;
        double[] data = new double[1 * h * w * c];
        for (int hh = 0; hh < h; hh++)
            for (int ww = 0; ww < w; ww++)
                for (int cc = 0; cc < c; cc++)
                    data[(hh * w + ww) * c + cc] = 100 + hh * 20 + ww * 4 + cc;

        IDiffTensor img = AD.leafTensor(data, 1, h, w, c);

        // Identity grid for a 2x3 output under px = (gx+1)/2*(W-1), py = (gy+1)/2*(H-1):
        //   gx maps column w → gx = w - 1 ∈ {-1, 0, 1}; gy maps row h → gy = 2h - 1 ∈ {-1, 1}.
        IDiffTensor grid = AD.constantTensor(new double[]{
            -1, -1,   0, -1,   1, -1,
            -1,  1,   0,  1,   1,  1
        }, 1, h, w, 2);

        IDiffTensor out = img.gridSample(grid, "bilinear", "border");
        assertArrayEquals(new int[]{1, h, w, c}, out.shape(),
            "gridSample output must be [N,outH,outW,C] (NHWC)");
        float[] od = out.toFloatArray();

        // Exact-corner bilinear (weights are exactly 1/0) must return each unique
        // input cell at the matching NHWC output position — any channel-last /
        // channel-first mismatch moves a different value into the cell.
        for (int oh = 0; oh < h; oh++) {
            for (int ow = 0; ow < w; ow++) {
                for (int cc = 0; cc < c; cc++) {
                    float expected = (float) data[(oh * w + ow) * c + cc];
                    int idx = (oh * w + ow) * c + cc;   // NHWC output cell (N=1)
                    assertEquals(expected, od[idx], 0f,
                        "identity cell (" + oh + "," + ow + "," + cc + ")");
                }
            }
        }
    }
}
