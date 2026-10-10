package com.yishape.lab.math.signal.wavele;

import com.yishape.lab.math.signal.wavele.WaveletFilters.FilterCoefficients;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * F4a-R1 regression: {@link WaveletFilters} synthesis (reconstruction) taps must be
 * the time-reversed analysis taps, matching the item-47 QMF convention used by
 * {@code WaveletAnalysis.fromLowPassPrototype}. Shipping {@code lowPassRecon = lowPass}
 * (same array reference) broke every orthogonal round-trip.
 */
class WaveletFiltersSynthesisRoundTripTest {

    private static final double PR_TOL = 1e-9;

    private static double[] reverse(double[] f) {
        double[] r = new double[f.length];
        for (int i = 0; i < f.length; i++) {
            r[i] = f[f.length - 1 - i];
        }
        return r;
    }

    /** Periodized conv+downsample, phase matching WaveletAnalysis.convolveAndDownsample. */
    private static double[] convDown(double[] signal, double[] filter) {
        int m = signal.length;
        int L = filter.length;
        int mPad = m + (m & 1);
        double[] x = new double[mPad];
        System.arraycopy(signal, 0, x, 0, m);
        if (mPad != m) {
            x[m] = x[m - 1];
        }
        int outLen = mPad / 2;
        double[] out = new double[outLen];
        for (int i = 0; i < outLen; i++) {
            double sum = 0;
            for (int j = 0; j < L; j++) {
                sum += filter[j] * x[Math.floorMod(2 * i - j, mPad)];
            }
            out[i] = sum;
        }
        return out;
    }

    /** Upsample-by-2 + circular conv, phase matching WaveletAnalysis.upsampleAndConvolve. */
    private static double[] upConv(double[] signal, double[] filter) {
        int k = signal.length;
        int L = filter.length;
        int n = k * 2;
        double[] up = new double[n];
        for (int i = 0; i < k; i++) {
            up[2 * i] = signal[i];
        }
        int phase = L - 1;
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double sum = 0;
            for (int j = 0; j < L; j++) {
                sum += filter[j] * up[Math.floorMod(i + phase - j, n)];
            }
            out[i] = sum;
        }
        return out;
    }

    private static double[] roundTrip(double[] x, FilterCoefficients c) {
        double[] a = convDown(x, c.lowPass);
        double[] d = convDown(x, c.highPass);
        double[] ya = upConv(a, c.lowPassRecon);
        double[] yd = upConv(d, c.highPassRecon);
        double[] y = new double[x.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = ya[i] + yd[i];
        }
        return y;
    }

    private static double[] testSignal(int n) {
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = Math.sin(2 * Math.PI * i / 8.0) + 0.3 * Math.cos(2 * Math.PI * i / 3.0);
        }
        return x;
    }

    private static void assertPerfectReconstruction(FilterCoefficients c, double[] x) {
        double[] rec = roundTrip(x, c);
        assertEquals(x.length, rec.length, c.name + ": reconstructed length must equal n");
        for (int i = 0; i < x.length; i++) {
            assertEquals(x[i], rec[i], PR_TOL, c.name + ": sample " + i);
        }
    }

    @Test
    void haarReconFiltersAreTimeReversedAnalysis() {
        FilterCoefficients c = WaveletFilters.getHaarCoefficients();
        assertArrayEquals(reverse(c.lowPass), c.lowPassRecon, "haar lowPassRecon");
        assertArrayEquals(reverse(c.highPass), c.highPassRecon, "haar highPassRecon");
        // must be a fresh array — sharing the analysis reference aliases in-place edits
        assertFalse(c.lowPassRecon == c.lowPass, "haar lowPassRecon must not alias lowPass");
        assertFalse(c.highPassRecon == c.highPass, "haar highPassRecon must not alias highPass");
    }

    @Test
    void daubechiesReconFiltersAreTimeReversedAnalysis() {
        for (int order = 1; order <= 6; order++) {
            FilterCoefficients c = WaveletFilters.getDaubechiesCoefficients(order);
            assertArrayEquals(reverse(c.lowPass), c.lowPassRecon, "db" + order + " lowPassRecon");
            assertArrayEquals(reverse(c.highPass), c.highPassRecon, "db" + order + " highPassRecon");
            assertFalse(c.lowPassRecon == c.lowPass, "db" + order + " lowPassRecon must not alias lowPass");
        }
    }

    @Test
    void symletsReconFiltersAreTimeReversedAnalysis() {
        for (int order : new int[]{2, 4, 6}) {
            FilterCoefficients c = WaveletFilters.getSymletsCoefficients(order);
            assertArrayEquals(reverse(c.lowPass), c.lowPassRecon, "sym" + order + " lowPassRecon");
            assertArrayEquals(reverse(c.highPass), c.highPassRecon, "sym" + order + " highPassRecon");
        }
    }

    @Test
    void biorthogonalRoundTripReconstructsToMachinePrecision() {
        // True biorthogonal PR: recon taps are the published synthesis tables,
        // NOT timeReverse(analysis). Time-reversal is only correct for orthogonal banks.
        for (int n : new int[]{64, 100, 128}) {
            double[] x = testSignal(n);
            for (int order = 1; order <= 6; order++) {
                assertPerfectReconstruction(WaveletFilters.getBiorthogonalCoefficients(order), x);
            }
            for (int order = 1; order <= 6; order++) {
                assertPerfectReconstruction(WaveletFilters.getReverseBiorthogonalCoefficients(order), x);
            }
        }
    }

    @Test
    void biorthogonalReconFiltersAreNOTTimeReversedAnalysis() {
        // Pin the key property of biorthogonal banks: recon != timeReverse(analysis)
        // for any non-Haar order. Haar (bior1) is the degenerate case where they coincide.
        for (int order = 2; order <= 6; order++) {
            FilterCoefficients c = WaveletFilters.getBiorthogonalCoefficients(order);
            // dec_lo = reverse(hm), rec_lo = h-slice — different arrays by construction
            assertFalse(java.util.Arrays.equals(reverse(c.lowPass), c.lowPassRecon),
                "bior" + order + ": lowPassRecon must NOT be timeReverse(lowPass)");
        }
    }

    @Test
    void orthogonalRoundTripReconstructsToMachinePrecision() {
        for (int n : new int[]{64, 100, 128}) {
            double[] x = testSignal(n);
            assertPerfectReconstruction(WaveletFilters.getHaarCoefficients(), x);
            for (int order = 1; order <= 6; order++) {
                assertPerfectReconstruction(WaveletFilters.getDaubechiesCoefficients(order), x);
            }
            assertPerfectReconstruction(WaveletFilters.getSymletsCoefficients(2), x);
            assertPerfectReconstruction(WaveletFilters.getSymletsCoefficients(4), x);
            for (int order = 1; order <= 5; order++) {
                assertPerfectReconstruction(WaveletFilters.getCoifletsCoefficients(order), x);
            }
        }
    }

    @Test
    void shippedReconMatchesExplicitTimeReversal() {
        // Pin the exact property for ORTHOGONAL families: the shipped recon taps
        // ARE reverse(analysis), so any consumer doing its own time-reversal on top
        // would double-reverse and break. Consumers should convolve recon taps as-is.
        // Biorthogonal families use true duals and are tested separately.
        for (FilterCoefficients c : new FilterCoefficients[]{
                WaveletFilters.getHaarCoefficients(),
                WaveletFilters.getDaubechiesCoefficients(3),
                WaveletFilters.getDaubechiesCoefficients(4),
                WaveletFilters.getSymletsCoefficients(4),
                WaveletFilters.getCoifletsCoefficients(1),
                WaveletFilters.getCoifletsCoefficients(2),
                WaveletFilters.getCoifletsCoefficients(3)}) {
            assertArrayEquals(reverse(c.lowPass), c.lowPassRecon, c.name + " lowPassRecon");
            assertArrayEquals(reverse(c.highPass), c.highPassRecon, c.name + " highPassRecon");
        }
    }
}
