package com.yishape.lab.math.signal.wavele;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link WaveletAnalysis}.
 */
class WaveletAnalysisTest {

    /** Perfect-reconstruction tolerance: the periodized orthogonal QMF bank is exact. */
    private static final double PR_TOL = 1e-10;

    // ==================== DWT ====================

    @Test
    void dwt_haar_basic() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, 2, 0);
        assertNotNull(coeffs);
        assertNotNull(coeffs.approximation);
        assertNotNull(coeffs.details);
        assertEquals(2, coeffs.levels);
    }

    @Test
    void dwt_invalidLevels_throws() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4});
        assertThrows(IllegalArgumentException.class,
            () -> WaveletAnalysis.discreteWaveletTransform(
                signal, WaveletAnalysis.WaveletType.HAAR, 0, 0));
    }

    /**
     * Pins the filter-bank convention against a reference implementation written here:
     * analysis is circular convolution with the dec_lo taps at even time indices
     * (y[k] = Σ_j h[j]·x[(2k−j) mod m]), high-pass is the QMF pair
     * g[i] = (−1)^i·h[L−1−i], and the db2 dec_lo taps are the standard ones.
     */
    @Test
    void dwt_db2_coefficients_matchReference() {
        // standard db2 (4-tap) dec_lo — reference values, not taken from production code
        double[] h = {
            0.4829629131445341, 0.8365163037378079,
            0.2241438680420134, -0.1294095225512604
        };
        double[] g = new double[h.length];
        for (int i = 0; i < h.length; i++) {
            g[i] = ((i & 1) == 0 ? 1.0 : -1.0) * h[h.length - 1 - i];
        }
        double[] data = {1.0, -2.0, 3.5, 0.25, -4.0, 2.0, 0.75, 1.5};

        double[] aRef = referenceAnalysis(data, h);
        double[] dRef = referenceAnalysis(data, g);

        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            Linalg.vector(data), WaveletAnalysis.WaveletType.DAUBECHIES, 1, 2.0);

        assertEquals(aRef.length, coeffs.approximation.length());
        assertEquals(dRef.length, coeffs.details[0].length());
        for (int i = 0; i < aRef.length; i++) {
            assertEquals(aRef[i], coeffs.approximation.get(i), 1e-12,
                "approx[" + i + "] must match reference QMF analysis");
        }
        for (int i = 0; i < dRef.length; i++) {
            assertEquals(dRef[i], coeffs.details[0].get(i), 1e-12,
                "detail[" + i + "] must match reference QMF analysis");
        }
    }

    // ==================== IDWT ====================

    /**
     * Perfect reconstruction: recLen == n and max|rec − sig| &lt; 1e-10 for
     * HAAR (n=64, n=100) and DAUBECHIES param=4 (n=256) at levels 2–4.
     * Previously only asserted non-null + size and passed on O(1) garbage.
     */
    @Test
    void idwt_reconstructsSignal() {
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.HAAR, 0, 64, 2);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.HAAR, 0, 64, 4);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.HAAR, 0, 100, 3);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.HAAR, 0, 100, 4);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.DAUBECHIES, 4, 256, 2);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.DAUBECHIES, 4, 256, 3);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.DAUBECHIES, 4, 256, 4);
        assertPerfectRoundTrip(WaveletAnalysis.WaveletType.DAUBECHIES, 2, 256, 4);
    }

    /**
     * Impulse / step / pseudo-random signals, odd and even n, levels 1..20 —
     * the regime that previously produced O(1) reconstruction garbage and length drift.
     */
    @Test
    void idwt_perfectReconstruction_sweep() {
        int[] lengths = {7, 8, 15, 16, 31, 32, 63, 64, 100, 101, 255, 256, 1000, 1001};
        int[] levels = {1, 2, 3, 4, 5, 10, 20};
        WaveletAnalysis.WaveletType[] types = {
            WaveletAnalysis.WaveletType.HAAR,
            WaveletAnalysis.WaveletType.DAUBECHIES
        };
        double[] params = {0, 4};
        for (int t = 0; t < types.length; t++) {
            for (int n : lengths) {
                double[][] signals = {
                    impulse(n), step(n), pseudoRandom(n)
                };
                for (double[] data : signals) {
                    for (int lv : levels) {
                        IVector<Double> sig = Linalg.vector(data);
                        WaveletCoefficients c = WaveletAnalysis.discreteWaveletTransform(
                            sig, types[t], lv, params[t]);
                        IVector<Double> rec = WaveletAnalysis.inverseDiscreteWaveletTransform(
                            c, types[t], params[t]);
                        assertEquals(n, rec.length(),
                            "recLen must equal n (" + types[t] + " n=" + n + " lv=" + lv + ")");
                        double maxErr = 0;
                        for (int i = 0; i < n; i++) {
                            maxErr = Math.max(maxErr, Math.abs(rec.get(i) - data[i]));
                        }
                        assertTrue(maxErr < PR_TOL,
                            "PR broken (" + types[t] + " n=" + n + " lv=" + lv + "): maxErr=" + maxErr);
                    }
                }
            }
        }
    }

    /**
     * The four former silent-Haar-fallback types must either work or warn (§1).
     * Decision recorded in production: no verified DWT bank exists for
     * COIFLETS/BIORTHOGONAL/MORLET/GAUSSIAN here, so they warn and fall back to HAAR.
     * Assert both the warn and that the fallback bank still reconstructs exactly.
     */
    @Test
    void dwt_fallbackTypes_warnAndReconstruct() {
        WaveletAnalysis.WaveletType[] fallbacks = {
            WaveletAnalysis.WaveletType.COIFLETS,
            WaveletAnalysis.WaveletType.BIORTHOGONAL,
            WaveletAnalysis.WaveletType.MORLET,
            WaveletAnalysis.WaveletType.GAUSSIAN
        };
        double[] data = pseudoRandom(64);
        IVector<Double> sig = Linalg.vector(data);

        PrintStream originalErr = System.err;
        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        try {
            System.setErr(new PrintStream(captured, true, StandardCharsets.UTF_8));
            for (WaveletAnalysis.WaveletType type : fallbacks) {
                WaveletCoefficients c = WaveletAnalysis.discreteWaveletTransform(sig, type, 3, 0);
                IVector<Double> rec = WaveletAnalysis.inverseDiscreteWaveletTransform(c, type, 0);
                assertEquals(data.length, rec.length(),
                    type + ": fallback bank must preserve length");
                double maxErr = 0;
                for (int i = 0; i < data.length; i++) {
                    maxErr = Math.max(maxErr, Math.abs(rec.get(i) - data[i]));
                }
                assertTrue(maxErr < PR_TOL,
                    type + ": Haar fallback must still be a PR bank, maxErr=" + maxErr);
            }
        } finally {
            System.setErr(originalErr);
        }
        String logged = captured.toString(StandardCharsets.UTF_8);
        for (WaveletAnalysis.WaveletType type : fallbacks) {
            assertTrue(logged.contains("falling back to HAAR") && logged.contains(type.name()),
                "§1: silent fallback forbidden — expected warn naming " + type
                + ", captured log:\n" + logged);
            assertTrue(logged.contains(type.name()),
                "warn must name the actual wavelet type, not a generic message");
        }
    }

    /**
     * Denoising with threshold 0 must be the identity: the DWT→IDWT path through
     * thresholding is the same perfect-reconstruction bank.
     */
    @Test
    void denoising_zeroThreshold_isIdentity() {
        double[] data = pseudoRandom(100);
        IVector<Double> sig = Linalg.vector(data);
        IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
            sig, WaveletAnalysis.WaveletType.DAUBECHIES, 3, 0.0, 4.0);
        assertEquals(data.length, denoised.length());
        for (int i = 0; i < data.length; i++) {
            assertEquals(data[i], denoised.get(i), PR_TOL,
                "threshold=0 denoising must reproduce the signal exactly");
        }
    }

    // ==================== helpers ====================

    /** Independent reference for one analysis level: circular conv at even indices. */
    private static double[] referenceAnalysis(double[] x, double[] filt) {
        int m = x.length;
        int mPad = m + (m & 1);
        double[] xp = new double[mPad];
        System.arraycopy(x, 0, xp, 0, m);
        if (mPad != m) {
            xp[m] = xp[m - 1];
        }
        int k = mPad / 2;
        double[] out = new double[k];
        for (int i = 0; i < k; i++) {
            double sum = 0;
            for (int j = 0; j < filt.length; j++) {
                sum += filt[j] * xp[Math.floorMod(2 * i - j, mPad)];
            }
            out[i] = sum;
        }
        return out;
    }

    private static void assertPerfectRoundTrip(WaveletAnalysis.WaveletType type, double param,
                                               int n, int levels) {
        double[] data = pseudoRandom(n);
        IVector<Double> sig = Linalg.vector(data);
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(sig, type, levels, param);
        IVector<Double> rec = WaveletAnalysis.inverseDiscreteWaveletTransform(coeffs, type, param);
        assertNotNull(rec);
        assertEquals(n, rec.length(), "recLen must equal n (" + type + " n=" + n + " lv=" + levels + ")");
        double maxErr = 0;
        for (int i = 0; i < n; i++) {
            maxErr = Math.max(maxErr, Math.abs(rec.get(i) - data[i]));
        }
        assertTrue(maxErr < PR_TOL,
            "max|rec-sig| must be < 1e-10 (" + type + " n=" + n + " lv=" + levels + "), was " + maxErr);
    }

    private static double[] impulse(int n) {
        double[] d = new double[n];
        d[n / 2] = 1.0;
        return d;
    }

    private static double[] step(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = i < n / 2 ? 0.0 : 1.0;
        }
        return d;
    }

    /** Deterministic pseudo-random signal (no RNG seeding flakiness). */
    private static double[] pseudoRandom(int n) {
        double[] d = new double[n];
        long state = 0x9E3779B97F4A7C15L ^ n;
        for (int i = 0; i < n; i++) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            d[i] = Math.sin(0.3 * i) + 0.01 * i + 0.001 * ((state >>> 11) % 1000 - 500);
        }
        return d;
    }

    // ==================== Denoising ====================

    @Test
    void denoising_reducesNoise() {
        IVector<Double> noisy = Linalg.vector(new double[]{
            1.1, 0.9, 2.1, 1.9, 3.05, 2.95, 4.1, 3.9
        });
        IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
            noisy, WaveletAnalysis.WaveletType.HAAR, 1, 0.5, 0);
        assertNotNull(denoised);
        assertEquals(noisy.size(), denoised.size());
    }

    // ==================== Compression ====================

    @Test
    void compression() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        IVector<Double> compressed = WaveletAnalysis.waveletCompression(
            signal, WaveletAnalysis.WaveletType.HAAR, 2, 0.5, 0);
        assertNotNull(compressed);
        assertEquals(signal.size(), compressed.size());
    }

    // ==================== Energy Analysis ====================

    @Test
    void energyAnalysis() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, 2, 0);
        IVector<Double> energy = WaveletAnalysis.waveletEnergyAnalysis(coeffs);
        assertNotNull(energy);
        assertTrue(energy.size() > 0);
    }

    // ==================== Feature Extraction ====================

    @Test
    void featureExtraction() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, 2, 0);
        IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(coeffs);
        assertNotNull(features);
        assertTrue(features.size() > 0);
    }

    // ==================== CWT ====================

    @Test
    void cwt_smallSignal() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        IVector<Double> scales = Linalg.vector(new double[]{1, 2, 4});
        IMatrix<Double> cwt = WaveletAnalysis.continuousWaveletTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, scales, 0);
        assertNotNull(cwt);
        assertTrue(cwt.rows() > 0);
    }

    @Test
    void cwt_largeSignal() {
        // >= 256 triggers FFT path
        double[] data = new double[256];
        for (int i = 0; i < 256; i++) data[i] = Math.sin(2 * Math.PI * i / 64);
        IVector<Double> signal = Linalg.vector(data);
        IVector<Double> scales = Linalg.vector(new double[]{1, 2, 4, 8});
        IMatrix<Double> cwt = WaveletAnalysis.continuousWaveletTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, scales, 0);
        assertNotNull(cwt);
        assertEquals(4, cwt.rows());
    }

    // ==================== Wavelet Packet ====================

    @Test
    void waveletPacketTransform() {
        IVector<Double> signal = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8});
        WaveletAnalysis.WaveletPacketTree tree = WaveletAnalysis.waveletPacketTransform(
            signal, WaveletAnalysis.WaveletType.HAAR, 2, 0);
        assertNotNull(tree);
        assertNotNull(tree.root);
    }

    // ==================== WaveletType enum ====================

    @Test
    void waveletType_allValues() {
        assertEquals(7, WaveletAnalysis.WaveletType.values().length);
    }
}
