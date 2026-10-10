package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.timeseries.TimeSeriesDecomposition.DecompositionModel;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link TimeSeriesDecomposition}.
 */
class TimeSeriesDecompositionTest {

    private static IVector<Double> seasonalData(int period, int cycles) {
        int n = period * cycles;
        double[] data = new double[n];
        for (int i = 0; i < n; i++) {
            data[i] = 10 + 5 * Math.sin(2 * Math.PI * i / period) + i * 0.1;
        }
        return Linalg.vector(data);
    }

    // ==================== Classical Decomposition ====================

    @Test
    void classicalDecomposition_additive() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.classicalDecomposition(
            data, 12, DecompositionModel.ADDITIVE);
        assertNotNull(result);
        assertNotNull(result.trend);
        assertNotNull(result.seasonal);
        assertNotNull(result.residual);
        assertEquals(data.size(), result.trend.size());
        assertEquals(data.size(), result.seasonal.size());
        assertEquals(data.size(), result.residual.size());
    }

    @Test
    void classicalDecomposition_multiplicative() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.classicalDecomposition(
            data, 12, DecompositionModel.MULTIPLICATIVE);
        assertNotNull(result);
        assertEquals(DecompositionModel.MULTIPLICATIVE, result.model);
    }

    @Test
    void classicalDecomposition_periodTooLarge_throws() {
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3});
        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.classicalDecomposition(
                data, 5, DecompositionModel.ADDITIVE));
    }

    // ==================== STL Decomposition ====================

    @Test
    void stlDecomposition() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.stlDecomposition(
            data, 12, 7, 15);
        assertNotNull(result);
        assertNotNull(result.trend);
        assertNotNull(result.seasonal);
        assertNotNull(result.residual);
    }

    @Test
    void stlDecomposition_periodTooLarge_throws() {
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3});
        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.stlDecomposition(data, 5, 7, 15));
    }

    // ==================== X13 Decomposition ====================

    @Test
    void x13Decomposition() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.x13Decomposition(data, 12);
        assertNotNull(result);
        assertNotNull(result.trend);
    }

    @Test
    void x13Decomposition_periodTooLarge_throws() {
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3});
        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.x13Decomposition(data, 5));
    }

    // ==================== Wavelet Decomposition ====================

    /**
     * Strengthened from non-null/trend-only checks. The old implementation never read
     * the {@code wavelet} name and returned the input as "trend" (trendStrength ≡ 0,
     * residual forced to −seasonal). Requires: trend ≠ data, trendStrength > 0,
     * residualStrength not bit-equal seasonalStrength.
     */
    @Test
    void waveletDecomposition() {
        IVector<Double> data = seasonalData(8, 4);
        DecompositionResult result = TimeSeriesDecomposition.waveletDecomposition(
            data, "haar", 3);
        assertNotNull(result);
        assertNotNull(result.trend);
        assertNotNull(result.seasonal);
        assertNotNull(result.residual);
        assertEquals(data.size(), result.trend.size());
        assertEquals(data.size(), result.seasonal.size());
        assertEquals(data.size(), result.residual.size());

        // #60b: trend must NOT be a copy of the input
        double maxTrendDiff = 0;
        for (int i = 0; i < data.size(); i++) {
            maxTrendDiff = Math.max(maxTrendDiff,
                Math.abs(result.trend.get(i) - data.get(i)));
        }
        assertTrue(maxTrendDiff > 0,
            "trend must differ from data (old bug: trend == input). maxDiff=" + maxTrendDiff);

        // #60b: trendStrength must be positive (old bug: trendStrength ≡ 0.0)
        assertTrue(result.trendStrength > 0.0,
            "trendStrength must be > 0, was " + result.trendStrength);

        // #60b: residual must not be forced to -seasonal
        assertTrue(Double.compare(result.residualStrength, result.seasonalStrength) != 0,
            "residualStrength must not be bit-equal to seasonalStrength (old bug: residual = -seasonal). "
            + "resid=" + result.residualStrength + " seas=" + result.seasonalStrength);
    }

    /**
     * #60a: the wavelet name must actually change the decomposition. Previously
     * "db4"/"haar"/"NOT_A_WAVELET" were bit-identical because the String was never read.
     */
    @Test
    void waveletDecomposition_nameChangesResult() {
        IVector<Double> data = seasonalData(8, 4);
        DecompositionResult haar = TimeSeriesDecomposition.waveletDecomposition(data, "haar", 3);
        DecompositionResult db4 = TimeSeriesDecomposition.waveletDecomposition(data, "db4", 3);

        double maxDiff = 0;
        for (int i = 0; i < data.size(); i++) {
            maxDiff = Math.max(maxDiff, Math.abs(haar.trend.get(i) - db4.trend.get(i)));
        }
        assertTrue(maxDiff > 0,
            "\"db4\" and \"haar\" must produce different trends (name was previously ignored). maxDiff=" + maxDiff);
    }

    /**
     * #60a: unknown wavelet names must throw IllegalArgumentException with the
     * offending name in the message — never silently fall back or be ignored.
     */
    @Test
    void waveletDecomposition_unknownName_throws() {
        IVector<Double> data = seasonalData(8, 4);
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.waveletDecomposition(data, "NOT_A_WAVELET", 3));
        assertTrue(ex.getMessage().contains("NOT_A_WAVELET"),
            "IAE must name the offending wavelet: " + ex.getMessage());

        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.waveletDecomposition(data, null, 3));
        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.waveletDecomposition(data, "  ", 3));
        assertThrows(IllegalArgumentException.class,
            () -> TimeSeriesDecomposition.waveletDecomposition(data, "db11", 3));
    }

    /** Accepted names must parse (case-insensitive) and produce a real decomposition. */
    @Test
    void waveletDecomposition_supportedNames_parse() {
        IVector<Double> data = seasonalData(8, 4);
        for (String name : new String[]{"haar", "HAAR", "db1", "db4", "DB4", "db10"}) {
            DecompositionResult r = TimeSeriesDecomposition.waveletDecomposition(data, name, 3);
            assertNotNull(r.trend, name);
            assertEquals(data.size(), r.trend.size(), name);
            assertTrue(r.trendStrength > 0.0, name + ": trendStrength must be > 0");
        }
    }

    /** Output contract: components sum back to the data (additive model). */
    @Test
    void waveletDecomposition_componentsSumToData() {
        IVector<Double> data = seasonalData(8, 4);
        DecompositionResult r = TimeSeriesDecomposition.waveletDecomposition(data, "db4", 3);
        for (int i = 0; i < data.size(); i++) {
            double sum = r.trend.get(i) + r.seasonal.get(i) + r.residual.get(i);
            assertEquals(data.get(i), sum, 1e-10,
                "trend + seasonal + residual must equal data at index " + i);
        }
    }

    // ==================== Result Properties ====================

    @Test
    void result_hasPeriod() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.classicalDecomposition(
            data, 12, DecompositionModel.ADDITIVE);
        assertEquals(12, result.period);
    }

    @Test
    void result_hasOriginal() {
        IVector<Double> data = seasonalData(12, 5);
        DecompositionResult result = TimeSeriesDecomposition.classicalDecomposition(
            data, 12, DecompositionModel.ADDITIVE);
        assertEquals(data.size(), result.original.size());
    }
}
