package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Acceptance tests for defect 52: stationarity &amp; seasonality heuristics were
 * massively false-positive on white noise.
 *
 * <p>Before the fix (200 fixed-seed trials, n=240):
 * <ul>
 *   <li>{@code TimeSeriesUtils.checkStationarity(randn)} returned false 189/200 (94.5%)</li>
 *   <li>{@code TimeSeriesAnalyzer} stationarity returned false 82/200 (41%)</li>
 *   <li>{@code getSeasonalAnalysis(12).hasSeasonality} on white noise was true
 *       200/200 at n=24 and 5/200 at n=240 (variance-of-phase-means / var(data)
 *       has null mean period/n, so a fixed 0.1 cutoff flags every short series)</li>
 * </ul>
 *
 * <p>After the fix both stationarity paths share one ADF implementation and the
 * seasonality test applies a white-noise floor. This class encodes exactly those
 * acceptance criteria.
 */
class StationaritySeasonalityBugfixTest {

    /** Trials per rate measurement. 200 keeps runtime well under 30s. */
    private static final int TRIALS = 200;

    private static final int N = 240;
    private static final int PERIOD = 12;

    // ==================== generators (fixed seed) ====================

    private static double[] whiteNoise(int n, long seed) {
        Random r = new Random(seed);
        double[] x = new double[n];
        // SISD: single-pass stats accumulate
        for (int i = 0; i < n; i++) {
            x[i] = r.nextGaussian();
        }
        return x;
    }

    private static double[] randomWalk(int n, long seed) {
        Random r = new Random(seed);
        double[] x = new double[n];
        double acc = 0.0;
        // SISD: single-pass stats accumulate
        for (int i = 0; i < n; i++) {
            acc += r.nextGaussian();
            x[i] = acc;
        }
        return x;
    }

    /** Deterministic linear trend + Gaussian noise: clearly non-stationary. */
    private static double[] linearTrend(int n, long seed) {
        Random r = new Random(seed);
        double[] x = new double[n];
        // SISD: single-pass stats accumulate
        for (int i = 0; i < n; i++) {
            x[i] = 0.1 * i + r.nextGaussian();
        }
        return x;
    }

    private static double[] pureSine(int n, int period) {
        double[] x = new double[n];
        // SISD: single-pass stats accumulate
        for (int i = 0; i < n; i++) {
            x[i] = Math.sin(2.0 * Math.PI * i / period);
        }
        return x;
    }

    // ==================== helpers ====================

    private static boolean utilsSaysStationary(double[] x) {
        return TimeSeriesUtils.checkStationarity(Linalg.vector(x));
    }

    private static boolean analyzerSaysStationary(double[] x) {
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(Linalg.vector(x), "t");
        Map<String, Object> stats = analyzer.getDataStatistics();
        return Boolean.TRUE.equals(stats.get("isStationary"));
    }

    private static boolean analyzerHasSeasonality(double[] x, int period) {
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(Linalg.vector(x), "t");
        Map<String, Object> result = analyzer.getSeasonalAnalysis(period);
        return Boolean.TRUE.equals(result.get("hasSeasonality"));
    }

    private static double analyzerSeasonalStrength(double[] x, int period) {
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(Linalg.vector(x), "t");
        Map<String, Object> result = analyzer.getSeasonalAnalysis(period);
        Object s = result.get("strength");
        return s instanceof Number ? ((Number) s).doubleValue() : Double.NaN;
    }

    // ==================== stationarity: false positives ====================

    @Test
    void stationarity_utilsWhiteNoiseFalsePositiveRateBelow5Percent() {
        int flagged = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (!utilsSaysStationary(whiteNoise(N, 1000L + s))) {
                flagged++;
            }
        }
        double rate = flagged / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Utils checkStationarity white-noise FP rate " + rate
                        + " (" + flagged + "/" + TRIALS + ") must be < 0.05");
    }

    @Test
    void stationarity_analyzerWhiteNoiseFalsePositiveRateBelow5Percent() {
        int flagged = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (!analyzerSaysStationary(whiteNoise(N, 1000L + s))) {
                flagged++;
            }
        }
        double rate = flagged / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Analyzer stationarity white-noise FP rate " + rate
                        + " (" + flagged + "/" + TRIALS + ") must be < 0.05");
    }

    // ==================== stationarity: power against unit root / trend ====================

    @Test
    void stationarity_randomWalkDetectedStationaryBelow5Percent() {
        int wronglyStationary = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (utilsSaysStationary(randomWalk(N, 2000L + s))) {
                wronglyStationary++;
            }
        }
        double rate = wronglyStationary / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Utils checkStationarity random-walk false-stationary rate " + rate
                        + " (" + wronglyStationary + "/" + TRIALS + ") must be < 0.05");
    }

    @Test
    void stationarity_linearTrendDetectedStationaryBelow5Percent() {
        int wronglyStationary = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (analyzerSaysStationary(linearTrend(N, 3000L + s))) {
                wronglyStationary++;
            }
        }
        double rate = wronglyStationary / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Analyzer stationarity linear-trend false-stationary rate " + rate
                        + " (" + wronglyStationary + "/" + TRIALS + ") must be < 0.05");
    }

    // ==================== seasonality: false positives ====================

    @Test
    void seasonality_whiteNoiseFalsePositiveRateBelow5Percent() {
        int flagged = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (analyzerHasSeasonality(whiteNoise(N, 4000L + s), PERIOD)) {
                flagged++;
            }
        }
        double rate = flagged / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Seasonality white-noise n=" + N + " FP rate " + rate
                        + " (" + flagged + "/" + TRIALS + ") must be < 0.05");
    }

    /**
     * Short series are where the old fixed-strength cutoff was worst: at n=24
     * every white-noise series was flagged seasonal (null mean strength = 0.5).
     */
    @Test
    void seasonality_shortSeriesWhiteNoiseFalsePositiveRateBelow5Percent() {
        int n = 36; // 3 periods: allowed by getSeasonalAnalysis (needs n >= 2*period)
        int flagged = 0;
        for (int s = 0; s < TRIALS; s++) {
            if (analyzerHasSeasonality(whiteNoise(n, 5000L + s), PERIOD)) {
                flagged++;
            }
        }
        double rate = flagged / (double) TRIALS;
        assertTrue(rate < 0.05,
                "Seasonality white-noise n=" + n + " FP rate " + rate
                        + " (" + flagged + "/" + TRIALS + ") must be < 0.05");
    }

    // ==================== seasonality: power on pure sine ====================

    @Test
    void seasonality_pureSineDetectedWithStrengthAboveThreshold() {
        // Acceptance: any reasonable length >= 4 periods
        for (int n : new int[]{48, 60, 120, 240}) {
            double[] x = pureSine(n, PERIOD);
            boolean seasonal = analyzerHasSeasonality(x, PERIOD);
            double strength = analyzerSeasonalStrength(x, PERIOD);
            assertTrue(seasonal,
                    "Pure sine n=" + n + " period=" + PERIOD + " must be detected seasonal (strength=" + strength + ")");
            assertTrue(strength > 0.3,
                    "Pure sine n=" + n + " strength " + strength + " must be clearly above the detection threshold");
        }
    }

    /**
     * Defect reproduction: len=24 seed=42 white noise produced strength=0.663
     * and hasSeasonality=true under the old fixed-0.1 cutoff.
     */
    @Test
    void seasonality_defectReproLen24Seed42NotFlagged() {
        double[] x = whiteNoise(24, 42L);
        double strength = analyzerSeasonalStrength(x, PERIOD);
        boolean seasonal = analyzerHasSeasonality(x, PERIOD);
        assertTrue(!seasonal,
                "White noise n=24 seed=42 (strength=" + strength + ") must NOT be flagged seasonal");
    }
}
