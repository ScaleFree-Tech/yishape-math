package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.model.StateSpaceModel;
import com.yishape.lab.math.timeseries.model.UnifiedARIMAModel;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link TimeSeriesForecasting}.
 */
class TimeSeriesForecastingTest {

    private static IVector<Double> trendData() {
        return Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
    }

    private static IVector<Double> seasonalData() {
        double[] data = new double[48];
        for (int i = 0; i < 48; i++) {
            data[i] = 10 + 3 * Math.sin(2 * Math.PI * i / 12);
        }
        return Linalg.vector(data);
    }

    // ==================== Moving Average Forecast ====================

    @Test
    void movingAverageForecast() {
        ForecastResult result = TimeSeriesForecasting.movingAverage(trendData(), 3, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        assertNotNull(result.lowerBound);
        assertNotNull(result.upperBound);
        assertNotNull(result.modelType);
    }

    // ==================== Exponential Smoothing ====================

    @Test
    void exponentialSmoothingForecast() {
        ForecastResult result = TimeSeriesForecasting.exponentialSmoothing(
            trendData(), 0.3, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
    }

    // ==================== Linear Regression ====================

    @Test
    void linearRegressionForecast() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        // For linear trend, forecast should continue upward
        assertTrue(result.forecast.get(4) > result.forecast.get(0));
    }

    // ==================== ARIMA ====================

    /** y = 2i + 5, i = 0..49 — deterministic linear trend (slope 2, last value 103). */
    private static IVector<Double> linearTrend50() {
        double[] data = new double[50];
        for (int i = 0; i < 50; i++) {
            data[i] = 2.0 * i + 5.0;
        }
        return Linalg.vector(data);
    }

    @Test
    void arimaForecast() {
        ForecastResult result = TimeSeriesForecasting.arimaForecast(
            trendData(), 1, 1, 0, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        // Fail-before: recursion started at forecast[0]=0 with an empty AR window, so every
        // step was a linear combination of already-zero values (all-zero point forecast).
        for (int i = 0; i < 5; i++) {
            assertTrue(Double.isFinite(result.forecast.get(i)),
                "ARIMA forecast must be finite at index " + i);
            assertTrue(result.forecast.get(i) != 0.0,
                "ARIMA forecast must be nonzero at index " + i);
        }
        // Trend direction: a linear series must extrapolate upward
        assertTrue(result.forecast.get(4) > result.forecast.get(0),
            "ARIMA forecast should follow the upward trend");
    }

    @Test
    void arimaForecastTracksLinearTrendDrift() {
        IVector<Double> y = linearTrend50();
        ForecastResult result = TimeSeriesForecasting.arimaForecast(y, 1, 1, 0, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        double last = y.get(y.length() - 1); // 103
        double slope = 2.0;
        for (int h = 0; h < 5; h++) {
            assertTrue(Double.isFinite(result.forecast.get(h)));
            // Drift tracking: forecast[h] ≈ last + slope*(h+1), loose tolerance
            double expected = last + slope * (h + 1);
            assertEquals(expected, result.forecast.get(h), 2.0,
                "ARIMA forecast[" + h + "] should track last+slope*h");
        }
    }

    @Test
    void arimaErrorMetricsMatchResidualMse() {
        IVector<Double> y = linearTrend50();
        UnifiedARIMAModel model = UnifiedARIMAModel.fit(y, 1, 1, 0);
        ForecastResult result = TimeSeriesForecasting.arimaForecast(y, 1, 1, 0, 5, 0.95);
        // Mean-param fit on a perfect linear trend achieves mse=0 (honest — the old
        // `mse > 0` form encoded "must be nonzero" and failed on this exact fit).
        // The equality check pins errorMetrics to mean(getResiduals()^2) (catches
        // filling metrics from the wrong residual source); on this fixture both
        // sides are 0 so it cannot distinguish a 0.0 placeholder.
        assertTrue(result.mse >= 0.0, "ARIMA mse must be non-negative (in-sample residual MSE)");
        assertTrue(result.mae >= 0.0, "ARIMA mae must be non-negative (in-sample)");
        assertTrue(Double.isFinite(result.mape), "ARIMA mape must be finite");
        // Equals the manually computed residual MSE
        IVector<Double> residuals = model.getResiduals();
        double manualMse = residuals.multiply(residuals).meanValue();
        assertEquals(manualMse, result.mse, 1e-12,
            "ARIMA mse must equal mean(residual^2)");
        // Fourth slot is RMSE and must be consistent
        double[] metrics = model.forecastWithConfidence(5, 0.95).getErrorMetrics();
        assertEquals(Math.sqrt(manualMse), metrics[3], 1e-12, "errorMetrics[3] is RMSE");
    }

    /**
     * Mean-shifted AR(1) with noise: unconditional mean ≈ 40, φ ≈ 0.75, q>0 estimated nonzero.
     * The mean shift makes the zero-mean vs mean-parameterized AR convention matter.
     */
    private static IVector<Double> meanShiftedAr1() {
        double[] a = new double[80];
        a[0] = 0.0;
        for (int i = 1; i < 80; i++) {
            a[i] = 10.0 + 0.75 * a[i - 1] + 0.5 * Math.sin(i * 1.7);
        }
        return Linalg.vector(a);
    }

    /**
     * Replicate the mean-parameterized AR(p)+MA(q) residual recursion on raw scale (d=0).
     * Convention: ẑ_t = μ + Σ φ_j(z_{t-j}−μ) + Σ θ_j ε_{t-j}; burn-in residuals are 0.
     */
    private static double[] meanParamResiduals(double[] z, double mu,
            double[] phi, double[] theta) {
        int n = z.length;
        int p = phi.length;
        int q = theta.length;
        int maxLag = Math.max(p, q);
        double[] resid = new double[Math.max(0, n - maxLag)];
        for (int i = maxLag; i < n; i++) {
            double pred = mu;
            for (int j = 0; j < p; j++) {
                pred += phi[j] * (z[i - j - 1] - mu);
            }
            for (int j = 0; j < q; j++) {
                int ri = i - maxLag - j - 1;
                if (ri >= 0) {
                    pred += theta[j] * resid[ri];
                }
            }
            resid[i - maxLag] = z[i] - pred;
        }
        return resid;
    }

    /** Mean-parameterized multi-step forecast on raw scale (d=0). */
    private static double[] meanParamForecast(double[] z, double mu,
            double[] phi, double[] theta, double[] resid, int steps) {
        int n = z.length;
        int p = phi.length;
        int q = theta.length;
        int maxLag = Math.max(p, q);
        double[] zz = new double[n + steps];
        System.arraycopy(z, 0, zz, 0, n);
        for (int h = 0; h < steps; h++) {
            double val = mu;
            for (int j = 0; j < p; j++) {
                int li = n + h - j - 1;
                if (li >= 0 && li < zz.length) {
                    val += phi[j] * (zz[li] - mu);
                }
            }
            for (int j = 0; j < q; j++) {
                int ti = n + h - j - 1;
                if (ti >= maxLag && ti < n) {
                    val += theta[j] * resid[ti - maxLag];
                }
            }
            zz[n + h] = val;
        }
        double[] out = new double[steps];
        System.arraycopy(zz, n, out, 0, steps);
        return out;
    }

    @Test
    void arimaMaForecastUsesMeanParamResiduals() {
        // Fail-before: the MA leg used zero-mean residuals while the AR leg was
        // mean-parameterized. The uncentered recursion is biased by μ(1−Σφ) ≈ 10
        // before MA feedback (actual residual gap d_t = μ(1−Σφ) − θ d_{t-1} ≈ 7.1),
        // so q>0 ∧ μ≠0 forecasts were inflated by θ·(e_old − e_new) ≈ 2.6 at h=0
        // — not θ·μ(1−φ) ≈ 3.6.
        IVector<Double> y = meanShiftedAr1();
        int n = y.length();
        double[] z = new double[n];
        for (int i = 0; i < n; i++) {
            z[i] = y.get(i);
        }

        UnifiedARIMAModel m1 = UnifiedARIMAModel.fit(y, 1, 0, 1);
        double mu = y.meanValue();
        double phi = m1.getArCoeffs().get(0);
        double theta = m1.getMaCoeffs().get(0);
        assertTrue(mu > 10.0, "series must be mean-shifted for this pin, mu=" + mu);
        assertTrue(Math.abs(theta) > 1e-6, "MA coeff must be nonzero to exercise the MA leg");

        double[] resid = meanParamResiduals(z, mu, new double[]{phi}, new double[]{theta});
        double[] expected = meanParamForecast(z, mu,
                new double[]{phi}, new double[]{theta}, resid, 3);

        IVector<Double> actual = m1.forecast(3);
        for (int h = 0; h < 3; h++) {
            assertEquals(expected[h], actual.get(h), 1e-8,
                "forecast[" + h + "] must match mean-param recursion");
        }

        // q=0 vs q=1 must not jump by the MA-leg residual inflation. |θ·μ(1−φ)| = 3.62
        // is a loose scale for that bug (true h=0 gap |θ·d| ≈ 2.64; d is MA-filtered).
        UnifiedARIMAModel m0 = UnifiedARIMAModel.fit(y, 1, 0, 0);
        IVector<Double> fc0 = m0.forecast(3);
        double inflation = Math.abs(theta * mu * (1.0 - phi)); // loose bug-scale, see above
        for (int h = 0; h < 3; h++) {
            double jump = Math.abs(actual.get(h) - fc0.get(h));
            assertTrue(jump < 0.5 * inflation,
                "q=0 vs q=1 forecast jump " + jump + " at h=" + h
                    + " must be well below residual-inflation " + inflation);
        }
    }

    @Test
    void arimaErrorMetricsMatchMeanParamFit() {
        // Fail-before: errorMetrics described the zero-mean fitted model while forecasts
        // used mean-param — on this mean-shifted series (μ ≈ 38) zero-mean fitted missed
        // the level by ≈ μ(1−φ)/(1+θ) ≈ 7, inflating mse 55.7 → 0.25.
        IVector<Double> y = meanShiftedAr1();
        int n = y.length();
        double[] z = new double[n];
        for (int i = 0; i < n; i++) {
            z[i] = y.get(i);
        }

        UnifiedARIMAModel model = UnifiedARIMAModel.fit(y, 1, 0, 1);
        double mu = y.meanValue();
        double phi = model.getArCoeffs().get(0);
        double theta = model.getMaCoeffs().get(0);

        // Mean-param fitted values (warm-up = actual, same as calculateFittedValues)
        double[] resid = meanParamResiduals(z, mu, new double[]{phi}, new double[]{theta});
        int maxLag = 1;
        double sse = 0.0;
        for (int i = 0; i < n; i++) {
            double fitted;
            if (i < maxLag) {
                fitted = z[i];
            } else {
                fitted = mu + phi * (z[i - 1] - mu);
                int ri = i - maxLag - 1;
                if (ri >= 0) {
                    fitted += theta * resid[ri];
                }
            }
            double err = z[i] - fitted;
            sse += err * err;
        }
        double expectedMse = sse / n;

        double[] metrics = model.forecastWithConfidence(3, 0.95).getErrorMetrics();
        // Plain double math on stored values — tight tolerance is safe
        assertEquals(expectedMse, metrics[0], 1e-9,
            "errorMetrics[0] must equal MSE of (actual − mean-param fitted)");
    }

    // ==================== Seasonal ====================

    @Test
    void seasonalForecast() {
        ForecastResult result = TimeSeriesForecasting.seasonalForecast(
            seasonalData(), 12, 12, 0.95);
        assertNotNull(result);
        assertEquals(12, result.forecast.size());
    }

    // ==================== Holt-Winters ====================

    @Test
    void holtWintersForecast() {
        ForecastResult result = TimeSeriesForecasting.holtWintersForecast(
            seasonalData(), 0.3, 0.1, 0.3, 12, 12, 0.95);
        assertNotNull(result);
        assertEquals(12, result.forecast.size());
    }

    // ==================== GARCH ====================

    @Test
    void garchForecast() {
        ForecastResult result = TimeSeriesForecasting.garchForecast(
            trendData(), 1, 1, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
    }

    // ==================== State Space ====================

    /**
     * Correcting a wrong alarm: this test previously CATCHED the IllegalStateException
     * ("必须先运行Kalman滤波") and asserted its message, enshrining the bug that
     * runKalmanFilter never copied its results into the instance fields that
     * forecast()/smooth() read. The correct contract is filter → forecast works.
     */
    @Test
    void stateSpaceForecast() {
        ForecastResult result = TimeSeriesForecasting.stateSpaceForecast(
            trendData(), 0.1, 0.1, 0.1, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        for (int i = 0; i < 5; i++) {
            assertTrue(Double.isFinite(result.forecast.get(i)),
                "StateSpace forecast must be finite at index " + i);
        }
    }

    @Test
    void stateSpaceFilterThenForecastAndSmooth() {
        // Direct model path: createLocalLinearTrend → runKalmanFilter → forecast/smooth
        StateSpaceModel model = StateSpaceModel.createLocalLinearTrend(0.1, 0.1, 0.1);
        StateSpaceModel.KalmanFilterResult filterResult = model.runKalmanFilter(trendData());
        assertNotNull(filterResult);
        assertEquals(15, filterResult.filteredStates.size());

        StateSpaceModel.StateSpaceForecastResult forecastResult = model.forecast(3);
        assertEquals(3, forecastResult.forecastObservations.size());
        for (int i = 0; i < 3; i++) {
            assertTrue(Double.isFinite(forecastResult.forecastObservations.get(i).get(0)),
                "forecastObservations[" + i + "] must be finite");
        }

        StateSpaceModel.StateSpaceSmoothResult smoothResult = model.smooth();
        assertEquals(15, smoothResult.smoothedStates.size());
        for (int i = 0; i < 15; i++) {
            assertTrue(Double.isFinite(smoothResult.smoothedStates.get(i).get(0)),
                "smoothedStates[" + i + "] must be finite");
        }
    }

    // ==================== Auto Forecast ====================

    @Test
    void autoForecast() {
        ForecastResult result = TimeSeriesForecasting.autoForecast(trendData(), 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        assertNotNull(result.modelType);
    }

    @Test
    void autoForecastPicksBestFittingModel() {
        // Fail-before: ARIMA mse was a hardcoded 0.0 placeholder, so ARIMA ALWAYS won
        // the autoForecast ranking regardless of data. Now both ARIMA(1,1,1) and LR
        // fit a perfect linear trend exactly (mean-param ARIMA sees a constant first
        // difference), so either may win the tie — the old ARIMA-only assertion
        // encoded that placeholder win. (mse < 1e-9 cannot distinguish a 0.0
        // placeholder from the honest 0 on this fixture; the new ARIMA tests pin that.)
        ForecastResult result = TimeSeriesForecasting.autoForecast(linearTrend50(), 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        assertTrue(result.modelType.equals("LR") || result.modelType.equals("ARIMA"),
            "autoForecast must pick a well-fitting model on exact linear trend, got " + result.modelType);
        assertTrue(result.mse < 1e-9, "winning mse on exact linear data should be ~0, was " + result.mse);
    }

    // ==================== ForecastResult Properties ====================

    @Test
    void forecastResult_hasErrorMetrics() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        assertTrue(Double.isFinite(result.mse));
        assertTrue(Double.isFinite(result.mae));
    }

    @Test
    void forecastResult_confidenceLevel() {
        ForecastResult result = TimeSeriesForecasting.movingAverage(trendData(), 3, 5, 0.95);
        assertEquals(0.95, result.confidenceLevel, 1e-10);
    }

    @Test
    void forecastResult_upperGreaterThanLower() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        for (int i = 0; i < result.forecast.size(); i++) {
            assertTrue(result.upperBound.get(i) >= result.lowerBound.get(i),
                "Upper bound should be >= lower bound at index " + i);
        }
    }

    @Test
    void forecastResult_getForecastSteps() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        assertEquals(5, result.getForecastSteps());
    }

    @Test
    void forecastResult_hasConfidenceIntervals() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        assertTrue(result.hasConfidenceIntervals());
    }

    @Test
    void forecastResult_notMultivariate() {
        ForecastResult result = TimeSeriesForecasting.linearRegression(trendData(), 5, 0.95);
        assertFalse(result.isMultivariate());
    }
}
