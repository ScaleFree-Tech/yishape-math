package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.model.StateSpaceModel;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression pin for the StateSpaceModel filter-state flag bug (item 48).
 * <p>
 * {@code runKalmanFilter} used to fill only local lists that shadowed the
 * instance fields, so {@code forecast()}/{@code smooth()} always saw empty
 * {@code filteredStates} and threw {@code IllegalStateException: 必须先运行Kalman滤波}
 * even after a successful filter run. The contract pinned here: filter → forecast/smooth
 * works, forecast/smooth without filter still throws.
 * </p>
 */
class StateSpaceForecastFlagRegressionTest {

    private static IVector<Double> linearTrend15() {
        double[] data = new double[15];
        for (int i = 0; i < 15; i++) {
            data[i] = 2.0 * i + 5.0;
        }
        return Linalg.vector(data);
    }

    @Test
    void filterThenForecastWorks() {
        StateSpaceModel model = StateSpaceModel.createLocalLinearTrend(0.1, 0.1, 0.1);
        model.runKalmanFilter(linearTrend15());

        StateSpaceModel.StateSpaceForecastResult result = model.forecast(3);
        assertEquals(3, result.forecastObservations.size());
        for (int i = 0; i < 3; i++) {
            double v = result.forecastObservations.get(i).get(0);
            assertTrue(Double.isFinite(v), "forecastObservations[" + i + "] must be finite, got " + v);
        }
    }

    @Test
    void filterThenSmoothWorks() {
        StateSpaceModel model = StateSpaceModel.createLocalLinearTrend(0.1, 0.1, 0.1);
        model.runKalmanFilter(linearTrend15());

        StateSpaceModel.StateSpaceSmoothResult result = model.smooth();
        assertEquals(15, result.smoothedStates.size());
        for (int i = 0; i < 15; i++) {
            assertTrue(Double.isFinite(result.smoothedStates.get(i).get(0)),
                    "smoothedStates[" + i + "] must be finite");
        }
    }

    @Test
    void facadeStateSpaceForecastWorksAfterInternalFilter() {
        ForecastResult result = TimeSeriesForecasting.stateSpaceForecast(
                linearTrend15(), 0.1, 0.1, 0.1, 5, 0.95);
        assertNotNull(result);
        assertEquals(5, result.forecast.size());
        for (int i = 0; i < 5; i++) {
            assertTrue(Double.isFinite(result.forecast.get(i)),
                    "facade forecast must be finite at index " + i);
        }
    }

    @Test
    void forecastWithoutFilterStillThrows() {
        StateSpaceModel model = StateSpaceModel.createLocalLinearTrend(0.1, 0.1, 0.1);
        IllegalStateException ex = assertThrows(IllegalStateException.class, () -> model.forecast(3));
        assertTrue(ex.getMessage().contains("Kalman"),
                "guard message must mention the missing Kalman filter step: " + ex.getMessage());
    }

    @Test
    void smoothWithoutFilterStillThrows() {
        StateSpaceModel model = StateSpaceModel.createLocalLinearTrend(0.1, 0.1, 0.1);
        assertThrows(IllegalStateException.class, model::smooth);
    }
}
