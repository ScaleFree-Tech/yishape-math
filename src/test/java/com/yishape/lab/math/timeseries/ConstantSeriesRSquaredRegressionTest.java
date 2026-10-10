package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.timeseries.model.ARIMADiagnostics;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * Regression pins for the R² TSS=0 family (same contract as
 * RereLinearRegression.computeR2Score, b967635): a constant series scored
 * R² as 0/0=NaN (TimeSeriesUtils/TimeSeriesAnalyzer/ARIMADiagnostics) or
 * unconditionally 0.0 even for a perfect fit (CointegrationAnalysis).
 * sklearn force_finite shape: perfect fit → 1.0, imperfect → 0.0.
 */
public class ConstantSeriesRSquaredRegressionTest {

    private static IVector<Double> constant(int n, double value) {
        double[] d = new double[n];
        java.util.Arrays.fill(d, value);
        return Linalg.vector(d);
    }

    private static IVector<Double> ramp(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = i + 1.0;
        }
        return Linalg.vector(d);
    }

    @Test
    public void analyzeTrendOnConstantSeriesScoresPerfectFit() {
        IVector<Double> y = constant(50, 7.0);
        TimeSeriesUtils.TrendResult result = TimeSeriesUtils.analyzeTrend(y);
        assertFalse(Double.isNaN(result.rSquared),
                "R² on constant series must not be 0/0 NaN");
        assertEquals(1.0, result.rSquared, 1e-12,
                "constant series linear trend fits perfectly → R²=1.0");
    }

    @Test
    public void analyzerLinearTrendOnConstantSeriesScoresPerfectFit() {
        TimeSeriesAnalyzer analyzer = new TimeSeriesAnalyzer(constant(50, 7.0), "const");
        Object r2 = analyzer.getTrendAnalysis().get("rSquared");
        assertFalse(r2 instanceof Double d && Double.isNaN(d),
                "R² on constant series must not be 0/0 NaN");
        assertEquals(1.0, (Double) r2, 1e-12,
                "constant series linear trend fits perfectly → R²=1.0");
    }

    @Test
    public void cointegratingRelationshipOnConstantYScoresPerfectFit() {
        // y constant → OLS gives beta=0, alpha=c → fitted==y → perfect fit.
        IVector<Double> y = constant(40, 5.0);
        IVector<Double> x = ramp(40);
        CointegrationAnalysis.CointegratingRelationship rel =
                CointegrationAnalysis.estimateCointegratingRelationship(y, x);
        assertFalse(Double.isNaN(rel.rSquared),
                "R² on constant y must not fall into the ssTot==0 branch blindly");
        assertEquals(1.0, rel.rSquared, 1e-12,
                "old code returned 0.0 here despite fitted==y exactly");
    }

    @Test
    public void errorCorrectionModelOnZeroDependentVariableScoresPerfectFit() {
        // deltaY all zero → OLS on zero target yields coefficients=0 →
        // fitted=0 → ssTot=0 && ssRes=0 (perfect). Old branch returned 0.0.
        int n = 20;
        IVector<Double> deltaY = constant(n, 0.0);
        IVector<Double> deltaX = constant(n, 0.0);
        IVector<Double> ect = constant(n, 0.0);
        CointegrationAnalysis.ErrorCorrectionModel ecm =
                CointegrationAnalysis.estimateECM(deltaY, deltaX, ect, 1);
        assertFalse(Double.isNaN(ecm.rSquared),
                "R² on zero dependent variable must not be 0/0 NaN");
        assertEquals(1.0, ecm.rSquared, 1e-12,
                "old ssTot==0 → return 0.0 scored this perfect fit as worst fit");
    }

    @Test
    public void arimaDiagnosticsGofOnConstantSeriesWithTinyResiduals() {
        IVector<Double> original = constant(60, 7.0);
        IVector<Double> fitted = constant(60, 7.0);
        double[] tiny = new double[60];
        for (int i = 0; i < tiny.length; i++) {
            tiny[i] = (i % 2 == 0 ? 1e-9 : -1e-9); // optimizer-noise magnitude
        }
        ARIMADiagnostics diag = new ARIMADiagnostics(
                Linalg.vector(tiny), original, fitted,
                Linalg.vector(new double[]{0.5}), Linalg.vector(new double[]{0.3}),
                1e-18, -100.0, -95.0, 50.0);
        double r2 = diag.getGoodnessOfFitMetrics()[0];
        assertFalse(Double.isNaN(r2),
                "R² on constant series must not be 0/0 NaN");
        assertEquals(1.0, r2, 1e-6,
                "noise-level residuals on constant series → force_finite perfect fit");
    }

    @Test
    public void arimaDiagnosticsGofOnConstantSeriesWithLargeResiduals() {
        IVector<Double> original = constant(60, 7.0);
        IVector<Double> fitted = constant(60, 7.0);
        double[] big = new double[60];
        for (int i = 0; i < big.length; i++) {
            big[i] = (i % 2 == 0 ? 0.5 : -0.5); // grossly imperfect fit
        }
        ARIMADiagnostics diag = new ARIMADiagnostics(
                Linalg.vector(big), original, fitted,
                Linalg.vector(new double[]{0.5}), Linalg.vector(new double[]{0.3}),
                0.25, -100.0, -95.0, 50.0);
        double r2 = diag.getGoodnessOfFitMetrics()[0];
        assertFalse(Double.isNaN(r2),
                "R² on constant series must not be 0/0 NaN");
        assertEquals(0.0, r2, 1e-12,
                "imperfect fit on constant series → force_finite R²=0.0");
    }
}
