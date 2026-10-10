package com.yishape.lab.math.ml.reg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bugfix (item 18): {@link RereLinearRegression#fit} AD objective was pure MSE — L1/L2 were never
 * wired in, so λ₂=0 vs λ₂=100 produced bit-identical coefficients.
 * <p>
 * Fails before the fix (coefficients identical across lambdas); passes after regularization is part
 * of the AD loss.
 */
class LinearRegressionRegularizationBugfixTest {

    private IMatrix<Double> features;
    private IVector<Double> labels;

    @BeforeEach
    void setUp() {
        // Mildly collinear features so unregularized coefficients are large and reg has room to shrink.
        features = Linalg.matrix(new double[][]{
                {1.0, 1.1, 0.5}, {2.0, 1.9, 1.1}, {3.0, 3.2, 0.4}, {4.0, 3.8, 2.2},
                {5.0, 5.1, 1.0}, {6.0, 5.9, 2.8}, {7.0, 7.2, 0.6}, {8.0, 7.8, 3.1},
                {9.0, 9.1, 1.2}, {10.0, 9.9, 2.5}, {11.0, 11.2, 0.8}, {12.0, 11.8, 2.9}
        });
        labels = Linalg.vector(new double[]{
                6.2, 10.1, 13.8, 19.2, 23.5, 29.1, 32.8, 38.4, 42.9, 47.2, 52.6, 57.1
        });
    }

    // ==================== L2 wiring ====================

    @Test
    void l2RegularizationShrinksCoefficients() {
        RereLinearRegression none = new RereLinearRegression(true, 0.0, 0.0);
        none.fit(features, labels);
        RereLinearRegression l2 = new RereLinearRegression(true, 0.0, 100.0);
        l2.fit(features, labels);

        IVector<Double> w0 = none.getFeatureWeights();
        IVector<Double> w100 = l2.getFeatureWeights();

        double diff = maxAbsDiff(w0, w100);
        assertTrue(diff > 1e-6,
                "λ₂=0 vs λ₂=100 coefficients must DIFFER (regularization was ignored), maxDiff=" + diff);
        assertTrue(w100.norm2Value() < w0.norm2Value(),
                "L2 must shrink ‖w‖: " + w100.norm2Value() + " !< " + w0.norm2Value());
    }

    // ==================== L1 wiring ====================

    @Test
    void l1RegularizationShrinksAndSparsifies() {
        RereLinearRegression none = new RereLinearRegression(true, 0.0, 0.0);
        none.fit(features, labels);
        RereLinearRegression l1 = new RereLinearRegression(true, 100.0, 0.0);
        l1.fit(features, labels);

        IVector<Double> w0 = none.getFeatureWeights();
        IVector<Double> w100 = l1.getFeatureWeights();

        assertTrue(maxAbsDiff(w0, w100) > 1e-6,
                "λ₁=0 vs λ₁=100 coefficients must DIFFER (L1 was ignored)");
        assertTrue(w100.norm1Value() < w0.norm1Value(),
                "L1 must shrink ‖w‖₁: " + w100.norm1Value() + " !< " + w0.norm1Value());
        assertTrue(minAbs(w100) < 1e-2,
                "L1 must drive at least one weight near zero, min|w|=" + minAbs(w100));
    }

    // ==================== λ=0 keeps unregularized behavior ====================

    @Test
    void zeroLambdaMatchesUnregularizedReference() {
        RereLinearRegression viaDefault = new RereLinearRegression();
        viaDefault.fit(features, labels);
        RereLinearRegression viaInferred = new RereLinearRegression(true, 0.0, 0.0);
        viaInferred.fit(features, labels);
        RereLinearRegression viaExplicitNone =
                new RereLinearRegression(true, RereLinearRegression.RegularizationType.NONE, 0.0, 0.0);
        viaExplicitNone.fit(features, labels);

        assertEquals(0.0, maxAbsDiff(viaDefault.getFeatureWeights(), viaInferred.getFeatureWeights()),
                "λ1=λ2=0 inferred path must match default unregularized reference");
        assertEquals(0.0, maxAbsDiff(viaDefault.getFeatureWeights(), viaExplicitNone.getFeatureWeights()),
                "RegularizationType.NONE must match default unregularized reference");
        assertEquals(viaDefault.getBias(), viaExplicitNone.getBias(), 0.0,
                "bias must match when regularization is off");
    }

    // ==================== L1 vs L2 asymmetry ====================

    @Test
    void l1OnlyAndL2OnlyAreAsymmetric() {
        RereLinearRegression l1 = new RereLinearRegression(true, 50.0, 0.0);
        l1.fit(features, labels);
        RereLinearRegression l2 = new RereLinearRegression(true, 0.0, 50.0);
        l2.fit(features, labels);

        double diff = maxAbsDiff(l1.getFeatureWeights(), l2.getFeatureWeights());
        assertTrue(diff > 1e-6,
                "λ₁-only vs λ₂-only must produce different coefficients (asymmetry), maxDiff=" + diff);
    }

    // ==================== ElasticNet wires both terms ====================

    @Test
    void elasticNetWiresBothTerms() {
        RereLinearRegression en = new RereLinearRegression(
                true, RereLinearRegression.RegularizationType.ELASTIC_NET, 20.0, 20.0);
        en.fit(features, labels);
        RereLinearRegression l1 = new RereLinearRegression(true, 20.0, 0.0);
        l1.fit(features, labels);
        RereLinearRegression l2 = new RereLinearRegression(true, 0.0, 20.0);
        l2.fit(features, labels);

        assertTrue(maxAbsDiff(en.getFeatureWeights(), l1.getFeatureWeights()) > 1e-6,
                "ElasticNet must differ from L1-only (L2 term not wired)");
        assertTrue(maxAbsDiff(en.getFeatureWeights(), l2.getFeatureWeights()) > 1e-6,
                "ElasticNet must differ from L2-only (L1 term not wired)");
        assertTrue(en.getFeatureWeights().norm2Value() < l1.getFeatureWeights().norm2Value()
                        || en.getFeatureWeights().norm1Value() < l1.getFeatureWeights().norm1Value(),
                "ElasticNet should shrink at least as much as its single-penalty counterparts");
    }

    // ==================== helpers ====================

    private static double maxAbsDiff(IVector<?> a, IVector<?> b) {
        double[] x = a.toDoubleArray();
        double[] y = b.toDoubleArray();
        assertEquals(x.length, y.length, "weight length mismatch");
        double max = 0.0;
        for (int i = 0; i < x.length; i++) {
            max = Math.max(max, Math.abs(x[i] - y[i]));
        }
        return max;
    }

    private static double minAbs(IVector<?> a) {
        double[] x = a.toDoubleArray();
        double min = Double.POSITIVE_INFINITY;
        for (double v : x) {
            min = Math.min(min, Math.abs(v));
        }
        return min;
    }
}
