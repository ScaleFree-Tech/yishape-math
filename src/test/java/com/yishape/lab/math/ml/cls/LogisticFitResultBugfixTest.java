package com.yishape.lab.math.ml.cls;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clf.lr.LRResult;
import com.yishape.lab.math.ml.clf.lr.RereLogisticRegression;
import com.yishape.lab.math.ml.metric.ClassificationMetrics;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bugfix (item 19): after AD {@code fit()}, {@code getResult()} and {@code getMetrics()} stayed null
 * despite {@code isTrained=true}; only the legacy {@code fitWithManualGradient} path filled them.
 * <p>
 * Fails before the fix (NPE / null assertions); passes after both paths share one finalization helper.
 */
class LogisticFitResultBugfixTest {

    // ==================== binary ====================

    private static IMatrix<Double> binaryX() {
        return Linalg.matrix(new double[][]{
                {2.0, 2.2}, {2.5, 1.8}, {1.9, 2.4}, {2.2, 2.0}, {3.0, 2.6}, {2.4, 2.1},
                {-2.0, -2.1}, {-2.6, -1.9}, {-1.8, -2.5}, {-2.3, -2.0}, {-2.9, -2.4}, {-2.2, -2.2}
        });
    }

    private static String[] binaryY() {
        return new String[]{"pos", "pos", "pos", "pos", "pos", "pos",
                "neg", "neg", "neg", "neg", "neg", "neg"};
    }

    private static IMatrix<Double> multiX() {
        return Linalg.matrix(new double[][]{
                {2.0, 2.2}, {2.5, 1.8}, {1.9, 2.4}, {2.2, 2.0},
                {-2.0, 2.1}, {-2.6, 1.9}, {-1.8, 2.5}, {-2.3, 2.0},
                {-2.0, -2.1}, {-2.6, -1.9}, {-1.8, -2.5}, {-2.3, -2.0}
        });
    }

    private static String[] multiY() {
        return new String[]{"A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"};
    }

    // ==================== AD fit() must populate result + metrics ====================

    @Test
    void fitBinaryPopulatesResultAndMetrics() {
        RereLogisticRegression lr = new RereLogisticRegression();
        lr.setStandardizeFeatures(false);
        lr.fit(binaryX(), binaryY());

        assertTrue(lr.isTrained());
        LRResult result = lr.getResult();
        assertNotNull(result, "getResult() must be non-null after fit()");
        assertTrue(result.getTrainAccuracy() >= 0.0 && result.getTrainAccuracy() <= 1.0,
                "trainAccuracy must be in [0,1], got " + result.getTrainAccuracy());
        assertTrue(Double.isFinite(result.getLoss()), "loss must be finite");

        ClassificationMetrics metrics = lr.getMetrics();
        assertNotNull(metrics, "getMetrics() must be non-null after fit()");
        assertTrue(metrics.getAccuracy() >= 0.0 && metrics.getAccuracy() <= 1.0,
                "metrics.accuracy must be in [0,1], got " + metrics.getAccuracy());

        assertTrue(result.isBinaryClassification(), "binary flag must be set");
        assertEquals(2, result.getNumClasses());
        assertLabelMapsConsistent(lr.getLabelMapping(), result);
        assertNotNull(result.getWeights(), "result weights must be present");
        assertNotNull(result.getBias(), "result bias must be present");
    }

    @Test
    void fitMulticlassPopulatesResultAndMetrics() {
        RereLogisticRegression lr = new RereLogisticRegression();
        lr.setStandardizeFeatures(false);
        lr.fit(multiX(), multiY());

        assertTrue(lr.isTrained());
        LRResult result = lr.getResult();
        assertNotNull(result, "getResult() must be non-null after multiclass fit()");
        assertTrue(result.getTrainAccuracy() >= 0.0 && result.getTrainAccuracy() <= 1.0);
        assertFalse(result.isBinaryClassification());
        assertEquals(3, result.getNumClasses());

        ClassificationMetrics metrics = lr.getMetrics();
        assertNotNull(metrics, "getMetrics() must be non-null after multiclass fit()");
        assertTrue(metrics.getAccuracy() >= 0.0 && metrics.getAccuracy() <= 1.0);
        assertLabelMapsConsistent(lr.getLabelMapping(), result);
    }

    @Test
    void fitBinaryTrainAccuracyMatchesMetricsOnSeparableData() {
        RereLogisticRegression lr = new RereLogisticRegression();
        lr.setStandardizeFeatures(false);
        lr.fit(binaryX(), binaryY());

        // Separable data: both accuracy sources should agree and be high.
        LRResult result = lr.getResult();
        ClassificationMetrics metrics = lr.getMetrics();
        assertEquals(metrics.getAccuracy(), result.getTrainAccuracy(), 1e-9,
                "trainAccuracy and metrics.accuracy must agree");
        assertTrue(result.getTrainAccuracy() >= 0.9,
                "separable data should train to high accuracy, got " + result.getTrainAccuracy());
    }

    // ==================== legacy path must still work after extraction ====================

    @Test
    void legacyFitWithManualGradientStillPopulatesResult() {
        RereLogisticRegression lr = new RereLogisticRegression();
        lr.setStandardizeFeatures(false);
        lr.fitWithManualGradient(binaryX(), binaryY());

        assertTrue(lr.isTrained());
        LRResult result = lr.getResult();
        assertNotNull(result, "legacy path must still populate getResult()");
        assertTrue(result.getTrainAccuracy() >= 0.0 && result.getTrainAccuracy() <= 1.0);
        assertTrue(Double.isFinite(result.getLoss()));

        ClassificationMetrics metrics = lr.getMetrics();
        assertNotNull(metrics, "legacy path must still populate getMetrics()");
        assertTrue(metrics.getAccuracy() >= 0.0 && metrics.getAccuracy() <= 1.0);
        assertLabelMapsConsistent(lr.getLabelMapping(), result);
    }

    @Test
    void legacyFitWithManualGradientIsDeterministicAfterExtraction() {
        // Guard the extraction: the shared finalization helper must not introduce nondeterminism
        // or change the legacy path's trained state.
        RereLogisticRegression a = new RereLogisticRegression();
        a.setStandardizeFeatures(false);
        a.fitWithManualGradient(binaryX(), binaryY());

        RereLogisticRegression b = new RereLogisticRegression();
        b.setStandardizeFeatures(false);
        b.fitWithManualGradient(binaryX(), binaryY());

        LRResult ra = a.getResult();
        LRResult rb = b.getResult();
        assertNotNull(ra);
        assertNotNull(rb);
        assertEquals(ra.getTrainAccuracy(), rb.getTrainAccuracy(), 0.0);
        assertEquals(ra.getLoss(), rb.getLoss(), 1e-9);
        assertArrayEquals(ra.getWeights().toDoubleArray(), rb.getWeights().toDoubleArray(),
                "legacy path weights must be bit-stable across identical runs");
        assertArrayEquals(ra.getBias().toDoubleArray(), rb.getBias().toDoubleArray());
        assertEquals(ra.getLabelMapping(), rb.getLabelMapping());
    }

    @Test
    void legacyAndAdPathsBothFillLabelMaps() {
        RereLogisticRegression ad = new RereLogisticRegression();
        ad.setStandardizeFeatures(false);
        ad.fit(binaryX(), binaryY());

        RereLogisticRegression legacy = new RereLogisticRegression();
        legacy.setStandardizeFeatures(false);
        legacy.fitWithManualGradient(binaryX(), binaryY());

        assertEquals(legacy.getLabelMapping(), ad.getLabelMapping(),
                "label maps must come from the same preprocessing on both paths");
        assertLabelMapsConsistent(ad.getLabelMapping(), ad.getResult());
        assertLabelMapsConsistent(legacy.getLabelMapping(), legacy.getResult());
    }

    // ==================== helpers ====================

    private static void assertLabelMapsConsistent(Map<String, Integer> trained, LRResult result) {
        assertNotNull(result.getLabelMapping(), "result label mapping must be present");
        assertNotNull(result.getReverseLabelMapping(), "result reverse label mapping must be present");
        assertEquals(trained, result.getLabelMapping(), "label mapping must match training labels");
        assertEquals(trained.size(), result.getReverseLabelMapping().size());
        for (Map.Entry<String, Integer> e : trained.entrySet()) {
            assertEquals(e.getKey(), result.getReverseLabelMapping().get(e.getValue()),
                    "reverse mapping must invert label mapping");
        }
    }
}
