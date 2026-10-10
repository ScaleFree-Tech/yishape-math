package com.yishape.lab.math.ml.clf.ensemble;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.metric.ClassificationMetrics;
import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 20: {@code EnsembleClassifier.fit} must populate real train accuracies and
 * metrics — not leave {@code classifierAccuracies=null}, {@code accuracy=0.0},
 * {@code trainAccuracy=-1.0}, {@code getMetrics()=null}.
 */
public class EnsembleClassifierAccuracyTest {

    /** Linearly separable 2-class data in 2D. */
    private static IMatrix features() {
        double[][] x = new double[40][2];
        for (int i = 0; i < 20; i++) {
            x[i][0] = 0.0 + 0.05 * (i % 5);
            x[i][1] = 0.0 + 0.05 * (i / 5);
            x[20 + i][0] = 3.0 + 0.05 * (i % 5);
            x[20 + i][1] = 3.0 + 0.05 * (i / 5);
        }
        return Linalg.matrix(x);
    }

    private static String[] labels() {
        String[] y = new String[40];
        for (int i = 0; i < 40; i++) {
            y[i] = i < 20 ? "A" : "B";
        }
        return y;
    }

    private static EnsembleClassifier fitVoting() {
        EnsembleClassifier clf = new EnsembleClassifier(
                EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
        clf.fit(features(), labels());
        return clf;
    }

    @Test
    public void fit_populatesTrainAccuraciesAndMetrics() {
        EnsembleClassifier clf = fitVoting();
        EnsembleClassifier.EnsembleResult result = clf.getResult();

        assertNotNull(result, "fit must expose a result");
        assertNotNull(result.classifierAccuracies, "classifierAccuracies must not be null after fit");
        assertFalse(result.classifierAccuracies.isEmpty());

        // Ensemble-level: accuracy and trainAccuracy must be real values in [0,1]
        assertTrue(Double.isFinite(result.accuracy), "accuracy must be finite after fit, got " + result.accuracy);
        assertTrue(result.accuracy >= 0.0 && result.accuracy <= 1.0,
                "accuracy must be in [0,1], got " + result.accuracy);
        assertTrue(result.accuracy > 0.5,
                "train accuracy on linearly separable data must exceed 0.5, got " + result.accuracy);

        double trainAcc = result.getTrainAccuracy();
        assertTrue(trainAcc >= 0.0 && trainAcc <= 1.0,
                "trainAccuracy must be in [0,1] (not -1 placeholder), got " + trainAcc);
        assertTrue(trainAcc > 0.5, "trainAccuracy must exceed 0.5, got " + trainAcc);
        assertEquals(result.accuracy, trainAcc, 1e-12,
                "accuracy and trainAccuracy must agree on the fit result");

        // Per-member accuracies each in [0,1]
        for (Map.Entry<String, Double> e : result.classifierAccuracies.entrySet()) {
            Double v = e.getValue();
            assertNotNull(v, "member accuracy for " + e.getKey() + " must not be null");
            assertTrue(v >= 0.0 && v <= 1.0,
                    "member accuracy for " + e.getKey() + " must be in [0,1], got " + v);
        }
        assertTrue(result.classifierAccuracies.containsKey("RandomForest"));
        assertTrue(result.classifierAccuracies.containsKey("LogisticRegression"));
        assertTrue(result.classifierAccuracies.containsKey("XGBoost"));
    }

    @Test
    public void fit_populatesMetrics() {
        EnsembleClassifier clf = fitVoting();
        ClassificationMetrics metrics = clf.getMetrics();

        assertNotNull(metrics, "getMetrics() must be non-null after fit");
        assertTrue(metrics.getAccuracy() >= 0.0 && metrics.getAccuracy() <= 1.0);
        assertTrue(metrics.getAccuracy() > 0.5);
    }

    /**
     * predict() has no labels: accuracy must be honest NaN (not fake 0.0),
     * classifierAccuracies must be null (unknown), not a map of 0.0 placeholders.
     */
    @Test
    public void predict_withoutLabels_reportsHonestUnknownAccuracy() {
        EnsembleClassifier clf = fitVoting();
        EnsembleClassifier.EnsembleResult result = clf.predict(features());

        assertNotNull(result.predictions);
        assertTrue(Double.isNaN(result.accuracy),
                "predict without labels must report NaN accuracy, got " + result.accuracy);
        assertNull(result.classifierAccuracies,
                "predict without labels must report null classifierAccuracies, not fake 0.0");
    }

    @Test
    public void fitPredict_stillReturnsLabels() {
        EnsembleClassifier clf = new EnsembleClassifier(
                EnsembleClassifier.EnsembleStrategy.VOTING, 42L);
        String[] pred = clf.fitPredict(features(), labels());
        assertNotNull(pred);
        assertEquals(40, pred.length);
    }
}
