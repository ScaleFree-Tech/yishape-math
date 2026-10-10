package com.yishape.lab.math.ml;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clf.tree.RereXGboost;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression tests for RereXGboost YSD round-trip and train-accuracy contract.
 *
 * <p>Covers two defects:
 * <ul>
 *   <li><b>Item 66</b> — {@code initialPredictions} / {@code lossFunction} were not restored by
 *       {@code fromParams}, so a trained model saved to .ysd and reloaded NPE'd on the first
 *       {@code predict} / {@code predictProba}.</li>
 *   <li><b>Item 21</b> — {@code createResult()} never set train accuracy, so
 *       {@code getTrainAccuracy()} returned the ClfResult sentinel {@code -1.0} after a
 *       successful fit.</li>
 * </ul>
 *
 * @author lteb2
 */
public class XGBoostYsdRoundtripBugfixTest {

    private static final double PROB_TOL = 1e-9;

    /** Separable binary fixture (mirrors XGBoostTest / YsdFormatTest scale). */
    private static IMatrix binaryFeatures() {
        double[][] data = {
                {1.0, 2.0},
                {2.0, 3.0},
                {3.0, 4.0},
                {4.0, 5.0},
                {5.0, 6.0},
                {6.0, 7.0}
        };
        return Linalg.matrix(data);
    }

    private static String[] binaryLabels() {
        return new String[]{"A", "A", "A", "B", "B", "B"};
    }

    private static IMatrix multiclassFeatures() {
        double[][] data = {
                {1.0, 0.0},
                {0.0, 1.0},
                {1.0, 1.0},
                {2.0, 0.0},
                {0.0, 2.0},
                {2.0, 2.0}
        };
        return Linalg.matrix(data);
    }

    private static String[] multiclassLabels() {
        return new String[]{"A", "B", "C", "A", "B", "C"};
    }

    private static RereXGboost tinyModel() {
        RereXGboost model = new RereXGboost();
        model.setLearningRate(0.1);
        model.setNumEstimators(5);
        model.setMaxDepth(3);
        model.setValidationFraction(0.0);
        return model;
    }

    private static RereXGboost fitBinary() {
        RereXGboost model = tinyModel();
        model.fit(binaryFeatures(), binaryLabels());
        return model;
    }

    private static Path tempYsd(String name) throws IOException {
        Path dir = Files.createTempDirectory("xgboost_ysd_bugfix");
        return dir.resolve(name);
    }

    // ==================== Item 66: YSD round-trip ====================

    @Test
    void testBinaryYsdRoundTripPredictAndProba() throws IOException {
        RereXGboost model = fitBinary();
        IMatrix features = binaryFeatures();
        IMatrix probaBefore = model.predictProba(features);
        String[] predsBefore = model.predictBatch(features);

        Path file = tempYsd("xgb_binary.ysd");
        model.save(file.toString());

        RereXGboost restored = new RereXGboost();
        ISerializableModel.load(file.toString(), restored);

        // Must not throw (pre-fix: NPE initialPredictions / lossFunction)
        String[] predsAfter = restored.predictBatch(features);
        IMatrix probaAfter = restored.predictProba(features);

        assertEquals(predsBefore.length, predsAfter.length);
        for (int i = 0; i < predsBefore.length; i++) {
            assertEquals(predsBefore[i], predsAfter[i], "row " + i);
        }
        assertEquals(probaBefore.rows(), probaAfter.rows());
        assertEquals(probaBefore.cols(), probaAfter.cols());
        for (int i = 0; i < probaBefore.rows(); i++) {
            for (int j = 0; j < probaBefore.cols(); j++) {
                assertEquals(probaBefore.get(i, j), probaAfter.get(i, j), PROB_TOL,
                        "proba[" + i + "][" + j + "]");
            }
        }
    }

    @Test
    void testBinaryYsdRoundTripSingleSamplePredict() throws IOException {
        RereXGboost model = fitBinary();
        IVector sample = binaryFeatures().getRow(1);
        String labelBefore = model.predict(sample);
        IVector probBefore = model.predictProbInternal(sample);

        Path file = tempYsd("xgb_single.ysd");
        model.save(file.toString());
        RereXGboost restored = new RereXGboost();
        ISerializableModel.load(file.toString(), restored);

        String labelAfter = restored.predict(sample);
        IVector probAfter = restored.predictProbInternal(sample);
        assertEquals(labelBefore, labelAfter);
        assertEquals(probBefore.size(), probAfter.size());
        for (int i = 0; i < probBefore.size(); i++) {
            assertEquals(probBefore.get(i), probAfter.get(i), PROB_TOL);
        }
    }

    @Test
    void testMulticlassYsdRoundTripPredictAndProba() throws IOException {
        RereXGboost model = tinyModel();
        IMatrix features = multiclassFeatures();
        model.fit(features, multiclassLabels());
        IMatrix probaBefore = model.predictProba(features);
        String[] predsBefore = model.predictBatch(features);

        Path file = tempYsd("xgb_multi.ysd");
        model.save(file.toString());
        RereXGboost restored = new RereXGboost();
        ISerializableModel.load(file.toString(), restored);

        String[] predsAfter = restored.predictBatch(features);
        IMatrix probaAfter = restored.predictProba(features);
        assertEquals(predsBefore.length, predsAfter.length);
        for (int i = 0; i < predsBefore.length; i++) {
            assertEquals(predsBefore[i], predsAfter[i], "row " + i);
        }
        for (int i = 0; i < probaBefore.rows(); i++) {
            for (int j = 0; j < probaBefore.cols(); j++) {
                assertEquals(probaBefore.get(i, j), probaAfter.get(i, j), PROB_TOL,
                        "proba[" + i + "][" + j + "]");
            }
        }
    }

    /**
     * Older archives (pre item-66) lack the {@code initialPredictions} key entirely.
     * They must still load and predict (degraded base margin = 0) rather than NPE.
     */
    @Test
    void testFromParamsWithoutInitialPredictionsStillPredicts() {
        RereXGboost model = fitBinary();
        Map<String, Object> params = model.toParams();
        assertTrue(params.containsKey("initialPredictions"), "toParams must persist initialPredictions");
        params.remove("initialPredictions");

        RereXGboost restored = new RereXGboost();
        restored.fromParams(params);
        IMatrix features = binaryFeatures();
        String[] preds = restored.predictBatch(features);
        IMatrix proba = restored.predictProba(features);
        assertEquals(features.rows(), preds.length);
        assertEquals(features.rows(), proba.rows());
        assertEquals(2, proba.cols());
    }

    @Test
    void testToParamsContainsInitialPredictionsMatrix() {
        RereXGboost model = fitBinary();
        Map<String, Object> params = model.toParams();
        Object raw = params.get("initialPredictions");
        assertNotNull(raw, "initialPredictions must be serialized");
        double[][] arr = (double[][]) raw;
        assertEquals(1, arr.length);
        assertEquals(1, arr[0].length); // binary → 1 margin column
    }

    /**
     * Corrupt {@code initialPredictions} (ragged rows / wrong width / null row) must degrade
     * to a zero base margin and still predict — not throw {@link IllegalArgumentException}
     * out of {@code fromParams}. Ragged shapes are reachable: {@code JsonUtil.parseArray}
     * coerces homogeneous {@code double[]} elements to {@code double[][]} even when ragged.
     */
    @Test
    void testFromParamsCorruptInitialPredictionsDegradesToZeroBaseMargin() {
        RereXGboost model = fitBinary();
        IMatrix features = binaryFeatures();

        Object[] corrupt = {
                new double[][]{{1.0, 2.0}, {3.0}},   // ragged rows
                new double[][]{{1.0}, null},          // null row at i>=1
                new double[][]{{1.0, 2.0}},           // wrong width (binary predCols=1)
                new double[][]{{}},                   // zero width
        };
        for (Object bad : corrupt) {
            Map<String, Object> params = model.toParams();
            params.put("initialPredictions", bad);

            RereXGboost restored = new RereXGboost();
            restored.fromParams(params); // must not throw
            String[] preds = restored.predictBatch(features);
            IMatrix proba = restored.predictProba(features);
            assertEquals(features.rows(), preds.length);
            assertEquals(features.rows(), proba.rows());
            assertEquals(2, proba.cols());
        }
    }

    // ==================== Item 21: train accuracy ====================

    @Test
    void testTrainAccuracyComputedAfterFit() {
        RereXGboost model = fitBinary();
        double acc = model.getResult().getTrainAccuracy();
        assertTrue(acc >= 0.0 && acc <= 1.0,
                "train accuracy must be in [0,1] after fit, was " + acc);
        assertNotEquals(-1.0, acc, "ClfResult sentinel -1.0 means accuracy was never computed");
    }

    @Test
    void testTrainAccuracyOnSeparableData() {
        RereXGboost model = fitBinary();
        double acc = model.getResult().getTrainAccuracy();
        assertTrue(acc > 0.5, "separable fixture should score above chance, was " + acc);
    }
}
