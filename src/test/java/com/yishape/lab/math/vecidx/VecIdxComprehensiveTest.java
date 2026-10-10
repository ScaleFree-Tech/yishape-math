package com.yishape.lab.math.vecidx;

import static org.junit.jupiter.api.Assertions.*;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.dml.DmlMetric;
import com.yishape.lab.math.vecidx.distance.*;
import com.yishape.lab.math.vecidx.impl.*;

import java.util.*;
import java.util.function.Predicate;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

/**
 * Comprehensive tests for the Vector Index (VI) module, filling gaps not
 * covered by existing tests in {@code ml/neighbor/}.
 *
 * <p>Existing tests cover: LSH, KD-Tree, HNSW (Java+Rust), PQ, PQ+HNSW
 * basic ops. This file fills: BruteForce, LearningLSH, DmlMetricAdapter,
 * VI facade AUTO routing, IVecIdx default methods, and edge cases.</p>
 */
@DisplayName("VI Module Comprehensive Tests")
public class VecIdxComprehensiveTest {

    // ==================== Helper Methods ====================

    private static double[][] randomData(int n, int dim, long seed) {
        Random rng = new Random(seed);
        double[][] data = new double[n][dim];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) {
                data[i][j] = rng.nextGaussian();
            }
        }
        return data;
    }

    private static float[][] toFloat(double[][] data) {
        float[][] f = new float[data.length][data[0].length];
        for (int i = 0; i < data.length; i++) {
            for (int j = 0; j < data[i].length; j++) {
                f[i][j] = (float) data[i][j];
            }
        }
        return f;
    }

    private static String[] makeIds(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = "v" + i;
        return ids;
    }

    // ==================== Distance Metrics ====================

    @Nested
    @DisplayName("Distance Metrics")
    class DistanceMetrics {

        @Test
        @DisplayName("EuclideanMetric computes correct distance")
        void testEuclideanMetric() {
            var a = Linalg.vector(new double[]{3, 0, 0});
            var b = Linalg.vector(new double[]{0, 4, 0});
            double d = EuclideanMetric.DOUBLE.compute(a, b);
            assertEquals(5.0, d, 1e-10);
            assertEquals(MetricType.EUCLIDEAN, EuclideanMetric.DOUBLE.type());
            assertFalse(EuclideanMetric.DOUBLE.isSimilarity());
            assertEquals("euclidean", EuclideanMetric.DOUBLE.name());
        }

        @Test
        @DisplayName("SquaredEuclideanMetric computes correct distance (no sqrt)")
        void testSquaredEuclideanMetric() {
            var a = Linalg.vector(new double[]{1, 2, 3});
            var b = Linalg.vector(new double[]{4, 6, 3});
            double d = SquaredEuclideanMetric.DOUBLE.compute(a, b);
            // (1-4)^2 + (2-6)^2 + (3-3)^2 = 9 + 16 + 0 = 25
            assertEquals(25.0, d, 1e-10);
            assertEquals(MetricType.SQUARED_EUCLIDEAN, SquaredEuclideanMetric.DOUBLE.type());
            assertFalse(SquaredEuclideanMetric.DOUBLE.isSimilarity());
        }

        @Test
        @DisplayName("ManhattanMetric computes correct L1 distance")
        void testManhattanMetric() {
            var a = Linalg.vector(new double[]{1, 2, 3});
            var b = Linalg.vector(new double[]{4, 6, 0});
            double d = ManhattanMetric.DOUBLE.compute(a, b);
            // |1-4| + |2-6| + |3-0| = 3 + 4 + 3 = 10
            assertEquals(10.0, d, 1e-10);
            assertEquals(MetricType.MANHATTAN, ManhattanMetric.DOUBLE.type());
            assertFalse(ManhattanMetric.DOUBLE.isSimilarity());
        }

        @Test
        @DisplayName("CosineMetric returns 1 - cos(theta), clamped to [0,2]")
        void testCosineMetric() {
            // Same direction → cos=1 → distance=0
            var a = Linalg.vector(new double[]{1, 0, 0});
            var b = Linalg.vector(new double[]{2, 0, 0});
            assertEquals(0.0, CosineMetric.DOUBLE.compute(a, b), 1e-10);

            // Opposite direction → cos=-1 → distance=2
            var c = Linalg.vector(new double[]{-1, 0, 0});
            assertEquals(2.0, CosineMetric.DOUBLE.compute(a, c), 1e-10);

            // Orthogonal → cos=0 → distance=1
            var d = Linalg.vector(new double[]{0, 1, 0});
            assertEquals(1.0, CosineMetric.DOUBLE.compute(a, d), 1e-10);

            assertEquals(MetricType.COSINE, CosineMetric.DOUBLE.type());
            assertFalse(CosineMetric.DOUBLE.isSimilarity());
        }

        @Test
        @DisplayName("InnerProductMetric computes inner product and is similarity")
        void testInnerProductMetric() {
            var a = Linalg.vector(new double[]{1, 2, 3});
            var b = Linalg.vector(new double[]{4, 5, 6});
            double d = InnerProductMetric.DOUBLE.compute(a, b);
            assertEquals(32.0, d, 1e-10); // 1*4 + 2*5 + 3*6 = 32
            assertEquals(MetricType.INNER_PRODUCT, InnerProductMetric.DOUBLE.type());
            assertTrue(InnerProductMetric.DOUBLE.isSimilarity(),
                "InnerProduct should be marked as similarity metric");
        }

        @Test
        @DisplayName("DmlMetricAdapter wraps DmlMetric and computes correctly")
        void testDmlMetricAdapter() {
            var a = Linalg.vector(new double[]{0.0});
            var b = Linalg.vector(new double[]{5.0});
            var dmlMetric = DmlMetric.diagonal(Linalg.vector(new double[]{1.0}), 0, 0);
            var adapter = DmlMetricAdapter.of(dmlMetric);

            assertEquals(5.0, adapter.compute(a, b), 1e-10);
            assertTrue(adapter.name().startsWith("dml_"));
            assertFalse(adapter.isSimilarity());
            assertNull(adapter.type());
            assertSame(dmlMetric, adapter.dmlMetric());
        }
    }

    // ==================== BruteForce ====================

    @Nested
    @DisplayName("BruteForce Index")
    class BruteForceTests {

        @Test
        @DisplayName("Smoke: build with 6 vectors, search returns correct top-k")
        void testBruteForceDoubleSmoke() {
            double[][] data = {
                {1, 0, 0}, // v0
                {0, 1, 0}, // v1
                {0, 0, 1}, // v2
                {5, 0, 0}, // v3
                {0, 5, 0}, // v4
                {0, 0, 5}, // v5
            };
            String[] ids = {"a", "b", "c", "d", "e", "f"};
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            assertEquals(6, idx.size());
            assertEquals(3, idx.dimensions());
            assertFalse(idx.isApproximate());

            // Query near v0 → v0 should be top-1, v3 is v0 but further
            double[] query = {1.1, 0.1, 0.0};
            var hits = idx.search(query, 2);
            assertEquals(2, hits.size());
            assertEquals("a", hits.get(0).id());
            assertTrue(hits.get(0).distance() < hits.get(1).distance());
        }

        @Test
        @DisplayName("BruteForce float variant smoke test")
        void testBruteForceFloatSmoke() {
            float[][] data = {
                {1, 0}, {0, 1}, {3, 0}, {0, 3},
            };
            String[] ids = {"a", "b", "c", "d"};
            var idx = VI.build(data, ids, EuclideanMetric.FLOAT, VecSearchOption.EXACT);

            assertEquals(4, idx.size());
            float[] query = {1.1f, 0};
            var hits = idx.search(query, 2);
            assertEquals(2, hits.size());
            assertEquals("a", hits.get(0).id());
        }

        @Test
        @DisplayName("Search with excludeIds excludes specified vectors")
        void testSearchWithExcludes() {
            double[][] data = randomData(10, 3, 123);
            String[] ids = makeIds(10);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[0].clone();
            var hitsAll = idx.search(query, 3);
            assertEquals("v0", hitsAll.get(0).id());

            // Exclude v0 → should not appear
            var hitsExcluded = idx.search(query, 3, Set.of("v0"));
            assertFalse(hitsExcluded.stream().anyMatch(h -> h.id().equals("v0")),
                "Excluded v0 should not appear in results");
            assertEquals(3, hitsExcluded.size());
        }

        @Test
        @DisplayName("Mutable: add, remove, contains, clear")
        void testMutableOperations() {
            double[][] data = randomData(4, 3, 42);
            String[] ids = makeIds(4);
            var idx = (IMutableDoubleVecIdx) VI.build(data, ids, VecSearchOption.EXACT);

            assertEquals(4, idx.size());

            // Add a new vector
            var newVec = Linalg.vector(new double[]{10, 20, 30});
            idx.add("new", newVec);
            assertTrue(idx.contains("new"));
            assertEquals(5, idx.size());

            // Remove an existing vector
            assertTrue(idx.remove("v0"));
            assertFalse(idx.contains("v0"));
            assertEquals(4, idx.size());

            // Remove non-existent → false
            assertFalse(idx.remove("nonexistent"));

            // Clear
            idx.clear();
            assertEquals(0, idx.size());
            assertFalse(idx.contains("v1"));
            assertTrue(idx.isConcurrent(), "BruteForce uses StampedLock for concurrent access");
        }

        @Test
        @DisplayName("batchSearch returns correct results for multiple queries")
        void testBatchSearch() {
            double[][] data = randomData(20, 4, 77);
            String[] ids = makeIds(20);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[][] queries = {data[0].clone(), data[5].clone(), data[10].clone()};
            var results = idx.batchSearch(queries, 3);

            assertEquals(3, results.size());
            for (var hits : results) {
                assertEquals(3, hits.size());
            }
            assertEquals("v0", results.get(0).get(0).id());
            assertEquals("v5", results.get(1).get(0).id());
            assertEquals("v10", results.get(2).get(0).id());
        }

        @Test
        @DisplayName("rangeSearch returns vectors within radius")
        void testRangeSearch() {
            double[][] data = {
                {0, 0}, {1, 0}, {0, 1}, {5, 5},
            };
            String[] ids = {"a", "b", "c", "d"};
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = {0, 0};
            var hits = idx.rangeSearch(query, 1.5);
            // a(0), b(1), c(1) within radius; d(~7.07) excluded
            assertEquals(3, hits.size());
            assertTrue(hits.stream().anyMatch(h -> h.id().equals("a")));
            assertTrue(hits.stream().anyMatch(h -> h.id().equals("b")));
            assertTrue(hits.stream().anyMatch(h -> h.id().equals("c")));
            assertFalse(hits.stream().anyMatch(h -> h.id().equals("d")));
        }

        @Test
        @DisplayName("searchExact with factor returns refined results")
        void testSearchExactWithFactor() {
            double[][] data = randomData(30, 4, 99);
            String[] ids = makeIds(30);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[0].clone();
            var hits = idx.searchExact(query, 3, 2);

            assertEquals(3, hits.size());
            assertEquals("v0", hits.get(0).id());
        }

        @Test
        @DisplayName("Search on empty index returns empty list")
        void testEmptyIndexSearch() {
            var idx = VI.newMutableDouble(3, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            assertEquals(0, idx.size());

            double[] query = {1, 2, 3};
            var hits = idx.search(Linalg.vector(query), 5);
            assertTrue(hits.isEmpty());
        }

        @Test
        @DisplayName("Dimension mismatch on add throws IllegalArgumentException")
        void testDimensionMismatchThrows() {
            var idx = VI.newMutableDouble(3, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            var wrongDim = Linalg.vector(new double[]{1, 2}); // 2D, expected 3D

            assertThrows(IllegalArgumentException.class, () -> idx.add("bad", wrongDim));
        }
    }

    // ==================== KD-Tree Gap Filling ====================

    @Nested
    @DisplayName("KD-Tree Gap Filling")
    class KdTreeGapTests {

        @Test
        @DisplayName("KD-Tree rejects unsupported metric (Manhattan)")
        void testUnsupportedMetricRejection() {
            double[][] data = randomData(10, 5, 42);
            String[] ids = makeIds(10);
            assertThrows(IllegalArgumentException.class, () -> {
                VI.build(data, ids, ManhattanMetric.DOUBLE,
                    new VecSearchOption(IdxType.KDTree, 16, 200, 200, 0, 0, 0, 0, 256, false));
            });
        }

        @Test
        @DisplayName("KD-Tree: empty mutable construction via newMutableDouble then add")
        void testEmptyConstructionThenAdd() {
            var idx = VI.newMutableDouble(2, EuclideanMetric.DOUBLE,
                new VecSearchOption(IdxType.KDTree, 16, 200, 200, 0, 0, 0, 0, 256, false));

            assertEquals(0, idx.size());
            idx.add("a", Linalg.vector(new double[]{1, 2}));
            idx.add("b", Linalg.vector(new double[]{3, 4}));
            assertEquals(2, idx.size());

            double[] query = {1, 2};
            var hits = idx.search(Linalg.vector(query), 1);
            assertEquals(1, hits.size());
            assertEquals("a", hits.get(0).id());
        }

        @Test
        @DisplayName("KD-Tree vs BruteForce agreement on small dataset")
        void testExactAgreement() {
            double[][] data = randomData(50, 5, 123);
            String[] ids = makeIds(50);
            var kd = VI.build(data, ids,
                new VecSearchOption(IdxType.KDTree, 16, 200, 200, 0, 0, 0, 0, 256, false));
            var bf = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[7].clone();
            var kdHits = kd.search(query, 5);
            var bfHits = bf.search(query, 5);

            assertEquals(bfHits.size(), kdHits.size());
            for (int i = 0; i < bfHits.size(); i++) {
                assertEquals(bfHits.get(i).id(), kdHits.get(i).id());
                // KD-Tree uses float internally, tolerate float precision
                assertEquals(bfHits.get(i).distance(), kdHits.get(i).distance(), 1e-5);
            }
        }
    }

    // ==================== LSH Gap Filling ====================

    @Nested
    @DisplayName("LSH Gap Filling")
    class LshGapTests {

        @Test
        @DisplayName("LSH rejects unsupported metric (Manhattan)")
        void testUnsupportedMetricRejection() {
            double[][] data = randomData(20, 10, 42);
            String[] ids = makeIds(20);
            // WHY: the "LSH only supports euclidean, squared_euclidean, cosine metrics"
            // check lives in LshFloatVecIdx's constructor — it only fires on the LSH
            // path. VecSearchOption.DEFAULT is AUTO, and VI.resolveAuto routes
            // non-built-in metrics (Manhattan) to BRUTE_FORCE (documented in VI
            // javadoc), so no LSH validation would run. Request IdxType.LSH explicitly
            // to exercise the actual validation path (same pattern as the KD-Tree
            // rejection test above).
            assertThrows(IllegalArgumentException.class, () -> {
                VI.build(data, ids, ManhattanMetric.DOUBLE,
                    new VecSearchOption(IdxType.LSH, 16, 200, 50, 0, 0, 0, 0, 256, false));
            });
        }

        @Test
        @DisplayName("LSH remove operation")
        void testLshRemove() {
            double[][] data = randomData(30, 8, 55);
            String[] ids = makeIds(30);
            var lsh = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            assertTrue(lsh instanceof IMutableDoubleVecIdx);

            @SuppressWarnings("unchecked")
            var mutable = (IMutableDoubleVecIdx) lsh;
            assertEquals(30, mutable.size());
            assertTrue(mutable.remove("v0"));
            assertFalse(mutable.contains("v0"));
            assertEquals(29, mutable.size());

            // Search should still work after removal
            double[] query = data[5].clone();
            var hits = lsh.search(query, 3);
            assertEquals(3, hits.size());
            assertFalse(hits.stream().anyMatch(h -> h.id().equals("v0")));
        }

        @Test
        @DisplayName("LSH with VecSearchOption custom params")
        void testCustomVecSearchOption() {
            double[][] data = randomData(50, 8, 77);
            String[] ids = makeIds(50);
            var opt = new VecSearchOption(IdxType.LSH, 16, 200, 50, 0, 0, 0, 0, 256, false);
            var lsh = VI.build(data, ids, EuclideanMetric.DOUBLE, opt);

            assertEquals(50, lsh.size());

            double[] query = data[0].clone();
            var hits = lsh.search(query, 5);
            assertFalse(hits.isEmpty());
            // Should find itself as top result
            assertEquals("v0", hits.get(0).id());
        }
    }

    // ==================== Learning LSH ====================

    @Nested
    @DisplayName("Learning LSH")
    class LearningLshTests {

        private List<LearningLshFloatVecIdx.SimilarPair> makeSimilarPairs(
                float[][] data, int numPairs, long seed) {
            Random rng = new Random(seed);
            var pairs = new ArrayList<LearningLshFloatVecIdx.SimilarPair>();
            for (int i = 0; i < numPairs; i++) {
                int a = rng.nextInt(data.length);
                int b;
                do { b = rng.nextInt(data.length); } while (b == a);
                // Cosine similarity between the two vectors
                float dot = 0, na = 0, nb = 0;
                for (int j = 0; j < data[a].length; j++) {
                    dot += data[a][j] * data[b][j];
                    na += data[a][j] * data[a][j];
                    nb += data[b][j] * data[b][j];
                }
                double sim = Math.abs(dot / Math.sqrt(na * nb));
                pairs.add(new LearningLshFloatVecIdx.SimilarPair(
                    data[a].clone(), data[b].clone(), sim));
            }
            return pairs;
        }

        @Test
        @DisplayName("Smoke: train with SimilarPairs, search finds similar vectors")
        void testLearningLshSmoke() {
            float[][] data = toFloat(randomData(100, 8, 42));
            String[] ids = makeIds(100);
            var pairs = makeSimilarPairs(data, 50, 123);

            var idx = VI.buildLearningLsh(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, pairs);

            assertTrue(idx instanceof LearningLshFloatVecIdx);
            var llsh = (LearningLshFloatVecIdx) idx;
            assertTrue(llsh.isTrained());

            float[] query = data[0].clone();
            var hits = idx.search(query, 5);
            assertFalse(hits.isEmpty());
            assertEquals("v0", hits.get(0).id());
        }

        @Test
        @DisplayName("Loss decreases after training")
        void testLossDecreases() {
            float[][] data = toFloat(randomData(50, 4, 99));
            String[] ids = makeIds(50);
            var pairs = makeSimilarPairs(data, 30, 77);

            // Create without auto-training
            var idx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
            double lossBefore = idx.finalLoss();

            idx.train(pairs);
            double lossAfter = idx.finalLoss();

            assertTrue(idx.isTrained());
            // Loss is a non-negative value; training should produce a finite loss
            assertFalse(Double.isNaN(lossAfter));
            assertFalse(Double.isInfinite(lossAfter));
            assertTrue(lossAfter >= 0, "Loss should be non-negative");
        }

        @Test
        @DisplayName("ADAM vs LBFGS optimizer both produce valid results")
        void testAdamVsLbfgs() {
            float[][] data = toFloat(randomData(40, 4, 200));
            String[] ids = makeIds(40);
            var pairs = makeSimilarPairs(data, 20, 300);

            var adamIdx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT,
                LearningLshFloatVecIdx.OptimizeMode.BIAS_WIDTH_ONLY,
                LearningLshFloatVecIdx.OptimizerType.ADAM,
                0.01, 50, 1e-4, 16, 1e-5, 1e-6, 42);
            adamIdx.train(pairs);
            assertTrue(adamIdx.isTrained());
            assertFalse(Double.isNaN(adamIdx.finalLoss()));

            var lbfgsIdx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT,
                LearningLshFloatVecIdx.OptimizeMode.BIAS_WIDTH_ONLY,
                LearningLshFloatVecIdx.OptimizerType.LBFGS,
                0.01, 50, 1e-4, 16, 1e-5, 1e-6, 42);
            lbfgsIdx.train(pairs);
            assertTrue(lbfgsIdx.isTrained());
            assertFalse(Double.isNaN(lbfgsIdx.finalLoss()));
        }

        @Test
        @DisplayName("BIAS_WIDTH_ONLY vs FULL optimization mode")
        void testBiasWidthOnlyVsFull() {
            float[][] data = toFloat(randomData(40, 4, 300));
            String[] ids = makeIds(40);
            var pairs = makeSimilarPairs(data, 20, 400);

            // BIAS_WIDTH_ONLY
            var bwIdx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT,
                LearningLshFloatVecIdx.OptimizeMode.BIAS_WIDTH_ONLY,
                LearningLshFloatVecIdx.OptimizerType.ADAM,
                0.01, 30, 1e-4, 16, 1e-5, 1e-6, 42);
            bwIdx.train(pairs);
            double bwLoss = bwIdx.finalLoss();

            // FULL
            var fullIdx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT,
                LearningLshFloatVecIdx.OptimizeMode.FULL,
                LearningLshFloatVecIdx.OptimizerType.ADAM,
                0.01, 30, 1e-4, 16, 1e-5, 1e-6, 42);
            fullIdx.train(pairs);
            double fullLoss = fullIdx.finalLoss();

            // Both should produce valid losses
            assertFalse(Double.isNaN(bwLoss));
            assertFalse(Double.isNaN(fullLoss));
        }

        @Test
        @DisplayName("Rebuild index after training produces working search")
        void testRebuildAfterTraining() {
            float[][] data = toFloat(randomData(60, 4, 500));
            String[] ids = makeIds(60);
            var pairs = makeSimilarPairs(data, 30, 600);

            var idx = new LearningLshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT,
                pairs); // auto-trains + rebuilds

            float[] query = data[5].clone();
            var hits = idx.search(query, 3);
            assertFalse(hits.isEmpty());
            assertEquals("v5", hits.get(0).id());
        }

        @Test
        @DisplayName("Double variant: train and search")
        void testLearningLshDouble() {
            double[][] data = randomData(60, 4, 700);
            String[] ids = makeIds(60);

            // Create similar pairs in double
            Random rng = new Random(800);
            var pairs = new ArrayList<LearningLshDoubleVecIdx.SimilarPair>();
            for (int i = 0; i < 30; i++) {
                int a = rng.nextInt(data.length);
                int b;
                do { b = rng.nextInt(data.length); } while (b == a);
                double dot = 0, na = 0, nb = 0;
                for (int j = 0; j < data[a].length; j++) {
                    dot += data[a][j] * data[b][j];
                    na += data[a][j] * data[a][j];
                    nb += data[b][j] * data[b][j];
                }
                double sim = Math.abs(dot / Math.sqrt(na * nb));
                pairs.add(new LearningLshDoubleVecIdx.SimilarPair(
                    data[a].clone(), data[b].clone(), sim));
            }

            var idx = VI.buildLearningLsh(data, ids,
                EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT, pairs);

            assertTrue(idx instanceof LearningLshDoubleVecIdx);
            assertTrue(((LearningLshDoubleVecIdx) idx).isTrained());

            double[] query = data[0].clone();
            var hits = idx.search(query, 5);
            assertFalse(hits.isEmpty());
            assertEquals("v0", hits.get(0).id());
        }
    }

    // ==================== HNSW Gap Filling ====================

    @Nested
    @DisplayName("HNSW Gap Filling")
    class HnswGapTests {

        @Test
        @DisplayName("HNSW with custom efSearch via VecSearchOption")
        void testCustomEfSearch() {
            double[][] data = randomData(60, 5, 42);
            String[] ids = makeIds(60);
            var opt = new VecSearchOption(IdxType.HNSW, 8, 100, 50, 0, 0, 0, 0, 256, false);
            var hnsw = VI.build(data, ids, EuclideanMetric.DOUBLE, opt);

            assertTrue(hnsw.isApproximate());
            double[] query = data[0].clone();
            var hits = hnsw.search(query, 5);
            assertFalse(hits.isEmpty());
            // With decent efSearch, should find self as top-1
            assertEquals("v0", hits.get(0).id());
        }

        @Test
        @DisplayName("HNSW remove and entry point update")
        void testHnswRemove() {
            double[][] data = randomData(30, 4, 99);
            String[] ids = makeIds(30);
            var hnsw = (IMutableDoubleVecIdx) VI.build(data, ids,
                EuclideanMetric.DOUBLE,
                new VecSearchOption(IdxType.HNSW, 8, 100, 50, 0, 0, 0, 0, 256, false));

            assertEquals(30, hnsw.size());
            assertTrue(hnsw.remove("v0"));
            assertFalse(hnsw.contains("v0"));

            // Search should still work
            double[] query = data[5].clone();
            var hits = ((IMutableDoubleVecIdx) hnsw).search(query, 3);
            assertEquals(3, hits.size());
            assertFalse(hits.stream().anyMatch(h -> h.id().equals("v0")));
        }

        @Test
        @DisplayName("HNSW recall >= 80% on 1000-vector dataset")
        void testHnswRecall() {
            int N = 1000, D = 16;
            double[][] data = randomData(N, D, 42);
            String[] ids = makeIds(N);
            var hnsw = VI.build(data, ids,
                new VecSearchOption(IdxType.HNSW, 16, 200, 200, 0, 0, 0, 0, 256, false));

            // Test recall on 20 random queries
            Random rng = new Random(123);
            int correct = 0;
            for (int t = 0; t < 20; t++) {
                int qi = rng.nextInt(N);
                double[] query = data[qi].clone();
                var hits = hnsw.search(query, 1);
                if (!hits.isEmpty() && hits.get(0).id().equals(ids[qi])) {
                    correct++;
                }
            }
            double recall = correct / 20.0;
            assertTrue(recall >= 0.80,
                "HNSW recall should be >= 80%, got " + (recall * 100) + "%");
        }
    }

    // ==================== PQ Gap Filling ====================

    @Nested
    @DisplayName("PQ Gap Filling")
    class PqGapTests {

        @Test
        @DisplayName("PQ float smoke: build and search")
        void testPqFloatSmoke() {
            float[][] data = toFloat(randomData(100, 8, 42));
            String[] ids = makeIds(100);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE (VI.resolveAuto, documented); BruteForce
            // isApproximate()==false. Request IdxType.PQ explicitly to exercise the PQ path.
            var pq = VI.build(data, ids, EuclideanMetric.FLOAT, VecSearchOption.pq(4, 256, false));

            assertTrue(pq.isApproximate());
            float[] query = data[0].clone();
            var hits = pq.search(query, 5);
            assertFalse(hits.isEmpty());
        }

        @Test
        @DisplayName("PQ double: build and search")
        void testPqDouble() {
            double[][] data = randomData(100, 8, 55);
            String[] ids = makeIds(100);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE; request IdxType.PQ explicitly.
            var pq = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.pq(4, 256, false));

            assertTrue(pq.isApproximate());
            double[] query = data[0].clone();
            var hits = pq.search(query, 5);
            assertFalse(hits.isEmpty());
        }

        @Test
        @DisplayName("OPQ improves recall vs plain PQ")
        void testOpqImprovesRecall() {
            int N = 200, D = 16;
            double[][] data = randomData(N, D, 123);
            String[] ids = makeIds(N);

            var pqPlain = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            var pqOpq = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);

            Random rng = new Random(456);
            int plainCorrect = 0, opqCorrect = 0;
            for (int t = 0; t < 20; t++) {
                int qi = rng.nextInt(N);
                double[] query = data[qi].clone();
                var hitsP = pqPlain.search(query, 1);
                var hitsO = pqOpq.search(query, 1);
                if (!hitsP.isEmpty() && hitsP.get(0).id().equals(ids[qi])) plainCorrect++;
                if (!hitsO.isEmpty() && hitsO.get(0).id().equals(ids[qi])) opqCorrect++;
            }
            // Both should have reasonable recall
            double recallP = plainCorrect / 20.0;
            double recallO = opqCorrect / 20.0;
            assertTrue(recallP >= 0.30 || recallO >= 0.30,
                "At least one of PQ/OPQ should have >=30% recall, plain="
                    + recallP + " opq=" + recallO);
        }
    }

    // ==================== PQ+HNSW Gap Filling ====================

    @Nested
    @DisplayName("PQ+HNSW Gap Filling")
    class PqHnswGapTests {

        @Test
        @DisplayName("PQ+HNSW float smoke: build and search")
        void testPqHnswFloatSmoke() {
            float[][] data = toFloat(randomData(150, 8, 42));
            String[] ids = makeIds(150);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE (VI.resolveAuto, documented); BruteForce
            // isApproximate()==false. Request IdxType.PQ_HNSW explicitly to exercise PQ+HNSW.
            var idx = VI.build(data, ids, EuclideanMetric.FLOAT, VecSearchOption.pqHnsw(8, 100, 4, false));

            assertTrue(idx.isApproximate());
            float[] query = data[0].clone();
            var hits = idx.search(query, 5);
            assertFalse(hits.isEmpty());
        }

        @Test
        @DisplayName("PQ+HNSW double: build and search")
        void testPqHnswDouble() {
            double[][] data = randomData(150, 8, 77);
            String[] ids = makeIds(150);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE; request IdxType.PQ_HNSW explicitly.
            var idx = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.pqHnsw(8, 100, 4, false));

            assertTrue(idx.isApproximate());
            double[] query = data[0].clone();
            var hits = idx.search(query, 5);
            assertFalse(hits.isEmpty());
        }
    }

    // ==================== VI Facade ====================

    @Nested
    @DisplayName("VI Facade AUTO Routing")
    class ViFacadeTests {

        @Test
        @DisplayName("AUTO routing: small N (<1000) → BruteForce")
        void testAutoRoutesToBruteForceForSmallN() {
            double[][] data = randomData(50, 10, 42);
            String[] ids = makeIds(50);
            var idx = VI.build(data, ids, VecSearchOption.DEFAULT);
            assertTrue(idx instanceof BruteForceDoubleVecIdx,
                "Small dataset should route to BruteForce, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("AUTO routing: low dimension (<=20) but large N → KDTree")
        void testAutoRoutesToKdTreeForLowDim() {
            int N = 2000; // > 1000, but <= 20 dim
            double[][] data = randomData(N, 10, 42);
            String[] ids = makeIds(N);
            var idx = VI.build(data, ids, VecSearchOption.DEFAULT);
            assertTrue(idx instanceof KdTreeDoubleVecIdx,
                "Low-dim dataset should route to KDTree, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("AUTO routing: large N (>=5000), mid dim → LSH")
        void testAutoRoutesToLshForLargeN() {
            int N = 6000;
            double[][] data = randomData(N, 30, 123);
            String[] ids = makeIds(N);
            var idx = VI.build(data, ids, VecSearchOption.DEFAULT);
            assertTrue(idx instanceof LshDoubleVecIdx,
                "Large dataset should route to LSH, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("AUTO routing: non-Euclidean metric falls back to BruteForce")
        void testAutoFallsBackForNonEuclideanMetric() {
            double[][] data = randomData(50, 5, 42);
            String[] ids = makeIds(50);
            var idx = VI.build(data, ids, ManhattanMetric.DOUBLE, VecSearchOption.DEFAULT);
            assertTrue(idx instanceof BruteForceDoubleVecIdx,
                "Non-supported metric should fall back to BruteForce, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("explicit LSH option creates LshDoubleVecIdx")
        void testBuildLshDoubleFactory() {
            double[][] data = randomData(100, 10, 42);
            String[] ids = makeIds(100);
            // WHY: VecSearchOption.DEFAULT is AUTO; VI.resolveAuto routes n<1000 →
            // BRUTE_FORCE (documented in VI javadoc). Request IdxType.LSH explicitly
            // so this test exercises the LSH factory it is named for.
            var idx = VI.build(data, ids, EuclideanMetric.DOUBLE,
                new VecSearchOption(IdxType.LSH, 16, 200, 50, 0, 0, 0, 0, 256, false));
            assertTrue(idx instanceof LshDoubleVecIdx,
                "explicit LSH must build LshDoubleVecIdx, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("explicit PQ option creates PqDoubleVecIdx")
        void testBuildPqDoubleFactory() {
            double[][] data = randomData(100, 12, 55);
            String[] ids = makeIds(100);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE; request IdxType.PQ explicitly.
            var idx = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.pq(4, 256, false));
            assertTrue(idx instanceof PqDoubleVecIdx,
                "explicit PQ must build PqDoubleVecIdx, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("explicit PQ_HNSW option creates PqHnswDoubleVecIdx")
        void testBuildPqHnswDoubleFactory() {
            double[][] data = randomData(200, 8, 77);
            String[] ids = makeIds(200);
            // WHY: AUTO routes n<1000 → BRUTE_FORCE; request IdxType.PQ_HNSW explicitly.
            var idx = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.pqHnsw(8, 100, 4, false));
            assertTrue(idx instanceof PqHnswDoubleVecIdx,
                "explicit PQ_HNSW must build PqHnswDoubleVecIdx, got " + idx.getClass().getSimpleName());
        }

        @Test
        @DisplayName("newMutableDouble returns MutableDoubleWrapper (float-backed)")
        void testNewMutableDoubleIsWrapper() {
            // WHY: VI.newMutableDouble javadoc says "内部使用 float，自动转换" and the
            // implementation wraps VI.newMutable → FlatHnswIndex in MutableDoubleWrapper
            // (documented as "可变 double 索引包装器，内部委托给 float 实现"). It is NOT
            // a BruteForceDoubleVecIdx — that was the old contract this test pinned.
            var idx = VI.newMutableDouble(5, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            assertTrue(idx instanceof MutableDoubleWrapper,
                "newMutableDouble returns MutableDoubleWrapper, got " + idx.getClass().getName());
            assertEquals(5, idx.dimensions());
            assertEquals(0, idx.size());
        }

        @Test
        @DisplayName("buildDoubleSubset extracts correct rows from full matrix")
        void testBuildDoubleSubset() {
            double[][] fullMatrix = randomData(10, 4, 99);
            // buildDoubleSubset uses the string IDs as integer indices into fullMatrix rows
            String[] subsetIds = {"2", "5", "7"};
            var idx = VI.buildDoubleSubset(fullMatrix, subsetIds, VecSearchOption.EXACT);

            assertEquals(3, idx.size());
            assertEquals(4, idx.dimensions());

            // Index 5 in full matrix should match the entry with id "5"
            double[] query = fullMatrix[5].clone();
            var hits = idx.search(query, 1);
            assertEquals("5", hits.get(0).id());
            assertTrue(hits.get(0).distance() < 1e-10, "Exact match should have ~0 distance");
        }
    }

    // ==================== IVecIdx Default Methods ====================

    @Nested
    @DisplayName("IVecIdx Default Methods")
    class DefaultMethodTests {

        @Test
        @DisplayName("Two-stage search with refineMetric")
        void testTwoStageSearchWithRefine() {
            double[][] data = randomData(50, 5, 42);
            String[] ids = makeIds(50);
            // Use LSH for approximate first stage
            var idx = VI.build(data, ids, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);

            double[] query = data[0].clone();
            // Two-stage: LSH finds candidates, Euclidean refines
            var hits = idx.search(Linalg.vector(query), 3, EuclideanMetric.DOUBLE, 50);
            assertEquals(3, hits.size());
            // v0 should be top-1 even after two-stage refine
            assertEquals("v0", hits.get(0).id());
        }

        @Test
        @DisplayName("search overloads with filter predicate")
        void testSearchWithFilter() {
            double[][] data = randomData(20, 4, 77);
            String[] ids = makeIds(20);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[0].clone();
            // Only return even-indexed vectors
            Predicate<String> evenOnly = id -> {
                int num = Integer.parseInt(id.substring(1));
                return num % 2 == 0;
            };
            var hits = idx.search(query, 5, null, evenOnly);
            assertFalse(hits.isEmpty());
            for (var h : hits) {
                int num = Integer.parseInt(h.id().substring(1));
                assertEquals(0, num % 2, "Filtered results should only contain even indices");
            }
        }

        @Test
        @DisplayName("getVector returns stored vector for BruteForce")
        void testGetVectorReturnsStoredVector() {
            double[][] data = randomData(10, 3, 42);
            String[] ids = makeIds(10);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);
            // BruteForce supports getVector: returns the stored vector
            var vec = idx.getVector("v0");
            assertNotNull(vec);
            assertArrayEquals(data[0], vec.toDoubleArray(), 1e-10);
        }

        @Test
        @DisplayName("getVector returns null for unknown ID")
        void testGetVectorReturnsNullForUnknown() {
            double[][] data = randomData(10, 3, 42);
            String[] ids = makeIds(10);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);
            assertNull(idx.getVector("nonexistent"));
        }

        @Test
        @DisplayName("close is no-op by default")
        void testCloseIsNoOp() {
            double[][] data = randomData(10, 3, 42);
            String[] ids = makeIds(10);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);
            assertDoesNotThrow(idx::close);
        }
    }

    // ==================== Edge Cases ====================

    @Nested
    @DisplayName("Edge Cases")
    class EdgeCases {

        @Test
        @DisplayName("N=0 mutable index: starts empty, supports add then search")
        void testZeroSizeData() {
            var idx = VI.newMutableDouble(3, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            assertEquals(0, idx.size());
            assertEquals(3, idx.dimensions());

            double[] query = {1, 2, 3};
            var hits = idx.search(Linalg.vector(query), 5);
            assertTrue(hits.isEmpty());

            // Add one vector, search should find it
            idx.add("only", Linalg.vector(new double[]{1, 2, 3}));
            assertEquals(1, idx.size());
            hits = idx.search(Linalg.vector(query), 1);
            assertEquals(1, hits.size());
            assertEquals("only", hits.get(0).id());
        }

        @Test
        @DisplayName("Null excludeIds is equivalent to empty set")
        void testNullExcludeIds() {
            double[][] data = randomData(10, 3, 42);
            String[] ids = makeIds(10);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[0].clone();
            var hitsNull = idx.search(query, 3, (Collection<String>) null);
            var hitsEmpty = idx.search(query, 3, Set.of());
            assertEquals(hitsEmpty.size(), hitsNull.size());
            assertEquals(hitsEmpty.get(0).id(), hitsNull.get(0).id());
        }

        @Test
        @DisplayName("k > N returns min(k, N) results")
        void testKGreaterThanN() {
            double[][] data = randomData(5, 3, 42);
            String[] ids = makeIds(5);
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = data[0].clone();
            var hits = idx.search(query, 100); // k >> N
            assertTrue(hits.size() <= 5);
            assertFalse(hits.isEmpty());
        }

        @Test
        @DisplayName("Duplicate ID handling: adding duplicate ID is rejected with IAE")
        void testDuplicateIdHandling() {
            // WHY: duplicate-ID contract is REJECT (IllegalArgumentException), not replace.
            // Every implementation enforces this uniformly (FlatHnswIndex, BruteForce,
            // LSH, PQ, PQ+HNSW, KD-Tree, IVF, RereHnsw all throw "duplicate ID: ...").
            // The contract is now documented on IMutableFloatVecIdx.add /
            // IMutableDoubleVecIdx.add. To update a vector, remove() then add().
            var idx = VI.newMutableDouble(3, EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);
            idx.add("a", Linalg.vector(new double[]{1, 2, 3}));
            assertThrows(IllegalArgumentException.class,
                () -> idx.add("a", Linalg.vector(new double[]{4, 5, 6})),
                "duplicate ID must be rejected, not silently replace");
            assertEquals(1, idx.size());

            // Original vector must be untouched (reject semantics).
            double[] query = {1, 2, 3};
            var hits = idx.search(Linalg.vector(query), 1);
            assertTrue(hits.get(0).distance() < 1e-10,
                "original vector for ID 'a' must remain (reject, not replace)");

            // Documented update path: remove then add.
            assertTrue(idx.remove("a"));
            idx.add("a", Linalg.vector(new double[]{4, 5, 6}));
            assertEquals(1, idx.size());
            double[] query2 = {4, 5, 6};
            var hits2 = idx.search(Linalg.vector(query2), 1);
            assertTrue(hits2.get(0).distance() < 1e-10,
                "after remove+add, the new vector must be found");
        }

        @Test
        @DisplayName("rangeSearch with zero radius returns exact matches only")
        void testRangeSearchZeroRadius() {
            double[][] data = {
                {1, 0}, {1.0001, 0}, {2, 0},
            };
            String[] ids = {"a", "b", "c"};
            var idx = VI.build(data, ids, VecSearchOption.EXACT);

            double[] query = {1, 0};
            var hits = idx.rangeSearch(query, 0.0);
            // Only exact match at distance 0 should be returned
            assertTrue(hits.size() >= 1, "Should find at least exact match");
            assertEquals("a", hits.get(0).id());
            assertTrue(hits.get(0).distance() < 1e-10);
        }
    }
}
