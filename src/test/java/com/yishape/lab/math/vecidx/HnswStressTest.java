package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.distance.CosineMetric;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.distance.SquaredEuclideanMetric;
import com.yishape.lab.math.vecidx.impl.FlatHnswIndex;
import com.yishape.lab.math.vecidx.impl.HnswBinaryFormat;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.function.Predicate;
import com.yishape.lab.math.vecidx.impl.RereHnswFloatVecIdx;

import static org.junit.jupiter.api.Assertions.*;

/**
 * HNSW 持久化 + 内存优化的严苛测试。
 *
 * <p>覆盖角度：二进制格式字节级校验、flat vs original 一致性、
 * 高维/大规模边界、LRU 缓存行为、文件损坏容错、并发安全、
 * ID 边界、度量正确性、内存压力、重复 save/load。</p>
 */
class HnswStressTest {

    // ==================== 1. 二进制格式字节级校验 ====================

    @Test
    void binaryFormat_headerMagicAndVersion(@TempDir Path dir) throws IOException {
        float[][] data = {{1, 2}, {3, 4}};
        String[] ids = {"a", "b"};
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);

        byte[] metaBytes = Files.readAllBytes(dir.resolve("index.vec.meta"));
        assertTrue(metaBytes.length >= 48, "Meta header must be >= 48 bytes");
        assertEquals('V', metaBytes[0]);
        assertEquals('E', metaBytes[1]);
        assertEquals('C', metaBytes[2]);
        assertEquals('I', metaBytes[3]);

        ByteBuffer buf = ByteBuffer.wrap(metaBytes).order(ByteOrder.LITTLE_ENDIAN);
        buf.position(4); // skip magic
        assertEquals(2, buf.getInt(), "Version must be 2");
        assertEquals(2, buf.getInt(), "N must be 2");
        assertEquals(2, buf.getInt(), "dim must be 2");
        idx.close();
    }

    @Test
    void binaryFormat_vectorsFileExactSize(@TempDir Path dir) throws IOException {
        int n = 100, dim = 37; // 非对齐维度
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);

        long vecSize = Files.size(dir.resolve("index.vec.vectors"));
        assertEquals((long) n * dim * 4, vecSize,
                "Vectors file must be exactly N*dim*4 bytes");
        idx.close();
    }

    @Test
    void binaryFormat_graphFileIntegrity(@TempDir Path dir) throws IOException {
        float[][] data = randomVectors(200, 16, 42);
        String[] ids = sequentialIds(200);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);

        byte[] graphBytes = Files.readAllBytes(dir.resolve("index.vec.graph"));
        ByteBuffer buf = ByteBuffer.wrap(graphBytes).order(ByteOrder.LITTLE_ENDIAN);
        int M = buf.getInt();
        int M0 = buf.getInt();
        int totalSlots = buf.getInt();
        assertTrue(M > 0, "M must be positive");
        assertEquals(2 * M, M0, "M0 must be 2*M");
        assertTrue(totalSlots > 0, "totalSlots must be positive");

        // graph file size = 16(header) + N(levelCounts) + (N+1)*4(offsets) + totalSlots*4(neighbors)
        int expectedSize = 16 + 200 + (201 * 4) + totalSlots * 4;
        assertEquals(expectedSize, graphBytes.length, "Graph file size must match expected");
        idx.close();
    }

    // ==================== 2. Flat vs Original 精确一致性 ====================

    @Test
    void flatVsOriginal_identicalSearchResults() {
        // 用固定种子，比较 FlatHnswIndex 和 RereHnswFloatVecIdx 的搜索结果
        int n = 1000, dim = 32;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);
        VecSearchOption opts = VecSearchOption.DEFAULT;

        FlatHnswIndex flat = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                opts, false, MetricType.EUCLIDEAN);
        RereHnswFloatVecIdx orig = new RereHnswFloatVecIdx(data, ids, EuclideanMetric.FLOAT, opts);

        // 注意：两者使用不同的随机种子，图拓扑不同，所以不比较精确结果
        // 但两者对同一 query 的 top-1 应该相同（最近邻是确定性的）
        java.util.Random rand = new java.util.Random(999);
        for (int q = 0; q < 20; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> flatHits = flat.search(query, 1, null, null);
            List<SearchHit> origHits = orig.search(query, 1, null, null);
            assertEquals(origHits.get(0).id(), flatHits.get(0).id(),
                    "Top-1 must match for query #" + q);
        }
        flat.close();
        orig.close();
    }

    // ==================== 3. 高维度边界 ====================

    @Test
    void highDimension_1024d(@TempDir Path dir) throws IOException {
        int n = 200, dim = 1024;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        assertEquals(n, loaded.size());
        assertEquals(dim, loaded.dimensions());

        // 验证向量精度无损
        IVector<Float> vec = loaded.getVector("100");
        assertNotNull(vec);
        for (int j = 0; j < dim; j++) {
            assertEquals(data[100][j], vec.get(j), 1e-6f, "Vector dim " + j + " mismatch");
        }
        loaded.close();
    }

    @Test
    void dimension_1_single_dim() {
        float[][] data = {{1.0f}, {2.0f}, {3.0f}, {4.0f}, {5.0f}};
        String[] ids = {"a", "b", "c", "d", "e"};
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        List<SearchHit> hits = idx.search(new float[]{2.1f}, 3, null, null);
        assertEquals(3, hits.size());
        assertEquals("b", hits.get(0).id(), "Closest to 2.1 should be 2.0");
        idx.close();
    }

    // ==================== 4. 向量精度往返校验 ====================

    @Test
    void vectorPrecision_roundTrip(@TempDir Path dir) throws IOException {
        int n = 500, dim = 128;
        float[][] data = new float[n][dim];
        java.util.Random rand = new java.util.Random(42);
        // 使用极端值测试精度
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) {
                data[i][j] = (rand.nextFloat() - 0.5f) * 1e6f; // 大范围值
            }
        }
        data[0][0] = Float.MAX_VALUE / 2;  // 极大值
        data[1][0] = -Float.MAX_VALUE / 2; // 极小值
        data[2][0] = 1e-38f;               // 接近 float 最小正规数
        data[3][0] = 0.0f;                 // 零

        String[] ids = sequentialIds(n);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        for (int i = 0; i < n; i++) {
            IVector<Float> vec = loaded.getVector(ids[i]);
            assertNotNull(vec, "Vector " + i + " should not be null");
            float[] actualArr = vec.toFloatArray();
            for (int j = 0; j < dim; j++) {
                float actual = actualArr[j];
                if (Float.isNaN(data[i][j])) {
                    assertTrue(Float.isNaN(actual));
                } else {
                    float tolerance = Math.abs(data[i][j]) * 1e-6f + 1e-9f;
                    assertEquals(data[i][j], actual, tolerance,
                            "Vector [" + i + "][" + j + "] precision loss");
                }
            }
        }
        loaded.close();
    }

    // ==================== 5. 三种度量正确性 ====================

    @Test
    void metric_euclidean_squared(@TempDir Path dir) throws IOException {
        float[][] data = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {3, 3}};
        String[] ids = {"o", "x", "y", "xy", "far"};

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, SquaredEuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.SQUARED_EUCLIDEAN);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        List<SearchHit> hits = loaded.search(new float[]{0.1f, 0.1f}, 2, null, null);
        assertEquals(2, hits.size());
        assertEquals("o", hits.get(0).id(), "Closest to origin should be origin");
        // squared distance from (0.1, 0.1) to (0,0) = 0.02
        assertEquals(0.02, hits.get(0).distance(), 0.01, "Squared distance should be ~0.02");
        loaded.close();
    }

    @Test
    void metric_cosine_direction_matters() {
        // cosine: 距离 = 1 - cos(θ)
        float[][] data = {{1, 0}, {0, 1}, {-1, 0}, {1, 1}};
        String[] ids = {"right", "up", "left", "diag"};

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, CosineMetric.FLOAT,
                VecSearchOption.DEFAULT, true, MetricType.COSINE);

        // 查询 (1, 0) — 与 "right" 完全同向，cosine 距离 = 0
        List<SearchHit> hits = idx.search(new float[]{1, 0}, 4, null, null);
        assertEquals("right", hits.get(0).id());
        assertEquals(0.0, hits.get(0).distance(), 1e-6, "Same direction cosine distance = 0");

        // "left" 完全反向，cosine 距离 = 2
        SearchHit leftHit = hits.stream().filter(h -> h.id().equals("left")).findFirst().orElseThrow();
        assertEquals(2.0, leftHit.distance(), 1e-6, "Opposite direction cosine distance = 2");
        idx.close();
    }

    // ==================== 6. LRU 缓存行为 ====================

    @Test
    void lruCache_evictionUnderPressure() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_lru_");
        int n = 500, dim = 16;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // 缓存只有 10 个槽位
        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 10);
        assertEquals(n, hybrid.size());

        // 搜索应正常工作（缓存 miss 时从 mmap 读取）
        List<SearchHit> hits = hybrid.search(data[0], 5, null, null);
        assertEquals(5, hits.size());

        // getVector 应始终返回正确数据（不依赖缓存）
        for (int i = 0; i < 50; i++) {
            IVector<Float> vec = hybrid.getVector(String.valueOf(i));
            assertNotNull(vec);
            assertEquals(data[i][0], vec.get(0), 1e-6f);
        }
        hybrid.close();
    }

    @Test
    void lruCache_zeroSize_noCache() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_lru0_");
        float[][] data = randomVectors(100, 8, 42);
        String[] ids = sequentialIds(100);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // cacheSize=0 — 不缓存
        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 0);
        List<SearchHit> hits = hybrid.search(data[0], 3, null, null);
        assertEquals(3, hits.size());
        hybrid.close();
    }

    // ==================== 7. 文件损坏容错 ====================

    @Test
    void corruptMeta_badMagic(@TempDir Path dir) throws IOException {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // 破坏 magic
        byte[] meta = Files.readAllBytes(dir.resolve("index.vec.meta"));
        meta[0] = 'X';
        Files.write(dir.resolve("index.vec.meta"), meta);

        assertThrows(IOException.class, () -> VI.loadInMemory(dir, EuclideanMetric.FLOAT),
                "Bad magic should throw IOException");
    }

    @Test
    void corruptVectors_wrongSize(@TempDir Path dir) throws IOException {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // 截断 vectors 文件
        Files.write(dir.resolve("index.vec.vectors"), new byte[10]);

        assertThrows(IOException.class, () -> VI.loadInMemory(dir, EuclideanMetric.FLOAT),
                "Truncated vectors should throw IOException");
    }

    @Test
    void corruptMeta_wrongVersion(@TempDir Path dir) throws IOException {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        byte[] meta = Files.readAllBytes(dir.resolve("index.vec.meta"));
        ByteBuffer buf = ByteBuffer.wrap(meta).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(4, 99); // version = 99 at offset 4
        Files.write(dir.resolve("index.vec.meta"), meta);

        assertThrows(IOException.class, () -> VI.loadInMemory(dir, EuclideanMetric.FLOAT),
                "Wrong version should throw IOException");
    }

    // ==================== 8. ID 边界情况 ====================

    @Test
    void ids_unicode() {
        String[] ids = {"中文ID", "日本語", "한국어", "émoji🎉", "café"};
        float[][] data = randomVectors(5, 8, 42);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        assertEquals(5, idx.size());

        List<SearchHit> hits = idx.search(data[0], 5, null, null);
        assertEquals(5, hits.size());
        Set<String> hitIds = new HashSet<>();
        for (SearchHit h : hits) hitIds.add(h.id());
        for (String id : ids) assertTrue(hitIds.contains(id), "Missing ID: " + id);
        idx.close();
    }

    @Test
    void ids_numericStrings() {
        // 确保 "0", "1", "2" 不会与 intId 混淆
        String[] ids = {"0", "1", "2", "100", "999"};
        float[][] data = {{1, 0}, {0, 1}, {1, 1}, {0, 0}, {0.5f, 0.5f}};

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        IVector<Float> vec = idx.getVector("100");
        assertNotNull(vec);
        assertEquals(0.0f, vec.get(0), 1e-6f);
        assertEquals(0.0f, vec.get(1), 1e-6f);
        idx.close();
    }

    // ==================== 9. 并发安全压力测试 ====================

    @Test
    void concurrentSearch_stressTest() throws Exception {
        int n = 5000, dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        int threads = 16;
        int queriesPerThread = 100;
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(threads);
        java.util.concurrent.atomic.AtomicInteger errors = new java.util.concurrent.atomic.AtomicInteger(0);
        java.util.concurrent.atomic.AtomicInteger totalHits = new java.util.concurrent.atomic.AtomicInteger(0);

        for (int t = 0; t < threads; t++) {
            final int threadIdx = t;
            new Thread(() -> {
                try {
                    java.util.Random rand = new java.util.Random(threadIdx * 1000L);
                    for (int i = 0; i < queriesPerThread; i++) {
                        float[] query = new float[dim];
                        for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
                        List<SearchHit> hits = idx.search(query, 10, null, null);
                        if (hits.isEmpty()) errors.incrementAndGet();
                        totalHits.addAndGet(hits.size());
                    }
                } catch (Exception e) {
                    errors.incrementAndGet();
                } finally {
                    latch.countDown();
                }
            }).start();
        }

        latch.await();
        assertEquals(0, errors.get(), "Concurrent search errors");
        assertEquals(threads * queriesPerThread * 10, totalHits.get(),
                "Expected total hits from all threads");
        idx.close();
    }

    @Test
    void concurrentSearch_withExcludesAndFilter() throws Exception {
        int n = 1000, dim = 16;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        int threads = 8;
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(threads);
        java.util.concurrent.atomic.AtomicInteger errors = new java.util.concurrent.atomic.AtomicInteger(0);

        for (int t = 0; t < threads; t++) {
            final int threadIdx = t;
            new Thread(() -> {
                try {
                    java.util.Random rand = new java.util.Random(threadIdx);
                    for (int i = 0; i < 50; i++) {
                        float[] query = new float[dim];
                        for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
                        // 每个线程用不同的 exclude 和 filter
                        Set<String> exclude = new HashSet<>();
                        exclude.add(String.valueOf(threadIdx));
                        Predicate<String> filter = id -> Integer.parseInt(id) % 2 == threadIdx % 2;
                        List<SearchHit> hits = idx.search(query, 5, exclude, filter);
                        for (SearchHit h : hits) {
                            assertFalse(exclude.contains(h.id()), "Excluded ID found in results");
                            assertTrue(Integer.parseInt(h.id()) % 2 == threadIdx % 2,
                                    "Filter violated");
                        }
                    }
                } catch (Exception e) {
                    errors.incrementAndGet();
                } finally {
                    latch.countDown();
                }
            }).start();
        }

        latch.await();
        assertEquals(0, errors.get(), "Concurrent search with filters errors");
        idx.close();
    }

    // ==================== 10. 重复 save / 覆盖 ====================

    @Test
    void saveOverwrite(@TempDir Path dir) throws IOException {
        float[][] data1 = randomVectors(100, 8, 42);
        String[] ids1 = sequentialIds(100);
        FlatHnswIndex idx1 = FlatHnswIndex.build(data1, ids1, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx1.save(dir);
        idx1.close();

        // 用不同数据覆盖
        float[][] data2 = randomVectors(200, 16, 99);
        String[] ids2 = sequentialIds(200);
        FlatHnswIndex idx2 = FlatHnswIndex.build(data2, ids2, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx2.save(dir);
        idx2.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        assertEquals(200, loaded.size());
        assertEquals(16, loaded.dimensions());
        loaded.close();
    }

    // ==================== 11. 大规模 recall 压力 ====================

    @Test
    void largeScale_recall_10k() {
        int n = 10000, dim = 128;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex hnsw = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        IMutableFloatVecIdx brute = new com.yishape.lab.math.vecidx.impl.BruteForceFloatVecIdx(
                data, ids, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(123);
        int correct = 0, total = 0;
        for (int q = 0; q < 50; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> hnswHits = hnsw.search(query, 10, List.of(), null);
            List<SearchHit> bruteHits = brute.search(query, 10, List.of(), null);
            Set<String> bruteTop = new HashSet<>();
            for (SearchHit h : bruteHits) bruteTop.add(h.id());
            for (SearchHit h : hnswHits) {
                if (bruteTop.contains(h.id())) correct++;
                total++;
            }
        }
        double recall = (double) correct / total;
        assertTrue(recall >= 0.85, "10k recall should be >= 85%, got: " + recall);
        hnsw.close();
        brute.close();
    }

    @Test
    void largeScale_recall_afterSaveLoad() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_recall_");
        int n = 5000, dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex original = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        original.save(dir);
        original.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        IMutableFloatVecIdx brute = new com.yishape.lab.math.vecidx.impl.BruteForceFloatVecIdx(
                data, ids, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(456);
        int correct = 0, total = 0;
        for (int q = 0; q < 30; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> loadedHits = loaded.search(query, 10, List.of(), null);
            List<SearchHit> bruteHits = brute.search(query, 10, List.of(), null);
            Set<String> bruteTop = new HashSet<>();
            for (SearchHit h : bruteHits) bruteTop.add(h.id());
            for (SearchHit h : loadedHits) {
                if (bruteTop.contains(h.id())) correct++;
                total++;
            }
        }
        double recall = (double) correct / total;
        assertTrue(recall >= 0.85, "Post-load recall should be >= 85%, got: " + recall);
        loaded.close();
        brute.close();
    }

    // ==================== 12. 搜索过滤器正确性 ====================

    @Test
    void filter_excludeAndPredicate_combined() {
        int n = 100, dim = 8;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        Set<String> exclude = new HashSet<>(Arrays.asList("0", "1", "2", "3", "4"));
        Predicate<String> onlyEven = id -> Integer.parseInt(id) % 2 == 0;

        List<SearchHit> hits = idx.search(data[0], 10, exclude, onlyEven);
        for (SearchHit h : hits) {
            assertFalse(exclude.contains(h.id()), "Excluded ID in results: " + h.id());
            assertTrue(Integer.parseInt(h.id()) % 2 == 0, "Non-even ID in results: " + h.id());
        }
        idx.close();
    }

    @Test
    void filter_excludeAll_returnsEmpty() {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        Set<String> excludeAll = new HashSet<>(Arrays.asList(ids));
        List<SearchHit> hits = idx.search(data[0], 5, excludeAll, null);
        assertTrue(hits.isEmpty(), "Excluding all IDs should return empty");
        idx.close();
    }

    // ==================== 13. k 边界 ====================

    @Test
    void k_largerThanN() {
        float[][] data = randomVectors(5, 4, 42);
        String[] ids = sequentialIds(5);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        List<SearchHit> hits = idx.search(data[0], 100, null, null);
        assertEquals(5, hits.size(), "k > N should return all N results");
        idx.close();
    }

    @Test
    void k_zero() {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        List<SearchHit> hits = idx.search(data[0], 0, null, null);
        assertTrue(hits.isEmpty(), "k=0 should return empty");
        idx.close();
    }

    @Test
    void k_negative() {
        float[][] data = randomVectors(10, 4, 42);
        String[] ids = sequentialIds(10);
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        List<SearchHit> hits = idx.search(data[0], -5, null, null);
        assertTrue(hits.isEmpty(), "k<0 should return empty");
        idx.close();
    }

    // ==================== 14. 空索引边界 ====================

    @Test
    void emptyIndex_saveLoad() throws IOException {
        FlatHnswIndex empty = FlatHnswIndex.build(new float[0][], new String[0],
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        assertEquals(0, empty.size());
        empty.save(tempDir);
        empty.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(0, loaded.size());
        assertTrue(loaded.search(new float[4], 5, null, null).isEmpty());
        loaded.close();
    }

    @TempDir
    Path tempDir;

    // ==================== 15. 混合模式 vs 纯内存一致性 ====================

    @Test
    void hybridVsInMemory_searchConsistency() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_consistency_");
        int n = 1000, dim = 32;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx inMem = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 500);
        IMutableFloatVecIdx mmap = VI.load(dir, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(777);
        for (int q = 0; q < 20; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> memHits = inMem.search(query, 10, null, null);
            List<SearchHit> hybridHits = hybrid.search(query, 10, null, null);
            List<SearchHit> mmapHits = mmap.search(query, 10, null, null);

            // 三种模式应返回相同结果
            for (int i = 0; i < 10; i++) {
                assertEquals(memHits.get(i).id(), hybridHits.get(i).id(),
                        "InMemory vs Hybrid mismatch at rank " + i + " query " + q);
                assertEquals(memHits.get(i).id(), mmapHits.get(i).id(),
                        "InMemory vs Mmap mismatch at rank " + i + " query " + q);
                assertEquals(memHits.get(i).distance(), hybridHits.get(i).distance(), 1e-4,
                        "Distance mismatch InMemory vs Hybrid");
            }
        }
        inMem.close();
        hybrid.close();
        mmap.close();
    }

    // ==================== 辅助方法 ====================

    private static float[][] randomVectors(int n, int dim, long seed) {
        java.util.Random rand = new java.util.Random(seed);
        float[][] data = new float[n][dim];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) {
                data[i][j] = rand.nextFloat();
            }
        }
        return data;
    }

    private static String[] sequentialIds(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = String.valueOf(i);
        return ids;
    }
}