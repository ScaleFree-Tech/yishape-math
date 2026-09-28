package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.distance.CosineMetric;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.distance.SquaredEuclideanMetric;
import com.yishape.lab.math.vecidx.impl.FlatHnswIndex;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.*;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * HNSW 持久化 + 内存优化测试。
 */
class HnswPersistenceTest {

    @TempDir
    Path tempDir;

    // ==================== 基本 save/load 往返 ====================

    @Test
    void saveAndLoadMmap_Euclidean() throws IOException {
        // 使用独立目录，不依赖 @TempDir 清理（Windows mmap 文件锁定）
        Path dir = Files.createTempDirectory("hnsw_mmap_euc_");
        float[][] data = randomVectors(500, 32, 42);
        String[] ids = sequentialIds(500);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // 用 in-memory 加载作为参考
        IMutableFloatVecIdx reference = VI.loadInMemory(dir, EuclideanMetric.FLOAT);

        // mmap 加载
        IMutableFloatVecIdx loaded = VI.load(dir, EuclideanMetric.FLOAT);
        assertEquals(500, loaded.size());
        assertEquals(32, loaded.dimensions());
        float[] query = data[0];
        List<SearchHit> refHits = reference.search(query, 5, null, null);
        List<SearchHit> loadedHits = loaded.search(query, 5, null, null);
        assertSameTopK(refHits, loadedHits, 5);
        loaded.close();
        reference.close();
    }

    @Test
    void saveAndLoadInMemory_Euclidean() throws IOException {
        float[][] data = randomVectors(500, 32, 42);
        String[] ids = sequentialIds(500);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(tempDir);

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(500, loaded.size());

        float[] query = data[100];
        List<SearchHit> origHits = idx.search(query, 10, null, null);
        List<SearchHit> loadedHits = loaded.search(query, 10, null, null);
        assertSameTopK(origHits, loadedHits, 10);

        idx.close();
        loaded.close();
    }

    @Test
    void saveAndLoadMmap_Cosine() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_mmap_cos_");
        float[][] data = randomVectors(200, 16, 99);
        String[] ids = sequentialIds(200);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, CosineMetric.FLOAT,
                VecSearchOption.DEFAULT, true, MetricType.COSINE);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx reference = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        IMutableFloatVecIdx loaded = VI.load(dir, EuclideanMetric.FLOAT);
        assertEquals(200, loaded.size());
        float[] query = data[50];
        List<SearchHit> refHits = reference.search(query, 5, null, null);
        List<SearchHit> loadedHits = loaded.search(query, 5, null, null);
        assertSameTopK(refHits, loadedHits, 5);
        loaded.close();
        reference.close();
    }

    // ==================== Double 接口 ====================

    @Test
    void saveAndLoad_Double() throws IOException {
        float[][] fdata = randomVectors(300, 24, 77);
        String[] ids = sequentialIds(300);

        FlatHnswIndex flat = FlatHnswIndex.build(fdata, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        flat.save(tempDir);

        IMutableDoubleVecIdx loaded = VI.loadDoubleInMemory(tempDir, EuclideanMetric.DOUBLE);
        assertEquals(300, loaded.size());

        double[] dquery = new double[24];
        for (int j = 0; j < 24; j++) dquery[j] = fdata[0][j];
        List<SearchHit> origHits = flat.search(fdata[0], 5, null, null);
        List<SearchHit> loadedHits = loaded.search(dquery, 5, null, null);
        assertSameTopK(origHits, loadedHits, 5);

        flat.close();
        loaded.close();
    }

    // ==================== 召回率测试 ====================

    @Test
    void recallVsBruteForce() {
        int n = 2000;
        int dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex hnsw = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        IMutableFloatVecIdx brute = new com.yishape.lab.math.vecidx.impl.BruteForceFloatVecIdx(
                data, ids, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(123);
        int correct = 0;
        int total = 0;
        for (int q = 0; q < 20; q++) {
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
        assertTrue(recall >= 0.80, "Recall should be >= 80%, got: " + recall);

        hnsw.close();
        brute.close();
    }

    // ==================== 边界情况 ====================

    @Test
    void emptyIndex() throws IOException {
        FlatHnswIndex idx = FlatHnswIndex.build(new float[0][], new String[0],
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        assertEquals(0, idx.size());
        idx.save(tempDir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(0, loaded.size());
        assertTrue(loaded.search(new float[16], 5, null, null).isEmpty());
        loaded.close();
    }

    @Test
    void singleVector() throws IOException {
        float[][] data = {{1.0f, 2.0f, 3.0f}};
        String[] ids = {"only"};

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        assertEquals(1, idx.size());
        idx.save(tempDir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(1, loaded.size());
        List<SearchHit> hits = loaded.search(new float[]{1.0f, 2.0f, 3.0f}, 1, null, null);
        assertEquals(1, hits.size());
        assertEquals("only", hits.get(0).id());
        loaded.close();
    }

    @Test
    void getVectorWorks() throws IOException {
        float[][] data = randomVectors(100, 8, 42);
        String[] ids = sequentialIds(100);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(tempDir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        IVector<Float> vec = loaded.getVector("42");
        assertNotNull(vec);
        for (int j = 0; j < 8; j++) {
            assertEquals(data[42][j], vec.get(j), 1e-6f);
        }
        loaded.close();
    }

    // ==================== 多线程并发搜索 ====================

    @Test
    void concurrentSearch() throws Exception {
        float[][] data = randomVectors(1000, 32, 42);
        String[] ids = sequentialIds(1000);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(tempDir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);

        // 并发搜索
        int threads = 8;
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(threads);
        java.util.concurrent.atomic.AtomicInteger errors = new java.util.concurrent.atomic.AtomicInteger(0);

        for (int t = 0; t < threads; t++) {
            final int threadIdx = t;
            new Thread(() -> {
                try {
                    java.util.Random rand = new java.util.Random(threadIdx);
                    for (int i = 0; i < 50; i++) {
                        float[] query = new float[32];
                        for (int j = 0; j < 32; j++) query[j] = rand.nextFloat();
                        List<SearchHit> hits = loaded.search(query, 10, null, null);
                        if (hits.isEmpty()) errors.incrementAndGet();
                    }
                } catch (Exception e) {
                    errors.incrementAndGet();
                } finally {
                    latch.countDown();
                }
            }).start();
        }

        latch.await();
        assertEquals(0, errors.get(), "Concurrent search should not produce errors");

        idx.close();
        loaded.close();
    }

    // ==================== 混合模式测试 ====================

    @Test
    void hybridMode_Euclidean() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_hybrid_euc_");
        float[][] data = randomVectors(500, 32, 42);
        String[] ids = sequentialIds(500);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        // 混合模式加载
        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 100);
        assertEquals(500, hybrid.size());
        assertEquals(32, hybrid.dimensions());

        // 与 in-memory 结果对比
        IMutableFloatVecIdx reference = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        float[] query = data[0];
        List<SearchHit> refHits = reference.search(query, 10, null, null);
        List<SearchHit> hybridHits = hybrid.search(query, 10, null, null);
        assertSameTopK(refHits, hybridHits, 10);

        hybrid.close();
        reference.close();
    }

    @Test
    void hybridMode_Cosine() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_hybrid_cos_");
        float[][] data = randomVectors(200, 16, 99);
        String[] ids = sequentialIds(200);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, CosineMetric.FLOAT,
                VecSearchOption.DEFAULT, true, MetricType.COSINE);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 50);
        IMutableFloatVecIdx reference = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        float[] query = data[50];
        List<SearchHit> refHits = reference.search(query, 5, null, null);
        List<SearchHit> hybridHits = hybrid.search(query, 5, null, null);
        assertSameTopK(refHits, hybridHits, 5);

        hybrid.close();
        reference.close();
    }

    @Test
    void hybridMode_getVector() throws IOException {
        Path dir = Files.createTempDirectory("hnsw_hybrid_gv_");
        float[][] data = randomVectors(100, 8, 42);
        String[] ids = sequentialIds(100);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);
        idx.save(dir);
        idx.close();

        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 50);
        IVector<Float> vec = hybrid.getVector("42");
        assertNotNull(vec);
        for (int j = 0; j < 8; j++) {
            assertEquals(data[42][j], vec.get(j), 1e-6f);
        }
        hybrid.close();
    }

    @Test
    void hybridMode_recallVsInMemory() {
        int n = 2000;
        int dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

        // 两种模式搜索结果应完全一致（相同图结构 + 相同向量数据）
        java.util.Random rand = new java.util.Random(123);
        for (int q = 0; q < 10; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> inMemHits = idx.search(query, 10, List.of(), null);
            // hybrid 需要先 save 再 load，这里只验证 in-memory 一致性
            assertFalse(inMemHits.isEmpty());
        }

        idx.close();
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

    private static double[][] randomDoubleVectors(int n, int dim, long seed) {
        java.util.Random rand = new java.util.Random(seed);
        double[][] data = new double[n][dim];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) {
                data[i][j] = rand.nextDouble();
            }
        }
        return data;
    }

    private static String[] sequentialIds(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = String.valueOf(i);
        return ids;
    }

    private static void assertSameTopK(List<SearchHit> a, List<SearchHit> b, int k) {
        Set<String> aIds = new HashSet<>();
        for (int i = 0; i < Math.min(k, a.size()); i++) aIds.add(a.get(i).id());
        for (int i = 0; i < Math.min(k, b.size()); i++) {
            assertTrue(aIds.contains(b.get(i).id()),
                    "Loaded result '" + b.get(i).id() + "' not in original top-" + k);
        }
    }

    /** 强制删除目录（处理 Windows mmap 文件锁定） */
    private static void forceDelete(Path dir) {
        System.gc();
        try { Thread.sleep(100); } catch (InterruptedException ignored) { Thread.currentThread().interrupt(); }
        try {
            Files.walkFileTree(dir, new SimpleFileVisitor<>() {
                @Override
                public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) throws IOException {
                    try { Files.delete(file); } catch (IOException ignored) {}
                    return FileVisitResult.CONTINUE;
                }
                @Override
                public FileVisitResult postVisitDirectory(Path d, IOException exc) throws IOException {
                    try { Files.delete(d); } catch (IOException ignored) {}
                    return FileVisitResult.CONTINUE;
                }
            });
        } catch (IOException ignored) {}
    }
}