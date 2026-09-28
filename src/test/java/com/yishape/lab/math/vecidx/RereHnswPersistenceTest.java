package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.distance.CosineMetric;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.impl.BruteForceFloatVecIdx;
import com.yishape.lab.math.vecidx.impl.RereHnswFloatVecIdx;
import com.yishape.lab.math.vecidx.impl.RereHnswDoubleVecIdx;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * RereHnsw save/load 往返测试。
 */
class RereHnswPersistenceTest {

    @TempDir
    Path tempDir;

    @Test
    void floatSaveLoad_roundtrip() throws IOException {
        float[][] data = randomVectors(500, 32, 42);
        String[] ids = sequentialIds(500);

        RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        // 保存
        idx.save(tempDir);

        // 验证文件存在
        assertTrue(Files.exists(tempDir.resolve("index.vec.meta")));
        assertTrue(Files.exists(tempDir.resolve("index.vec.vectors")));
        assertTrue(Files.exists(tempDir.resolve("index.vec.graph")));

        // 用 loadInMemory 加载（CSR 格式）
        IMutableFloatVecIdx loaded = VI.loadRereHnswInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(500, loaded.size());
        assertEquals(32, loaded.dimensions());

        // 搜索结果对比
        float[] query = data[0];
        List<SearchHit> origHits = idx.search(query, 10, null, null);
        List<SearchHit> loadedHits = loaded.search(query, 10, null, null);

        // top-1 应该一致
        assertEquals(origHits.get(0).id(), loadedHits.get(0).id());

        // 向量精度
        IVector<Float> vec = loaded.getVector("250");
        assertNotNull(vec);
        for (int j = 0; j < 32; j++) {
            assertEquals(data[250][j], vec.get(j), 1e-5f);
        }

        idx.close();
        loaded.close();
    }

    @Test
    void doubleSaveLoad_roundtrip() throws IOException {
        double[][] ddata = randomDoubleVectors(300, 24, 42);
        String[] ids = sequentialIds(300);

        RereHnswDoubleVecIdx idx = new RereHnswDoubleVecIdx(ddata, ids,
                EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);

        idx.save(tempDir);

        IMutableDoubleVecIdx loaded = VI.loadDoubleInMemory(tempDir, EuclideanMetric.DOUBLE);
        assertEquals(300, loaded.size());

        // 搜索对比
        double[] query = ddata[0];
        List<SearchHit> origHits = idx.search(query, 5, null, null);
        List<SearchHit> loadedHits = loaded.search(query, 5, null, null);
        assertEquals(origHits.get(0).id(), loadedHits.get(0).id());

        idx.close();
        loaded.close();
    }

    @Test
    void saveLoadMmap_works() throws IOException {
        float[][] data = randomVectors(300, 16, 42);
        String[] ids = sequentialIds(300);

        RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        idx.save(tempDir);
        idx.close();

        // mmap 加载
        IMutableFloatVecIdx mmap = VI.loadRereHnsw(tempDir, EuclideanMetric.FLOAT);
        assertEquals(300, mmap.size());

        // 搜索
        List<SearchHit> hits = mmap.search(data[0], 5, null, null);
        assertEquals(5, hits.size());
        assertEquals("0", hits.get(0).id());

        mmap.close();
    }

    @Test
    void saveLoadHybrid_works() throws IOException {
        float[][] data = randomVectors(300, 16, 42);
        String[] ids = sequentialIds(300);

        RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        idx.save(tempDir);
        idx.close();

        // hybrid 加载
        IMutableFloatVecIdx hybrid = VI.loadHybrid(tempDir, EuclideanMetric.FLOAT, 100);
        assertEquals(300, hybrid.size());

        List<SearchHit> hits = hybrid.search(data[0], 5, null, null);
        assertEquals(5, hits.size());

        hybrid.close();
    }

    @Test
    void saveLoad_recallPreserved() throws IOException {
        int n = 2000, dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        idx.save(tempDir);

        IMutableFloatVecIdx loaded = VI.loadRereHnswInMemory(tempDir, EuclideanMetric.FLOAT);
        BruteForceFloatVecIdx brute = new BruteForceFloatVecIdx(data, ids, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(123);
        int correct = 0, total = 0;
        for (int q = 0; q < 20; q++) {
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
        assertTrue(recall >= 0.80, "Recall should be >= 80%, got: " + recall);

        idx.close();
        loaded.close();
        brute.close();
    }

    // ==================== 辅助 ====================

    private static float[][] randomVectors(int n, int dim, long seed) {
        java.util.Random rand = new java.util.Random(seed);
        float[][] data = new float[n][dim];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++) data[i][j] = rand.nextFloat();
        return data;
    }

    private static double[][] randomDoubleVectors(int n, int dim, long seed) {
        java.util.Random rand = new java.util.Random(seed);
        double[][] data = new double[n][dim];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++) data[i][j] = rand.nextDouble();
        return data;
    }

    private static String[] sequentialIds(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = String.valueOf(i);
        return ids;
    }
}