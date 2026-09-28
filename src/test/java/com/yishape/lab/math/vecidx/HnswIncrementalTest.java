package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.distance.CosineMetric;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.impl.FlatHnswIndex;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

/**
 * FlatHnswIndex 增量模式 + VI 直接构建测试。
 */
class HnswIncrementalTest {

    @TempDir
    Path tempDir;

    // ==================== 增量 add ====================

    @Test
    void incrementalAdd_searchWorks() {
        IMutableFloatVecIdx idx = VI.newMutable(8, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        // 逐个添加
        for (int i = 0; i < 50; i++) {
            float[] vec = new float[8];
            for (int j = 0; j < 8; j++) vec[j] = (float) (i * 8 + j);
            idx.add(String.valueOf(i), IVector.of(vec));
        }

        assertEquals(50, idx.size());

        // 搜索
        float[] query = new float[]{0, 1, 2, 3, 4, 5, 6, 7};
        List<SearchHit> hits = idx.search(IVector.of(query), 5, null, null);
        assertEquals(5, hits.size());
        assertEquals("0", hits.get(0).id()); // 最近的是 id=0

        idx.close();
    }

    @Test
    void incrementalAdd_thenSaveLoad() throws IOException {
        IMutableFloatVecIdx idx = VI.newMutable(16, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        for (int i = 0; i < 200; i++) {
            float[] vec = new float[16];
            java.util.Random rand = new java.util.Random(i);
            for (int j = 0; j < 16; j++) vec[j] = rand.nextFloat();
            idx.add(String.valueOf(i), IVector.of(vec));
        }

        // 保存
        idx.save(tempDir);
        idx.close();

        // 加载
        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(200, loaded.size());
        assertEquals(16, loaded.dimensions());

        // 验证向量
        IVector<Float> vec = loaded.getVector("100");
        assertNotNull(vec);
        java.util.Random rand = new java.util.Random(100);
        for (int j = 0; j < 16; j++) {
            assertEquals(rand.nextFloat(), vec.get(j), 1e-6f);
        }
        loaded.close();
    }

    @Test
    void incrementalAdd_removeSearch() {
        IMutableFloatVecIdx idx = VI.newMutable(4, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        idx.add("a", IVector.of(new float[]{1, 0, 0, 0}));
        idx.add("b", IVector.of(new float[]{0, 1, 0, 0}));
        idx.add("c", IVector.of(new float[]{0, 0, 1, 0}));

        assertTrue(idx.contains("a"));
        assertTrue(idx.remove("a"));
        assertFalse(idx.contains("a"));

        List<SearchHit> hits = idx.search(IVector.of(new float[]{1, 0, 0, 0}), 3, null, null);
        assertEquals(2, hits.size());
        // "a" 被删除，不应出现
        for (SearchHit h : hits) {
            assertNotEquals("a", h.id());
        }

        idx.close();
    }

    // ==================== VI.buildMmap 直接构建 ====================

    @Test
    void buildMmap_directBuild() throws IOException {
        float[][] data = randomVectors(300, 32, 42);
        String[] ids = sequentialIds(300);

        IMutableFloatVecIdx mmap = VI.buildMmap(tempDir, data, ids, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        assertEquals(300, mmap.size());
        assertEquals(32, mmap.dimensions());

        // 搜索验证
        List<SearchHit> hits = mmap.search(data[0], 5, null, null);
        assertEquals(5, hits.size());
        assertEquals("0", hits.get(0).id());

        // getVector 验证
        IVector<Float> vec = mmap.getVector("150");
        assertNotNull(vec);
        for (int j = 0; j < 32; j++) {
            assertEquals(data[150][j], vec.get(j), 1e-6f);
        }

        mmap.close();

        // 验证文件存在
        assertTrue(Files.exists(tempDir.resolve("index.vec.meta")));
        assertTrue(Files.exists(tempDir.resolve("index.vec.vectors")));
        assertTrue(Files.exists(tempDir.resolve("index.vec.graph")));
    }

    @Test
    void buildMmap_recall() throws IOException {
        int n = 1000, dim = 32;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        IMutableFloatVecIdx mmap = VI.buildMmap(tempDir, data, ids, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        IMutableFloatVecIdx brute = new com.yishape.lab.math.vecidx.impl.BruteForceFloatVecIdx(
                data, ids, EuclideanMetric.FLOAT);

        java.util.Random rand = new java.util.Random(123);
        int correct = 0, total = 0;
        for (int q = 0; q < 20; q++) {
            float[] query = new float[dim];
            for (int j = 0; j < dim; j++) query[j] = rand.nextFloat();
            List<SearchHit> mmapHits = mmap.search(query, 10, List.of(), null);
            List<SearchHit> bruteHits = brute.search(query, 10, List.of(), null);
            Set<String> bruteTop = new HashSet<>();
            for (SearchHit h : bruteHits) bruteTop.add(h.id());
            for (SearchHit h : mmapHits) {
                if (bruteTop.contains(h.id())) correct++;
                total++;
            }
        }
        double recall = (double) correct / total;
        assertTrue(recall >= 0.80, "buildMmap recall should be >= 80%, got: " + recall);

        mmap.close();
        brute.close();
    }

    // ==================== VI.buildHybrid 直接构建 ====================

    @Test
    void buildHybrid_directBuild() throws IOException {
        float[][] data = randomVectors(300, 32, 42);
        String[] ids = sequentialIds(300);

        IMutableFloatVecIdx hybrid = VI.buildHybrid(tempDir, data, ids, EuclideanMetric.FLOAT,
                VecSearchOption.DEFAULT, 100);
        assertEquals(300, hybrid.size());

        List<SearchHit> hits = hybrid.search(data[0], 5, null, null);
        assertEquals(5, hits.size());

        hybrid.close();
    }

    // ==================== 边界 ====================

    @Test
    void emptyMutableIndex() {
        IMutableFloatVecIdx idx = VI.newMutable(8, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        assertEquals(0, idx.size());
        assertTrue(idx.search(IVector.of(new float[8]), 5, null, null).isEmpty());
        idx.close();
    }

    @Test
    void duplicateIdThrows() {
        IMutableFloatVecIdx idx = VI.newMutable(4, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        idx.add("x", IVector.of(new float[]{1, 2, 3, 4}));
        assertThrows(IllegalArgumentException.class, () ->
                idx.add("x", IVector.of(new float[]{5, 6, 7, 8})));
        idx.close();
    }

    // ==================== 批量操作 ====================

    @Test
    void addAll_emptyIndex() {
        IMutableFloatVecIdx idx = VI.newMutable(16, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        Map<String, IVector<Float>> batch = new LinkedHashMap<>();
        java.util.Random rand = new java.util.Random(42);
        for (int i = 0; i < 1000; i++) {
            float[] vec = new float[16];
            for (int j = 0; j < 16; j++) vec[j] = rand.nextFloat();
            batch.put(String.valueOf(i), IVector.of(vec));
        }

        idx.addAll(batch);
        assertEquals(1000, idx.size());

        // 搜索验证
        float[] query = new float[16];
        for (int j = 0; j < 16; j++) query[j] = rand.nextFloat();
        List<SearchHit> hits = idx.search(IVector.of(query), 10, null, null);
        assertEquals(10, hits.size());

        idx.close();
    }

    @Test
    void addAll_nonEmptyIndex() {
        IMutableFloatVecIdx idx = VI.newMutable(8, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        // 先逐条添加 100 个
        for (int i = 0; i < 100; i++) {
            float[] vec = new float[8];
            for (int j = 0; j < 8; j++) vec[j] = i * 8 + j;
            idx.add(String.valueOf(i), IVector.of(vec));
        }

        // 再批量添加 100 个
        Map<String, IVector<Float>> batch = new LinkedHashMap<>();
        for (int i = 100; i < 200; i++) {
            float[] vec = new float[8];
            for (int j = 0; j < 8; j++) vec[j] = i * 8 + j;
            batch.put(String.valueOf(i), IVector.of(vec));
        }
        idx.addAll(batch);
        assertEquals(200, idx.size());

        // 搜索验证
        float[] query = new float[]{0, 1, 2, 3, 4, 5, 6, 7};
        List<SearchHit> hits = idx.search(IVector.of(query), 5, null, null);
        assertEquals(5, hits.size());
        assertEquals("0", hits.get(0).id());

        idx.close();
    }

    @Test
    void addAll_duplicateIdThrows() {
        IMutableFloatVecIdx idx = VI.newMutable(4, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        idx.add("x", IVector.of(new float[]{1, 2, 3, 4}));

        Map<String, IVector<Float>> batch = new LinkedHashMap<>();
        batch.put("x", IVector.of(new float[]{5, 6, 7, 8})); // 重复
        batch.put("y", IVector.of(new float[]{9, 10, 11, 12}));

        assertThrows(IllegalArgumentException.class, () -> idx.addAll(batch));
        idx.close();
    }

    @Test
    void removeAll_multipleIds() {
        IMutableFloatVecIdx idx = VI.newMutable(4, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        for (int i = 0; i < 20; i++) {
            idx.add(String.valueOf(i), IVector.of(new float[]{i, i + 1, i + 2, i + 3}));
        }
        assertEquals(20, idx.size());

        // 批量删除
        idx.removeAll(List.of("0", "5", "10", "15"));
        // size() 返回总分配数（含逻辑删除），验证 contains 为 false
        assertFalse(idx.contains("0"));
        assertFalse(idx.contains("5"));
        assertFalse(idx.contains("10"));
        assertFalse(idx.contains("15"));
        assertTrue(idx.contains("1"));

        // 验证已删除的不在搜索结果中
        List<SearchHit> hits = idx.search(IVector.of(new float[]{0, 1, 2, 3}), 20, null, null);
        for (SearchHit h : hits) {
            assertFalse(h.id().equals("0") || h.id().equals("5") ||
                    h.id().equals("10") || h.id().equals("15"),
                    "Removed ID " + h.id() + " should not appear");
        }

        idx.close();
    }

    @Test
    void addAll_thenSaveLoad() throws IOException {
        IMutableFloatVecIdx idx = VI.newMutable(32, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

        Map<String, IVector<Float>> batch = new LinkedHashMap<>();
        java.util.Random rand = new java.util.Random(42);
        for (int i = 0; i < 500; i++) {
            float[] vec = new float[32];
            for (int j = 0; j < 32; j++) vec[j] = rand.nextFloat();
            batch.put(String.valueOf(i), IVector.of(vec));
        }
        idx.addAll(batch);

        idx.save(tempDir);
        idx.close();

        IMutableFloatVecIdx loaded = VI.loadInMemory(tempDir, EuclideanMetric.FLOAT);
        assertEquals(500, loaded.size());

        // 验证向量
        IVector<Float> vec = loaded.getVector("250");
        assertNotNull(vec);
        rand = new java.util.Random(42);
        for (int i = 0; i < 250; i++) { for (int j = 0; j < 32; j++) rand.nextFloat(); }
        for (int j = 0; j < 32; j++) {
            assertEquals(rand.nextFloat(), vec.get(j), 1e-5f);
        }
        loaded.close();
    }

    @Test
    void addAll_performance() {
        int n = 1000;
        int dim = 64;
        float[][] data = randomVectors(n, dim, 42);
        String[] ids = sequentialIds(n);

        // 逐条 add
        IMutableFloatVecIdx idx1 = VI.newMutable(dim, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        long t1 = System.currentTimeMillis();
        for (int i = 0; i < n; i++) {
            idx1.add(ids[i], IVector.of(data[i]));
        }
        long dt1 = System.currentTimeMillis() - t1;
        idx1.close();

        // 批量 addAll
        IMutableFloatVecIdx idx2 = VI.newMutable(dim, EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);
        Map<String, IVector<Float>> batch = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) batch.put(ids[i], IVector.of(data[i]));
        long t2 = System.currentTimeMillis();
        idx2.addAll(batch);
        long dt2 = System.currentTimeMillis() - t2;
        idx2.close();

        // 批量不应比逐条慢（通常更快或相当）
        System.out.printf("逐条 add: %dms, 批量 addAll: %dms%n", dt1, dt2);
        assertTrue(dt2 <= dt1 * 2, "addAll should not be significantly slower than sequential add");
    }

    // ==================== 辅助 ====================

    private static float[][] randomVectors(int n, int dim, long seed) {
        java.util.Random rand = new java.util.Random(seed);
        float[][] data = new float[n][dim];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < dim; j++) data[i][j] = rand.nextFloat();
        }
        return data;
    }

    private static String[] sequentialIds(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = String.valueOf(i);
        return ids;
    }
}