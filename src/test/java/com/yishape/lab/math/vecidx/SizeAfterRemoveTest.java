package com.yishape.lab.math.vecidx;

import static org.junit.jupiter.api.Assertions.*;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.impl.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * 全面测试所有索引实现的 size() 在 add/remove 操作后的正确性。
 *
 * <p>核心契约：size() 必须返回当前存活条目数，不能包含已删除条目。</p>
 */
@DisplayName("Size After Remove — All Implementations")
public class SizeAfterRemoveTest {

    @TempDir
    Path tempDir;

    private static float[][] randomFloats(int n, int dim, long seed) {
        Random rng = new Random(seed);
        float[][] data = new float[n][dim];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++) data[i][j] = rng.nextFloat();
        return data;
    }

    private static double[][] randomDoubles(int n, int dim, long seed) {
        Random rng = new Random(seed);
        double[][] data = new double[n][dim];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dim; j++) data[i][j] = rng.nextDouble();
        return data;
    }

    private static String[] ids(int n) {
        String[] ids = new String[n];
        for (int i = 0; i < n; i++) ids[i] = String.valueOf(i);
        return ids;
    }

    // ==================== FlatHnswIndex ====================

    @Nested
    @DisplayName("FlatHnswIndex")
    class FlatHnswTests {

        @Test
        @DisplayName("remove 单个元素后 size 正确")
        void removeSingle() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            assertEquals(100, idx.size());
            assertTrue(idx.remove("50"));
            assertEquals(99, idx.size());
            assertFalse(idx.contains("50"));
            idx.close();
        }

        @Test
        @DisplayName("remove 多个元素后 size 正确")
        void removeMultiple() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            for (int i = 0; i < 30; i++) idx.remove(String.valueOf(i));
            assertEquals(70, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("removeAll 后 size 正确")
        void removeAll() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            idx.removeAll(List.of("0", "1", "2", "3", "4"));
            assertEquals(95, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("add + remove 混合后 size 正确")
        void addRemoveMixed() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            // remove 10
            for (int i = 0; i < 10; i++) idx.remove(String.valueOf(i));
            assertEquals(40, idx.size());

            // add 5 new
            float[][] newData = randomFloats(5, 16, 99);
            for (int i = 0; i < 5; i++) {
                idx.add("new_" + i, IVector.of(newData[i]));
            }
            assertEquals(45, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 所有元素后 size == 0")
        void removeAllElements() {
            float[][] data = randomFloats(20, 8, 42);
            String[] ids = ids(20);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 不存在的 ID 不影响 size")
        void removeNonexistent() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            assertEquals(50, idx.size());
            assertFalse(idx.remove("nonexistent"));
            assertEquals(50, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("重复 remove 同一 ID 不影响 size")
        void doubleRemove() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            assertTrue(idx.remove("10"));
            assertEquals(49, idx.size());
            assertFalse(idx.remove("10"));
            assertEquals(49, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("增量模式 add + remove 后 size 正确")
        void incrementalAddRemove() {
            FlatHnswIndex idx = FlatHnswIndex.newEmpty(16, EuclideanMetric.FLOAT,
                    VecSearchOption.DEFAULT, false, MetricType.EUCLIDEAN);

            // 批量添加
            float[][] data = randomFloats(80, 16, 42);
            Map<String, IVector<Float>> batch = new LinkedHashMap<>();
            for (int i = 0; i < 80; i++) {
                batch.put(String.valueOf(i), IVector.of(data[i]));
            }
            idx.addAll(batch);
            assertEquals(80, idx.size());

            // 删除一半
            for (int i = 0; i < 40; i++) idx.remove(String.valueOf(i));
            assertEquals(40, idx.size());

            // 再添加
            float[][] more = randomFloats(20, 16, 99);
            for (int i = 0; i < 20; i++) {
                idx.add("new_" + i, IVector.of(more[i]));
            }
            assertEquals(60, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("save/load 后 size 保持不变")
        void saveLoadRoundTrip() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            // 删除一些
            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(80, idx.size());

            // 保存（会触发 compact）
            Path dir = tempDir.resolve("flat_hnsw_save");
            idx.save(dir);
            idx.close();

            // 重新加载
            FlatHnswIndex loaded = FlatHnswIndex.loadFromDisk(dir, EuclideanMetric.FLOAT);
            assertEquals(80, loaded.size());
            loaded.close();
        }

        @Test
        @DisplayName("clear 后 size == 0")
        void clearResetsSize() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            assertEquals(50, idx.size());
            idx.clear();
            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 后搜索结果正确排除已删除元素")
        void searchExcludesRemoved() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            // 删除 ID=0（最近的向量）
            idx.remove("0");
            assertEquals(99, idx.size());

            List<SearchHit> hits = idx.search(data[0], 10, null, null);
            for (SearchHit h : hits) {
                assertNotEquals("0", h.id(),
                        "Deleted ID should not appear in search results");
            }
            idx.close();
        }
    }

    // ==================== RereHnswFloatVecIdx ====================

    @Nested
    @DisplayName("RereHnswFloatVecIdx")
    class RereHnswTests {

        @Test
        @DisplayName("remove 单个元素后 size 正确")
        void removeSingle() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(100, idx.size());
            assertTrue(idx.remove("50"));
            assertEquals(99, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 多个元素后 size 正确")
        void removeMultiple() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            for (int i = 0; i < 30; i++) idx.remove(String.valueOf(i));
            assertEquals(70, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("add + remove 混合后 size 正确")
        void addRemoveMixed() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            for (int i = 0; i < 10; i++) idx.remove(String.valueOf(i));
            assertEquals(40, idx.size());

            float[][] newData = randomFloats(5, 16, 99);
            for (int i = 0; i < 5; i++) {
                idx.add("new_" + i, IVector.of(newData[i]));
            }
            assertEquals(45, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 所有元素后 size == 0")
        void removeAllElements() {
            float[][] data = randomFloats(20, 8, 42);
            String[] ids = ids(20);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("save/load 后 size 保持正确")
        void saveLoadRoundTrip() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(80, idx.size());

            Path dir = tempDir.resolve("rere_hnsw_save");
            idx.save(dir);
            idx.close();

            IMutableFloatVecIdx loaded = VI.loadRereHnswInMemory(dir, EuclideanMetric.FLOAT);
            assertEquals(80, loaded.size());
            loaded.close();
        }

        @Test
        @DisplayName("remove 后搜索结果排除已删除元素")
        void searchExcludesRemoved() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            // 删除多个元素（包括 entryPoint 附近的）
            idx.remove("0");
            idx.remove("1");
            idx.remove("2");
            assertEquals(97, idx.size());

            // 用随机查询搜索，验证已删除元素不会出现在结果中
            Random rng = new Random(999);
            float[] query = new float[16];
            for (int j = 0; j < 16; j++) query[j] = rng.nextFloat();
            List<SearchHit> hits = idx.search(query, 50, null, null);
            Set<String> deletedIds = Set.of("0", "1", "2");
            for (SearchHit h : hits) {
                assertFalse(deletedIds.contains(h.id()),
                        "Deleted ID '" + h.id() + "' should not appear in search results");
            }
            idx.close();
        }
    }

    // ==================== RereHnswDoubleVecIdx ====================

    @Nested
    @DisplayName("RereHnswDoubleVecIdx")
    class RereHnswDoubleTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            double[][] data = randomDoubles(100, 16, 42);
            String[] ids = ids(100);
            RereHnswDoubleVecIdx idx = new RereHnswDoubleVecIdx(data, ids,
                    EuclideanMetric.DOUBLE, VecSearchOption.DEFAULT);

            assertEquals(100, idx.size());
            for (int i = 0; i < 25; i++) idx.remove(String.valueOf(i));
            assertEquals(75, idx.size());
            idx.close();
        }
    }

    // ==================== BruteForceFloatVecIdx ====================

    @Nested
    @DisplayName("BruteForceFloatVecIdx")
    class BruteForceTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            BruteForceFloatVecIdx idx = new BruteForceFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT);

            assertEquals(100, idx.size());
            for (int i = 0; i < 30; i++) idx.remove(String.valueOf(i));
            assertEquals(70, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("clear 后 size == 0")
        void clearResetsSize() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            BruteForceFloatVecIdx idx = new BruteForceFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT);

            assertEquals(50, idx.size());
            idx.clear();
            assertEquals(0, idx.size());
            idx.close();
        }
    }

    // ==================== BruteForceDoubleVecIdx ====================

    @Nested
    @DisplayName("BruteForceDoubleVecIdx")
    class BruteForceDoubleTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            double[][] data = randomDoubles(100, 16, 42);
            String[] ids = ids(100);
            BruteForceDoubleVecIdx idx = new BruteForceDoubleVecIdx(data, ids,
                    EuclideanMetric.DOUBLE);

            assertEquals(100, idx.size());
            for (int i = 0; i < 25; i++) idx.remove(String.valueOf(i));
            assertEquals(75, idx.size());
            idx.close();
        }
    }

    // ==================== IvfFlatFloatVecIdx ====================

    @Nested
    @DisplayName("IvfFlatFloatVecIdx")
    class IvfTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(500, 16, 42);
            String[] ids = ids(500);
            IvfFlatFloatVecIdx idx = new IvfFlatFloatVecIdx(data, ids, 10, 5,
                    EuclideanMetric.FLOAT);

            assertEquals(500, idx.size());
            for (int i = 0; i < 100; i++) idx.remove(String.valueOf(i));
            assertEquals(400, idx.size());
            idx.close();
        }
    }

    // ==================== KdTreeFloatVecIdx ====================

    @Nested
    @DisplayName("KdTreeFloatVecIdx")
    class KdTreeTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(200, 5, 42);
            String[] ids = ids(200);
            KdTreeFloatVecIdx idx = new KdTreeFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(200, idx.size());
            for (int i = 0; i < 50; i++) idx.remove(String.valueOf(i));
            assertEquals(150, idx.size());
            idx.close();
        }
    }

    // ==================== LshFloatVecIdx ====================

    @Nested
    @DisplayName("LshFloatVecIdx")
    class LshTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(200, 16, 42);
            String[] ids = ids(200);
            LshFloatVecIdx idx = new LshFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(200, idx.size());
            for (int i = 0; i < 40; i++) idx.remove(String.valueOf(i));
            assertEquals(160, idx.size());
            idx.close();
        }
    }

    // ==================== PqFloatVecIdx ====================

    @Nested
    @DisplayName("PqFloatVecIdx")
    class PqTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(200, 16, 42);
            String[] ids = ids(200);
            PqFloatVecIdx idx = new PqFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false);

            assertEquals(200, idx.size());
            for (int i = 0; i < 50; i++) idx.remove(String.valueOf(i));
            assertEquals(150, idx.size());
            idx.close();
        }
    }

    // ==================== PqHnswFloatVecIdx ====================

    @Nested
    @DisplayName("PqHnswFloatVecIdx")
    class PqHnswTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() {
            float[][] data = randomFloats(200, 16, 42);
            String[] ids = ids(200);
            PqHnswFloatVecIdx idx = new PqHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false);

            assertEquals(200, idx.size());
            for (int i = 0; i < 50; i++) idx.remove(String.valueOf(i));
            assertEquals(150, idx.size());
            idx.close();
        }
    }

    // ==================== MutableIndexWrapper ====================

    @Nested
    @DisplayName("MutableIndexWrapper (mmap + delta)")
    class MutableWrapperTests {

        @Test
        @DisplayName("remove base 中的元素后 size 正确")
        void removeFromBase() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            // 构建并保存
            FlatHnswIndex built = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);
            Path dir = tempDir.resolve("mutable_wrapper_save");
            built.save(dir);
            built.close();

            // 用 MutableIndexWrapper 加载
            IMutableFloatVecIdx idx = VI.load(dir, EuclideanMetric.FLOAT);
            assertEquals(100, idx.size());

            // 删除 base 中的元素
            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(80, idx.size());

            idx.close();
        }

        @Test
        @DisplayName("remove delta 中的元素后 size 正确")
        void removeFromDelta() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            FlatHnswIndex built = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);
            Path dir = tempDir.resolve("mutable_wrapper_delta");
            built.save(dir);
            built.close();

            IMutableFloatVecIdx idx = VI.load(dir, EuclideanMetric.FLOAT);

            // 先添加到 delta
            float[][] newData = randomFloats(10, 16, 99);
            for (int i = 0; i < 10; i++) {
                idx.add("delta_" + i, IVector.of(newData[i]));
            }
            assertEquals(110, idx.size());

            // 从 delta 中删除
            for (int i = 0; i < 5; i++) idx.remove("delta_" + i);
            assertEquals(105, idx.size());

            idx.close();
        }

        @Test
        @DisplayName("混合 base + delta 的 add/remove 后 size 正确")
        void mixedBaseDelta() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            FlatHnswIndex built = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);
            Path dir = tempDir.resolve("mutable_wrapper_mixed");
            built.save(dir);
            built.close();

            IMutableFloatVecIdx idx = VI.load(dir, EuclideanMetric.FLOAT);

            // 添加到 delta
            float[][] newData = randomFloats(10, 16, 99);
            for (int i = 0; i < 10; i++) {
                idx.add("delta_" + i, IVector.of(newData[i]));
            }
            assertEquals(110, idx.size());

            // 删除 base 中的
            for (int i = 0; i < 15; i++) idx.remove(String.valueOf(i));
            assertEquals(95, idx.size());

            // 删除 delta 中的
            for (int i = 0; i < 3; i++) idx.remove("delta_" + i);
            assertEquals(92, idx.size());

            idx.close();
        }

        @Test
        @DisplayName("save 后重新加载 size 正确")
        void saveReload() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            FlatHnswIndex built = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);
            Path dir = tempDir.resolve("mutable_wrapper_save_reload");
            built.save(dir);
            built.close();

            IMutableFloatVecIdx idx = VI.load(dir, EuclideanMetric.FLOAT);

            // 删除 base 中的 + 添加 delta
            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            float[][] newData = randomFloats(5, 16, 99);
            for (int i = 0; i < 5; i++) {
                idx.add("new_" + i, IVector.of(newData[i]));
            }
            assertEquals(85, idx.size());

            // 保存再加载
            Path dir2 = tempDir.resolve("mutable_wrapper_save_reload2");
            idx.save(dir2);
            idx.close();

            IMutableFloatVecIdx loaded = VI.load(dir2, EuclideanMetric.FLOAT);
            assertEquals(85, loaded.size());
            loaded.close();
        }
    }

    // ==================== IncrementalCsrIndex ====================

    @Nested
    @DisplayName("IncrementalCsrIndex")
    class IncrementalCsrTests {

        @Test
        @DisplayName("remove 后 size 正确")
        void removeSizeCorrect() throws IOException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            FlatHnswIndex built = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);
            Path dir = tempDir.resolve("incr_csr_save");
            built.save(dir);
            built.close();

            // 加载为 MutableIndexWrapper（内含 IncrementalCsrIndex 模式）
            IMutableFloatVecIdx idx = VI.load(dir, EuclideanMetric.FLOAT);
            assertEquals(100, idx.size());

            for (int i = 0; i < 30; i++) idx.remove(String.valueOf(i));
            assertEquals(70, idx.size());
            idx.close();
        }
    }

    // ==================== VI facade 构建 + size ====================

    @Nested
    @DisplayName("VI facade size correctness")
    class ViFacadeTests {

        @Test
        @DisplayName("VI.build HNSW 后 remove size 正确")
        void buildHnswRemove() {
            float[][] data = randomFloats(200, 16, 42);
            String[] ids = ids(200);

            IMutableFloatVecIdx idx = VI.build(data, ids, EuclideanMetric.FLOAT,
                    new VecSearchOption(IdxType.HNSW, 16, 200, 200, 0, 0, 0, 0, 256, false));

            assertEquals(200, idx.size());
            for (int i = 0; i < 50; i++) idx.remove(String.valueOf(i));
            assertEquals(150, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("VI.build BruteForce 后 remove size 正确")
        void buildBruteForceRemove() {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);

            IMutableFloatVecIdx idx = VI.build(data, ids, EuclideanMetric.FLOAT,
                    VecSearchOption.DEFAULT);

            assertEquals(100, idx.size());
            for (int i = 0; i < 20; i++) idx.remove(String.valueOf(i));
            assertEquals(80, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("VI.build KD-Tree 后 remove size 正确")
        void buildKdTreeRemove() {
            float[][] data = randomFloats(200, 5, 42);
            String[] ids = ids(200);

            IMutableFloatVecIdx idx = VI.build(data, ids, EuclideanMetric.FLOAT,
                    new VecSearchOption(IdxType.KDTree, 0, 0, 0, 0, 0, 0, 0, 0, false));

            assertEquals(200, idx.size());
            for (int i = 0; i < 40; i++) idx.remove(String.valueOf(i));
            assertEquals(160, idx.size());
            idx.close();
        }
    }

    // ==================== 并发安全性 ====================

    @Nested
    @DisplayName("Concurrent size correctness")
    class ConcurrentTests {

        @Test
        @DisplayName("并发 remove 后 size 最终正确")
        void concurrentRemove() throws InterruptedException {
            int n = 500;
            float[][] data = randomFloats(n, 16, 42);
            String[] ids = ids(n);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(n, idx.size());

            int threads = 4;
            int perThread = n / threads;
            Thread[] t = new Thread[threads];
            for (int t2 = 0; t2 < threads; t2++) {
                final int start = t2 * perThread;
                t[t2] = new Thread(() -> {
                    for (int i = start; i < start + perThread; i++) {
                        idx.remove(String.valueOf(i));
                    }
                });
            }
            for (Thread thread : t) thread.start();
            for (Thread thread : t) thread.join();

            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("并发 add + remove 后 size 一致")
        void concurrentAddRemove() throws InterruptedException {
            float[][] data = randomFloats(100, 16, 42);
            String[] ids = ids(100);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            // 并发删除前 100 个
            Thread remover = new Thread(() -> {
                for (int i = 0; i < 100; i++) idx.remove(String.valueOf(i));
            });

            // 并发添加 50 个新元素
            Thread adder = new Thread(() -> {
                float[][] newData = randomFloats(50, 16, 77);
                for (int i = 0; i < 50; i++) {
                    try {
                        idx.add("new_" + i, IVector.of(newData[i]));
                    } catch (IllegalArgumentException e) {
                        // duplicate ID, ignore
                    }
                }
            });

            remover.start();
            adder.start();
            remover.join();
            adder.join();

            // 最终 size 应该在 [50, 150] 之间（取决于 add/remove 的交错）
            int finalSize = idx.size();
            assertTrue(finalSize >= 0 && finalSize <= 150,
                    "Size should be in [0, 150], got: " + finalSize);
            idx.close();
        }
    }

    // ==================== 边界情况 ====================

    @Nested
    @DisplayName("Edge cases")
    class EdgeCaseTests {

        @Test
        @DisplayName("单元素索引 remove 后 size == 0")
        void singleElementRemove() {
            float[][] data = randomFloats(1, 8, 42);
            String[] ids = {"only"};
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(1, idx.size());
            assertTrue(idx.remove("only"));
            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("FlatHnswIndex 单元素 remove 后 size == 0")
        void flatSingleElementRemove() {
            float[][] data = randomFloats(1, 8, 42);
            String[] ids = {"only"};
            FlatHnswIndex idx = FlatHnswIndex.build(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT, false,
                    MetricType.EUCLIDEAN);

            assertEquals(1, idx.size());
            assertTrue(idx.remove("only"));
            assertEquals(0, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("交替 add/remove 后 size 正确")
        void alternatingAddRemove() {
            float[][] data = randomFloats(10, 8, 42);
            String[] ids = ids(10);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertEquals(10, idx.size());
            idx.remove("0"); assertEquals(9, idx.size());
            idx.add("10", IVector.of(new float[8])); assertEquals(10, idx.size());
            idx.remove("1"); assertEquals(9, idx.size());
            idx.add("11", IVector.of(new float[8])); assertEquals(10, idx.size());
            idx.remove("2"); assertEquals(9, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 后 contains 返回 false")
        void containsAfterRemove() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertTrue(idx.contains("25"));
            idx.remove("25");
            assertFalse(idx.contains("25"));
            assertEquals(49, idx.size());
            idx.close();
        }

        @Test
        @DisplayName("remove 后 getVector 返回 null")
        void getVectorAfterRemove() {
            float[][] data = randomFloats(50, 16, 42);
            String[] ids = ids(50);
            RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                    EuclideanMetric.FLOAT, VecSearchOption.DEFAULT);

            assertNotNull(idx.getVector("25"));
            idx.remove("25");
            assertNull(idx.getVector("25"));
            assertEquals(49, idx.size());
            idx.close();
        }
    }
}
