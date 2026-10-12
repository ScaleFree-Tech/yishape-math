package com.yishape.lab.math.ml;

import com.yishape.lab.math.ml.clf.lr.RereLogisticRegression;
import com.yishape.lab.math.ml.clf.tree.RereXGboost;
import com.yishape.lab.math.ml.clf.tree.RereRandomForest;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.AfterAll;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Comprehensive tests for YSD format save/load and compatibility behavior.
 *
 * <p>Validates:
 * <ul>
 *   <li>YsdArchive creation and field access</li>
 *   <li>YsdFormat save/load round trip (params, metadata, extras)</li>
 *   <li>Named parameter matching (the core compatibility mechanism)</li>
 *   <li>ISerializableModel integration with real classifiers</li>
 *   <li>Size mismatch handling</li>
 *   <li>Missing/extra parameter handling</li>
 *   <li>Legacy JSON backward compatibility</li>
 * </ul>
 *
 * @author lteb2
 */
public class YsdFormatTest {

    private static final Path TEST_DIR = Path.of("test_ysd_models");

    @AfterAll
    static void cleanup() throws IOException {
        if (Files.exists(TEST_DIR)) {
            try (var stream = Files.walk(TEST_DIR)) {
                stream.sorted(java.util.Comparator.reverseOrder())
                        .map(Path::toFile)
                        .forEach(java.io.File::delete);
            }
        }
    }

    private void ensureTestDir() throws IOException {
        Files.createDirectories(TEST_DIR);
    }

    // ==================== YsdArchive basic tests ====================

    @Test
    void testYsdArchiveCreate() {
        YsdArchive archive = YsdArchive.create()
                .setModuleClass("test.MyModel");
        assertEquals(YsdArchive.YSD_VERSION, archive.ysdVersion());
        assertEquals("test.MyModel", archive.moduleClass());
        assertNotNull(archive.created());
        assertTrue(archive.params().isEmpty());
        assertTrue(archive.metadata().isEmpty());
    }

    @Test
    void testYsdArchivePutParam() {
        YsdArchive archive = YsdArchive.create();
        double[] data = {1.0, 2.0, 3.0, 4.0};
        int[] shape = {2, 2};
        archive.putParam("weight", data, shape);

        assertEquals(1, archive.params().size());
        assertArrayEquals(data, archive.params().get("weight"), 1e-9);
        assertArrayEquals(shape, archive.shapes().get("weight"));
    }

    @Test
    void testYsdArchiveMetadata() {
        YsdArchive archive = YsdArchive.create();
        archive.putMeta("learningRate", 0.01);
        archive.putMeta("epochs", 100);
        archive.putMeta("label", "test_model");

        assertEquals(0.01, archive.getMeta("learningRate", Number.class).doubleValue(), 1e-9);
        assertEquals(100, archive.getMeta("epochs", Number.class).intValue());
        assertEquals("test_model", archive.getMeta("label", String.class));
        assertNull(archive.getMeta("nonexistent", String.class));
    }

    @Test
    void testYsdArchiveExtraEntries() {
        YsdArchive archive = YsdArchive.create();
        byte[] extra = {0x01, 0x02, 0x03, 0x04};
        archive.putExtra("custom.bin", extra);

        assertArrayEquals(extra, archive.getExtra("custom.bin"));
        assertNull(archive.getExtra("nonexistent"));
    }

    // ==================== YsdFormat save/load round trip ====================

    @Test
    void testSaveLoadParamsOnly() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("params_only.ysd");

        YsdArchive original = YsdArchive.create()
                .setModuleClass("test.ParamsModel");
        original.putParam("w1", new double[]{1.0, 2.0, 3.0}, new int[]{3});
        original.putParam("b1", new double[]{0.5}, new int[]{1});

        YsdFormat.save(original, file);
        assertTrue(Files.exists(file));
        assertTrue(Files.size(file) > 0);

        YsdArchive loaded = YsdFormat.load(file);
        assertEquals(original.ysdVersion(), loaded.ysdVersion());
        assertEquals(original.moduleClass(), loaded.moduleClass());
        assertEquals(2, loaded.params().size());
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, loaded.params().get("w1"), 1e-9);
        assertArrayEquals(new double[]{0.5}, loaded.params().get("b1"), 1e-9);
        assertArrayEquals(new int[]{3}, loaded.shapes().get("w1"));
        assertArrayEquals(new int[]{1}, loaded.shapes().get("b1"));
    }

    @Test
    void testSaveLoadWithMetadata() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("with_meta.ysd");

        YsdArchive original = YsdArchive.create()
                .setModuleClass("test.MetaModel");
        original.putMeta("framework", "yishape");
        original.putMeta("version", 2);
        original.putMeta("config", Map.of("key1", "val1", "key2", 42));

        YsdFormat.save(original, file);

        YsdArchive loaded = YsdFormat.load(file);
        assertEquals("yishape", loaded.getMeta("framework", String.class));
        assertEquals(2, loaded.getMeta("version", Number.class).intValue());
        @SuppressWarnings("unchecked")
        Map<String, Object> config = loaded.getMeta("config", Map.class);
        assertNotNull(config);
        assertEquals("val1", config.get("key1"));
        assertEquals(42, config.get("key2"));
    }

    @Test
    void testSaveLoadWithServingAndSynset() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("serving.ysd");

        YsdArchive original = YsdArchive.create()
                .setModuleClass("test.ServingModel")
                .setServingProperties("min_workers=1\nmax_workers=4".getBytes())
                .setSynset("cat\ndog\nbird".getBytes());

        YsdFormat.save(original, file);

        YsdArchive loaded = YsdFormat.load(file);
        assertNotNull(loaded.servingProperties());
        assertNotNull(loaded.synset());
        assertEquals("min_workers=1\nmax_workers=4", new String(loaded.servingProperties()));
        assertEquals("cat\ndog\nbird", new String(loaded.synset()));
    }

    @Test
    void testSaveLoadExtraEntries() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("extras.ysd");

        YsdArchive original = YsdArchive.create()
                .setModuleClass("test.ExtraModel");
        original.putExtra("djl_model.params", new byte[]{0x0A, 0x0B, 0x0C});
        original.putExtra("custom_config.txt", "hello=world".getBytes());

        YsdFormat.save(original, file);

        YsdArchive loaded = YsdFormat.load(file);
        assertArrayEquals(new byte[]{0x0A, 0x0B, 0x0C}, loaded.getExtra("djl_model.params"));
        assertEquals("hello=world", new String(loaded.getExtra("custom_config.txt")));
    }

    @Test
    void testSaveLoadCombined() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("combined.ysd");

        YsdArchive original = YsdArchive.create()
                .setModuleClass("test.CombinedModel")
                .setServingProperties("workers=2".getBytes())
                .setSynset("class_a\nclass_b".getBytes());
        original.putParam("fc.weight", new double[]{0.1, 0.2, 0.3, 0.4}, new int[]{2, 2});
        original.putParam("fc.bias", new double[]{0.01, 0.02}, new int[]{2});
        original.putMeta("hyperparams", Map.of("lr", 0.001, "epoch", 50));
        original.putExtra("djl_model.params", new byte[]{0x01, 0x02});

        YsdFormat.save(original, file);

        YsdArchive loaded = YsdFormat.load(file);
        // Verify params
        assertEquals(2, loaded.params().size());
        assertArrayEquals(new double[]{0.1, 0.2, 0.3, 0.4}, loaded.params().get("fc.weight"), 1e-9);
        // Verify metadata
        @SuppressWarnings("unchecked")
        Map<String, Object> hp = loaded.getMeta("hyperparams", Map.class);
        assertEquals(0.001, hp.get("lr"));
        // Verify serving/synset
        assertEquals("workers=2", new String(loaded.servingProperties()));
        assertEquals("class_a\nclass_b", new String(loaded.synset()));
        // Verify extras
        assertArrayEquals(new byte[]{0x01, 0x02}, loaded.getExtra("djl_model.params"));
    }

    // ==================== Named parameter matching (compatibility core) ====================

    @Test
    void testLoadParamsExactMatch() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("exact_match.ysd");

        // Save: 3 params
        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{1.0, 2.0}, new int[]{2});
        archive.putParam("p2", new double[]{3.0, 4.0}, new int[]{2});
        archive.putParam("p3", new double[]{5.0, 6.0}, new int[]{2});
        YsdFormat.save(archive, file);

        // Target model: same 3 params, all default zeros
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst1 = new double[2];
        double[] dst2 = new double[2];
        double[] dst3 = new double[2];
        targetParams.put("p1", dst1);
        targetParams.put("p2", dst2);
        targetParams.put("p3", dst3);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(3, count);
        assertArrayEquals(new double[]{1.0, 2.0}, dst1, 1e-9);
        assertArrayEquals(new double[]{3.0, 4.0}, dst2, 1e-9);
        assertArrayEquals(new double[]{5.0, 6.0}, dst3, 1e-9);
    }

    @Test
    void testLoadParamsMissingInArchive() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("missing_in_archive.ysd");

        // Save: only p1, p2
        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{1.0}, new int[]{1});
        archive.putParam("p2", new double[]{2.0}, new int[]{1});
        YsdFormat.save(archive, file);

        // Target model: p1, p2, p3(new!)
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst1 = new double[1];
        double[] dst2 = new double[1];
        double[] dst3 = {99.0}; // default for new param
        targetParams.put("p1", dst1);
        targetParams.put("p2", dst2);
        targetParams.put("p3", dst3);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(2, count);
        assertEquals(1.0, dst1[0], 1e-9);
        assertEquals(2.0, dst2[0], 1e-9);
        // p3 should keep its default value
        assertEquals(99.0, dst3[0], 1e-9);
    }

    @Test
    void testLoadParamsExtraInArchive() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("extra_in_archive.ysd");

        // Save: p1, p2, p3
        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{1.0}, new int[]{1});
        archive.putParam("p2", new double[]{2.0}, new int[]{1});
        archive.putParam("p3_old", new double[]{99.0}, new int[]{1}); // removed from model
        YsdFormat.save(archive, file);

        // Target model: only p1, p2 (p3_old removed)
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst1 = new double[1];
        double[] dst2 = new double[1];
        targetParams.put("p1", dst1);
        targetParams.put("p2", dst2);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        // p3_old should be silently skipped
        assertEquals(2, count);
        assertEquals(1.0, dst1[0], 1e-9);
        assertEquals(2.0, dst2[0], 1e-9);
    }

    @Test
    void testLoadParamsSizeMismatch() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("size_mismatch.ysd");

        // Save: p1 with 3 elements
        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{1.0, 2.0, 3.0}, new int[]{3});
        YsdFormat.save(archive, file);

        // Target model: p1 with 4 elements. This is an architecture mismatch,
        // not a lazy placeholder (the target array is already allocated).
        //
        // Previously this silently resized the target to 3 elements and
        // reported 1 loaded — i.e. `Module.load()` quietly changed the weight
        // shape and everything downstream trained/inferring on the wrong shape
        // with no signal. Shape must be right or refused (project P0).
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst1 = {0.0, 0.0, 0.0, 0.0};
        targetParams.put("p1", dst1);

        YsdArchive loaded = YsdFormat.load(file);
        assertThrows(IllegalArgumentException.class,
                () -> YsdFormat.loadParams(loaded, targetParams, null),
                "a size mismatch against an allocated target must be rejected, never silently resized");
        // The target array must be left exactly as it was.
        assertEquals(4, targetParams.get("p1").length);
    }

    @Test
    void testLoadParamsSizeMismatchMessageNamesParameterAndSizes() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("size_mismatch_msg.ysd");
        YsdArchive archive = YsdArchive.create();
        archive.putParam("conv1.weight", new double[]{1.0, 2.0, 3.0}, new int[]{3});
        YsdFormat.save(archive, file);

        Map<String, double[]> targetParams = new LinkedHashMap<>();
        targetParams.put("conv1.weight", new double[]{0.0, 0.0, 0.0, 0.0, 0.0});

        YsdArchive loaded = YsdFormat.load(file);
        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> YsdFormat.loadParams(loaded, targetParams, null));
        // The message has to name the parameter and both sizes, or the failure
        // is undebuggable in a 200-parameter model.
        assertTrue(ex.getMessage().contains("conv1.weight"),
                "message must name the parameter: " + ex.getMessage());
        assertTrue(ex.getMessage().contains("3"),
                "message must report the saved size: " + ex.getMessage());
        assertTrue(ex.getMessage().contains("5"),
                "message must report the target size: " + ex.getMessage());
    }

    @Test
    void testLoadParamsShapeMismatchSameSizeIsRejected() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("shape_mismatch.ysd");
        YsdArchive archive = YsdArchive.create();
        // Same element count, different shape — the size check alone cannot
        // see this, and the old code silently overwrote the target shape too.
        archive.putParam("w", new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, new int[]{2, 3});
        YsdFormat.save(archive, file);

        Map<String, double[]> targetParams = new LinkedHashMap<>();
        targetParams.put("w", new double[]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
        Map<String, int[]> targetShapes = new LinkedHashMap<>();
        targetShapes.put("w", new int[]{3, 2});

        YsdArchive loaded = YsdFormat.load(file);
        assertThrows(IllegalArgumentException.class,
                () -> YsdFormat.loadParams(loaded, targetParams, targetShapes),
                "[2,3] vs [3,2] is an architecture mismatch and must be rejected");
        assertArrayEquals(new int[]{3, 2}, targetShapes.get("w"),
                "a rejected load must not rewrite the target's declared shape");
    }

    @Test
    void testLoadParamsLazyPlaceholderResizes() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("lazy_placeholder.ysd");
        YsdArchive archive = YsdArchive.create();
        archive.putParam("linear.weight", new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, new int[]{2, 3});
        YsdFormat.save(archive, file);

        // Lazy placeholder: the target has NOT been allocated yet — a length-0
        // array. This is the one case where taking the archive's size is the
        // documented behaviour (see ModuleSerializer.loadYsd sync-back loop and
        // Linear's no-arg YSD constructor).
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        targetParams.put("linear.weight", new double[0]);
        Map<String, int[]> targetShapes = new LinkedHashMap<>();
        targetShapes.put("linear.weight", new int[]{0, 0});

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, targetShapes);
        assertEquals(1, count);
        double[] result = targetParams.get("linear.weight");
        assertEquals(6, result.length);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, result, 1e-9);
        assertArrayEquals(new int[]{2, 3}, targetShapes.get("linear.weight"),
                "a materialised placeholder adopts the archive's shape");
    }

    @Test
    void testLoadParamsExactMatchIsUnchanged() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("exact_match.ysd");
        YsdArchive archive = YsdArchive.create();
        archive.putParam("w", new double[]{1.0, 2.0, 3.0}, new int[]{3});
        YsdFormat.save(archive, file);

        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst = {0.0, 0.0, 0.0};
        targetParams.put("w", dst);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(1, count);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0}, dst, 1e-9);
    }

    @Test
    void testLoadParamsPartialOverlap() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("partial_overlap.ysd");

        // Save: p1, p2, p4 (p3 removed, p4 added)
        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{10.0}, new int[]{1});
        archive.putParam("p2", new double[]{20.0}, new int[]{1});
        archive.putParam("p4", new double[]{40.0}, new int[]{1});
        YsdFormat.save(archive, file);

        // Target model: p1, p2, p3(new), p4
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst1 = new double[1];
        double[] dst2 = new double[1];
        double[] dst3 = {77.0}; // new, should keep default
        double[] dst4 = new double[1];
        targetParams.put("p1", dst1);
        targetParams.put("p2", dst2);
        targetParams.put("p3", dst3);
        targetParams.put("p4", dst4);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(3, count); // p1, p2, p4 loaded; p3 keeps default
        assertEquals(10.0, dst1[0], 1e-9);
        assertEquals(20.0, dst2[0], 1e-9);
        assertEquals(77.0, dst3[0], 1e-9); // unchanged
        assertEquals(40.0, dst4[0], 1e-9);
    }

    // ==================== ISerializableModel integration ====================

    @Test
    void testClassifierSaveLoadRoundTrip() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("logreg.ysd");

        // Create and configure a classifier
        RereLogisticRegression model = new RereLogisticRegression(0.1, 0.01);
        model.setLearningRate(0.05);
        model.setMaxIterations(200);

        // Save via ISerializableModel interface
        model.save(file.toString());
        assertTrue(Files.exists(file));
        assertTrue(Files.size(file) > 0);

        // Load into a new instance
        RereLogisticRegression restored = new RereLogisticRegression();
        ISerializableModel.load(file.toString(), restored);

        // Verify params restored
        Map<String, Object> params = restored.toParams();
        assertEquals(0.1, ((Number) params.get("lambda1")).doubleValue(), 1e-9);
        assertEquals(0.01, ((Number) params.get("lambda2")).doubleValue(), 1e-9);
    }

    @Test
    void testXGBoostSaveProducesValidYsd() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("xgboost.ysd");

        RereXGboost model = new RereXGboost();
        model.setLearningRate(0.03);
        model.setMaxDepth(5);
        model.setNumEstimators(20);

        model.save(file.toString());
        assertTrue(Files.exists(file));
        assertTrue(Files.size(file) > 0);

        // Verify it's a valid YSD archive that can be opened
        YsdArchive archive = YsdFormat.load(file);
        assertNotNull(archive);
        assertNotNull(archive.moduleClass());
        assertTrue(archive.moduleClass().contains("RereXGboost"));
        assertTrue(archive.hasMetadata());
        // The 'params' key in metadata contains toParams() output
        assertNotNull(archive.getMeta("params", Map.class));
    }

    @Test
    void testRandomForestSaveProducesValidYsd() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("rf.ysd");

        RereRandomForest model = new RereRandomForest();
        model.setnEstimators(15);
        model.setMaxDepth(8);

        model.save(file.toString());
        assertTrue(Files.exists(file));
        assertTrue(Files.size(file) > 0);

        // Verify it's a valid YSD archive
        YsdArchive archive = YsdFormat.load(file);
        assertNotNull(archive);
        assertTrue(archive.moduleClass().contains("RereRandomForest"));
        assertTrue(archive.hasMetadata());
        assertNotNull(archive.getMeta("params", Map.class));
    }

    // ==================== Legacy JSON backward compatibility ====================

    @Test
    void testLegacyJsonLoad() throws IOException {
        // This test verifies the legacy loadLegacyJson method exists and can handle
        // old-format files gracefully (returns null for non-existent files)
        ISerializableModel result = ISerializableModel.loadLegacyJson("nonexistent_legacy.json");
        assertNull(result);
    }

    // ==================== Edge cases ====================

    @Test
    void testEmptyArchive() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("empty.ysd");

        YsdArchive archive = YsdArchive.create();
        YsdFormat.save(archive, file);

        YsdArchive loaded = YsdFormat.load(file);
        assertNotNull(loaded);
        assertTrue(loaded.params().isEmpty());
        assertTrue(loaded.metadata().isEmpty());
    }

    @Test
    void testLoadNonExistentFile() {
        assertThrows(IOException.class, () -> {
            YsdFormat.load(Path.of("nonexistent_file.ysd"));
        });
    }

    @Test
    void testLargeParams() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("large.ysd");

        // 10K params
        int size = 10000;
        double[] data = new double[size];
        for (int i = 0; i < size; i++) data[i] = i * 0.1;

        YsdArchive archive = YsdArchive.create();
        archive.putParam("large_param", data, new int[]{size});
        YsdFormat.save(archive, file);

        YsdArchive loaded = YsdFormat.load(file);
        double[] loadedData = loaded.params().get("large_param");
        assertEquals(size, loadedData.length);
        for (int i = 0; i < size; i++) {
            assertEquals(i * 0.1, loadedData[i], 1e-9);
        }
    }

    @Test
    void testMultipleParamsWithMetadata() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("multi.ysd");

        YsdArchive archive = YsdArchive.create()
                .setModuleClass("test.MultiModel");
        // 5 params
        for (int i = 1; i <= 5; i++) {
            archive.putParam("layer" + i + ".weight",
                    new double[]{i * 1.0, i * 2.0}, new int[]{2});
        }
        archive.putMeta("architecture", "MLP");
        archive.putMeta("activation", "relu");

        YsdFormat.save(archive, file);

        YsdArchive loaded = YsdFormat.load(file);
        assertEquals(5, loaded.params().size());
        assertEquals("MLP", loaded.getMeta("architecture", String.class));
        assertEquals("relu", loaded.getMeta("activation", String.class));
        assertArrayEquals(new double[]{3.0, 6.0}, loaded.params().get("layer3.weight"), 1e-9);
    }

    // ==================== Robustness edge cases ====================

    @Test
    void testLoadParamsWithNullTargetValue() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("null_val.ysd");

        YsdArchive archive = YsdArchive.create();
        archive.putParam("p1", new double[]{1.0, 2.0}, new int[]{2});
        YsdFormat.save(archive, file);

        // Target map has a null value entry — should be skipped gracefully
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        targetParams.put("p1", null); // null value
        targetParams.put("p2", new double[]{0.0});

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        // p1 skipped (null), p2 not in archive (keeps default)
        assertEquals(0, count);
        assertNull(targetParams.get("p1"));
        assertArrayEquals(new double[]{0.0}, targetParams.get("p2"), 1e-9);
    }

    @Test
    void testLoadParamsWithNullTargetShapes() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("null_shapes.ysd");

        YsdArchive archive = YsdArchive.create();
        archive.putParam("w", new double[]{1.0, 2.0, 3.0, 4.0}, new int[]{2, 2});
        YsdFormat.save(archive, file);

        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst = new double[4];
        targetParams.put("w", dst);

        YsdArchive loaded = YsdFormat.load(file);
        // targetShapes = null should work without NPE
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(1, count);
        assertArrayEquals(new double[]{1.0, 2.0, 3.0, 4.0}, dst, 1e-9);
    }

    @Test
    void testLoadParamsEmptySourceData() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("empty_src.ysd");

        YsdArchive archive = YsdArchive.create();
        archive.putParam("empty", new double[0], new int[]{0});
        YsdFormat.save(archive, file);

        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] dst = {0.0, 0.0};
        targetParams.put("empty", dst);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        // Empty source → skipped
        assertEquals(0, count);
        assertArrayEquals(new double[]{0.0, 0.0}, dst, 1e-9); // unchanged
    }

    @Test
    void testSaveLoadSpecialParamNames() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("special_names.ysd");

        YsdArchive archive = YsdArchive.create()
                .setModuleClass("test.SpecialNames");
        // Parameter names that look like paths (slash, backslash, dots)
        archive.putParam("encoder/layer.0/weight", new double[]{1.0, 2.0}, new int[]{2});
        archive.putParam("encoder/layer.0/bias", new double[]{0.5}, new int[]{1});

        YsdFormat.save(archive, file);
        assertTrue(Files.exists(file));

        YsdArchive loaded = YsdFormat.load(file);
        assertEquals(2, loaded.params().size());
        assertArrayEquals(new double[]{1.0, 2.0}, loaded.params().get("encoder/layer.0/weight"), 1e-9);
        assertArrayEquals(new double[]{0.5}, loaded.params().get("encoder/layer.0/bias"), 1e-9);
    }

    @Test
    void testLoadParamsNoMatchingNames() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("no_match.ysd");

        YsdArchive archive = YsdArchive.create();
        archive.putParam("old_name", new double[]{1.0}, new int[]{1});
        YsdFormat.save(archive, file);

        // Target has completely different parameter names (renamed model)
        Map<String, double[]> targetParams = new LinkedHashMap<>();
        double[] newParam = {99.0};
        targetParams.put("new_name", newParam);

        YsdArchive loaded = YsdFormat.load(file);
        int count = YsdFormat.loadParams(loaded, targetParams, null);
        assertEquals(0, count); // no matches
        assertEquals(99.0, newParam[0], 1e-9); // keeps default
    }

    @Test
    void testYsdArchiveMetadataTypes() throws IOException {
        ensureTestDir();
        Path file = TEST_DIR.resolve("meta_types.ysd");

        YsdArchive archive = YsdArchive.create()
                .setModuleClass("test.MetaTypes");
        // Test various metadata value types
        archive.putMeta("intVal", 42);
        archive.putMeta("doubleVal", 3.14);
        archive.putMeta("stringVal", "hello");
        archive.putMeta("boolVal", true);
        archive.putMeta("nestedMap", Map.of("a", 1, "b", "two"));
        archive.putMeta("listVal", java.util.List.of("x", "y", "z"));

        YsdFormat.save(archive, file);

        YsdArchive loaded = YsdFormat.load(file);
        // JsonUtil parses numbers: int fits in Integer, double has points
        assertEquals(42, loaded.getMeta("intVal", Number.class).intValue());
        assertEquals(3.14, loaded.getMeta("doubleVal", Number.class).doubleValue(), 1e-9);
        assertEquals("hello", loaded.getMeta("stringVal", String.class));
        assertEquals(true, loaded.getMeta("boolVal", Boolean.class));
        assertNotNull(loaded.getMeta("nestedMap", Map.class));
        // JsonUtil coerces homogeneous string arrays to String[], not List
        Object listVal = loaded.metadata().get("listVal");
        assertNotNull(listVal);
        assertTrue(listVal instanceof String[] || listVal instanceof java.util.List);
        if (listVal instanceof String[] arr) {
            assertEquals(3, arr.length);
            assertEquals("x", arr[0]);
        }
    }
}
