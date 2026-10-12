package com.yishape.lab.math.ml;

import com.yishape.lab.util.JsonUtil;
import com.yishape.lab.util.YishapeLogger;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Unified model persistence interface using the YSD (YiShape Data) format.
 *
 * <h3>Design</h3>
 * Each model exports its parameters via {@link #toYsd()} and restores from
 * them via {@link #fromYsd(YsdArchive)}. The YSD format is a ZIP archive
 * containing a JSON manifest, binary weight blobs, and optional metadata.
 *
 * <h3>Compatibility</h3>
 * Loading matches by parameter <b>name</b>, not by class structure:
 * <ul>
 *   <li>Parameters in the archive but not in the model → skipped</li>
 *   <li>Parameters in the model but not in the archive → keep default</li>
 *   <li>Name + size match → loaded. A size or shape disagreement is never
 *       papered over by resizing: {@link YsdFormat#loadParams} rejects it,
 *       and only an unallocated lazy placeholder may adopt the archive's
 *       shape</li>
 * </ul>
 * This means adding/removing fields or changing model architecture does not
 * break existing saved models — unlike Java serialization or {@code @type}-based
 * reflection loading.
 *
 * <h3>Migration from legacy JSON format</h3>
 * Models previously saved with the {@code @type} envelope format can still
 * be read via {@link #loadLegacyJson(String)}. New saves always use YSD.
 *
 * @author lteb2
 * @since 1.0
 * @see YsdArchive
 * @see YsdFormat
 */
public interface ISerializableModel {

    // ==================== YSD API (primary) ====================

    /**
     * Export the model into a {@link YsdArchive}.
     *
     * <p>Default implementation puts the result of {@link #toParams()} into
     * the archive's metadata under the key {@code "params"}. Subclasses with
     * neural network weights should override to also call
     * {@link YsdArchive#putParam(String, double[], int[])} for each weight.</p>
     *
     * @return a populated archive ready to save
     */
    default YsdArchive toYsd() {
        YsdArchive archive = YsdArchive.create()
                .setModuleClass(getClass().getName());
        Map<String, Object> params = toParams();
        if (params != null && !params.isEmpty()) {
            archive.putMeta("params", params);
        }
        return archive;
    }

    /**
     * Restore model state from a {@link YsdArchive}.
     *
     * <p>Default implementation reads {@code "params"} from metadata and
     * passes it to {@link #fromParams(Map)}. Subclasses with neural network
     * weights should override to also call
     * {@link YsdFormat#loadParams(YsdArchive, Map, Map)}.</p>
     *
     * @param archive the loaded archive
     */
    @SuppressWarnings("unchecked")
    default void fromYsd(YsdArchive archive) {
        Map<String, Object> params = archive.getMeta("params", Map.class);
        if (params != null) {
            fromParams(params);
        }
    }

    // ==================== JSON params API (for non-weight data) ====================

    /**
     * Export inference-essential parameters as a JSON-safe map.
     * Values must be JSON-serializable: String, Number, Boolean, arrays, nested maps/lists.
     *
     * <p>For tree-based models (XGBoost, RandomForest), this includes tree structures.
     * For neural networks, this typically contains hyperparameters and configuration.</p>
     */
    Map<String, Object> toParams();

    /**
     * Restore model state from a parameter map produced by {@link #toParams()}.
     */
    void fromParams(Map<String, Object> params);

    // ==================== Save / Load (YSD format) ====================

    /**
     * Save model to a {@code .ysd} file.
     *
     * <p>This is the primary save method. It writes a standard YSD ZIP archive.</p>
     *
     * @param path file path (convention: {@code .ysd} extension)
     */
    default void save(String path) {
        try {
            YsdFormat.save(toYsd(), Path.of(path));
        } catch (Exception e) {
            YishapeLogger.getLogger(ISerializableModel.class)
                    .error("Failed to save model to {}", path, e);
            throw new RuntimeException("Failed to save model to " + path, e);
        }
    }

    /**
     * Load model parameters from a {@code .ysd} file into an existing instance.
     *
     * <p>The caller is responsible for constructing the model instance (with
     * appropriate architecture, hyperparameters, etc.). This method only fills
     * in the learned parameters.</p>
     *
     * @param path   path to {@code .ysd} file
     * @param target an existing model instance to load parameters into
     */
    static void load(String path, ISerializableModel target) {
        try {
            YsdArchive archive = YsdFormat.load(Path.of(path));
            target.fromYsd(archive);
        } catch (Exception e) {
            YishapeLogger.getLogger(ISerializableModel.class)
                    .error("Failed to load model from {}", path, e);
            throw new RuntimeException("Failed to load model from " + path, e);
        }
    }

    /**
     * Load and reconstruct a model from a {@code .ysd} file using the stored
     * module class name for reflection-based instantiation.
     *
     * <p>This is primarily for library-internal use (e.g., {@code ClfWrapper})
     * where the class name is stable. User code should prefer
     * {@link #load(String, ISerializableModel)} to avoid {@code Class.forName}
     * fragility.</p>
     *
     * @param path path to {@code .ysd} file
     * @return the reconstructed model, or null on failure
     */
    static ISerializableModel load(String path) {
        try {
            YsdArchive archive = YsdFormat.load(Path.of(path));
            String typeName = archive.moduleClass();
            if (typeName == null) {
                YishapeLogger.getLogger(ISerializableModel.class)
                        .warn("YSD archive missing module class: {}", path);
                return null;
            }
            Class<?> clazz = Class.forName(typeName);
            Object instance = clazz.getDeclaredConstructor().newInstance();
            if (instance instanceof ISerializableModel model) {
                model.fromYsd(archive);
                return model;
            }
            YishapeLogger.getLogger(ISerializableModel.class)
                    .warn("YSD module class is not ISerializableModel: {}", typeName);
            return null;
        } catch (Exception e) {
            YishapeLogger.getLogger(ISerializableModel.class)
                    .warn("Failed to load model from {}", path, e);
            return null;
        }
    }

    // ==================== Legacy JSON support (backward compatibility) ====================

    /**
     * Load model from a legacy JSON file (with {@code @type} envelope).
     *
     * <p>This is provided for backward compatibility with models saved before
     * the YSD migration. New code should use {@link #load(String, ISerializableModel)}.</p>
     *
     * @param path file path
     * @return deserialized model, or null on failure
     */
    static ISerializableModel loadLegacyJson(String path) {
        try {
            String json = Files.readString(Path.of(path), StandardCharsets.UTF_8);
            Map<String, Object> envelope = JsonUtil.fromJson(json);
            String typeName = (String) envelope.get("@type");
            if (typeName == null) {
                YishapeLogger.getLogger(ISerializableModel.class)
                        .warn("Legacy JSON missing @type field: {}", path);
                return null;
            }
            @SuppressWarnings("unchecked")
            Map<String, Object> params = (Map<String, Object>) envelope.get("params");
            if (params == null) {
                YishapeLogger.getLogger(ISerializableModel.class)
                        .warn("Legacy JSON missing params field: {}", path);
                return null;
            }
            Class<?> clazz = Class.forName(typeName);
            Object instance = clazz.getDeclaredConstructor().newInstance();
            if (instance instanceof ISerializableModel model) {
                model.fromParams(params);
                return model;
            }
            YishapeLogger.getLogger(ISerializableModel.class)
                    .warn("Legacy JSON class is not ISerializableModel: {}", typeName);
            return null;
        } catch (Exception e) {
            YishapeLogger.getLogger(ISerializableModel.class)
                    .warn("Failed to load legacy JSON from {}", path, e);
            return null;
        }
    }
}
