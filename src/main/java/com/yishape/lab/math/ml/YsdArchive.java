package com.yishape.lab.math.ml;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * In-memory representation of a YSD (YiShape Data) file.
 *
 * <p>A YSD file is a ZIP archive containing:
 * <ul>
 *   <li>{@code ysd.json} — manifest: version, model class name, parameter table, metadata</li>
 *   <li>{@code p/&lt;name&gt;} — raw little-endian {@code double[]} binary blobs (neural network weights)</li>
 *   <li>{@code serving.properties} — inference server config (optional)</li>
 *   <li>{@code synset.txt} — class labels (optional)</li>
 *   <li>Arbitrary extra entries for user-defined data</li>
 * </ul>
 *
 * <p>This is a pure data container with no reflection, no class loading, and no external
 * dependencies beyond the JDK. The {@code moduleClass} field is informational only —
 * callers construct model instances themselves and load parameters by name.</p>
 *
 * <p><b>Compatibility guarantee:</b> loading matches parameters by name.
 * Parameters in the file but not in the target model are skipped;
 * parameters in the target model but not in the file keep their default values.
 * This means adding, removing, or renaming model fields does not break existing
 * saved models.</p>
 *
 * @author lteb2
 * @since 0.6.0
 */
public class YsdArchive {

    public static final int YSD_VERSION = 1;

    private int ysdVersion = YSD_VERSION;
    private String moduleClass;
    private String created;
    private final Map<String, double[]> params = new LinkedHashMap<>();
    private final Map<String, int[]> shapes = new LinkedHashMap<>();
    private final Map<String, Object> metadata = new LinkedHashMap<>();
    private byte[] servingProperties;
    private byte[] synset;
    private final Map<String, byte[]> extraEntries = new LinkedHashMap<>();

    // ==================== Factory ====================

    /** Create an empty archive with the current timestamp. */
    public static YsdArchive create() {
        YsdArchive a = new YsdArchive();
        a.created = Instant.now().toString();
        return a;
    }

    /** Create an empty archive (used internally by YsdFormat when loading). */
    static YsdArchive createEmpty() {
        return new YsdArchive();
    }

    private YsdArchive() {}

    // ==================== Setters (builder-style) ====================

    public YsdArchive setYsdVersion(int version) {
        this.ysdVersion = version;
        return this;
    }

    /** Set the module class name (informational, not used for reflection construction). */
    public YsdArchive setModuleClass(String moduleClass) {
        this.moduleClass = moduleClass;
        return this;
    }

    public YsdArchive setCreated(String created) {
        this.created = created;
        return this;
    }

    /**
     * Add a named parameter with its data and shape.
     * For neural network weights; traditional ML tree structures go into metadata.
     */
    public YsdArchive putParam(String name, double[] data, int[] shape) {
        this.params.put(name, data);
        this.shapes.put(name, shape.clone());
        return this;
    }

    /** Put a key-value into the metadata map (tree structures, hyperparameters, etc.). */
    public YsdArchive putMeta(String key, Object value) {
        this.metadata.put(key, value);
        return this;
    }

    /** Replace all metadata at once. */
    public YsdArchive setMetadata(Map<String, Object> meta) {
        this.metadata.clear();
        if (meta != null) {
            this.metadata.putAll(meta);
        }
        return this;
    }

    public YsdArchive setServingProperties(byte[] data) {
        this.servingProperties = data;
        return this;
    }

    public YsdArchive setSynset(byte[] data) {
        this.synset = data;
        return this;
    }

    /** Add an arbitrary extra entry (e.g., custom binary data). */
    public YsdArchive putExtra(String name, byte[] data) {
        this.extraEntries.put(name, data);
        return this;
    }

    // ==================== Getters ====================

    public int ysdVersion() {
        return ysdVersion;
    }

    /** The module class name (informational). */
    public String moduleClass() {
        return moduleClass;
    }

    public String created() {
        return created;
    }

    /** Named parameter data (neural network weights). */
    public Map<String, double[]> params() {
        return params;
    }

    /** Named parameter shapes. */
    public Map<String, int[]> shapes() {
        return shapes;
    }

    /** Extension metadata (tree structures, hyperparameters, configuration). */
    public Map<String, Object> metadata() {
        return metadata;
    }

    /**
     * Get a typed value from metadata.
     * @param key  the key
     * @param type the expected type
     * @return the value, or null if not present or type mismatch
     */
    @SuppressWarnings("unchecked")
    public <T> T getMeta(String key, Class<T> type) {
        Object v = metadata.get(key);
        if (v != null && type.isInstance(v)) {
            return (T) v;
        }
        return null;
    }

    public byte[] servingProperties() {
        return servingProperties;
    }

    public byte[] synset() {
        return synset;
    }

    /** Arbitrary extra entries. */
    public Map<String, byte[]> extraEntries() {
        return extraEntries;
    }

    /** Get an extra entry by name, or null. */
    public byte[] getExtra(String name) {
        return extraEntries.get(name);
    }

    // ==================== Convenience ====================

    /** True if this archive contains any parameter blobs. */
    public boolean hasParams() {
        return !params.isEmpty();
    }

    /** True if this archive contains any metadata. */
    public boolean hasMetadata() {
        return !metadata.isEmpty();
    }

    @Override
    public String toString() {
        return "YsdArchive{version=" + ysdVersion
                + ", class=" + moduleClass
                + ", params=" + params.size()
                + ", metaKeys=" + metadata.keySet()
                + ", extras=" + extraEntries.size() + "}";
    }
}
