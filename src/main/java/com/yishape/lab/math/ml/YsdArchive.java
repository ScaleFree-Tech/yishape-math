package com.yishape.lab.math.ml;

import com.yishape.lab.util.YishapeLogger;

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

    private static final YishapeLogger log = YishapeLogger.getLogger(YsdArchive.class);

    public static final int YSD_VERSION = 3;

    /**
     * 模型类型枚举（v3 扩展）
     */
    public enum ModelType {
        // 分类
        IMAGE_CLASSIFICATION,
        TEXT_CLASSIFICATION,
        AUDIO_CLASSIFICATION,
        VIDEO_CLASSIFICATION,
        // 检测
        OBJECT_DETECTION,
        FACE_DETECTION,
        POSE_DETECTION,
        ACTION_DETECTION,
        // 分割
        IMAGE_SEGMENTATION,
        INSTANCE_SEGMENTATION,
        PANOPTIC_SEGMENTATION,
        TEXT_SEQUENCE_LABELING,
        // Embedding
        IMAGE_EMBEDDING,
        TEXT_EMBEDDING,
        AUDIO_EMBEDDING,
        MULTIMODAL_EMBEDDING,
        // 生成
        TEXT_GENERATION,
        IMAGE_GENERATION,
        TEXT_TO_IMAGE,
        IMAGE_TO_TEXT,
        // 序列
        TEXT_SEQUENCE,
        TIME_SERIES,
        // 跟踪
        MULTI_OBJECT_TRACKING,
        SINGLE_OBJECT_TRACKING,
        // 其他
        RANKING,
        RECOMMENDATION,
        FACE_RECOGNITION,
        CUSTOM
    }

    /**
     * 数据类型枚举
     */
    public enum DataType {
        FLOAT32, FLOAT64, BF16, INT8, INT32, UINT8, FP16
    }

    /**
     * 张量类型枚举（v3 扩展）
     */
    public enum TensorType {
        // v2 已有
        IMAGE, TEXT, AUDIO, VECTOR, CLASS, BBOX, KEYPOINT,
        // v3 新增
        MASK, SEQUENCE, FRAME, TRACK, EMBEDDING, CONFIDENCE,
        LOGITS, HEATMAP, POINT_CLOUD, POLYGON
    }

    private int ysdVersion = YSD_VERSION;
    private String moduleClass;
    private String created;
    private final Map<String, double[]> params = new LinkedHashMap<>();
    private final Map<String, float[]> floatParams = new LinkedHashMap<>();
    private final Map<String, int[]> shapes = new LinkedHashMap<>();
    private final Map<String, Object> metadata = new LinkedHashMap<>();
    private byte[] servingProperties;
    private byte[] synset;
    private final Map<String, byte[]> extraEntries = new LinkedHashMap<>();

    // 模型元数据字段（v2 兼容）
    private ModelType modelType;
    private DataType dataType;
    private int[] inputShape;
    private int[] outputShape;
    private TensorType inputType;
    private TensorType outputType;
    private Map<String, Object> preprocessing;

    // ══════════════════════════════════════════════════════════
    // v3 新增字段
    // ══════════════════════════════════════════════════════════

    // 第二层：模型身份
    private String identityName;
    private String identityVersion;
    private String identityAuthor;
    private String identityLicense;
    private String identityDescription;
    private String[] identityTags;
    private String identityHomepage;
    private String identityPaper;

    // 第三层：框架
    private String framework;

    // 第四层：输入/输出 Schema 数组
    private java.util.List<Map<String, Object>> inputs;
    private java.util.List<Map<String, Object>> outputs;

    // 第五层：依赖与 Pipeline
    private java.util.List<Map<String, Object>> dependencies;
    private Map<String, Object> pipeline;

    // 第六层：推理能力声明
    private Map<String, Object> capabilities;

    // 第七层：模型卡片
    private Map<String, Object> modelCard;

    /**
     * Load-completeness tracking (item 67). {@link #createEmpty()} marks the archive as
     * coming from disk; any manifest-only setter marks {@link #manifestSeen}. A loaded
     * archive without a manifest is incomplete and must not stay silent.
     */
    private boolean loadedFromDisk;
    private boolean manifestSeen;
    private boolean incompleteWarned;

    // ==================== Factory ====================

    /** Create an empty archive with the current timestamp. */
    public static YsdArchive create() {
        YsdArchive a = new YsdArchive();
        a.created = Instant.now().toString();
        return a;
    }

    /** Create an empty archive (used internally by YsdFormat when loading). */
    static YsdArchive createEmpty() {
        YsdArchive a = new YsdArchive();
        a.loadedFromDisk = true;
        return a;
    }

    private YsdArchive() {}

    /**
     * Records that a {@code ysd.json} manifest was present during load. Called both
     * when {@code YsdFormat.parseManifestInto} starts (the entry itself is the
     * evidence) and by individual manifest-field setters.
     */
    YsdArchive noteManifestField() {
        this.manifestSeen = true;
        return this;
    }

    /**
     * Warn at most once if this archive was loaded from disk but is incomplete:
     * no {@code ysd.json} entry, and/or no {@code module} class.
     *
     * <p>Hooked into the accessors the lenient load paths already call
     * ({@link #moduleClass()} for {@code ISerializableModel.load(path)},
     * {@link #getMeta} for {@code fromYsd}, {@link #toString}). Load still returns
     * whatever it could read — silence is removed, policy is unchanged.</p>
     */
    public void warnIfIncomplete() {
        if (!loadedFromDisk || incompleteWarned) {
            return;
        }
        incompleteWarned = true;
        if (!manifestSeen) {
            log.warn("YSD load: no ysd.json manifest entry in archive — lenient load is incomplete (params={})",
                    params.keySet());
        }
        if (moduleClass == null) {
            log.warn("YSD load: module class not set after load (absent from manifest or no manifest); caller must construct the model explicitly");
        }
    }

    // ==================== Setters (builder-style) ====================

    public YsdArchive setYsdVersion(int version) {
        noteManifestField();
        this.ysdVersion = version;
        return this;
    }

    /** Set the module class name (informational, not used for reflection construction). */
    public YsdArchive setModuleClass(String moduleClass) {
        noteManifestField();
        this.moduleClass = moduleClass;
        return this;
    }

    public YsdArchive setCreated(String created) {
        noteManifestField();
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

    /**
     * Add a named parameter with float[] data and shape.
     * When dataType is FLOAT32, the save path writes float[] directly without conversion.
     * This eliminates the float→double→float round-trip for FP32 models.
     */
    public YsdArchive putParamFloat(String name, float[] data, int[] shape) {
        this.floatParams.put(name, data);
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
        noteManifestField();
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

    // ==================== Model Metadata Setters ====================

    /** Set the model type (e.g., IMAGE_CLASSIFICATION, OBJECT_DETECTION). */
    public YsdArchive setModelType(ModelType modelType) {
        noteManifestField();
        this.modelType = modelType;
        return this;
    }

    /** Set the data type for model parameters (e.g., FLOAT32, BF16). */
    public YsdArchive setDataType(DataType dataType) {
        noteManifestField();
        this.dataType = dataType;
        return this;
    }

    /** Set the input tensor shape (e.g., [1,3,224,224] for image classification). */
    public YsdArchive setInputShape(int[] inputShape) {
        noteManifestField();
        this.inputShape = inputShape;
        return this;
    }

    /** Set the output tensor shape (e.g., [1,1000] for classification). */
    public YsdArchive setOutputShape(int[] outputShape) {
        noteManifestField();
        this.outputShape = outputShape;
        return this;
    }

    /** Set the input tensor type (e.g., IMAGE, TEXT, AUDIO). */
    public YsdArchive setInputType(TensorType inputType) {
        noteManifestField();
        this.inputType = inputType;
        return this;
    }

    /** Set the output tensor type (e.g., CLASS, BBOX, VECTOR). */
    public YsdArchive setOutputType(TensorType outputType) {
        noteManifestField();
        this.outputType = outputType;
        return this;
    }

    /** Set the preprocessing configuration (e.g., normalization, resize). */
    public YsdArchive setPreprocessing(Map<String, Object> preprocessing) {
        noteManifestField();
        this.preprocessing = preprocessing;
        return this;
    }

    // ══════════════════════════════════════════════════════════
    // v3 新增 Setters
    // ══════════════════════════════════════════════════════════

    /** Set model identity. */
    public YsdArchive setIdentity(String name, String version) {
        noteManifestField();
        this.identityName = name;
        this.identityVersion = version;
        return this;
    }

    public YsdArchive setIdentityAuthor(String author) { noteManifestField(); this.identityAuthor = author; return this; }
    public YsdArchive setIdentityLicense(String license) { noteManifestField(); this.identityLicense = license; return this; }
    public YsdArchive setIdentityDescription(String desc) { noteManifestField(); this.identityDescription = desc; return this; }
    public YsdArchive setIdentityTags(String[] tags) { noteManifestField(); this.identityTags = tags; return this; }
    public YsdArchive setIdentityHomepage(String url) { noteManifestField(); this.identityHomepage = url; return this; }
    public YsdArchive setIdentityPaper(String url) { noteManifestField(); this.identityPaper = url; return this; }

    /** Set the framework that trained this model. */
    public YsdArchive setFramework(String framework) { noteManifestField(); this.framework = framework; return this; }

    /** Set v3 input schema array. Each entry: {name, type, shape, dtype, semantic, optional, ...}. */
    public YsdArchive setInputs(java.util.List<Map<String, Object>> inputs) { noteManifestField(); this.inputs = inputs; return this; }

    /** Set v3 output schema array. Each entry: {name, type, shape, dtype, semantic, labels, ...}. */
    public YsdArchive setOutputs(java.util.List<Map<String, Object>> outputs) { noteManifestField(); this.outputs = outputs; return this; }

    /** Set model dependencies. */
    public YsdArchive setDependencies(java.util.List<Map<String, Object>> deps) { noteManifestField(); this.dependencies = deps; return this; }

    /** Set pipeline definition. */
    public YsdArchive setPipeline(Map<String, Object> pipeline) { noteManifestField(); this.pipeline = pipeline; return this; }

    /** Set inference capabilities. */
    public YsdArchive setCapabilities(Map<String, Object> caps) { noteManifestField(); this.capabilities = caps; return this; }

    /** Set model card (documentation, metrics, changelog). */
    public YsdArchive setModelCard(Map<String, Object> card) { noteManifestField(); this.modelCard = card; return this; }

    // ══════════════════════════════════════════════════════════
    // v3 新增 Getters
    // ══════════════════════════════════════════════════════════

    public String identityName() { return identityName; }
    public String identityVersion() { return identityVersion; }
    public String identityAuthor() { return identityAuthor; }
    public String identityLicense() { return identityLicense; }
    public String identityDescription() { return identityDescription; }
    public String[] identityTags() { return identityTags; }
    public String identityHomepage() { return identityHomepage; }
    public String identityPaper() { return identityPaper; }
    public String framework() { return framework; }
    public java.util.List<Map<String, Object>> inputs() { return inputs; }
    public java.util.List<Map<String, Object>> outputs() { return outputs; }
    public java.util.List<Map<String, Object>> dependencies() { return dependencies; }
    public Map<String, Object> pipeline() { return pipeline; }
    public Map<String, Object> capabilities() { return capabilities; }
    public Map<String, Object> modelCard() { return modelCard; }

    public boolean hasIdentity() { return identityName != null; }
    public boolean hasInputs() { return inputs != null && !inputs.isEmpty(); }
    public boolean hasOutputs() { return outputs != null && !outputs.isEmpty(); }
    public boolean hasDependencies() { return dependencies != null && !dependencies.isEmpty(); }
    public boolean hasPipeline() { return pipeline != null; }
    public boolean hasCapabilities() { return capabilities != null; }
    public boolean hasModelCard() { return modelCard != null; }

    // ==================== Getters ====================

    public int ysdVersion() {
        return ysdVersion;
    }

    /** The module class name (informational). Also surfaces incomplete-load warnings. */
    public String moduleClass() {
        warnIfIncomplete();
        return moduleClass;
    }

    public String created() {
        return created;
    }

    /** Named parameter data (neural network weights). */
    public Map<String, double[]> params() {
        return params;
    }

    /** Named float[] parameter data (neural network weights, FP32 — no conversion needed). */
    public Map<String, float[]> floatParams() {
        return floatParams;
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
     *
     * <p>Side effect: calls {@link #warnIfIncomplete()} (may log a one-time WARN when
     * this archive was loaded without a {@code ysd.json} entry or without a module
     * class).</p>
     *
     * <p>Matching is exact ({@link Class#isInstance}); there is no numeric widening.
     * JSON-parsed numbers arrive as {@code Integer}, {@code Long}, or {@code Double}
     * depending on magnitude and format, so request {@code Number.class} when the
     * concrete numeric type is not known.</p>
     *
     * @param key  the metadata key
     * @param type the expected runtime type
     * @return the value, or null if the key is absent, the stored value is null,
     *         or its runtime type is not an instance of {@code type}
     */
    @SuppressWarnings("unchecked")
    public <T> T getMeta(String key, Class<T> type) {
        warnIfIncomplete();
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

    // ==================== Model Metadata Getters ====================

    /** Get the model type. */
    public ModelType modelType() {
        return modelType;
    }

    /** Get the data type. */
    public DataType dataType() {
        return dataType;
    }

    /** Get the input tensor shape. */
    public int[] inputShape() {
        return inputShape;
    }

    /** Get the output tensor shape. */
    public int[] outputShape() {
        return outputShape;
    }

    /** Get the input tensor type. */
    public TensorType inputType() {
        return inputType;
    }

    /** Get the output tensor type. */
    public TensorType outputType() {
        return outputType;
    }

    /** Get the preprocessing configuration. */
    public Map<String, Object> preprocessing() {
        return preprocessing;
    }

    // ==================== Convenience ====================

    /** True if this archive contains any parameter blobs. */
    public boolean hasParams() {
        return !params.isEmpty() || !floatParams.isEmpty();
    }

    /** True if this archive contains any metadata. */
    public boolean hasMetadata() {
        return !metadata.isEmpty();
    }

    @Override
    public String toString() {
        warnIfIncomplete();
        return "YsdArchive{version=" + ysdVersion
                + ", class=" + moduleClass
                + ", params=" + params.size()
                + ", metaKeys=" + metadata.keySet()
                + ", extras=" + extraEntries.size() + "}";
    }
}
