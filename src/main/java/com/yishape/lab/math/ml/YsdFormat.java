package com.yishape.lab.math.ml;

import com.yishape.lab.util.JsonUtil;
import com.yishape.lab.util.YishapeLogger;

import java.io.ByteArrayOutputStream;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

/**
 * Read/write engine for the YSD (YiShape Data) file format.
 *
 * <h3>File format</h3>
 * A {@code .ysd} file is a standard ZIP archive containing:
 * <ul>
 *   <li><b>ysd.json</b> — JSON manifest (version, module class, parameter descriptors, metadata)</li>
 *   <li><b>p/{name}</b> — raw little-endian {@code double[]} binary blobs (one per parameter)</li>
 *   <li><b>serving.properties</b> — optional inference server configuration</li>
 *   <li><b>synset.txt</b> — optional class labels</li>
 *   <li>Arbitrary extra entries — user-defined data</li>
 * </ul>
 *
 * <h3>Compatibility</h3>
 * {@link #loadParams(YsdArchive, Map, Map)} matches by parameter <b>name</b>:
 * <ul>
 *   <li>Name matches + matching shape → copy in-place</li>
 *   <li>Name matches + <b>unallocated lazy placeholder</b> target → target is
 *       materialised from the file (this is the only case that may adopt the
 *       file's shape)</li>
 *   <li>Name matches + any other size or shape disagreement →
 *       {@link IllegalArgumentException}</li>
 *   <li>In file, not in target → skipped</li>
 *   <li>In target, not in file → keeps default value</li>
 * </ul>
 * This is the core of forward/backward compatibility: parameters can be added
 * or removed without breaking existing saved models. A parameter that exists on
 * both sides must agree — a silent resize would hand a differently-shaped weight
 * to training and inference with no signal.
 *
 * <h3>Thread safety</h3>
 * This class is stateless — all methods are static. Concurrent reads are safe;
 * concurrent writes to the same file should be externally synchronized.
 *
 * @author lteb2
 * @since 0.6.0
 * @see YsdArchive
 */
public final class YsdFormat {

    private static final String MANIFEST_ENTRY = "ysd.json";
    private static final String PARAM_PREFIX = "p/";
    private static final String SERVING_ENTRY = "serving.properties";
    private static final String SYNSET_ENTRY = "synset.txt";

    private YsdFormat() {}

    // ==================== Save ====================

    /**
     * Save a {@link YsdArchive} to a {@code .ysd} file.
     * When {@code archive.dataType()} is {@code FLOAT32}, parameters are written as
     * 4-byte little-endian float blobs; otherwise 8-byte double blobs (default).
     *
     * @param archive the archive to save
     * @param path    target file path (convention: {@code .ysd} extension)
     * @throws IOException on I/O error
     */
    public static void save(YsdArchive archive, Path path) throws IOException {
        boolean useFp32 = archive.dataType() == YsdArchive.DataType.FLOAT32;
        try (var zos = new ZipOutputStream(new FileOutputStream(path.toFile()))) {

            // 1. Write ysd.json manifest
            String manifestJson = buildManifest(archive);
            zos.putNextEntry(new ZipEntry(MANIFEST_ENTRY));
            zos.write(manifestJson.getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();

            // 2. Write serving.properties (optional)
            byte[] sp = archive.servingProperties();
            if (sp != null && sp.length > 0) {
                zos.putNextEntry(new ZipEntry(SERVING_ENTRY));
                zos.write(sp);
                zos.closeEntry();
            }

            // 3. Write synset.txt (optional)
            byte[] ss = archive.synset();
            if (ss != null && ss.length > 0) {
                zos.putNextEntry(new ZipEntry(SYNSET_ENTRY));
                zos.write(ss);
                zos.closeEntry();
            }

            // 4. Write parameter blobs
            // Collect all parameter names: prefer floatParams when FP32
            java.util.Set<String> allParamNames = new java.util.LinkedHashSet<>(archive.params().keySet());
            allParamNames.addAll(archive.floatParams().keySet());

            for (String key : allParamNames) {
                String paramName = PARAM_PREFIX + key;
                if (paramName.contains("..") || paramName.startsWith("/") || paramName.startsWith("\\")) {
                    throw new IOException("Invalid parameter name (path traversal): " + key);
                }
                zos.putNextEntry(new ZipEntry(paramName));

                float[] fData = archive.floatParams().get(key);
                if (useFp32 && fData != null) {
                    // Direct float[] path: write 4-byte float blobs without conversion
                    long byteSize = (long) fData.length * 4;
                    if (byteSize > Integer.MAX_VALUE) {
                        throw new IOException("Parameter '" + key
                                + "' too large: " + fData.length + " floats (" + byteSize + " bytes)");
                    }
                    ByteBuffer bb = ByteBuffer.allocate((int) byteSize)
                            .order(ByteOrder.LITTLE_ENDIAN);
                    bb.asFloatBuffer().put(fData);
                    zos.write(bb.array());
                } else {
                    double[] data = archive.params().get(key);
                    if (data == null) {
                        // float[] exists but we're not in FP32 mode — convert to double
                        data = new double[fData.length];
                        for (int i = 0; i < fData.length; i++) data[i] = fData[i];
                    }
                    if (useFp32) {
                        // FP32 but no float[] stored — convert double[] to float
                        long byteSize = (long) data.length * 4;
                        if (byteSize > Integer.MAX_VALUE) {
                            throw new IOException("Parameter '" + key
                                    + "' too large: " + data.length + " floats (" + byteSize + " bytes)");
                        }
                        ByteBuffer bb = ByteBuffer.allocate((int) byteSize)
                                .order(ByteOrder.LITTLE_ENDIAN);
                        for (double v : data) bb.putFloat((float) v);
                        zos.write(bb.array());
                    } else {
                        // Write as 8-byte double blobs (default)
                        long byteSize = (long) data.length * 8;
                        if (byteSize > Integer.MAX_VALUE) {
                            throw new IOException("Parameter '" + key
                                    + "' too large: " + data.length + " doubles (" + byteSize + " bytes)");
                        }
                        ByteBuffer bb = ByteBuffer.allocate((int) byteSize)
                                .order(ByteOrder.LITTLE_ENDIAN);
                        bb.asDoubleBuffer().put(data);
                        zos.write(bb.array());
                    }
                }
                zos.closeEntry();
            }

            // 5. Write extra entries
            for (var extra : archive.extraEntries().entrySet()) {
                String entryName = extra.getKey();
                if (entryName.contains("..") || entryName.startsWith("/") || entryName.startsWith("\\")) {
                    throw new IOException("Invalid extra entry name (path traversal): " + entryName);
                }
                zos.putNextEntry(new ZipEntry(entryName));
                zos.write(extra.getValue());
                zos.closeEntry();
            }
        }
    }

    // ==================== Load ====================

    /**
     * Load a {@link YsdArchive} from a {@code .ysd} file.
     *
     * @param path the file path
     * @return the populated archive
     * @throws IOException on I/O error
     */
    public static YsdArchive load(Path path) throws IOException {
        YsdArchive archive = YsdArchive.createEmpty();

        try (var zis = new ZipInputStream(new FileInputStream(path.toFile()))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                byte[] entryData = readEntry(zis);
                String name = entry.getName();

                switch (name) {
                    case MANIFEST_ENTRY -> parseManifestInto(new String(entryData, StandardCharsets.UTF_8), archive);
                    case SERVING_ENTRY -> archive.setServingProperties(entryData);
                    case SYNSET_ENTRY -> archive.setSynset(entryData);
                    default -> {
                        if (name.startsWith(PARAM_PREFIX)) {
                            String paramName = name.substring(PARAM_PREFIX.length());
                            // Determine whether this blob is f32 or f64:
                            // 1) Use dataType from manifest if available
                            // 2) Fall back to auto-detection from blob size
                            boolean isFp32 = false;
                            if (archive.dataType() == YsdArchive.DataType.FLOAT32) {
                                isFp32 = true;
                            } else if (archive.dataType() == null
                                    && entryData.length % 4 == 0 && entryData.length % 8 != 0) {
                                // Blob size is multiple of 4 but not 8 → likely f32
                                isFp32 = true;
                            }
                            double[] data;
                            if (isFp32) {
                                float[] fData = bytesToFloats(entryData);
                                data = new double[fData.length];
                                for (int i = 0; i < fData.length; i++) data[i] = fData[i];
                            } else {
                                data = bytesToDoubles(entryData);
                            }
                            archive.params().put(paramName, data);
                            // Shape will be filled from manifest if available
                        } else {
                            archive.putExtra(name, entryData);
                        }
                    }
                }
                zis.closeEntry();
            }
        }

        archive.warnIfIncomplete();
        return archive;
    }

    /**
     * Load parameters from an archive into a target model by matching names.
     *
     * <p>This is the core compatibility mechanism:
     * <ul>
     *   <li>Matching names + matching shape → copy data in-place</li>
     *   <li>Matching names + <b>lazy placeholder</b> target (not yet allocated:
     *       zero-length data or a shape with a zero dimension) → the target is
     *       materialised from the archive</li>
     *   <li>Matching names + any other size or shape disagreement →
     *       {@link IllegalArgumentException}</li>
     *   <li>Archive-only names → skipped (old parameter removed from model)</li>
     *   <li>Target-only names → keep default (new parameter added to model)</li>
     * </ul>
     *
     * <p><b>Why mismatches throw.</b> The placeholder branch is the only place
     * a target is allowed to take the archive's shape. Everywhere else a
     * disagreement means the archive was saved from a different architecture,
     * and resizing would quietly hand downstream training and inference a
     * differently-shaped weight with no signal — exactly the failure
     * {@code Module.load()} must never produce. Shape is either right or
     * refused.</p>
     *
     * <p>The {@code targetParams} map is mutated: a placeholder entry is
     * replaced with a newly-allocated array. A target shape is written only
     * when its data was actually loaded.</p>
     *
     * @param archive      the loaded YSD archive
     * @param targetParams target model's named parameters (name → data array, mutated)
     * @param targetShapes target model's named shapes (name → int[], mutated)
     * @return number of parameters successfully loaded
     * @throws IllegalArgumentException when a non-placeholder target's size or
     *         shape disagrees with the archive
     */
    public static int loadParams(YsdArchive archive,
                                  Map<String, double[]> targetParams,
                                  Map<String, int[]> targetShapes) {
        int loaded = 0;
        Map<String, double[]> srcParams = archive.params();
        Map<String, int[]> srcShapes = archive.shapes();

        for (var targetEntry : targetParams.entrySet()) {
            String name = targetEntry.getKey();
            double[] dst = targetEntry.getValue();

            // Defensive: skip entries with null data (shouldn't happen, but guard)
            if (dst == null) {
                YishapeLogger.getLogger(YsdFormat.class)
                        .warn("YSD load: parameter '{}' has null target data — skipped", name);
                continue;
            }

            double[] src = srcParams.get(name);
            if (src == null) {
                // New parameter in model, not in archive — keep default value
                continue;
            }

            int[] srcShape = (srcShapes != null) ? srcShapes.get(name) : null;
            int[] dstShape = (targetShapes != null) ? targetShapes.get(name) : null;
            boolean placeholder = isUnallocatedPlaceholder(dst, dstShape);

            if (src.length == 0) {
                // Zero-length source: nothing to load (shouldn't happen in practice)
                YishapeLogger.getLogger(YsdFormat.class)
                        .warn("YSD load: parameter '{}' has empty source data — skipped", name);
                continue;
            }

            if (src.length != dst.length) {
                if (!placeholder) {
                    throw new IllegalArgumentException(
                            "Parameter '" + name + "' size mismatch: saved=" + src.length
                            + ", model=" + dst.length
                            + " — the archive was written from a different architecture"
                            + " (only an unallocated lazy placeholder may adopt the archive's shape)");
                }
                double[] newData = new double[src.length];
                System.arraycopy(src, 0, newData, 0, src.length);
                targetEntry.setValue(newData);
                loaded++;
                if (targetShapes != null && srcShape != null) {
                    targetShapes.put(name, srcShape.clone());
                }
                continue;
            }

            if (!placeholder && srcShape != null && dstShape != null
                    && !java.util.Arrays.equals(srcShape, dstShape)) {
                throw new IllegalArgumentException(
                        "Parameter '" + name + "' shape mismatch: saved="
                        + java.util.Arrays.toString(srcShape)
                        + ", model=" + java.util.Arrays.toString(dstShape)
                        + " — same element count but a different shape is still a"
                        + " different architecture");
            }

            System.arraycopy(src, 0, dst, 0, dst.length);
            loaded++;
            if (targetShapes != null && srcShape != null) {
                targetShapes.put(name, srcShape.clone());
            }
        }

        return loaded;
    }

    /**
     * Whether a target parameter is an unallocated lazy placeholder, i.e. a
     * slot the model has deliberately not sized yet and that is therefore
     * allowed to adopt the archive's shape.
     *
     * <p>Two encodings are in use downstream and both must be recognised: a
     * zero-length data array (a YSD-deserialization constructor's stub), and a
     * shape carrying a zero dimension ({@code Parameter.lazy(out, 0)} — its
     * data is also zero-length, but the shape is the authoritative signal).</p>
     *
     * <p>A <i>allocated</i> lazy parameter is deliberately NOT a placeholder:
     * e.g. {@code Parameter.lazy(out)} materialises a zero-filled bias of
     * length {@code out}. If the archive disagrees with that length the
     * architecture changed and the load must be refused.</p>
     */
    private static boolean isUnallocatedPlaceholder(double[] data, int[] shape) {
        if (data.length == 0) return true;
        if (shape != null) {
            for (int dim : shape) {
                if (dim == 0) return true;
            }
        }
        return false;
    }

    // ==================== Manifest ====================

    @SuppressWarnings("unchecked")
    private static String buildManifest(YsdArchive archive) {
        Map<String, Object> manifest = new LinkedHashMap<>();
        manifest.put("ysd_version", archive.ysdVersion());
        if (archive.moduleClass() != null) {
            manifest.put("module", archive.moduleClass());
        }
        manifest.put("created", archive.created() != null ? archive.created() : "");

        // ══════════════════════════════════════════════════════════
        // v3 第二层：模型身份
        // ══════════════════════════════════════════════════════════
        if (archive.hasIdentity()) {
            Map<String, Object> identity = new LinkedHashMap<>();
            identity.put("name", archive.identityName());
            if (archive.identityVersion() != null) identity.put("version", archive.identityVersion());
            if (archive.identityAuthor() != null) identity.put("author", archive.identityAuthor());
            if (archive.identityLicense() != null) identity.put("license", archive.identityLicense());
            if (archive.identityDescription() != null) identity.put("description", archive.identityDescription());
            if (archive.identityTags() != null) identity.put("tags", java.util.Arrays.asList(archive.identityTags()));
            if (archive.identityHomepage() != null) identity.put("homepage", archive.identityHomepage());
            if (archive.identityPaper() != null) identity.put("paper", archive.identityPaper());
            manifest.put("identity", identity);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第三层：模型分类（兼容 v2 字段）
        // ══════════════════════════════════════════════════════════
        if (archive.modelType() != null) {
            manifest.put("modelType", archive.modelType().name());
        }
        if (archive.dataType() != null) {
            manifest.put("dataType", archive.dataType().name());
        }
        if (archive.framework() != null) {
            manifest.put("framework", archive.framework());
        }

        // ══════════════════════════════════════════════════════════
        // v3 第四层：输入/输出 Schema 数组
        // ══════════════════════════════════════════════════════════
        if (archive.hasInputs()) {
            manifest.put("inputs", archive.inputs());
        }
        if (archive.hasOutputs()) {
            manifest.put("outputs", archive.outputs());
        }

        // ══════════════════════════════════════════════════════════
        // v3 第五层：依赖与 Pipeline
        // ══════════════════════════════════════════════════════════
        if (archive.hasDependencies()) {
            manifest.put("dependencies", archive.dependencies());
        }
        if (archive.hasPipeline()) {
            manifest.put("pipeline", archive.pipeline());
        }

        // ══════════════════════════════════════════════════════════
        // v3 第六层：推理能力声明
        // ══════════════════════════════════════════════════════════
        if (archive.hasCapabilities()) {
            manifest.put("capabilities", archive.capabilities());
        }

        // ══════════════════════════════════════════════════════════
        // v3 第七层：模型卡片
        // ══════════════════════════════════════════════════════════
        if (archive.hasModelCard()) {
            manifest.put("modelCard", archive.modelCard());
        }

        // ══════════════════════════════════════════════════════════
        // v2 兼容字段（v3 必须保留）
        // ══════════════════════════════════════════════════════════
        if (archive.inputShape() != null) {
            manifest.put("inputShape", archive.inputShape());
        }
        if (archive.outputShape() != null) {
            manifest.put("outputShape", archive.outputShape());
        }
        if (archive.inputType() != null) {
            manifest.put("inputType", archive.inputType().name());
        }
        if (archive.outputType() != null) {
            manifest.put("outputType", archive.outputType().name());
        }
        if (archive.preprocessing() != null) {
            manifest.put("preprocessing", archive.preprocessing());
        }

        // Parameter descriptors (without the raw data)
        Map<String, double[]> params = archive.params();
        Map<String, float[]> floatParams = archive.floatParams();
        Map<String, int[]> shapes = archive.shapes();
        boolean isFp32 = archive.dataType() == YsdArchive.DataType.FLOAT32;
        int bytesPerElement = isFp32 ? 4 : 8;

        java.util.Set<String> allParamNames = new java.util.LinkedHashSet<>(params.keySet());
        allParamNames.addAll(floatParams.keySet());

        if (!allParamNames.isEmpty()) {
            java.util.List<Map<String, Object>> paramList = new java.util.ArrayList<>();
            for (String key : allParamNames) {
                Map<String, Object> desc = new LinkedHashMap<>();
                desc.put("name", key);
                // Prefer floatParams for count when available
                float[] fData = floatParams.get(key);
                double[] dData = params.get(key);
                int count = fData != null ? fData.length : (dData != null ? dData.length : 0);
                desc.put("count", count);
                int[] shape = shapes.get(key);
                if (shape != null) {
                    desc.put("shape", shape);
                }
                desc.put("size_bytes", (long) count * bytesPerElement);
                paramList.add(desc);
            }
            manifest.put("parameters", paramList);
        }

        // Metadata (tree structures, hyperparameters, etc.)
        if (archive.hasMetadata()) {
            manifest.put("metadata", archive.metadata());
        }

        // Flags for optional entries
        manifest.put("has_serving", archive.servingProperties() != null);
        manifest.put("has_synset", archive.synset() != null);

        return JsonUtil.toJson(manifest);
    }

    @SuppressWarnings("unchecked")
    private static void parseManifestInto(String json, YsdArchive archive) {
        Map<String, Object> manifest = JsonUtil.fromJson(json);
        // The ysd.json entry itself is the evidence the manifest was present, even
        // when it populates only the parameter table (or nothing recognisable).
        // Without this, parameters-only manifests were reported as "manifest missing".
        archive.noteManifestField();

        // Version
        Object ver = manifest.get("ysd_version");
        if (ver instanceof Number n) {
            archive.setYsdVersion(n.intValue());
        }

        // Module class. The canonical key is "module" (written by YsdFormat.save),
        // but the Rust exporter historically wrote "className" for the same fact,
        // so archives produced by the GPU path looked like they had no module
        // class and every load warned. Accept both; "module" wins when present.
        Object mod = manifest.get("module");
        if (mod == null) {
            mod = manifest.get("className");
        }
        if (mod instanceof String s) {
            archive.setModuleClass(s);
        }

        // Created
        Object cr = manifest.get("created");
        if (cr instanceof String s) {
            archive.setCreated(s);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第二层：模型身份
        // ══════════════════════════════════════════════════════════
        Object identityObj = manifest.get("identity");
        if (identityObj instanceof Map<?, ?> idMap) {
            Object idName = idMap.get("name");
            Object idVer = idMap.get("version");
            if (idName instanceof String n && idVer instanceof String v) {
                archive.setIdentity(n, v);
            }
            Object author = idMap.get("author");
            if (author instanceof String s) archive.setIdentityAuthor(s);
            Object license = idMap.get("license");
            if (license instanceof String s) archive.setIdentityLicense(s);
            Object desc = idMap.get("description");
            if (desc instanceof String s) archive.setIdentityDescription(s);
            Object tags = idMap.get("tags");
            if (tags instanceof java.util.List<?> tagList) {
                archive.setIdentityTags(tagList.stream().map(Object::toString).toArray(String[]::new));
            }
            Object homepage = idMap.get("homepage");
            if (homepage instanceof String s) archive.setIdentityHomepage(s);
            Object paper = idMap.get("paper");
            if (paper instanceof String s) archive.setIdentityPaper(s);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第三层：模型分类
        // ══════════════════════════════════════════════════════════
        Object modelTypeObj = manifest.get("modelType");
        if (modelTypeObj instanceof String s) {
            try {
                archive.setModelType(YsdArchive.ModelType.valueOf(s));
            } catch (IllegalArgumentException e) {
                // Ignore invalid model type (forward compatibility)
            }
        }

        Object dataTypeObj = manifest.get("dataType");
        if (dataTypeObj instanceof String s) {
            try {
                archive.setDataType(YsdArchive.DataType.valueOf(s));
            } catch (IllegalArgumentException e) {
                // Ignore invalid data type
            }
        }

        Object frameworkObj = manifest.get("framework");
        if (frameworkObj instanceof String s) {
            archive.setFramework(s);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第四层：输入/输出 Schema 数组
        // ══════════════════════════════════════════════════════════
        Object inputsObj = manifest.get("inputs");
        if (inputsObj instanceof java.util.List<?> list) {
            archive.setInputs((java.util.List<Map<String, Object>>) list);
        }

        Object outputsObj = manifest.get("outputs");
        if (outputsObj instanceof java.util.List<?> list) {
            archive.setOutputs((java.util.List<Map<String, Object>>) list);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第五层：依赖与 Pipeline
        // ══════════════════════════════════════════════════════════
        Object depsObj = manifest.get("dependencies");
        if (depsObj instanceof java.util.List<?> list) {
            archive.setDependencies((java.util.List<Map<String, Object>>) list);
        }

        Object pipelineObj = manifest.get("pipeline");
        if (pipelineObj instanceof Map<?, ?> m) {
            archive.setPipeline((Map<String, Object>) m);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第六层：推理能力声明
        // ══════════════════════════════════════════════════════════
        Object capsObj = manifest.get("capabilities");
        if (capsObj instanceof Map<?, ?> m) {
            archive.setCapabilities((Map<String, Object>) m);
        }

        // ══════════════════════════════════════════════════════════
        // v3 第七层：模型卡片
        // ══════════════════════════════════════════════════════════
        Object cardObj = manifest.get("modelCard");
        if (cardObj instanceof Map<?, ?> m) {
            archive.setModelCard((Map<String, Object>) m);
        }

        // ══════════════════════════════════════════════════════════
        // v2 兼容字段
        // ══════════════════════════════════════════════════════════
        Object inputShapeObj = manifest.get("inputShape");
        if (inputShapeObj instanceof int[] iShape) {
            archive.setInputShape(iShape);
        } else if (inputShapeObj instanceof java.util.List<?> sl) {
            int[] shape = new int[sl.size()];
            for (int i = 0; i < sl.size(); i++) {
                Object elem = sl.get(i);
                shape[i] = elem instanceof Number n ? n.intValue() : 0;
            }
            archive.setInputShape(shape);
        }

        Object outputShapeObj = manifest.get("outputShape");
        if (outputShapeObj instanceof int[] iShape) {
            archive.setOutputShape(iShape);
        } else if (outputShapeObj instanceof java.util.List<?> sl) {
            int[] shape = new int[sl.size()];
            for (int i = 0; i < sl.size(); i++) {
                Object elem = sl.get(i);
                shape[i] = elem instanceof Number n ? n.intValue() : 0;
            }
            archive.setOutputShape(shape);
        }

        Object inputTypeObj = manifest.get("inputType");
        if (inputTypeObj instanceof String s) {
            try {
                archive.setInputType(YsdArchive.TensorType.valueOf(s));
            } catch (IllegalArgumentException e) {
                // Ignore invalid tensor type
            }
        }

        Object outputTypeObj = manifest.get("outputType");
        if (outputTypeObj instanceof String s) {
            try {
                archive.setOutputType(YsdArchive.TensorType.valueOf(s));
            } catch (IllegalArgumentException e) {
                // Ignore invalid tensor type
            }
        }

        Object preprocessingObj = manifest.get("preprocessing");
        if (preprocessingObj instanceof Map<?, ?> m) {
            archive.setPreprocessing((Map<String, Object>) m);
        }

        // Parameter shapes (data is in separate ZIP entries)
        Object paramsList = manifest.get("parameters");
        if (paramsList instanceof java.util.List<?> list) {
            for (Object item : list) {
                if (item instanceof Map<?, ?> m) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> desc = (Map<String, Object>) m;
                    String name = (String) desc.get("name");
                    Object shapeObj = desc.get("shape");
                    if (name != null) {
                        if (shapeObj instanceof int[] iShape) {
                            archive.shapes().put(name, iShape);
                        } else if (shapeObj instanceof double[] dShape) {
                            int[] shape = new int[dShape.length];
                            for (int i = 0; i < dShape.length; i++) shape[i] = (int) dShape[i];
                            archive.shapes().put(name, shape);
                        } else if (shapeObj instanceof java.util.List<?> sl) {
                            int[] shape = new int[sl.size()];
                            for (int i = 0; i < sl.size(); i++) {
                                Object elem = sl.get(i);
                                shape[i] = elem instanceof Number n ? n.intValue() : 0;
                            }
                            archive.shapes().put(name, shape);
                        }
                    }
                }
            }
        }

        // Metadata
        Object meta = manifest.get("metadata");
        if (meta instanceof Map<?, ?> m) {
            archive.setMetadata((Map<String, Object>) m);
        }
    }

    // ==================== Helpers ====================

    /** Read a ZIP entry fully into a byte array. */
    private static byte[] readEntry(ZipInputStream zis) throws IOException {
        var baos = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int len;
        while ((len = zis.read(buf)) > 0) {
            baos.write(buf, 0, len);
        }
        return baos.toByteArray();
    }

    /** Convert little-endian bytes to double[]. */
    private static double[] bytesToDoubles(byte[] bytes) {
        if (bytes.length % 8 != 0) {
            YishapeLogger.getLogger(YsdFormat.class)
                    .warn("YSD load: parameter blob size {} not multiple of 8 — truncating", bytes.length);
        }
        int count = bytes.length / 8;
        double[] data = new double[count];
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(data);
        return data;
    }

    /** Convert little-endian bytes to float[]. */
    private static float[] bytesToFloats(byte[] bytes) {
        if (bytes.length % 4 != 0) {
            YishapeLogger.getLogger(YsdFormat.class)
                    .warn("YSD load: f32 parameter blob size {} not multiple of 4 — truncating", bytes.length);
        }
        int count = bytes.length / 4;
        float[] data = new float[count];
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(data);
        return data;
    }

    // ==================== Convenience load ====================

    /**
     * Load serving.properties from a .ysd file as a String.
     */
    public static String loadServingProperties(Path path) throws IOException {
        return loadTextEntry(path, SERVING_ENTRY);
    }

    /**
     * Load synset.txt from a .ysd file as a String.
     */
    public static String loadSynset(Path path) throws IOException {
        return loadTextEntry(path, SYNSET_ENTRY);
    }

    private static String loadTextEntry(Path path, String entryName) throws IOException {
        try (var zis = new ZipInputStream(new FileInputStream(path.toFile()))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                if (entry.getName().equals(entryName)) {
                    byte[] data = readEntry(zis);
                    zis.closeEntry();
                    return new String(data, StandardCharsets.UTF_8);
                }
                zis.closeEntry();
            }
        }
        return null;
    }

    /**
     * Extract parameter shapes from a .ysd file without loading all parameter data.
     * Useful for validation or model construction before full load.
     */
    public static Map<String, int[]> extractParamShapes(Path path) {
        try {
            YsdArchive archive = load(path);
            return new LinkedHashMap<>(archive.shapes());
        } catch (IOException e) {
            YishapeLogger.getLogger(YsdFormat.class).warn("Failed to extract shapes from {}", path, e);
            return new LinkedHashMap<>();
        }
    }
}
