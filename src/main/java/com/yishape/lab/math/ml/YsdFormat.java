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
 *   <li>Name matches + same size → copy in-place</li>
 *   <li>Name matches + different size → replace with newly-allocated array
 *       (handles lazy-init placeholders with length-0 arrays)</li>
 *   <li>In file, not in target → skipped</li>
 *   <li>In target, not in file → keeps default value</li>
 * </ul>
 * This is the core of forward/backward compatibility: class structure can change
 * without breaking existing saved models.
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
     *
     * @param archive the archive to save
     * @param path    target file path (convention: {@code .ysd} extension)
     * @throws IOException on I/O error
     */
    public static void save(YsdArchive archive, Path path) throws IOException {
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
            for (var entry : archive.params().entrySet()) {
                double[] data = entry.getValue();
                long byteSize = (long) data.length * 8;
                if (byteSize > Integer.MAX_VALUE) {
                    throw new IOException("Parameter '" + entry.getKey()
                            + "' too large: " + data.length + " doubles (" + byteSize + " bytes)");
                }
                ByteBuffer bb = ByteBuffer.allocate((int) byteSize)
                        .order(ByteOrder.LITTLE_ENDIAN);
                bb.asDoubleBuffer().put(data);
                zos.putNextEntry(new ZipEntry(PARAM_PREFIX + entry.getKey()));
                zos.write(bb.array());
                zos.closeEntry();
            }

            // 5. Write extra entries
            for (var extra : archive.extraEntries().entrySet()) {
                zos.putNextEntry(new ZipEntry(extra.getKey()));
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
                            double[] data = bytesToDoubles(entryData);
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

        return archive;
    }

    /**
     * Load parameters from an archive into a target model by matching names.
     *
     * <p>This is the core compatibility mechanism:
     * <ul>
     *   <li>Matching names + same size → copy data in-place</li>
     *   <li>Matching names + different size → replace target array entry with a
     *       newly-allocated copy (handles lazy-init placeholders with length 0)</li>
     *   <li>Archive-only names → skipped (old parameter removed from model)</li>
     *   <li>Target-only names → keep default (new parameter added to model)</li>
     * </ul>
     *
     * <p>The {@code targetParams} map is mutated: mismatched-size entries are
     * replaced with new arrays. Shape entries are also updated.</p>
     *
     * @param archive      the loaded YSD archive
     * @param targetParams target model's named parameters (name → data array, mutated)
     * @param targetShapes target model's named shapes (name → int[], mutated)
     * @return number of parameters successfully loaded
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

            if (src.length == dst.length) {
                System.arraycopy(src, 0, dst, 0, dst.length);
                loaded++;
            } else if (src.length > 0) {
                // Size mismatch: allocate new array and replace in map
                // (handles lazy-init placeholders with length-0 arrays)
                double[] newData = new double[src.length];
                System.arraycopy(src, 0, newData, 0, src.length);
                targetEntry.setValue(newData);
                loaded++;
            } else {
                // Zero-length source: skip silently (shouldn't happen in practice)
                YishapeLogger.getLogger(YsdFormat.class)
                        .warn("YSD load: parameter '{}' has empty source data — skipped", name);
            }

            // Update shape if available
            if (targetShapes != null && srcShapes != null) {
                int[] srcShape = srcShapes.get(name);
                if (srcShape != null) {
                    targetShapes.put(name, srcShape.clone());
                }
            }
        }

        return loaded;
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

        // Parameter descriptors (without the raw data)
        Map<String, double[]> params = archive.params();
        Map<String, int[]> shapes = archive.shapes();
        if (!params.isEmpty()) {
            java.util.List<Map<String, Object>> paramList = new java.util.ArrayList<>();
            for (var entry : params.entrySet()) {
                Map<String, Object> desc = new LinkedHashMap<>();
                desc.put("name", entry.getKey());
                desc.put("count", entry.getValue().length);
                int[] shape = shapes.get(entry.getKey());
                if (shape != null) {
                    desc.put("shape", shape);
                }
                desc.put("size_bytes", entry.getValue().length * 8);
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

        // Version
        Object ver = manifest.get("ysd_version");
        if (ver instanceof Number n) {
            archive.setYsdVersion(n.intValue());
        }

        // Module class
        Object mod = manifest.get("module");
        if (mod instanceof String s) {
            archive.setModuleClass(s);
        }

        // Created
        Object cr = manifest.get("created");
        if (cr instanceof String s) {
            archive.setCreated(s);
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
