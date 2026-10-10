package com.yishape.lab.math.ml;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.FileOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * F1-FUa: a {@code ysd.json} whose only populated section is the parameter table
 * must take the same manifest-handling path as a full manifest.
 *
 * <p>Before the fix, {@code YsdFormat.parseManifestInto} filled {@code shapes()}
 * via raw map puts and never marked the manifest as seen, so a parameters-only
 * manifest was reported as "manifest missing" even though {@code ysd.json} was
 * present and parsed — inconsistent with identity-only / v2-compat-only manifests
 * (see {@code YsdMissingManifestTest}) which correctly suppress that warning.</p>
 */
public class YsdParametersOnlyManifestTest {

    private static String captureStderr(Runnable action) {
        PrintStream prev = System.err;
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        PrintStream capture = new PrintStream(buf, true, StandardCharsets.UTF_8);
        System.setErr(capture);
        try {
            action.run();
        } finally {
            System.setErr(prev);
            capture.flush();
        }
        return buf.toString(StandardCharsets.UTF_8);
    }

    /** Six little-endian doubles matching shape [2,3]. */
    private static byte[] blob48() {
        byte[] data = new byte[48];
        for (int i = 0; i < 6; i++) {
            double v = i + 0.5;
            long bits = Double.doubleToLongBits(v);
            for (int b = 0; b < 8; b++) {
                data[i * 8 + b] = (byte) ((bits >>> (8 * b)) & 0xFF);
            }
        }
        return data;
    }

    private static Path writeZip(Path file, String manifestJson) throws Exception {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file.toFile()))) {
            zos.putNextEntry(new ZipEntry("ysd.json"));
            zos.write(manifestJson.getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
            zos.putNextEntry(new ZipEntry("p/w"));
            zos.write(blob48());
            zos.closeEntry();
        }
        return file;
    }

    private static final String PARAMETERS_ONLY_MANIFEST =
            "{\"parameters\":[{\"name\":\"w\",\"shape\":[2,3],\"count\":6,\"size_bytes\":48}]}";

    private static final String FULL_MANIFEST =
            "{\"ysd_version\":3,\"module\":\"demo.Model\",\"created\":\"2026-01-01T00:00:00Z\","
                    + "\"parameters\":[{\"name\":\"w\",\"shape\":[2,3],\"count\":6,\"size_bytes\":48}],"
                    + "\"metadata\":{}}";

    @Test
    void parametersOnlyManifestFieldsMatchFullManifest(@TempDir Path dir) throws Exception {
        Path paramsOnly = writeZip(dir.resolve("params-only.ysd"), PARAMETERS_ONLY_MANIFEST);
        Path full = writeZip(dir.resolve("full.ysd"), FULL_MANIFEST);

        YsdArchive[] boxes = new YsdArchive[2];
        captureStderr(() -> {
            try {
                boxes[0] = YsdFormat.load(paramsOnly);
                boxes[1] = YsdFormat.load(full);
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(boxes[0]);
        assertNotNull(boxes[1]);

        assertEquals(boxes[1].params().keySet(), boxes[0].params().keySet(),
                "parameter names must match the full-manifest path");
        assertArrayEquals(boxes[1].params().get("w"), boxes[0].params().get("w"),
                "parameter data must match the full-manifest path");
        assertArrayEquals(boxes[1].shapes().get("w"), boxes[0].shapes().get("w"),
                "parameter shapes must match the full-manifest path");
        assertArrayEquals(new int[]{2, 3}, boxes[0].shapes().get("w"),
                "shape [2,3] from the parameter table must be restored");
    }

    @Test
    void parametersOnlyManifestDoesNotFalseWarnMissingManifest(@TempDir Path dir) throws Exception {
        Path file = writeZip(dir.resolve("params-only.ysd"), PARAMETERS_ONLY_MANIFEST);

        YsdArchive[] box = new YsdArchive[1];
        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                box[0].toString();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0]);
        long falseWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, falseWarns,
                "parameters-only manifest must not be reported as 'manifest missing'; logs:\n" + logs);
    }

    @Test
    void fullManifestDoesNotFalseWarnMissingManifest(@TempDir Path dir) throws Exception {
        Path file = writeZip(dir.resolve("full.ysd"), FULL_MANIFEST);

        YsdArchive[] box = new YsdArchive[1];
        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                box[0].toString();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0]);
        assertEquals("demo.Model", box[0].moduleClass());
        long falseWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, falseWarns,
                "full manifest must not warn about a missing manifest; logs:\n" + logs);
    }

    /**
     * Consistency guard: a parameters-only manifest has no {@code module} field, so
     * the module-null advisory is expected — but it must not be phrased as a missing
     * manifest. Compare against the full manifest, which has {@code module} and must
     * stay quiet on that count too.
     */
    @Test
    void moduleAbsentIsAdvisedWithoutManifestMissingWording(@TempDir Path dir) throws Exception {
        Path paramsOnly = writeZip(dir.resolve("params-only.ysd"), PARAMETERS_ONLY_MANIFEST);
        Path full = writeZip(dir.resolve("full.ysd"), FULL_MANIFEST);

        YsdArchive[] boxes = new YsdArchive[2];
        String logsParamsOnly = captureStderr(() -> {
            try {
                boxes[0] = YsdFormat.load(paramsOnly);
                boxes[0].moduleClass();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });
        String logsFull = captureStderr(() -> {
            try {
                boxes[1] = YsdFormat.load(full);
                boxes[1].moduleClass();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNull(boxes[0].moduleClass(), "parameters-only manifest has no module field");
        assertEquals("demo.Model", boxes[1].moduleClass());

        long paramsOnlyMissingWording = logsParamsOnly.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, paramsOnlyMissingWording,
                "module-null advisory must not be phrased as a missing manifest; logs:\n" + logsParamsOnly);

        long fullWarns = logsFull.lines().filter(l -> l.contains("WARN")).count();
        assertEquals(0, fullWarns,
                "full manifest with module set must emit no warnings; logs:\n" + logsFull);
    }

    /** Shape restore must handle the JSON list form the writer actually emits. */
    @Test
    void parameterShapesFromJsonListAreRestored(@TempDir Path dir) throws Exception {
        Path file = writeZip(dir.resolve("params-only.ysd"),
                "{\"parameters\":[{\"name\":\"w\",\"shape\":[2,3]}]}");

        YsdArchive[] box = new YsdArchive[1];
        captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0]);
        assertArrayEquals(new int[]{2, 3}, box[0].shapes().get("w"));
        assertEquals(1, box[0].params().size());
        assertArrayEquals(new double[]{0.5, 1.5, 2.5, 3.5, 4.5, 5.5},
                box[0].params().get("w"), 1e-12,
                "blob data must round-trip unchanged");
    }
}
