package com.yishape.lab.math.ml;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.FileOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 67: lenient YSD load of an archive without {@code ysd.json} must not be silent.
 *
 * <p>Capture seam: same as {@code PdfFallbackLoggingTest} — slf4j-simple writes
 * WARN to {@code System.err} at call time ({@code cacheOutputStream} defaults to
 * false), so {@link System#setErr} sees the line.</p>
 */
public class YsdMissingManifestTest {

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

    /** Zip with only a parameter blob — no {@code ysd.json} manifest. */
    private static Path writeManifestlessZip(Path dir) throws Exception {
        Path file = dir.resolve("missing-manifest.ysd");
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file.toFile()))) {
            zos.putNextEntry(new ZipEntry("p/w"));
            zos.write(new byte[8]); // one little-endian double
            zos.closeEntry();
        }
        return file;
    }

    /** Minimal target exercising the default lenient fromYsd path. */
    private static final class DummyModel implements ISerializableModel {
        Map<String, Object> restored;

        @Override
        public Map<String, Object> toParams() {
            return new LinkedHashMap<>();
        }

        @Override
        public void fromParams(Map<String, Object> params) {
            this.restored = params;
        }
    }

    @Test
    void lenientLoadWithoutManifestWarnsAndDoesNotThrow(@TempDir Path dir) throws Exception {
        Path file = writeManifestlessZip(dir);
        DummyModel target = new DummyModel();

        String logs = captureStderr(() -> ISerializableModel.load(file.toString(), target));

        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest")
                        || l.toLowerCase().contains("incomplete"))
                .count();
        assertTrue(manifestWarns >= 1,
                "lenient load of manifest-less archive must WARN (manifest missing / incomplete); logs:\n" + logs);
    }

    @Test
    void ysdFormatLoadWithoutManifestWarns(@TempDir Path dir) throws Exception {
        Path file = writeManifestlessZip(dir);
        YsdArchive[] box = new YsdArchive[1];

        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                // Post-load accessors (module-resolution path) must surface incompleteness.
                box[0].moduleClass();
                box[0].toString();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0], "load still returns an archive (behavior unchanged)");
        assertEquals(1, box[0].params().size(), "params still load (behavior unchanged)");
        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest")
                        || l.toLowerCase().contains("incomplete"))
                .count();
        assertTrue(manifestWarns >= 1,
                "manifest-less load must emit at least one WARN; logs:\n" + logs);
    }

    /**
     * Fail-before for Fix 1: {@code YsdFormat.load} itself must warn when the
     * manifest is absent — before any accessor ({@code moduleClass()}/{@code getMeta()}/
     * {@code toString()}) is invoked. Consumers such as {@code extractParamShapes}
     * never touch those accessors and would otherwise stay silent.
     */
    @Test
    void loadWarnsWithoutTouchingAccessors(@TempDir Path dir) throws Exception {
        Path file = writeManifestlessZip(dir);
        YsdArchive[] box = new YsdArchive[1];

        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                // Intentionally touch NO warn-hooked accessors.
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0], "load still returns an archive (behavior unchanged)");
        assertEquals(1, box[0].params().size(), "params still load (behavior unchanged)");
        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest")
                        || l.toLowerCase().contains("incomplete"))
                .count();
        assertTrue(manifestWarns >= 1,
                "load() alone must WARN for a manifest-less archive (no accessor call); logs:\n" + logs);
    }

    /**
     * Tracker repro shape: {@code extractParamShapes} consumes {@code params()}/{@code shapes()}
     * only — no {@code moduleClass()}/{@code getMeta()}/{@code toString()}. The warn must
     * already have fired inside {@code load}.
     */
    @Test
    void extractParamShapesWarnsWithoutTouchingAccessors(@TempDir Path dir) throws Exception {
        Path file = writeManifestlessZip(dir);

        String logs = captureStderr(() -> {
            Map<String, int[]> shapes = YsdFormat.extractParamShapes(file);
            assertNotNull(shapes);
        });

        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest")
                        || l.toLowerCase().contains("incomplete"))
                .count();
        assertTrue(manifestWarns >= 1,
                "extractParamShapes on a manifest-less archive must WARN via load(); logs:\n" + logs);
    }

    /**
     * Fix 2 false-warn direction: a manifest whose only populated fields are identity
     * sub-fields (set via the six identity setters during parse) must not be reported
     * as "manifest missing".
     */
    @Test
    void identityOnlyManifestDoesNotFalseWarnMissingManifest(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("identity-only.ysd");
        String manifest = "{\"identity\":{\"author\":\"alice\",\"license\":\"MIT\","
                + "\"description\":\"demo\",\"tags\":[\"ml\"],"
                + "\"homepage\":\"https://example.com\",\"paper\":\"https://arxiv.org/abs/0\"}}";
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file.toFile()))) {
            zos.putNextEntry(new ZipEntry("ysd.json"));
            zos.write(manifest.getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
            zos.putNextEntry(new ZipEntry("p/w"));
            zos.write(new byte[8]);
            zos.closeEntry();
        }

        YsdArchive[] box = new YsdArchive[1];
        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                // Trigger the warn check (consumer path). A manifest WAS present
                // (identity sub-fields only) — must not report "manifest missing".
                box[0].toString();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0]);
        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, manifestWarns,
                "identity-only manifest must not false-warn 'manifest missing'; logs:\n" + logs);
    }

    @Test
    void healthyArchiveWithManifestEmitsNoManifestWarning(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("good.ysd");
        YsdArchive a = YsdArchive.create()
                .setModuleClass("demo.Model")
                .setIdentityAuthor("alice")
                .setIdentityLicense("MIT")
                .setIdentityDescription("demo")
                .setIdentityTags(new String[]{"ml"})
                .setIdentityHomepage("https://example.com")
                .setIdentityPaper("https://arxiv.org/abs/0")
                .putParam("w", new double[]{1.5, -0.5}, new int[]{2});
        YsdFormat.save(a, file);

        YsdArchive[] box = new YsdArchive[1];
        String logs = captureStderr(() -> {
            try {
                box[0] = YsdFormat.load(file);
                // Touch the same post-load accessor as the incomplete case.
                box[0].moduleClass();
                box[0].toString();
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        });

        assertNotNull(box[0]);
        assertEquals("demo.Model", box[0].moduleClass());
        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, manifestWarns,
                "healthy archive must not warn about a missing manifest; logs:\n" + logs);
    }

    /**
     * Same false-warn direction for v2-compat manifest fields: a manifest whose only
     * populated fields are inputShape/outputShape/inputType/outputType must not be
     * reported as "manifest missing".
     */
    @Test
    void v2CompatOnlyManifestDoesNotFalseWarnMissingManifest(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("v2-compat-only.ysd");
        String manifest = "{\"inputShape\":[1,3,224,224],\"outputShape\":[1,1000],"
                + "\"inputType\":\"IMAGE\",\"outputType\":\"CLASS\"}";
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file.toFile()))) {
            zos.putNextEntry(new ZipEntry("ysd.json"));
            zos.write(manifest.getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
            zos.putNextEntry(new ZipEntry("p/w"));
            zos.write(new byte[8]);
            zos.closeEntry();
        }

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
        long manifestWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("manifest missing")
                        || l.toLowerCase().contains("incomplete archive"))
                .count();
        assertEquals(0, manifestWarns,
                "v2-compat-only manifest must not false-warn 'manifest missing'; logs:\n" + logs);
    }
}
