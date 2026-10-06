package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestReporter;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Compiles every complete example embedded in the documentation trees.
 * Skips are surfaced (never silent): JUnit reports the assumption message.
 *
 * <p>Vacuous-pass guard (design: complete examples compile; fragments are only
 * counted and output to the test report; extraction/format drift must fail
 * LOUDLY): a file fails when its claiming-fence count exceeds its extracted
 * snippet count — i.e. at least one java fence claims completeness
 * ({@code class}+{@code void main(}, any visibility, comment text ignored)
 * but does not extract. The failure names the file and the first unextracted
 * claiming fence's first body line. This covers the partial case (one fence
 * extracts, a sibling claiming fence does not), not just the all-unextracted
 * one. Fragment-only files pass. Per-file granularity — a file whose every
 * claiming fence extracts passes even if sibling fences are fragments.
 */
class DocExampleCompileTest {

    @Test
    void allCompleteDocExamplesCompile(TestReporter testReporter) throws IOException {
        Assumptions.assumeFalse("false".equals(System.getProperty("yishape.docs.compile")),
                "skipped: -Dyishape.docs.compile=false");
        // Default "docs" (repo layout). Override for scratch proving runs only.
        Path docs = Path.of(System.getProperty("yishape.docs.root", "docs"));
        Assumptions.assumeTrue(Files.isDirectory(docs),
                "skipped: docs/ directory not found");

        List<DocSnippetExtractor.Snippet> snippets = new ArrayList<>();
        int scannedMd = 0;
        int filesWithJavaFences = 0;
        int fragments = 0;
        int claimingUnextracted = 0;
        List<String> guardFailures = new ArrayList<>();
        for (String tree : List.of("en", "zh")) {
            Path dir = docs.resolve(tree);
            if (!Files.isDirectory(dir)) {
                continue; // tree not created yet (batch 0) — 0 snippets is a valid pass
            }
            try (Stream<Path> walk = Files.walk(dir)) {
                for (Path p : walk.filter(x -> x.toString().endsWith(".md")).toList()) {
                    scannedMd++;
                    String src = Files.readString(p);
                    String label = p.toString().replace('\\', '/');
                    DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(src, label);
                    if (scan.javaFences() == 0) {
                        continue;
                    }
                    filesWithJavaFences++;
                    fragments += scan.fragments();
                    snippets.addAll(scan.snippets());
                    if (scan.claimingUnextracted()) {
                        claimingUnextracted++;
                        guardFailures.add(scan.guardFailure(label));
                    }
                }
            }
        }
        // Fragments are legitimate and are only counted into the report.
        testReporter.publishEntry("doc-snippets",
                "files=" + filesWithJavaFences
                        + " complete=" + snippets.size()
                        + " fragments=" + fragments
                        + " claiming-unextracted=" + claimingUnextracted);
        // Per-file vacuous-pass guard: extraction/format drift fails LOUDLY.
        final int scannedMdFinal = scannedMd;
        assertTrue(guardFailures.isEmpty(),
                () -> "scanned " + scannedMdFinal + " markdown file(s) under "
                        + docs + "/en|zh but left claiming fence(s) unextracted"
                        + " in file(s) that claim a complete example — check "
                        + "```java/~~~java fence format or class/main patterns:\n"
                        + String.join("\n", guardFailures));
        // className is the output-file key — a collision would silently overwrite a .java file
        long distinct = snippets.stream().map(DocSnippetExtractor.Snippet::className).distinct().count();
        assertEquals(snippets.size(), distinct, () -> {
            List<String> names = snippets.stream().map(DocSnippetExtractor.Snippet::className).toList();
            List<String> dupes = names.stream()
                    .filter(c -> names.stream().filter(c::equals).count() > 1)
                    .distinct()
                    .toList();
            return "DocSnip class-name collision " + dupes
                    + " — output files would overwrite each other";
        });
        List<String> errors = DocSnippetCompiler.compile(snippets, Path.of("target/doc-examples"));
        assertTrue(errors.isEmpty(),
                () -> "doc examples failed to compile:\n" + String.join("\n", errors));
    }
}
