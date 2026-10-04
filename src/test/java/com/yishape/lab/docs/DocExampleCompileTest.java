package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Compiles every complete example embedded in the documentation trees.
 * Skips are surfaced (never silent): JUnit reports the assumption message.
 */
class DocExampleCompileTest {

    @Test
    void allCompleteDocExamplesCompile() throws IOException {
        Assumptions.assumeFalse("false".equals(System.getProperty("yishape.docs.compile")),
                "skipped: -Dyishape.docs.compile=false");
        Path docs = Path.of("docs");
        Assumptions.assumeTrue(Files.isDirectory(docs),
                "skipped: docs/ directory not found");

        List<DocSnippetExtractor.Snippet> snippets = new ArrayList<>();
        int scannedMd = 0;
        for (String tree : List.of("en", "zh")) {
            Path dir = docs.resolve(tree);
            if (!Files.isDirectory(dir)) {
                continue; // tree not created yet (batch 0) — 0 snippets is a valid pass
            }
            try (Stream<Path> walk = Files.walk(dir)) {
                for (Path p : walk.filter(x -> x.toString().endsWith(".md")).toList()) {
                    scannedMd++;
                    snippets.addAll(DocSnippetExtractor.extract(
                            Files.readString(p), p.toString().replace('\\', '/')));
                }
            }
        }
        // A tree containing .md files that extracts 0 complete examples means
        // extractor/fence drift would otherwise pass silently (never-silent rule).
        assertFalse(scannedMd > 0 && snippets.isEmpty(),
                "scanned " + scannedMd + " markdown file(s) under docs/en|zh but extracted "
                        + "0 complete examples — check ```java fence format or class/main patterns");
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
