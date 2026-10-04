package com.yishape.lab.docs;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DocSnippetCompilerTest {

    private static DocSnippetExtractor.Snippet snippet(String source, int idx, String name, String code) {
        return new DocSnippetExtractor.Snippet(source, idx, name, code);
    }

    @Test
    void compilesValidSnippet() throws IOException {
        var s = snippet("t.md", 0, "DocSnipA",
                "public class DocSnipA { public static void main(String[] a) { System.out.println(1); } }");
        var errors = DocSnippetCompiler.compile(List.of(s), Path.of("target/doc-snippet-selftest"));
        assertTrue(errors.isEmpty(), () -> String.join("\n", errors));
    }

    @Test
    void reportsErrorsAttributedToSourceFile() {
        var s = snippet("docs/en/Bad.md", 3, "DocSnipB",
                "public class DocSnipB { public static void main(String[] a) { undefinedMethod(); } }");
        var errors = DocSnippetCompiler.compile(List.of(s), Path.of("target/doc-snippet-selftest"));
        assertFalse(errors.isEmpty());
        assertTrue(errors.stream().anyMatch(e -> e.contains("docs/en/Bad.md")),
                () -> String.join("\n", errors));
    }

    @Test
    void emptyInputIsNoop() throws IOException {
        assertTrue(DocSnippetCompiler.compile(List.of(), Path.of("target/doc-snippet-selftest")).isEmpty());
    }

    // Two-pass amendment: a batch containing both a parse-garbage and a type-error
    // snippet must report BOTH — single-batch javac aborts at parse and masks siblings.
    @Test
    void batchFailureReportsAllPerSnippetErrors() throws IOException {
        var bad1 = snippet("docs/en/Parse.md", 0, "DocSnipParse",
                "public class DocSnipParse { public static void main(String[] a) { ??? garbage }");
        var bad2 = snippet("docs/en/Type.md", 1, "DocSnipType",
                "public class DocSnipType { public static void main(String[] a) { undefinedMethod(); } }");
        var errors = DocSnippetCompiler.compile(List.of(bad1, bad2), Path.of("target/doc-snippet-selftest"));
        assertTrue(errors.stream().anyMatch(e -> e.contains("docs/en/Parse.md")),
                () -> "parse error masked:\n" + String.join("\n", errors));
        assertTrue(errors.stream().anyMatch(e -> e.contains("docs/en/Type.md")),
                () -> "type error masked:\n" + String.join("\n", errors));
    }
}
