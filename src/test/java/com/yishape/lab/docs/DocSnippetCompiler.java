package com.yishape.lab.docs;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import javax.tools.Diagnostic;
import javax.tools.DiagnosticCollector;
import javax.tools.JavaCompiler;
import javax.tools.JavaFileObject;
import javax.tools.StandardJavaFileManager;
import javax.tools.ToolProvider;

/**
 * Compiles extracted doc snippets with the JDK compiler and maps diagnostics
 * back to the originating markdown file.
 *
 * <p>Each snippet is compiled in isolation — one javac task per unit, never a
 * batch. A reader copies ONE fence, so every example must stand alone: batch
 * success masks non-standalone snippets (a sibling's types satisfy references)
 * and batch failure masks siblings (parse errors abort attribution before type
 * checking). Shared secondary type names across en/zh mirrors are not a defect
 * under the one-fence contract and are not gated here; only duplicate
 * {@code className} values are rejected up front (they would overwrite each
 * other's {@code .java} file).
 */
public final class DocSnippetCompiler {

    /** Parse-garbage emits cascading diagnostics; 3 is enough to diagnose a fence. */
    private static final int MAX_ERRORS_PER_SNIPPET = 3;

    private DocSnippetCompiler() {}

    /** No checked throws: setup IO is exceptional (harness bug / bad outDir),
     * not a doc-example diagnostic, so it surfaces as {@link UncheckedIOException}. */
    public static List<String> compile(List<DocSnippetExtractor.Snippet> snippets, Path outDir) {
        try {
            return doCompile(snippets, outDir);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static List<String> doCompile(List<DocSnippetExtractor.Snippet> snippets, Path outDir)
            throws IOException {
        if (snippets.isEmpty()) {
            return List.of();
        }
        List<String> dups = detectClassNameDuplicates(snippets);
        if (!dups.isEmpty()) {
            // Same className writes the same .java file — stop before the overwrite.
            return dups;
        }

        Files.createDirectories(outDir);
        cleanArtifacts(outDir);

        List<Path> sources = new ArrayList<>();
        for (var s : snippets) {
            Path file = outDir.resolve(s.className() + ".java");
            Files.writeString(file, s.code());
            sources.add(file);
        }

        JavaCompiler javac = ToolProvider.getSystemJavaCompiler();
        if (javac == null) {
            return List.of("JDK compiler unavailable — run tests on a JDK, not a JRE");
        }
        List<String> options = List.of("-d", outDir.toString(), "-classpath", classpath());

        List<String> errors = new ArrayList<>();
        for (int i = 0; i < snippets.size(); i++) {
            errors.addAll(compileOne(javac, snippets.get(i), sources.get(i), options));
        }
        return errors;
    }

    /** Duplicate className (extractor hash collision) would silently overwrite the .java file. */
    private static List<String> detectClassNameDuplicates(List<DocSnippetExtractor.Snippet> snippets) {
        List<String> errors = new ArrayList<>();
        Map<String, DocSnippetExtractor.Snippet> byClass = new HashMap<>();
        for (var s : snippets) {
            var prev = byClass.put(s.className(), s);
            if (prev != null) {
                errors.add("duplicate DocSnip class " + s.className()
                        + " from " + origin(prev) + " and " + origin(s)
                        + " — extractor hash collision");
            }
        }
        return errors;
    }

    private static String origin(DocSnippetExtractor.Snippet s) {
        return s.source() + " (block #" + s.index() + ")";
    }

    private static List<String> compileOne(JavaCompiler javac,
                                           DocSnippetExtractor.Snippet snippet,
                                           Path source,
                                           List<String> options) throws IOException {
        DiagnosticCollector<JavaFileObject> diags = new DiagnosticCollector<>();
        try (StandardJavaFileManager fm = javac.getStandardFileManager(diags, null, null)) {
            Iterable<? extends JavaFileObject> units = fm.getJavaFileObjectsFromPaths(List.of(source));
            javac.getTask(null, fm, diags, options, null, units).call();
        }
        String src = origin(snippet);
        List<String> errors = new ArrayList<>();
        for (Diagnostic<? extends JavaFileObject> d : diags.getDiagnostics()) {
            if (d.getKind() != Diagnostic.Kind.ERROR) {
                continue;
            }
            if (errors.size() >= MAX_ERRORS_PER_SNIPPET) {
                break;
            }
            errors.add(src + ", snippet line " + d.getLineNumber() + ": " + d.getMessage(null));
        }
        return errors;
    }

    private static void cleanArtifacts(Path outDir) throws IOException {
        // Stale .java/.class from earlier runs confuse inspection and can shadow a
        // rewritten source; delete only those extensions, never the directory itself.
        try (Stream<Path> files = Files.list(outDir)) {
            for (Path p : files.toList()) {
                String name = p.getFileName().toString();
                if (name.endsWith(".java") || name.endsWith(".class")) {
                    deleteQuietly(p);
                }
            }
        }
    }

    private static void deleteQuietly(Path p) {
        try {
            Files.deleteIfExists(p);
        } catch (IOException ignored) {
            // best-effort
        }
    }

    private static String classpath() {
        // Surefire may expose only a manifest-only booter jar in java.class.path,
        // so the project output dirs are appended explicitly.
        String cp = System.getProperty("java.class.path", "");
        List<String> parts = new ArrayList<>(List.of(cp.split(Pattern.quote(java.io.File.pathSeparator))));
        for (String extra : new String[] {"target/classes", "target/test-classes"}) {
            if (Files.isDirectory(Path.of(extra)) && !parts.contains(extra)) {
                parts.add(extra);
            }
        }
        return String.join(java.io.File.pathSeparator, parts);
    }
}
