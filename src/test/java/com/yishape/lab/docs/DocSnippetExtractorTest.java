package com.yishape.lab.docs;

import java.util.List;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit pins for extraction and for the canonical fence rule.
 *
 * <p>{@code fenceRule*} cases mirror {@code fence-rule/*} in
 * {@code scripts/check_doc_links.py --self-test}: same case names
 * ({@link DisplayName}) and the SAME literal fixtures. Keep both sides in
 * sync — drift there is the defect this suite exists to catch.
 */
class DocSnippetExtractorTest {

    private static final String COMPLETE = """
            ```java
            public class VectorBasicExample {
                public static void main(String[] args) {
                    System.out.println("hi");
                }
            }
            ```
            """;

    @Test
    void extractsCompleteExampleWithUniqueClassName() {
        List<DocSnippetExtractor.Snippet> snippets =
                DocSnippetExtractor.extract(COMPLETE, "docs/en/Vector-Examples.md");
        assertEquals(1, snippets.size());
        DocSnippetExtractor.Snippet s = snippets.get(0);
        assertNotEquals("VectorBasicExample", s.className());
        assertTrue(s.className().startsWith("DocSnip"));
        assertTrue(s.code().contains("class " + s.className()));
        assertFalse(s.code().contains("class VectorBasicExample"));
    }

    @Test
    void skipsFragmentsWithoutMain() {
        String md = """
                ```java
                IVector<Double> v = Linalg.vector(new double[]{1.0});
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }

    @Test
    void skipsSnippetsWithPackageDeclaration() {
        String md = """
                ```java
                package com.example;
                public class A { public static void main(String[] a) {} }
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }

    @Test
    void sameClassInDifferentFilesGetsDifferentNames() {
        String md = "```java\npublic class Foo { public static void main(String[] a) {} }\n```";
        String a = DocSnippetExtractor.extract(md, "docs/en/A.md").get(0).className();
        String b = DocSnippetExtractor.extract(md, "docs/zh/A.md").get(0).className();
        assertNotEquals(a, b);
    }

    @Test
    void onlyJavaFencesAreConsidered() {
        String md = """
                ```python
                print("not java")
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "x.md").isEmpty());
    }

    /**
     * CRLF sources must extract the same snippet content as LF (fence regexes
     * tolerate trailing {@code \r}). Code equality after stripping {@code \r}
     * subsumes rename correctness — a rename failure or a truncated body would
     * break it. className equality is intentionally not asserted separately:
     * className derives only from {@code (sourceLabel + "#" + ordinal).hashCode()}
     * and cannot differ for LF vs CRLF, so such an assert would be tautological.
     */
    @Test
    void crlfLineEndingsMatchLfExtraction() {
        String lf = COMPLETE;
        String crlf = lf.replace("\n", "\r\n");
        List<DocSnippetExtractor.Snippet> fromLf =
                DocSnippetExtractor.extract(lf, "docs/en/Vector-Examples.md");
        List<DocSnippetExtractor.Snippet> fromCrlf =
                DocSnippetExtractor.extract(crlf, "docs/en/Vector-Examples.md");
        assertEquals(1, fromCrlf.size());
        assertEquals(fromLf.size(), fromCrlf.size());
        assertEquals(fromLf.get(0).code(), fromCrlf.get(0).code().replace("\r", ""));
    }

    /**
     * Designed behavior: the extractor renames only the FIRST public class in a
     * fence and leaves later ones untouched. Two public classes in one unit is a
     * javac one-public-class-per-file violation — that loud compile failure is
     * intended and not redesigned here.
     */
    @Test
    void twoPublicClassesSelectsFirstAndIgnoresLater() {
        String md = "```java\n"
                + "public class First {\n"
                + "    public static void main(String[] args) {\n"
                + "        System.out.println(\"a\");\n"
                + "    }\n"
                + "}\n"
                + "public class Second {\n"
                + "    public static void main(String[] args) {\n"
                + "        System.out.println(\"b\");\n"
                + "    }\n"
                + "}\n"
                + "```\n";
        List<DocSnippetExtractor.Snippet> snippets =
                DocSnippetExtractor.extract(md, "x.md");
        assertEquals(1, snippets.size());
        DocSnippetExtractor.Snippet s = snippets.get(0);
        // First class renamed; second left as-is (ignored).
        assertFalse(s.code().contains("class First"));
        assertTrue(s.code().contains("class " + s.className()));
        assertTrue(s.code().contains("public class Second"));
    }

    // --- claim classifier (FIX-B) — used by DocExampleCompileTest's per-file
    // vacuous-pass guard. Fragment = legitimate (counted, never compiled);
    // claiming = MUST extract and compile, else the guard alarms.

    /** Fragment-only body is a fragment: counted, not compiled, no alarm. */
    @Test
    void claimClassifierFragmentOnlyBody() {
        String body = "int x = 1;\nSystem.out.println(x);";
        assertFalse(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "\n```\n", "x.md");
        assertEquals(1, scan.javaFences());
        assertEquals(1, scan.fragments());
        assertEquals(0, scan.claiming());
        assertFalse(scan.claimingUnextracted());
        assertTrue(scan.snippets().isEmpty());
    }

    /** class+main (package-private) still claims — extractor will refuse it. */
    @Test
    void claimClassifierClassPlusMainBody() {
        String body = "class Foo { void main(String[] a) {} }";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "\n```\n", "x.md");
        assertEquals(1, scan.claiming());
        assertEquals(0, scan.fragments());
    }

    /** public class+main claims AND extracts. */
    @Test
    void claimClassifierPublicClassPlusMainExtracts() {
        String body = "public class VectorBasicExample {\n"
                + "    public static void main(String[] args) {\n"
                + "        System.out.println(\"hi\");\n"
                + "    }\n"
                + "}\n";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "```\n", "docs/en/Vector-Examples.md");
        assertEquals(1, scan.claiming());
        assertEquals(0, scan.fragments());
        assertFalse(scan.claimingUnextracted());
        assertEquals(1, scan.snippets().size());
    }

    /**
     * class+main with a {@code package} line claims completeness but the
     * extractor refuses it (public-class/main/no-package contract) — the
     * loud-alarm case the per-file guard must fail on.
     */
    @Test
    void claimClassifierClassPlusMainWithPackageIsClaimingButUnextracted() {
        String body = "package com.example;\n"
                + "class A { void main(String[] a) {} }";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "\n```\n", "docs/en/Packaged.md");
        assertEquals(1, scan.claiming());
        assertTrue(scan.snippets().isEmpty());
        assertTrue(scan.claimingUnextracted());
        // First body line locates the fence in the file (open line is just ```java).
        assertEquals("package com.example;", scan.claimingFirstLine());
        assertTrue(scan.guardFailure("docs/en/Packaged.md").contains("docs/en/Packaged.md"));
        assertTrue(scan.guardFailure("docs/en/Packaged.md").contains("package com.example;"));
    }

    // --- N5/N6: per-claim vacuous residual + comment-blind claim heuristic.

    /**
     * N5: a file with 2 claiming fences where only 1 extracts
     * ({@code claiming=2 snippets=1}) must FAIL — the old
     * {@code claiming > 0 && snippets.isEmpty()} was silent here.
     */
    @Test
    void guardFailsWhenOneOfTwoClaimingFencesUnextracted() {
        String md = """
                ```java
                public class VectorBasicExample {
                    public static void main(String[] args) {
                        System.out.println("hi");
                    }
                }
                ```
                ```java
                class Foo { void main(String[] a) {} }
                ```
                """;
        DocSnippetExtractor.FileScan scan =
                DocSnippetExtractor.scanFile(md, "docs/en/Mixed.md");
        assertEquals(2, scan.claiming());
        assertEquals(0, scan.fragments());
        assertEquals(1, scan.snippets().size());
        assertTrue(scan.claimingUnextracted());
        // Locator names the fence that actually failed, not the first claiming one.
        assertEquals("class Foo { void main(String[] a) {} }", scan.claimingFirstLine());
        String failure = scan.guardFailure("docs/en/Mixed.md");
        assertTrue(failure.contains("docs/en/Mixed.md"));
        assertTrue(failure.contains("class Foo { void main(String[] a) {} }"));
    }

    /** N6a: comment-only claim shapes are prose — a fragment, not a claim. */
    @Test
    void claimIgnoresClaimShapesInLineComment() {
        String body = "// A class of examples with void main() entry points";
        assertFalse(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "\n```\n", "docs/en/Prose.md");
        assertEquals(1, scan.fragments());
        assertEquals(0, scan.claiming());
        assertFalse(scan.claimingUnextracted());
        assertTrue(scan.snippets().isEmpty());
    }

    /** N6a (block comment + lowercase class name, still a fragment). */
    @Test
    void claimIgnoresClaimShapesInBlockComment() {
        String body = "/*\n * class foo { void main(…) }\n */\nint x = 1;";
        assertFalse(DocSnippetExtractor.claimsCompleteness(body));
    }

    /**
     * N6: MUST NOT use a capitalization constraint. Lowercase
     * {@code class foo} + main is still a claim — it is unextractable, so a
     * {@code [A-Z]} requirement would make it invisible to the guard.
     */
    @Test
    void claimAcceptsLowercaseClassName() {
        String body = "class foo { void main(String[] a) {} }";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
        DocSnippetExtractor.FileScan scan = DocSnippetExtractor.scanFile(
                "```java\n" + body + "\n```\n", "docs/en/Lower.md");
        assertEquals(1, scan.claiming());
        assertTrue(scan.claimingUnextracted());
    }

    /** N6b: the same claim shapes in live code still claim. */
    @Test
    void claimSeesLiveCodeNotOnlyComments() {
        String body = "class Foo { void main(String[] a) {} }";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
    }

    /**
     * N6c: claim shapes in live code still claim when the rest of the body is
     * commented (comments are stripped, code is not).
     */
    @Test
    void claimSurvivesWhenOnlyRestOfBodyIsCommented() {
        String body = "// setup: class helper and void main() notes\n"
                + "int x = 1; // class counter\n"
                + "class Foo { void main(String[] a) {} }\n"
                + "// trailing note about void main() entry points";
        assertTrue(DocSnippetExtractor.claimsCompleteness(body));
    }

    /**
     * N6 + N5 together: a fragment whose only claim shapes live in comments
     * must PASS the per-file guard (it is a fragment, not a silent claiming
     * fence).
     */
    @Test
    void commentOnlyClaimShapesPassGuardAsFragment() {
        String md = """
                ```java
                // A class of examples with void main() entry points
                // class Foo { void main(…) }
                IVector<Double> v = Linalg.vector(new double[]{1.0});
                ```
                """;
        DocSnippetExtractor.FileScan scan =
                DocSnippetExtractor.scanFile(md, "docs/en/CommentOnly.md");
        assertEquals(1, scan.fragments());
        assertEquals(0, scan.claiming());
        assertFalse(scan.claimingUnextracted());
        assertNull(scan.claimingFirstLine());
        assertTrue(scan.snippets().isEmpty());
    }

    /**
     * Comment text cannot manufacture an extractable snippet either — matching
     * runs on comment-stripped code, so {@code // public class ... main(...)}
     * prose does not extract (it would not compile).
     */
    @Test
    void commentOnlyCompleteExampleDoesNotExtract() {
        String md = """
                ```java
                // public class Fake {
                //     public static void main(String[] args) {}
                // }
                int x = 1;
                ```
                """;
        assertTrue(DocSnippetExtractor.extract(md, "docs/en/Fake.md").isEmpty());
    }

    // --- fence-rule/* : canonical open/close rule. Mirrors check_doc_links.py
    // --self-test fence-rule/* cases (same names via DisplayName, same literal
    // fixtures). Keep both sides in sync.

    /** 0-indent ```java opens (JAVA fence). */
    @Test
    @DisplayName("fence-rule/zero_indent_java_open")
    void fenceRuleZeroIndentJavaOpen() {
        String md = "```java\nint x = 1;\n```\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("int x = 1;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }

    /** 4-space indented ```java opens (fence, not prose). */
    @Test
    @DisplayName("fence-rule/four_space_java_open")
    void fenceRuleFourSpaceJavaOpen() {
        String md = "    ```java\n    int x = 1;\n    ```\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("    int x = 1;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }

    /** ~~~java opens (java fence). */
    @Test
    @DisplayName("fence-rule/tilde_java_open")
    void fenceRuleTildeJavaOpen() {
        String md = "~~~java\nint x = 1;\n~~~\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("int x = 1;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }

    /** ````-length close closes ```-open. */
    @Test
    @DisplayName("fence-rule/longer_close_closes_shorter_open")
    void fenceRuleLongerCloseClosesShorterOpen() {
        String md = "```java\nint x = 1;\n````\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("int x = 1;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }

    /** ``` does NOT close a ~~~~ open. */
    @Test
    @DisplayName("fence-rule/shorter_close_does_not_close_longer_tilde_open")
    void fenceRuleShorterCloseDoesNotCloseLongerTildeOpen() {
        String md = "~~~~java\nint x = 1;\n```\nint y = 2;\n~~~~\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("int x = 1;\n```\nint y = 2;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }

    /** Prose line mentioning ```java inline is NOT a fence. */
    @Test
    @DisplayName("fence-rule/prose_mention_is_not_a_fence")
    void fenceRuleProseMentionIsNotAFence() {
        String md = "Prose mentions ```java inline.\n";
        assertTrue(DocSnippetExtractor.scanFences(md).isEmpty());
    }

    /**
     * Close candidates inside a java body do not end it early unless they match
     * the close rule (~~~ wrong char; ```java carries an info string).
     */
    @Test
    @DisplayName("fence-rule/close_candidates_inside_java_body")
    void fenceRuleCloseCandidatesInsideJavaBody() {
        String md = "```java\n~~~\n```java\nint x = 1;\n```\n";
        List<DocSnippetExtractor.Fence> fs = DocSnippetExtractor.scanFences(md);
        assertEquals(1, fs.size());
        assertTrue(fs.get(0).java());
        assertEquals("~~~\n```java\nint x = 1;", fs.get(0).body());
        assertTrue(fs.get(0).closed());
    }
}
