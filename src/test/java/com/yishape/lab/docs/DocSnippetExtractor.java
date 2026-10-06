package com.yishape.lab.docs;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Extracts complete, compilable examples (public class + main, no package
 * declaration) from markdown documents. Each snippet's class is renamed to a
 * unique {@code DocSnip<hex>} so the same original class name appearing in
 * en/zh trees (or different files) never collides at compile time.
 *
 * <p>Fence scanning uses the canonical rule defined in
 * {@code scripts/doc_fences.py} — keep the rule and the named fixture cases in
 * {@link DocSnippetExtractorTest} in sync with {@code scripts/check_doc_links.py}
 * {@code --self-test} ({@code fence-rule/*} cases).
 */
public final class DocSnippetExtractor {

    /** source label, fence ordinal within that source, class name, renamed code */
    public record Snippet(String source, int index, String className, String code) {}

    /**
     * One fenced block per the canonical rule.
     *
     * <p>Canonical rule (same as {@code scripts/doc_fences.py}):
     * <ul>
     *   <li>Open: {@code ^\s*(`{3,}|~{3,})\s*(info)?\s*$} — any indent, run of
     *       &gt;=3 backticks or &gt;=3 tildes, optional info string. A fence
     *       whose info string is exactly {@code java} is a JAVA fence.</li>
     *   <li>Close: {@code ^\s*(`{3,}|~{3,})\s*$} whose character matches the
     *       open's character and whose run length is &gt;= the open's run
     *       length. (So ```` closes ```.)</li>
     * </ul>
     *
     * @param ordinal 0-based fence ordinal within the source
     * @param java    true when the info string is exactly {@code java}
     * @param info    info string, stripped; empty when absent
     * @param body    lines strictly between open and close (close line excluded);
     *                for an unclosed fence, the lines after the open to end of input
     * @param closed  false when no matching close was found
     */
    public record Fence(int ordinal, boolean java, String info, String body, boolean closed) {}

    /** Open: any indent, run of >=3 backticks or >=3 tildes, optional info string. */
    private static final Pattern FENCE_OPEN = Pattern.compile("^\\s*(`{3,}|~{3,})\\s*(.*?)\\s*$");
    /** Close candidate: run of >=3 backticks or >=3 tildes and nothing else. */
    private static final Pattern FENCE_CLOSE = Pattern.compile("^\\s*(`{3,}|~{3,})\\s*$");

    private static final Pattern CLASS = Pattern.compile(
            "public\\s+(?:final\\s+|abstract\\s+)?class\\s+(\\w+)");
    private static final Pattern MAIN = Pattern.compile("public\\s+static\\s+void\\s+main\\s*\\(");
    private static final Pattern PACKAGE = Pattern.compile("^\\s*package\\s", Pattern.MULTILINE);
    /** Claim heuristic, any visibility: see {@link #claimsCompleteness}. */
    private static final Pattern CLASS_ANY = Pattern.compile("class\\s+\\w+");
    private static final Pattern MAIN_ANY = Pattern.compile("void\\s+main\\s*\\(");

    private DocSnippetExtractor() {}

    /**
     * Scan every fenced region in {@code markdown} under the canonical rule.
     * CRLF line endings are tolerated ({@code \r} is whitespace to the patterns).
     */
    public static List<Fence> scanFences(String markdown) {
        List<Fence> out = new ArrayList<>();
        String[] lines = markdown.split("\n", -1);
        int i = 0;
        int ordinal = 0;
        while (i < lines.length) {
            Matcher open = FENCE_OPEN.matcher(lines[i]);
            if (!open.matches()) {
                i++;
                continue;
            }
            String run = open.group(1);
            char ch = run.charAt(0);
            int length = run.length();
            String info = open.group(2) == null ? "" : open.group(2).trim();
            int j = i + 1;
            int close = -1;
            while (j < lines.length) {
                Matcher cm = FENCE_CLOSE.matcher(lines[j]);
                if (cm.matches()) {
                    String crun = cm.group(1);
                    if (crun.charAt(0) == ch && crun.length() >= length) {
                        close = j;
                        break;
                    }
                }
                j++;
            }
            String body = close >= 0
                    ? String.join("\n", Arrays.copyOfRange(lines, i + 1, close))
                    : String.join("\n", Arrays.copyOfRange(lines, i + 1, lines.length));
            out.add(new Fence(ordinal++, info.equals("java"), info, body, close >= 0));
            i = close >= 0 ? close + 1 : lines.length;
        }
        return out;
    }

    /** True when this line is a fence open whose info string is exactly {@code java}. */
    public static boolean isJavaFenceOpen(String line) {
        Matcher open = FENCE_OPEN.matcher(line);
        return open.matches() && "java".equals(open.group(2) == null ? "" : open.group(2).trim());
    }

    public static List<Snippet> extract(String markdown, String sourceLabel) {
        List<Snippet> out = new ArrayList<>();
        for (Fence fence : scanFences(markdown)) {
            Snippet s = tryExtract(fence, sourceLabel);
            if (s != null) {
                out.add(s);
            }
        }
        return out;
    }

    /**
     * One snippet from this fence, or {@code null} when it is not a complete
     * extractable example (non-java, unclosed, fragment, or refused by the
     * public-class/main/no-package contract).
     *
     * <p>Pattern matching runs on {@link #stripComments comment-stripped} code
     * so prose in comments can never manufacture a snippet; the returned
     * {@link Snippet#code()} keeps the original body (comments intact) for
     * compilation.
     */
    private static Snippet tryExtract(Fence fence, String sourceLabel) {
        if (!fence.java() || !fence.closed()) {
            return null;
        }
        String body = fence.body();
        String code = stripComments(body);
        Matcher cm = CLASS.matcher(code);
        if (!(cm.find() && MAIN.matcher(code).find()
                && !PACKAGE.matcher(code).find())) {
            return null;
        }
        String original = cm.group(1);
        String unique = "DocSnip" + Long.toHexString(
                (sourceLabel + "#" + fence.ordinal()).hashCode() & 0xFFFFFFFFL);
        // quoteReplacement: replaceAll's 2nd arg is a regex
        // replacement string where '$' and '\' are special;
        // DocSnip names never contain them, but harden so a
        // future name change cannot silently corrupt the rename.
        String renamed = body.replaceAll(
                "\\b" + Pattern.quote(original) + "\\b",
                Matcher.quoteReplacement(unique));
        return new Snippet(sourceLabel, fence.ordinal(), unique, renamed);
    }

    /**
     * True when a java fence body claims to be a complete example: it has both
     * a class declaration ({@code class\s+\w+}) and a main method
     * ({@code void\s+main\s*\()}), any visibility.
     *
     * <p>Runs on {@link #stripComments comment-stripped} code — comment text
     * can never claim completeness (a fragment whose only matches sit in
     * {@code //} / {@code /* *&#47;} prose is a legitimate fragment). Real code
     * still claims. Deliberately NO capitalization constraint on the class
     * name: {@code class foo} + main is a claim (it would be unextractable and
     * thus invisible if we required {@code [A-Z]}).
     *
     * <p>A claiming fence MUST survive extraction and compile. A body that
     * refuses to extract under {@link #extract} (e.g. {@code class Foo}+main
     * without {@code public}, or a {@code package} line) is drift and must
     * alarm — never pass silently. Everything else is a legitimate fragment:
     * counted in the test report, never compiled.
     */
    public static boolean claimsCompleteness(String body) {
        String code = stripComments(body);
        return CLASS_ANY.matcher(code).find() && MAIN_ANY.matcher(code).find();
    }

    /**
     * Blank out Java comment text (spaces, newlines preserved) so claim/extract
     * patterns never fire on prose. Handles {@code //} line comments and
     * {@code /* *&#47;} blocks; {@code //} inside string/char literals is NOT a
     * comment (URLs like {@code "http://x"} survive). Quote state honors
     * backslash escapes. String literal <em>contents</em> are left intact —
     * the risk surface is comment prose, and blanking strings would break the
     * extractor's rename of code that mentions a class name inside a string.
     */
    static String stripComments(String body) {
        StringBuilder out = new StringBuilder(body.length());
        int n = body.length();
        int i = 0;
        // 0=code, 1=string, 2=char, 3=line comment, 4=block comment
        int state = 0;
        char quote = 0;
        while (i < n) {
            char c = body.charAt(i);
            char next = i + 1 < n ? body.charAt(i + 1) : '\0';
            switch (state) {
                case 0 -> { // code
                    if (c == '"' || c == '\'') {
                        state = c == '"' ? 1 : 2;
                        quote = c;
                        out.append(c);
                    } else if (c == '/' && next == '/') {
                        state = 3;
                        out.append("  ");
                        i++; // consume the second '/'
                    } else if (c == '/' && next == '*') {
                        state = 4;
                        out.append("  ");
                        i++; // consume the '*'
                    } else {
                        out.append(c);
                    }
                }
                case 1, 2 -> { // string or char literal
                    out.append(c);
                    if (c == '\\' && next != '\0') {
                        out.append(next);
                        i++;
                    } else if (c == quote) {
                        state = 0;
                    }
                }
                case 3 -> { // line comment: blank until newline
                    if (c == '\n') {
                        state = 0;
                        out.append(c);
                    } else {
                        out.append(c == '\r' ? c : ' ');
                    }
                }
                case 4 -> { // block comment: blank until */
                    if (c == '*' && next == '/') {
                        state = 0;
                        out.append("  ");
                        i++;
                    } else if (c == '\n' || c == '\r') {
                        out.append(c);
                    } else {
                        out.append(' ');
                    }
                }
                default -> out.append(c);
            }
            i++;
        }
        return out.toString();
    }

    /**
     * Per-file fence classification + extraction for the vacuous-pass guard.
     *
     * @param javaFences          java fences found under the canonical rule
     * @param fragments           java fences that do NOT claim completeness
     * @param claiming            java fences that claim completeness
     * @param claimingUnextracted {@code claiming > snippets.size()} — true when
     *                            at least one claiming fence did not extract.
     *                            Sound because every extracted snippet comes
     *                            from a claiming fence (the extractor's
     *                            complete pattern implies the claim shapes)
     *                            and each fence yields at most one snippet, so
     *                            {@code claiming - snippets} counts unextracted
     *                            claiming fences. This catches the partial case
     *                            ({@code claiming=2 snippets=1}) that
     *                            {@code claiming > 0 && snippets.isEmpty()}
     *                            silently missed.
     * @param claimingFirstLine   first body line of the first claiming fence
     *                            that failed to extract (the alarm's locator),
     *                            or {@code null} when every claiming fence
     *                            extracted
     * @param snippets            what {@link #extract} produced for this file
     */
    public record FileScan(int javaFences, int fragments, int claiming,
                           boolean claimingUnextracted, String claimingFirstLine,
                           List<Snippet> snippets) {
        /** Failure text for {@link #claimingUnextracted()} — names file + fence line. */
        public String guardFailure(String sourceLabel) {
            return sourceLabel + ": " + claiming
                    + " fence(s) claim a complete example but only "
                    + snippets.size() + " extracted"
                    + " — first unextracted claiming fence first line: "
                    + claimingFirstLine;
        }
    }

    public static FileScan scanFile(String markdown, String sourceLabel) {
        List<Fence> fences = scanFences(markdown);
        int javaFences = 0;
        int fragments = 0;
        int claiming = 0;
        String unextractedFirstLine = null;
        List<Snippet> snippets = new ArrayList<>();
        for (Fence fence : fences) {
            if (!fence.java()) {
                continue;
            }
            javaFences++;
            boolean claims = claimsCompleteness(fence.body());
            if (claims) {
                claiming++;
            } else {
                fragments++;
            }
            Snippet s = tryExtract(fence, sourceLabel);
            if (s != null) {
                snippets.add(s);
            } else if (claims && unextractedFirstLine == null) {
                // Locator: name the claiming fence that actually failed,
                // not merely the first claiming fence in the file.
                unextractedFirstLine = firstLine(fence.body());
            }
        }
        return new FileScan(javaFences, fragments, claiming,
                claiming > snippets.size(), unextractedFirstLine, snippets);
    }

    private static String firstLine(String body) {
        int nl = body.indexOf('\n');
        return nl < 0 ? body : body.substring(0, nl);
    }
}
