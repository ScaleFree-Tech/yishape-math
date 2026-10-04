package com.yishape.lab.docs;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Extracts complete, compilable examples (public class + main, no package
 * declaration) from markdown documents. Each snippet's class is renamed to a
 * unique {@code DocSnip<hex>} so the same original class name appearing in
 * en/zh trees (or different files) never collides at compile time.
 */
public final class DocSnippetExtractor {

    /** source label, fence ordinal within that source, class name, renamed code */
    public record Snippet(String source, int index, String className, String code) {}

    private static final Pattern FENCE_OPEN = Pattern.compile("^\\s*```java\\s*$");
    private static final Pattern FENCE_CLOSE = Pattern.compile("^\\s*```\\s*$");
    private static final Pattern CLASS = Pattern.compile(
            "public\\s+(?:final\\s+|abstract\\s+)?class\\s+(\\w+)");
    private static final Pattern MAIN = Pattern.compile("public\\s+static\\s+void\\s+main\\s*\\(");
    private static final Pattern PACKAGE = Pattern.compile("^\\s*package\\s", Pattern.MULTILINE);

    private DocSnippetExtractor() {}

    public static List<Snippet> extract(String markdown, String sourceLabel) {
        List<Snippet> out = new ArrayList<>();
        String[] lines = markdown.split("\n", -1);
        int i = 0;
        int fenceOrdinal = 0;
        while (i < lines.length) {
            if (FENCE_OPEN.matcher(lines[i]).matches()) {
                int ordinal = fenceOrdinal++;
                int start = i + 1;
                int j = start;
                while (j < lines.length && !FENCE_CLOSE.matcher(lines[j]).matches()) {
                    j++;
                }
                if (j < lines.length) {
                    String body = String.join("\n", java.util.Arrays.copyOfRange(lines, start, j));
                    Matcher cm = CLASS.matcher(body);
                    if (cm.find() && MAIN.matcher(body).find()
                            && !PACKAGE.matcher(body).find()) {
                        String original = cm.group(1);
                        String unique = "DocSnip" + Long.toHexString(
                                (sourceLabel + "#" + ordinal).hashCode() & 0xFFFFFFFFL);
                        String renamed = body.replaceAll(
                                "\\b" + Pattern.quote(original) + "\\b", unique);
                        out.add(new Snippet(sourceLabel, ordinal, unique, renamed));
                    }
                }
                i = j + 1;
            } else {
                i++;
            }
        }
        return out;
    }
}
