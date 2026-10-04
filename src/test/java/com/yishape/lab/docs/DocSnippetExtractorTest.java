package com.yishape.lab.docs;

import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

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
}
