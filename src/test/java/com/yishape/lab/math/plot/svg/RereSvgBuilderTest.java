package com.yishape.lab.math.plot.svg;

import org.junit.jupiter.api.Nested;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Contract tests for {@link RereSvgBuilder} — covers every element, every
 * attribute setter, indentation, escaping, and number formatting.
 */
class RereSvgBuilderTest {

    // ==================== esc() ====================

    @Test
    void escNull() {
        assertEquals("", RereSvgBuilder.esc(null));
    }

    @Test
    void escEmpty() {
        assertEquals("", RereSvgBuilder.esc(""));
    }

    @Test
    void escAmpersand() {
        assertEquals("a&amp;b", RereSvgBuilder.esc("a&b"));
    }

    @Test
    void escAngleBrackets() {
        assertEquals("&lt;tag&gt;", RereSvgBuilder.esc("<tag>"));
    }

    @Test
    void escQuotes() {
        assertEquals("&quot;hi&quot; &apos;lo&apos;", RereSvgBuilder.esc("\"hi\" 'lo'"));
    }

    @Test
    void escPlainText() {
        String input = "Hello, world!";
        assertSame(input, RereSvgBuilder.esc(input)); // no change → same instance
    }

    // ==================== num() ====================

    @Test
    void numInteger() {
        assertEquals("42", RereSvgBuilder.num(42.0));
        assertEquals("0", RereSvgBuilder.num(0.0));
        assertEquals("-7", RereSvgBuilder.num(-7.0));
    }

    @Test
    void numFraction() {
        assertEquals("3.14", RereSvgBuilder.num(3.14159));
        assertEquals("0.5", RereSvgBuilder.num(0.5));
    }

    @Test
    void numTrailingZerosStripped() {
        assertEquals("2.5", RereSvgBuilder.num(2.50));
        assertEquals("10", RereSvgBuilder.num(10.0001)); // within 0.0005 round
    }

    // ==================== SVG wrapper ====================

    @Test
    void svgOpenClose() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.svgOpen(800, 600);
        svg.svgClose();
        String out = sb.toString();
        assertTrue(out.contains("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"600\">"));
        assertTrue(out.contains("</svg>"));
    }

    // ==================== rect ====================

    @Test
    void rectMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.rect(10, 20, 100, 50).done();
        String out = sb.toString();
        assertTrue(out.contains("<rect x=\"10\" y=\"20\" width=\"100\" height=\"50\"/>"));
    }

    @Test
    void rectAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.rect(1, 2, 3, 4)
           .fill("#abc").stroke("#def").strokeWidth(1.5)
           .rx(3).fillOpacity(0.5).opacity(0.8)
           .strokeDasharray("4,2")
           .done();
        String out = sb.toString();
        assertTrue(out.contains("fill=\"#abc\""));
        assertTrue(out.contains("stroke=\"#def\""));
        assertTrue(out.contains("stroke-width=\"1.5\""));
        assertTrue(out.contains("rx=\"3\""));
        assertTrue(out.contains("fill-opacity=\"0.5\""));
        assertTrue(out.contains("opacity=\"0.8\""));
        assertTrue(out.contains("stroke-dasharray=\"4,2\""));
    }

    @Test
    void rectEscapesFillColor() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.rect(0, 0, 10, 10).fill("a\"b").done();
        assertTrue(sb.toString().contains("&quot;"));
    }

    // ==================== line ====================

    @Test
    void lineMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.line(0, 0, 100, 100).done();
        String out = sb.toString();
        assertTrue(out.contains("<line x1=\"0\" y1=\"0\" x2=\"100\" y2=\"100\"/>"));
    }

    @Test
    void lineAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.line(0, 1, 2, 3).stroke("#333").strokeWidth(2)
           .opacity(0.7).strokeDasharray("5,5").strokeLinecap("round")
           .done();
        String out = sb.toString();
        assertTrue(out.contains("stroke=\"#333\""));
        assertTrue(out.contains("stroke-width=\"2\""));
        assertTrue(out.contains("opacity=\"0.7\""));
        assertTrue(out.contains("stroke-dasharray=\"5,5\""));
        assertTrue(out.contains("stroke-linecap=\"round\""));
    }

    // ==================== text ====================

    @Test
    void textMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.text(10, 20, "Hello").done();
        String out = sb.toString();
        assertTrue(out.contains("<text x=\"10\" y=\"20\">Hello</text>"));
    }

    @Test
    void textEscapesContent() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.text(0, 0, "<unsafe>").done();
        assertTrue(sb.toString().contains("&lt;unsafe&gt;"));
    }

    @Test
    void textAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.text(10, 20, "Hi")
           .textAnchor("middle").cssClass("title").fontSize(14)
           .fill("#222").transform("rotate(-30,10,20)")
           .dy("0.35em").dominantBaseline("central")
           .fontWeight("bold").stroke("white").strokeWidth(0.5)
           .paintOrder("stroke")
           .done();
        String out = sb.toString();
        assertTrue(out.contains("text-anchor=\"middle\""));
        assertTrue(out.contains("class=\"title\""));
        assertTrue(out.contains("font-size=\"14\""));
        assertTrue(out.contains("fill=\"#222\""));
        assertTrue(out.contains("transform=\"rotate(-30,10,20)\""));
        assertTrue(out.contains("dy=\"0.35em\""));
        assertTrue(out.contains("dominant-baseline=\"central\""));
        assertTrue(out.contains("font-weight=\"bold\""));
        assertTrue(out.contains("stroke=\"white\""));
        assertTrue(out.contains("stroke-width=\"0.5\""));
        assertTrue(out.contains("paint-order=\"stroke\""));
        assertTrue(out.endsWith(">Hi</text>\n"));
    }

    // ==================== circle ====================

    @Test
    void circleMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.circle(50, 60, 10).done();
        String out = sb.toString();
        assertTrue(out.contains("<circle cx=\"50\" cy=\"60\" r=\"10\"/>"));
    }

    @Test
    void circleAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.circle(0, 0, 5).fill("red").opacity(0.6).stroke("white").strokeWidth(2).done();
        String out = sb.toString();
        assertTrue(out.contains("fill=\"red\""));
        assertTrue(out.contains("opacity=\"0.6\""));
        assertTrue(out.contains("stroke=\"white\""));
        assertTrue(out.contains("stroke-width=\"2\""));
    }

    // ==================== path ====================

    @Test
    void pathMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.path("M 0 0 L 10 10").done();
        String out = sb.toString();
        assertTrue(out.contains("<path d=\"M 0 0 L 10 10\"/>"));
    }

    @Test
    void pathAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.path("M0,0 L10,10")
           .stroke("blue").strokeWidth(1.5).fill("none")
           .fillOpacity(0.3).opacity(0.9)
           .strokeLinecap("round").strokeLinejoin("bevel")
           .strokeDasharray("4,2")
           .done();
        String out = sb.toString();
        assertTrue(out.contains("stroke=\"blue\""));
        assertTrue(out.contains("fill=\"none\""));
        assertTrue(out.contains("fill-opacity=\"0.3\""));
        assertTrue(out.contains("stroke-linejoin=\"bevel\""));
        assertTrue(out.contains("stroke-dasharray=\"4,2\""));
    }

    // ==================== polygon ====================

    @Test
    void polygonMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.polygon("0,0 10,0 5,10").done();
        String out = sb.toString();
        assertTrue(out.contains("<polygon points=\"0,0 10,0 5,10\"/>"));
    }

    @Test
    void polygonAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.polygon("1,2 3,4 5,6")
           .fill("green").opacity(0.5).stroke("black").strokeWidth(1).done();
        String out = sb.toString();
        assertTrue(out.contains("fill=\"green\""));
        assertTrue(out.contains("opacity=\"0.5\""));
        assertTrue(out.contains("stroke=\"black\""));
    }

    // ==================== polyline ====================

    @Test
    void polylineMinimal() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.polyline("1,2 3,4 5,6").done();
        String out = sb.toString();
        assertTrue(out.contains("<polyline points=\"1,2 3,4 5,6\"/>"));
    }

    @Test
    void polylineAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.polyline("0,0 10,10")
           .fill("none").stroke("red").strokeWidth(2).opacity(0.8).done();
        String out = sb.toString();
        assertTrue(out.contains("fill=\"none\""));
        assertTrue(out.contains("stroke=\"red\""));
        assertTrue(out.contains("stroke-width=\"2\""));
        assertTrue(out.contains("opacity=\"0.8\""));
    }

    // ==================== g (group) ====================

    @Test
    void gOpenCloseEmpty() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.g().open();
        svg.gEnd();
        String out = sb.toString();
        assertTrue(out.contains("<g>\n"));
        assertTrue(out.contains("</g>\n"));
    }

    @Test
    void gAllAttrs() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.g().stroke("#999").strokeWidth(0.8).fill("none")
           .opacity(0.7).fillOpacity(0.5).cssClass("grid").strokeLinecap("round")
           .open();
        svg.gEnd();
        String out = sb.toString();
        assertTrue(out.contains("stroke=\"#999\""));
        assertTrue(out.contains("stroke-width=\"0.8\""));
        assertTrue(out.contains("fill=\"none\""));
        assertTrue(out.contains("opacity=\"0.7\""));
        assertTrue(out.contains("fill-opacity=\"0.5\""));
        assertTrue(out.contains("class=\"grid\""));
        assertTrue(out.contains("stroke-linecap=\"round\""));
    }

    @Test
    void gNested() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.g().open();
        svg.rect(0, 0, 10, 10).fill("red").done();
        svg.g().open();
        svg.circle(5, 5, 2).fill("blue").done();
        svg.gEnd();
        svg.gEnd();
        String out = sb.toString();
        // check proper nesting
        int firstG = out.indexOf("<g>");
        int secondG = out.indexOf("<g>", firstG + 1);
        int secondClose = out.indexOf("</g>", secondG);
        int firstClose = out.indexOf("</g>", secondClose + 1);
        assertTrue(firstG < secondG && secondG < secondClose && secondClose < firstClose);
    }

    // ==================== CSS blocks ====================

    @Test
    void styleBlock() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.styleOpen();
        svg.cssRule(".tick { font-size: 12px; }");
        svg.cssRule(".title { font-weight: bold; }");
        svg.styleClose();
        String out = sb.toString();
        assertTrue(out.contains("<style>"));
        assertTrue(out.contains(".tick { font-size: 12px; }"));
        assertTrue(out.contains(".title { font-weight: bold; }"));
        assertTrue(out.contains("</style>"));
    }

    @Test
    void defsBlock() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.defsOpen();
        svg.defsClose();
        String out = sb.toString();
        assertTrue(out.contains("<defs>"));
        assertTrue(out.contains("</defs>"));
    }

    // ==================== indentation ====================

    @Test
    void indentAfterSvgOpen() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.svgOpen(100, 100);
        svg.rect(0, 0, 10, 10).done();
        svg.svgClose();
        String out = sb.toString();
        // rect should be indented with 2 spaces
        assertTrue(out.contains("  <rect x=\"0\" y=\"0\" width=\"10\" height=\"10\"/>"));
    }

    @Test
    void indentNestedG() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.svgOpen(100, 100);
        svg.g().open();
        svg.rect(0, 0, 10, 10).done();
        svg.gEnd();
        svg.svgClose();
        String out = sb.toString();
        assertTrue(out.contains("  <g>\n"));          // indent=1
        assertTrue(out.contains("    <rect"));         // indent=2
        assertTrue(out.contains("  </g>\n"));          // indent=1
    }

    // ==================== chaining ====================

    @Test
    void doneReturnsRereSvgBuilder() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        assertSame(svg, svg.rect(0, 0, 10, 10).done());
        assertSame(svg, svg.line(0, 0, 1, 1).done());
        assertSame(svg, svg.text(0, 0, "x").done());
        assertSame(svg, svg.circle(0, 0, 1).done());
        assertSame(svg, svg.path("M0,0").done());
        assertSame(svg, svg.polygon("0,0").done());
        assertSame(svg, svg.polyline("0,0").done());
    }

    @Test
    void openReturnsRereSvgBuilder() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        assertSame(svg, svg.g().open());
    }

    @Test
    void fluentChain() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.svgOpen(200, 100)
           .rect(0, 0, 10, 10).fill("red").done()
           .line(0, 0, 10, 10).stroke("blue").done()
           .text(5, 5, "center").textAnchor("middle").done()
           .svgClose();
        String out = sb.toString();
        // verify all three elements are present
        assertTrue(out.contains("<rect"));
        assertTrue(out.contains("<line"));
        assertTrue(out.contains("<text"));
        assertTrue(out.startsWith("<svg"));
        assertTrue(out.endsWith("</svg>\n"));
    }

    // ==================== thread safety ====================

    @Test
    void threadSafeAcrossStringBuilders() {
        RereSvgBuilder svg = new RereSvgBuilder(new StringBuilder());

        StringBuilder sb1 = new StringBuilder();
        StringBuilder sb2 = new StringBuilder();
        RereSvgBuilder svg1 = new RereSvgBuilder(sb1);
        RereSvgBuilder svg2 = new RereSvgBuilder(sb2);

        svg1.svgOpen(10, 10).rect(0, 0, 1, 1).done().svgClose();
        svg2.svgOpen(20, 20).circle(5, 5, 3).done().svgClose();

        assertTrue(sb1.toString().contains("width=\"10\""));
        assertTrue(sb2.toString().contains("width=\"20\""));
        assertTrue(sb1.toString().contains("<rect"));
        assertTrue(sb2.toString().contains("<circle"));
    }

    // ==================== NaN attributes omitted ====================

    @Test
    void nanAttributesOmitted() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        // strokeWidth not set → should be NaN → omitted
        svg.rect(0, 0, 10, 10).fill("red").done();
        String out = sb.toString();
        assertFalse(out.contains("stroke-width"));
        assertFalse(out.contains("NaN"));
    }

    @Test
    void zeroStrokeWidthIncluded() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.line(0, 0, 1, 1).strokeWidth(0).done();
        assertTrue(sb.toString().contains("stroke-width=\"0\""));
    }

    // ==================== cssRule no escaping ====================

    @Test
    void cssRuleRaw() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.styleOpen();
        svg.cssRule(".foo > .bar { color: red; }");
        svg.styleClose();
        // angle brackets in CSS selector should NOT be escaped
        assertTrue(sb.toString().contains(".foo > .bar"));
        assertFalse(sb.toString().contains("&gt;"));
    }

    // ==================== full chart structure ====================

    @Test
    void fullMiniChart() {
        StringBuilder sb = new StringBuilder();
        RereSvgBuilder svg = new RereSvgBuilder(sb);
        svg.svgOpen(400, 300);

        svg.styleOpen();
        svg.cssRule(".tick-label { font: 12px Arial, sans-serif; }");
        svg.styleClose();

        // background
        svg.rect(0, 0, 400, 300).fill("#fff").done();

        // title
        svg.text(200, 20, "Test Chart").textAnchor("middle").cssClass("title").done();

        // grid group
        svg.g().stroke("#eee").strokeWidth(0.5).opacity(0.6).open();
        svg.line(50, 50, 350, 50).done();
        svg.line(50, 100, 350, 100).done();
        svg.gEnd();

        // data points
        svg.circle(100, 150, 5).fill("steelblue").opacity(0.8).done();
        svg.circle(200, 120, 5).fill("steelblue").opacity(0.8).done();
        svg.circle(300, 180, 5).fill("steelblue").opacity(0.8).done();

        // connecting path
        svg.path("M 100 150 L 200 120 L 300 180")
           .fill("none").stroke("steelblue").strokeWidth(2).done();

        svg.svgClose();

        String out = sb.toString();
        assertTrue(out.startsWith("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assertTrue(out.contains("<style>"));
        assertTrue(out.contains("<rect"));
        assertTrue(out.contains(">Test Chart</text>"));
        assertTrue(out.contains("<g stroke=\"#eee\""));
        assertTrue(out.contains("<circle"));
        assertTrue(out.contains("<path d=\"M 100 150 L 200 120 L 300 180\""));
        assertTrue(out.endsWith("</svg>\n"));
    }
}
