package com.yishape.lab.math.plot.svg;

import java.util.Locale;

/**
 * Internal zero-dependency SVG DSL. Wraps a caller-owned {@link StringBuilder}
 * and appends fluent element builders.
 *
 * <p><b>Not thread-safe.</b> {@code indentLevel} is instance state mutated by every
 * element builder; {@link StringBuilder} itself is also not thread-safe. Use one
 * builder per rendering thread — never share a single instance across threads.
 * (2026-10-02: javadoc previously claimed thread-safety, which was false.)</p>
 *
 * <h3>Usage</h3>
 * <pre>{@code
 * RereSvgBuilder svg = new RereSvgBuilder(sb);
 * svg.svgOpen(w, h);
 * svg.styleOpen().cssRule(".tick { font-size:12px; }").styleClose();
 * svg.rect(x, y, w, h).fill("#abc").done();
 * svg.line(x1, y1, x2, y2).stroke("#333").strokeWidth(1).done();
 * svg.text(x, y, "Hello").textAnchor("middle").done();
 * svg.g().stroke("#999").opacity(0.5).open();
 *   svg.circle(cx, cy, r).fill("red").done();
 *   svg.circle(cx + 10, cy, r).fill("blue").done();
 * svg.gEnd();
 * svg.svgClose();
 * }</pre>
 */
public final class RereSvgBuilder {

    private final StringBuilder sb;
    private int indentLevel;
    private static final String INDENT = "  ";

    public RereSvgBuilder(StringBuilder sb) {
        this.sb = sb;
        this.indentLevel = 0;
    }

    // ==================== SVG wrapper ====================

    public RereSvgBuilder svgOpen(int w, int h) {
        sb.append("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"").append(w)
          .append("\" height=\"").append(h).append("\">\n");
        indentLevel = 1;
        return this;
    }

    public RereSvgBuilder svgClose() {
        sb.append("</svg>\n");
        return this;
    }

    // ==================== CSS blocks ====================

    public RereSvgBuilder defsOpen() {
        indent();
        sb.append("<defs>\n");
        indentLevel++;
        return this;
    }

    public RereSvgBuilder defsClose() {
        indentLevel--;
        indent();
        sb.append("</defs>\n");
        return this;
    }

    public RereSvgBuilder styleOpen() {
        indent();
        sb.append("<style>\n");
        indentLevel++;
        return this;
    }

    public RereSvgBuilder styleClose() {
        indentLevel--;
        indent();
        sb.append("</style>\n");
        return this;
    }

    /** Append a raw CSS rule (no escaping — CSS is not XML). */
    public RereSvgBuilder cssRule(String rule) {
        indent();
        sb.append(rule).append('\n');
        return this;
    }

    // ==================== Element factories ====================

    public RectBuilder rect(double x, double y, double w, double h) {
        return new RectBuilder(x, y, w, h);
    }

    public LineBuilder line(double x1, double y1, double x2, double y2) {
        return new LineBuilder(x1, y1, x2, y2);
    }

    public TextBuilder text(double x, double y, String content) {
        return new TextBuilder(x, y, content);
    }

    public CircleBuilder circle(double cx, double cy, double r) {
        return new CircleBuilder(cx, cy, r);
    }

    public PathBuilder path(String d) {
        return new PathBuilder(d);
    }

    public PolygonBuilder polygon(String points) {
        return new PolygonBuilder(points);
    }

    public PolylineBuilder polyline(String points) {
        return new PolylineBuilder(points);
    }

    public GBuilder g() {
        return new GBuilder();
    }

    // ==================== Group close ====================

    public RereSvgBuilder gEnd() {
        indentLevel--;
        indent();
        sb.append("</g>\n");
        return this;
    }

    // ==================== Helpers ====================

    void indent() {
        for (int i = 0; i < indentLevel; i++) {
            sb.append(INDENT);
        }
    }

    /**
     * Format a numeric value: integers without decimal point, others to 2 decimal
     * places with trailing zeros stripped.
     */
    static String num(double v) {
        if (!Double.isFinite(v)) {
            return "0"; // NaN/Infinity → 0, matching (int) cast behavior
        }
        if (Math.abs(v - Math.round(v)) < 0.0005) {
            return String.valueOf(Math.round(v));
        }
        String s = String.format(Locale.US, "%.2f", v);
        // strip trailing zeros
        if (s.contains(".")) {
            s = s.replaceAll("0+$", "").replaceAll("\\.$", "");
        }
        return s;
    }

    /**
     * XML-escape a string. Handles {@code & < > " '}. Returns "" for null input.
     */
    public static String esc(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace("\"", "&quot;").replace("'", "&apos;");
    }

    // ==================== Element builders ====================

    /**
     * Builder for {@code <rect x=".." y=".." width=".." height=".." ... />}.
     */
    public final class RectBuilder {
        private final double x, y, w, h;
        private String fill, stroke, strokeDasharray;
        private double strokeWidth = Double.NaN;
        private double rx = Double.NaN, fillOpacity = Double.NaN, opacity = Double.NaN;

        RectBuilder(double x, double y, double w, double h) {
            this.x = x;
            this.y = y;
            this.w = w;
            this.h = h;
        }

        public RectBuilder fill(String val)     { this.fill = val; return this; }
        public RectBuilder stroke(String val)   { this.stroke = val; return this; }
        public RectBuilder strokeWidth(double v){ this.strokeWidth = v; return this; }
        public RectBuilder rx(double v)         { this.rx = v; return this; }
        public RectBuilder fillOpacity(double v){ this.fillOpacity = v; return this; }
        public RectBuilder opacity(double v)    { this.opacity = v; return this; }
        public RectBuilder strokeDasharray(String v) { this.strokeDasharray = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<rect x=\"").append(num(x))
              .append("\" y=\"").append(num(y))
              .append("\" width=\"").append(num(w))
              .append("\" height=\"").append(num(h));
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            if (!Double.isNaN(rx)) sb.append("\" rx=\"").append(num(rx));
            if (!Double.isNaN(fillOpacity)) sb.append("\" fill-opacity=\"").append(num(fillOpacity));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            if (strokeDasharray != null) sb.append("\" stroke-dasharray=\"").append(esc(strokeDasharray));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <line x1=".." y1=".." x2=".." y2=".." ... />}.
     */
    public final class LineBuilder {
        private final double x1, y1, x2, y2;
        private String stroke, strokeDasharray, strokeLinecap;
        private double strokeWidth = Double.NaN, opacity = Double.NaN;

        LineBuilder(double x1, double y1, double x2, double y2) {
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
        }

        public LineBuilder stroke(String val)         { this.stroke = val; return this; }
        public LineBuilder strokeWidth(double v)       { this.strokeWidth = v; return this; }
        public LineBuilder opacity(double v)           { this.opacity = v; return this; }
        public LineBuilder strokeDasharray(String v)   { this.strokeDasharray = v; return this; }
        public LineBuilder strokeLinecap(String v)     { this.strokeLinecap = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<line x1=\"").append(num(x1))
              .append("\" y1=\"").append(num(y1))
              .append("\" x2=\"").append(num(x2))
              .append("\" y2=\"").append(num(y2));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            if (strokeDasharray != null) sb.append("\" stroke-dasharray=\"").append(esc(strokeDasharray));
            if (strokeLinecap != null) sb.append("\" stroke-linecap=\"").append(esc(strokeLinecap));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <text x=".." y=".." ...>content</text>}.
     * The text content is auto XML-escaped.
     */
    public final class TextBuilder {
        private final double x, y;
        private final String content;
        private String textAnchor, cssClass, fill, transform, dy, dominantBaseline;
        private String fontWeight, stroke, paintOrder;
        private double fontSize = Double.NaN, strokeWidth = Double.NaN;

        TextBuilder(double x, double y, String content) {
            this.x = x;
            this.y = y;
            this.content = content;
        }

        public TextBuilder textAnchor(String v)        { this.textAnchor = v; return this; }
        public TextBuilder cssClass(String v)          { this.cssClass = v; return this; }
        public TextBuilder fontSize(double v)           { this.fontSize = v; return this; }
        public TextBuilder fill(String v)               { this.fill = v; return this; }
        public TextBuilder transform(String v)          { this.transform = v; return this; }
        public TextBuilder dy(String v)                 { this.dy = v; return this; }
        public TextBuilder dominantBaseline(String v)   { this.dominantBaseline = v; return this; }
        public TextBuilder fontWeight(String v)         { this.fontWeight = v; return this; }
        public TextBuilder stroke(String v)             { this.stroke = v; return this; }
        public TextBuilder strokeWidth(double v)         { this.strokeWidth = v; return this; }
        public TextBuilder paintOrder(String v)         { this.paintOrder = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<text x=\"").append(num(x))
              .append("\" y=\"").append(num(y));
            if (textAnchor != null) sb.append("\" text-anchor=\"").append(esc(textAnchor));
            if (cssClass != null) sb.append("\" class=\"").append(esc(cssClass));
            if (!Double.isNaN(fontSize)) sb.append("\" font-size=\"").append(num(fontSize));
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (transform != null) sb.append("\" transform=\"").append(esc(transform));
            if (dy != null) sb.append("\" dy=\"").append(esc(dy));
            if (dominantBaseline != null) sb.append("\" dominant-baseline=\"").append(esc(dominantBaseline));
            if (fontWeight != null) sb.append("\" font-weight=\"").append(esc(fontWeight));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            if (paintOrder != null) sb.append("\" paint-order=\"").append(esc(paintOrder));
            sb.append("\">").append(esc(content)).append("</text>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <circle cx=".." cy=".." r=".." ... />}.
     */
    public final class CircleBuilder {
        private final double cx, cy, r;
        private String fill, stroke;
        private double opacity = Double.NaN, strokeWidth = Double.NaN;

        CircleBuilder(double cx, double cy, double r) {
            this.cx = cx;
            this.cy = cy;
            this.r = r;
        }

        public CircleBuilder fill(String val)       { this.fill = val; return this; }
        public CircleBuilder opacity(double v)       { this.opacity = v; return this; }
        public CircleBuilder stroke(String val)      { this.stroke = val; return this; }
        public CircleBuilder strokeWidth(double v)   { this.strokeWidth = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<circle cx=\"").append(num(cx))
              .append("\" cy=\"").append(num(cy))
              .append("\" r=\"").append(num(r));
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <path d=".." ... />}. The {@code d} attribute is NOT
     * escaped (path data contains no XML-significant characters).
     */
    public final class PathBuilder {
        private final String d;
        private String stroke, fill, strokeLinecap, strokeLinejoin, strokeDasharray;
        private double strokeWidth = Double.NaN, fillOpacity = Double.NaN, opacity = Double.NaN;

        PathBuilder(String d) {
            this.d = d;
        }

        public PathBuilder stroke(String val)        { this.stroke = val; return this; }
        public PathBuilder strokeWidth(double v)      { this.strokeWidth = v; return this; }
        public PathBuilder fill(String val)           { this.fill = val; return this; }
        public PathBuilder fillOpacity(double v)      { this.fillOpacity = v; return this; }
        public PathBuilder opacity(double v)          { this.opacity = v; return this; }
        public PathBuilder strokeLinecap(String v)    { this.strokeLinecap = v; return this; }
        public PathBuilder strokeLinejoin(String v)   { this.strokeLinejoin = v; return this; }
        public PathBuilder strokeDasharray(String v) { this.strokeDasharray = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<path d=\"").append(d);
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (!Double.isNaN(fillOpacity)) sb.append("\" fill-opacity=\"").append(num(fillOpacity));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            if (strokeLinecap != null) sb.append("\" stroke-linecap=\"").append(esc(strokeLinecap));
            if (strokeLinejoin != null) sb.append("\" stroke-linejoin=\"").append(esc(strokeLinejoin));
            if (strokeDasharray != null) sb.append("\" stroke-dasharray=\"").append(esc(strokeDasharray));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <polygon points=".." ... />}.
     */
    public final class PolygonBuilder {
        private final String points;
        private String fill, stroke;
        private double opacity = Double.NaN, strokeWidth = Double.NaN;

        PolygonBuilder(String points) {
            this.points = points;
        }

        public PolygonBuilder fill(String val)        { this.fill = val; return this; }
        public PolygonBuilder opacity(double v)        { this.opacity = v; return this; }
        public PolygonBuilder stroke(String val)       { this.stroke = val; return this; }
        public PolygonBuilder strokeWidth(double v)    { this.strokeWidth = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<polygon points=\"").append(points);
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <polyline points=".." ... />}.
     */
    public final class PolylineBuilder {
        private final String points;
        private String fill, stroke;
        private double strokeWidth = Double.NaN, opacity = Double.NaN;

        PolylineBuilder(String points) {
            this.points = points;
        }

        public PolylineBuilder fill(String val)       { this.fill = val; return this; }
        public PolylineBuilder stroke(String val)     { this.stroke = val; return this; }
        public PolylineBuilder strokeWidth(double v)   { this.strokeWidth = v; return this; }
        public PolylineBuilder opacity(double v)       { this.opacity = v; return this; }

        public RereSvgBuilder done() {
            indent();
            sb.append("<polyline points=\"").append(points);
            if (fill != null) sb.append("\" fill=\"").append(esc(fill));
            if (stroke != null) sb.append("\" stroke=\"").append(esc(stroke));
            if (!Double.isNaN(strokeWidth)) sb.append("\" stroke-width=\"").append(num(strokeWidth));
            if (!Double.isNaN(opacity)) sb.append("\" opacity=\"").append(num(opacity));
            sb.append("\"/>\n");
            return RereSvgBuilder.this;
        }
    }

    /**
     * Builder for {@code <g ...>} group elements. Call {@link #open()} to write
     * the opening tag (incrementing indent), then use {@link RereSvgBuilder#gEnd()}
     * to close.
     */
    public final class GBuilder {
        private String stroke, fill, cssClass, strokeLinecap;
        private double strokeWidth = Double.NaN, opacity = Double.NaN, fillOpacity = Double.NaN;

        public GBuilder stroke(String val)           { this.stroke = val; return this; }
        public GBuilder strokeWidth(double v)         { this.strokeWidth = v; return this; }
        public GBuilder fill(String val)              { this.fill = val; return this; }
        public GBuilder opacity(double v)             { this.opacity = v; return this; }
        public GBuilder fillOpacity(double v)         { this.fillOpacity = v; return this; }
        public GBuilder cssClass(String v)            { this.cssClass = v; return this; }
        public GBuilder strokeLinecap(String v)       { this.strokeLinecap = v; return this; }

        /** Write {@code <g ...>} and increment indent. */
        public RereSvgBuilder open() {
            indent();
            sb.append("<g");
            if (stroke != null) sb.append(" stroke=\"").append(esc(stroke)).append('"');
            if (!Double.isNaN(strokeWidth)) sb.append(" stroke-width=\"").append(num(strokeWidth)).append('"');
            if (fill != null) sb.append(" fill=\"").append(esc(fill)).append('"');
            if (!Double.isNaN(fillOpacity)) sb.append(" fill-opacity=\"").append(num(fillOpacity)).append('"');
            if (!Double.isNaN(opacity)) sb.append(" opacity=\"").append(num(opacity)).append('"');
            if (cssClass != null) sb.append(" class=\"").append(esc(cssClass)).append('"');
            if (strokeLinecap != null) sb.append(" stroke-linecap=\"").append(esc(strokeLinecap)).append('"');
            sb.append(">\n");
            indentLevel++;
            return RereSvgBuilder.this;
        }
    }
}
