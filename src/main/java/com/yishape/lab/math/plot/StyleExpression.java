package com.yishape.lab.math.plot;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 样式表达式解析器，支持类似matplotlib的样式字符串
 * 例如: "r-", "b--o", "g:^", "#FF0000-s"等
 *
 * 支持的格式：
 * - 颜色: r,g,b,k,w,y,c,m 或 #RRGGBB 或颜色名称
 * - 线条样式: -, --, :, -.
 * - 标记: o,s,^,v,&lt;,&gt;,d,*,+,x,|,_
 *
 * <p>2026-10-02 修复：无标记 token 时不再强制 circle（matplotlib 语义 "r-" = 纯线）；
 * 复合样式改引号感知 tokenizer（不再吃掉 label='Mean Error' 中的空格）；
 * 非法数值 log.warn 而非静默忽略；映射表改 LinkedHashMap 保证 toStyleString 确定序。</p>
 *
 * @author lteb2
 */
public class StyleExpression implements Serializable {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(StyleExpression.class);

    // ========== 样式映射表（LinkedHashMap：迭代序确定，供 toStyleString 反查） ==========

    private static final Map<String, String> LINE_STYLE_MAP = new LinkedHashMap<>();
    static {
        LINE_STYLE_MAP.put("-", "solid");
        LINE_STYLE_MAP.put("--", "dashed");
        LINE_STYLE_MAP.put(":", "dotted");
        LINE_STYLE_MAP.put("-.", "dashdot");
        LINE_STYLE_MAP.put("", "solid");
    }

    private static final Map<String, String> MARKER_MAP = new LinkedHashMap<>();
    static {
        MARKER_MAP.put("o", "circle");
        MARKER_MAP.put("s", "rect");
        MARKER_MAP.put("^", "triangle");
        MARKER_MAP.put("v", "triangle");
        MARKER_MAP.put("<", "triangle");
        MARKER_MAP.put(">", "triangle");
        MARKER_MAP.put("d", "diamond");
        MARKER_MAP.put("*", "star");
        MARKER_MAP.put("+", "plus");
        MARKER_MAP.put("x", "cross");
        MARKER_MAP.put("|", "line");
        MARKER_MAP.put("_", "line");
        MARKER_MAP.put(".", "circle");
    }

    /** 颜色简写反查的确定序（避免 HashMap 迭代序不确定导致 toStyleString 抖动） */
    private static final List<String> COLOR_SHORTHANDS = List.of(
            "r", "g", "b", "k", "w", "y", "c", "m");

    private static final Pattern STYLE_PATTERN = Pattern.compile(
        "^([rgbkwycm]|#[0-9A-Fa-f]{6}|#[0-9A-Fa-f]{3}|[A-Za-z]+)?(-{1,2}|:|\\-\\.)?([os^v<>d*+x|_\\.]?)$"
    );

    private static final Pattern EXTENDED_PATTERN = Pattern.compile(
        "^([rgbkwycm]|C\\d+|#[0-9A-Fa-f]{6}|#[0-9A-Fa-f]{3}|[A-Za-z]+)?(-{1,2}|:|\\-\\.)?([os^v<>d*+x|_\\.]?)$"
    );

    /**
     * 解析样式字符串并返回PlotStyle对象
     * @param styleString 样式字符串，如 "r-", "b--o", "g:^"
     * @return 解析后的PlotStyle对象
     */
    public static PlotStyle parse(String styleString) {
        if (styleString == null || styleString.trim().isEmpty()) {
            return PlotStyle.defaultStyle();
        }

        String trimmed = styleString.trim();

        Matcher matcher = EXTENDED_PATTERN.matcher(trimmed);
        if (!matcher.matches()) {
            matcher = STYLE_PATTERN.matcher(trimmed);
            if (!matcher.matches()) {
                if (log.isWarnEnabled()) {
                    log.warn("Unrecognized style string '{}', falling back to default style", styleString);
                }
                return PlotStyle.defaultStyle();
            }
        }

        PlotStyle style = new PlotStyle();

        String colorPart = matcher.group(1);
        if (colorPart != null && !colorPart.isEmpty()) {
            String color = ColorPalette.parseColor(colorPart);
            style.setColor(color);
            style.setFaceColor(color);
            style.setMarkerColor(color);
        }

        String linePart = matcher.group(2);
        if (linePart != null && !linePart.isEmpty()) {
            style.setLineStyle(LINE_STYLE_MAP.getOrDefault(linePart, "solid"));
        }

        // 仅当显式给出标记 token 时才设置 marker（曾强制 circle，违背 matplotlib "r-"=纯线语义）
        String markerPart = matcher.group(3);
        if (markerPart != null && !markerPart.isEmpty()) {
            style.setMarker(MARKER_MAP.getOrDefault(markerPart, "circle"));
            if (markerPart.equals(".")) {
                style.setMarkerSize(2.0f);
            } else if (markerPart.equals("*")) {
                style.setMarkerSize(8.0f);
            }
        }

        return style;
    }

    /** 引号感知地按分隔符切分（引号内的分隔符/空白保留）。 */
    static List<String> splitOutsideQuotes(String s, char sep) {
        List<String> parts = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inS = false;
        boolean inD = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) {
                inS = !inS;
                cur.append(c);
            } else if (c == '"' && !inS) {
                inD = !inD;
                cur.append(c);
            } else if (c == sep && !inS && !inD) {
                parts.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        if (cur.length() > 0 || !parts.isEmpty()) {
            parts.add(cur.toString());
        }
        return parts;
    }

    static String unquote(String v) {
        if (v == null) {
            return "";
        }
        String t = v.trim();
        if (t.length() >= 2) {
            char a = t.charAt(0);
            char b = t.charAt(t.length() - 1);
            if ((a == '\'' && b == '\'') || (a == '"' && b == '"')) {
                return t.substring(1, t.length() - 1);
            }
        }
        return t;
    }

    private static Float parseFloatLenient(String value, String key) {
        try {
            return Float.parseFloat(value.trim());
        } catch (NumberFormatException e) {
            log.warn("Invalid numeric value '{}' for style key '{}', ignored", value, key);
            return null;
        }
    }

    /**
     * 解析复合样式字符串（引号感知；支持 "color='Mean Error'" 带空格值）
     * 例如: "color='red', linestyle='--', marker='o'"
     */
    public static PlotStyle parseComplex(String styleString) {
        if (styleString == null || styleString.trim().isEmpty()) {
            return PlotStyle.defaultStyle();
        }
        PlotStyle style = new PlotStyle();
        for (String rawPart : splitOutsideQuotes(styleString, ',')) {
            String part = rawPart.trim();
            if (part.isEmpty()) {
                continue;
            }
            int eq = part.indexOf('=');
            if (eq > 0) {
                String key = part.substring(0, eq).trim().toLowerCase();
                String value = unquote(part.substring(eq + 1));
                applyStyleProperty(style, key, value);
            } else {
                mergeStyles(style, parse(part));
            }
        }
        return style;
    }

    /** 解析高级样式字符串（引号感知）。 */
    public static PlotStyle parseAdvanced(String styleString) {
        if (styleString == null || styleString.trim().isEmpty()) {
            return PlotStyle.defaultStyle();
        }
        PlotStyle style = new PlotStyle();
        for (String rawPart : splitOutsideQuotes(styleString, ',')) {
            String part = rawPart.trim();
            if (part.isEmpty()) {
                continue;
            }
            int eq = part.indexOf('=');
            if (eq > 0) {
                String key = part.substring(0, eq).trim().toLowerCase();
                String value = unquote(part.substring(eq + 1));
                applyAdvancedStyleProperty(style, key, value);
            } else {
                mergeStyles(style, parse(part));
            }
        }
        return style;
    }

    /** 解析主题样式字符串（引号感知）。 */
    public static PlotStyle parseTheme(String styleString) {
        if (styleString == null || styleString.trim().isEmpty()) {
            return PlotStyle.defaultStyle();
        }
        PlotStyle style = new PlotStyle();
        for (String rawPart : splitOutsideQuotes(styleString, ',')) {
            String part = rawPart.trim();
            int eq = part.indexOf('=');
            if (eq > 0) {
                String key = part.substring(0, eq).trim().toLowerCase();
                String value = unquote(part.substring(eq + 1));
                applyThemeProperty(style, key, value);
            }
        }
        return style;
    }

    private static void applyStyleProperty(PlotStyle style, String key, String value) {
        switch (key) {
            case "color", "c" -> style.setColor(ColorPalette.parseColor(value));
            case "facecolor", "fc" -> style.setFaceColor(ColorPalette.parseColor(value));
            case "edgecolor", "ec" -> style.setEdgeColor(ColorPalette.parseColor(value));
            case "alpha" -> {
                Float f = parseFloatLenient(value, key);
                if (f != null) style.setAlpha(f);
            }
            case "linestyle", "ls" -> style.setLineStyle(LINE_STYLE_MAP.getOrDefault(value, value));
            case "linewidth", "lw" -> {
                Float f = parseFloatLenient(value, key);
                if (f != null) style.setLineWidth(f);
            }
            case "marker" -> style.setMarker(MARKER_MAP.getOrDefault(value, value));
            case "markersize", "ms" -> {
                Float f = parseFloatLenient(value, key);
                if (f != null) style.setMarkerSize(f);
            }
            case "markercolor", "mc" -> style.setMarkerColor(ColorPalette.parseColor(value));
            case "label" -> style.setLabel(value);
            case "fontsize" -> {
                Float f = parseFloatLenient(value, key);
                if (f != null) style.setFontSize(f);
            }
            case "animation" -> style.setEnableAnimation(Boolean.parseBoolean(value));
            default -> style.setProperty(key, value);
        }
    }

    private static void applyAdvancedStyleProperty(PlotStyle style, String key, String value) {
        switch (key) {
            case "color", "c" -> style.setColor(ColorPalette.parseColor(value));
            case "facecolor", "fc" -> style.setFaceColor(ColorPalette.parseColor(value));
            case "edgecolor", "ec" -> style.setEdgeColor(ColorPalette.parseColor(value));
            case "alpha" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setAlpha(f); }
            case "linestyle", "ls" -> style.setLineStyle(LINE_STYLE_MAP.getOrDefault(value, value));
            case "linewidth", "lw" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setLineWidth(f); }
            case "marker" -> style.setMarker(MARKER_MAP.getOrDefault(value, value));
            case "markersize", "ms" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setMarkerSize(f); }
            case "markercolor", "mc" -> style.setMarkerColor(ColorPalette.parseColor(value));
            case "label" -> style.setLabel(value);
            case "fontsize" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setFontSize(f); }
            case "animation" -> style.setEnableAnimation(Boolean.parseBoolean(value));
            case "shadow" -> {
                if (Boolean.parseBoolean(value)) {
                    style.setProperty("shadowBlur", 10);
                    style.setProperty("shadowColor", "rgba(0, 0, 0, 0.3)");
                }
            }
            case "shadowblur" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setProperty("shadowBlur", f); }
            case "shadowcolor" -> style.setProperty("shadowColor", value);
            case "shadowoffsetx" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setProperty("shadowOffsetX", f); }
            case "shadowoffsety" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setProperty("shadowOffsetY", f); }
            case "emphasis" -> {
                if ("highlight".equalsIgnoreCase(value)) {
                    style.setProperty("emphasis", "highlight");
                }
            }
            case "gradient" -> {
                if (Boolean.parseBoolean(value)) {
                    style.setProperty("gradient", true);
                }
            }
            case "gradientstart" -> style.setProperty("gradientStart", value);
            case "gradientend" -> style.setProperty("gradientEnd", value);
            default -> style.setProperty(key, value);
        }
    }

    private static void applyThemeProperty(PlotStyle style, String key, String value) {
        switch (key) {
            case "theme" -> style.setProperty("theme", value);
            case "palette" -> style.setProperty("palette", value);
            case "animation" -> {
                if ("bounce".equalsIgnoreCase(value)) {
                    style.setProperty("animationEasing", "bounceOut");
                } else if ("elastic".equalsIgnoreCase(value)) {
                    style.setProperty("animationEasing", "elasticOut");
                } else if ("back".equalsIgnoreCase(value)) {
                    style.setProperty("animationEasing", "backOut");
                } else {
                    style.setProperty("animationEasing", value);
                }
            }
            case "background" -> style.setProperty("backgroundColor", value);
            case "textcolor" -> style.setProperty("textColor", value);
            case "fontfamily" -> style.setProperty("fontFamily", value);
            case "fontsize" -> { Float f = parseFloatLenient(value, key); if (f != null) style.setProperty("fontSize", f); }
            default -> style.setProperty(key, value);
        }
    }

    private static void mergeStyles(PlotStyle target, PlotStyle source) {
        if (source.getColor() != null && !source.getColor().equals(target.getColor())) {
            target.setColor(source.getColor());
        }
        if (source.getLineStyle() != null && !source.getLineStyle().equals(target.getLineStyle())) {
            target.setLineStyle(source.getLineStyle());
        }
        if (source.getMarker() != null && !source.getMarker().equals(target.getMarker())) {
            target.setMarker(source.getMarker());
        }
        if (source.getMarkerSize() != target.getMarkerSize()) {
            target.setMarkerSize(source.getMarkerSize());
        }
    }

    public static boolean isValidStyleString(String styleString) {
        if (styleString == null || styleString.trim().isEmpty()) {
            return true;
        }
        String trimmed = styleString.trim();
        return EXTENDED_PATTERN.matcher(trimmed).matches() ||
               STYLE_PATTERN.matcher(trimmed).matches();
    }

    /** 获取样式字符串的描述（i18n）。 */
    public static String getStyleDescription(String styleString) {
        PlotStyle style = parse(styleString);
        return com.yishape.lab.util.Messages.get("plot.style.description",
                style.getColor(), style.getLineStyle(),
                style.getMarker() != null ? style.getMarker() : "-");
    }

    /**
     * 将PlotStyle对象转换为样式字符串（确定序：颜色简写按固定列表反查）。
     */
    public static String toStyleString(PlotStyle style) {
        StringBuilder sb = new StringBuilder();

        String color = style.getColor();
        if (color != null) {
            for (String shortName : COLOR_SHORTHANDS) {
                if (ColorPalette.parseColor(shortName).equalsIgnoreCase(color)) {
                    sb.append(shortName);
                    break;
                }
            }
            if (sb.length() == 0) {
                // C0-C9 matplotlib 简写
                String[] mpl = ColorPalette.MATPLOTLIB_COLORS;
                for (int i = 0; i < mpl.length; i++) {
                    if (mpl[i].equalsIgnoreCase(color)) {
                        sb.append('C').append(i);
                        break;
                    }
                }
            }
            if (sb.length() == 0) {
                sb.append(color);
            }
        }

        String lineStyle = style.getLineStyle();
        if (lineStyle != null) {
            for (Map.Entry<String, String> entry : LINE_STYLE_MAP.entrySet()) {
                if (entry.getValue().equals(lineStyle) && !entry.getKey().isEmpty()) {
                    sb.append(entry.getKey());
                    break;
                }
            }
        }

        String marker = style.getMarker();
        if (marker != null) {
            for (Map.Entry<String, String> entry : MARKER_MAP.entrySet()) {
                if (entry.getValue().equals(marker)) {
                    sb.append(entry.getKey());
                    break;
                }
            }
        }

        return sb.toString();
    }

    // ========== 预定义样式常量 ==========

    public static final String RED_SOLID = "r-";
    public static final String BLUE_DASHED = "b--";
    public static final String GREEN_DOTTED = "g:";
    public static final String BLACK_DOTS = "k.";
    public static final String RED_CIRCLES = "ro";
    public static final String BLUE_SQUARES = "bs";
    public static final String GREEN_TRIANGLES = "g^";

    public static Map<String, PlotStyle> createPresetStyles() {
        Map<String, PlotStyle> presets = new LinkedHashMap<>();
        presets.put("red_line", parse(RED_SOLID));
        presets.put("blue_dashed", parse(BLUE_DASHED));
        presets.put("green_dotted", parse(GREEN_DOTTED));
        presets.put("black_dots", parse(BLACK_DOTS));
        presets.put("red_circles", parse(RED_CIRCLES));
        presets.put("blue_squares", parse(BLUE_SQUARES));
        presets.put("green_triangles", parse(GREEN_TRIANGLES));
        return presets;
    }
}