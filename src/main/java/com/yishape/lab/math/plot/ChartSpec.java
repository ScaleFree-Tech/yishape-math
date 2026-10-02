package com.yishape.lab.math.plot;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.svg.SvgPlot;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Immutable chart specification: serializable, reproducible, data source for toJson(). */
public final class ChartSpec {

    public record SeriesSpec(String name, String type, double[] x, double[] y,
                             String color, Map<String, Object> extra) {}

    private final int width;
    private final int height;
    private final String title;
    private final String subtitle;
    private final String xlabel;
    private final String ylabel;
    private final String theme;
    private final PlotAxisScale xAxisScale;
    private final PlotAxisScale yAxisScale;
    private final List<SeriesSpec> series;

    private ChartSpec(int width, int height, String title, String subtitle,
                      String xlabel, String ylabel, String theme,
                      PlotAxisScale xs, PlotAxisScale ys, List<SeriesSpec> series) {
        this.width = width;
        this.height = height;
        this.title = title;
        this.subtitle = subtitle;
        this.xlabel = xlabel;
        this.ylabel = ylabel;
        this.theme = theme;
        this.xAxisScale = xs;
        this.yAxisScale = ys;
        this.series = Collections.unmodifiableList(new ArrayList<>(series));
    }

    public int width() { return width; }
    public int height() { return height; }
    public String title() { return title; }
    public String subtitle() { return subtitle; }
    public String xlabel() { return xlabel; }
    public String ylabel() { return ylabel; }
    public String theme() { return theme; }
    public PlotAxisScale xAxisScale() { return xAxisScale; }
    public PlotAxisScale yAxisScale() { return yAxisScale; }
    public List<SeriesSpec> series() { return series; }

    /** Extract a read-only spec snapshot from an SvgPlot. */
    public static ChartSpec from(SvgPlot plot) {
        var cfg = plot.getChartConfig();
        List<SeriesSpec> ss = new ArrayList<>();
        for (SeriesData s : plot.mutableSeriesListForFigureUi()) {
            double[] x = s.xData();
            double[] y = s.yData();
            String color = (s.style != null) ? s.style.getColor() : null;
            Map<String, Object> extra = new LinkedHashMap<>();
            if (s.extraData != null) {
                for (var e : s.extraData.entrySet()) {
                    Object v = e.getValue();
                    if (v instanceof IVector) {
                        extra.put(e.getKey(), SeriesData.toDoubleArray((IVector<?>) v));
                    } else if (v instanceof double[] || v instanceof int[] || v instanceof float[]
                            || v instanceof String || v instanceof Number
                            || v instanceof Boolean
                            || v instanceof Map || v instanceof Iterable
                            || (v != null && v.getClass().isArray())) {
                        extra.put(e.getKey(), v);
                    }
                    // 其他类型（如自定义对象）跳过，由 toJson 的 String.valueOf 兜底
                }
            }
            ss.add(new SeriesSpec(s.name, s.type, x, y, color,
                    Collections.unmodifiableMap(extra)));
        }
        return new ChartSpec(cfg.width, cfg.height, cfg.title, cfg.subtitle,
                cfg.xlabel, cfg.ylabel, plot.getTheme(),
                cfg.xAxisScale, cfg.yAxisScale, ss);
    }

    /**
     * 紧凑 JSON（无第三方依赖）。
     * 序列化核心字段 + {@link SeriesSpec#extra()} 全部可表达值（含嵌套 Map/List），
     * 嵌套深度上限 {@link #MAX_JSON_DEPTH}，防环/防膨胀。
     */
    public String toJson() {
        StringBuilder sb = new StringBuilder(256);
        sb.append('{');
        kv(sb, "width", width, true);
        kv(sb, "height", height, false);
        kv(sb, "title", title, false);
        kv(sb, "subtitle", subtitle, false);
        kv(sb, "xlabel", xlabel, false);
        kv(sb, "ylabel", ylabel, false);
        kv(sb, "theme", theme, false);
        kv(sb, "xAxisScale", xAxisScale == null ? null : xAxisScale.name(), false);
        kv(sb, "yAxisScale", yAxisScale == null ? null : yAxisScale.name(), false);
        sb.append(",\"series\":[");
        for (int i = 0; i < series.size(); i++) {
            if (i > 0) sb.append(',');
            SeriesSpec s = series.get(i);
            sb.append('{');
            kv(sb, "name", s.name(), true);
            kv(sb, "type", s.type(), false);
            kvArr(sb, "x", s.x());
            kvArr(sb, "y", s.y());
            kv(sb, "color", s.color(), false);
            extraJson(sb, s.extra(), 0);
            sb.append('}');
        }
        sb.append("]}");
        return sb.toString();
    }

    /** 嵌套 JSON 深度上限（extra 内 Map/List 递归层数）。 */
    static final int MAX_JSON_DEPTH = 4;

    private static void extraJson(StringBuilder sb, Map<String, Object> extra, int depth) {
        if (extra == null || extra.isEmpty()) {
            return;
        }
        boolean first = true;
        for (Map.Entry<String, Object> e : extra.entrySet()) {
            if (!first) {
                sb.append(',');
            }
            first = false;
            sb.append('"').append(escape(e.getKey())).append("\":");
            writeJsonValue(sb, e.getValue(), depth + 1);
        }
    }

    /** 递归写出 JSON 值：标量/数组/Map/List；超深输出 null。 */
    @SuppressWarnings("unchecked")
    private static void writeJsonValue(StringBuilder sb, Object v, int depth) {
        if (v == null) {
            sb.append("null");
            return;
        }
        if (depth > MAX_JSON_DEPTH) {
            sb.append("null"); // 防环/防无限膨胀
            return;
        }
        if (v instanceof Double d) {
            if (Double.isFinite(d)) sb.append(d);
            else sb.append("null");
            return;
        }
        if (v instanceof Number || v instanceof Boolean) {
            sb.append(v);
            return;
        }
        if (v instanceof String s) {
            sb.append('"').append(escape(s)).append('"');
            return;
        }
        if (v instanceof double[] da) {
            writeDoubleArrayBody(sb, da);
            return;
        }
        if (v instanceof int[] ia) {
            sb.append('[');
            for (int i = 0; i < ia.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(ia[i]);
            }
            sb.append(']');
            return;
        }
        if (v instanceof float[] fa) {
            sb.append('[');
            for (int i = 0; i < fa.length; i++) {
                if (i > 0) sb.append(',');
                sb.append(fa[i]);
            }
            sb.append(']');
            return;
        }
        if (v instanceof Map<?, ?> map) {
            sb.append('{');
            boolean first = true;
            for (Map.Entry<?, ?> e : map.entrySet()) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(escape(String.valueOf(e.getKey()))).append("\":");
                writeJsonValue(sb, e.getValue(), depth + 1);
            }
            sb.append('}');
            return;
        }
        if (v instanceof Iterable<?> it) {
            sb.append('[');
            boolean first = true;
            for (Object o : it) {
                if (!first) sb.append(',');
                first = false;
                writeJsonValue(sb, o, depth + 1);
            }
            sb.append(']');
            return;
        }
        if (v.getClass().isArray()) {
            int len = java.lang.reflect.Array.getLength(v);
            sb.append('[');
            for (int i = 0; i < len; i++) {
                if (i > 0) sb.append(',');
                writeJsonValue(sb, java.lang.reflect.Array.get(v, i), depth + 1);
            }
            sb.append(']');
            return;
        }
        sb.append('"').append(escape(String.valueOf(v))).append('"');
    }

    private static void kv(StringBuilder sb, String k, Object v, boolean first) {
        if (!first) sb.append(',');
        sb.append('"').append(k).append("\":");
        writeJsonValue(sb, v, 0);
    }

    /** 写 ,"key":[...]（含前导逗号与键名）。 */
    private static void kvArr(StringBuilder sb, String k, double[] a) {
        sb.append(",\"").append(k).append("\":");
        writeDoubleArrayBody(sb, a);
    }

    private static void writeDoubleArrayBody(StringBuilder sb, double[] a) {
        sb.append('[');
        if (a != null) {
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(',');
                if (Double.isFinite(a[i])) sb.append(a[i]);
                else sb.append("null");
            }
        }
        sb.append(']');
    }

    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n").replace("\r", "\\r");
    }
}