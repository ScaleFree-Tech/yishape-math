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
                    if (v instanceof double[] || v instanceof int[] || v instanceof float[]
                            || v instanceof String || v instanceof Number
                            || v instanceof Boolean) {
                        extra.put(e.getKey(), v);
                    } else if (v instanceof IVector) {
                        // bubble sizes 等以 IVector 存 extra——物化为 double[] 进 spec
                        extra.put(e.getKey(), SeriesData.toDoubleArray((IVector<?>) v));
                    }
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
     * 序列化核心字段 + {@link SeriesSpec#extra()} 中的标量/数组（bubble sizes、yerr 等），
     * 保证规格可复现。嵌套 Map/List 不进入 JSON（避免无限深度）。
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
            extraJson(sb, s.extra());
            sb.append('}');
        }
        sb.append("]}");
        return sb.toString();
    }

    private static void extraJson(StringBuilder sb, Map<String, Object> extra) {
        if (extra == null || extra.isEmpty()) {
            return;
        }
        boolean first = true;
        for (Map.Entry<String, Object> e : extra.entrySet()) {
            Object v = e.getValue();
            if (!(v instanceof Number || v instanceof Boolean || v instanceof String
                    || v instanceof double[] || v instanceof int[] || v instanceof float[])) {
                continue;
            }
            if (!first) {
                sb.append(',');
            }
            first = false;
            sb.append('"').append(escape(e.getKey())).append("\":");
            if (v instanceof double[] da) {
                writeDoubleArrayBody(sb, da);
            } else if (v instanceof int[] ia) {
                sb.append('[');
                for (int i = 0; i < ia.length; i++) {
                    if (i > 0) sb.append(',');
                    sb.append(ia[i]);
                }
                sb.append(']');
            } else if (v instanceof float[] fa) {
                sb.append('[');
                for (int i = 0; i < fa.length; i++) {
                    if (i > 0) sb.append(',');
                    sb.append(fa[i]);
                }
                sb.append(']');
            } else if (v instanceof Number || v instanceof Boolean) {
                sb.append(v);
            } else {
                sb.append('"').append(escape(String.valueOf(v))).append('"');
            }
        }
    }

    private static void kv(StringBuilder sb, String k, Object v, boolean first) {
        if (!first) sb.append(',');
        sb.append('"').append(k).append("\":");
        if (v == null) sb.append("null");
        else if (v instanceof Number || v instanceof Boolean) sb.append(v);
        else sb.append('"').append(escape(String.valueOf(v))).append('"');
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