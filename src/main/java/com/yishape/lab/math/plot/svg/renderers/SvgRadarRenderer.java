package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.RereSvgBuilder;

/**
 * 雷达图SVG渲染器（网格 + 轴标签 + 多序列数据）。
 * <p>2026-10-02：override renderMulti——多序列共享全局 maxVal 与单次网格
 * （曾每序列各自归一化+重画网格，多边形互不可比且叠画）。</p>
 */
public class SvgRadarRenderer extends AbstractSvgChartRenderer {

    @Override
    public String renderMulti(java.util.List<SeriesData> seriesList, ChartConfig config, String theme) {
        if (seriesList.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        this.svg = new RereSvgBuilder(sb);
        buildHeader(sb, config);
        themeManager = new ThemeManager(theme);
        applyTheme(themeManager);
        renderBackground(config);
        renderTitle(config);

        SeriesData first = null;
        for (SeriesData s : seriesList) {
            if (s.y != null && s.y.length() >= 3) {
                first = s;
                break;
            }
        }
        if (first == null) {
            svg.text(config.width / 2.0, config.height / 2.0, "Radar requires at least 3 axes")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
        } else {
            int n = first.y.length();
            double cx = config.width / 2.0;
            double cy = config.height / 2.0 + 20;
            double maxR = Math.min(config.width, config.height) / 2.0 - 120;
            double angleStep = 2 * Math.PI / n;

            // 全局 maxVal：多序列可比（曾各自归一化）
            double maxVal = 0;
            for (SeriesData s : seriesList) {
                if (s.y == null) continue;
                double[] yd = s.yData();
                for (double v : yd) maxVal = Math.max(maxVal, v);
            }
            if (maxVal <= 0) maxVal = 1;

            // 同心多边形网格（一次）
            for (int level = 1; level <= 5; level++) {
                double r = maxR * level / 5.0;
                StringBuilder pts = new StringBuilder();
                for (int i = 0; i <= n; i++) {
                    int idx = i % n;
                    double angle = idx * angleStep - Math.PI / 2;
                    double px = cx + Math.cos(angle) * r;
                    double py = cy + Math.sin(angle) * r;
                    if (i > 0) pts.append(" ");
                    pts.append(String.format(java.util.Locale.US, "%.1f,%.1f", px, py));
                }
                svg.polygon(pts.toString()).fill("none").stroke(gridColor).strokeWidth(0.8).done();
                svg.text(cx - 8, cy - r + 4, formatTickLabel(maxVal * level / 5.0))
                   .textAnchor("end").cssClass("tick-label").done();
            }

            for (int i = 0; i < n; i++) {
                double angle = i * angleStep - Math.PI / 2;
                svg.line(cx, cy,
                        cx + Math.cos(angle) * maxR, cy + Math.sin(angle) * maxR)
                   .stroke(gridColor).strokeWidth(0.8).done();
            }

            int si = 0;
            for (SeriesData s : seriesList) {
                if (s.y == null || s.y.length() < 3) continue;
                String color = resolveSeriesColor(s, si);
                renderRadarSeries(s, cx, cy, maxR, angleStep, Math.min(n, s.y.length()), maxVal, color);
                si++;
            }

            java.util.List<String> labels = first.labels;
            for (int i = 0; i < n; i++) {
                double angle = i * angleStep - Math.PI / 2;
                double labelR = maxR + 20;
                double lx = cx + Math.cos(angle) * labelR;
                double ly = cy + Math.sin(angle) * labelR;
                String label = (labels != null && i < labels.size()) ? labels.get(i) : ("D" + (i + 1));
                String anchor = "middle";
                if (Math.abs(lx - cx) > 10) {
                    anchor = lx > cx ? "start" : "end";
                }
                svg.text(lx, ly, label).textAnchor(anchor).cssClass("axis-label").done();
            }
        }

        renderLegend(seriesList, config, themeManager);
        buildFooter(sb);
        return sb.toString();
    }

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        // 渲染主路径是 override 的 renderMulti；本方法仅兜底单序列
        String out = renderMulti(java.util.List.of(series), config,
                themeManager != null ? themeManager.getCurrentTheme() : "default");
        int start = out.indexOf('>', out.indexOf("<svg"));
        int end = out.lastIndexOf("</svg>");
        if (start > 0 && end > start) {
            sb.append(out, start + 1, end);
        }
    }

    private void renderRadarSeries(SeriesData s,
                                   double cx, double cy, double maxR,
                                   double angleStep, int n, double maxVal, String color) {
        double[] yd = s.yData();
        if (yd == null) return;
        int len = Math.min(yd.length, n);

        StringBuilder pts = new StringBuilder();
        for (int i = 0; i <= len; i++) {
            int idx = i % len;
            double angle = idx * angleStep - Math.PI / 2;
            double val = yd[idx];
            double r = maxVal > 0 ? (val / maxVal) * maxR : 0;
            double px = cx + Math.cos(angle) * r;
            double py = cy + Math.sin(angle) * r;
            if (i > 0) pts.append(" ");
            pts.append(String.format(java.util.Locale.US, "%.1f,%.1f", px, py));
        }
        svg.polygon(pts.toString()).fill(color).opacity(0.3)
           .stroke(color).strokeWidth(2).done();

        for (int i = 0; i < len; i++) {
            double angle = i * angleStep - Math.PI / 2;
            double val = yd[i];
            double r = maxVal > 0 ? (val / maxVal) * maxR : 0;
            svg.circle(cx + Math.cos(angle) * r, cy + Math.sin(angle) * r, 3).fill(color).done();
        }
    }
}
