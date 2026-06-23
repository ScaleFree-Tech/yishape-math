package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

/**
 * 雷达图SVG渲染器（网格 + 轴标签 + 多序列数据）。
 */
public class SvgRadarRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;
        int n = series.y.length();
        if (n < 3) n = 3;

        double cx = config.width / 2.0;
        double cy = config.height / 2.0 + 20;
        double maxR = Math.min(config.width, config.height) / 2.0 - 120;
        double angleStep = 2 * Math.PI / n;

        // 最大值（用于归一化）
        double maxVal = 0;
        for (int i = 0; i < series.y.length(); i++) maxVal = Math.max(maxVal, series.y.get(i));
        if (maxVal <= 0) maxVal = 1;

        // 同心多边形网格
        for (int level = 1; level <= 5; level++) {
            double r = maxR * level / 5.0;
            StringBuilder pts = new StringBuilder();
            for (int i = 0; i <= n; i++) {
                int idx = i % n;
                double angle = idx * angleStep - Math.PI / 2;
                double px = cx + Math.cos(angle) * r;
                double py = cy + Math.sin(angle) * r;
                if (i > 0) pts.append(" ");
                pts.append(String.format("%.1f,%.1f", px, py));
            }
            svg.polygon(pts.toString()).fill("none").stroke(gridColor).strokeWidth(0.8).done();
            // Level label
            double labelVal = maxVal * level / 5.0;
            svg.text(cx - 8, cy - r + 4, formatTickLabel(labelVal))
               .textAnchor("end").cssClass("tick-label").done();
        }

        // 指标轴（从中心到外沿的射线）
        for (int i = 0; i < n; i++) {
            double angle = i * angleStep - Math.PI / 2;
            double ex = cx + Math.cos(angle) * maxR;
            double ey = cy + Math.sin(angle) * maxR;
            svg.line(cx, cy, ex, ey).stroke(gridColor).strokeWidth(0.8).done();
        }

        // 绘制每个序列的数据
        java.util.List<SeriesData> allSeries = new java.util.ArrayList<>();
        allSeries.add(series);

        // 多序列支持（从renderMultiSeries或单序列进入）
        renderRadarSeries(series, cx, cy, maxR, angleStep, n, maxVal, colorPalette[0]);

        // 绘制轴标签（维度名称）
        java.util.List<String> labels = series.labels;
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

    private void renderRadarSeries(SeriesData s,
                                   double cx, double cy, double maxR,
                                   double angleStep, int n, double maxVal, String color) {
        if (s.y == null) return;
        int len = Math.min(s.y.length(), n);

        // Data polygon (closed)
        StringBuilder pts = new StringBuilder();
        for (int i = 0; i <= len; i++) {
            int idx = i % len;
            double angle = idx * angleStep - Math.PI / 2;
            double val = s.y.get(idx);
            double r = maxVal > 0 ? (val / maxVal) * maxR : 0;
            double px = cx + Math.cos(angle) * r;
            double py = cy + Math.sin(angle) * r;
            if (i > 0) pts.append(" ");
            pts.append(String.format("%.1f,%.1f", px, py));
        }
        svg.polygon(pts.toString()).fill(color).opacity(0.3)
           .stroke(color).strokeWidth(2).done();

        // Data points
        for (int i = 0; i < len; i++) {
            double angle = i * angleStep - Math.PI / 2;
            double val = s.y.get(i);
            double r = maxVal > 0 ? (val / maxVal) * maxR : 0;
            double px = cx + Math.cos(angle) * r;
            double py = cy + Math.sin(angle) * r;
            svg.circle(px, py, 3).fill(color).done();
        }
    }
}
