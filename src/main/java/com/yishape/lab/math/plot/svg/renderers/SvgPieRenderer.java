package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.List;

import com.yishape.lab.util.Messages;

/**
 * 饼图SVG渲染器（SVG扇形路径 + 图例）。
 */
public class SvgPieRenderer extends AbstractSvgChartRenderer {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(SvgPieRenderer.class);

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;

        int n = series.y.length();
        if (n == 0) return;
        double total = 0;
        boolean hasNegative = false;
        for (int i = 0; i < n; i++) {
            double v = series.y.get(i);
            if (v < 0) hasNegative = true;
            total += v;
        }
        if (hasNegative || !(total > 0)) {
            // 负值扇区角为负（弧反扫）；total<=0 曾伪造 total=1 静默出图
            log.warn("Pie data contains negative values or non-positive total={}; "
                    + "rendering with abs-normalized shares", total);
            total = 0;
            for (int i = 0; i < n; i++) total += Math.abs(series.y.get(i));
            if (!(total > 0)) total = 1;
        }

        double cx = config.width / 2.0;
        double cy = config.height / 2.0 + 20;
        double radius = Math.min(config.width - 200, config.height - 150) / 2.0;
        radius = Math.max(10.0, radius); // 小画布负半径 → 非法 SVG arc

        double startAngle = 0;
        for (int i = 0; i < n; i++) {
            double value = series.y.get(i);
            if (hasNegative) value = Math.abs(value);
            double angle = (value / total) * 360;
            double midAngle = Math.toRadians(startAngle + angle / 2);

            // SVG扇形路径
            double x1 = cx + Math.cos(Math.toRadians(startAngle)) * radius;
            double y1 = cy + Math.sin(Math.toRadians(startAngle)) * radius;
            double x2 = cx + Math.cos(Math.toRadians(startAngle + angle)) * radius;
            double y2 = cy + Math.sin(Math.toRadians(startAngle + angle)) * radius;
            int large = angle > 180 ? 1 : 0;

            // LOOP2：首扇区尊重 series.style（styleString/PlotStyle），其余走主题色板
            String color = (i == 0) ? resolveSeriesColor(series, 0)
                    : colorPalette[i % colorPalette.length];
            if (angle >= 360) {
                svg.circle(cx, cy, radius).fill(color).done();
            } else {
                String d = String.format(java.util.Locale.US,
                    "M %.1f %.1f L %.1f %.1f A %.1f %.1f 0 %d 1 %.1f %.1f Z",
                    cx, cy, x1, y1, radius, radius, large, x2, y2);
                svg.path(d).fill(color).stroke("white").strokeWidth(2).done();
            }

            // Percentage label
            if (angle > 10) {
                double labelR = radius + 30;
                double lx = cx + Math.cos(midAngle) * labelR;
                double ly = cy + Math.sin(midAngle) * labelR;
                svg.text(lx, ly, String.format(java.util.Locale.US, "%.1f%%", (value / total) * 100))
                   .textAnchor("middle").cssClass("tick-label").fill(textColor).done();
            }

            startAngle += angle;
        }

        // Legend (per-slice, not per-series)
        double legendX = cx + radius + 60;
        double legendY = cy - n * 12;
        for (int i = 0; i < n; i++) {
            String label = series.labels != null && i < series.labels.size()
                ? series.labels.get(i) : Messages.get("plot.renderer.pie.default_label") + " " + (i + 1);
            String color = (i == 0) ? resolveSeriesColor(series, 0)
                    : colorPalette[i % colorPalette.length];
            svg.rect(legendX, legendY + i * 25, 15, 15)
               .fill(color).stroke(axisColor).strokeWidth(1).done();
            svg.text(legendX + 25, legendY + i * 25 + 12, label)
               .cssClass("tick-label").fill(textColor).done();
        }
    }
}
