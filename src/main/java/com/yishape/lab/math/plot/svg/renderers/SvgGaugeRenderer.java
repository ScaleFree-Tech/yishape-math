package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

/**
 * 仪表盘SVG渲染器。
 */
public class SvgGaugeRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        double value = 0.0, min = 0.0, max = 100.0;
        if (series.extraData != null) {
            value = ((Number) series.extraData.getOrDefault("value", 0.0)).doubleValue();
            min = ((Number) series.extraData.getOrDefault("min", 0.0)).doubleValue();
            max = ((Number) series.extraData.getOrDefault("max", 100.0)).doubleValue();
        }
        double cx = config.width / 2.0;
        double cy = config.height / 2.0 + 50;
        double r = Math.min(config.width - 100, config.height - 150) / 2.0;
        r = Math.max(10.0, r); // 小画布时 radius 曾为负 → 非法 SVG arc
        double span = max - min;
        if (!(span > 0)) span = 1; // max==min 时避免 0/0 → Inf/NaN path
        double pct = (value - min) / span;
        if (Double.isNaN(pct) || Double.isInfinite(pct)) pct = 0;
        pct = Math.max(0.0, Math.min(1.0, pct));

        // Background arc（Locale.US：坐标输出必须点号小数）
        String bgArc = String.format(java.util.Locale.US, "M %.1f %.1f A %.1f %.1f 0 0 1 %.1f %.1f",
            cx - r, cy, r, r, cx + r, cy);
        svg.path(bgArc).fill("none").stroke("#e5e7eb").strokeWidth(20).strokeLinecap("round").done();

        // Value arc
        double angleDeg = pct * 180;
        double endAngle = 180 - angleDeg;
        double endX = cx + Math.cos(Math.toRadians(endAngle)) * r;
        double endY = cy - Math.sin(Math.toRadians(endAngle)) * r;
        String valArc = String.format(java.util.Locale.US, "M %.1f %.1f A %.1f %.1f 0 0 1 %.1f %.1f",
            cx - r, cy, r, r, endX, endY);
        svg.path(valArc).fill("none").stroke(resolveSeriesColor(series, 0)).strokeWidth(20).strokeLinecap("round").done();

        // Tick labels
        for (int i = 0; i <= 10; i++) {
            double a = Math.PI * i / 10;
            double tx = cx + Math.cos(Math.PI - a) * (r + 30);
            double ty = cy - Math.sin(a) * (r + 30);
            double tickVal = min + span * i / 10;
            svg.text(tx, ty, String.format(java.util.Locale.US, "%.0f", tickVal))
               .textAnchor("middle").cssClass("tick-label").dy(".3em").done();
        }

        // Needle
        double needleAngle = Math.PI - pct * Math.PI;
        double nx = cx + Math.cos(needleAngle) * r * 0.8;
        double ny = cy - Math.sin(needleAngle) * r * 0.8;
        svg.line(cx, cy, nx, ny).stroke("#ef4444").strokeWidth(3).strokeLinecap("round").done();
        svg.circle(cx, cy, 8).fill(resolveSeriesColor(series, 0)).done();

        // Value display
        svg.text(cx, cy + 20, String.format(java.util.Locale.US, "%.1f", value))
           .textAnchor("middle").cssClass("title").fontSize(18).done();
    }
}
