package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

/**
 * 漏斗图SVG渲染器。
 */
public class SvgFunnelRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;
        double cx = config.width / 2.0;
        double chartTop = config.paddingTop + 50;
        double chartHeight = config.height - config.paddingTop - config.paddingBottom - 50;
        double maxWidth = (config.width - config.paddingLeft - config.paddingRight) * 0.8;

        double maxValue = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < series.y.length(); i++) maxValue = Math.max(maxValue, series.y.get(i));

        int n = series.y.length();
        double sectionH = chartHeight / n - 5;

        for (int i = 0; i < n; i++) {
            double val = series.y.get(i);
            double width = (val / maxValue) * maxWidth;
            double y = chartTop + (i / (double) n) * chartHeight;
            double x1 = cx - width / 2, x2 = cx + width / 2;
            double x1n = i + 1 < n ? cx - (series.y.get(i + 1) / maxValue) * maxWidth / 2 : x1;
            double x2n = i + 1 < n ? cx + (series.y.get(i + 1) / maxValue) * maxWidth / 2 : x2;

            String color = (i == 0) ? resolveSeriesColor(series, 0)
                    : colorPalette[i % colorPalette.length];
            String pts = String.format(java.util.Locale.US, "%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f",
                x1, y, x2, y, x2n, y + sectionH, x1n, y + sectionH);
            svg.polygon(pts).fill(color).opacity(0.85).stroke("white").strokeWidth(1).done();

            // Label
            String label = series.labels != null && i < series.labels.size() ? series.labels.get(i) : String.format(java.util.Locale.US, "%.0f", val);
            svg.text(cx, y + sectionH / 2 + 4, label)
               .textAnchor("middle").cssClass("tick-label").fill("white").fontSize(11).done();
        }
    }
}
