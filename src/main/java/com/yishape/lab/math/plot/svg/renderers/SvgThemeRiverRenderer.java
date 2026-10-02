package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.List;
import java.util.Map;

import com.yishape.lab.util.Messages;

/**
 * 主题河流图SVG渲染器（堆叠面积图的时间演变）。
 */
public class SvgThemeRiverRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> data = series.extraData != null
            ? (List<Map<String, Object>>) series.extraData.get("riverData") : null;
        if (data == null || data.isEmpty()) {
            svg.text(50, 50, Messages.get("plot.renderer.themeriver.missing_data"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double margin = 60;
        double chartWidth = config.width - margin * 2;
        double chartHeight = config.height - margin * 2;
        double startX = margin, startY = margin;

        int n = data.size();
        // 假设每个Map的key是主题名，value是数值
        // 找出所有主题名和时间点数
        java.util.Set<String> themes = new java.util.LinkedHashSet<>();
        // LOOP3：若 API 提供了 categories，按其过滤主题列（曾完全忽略该参数）
        Object catsObj = series.extraData != null ? series.extraData.get("riverCategories") : null;
        java.util.Set<String> allowed = null;
        if (catsObj instanceof java.util.List<?> cats && !cats.isEmpty()) {
            allowed = new java.util.LinkedHashSet<>();
            for (Object c : cats) {
                if (c != null) allowed.add(String.valueOf(c));
            }
        }
        for (Map<String, Object> row : data) {
            for (String key : row.keySet()) {
                if (!key.equals("time") && !key.equals("date") && !key.equals("x")) {
                    if (allowed == null || allowed.contains(key)) {
                        themes.add(key);
                    }
                }
            }
        }
        List<String> themeList = new java.util.ArrayList<>(themes);
        int tCount = themeList.size();

        if (n < 2 || tCount < 1) {
            svg.text(50, 50, Messages.get("plot.renderer.themeriver.insufficient_data"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        // 收集每个主题的时间序列
        double[] xVals = new double[n];
        double[][] yVals = new double[tCount][n];
        double[] sums = new double[n];
        for (int i = 0; i < n; i++) {
            Map<String, Object> row = data.get(i);
            xVals[i] = i;
            sums[i] = 0;
            for (int t = 0; t < tCount; t++) {
                Object v = row.get(themeList.get(t));
                double dv = v instanceof Number ? ((Number) v).doubleValue() : 0;
                yVals[t][i] = dv;
                sums[i] += dv;
            }
        }

        // 绘制每个主题层（堆叠面积）
        double[] yBase = new double[n]; // 累积基线
        for (int i = 0; i < n; i++) yBase[i] = 0;
        double yMax = 0;
        for (int i = 0; i < n; i++) yMax = Math.max(yMax, sums[i]);

        double chartBottom = startY + chartHeight;
        if (!(yMax > 0)) yMax = 1; // 全零数据避免除零
        for (int t = 0; t < tCount; t++) {
            // yTop 以原始数据值累加（曾以像素分数累加后又 /yMax*chartHeight，二次缩放导致堆叠高度=chartHeight²/yMax）
            double[] yTop = new double[n];
            for (int i = 0; i < n; i++) {
                yTop[i] = yBase[i] + yVals[t][i];
            }

            StringBuilder pts = new StringBuilder();
            // Bottom edge left-to-right
            for (int i = 0; i < n; i++) {
                double x = startX + xVals[i] / Math.max(1, n - 1) * chartWidth;
                double y = chartBottom - yBase[i] / yMax * chartHeight;
                if (i > 0) pts.append(" ");
                pts.append((int)x).append(",").append((int)y);
            }
            // Top edge right-to-left
            for (int i = n - 1; i >= 0; i--) {
                double x = startX + xVals[i] / Math.max(1, n - 1) * chartWidth;
                double y = chartBottom - yTop[i] / yMax * chartHeight;
                pts.append(" ").append((int)x).append(",").append((int)y);
            }
            svg.polygon(pts.toString()).fill(colorPalette[t % colorPalette.length])
               .opacity(0.7).stroke(axisColor).strokeWidth(0.5).done();

            // 更新基线
            for (int i = 0; i < n; i++) yBase[i] = yTop[i];
        }

        // X axis
        svg.line(startX, chartBottom, startX + chartWidth, chartBottom)
           .stroke(axisColor).strokeWidth(1).done();

        // Time labels
        for (int i = 0; i < n; i++) {
            if (n <= 10 || i % (n / 5 + 1) == 0) {
                double x = startX + xVals[i] / Math.max(1, n - 1) * chartWidth;
                svg.text(x, chartBottom + 16, "T" + (i + 1))
                   .textAnchor("middle").cssClass("tick-label").done();
            }
        }

        // Legend (per-theme, not per-series)
        double legendX = startX + chartWidth - tCount * 80;
        double legendY = startY + 10;
        for (int t = 0; t < tCount; t++) {
            svg.rect(legendX + t * 80, legendY, 12, 12)
               .fill(colorPalette[t % colorPalette.length]).done();
            svg.text(legendX + t * 80 + 16, legendY + 10, truncate(themeList.get(t), 8))
               .cssClass("tick-label").done();
        }
    }

    private String truncate(String s, int max) {
        return s.length() <= max ? s : s.substring(0, Math.max(1, max - 1)) + "…";
    }
}
