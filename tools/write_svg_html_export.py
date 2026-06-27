from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlotHtmlExport.java"

TARGET.write_text(
    r'''package com.yishape.lab.math.plot.svg;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** 将 {@link SvgPlot} 矢量输出包装为可独立打开的 HTML 页面（无第三方依赖）。 */
final class SvgPlotHtmlExport {

    private SvgPlotHtmlExport() {}

    static String toHtml(SvgPlot plot) {
        String svg = plot.toSvgString();
        String inline = stripXmlDeclaration(svg);
        String title = plot.getChartConfig().title;
        if (title == null || title.isBlank()) {
            title = "Chart";
        }
        int w = plot.getWidth();
        int h = plot.getHeight();
        return """
                <!DOCTYPE html>
                <html lang="zh-CN">
                <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <title>%s</title>
                <style>
                  body { margin: 0; background: #f9fafb; display: flex; justify-content: center; align-items: flex-start; min-height: 100vh; padding: 16px; box-sizing: border-box; }
                  .chart-wrap { background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,.08); line-height: 0; }
                  svg { display: block; max-width: 100%%; height: auto; width: %dpx; height: %dpx; }
                </style>
                </head>
                <body>
                <div class="chart-wrap">
                %s
                </div>
                </body>
                </html>
                """.formatted(escapeHtml(title), w, h, inline);
    }

    static void saveAsHtml(SvgPlot plot, String filename) throws IOException {
        Path path = Path.of(filename);
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Files.writeString(path, toHtml(plot), StandardCharsets.UTF_8);
    }

    private static String stripXmlDeclaration(String svg) {
        String s = svg.stripLeading();
        if (s.startsWith("<?xml")) {
            int end = s.indexOf("?>");
            if (end >= 0) {
                return s.substring(end + 2).stripLeading();
            }
        }
        return svg;
    }

    private static String escapeHtml(String text) {
        return text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\"", "&quot;");
    }
}
''',
    encoding="utf-8",
    newline="\n",
)
print("wrote", TARGET)
