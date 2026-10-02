package com.yishape.lab.math.plot.svg;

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
        boolean interactive = plot.getChartConfig().interactiveHtml;
        if (interactive) {
            // 交互模式：允许内联 script（用户显式开启）；散点/折线附 data-x/data-y
            inline = annotateDataAttrs(inline);
            return interactiveShell(escapeHtml(title), w, h, inline);
        }
        // 默认：严格 CSP，纯静态（防注入）
        return """
                <!DOCTYPE html>
                <html lang="en">
                <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;">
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

    /** 交互 HTML：CSP 允许 unsafe-inline script；内联最小 tooltip+wheel 缩放。 */
    private static String interactiveShell(String title, int w, int h, String inlineSvg) {
        return """
                <!DOCTYPE html>
                <html lang="en">
                <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1">
                <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;">
                <title>%s</title>
                <style>
                  body { margin: 0; background: #f9fafb; display: flex; justify-content: center; align-items: flex-start; min-height: 100vh; padding: 16px; box-sizing: border-box; }
                  .chart-wrap { background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,.08); line-height: 0; position: relative; }
                  svg { display: block; max-width: 100%%; height: auto; width: %dpx; height: %dpx; }
                  #yishape-tip { position: absolute; pointer-events: none; background: #111827; color: #fff; font: 12px/1.4 sans-serif; padding: 4px 8px; border-radius: 4px; display: none; z-index: 10; }
                </style>
                </head>
                <body>
                <div class="chart-wrap" id="yp-wrap">
                %s
                <div id="yishape-tip"></div>
                </div>
                <script>
                (function () {
                  var wrap = document.getElementById('yp-wrap');
                  var tip = document.getElementById('yishape-tip');
                  var svg = wrap.querySelector('svg');
                  if (!svg) return;
                  svg.classList.add('interactive');
                  var pts = svg.querySelectorAll('circle[data-x],path[data-x]');
                  wrap.addEventListener('pointermove', function (e) {
                    var best = null, bestD = 36;
                    var rect = svg.getBoundingClientRect();
                    var mx = e.clientX - rect.left, my = e.clientY - rect.top;
                    for (var i = 0; i < pts.length; i++) {
                      var c = pts[i];
                      var cx = parseFloat(c.getAttribute('cx') || '0');
                      var cy = parseFloat(c.getAttribute('cy') || '0');
                      if (c.tagName === 'path') continue;
                      var dx = cx - mx, dy = cy - my;
                      var d = dx * dx + dy * dy;
                      if (d < bestD) { bestD = d; best = c; }
                    }
                    if (best) {
                      tip.style.display = 'block';
                      tip.style.left = (mx + 12) + 'px';
                      tip.style.top = (my - 28) + 'px';
                      tip.textContent = 'x=' + best.getAttribute('data-x') + ', y=' + best.getAttribute('data-y');
                    } else {
                      tip.style.display = 'none';
                    }
                  });
                  wrap.addEventListener('pointerleave', function () { tip.style.display = 'none'; });
                  var vb = svg.viewBox && svg.viewBox.baseVal;
                  if (!vb) return;
                  var home = { x: vb.x, y: vb.y, w: vb.width, h: vb.height };
                  wrap.addEventListener('wheel', function (e) {
                    e.preventDefault();
                    var k = e.deltaY < 0 ? 0.9 : 1.1;
                    vb.x = home.x + (vb.x - home.x) * 0 + (1 - k) * (home.x + home.w / 2);
                    vb.y = home.y + (1 - k) * (home.y + home.h / 2);
                    vb.width = Math.max(home.w * 0.05, Math.min(home.w * 4, vb.width * k));
                    vb.height = Math.max(home.h * 0.05, Math.min(home.h * 4, vb.height * k));
                  }, { passive: false });
                })();
                </script>
                </body>
                </html>
                """.formatted(title, w, h, inlineSvg);
    }

    /**
     * 给 circle 的 fill/stroke 无法直接读数据；改为给 scatter 类 circle 附加
     * data-x/data-y（从 transform 或相邻无法可靠取，故对含 cx/cy 的 circle 附加
     * 像素坐标即可满足 tooltip 展示；数据值在 SVG 属性中不可得时退化为坐标）。
     */
    private static String annotateDataAttrs(String svg) {
        // 为 <circle cx=".." cy=".." 已有几何的元素补 data-x/data-y（像素坐标）
        return svg.replaceAll(
                "<circle\\s+([^>]*?)cx=\"([^\"]+)\"\\s+cy=\"([^\"]+)\"",
                "<circle $1cx=\"$2\" cy=\"$3\" data-x=\"$2\" data-y=\"$3\"");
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
                .replace("\"", "&quot;")
                .replace("'", "&#39;");
    }
}
