package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.util.Messages;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.File;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 视觉审计：生成 SVG/PNG 到 {@code plot-visual-audit/}，并断言无占位、文件非空。
 */
class SvgPlotVisualAuditTest {

    private static final String SVG_DIR = "plot-visual-audit/svg";
    private static final String PNG_DIR = "plot-visual-audit/png";

    @BeforeAll
    static void setUp() {
        new File(SVG_DIR).mkdirs();
        new File(PNG_DIR).mkdirs();
    }

    @Test
    void auditCoreChartsProduceValidExports() throws Exception {
        IVector<Double> x = Linalg.linspace(0.0, 10.0, 40);
        double[] y1 = new double[40];
        double[] y2 = new double[40];
        for (int i = 0; i < 40; i++) {
            double xi = x.get(i);
            y1[i] = Math.sin(xi) * 8 + 12;
            y2[i] = Math.cos(xi) * 8 + 12;
        }

        List<Map<String, Object>> nodes = new ArrayList<>();
        for (String name : Arrays.asList("访问", "注册", "浏览", "下单", "支付", "完成")) {
            nodes.add(Map.of("name", name));
        }
        List<Map<String, Object>> links = List.of(
            Map.of("source", 0, "target", 1, "value", 30),
            Map.of("source", 0, "target", 2, "value", 40),
            Map.of("source", 1, "target", 3, "value", 20),
            Map.of("source", 2, "target", 3, "value", 35),
            Map.of("source", 3, "target", 4, "value", 25),
            Map.of("source", 4, "target", 5, "value", 22)
        );

        Map<String, IPlot> cases = new HashMap<>();
        cases.put("line", Plots.ofSvg(640, 420).line(x, IVector.of(y1)).title("Line"));
        cases.put("scatter", Plots.ofSvg(640, 420).scatter(x, IVector.of(y2)).title("Scatter"));
        cases.put("sankey", Plots.ofSvg(900, 560).sankey(nodes, links).title("Sankey"));
        cases.put("subplots", Plots.ofSvg(800, 600)
            .subplots(2, 2)
            .subplot(0, 0).line(x, IVector.of(y1))
            .subplot(0, 1).line(x, IVector.of(y2))
            .subplot(1, 0).scatter(x, IVector.of(y1))
            .subplot(1, 1).scatter(x, IVector.of(y2))
            .title("Subplots"));
        cases.put("empty_subplots", Plots.ofSvg(600, 400).subplots(2, 2).title("Empty grid"));

        for (Map.Entry<String, IPlot> entry : cases.entrySet()) {
            String name = entry.getKey();
            IPlot plot = entry.getValue();
            String svgPath = SVG_DIR + "/audit_" + name + ".svg";
            String pngPath = PNG_DIR + "/audit_" + name + ".png";

            plot.saveAsSvg(svgPath);
            plot.saveAsPng(pngPath);

            File svg = new File(svgPath);
            File png = new File(pngPath);
            assertTrue(svg.exists(), "missing svg: " + name);
            assertTrue(png.exists(), "missing png: " + name);
            assertTrue(svg.length() > 200, "svg too small: " + name);
            assertTrue(png.length() > 64, "png too small: " + name);

            String svgText = Files.readString(svg.toPath());
            assertFalse(svgText.contains(Messages.getFor(Locale.ENGLISH, "plot.unsupported_chart", "X")),
                "unsupported placeholder (en) in " + name);
            assertFalse(svgText.contains(Messages.getFor(Locale.SIMPLIFIED_CHINESE, "plot.unsupported_chart", "X")),
                "unsupported placeholder (zh) in " + name);
            assertTrue(svgText.contains("<svg"), "not svg: " + name);
        }
    }
}
