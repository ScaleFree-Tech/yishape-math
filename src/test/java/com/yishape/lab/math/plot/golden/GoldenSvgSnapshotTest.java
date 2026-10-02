package com.yishape.lab.math.plot.golden;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.*;

/** 结构快照：规范化后与 resources/plot-golden/*.svg 比较。首跑生成基准。 */
class GoldenSvgSnapshotTest {

    private static String normalize(String svg) {
        return svg.replaceAll("\\s+", " ").trim();
    }

    private static void assertMatchesGolden(String name, SvgPlot plot) throws Exception {
        String actual = normalize(plot.toSvgString());
        Path golden = Paths.get("src/test/resources/plot-golden", name);
        if (!Files.exists(golden)) {
            Files.createDirectories(golden.getParent());
            Files.writeString(golden, actual);
            fail("已生成基准 " + golden + "，请复查后重跑测试");
        }
        String expected = normalize(Files.readString(golden));
        assertEquals(expected, actual, "golden mismatch: " + name
                + "（若为有意变更，更新 resources/plot-golden/" + name + "）");
    }

    @Test
    void lineChartGolden() throws Exception {
        assertMatchesGolden("line.svg", new SvgPlot(400, 300)
                .line(Linalg.vector(new double[]{0, 1, 2, 3}),
                        Linalg.vector(new double[]{1, 4, 9, 16}))
                .title("golden-line"));
    }

    @Test
    void boxplotGolden() throws Exception {
        assertMatchesGolden("boxplot.svg", new SvgPlot(400, 300)
                .boxplot(Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}))
                .title("golden-box"));
    }

    @Test
    void scatterDownsampleGolden() throws Exception {
        double[] xs = new double[3000];
        double[] ys = new double[3000];
        for (int i = 0; i < 3000; i++) {
            xs[i] = i;
            ys[i] = Math.sin(i * 0.01);
        }
        assertMatchesGolden("scatter3k.svg", new SvgPlot(400, 300)
                .maxScatterPoints(200)
                .scatter(Linalg.vector(xs), Linalg.vector(ys)));
    }
}
