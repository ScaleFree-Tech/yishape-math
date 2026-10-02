package com.yishape.lab.math.plot;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ChartSpecTest {
    @Test
    void toJsonEmitsSerializableSpec() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}))
             .title("demo").xlabel("x").ylabel("y");
        String json = plot.toJson();
        assertTrue(json.contains("\"type\":\"line\""));
        assertTrue(json.contains("\"title\":\"demo\""));
        assertTrue(json.contains("[0.0,1.0,2.0]") || json.contains("[0,1,2]"));
        assertFalse(json.equals("{}"));
    }

    @Test
    void specRoundTripDataPreserved() {
        ChartSpec spec = ChartSpec.from(new SvgPlot(200, 200)
                .scatter(Linalg.vector(new double[]{1, 2}), Linalg.vector(new double[]{3, 4})));
        assertEquals(1, spec.series().size());
        assertEquals("scatter", spec.series().get(0).type());
        assertArrayEquals(new double[]{1, 2}, spec.series().get(0).x(), 1e-12);
    }

    @Test
    void toJsonIncludesScalarAndArrayExtra() {
        SvgPlot plot = new SvgPlot(200, 200);
        plot.scatter(Linalg.vector(new double[]{1, 2}), Linalg.vector(new double[]{3, 4}),
                Linalg.vector(new double[]{10, 20})); // bubble sizes → extra
        String json = plot.toJson();
        assertTrue(json.contains("\"sizes\"") || json.contains("[10.0,20.0]") || json.contains("[10,20]"),
                "bubble sizes 应进入 JSON extra: " + json);
        assertFalse(json.contains("\"matrixData\""), "嵌套对象不应进入 JSON");
    }
}