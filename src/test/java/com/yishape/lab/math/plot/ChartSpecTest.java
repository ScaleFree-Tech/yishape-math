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
    }

    @Test
    void toJsonSerializesNestedMapAndList() {
        var s = new com.yishape.lab.math.plot.SeriesData("t",
                Linalg.vector(new double[]{1}), Linalg.vector(new double[]{2}),
                null, "line");
        s.extraData.put("meta", java.util.Map.of("k", 1, "tag", "x"));
        s.extraData.put("list", java.util.List.of(1, 2, 3));
        // 通过 from 无法注入任意 extra——直接测 writeJsonValue 语义：
        // 构造 ChartSpec 不可从外部，故用反射或公开路径：用 toJson 从含 meta 的图导出
        // 简化：直接验证 SeriesData→from 保留 Map/List
        var plot = new SvgPlot(200, 200);
        plot.line(Linalg.vector(new double[]{1, 2}), Linalg.vector(new double[]{3, 4}));
        var live = plot.mutableSeriesListForFigureUi().get(0);
        live.extraData.put("meta", java.util.Map.of("k", 1));
        live.extraData.put("tags", java.util.List.of("a", "b"));
        String json = plot.toJson();
        assertTrue(json.contains("\"meta\"") && json.contains("\"k\""),
                "嵌套 Map 应序列化: " + json);
        assertTrue(json.contains("\"tags\"") && json.contains("\"a\""),
                "嵌套 List 应序列化: " + json);
        // 深度限制：自引用 Map 输出 null 而非栈溢出
        java.util.Map<String, Object> cyclic = new java.util.HashMap<>();
        cyclic.put("self", cyclic);
        live.extraData.put("cyclic", cyclic);
        String json2 = plot.toJson(); // 不得 StackOverflow
        assertTrue(json2.contains("\"cyclic\""));
    }
}