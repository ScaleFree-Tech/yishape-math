package com.yishape.lab.math.plot;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Documents that {@link ChartExport#toJson()} is supported on the SVG backend:
 * it returns non-empty JSON and does not throw {@link UnsupportedOperationException}.
 */
class ChartExportToJsonTest {

    @Test
    void svgChartToJsonReturnsNonEmpty() {
        SvgPlot plot = new SvgPlot(200, 200);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}));
        String json = plot.toJson();
        assertNotNull(json);
        assertFalse(json.isEmpty(), "svg toJson should return non-empty JSON");
    }
}
