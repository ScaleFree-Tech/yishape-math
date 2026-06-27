package com.yishape.lab.math.plot;

import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PlotFactoryTest {

    @AfterEach
    void resetProvider() {
        Plots.setProvider(PlotProvider.Svg);
    }

    @Test
    void svgBackendWorksWithoutPlotExt() {
        assertInstanceOf(SvgPlot.class, PlotFactory.create(PlotProvider.Svg));
        assertInstanceOf(SvgPlot.class, Plots.of());
    }

    @Test
    void javaFxBackendRequiresPlotExt() {
        PlotException ex = assertThrows(PlotException.class, () -> PlotFactory.create(PlotProvider.JavaFx));
        assertTrue(ex.getMessage().contains("yishape-plot-ext"));
        assertTrue(ex.getMessage().contains("JavaFX"));
    }

    @Test
    void echartsBackendRequiresPlotExt() {
        PlotException ex = assertThrows(PlotException.class, () -> Plots.ofEcharts());
        assertTrue(ex.getMessage().contains("yishape-plot-ext"));
        assertTrue(ex.getMessage().contains("ECharts"));
    }

    @Test
    void setProviderJavaFxFailsAtCreateTimeWithoutPlotExt() {
        Plots.setProvider(PlotProvider.JavaFx);
        assertThrows(PlotException.class, Plots::of);
    }
}
