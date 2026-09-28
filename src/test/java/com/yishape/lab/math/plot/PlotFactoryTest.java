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
        // 在 yishape-math 的测试环境中没有 yishape-plot-ext，应该抛出异常
        PlotException ex = assertThrows(PlotException.class, () -> PlotFactory.create(PlotProvider.JavaFx));
        assertTrue(ex.getMessage().contains("yishape-plot-ext"), "Exception message should mention yishape-plot-ext");
    }

    @Test
    void echartsBackendRequiresPlotExt() {
        // 在 yishape-math 的测试环境中没有 yishape-plot-ext，应该抛出异常
        PlotException ex = assertThrows(PlotException.class, () -> Plots.ofEcharts());
        assertTrue(ex.getMessage().contains("yishape-plot-ext"), "Exception message should mention yishape-plot-ext");
    }

    @Test
    void setProviderJavaFxFailsAtCreateTimeWithoutPlotExt() {
        Plots.setProvider(PlotProvider.JavaFx);
        assertThrows(PlotException.class, Plots::of);
    }

    @Test
    void iPlotProviderInterfaceExists() {
        // 验证 IPlotProvider 接口已正确创建
        assertTrue(IPlotProvider.class.isInterface(), "IPlotProvider should be an interface");
        assertTrue(java.util.Arrays.asList(IPlotProvider.class.getInterfaces()).contains(java.io.Serializable.class) == false,
                "IPlotProvider should not extend Serializable");
    }
}
