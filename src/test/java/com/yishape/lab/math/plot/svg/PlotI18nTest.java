package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.util.Messages;
import com.yishape.lab.util.YishapeConfig;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 验证绘图模块用户可见文案随 {@link YishapeConfig#getLocale()} 切换。
 */
class PlotI18nTest {

    private Locale previous;

    @AfterEach
    void restoreLocale() {
        if (previous != null) {
            YishapeConfig.setLocale(previous);
        }
    }

    @Test
    void englishAndChinesePlotMessagesDiffer() {
        String en = Messages.getFor(Locale.ENGLISH, "plot.unsupported_chart", "demo");
        String zh = Messages.getFor(Locale.SIMPLIFIED_CHINESE, "plot.unsupported_chart", "demo");
        assertFalse(en.isBlank());
        assertFalse(zh.isBlank());
        assertFalse(en.equals(zh));
        assertTrue(en.contains("Unsupported"));
        assertTrue(zh.contains("不支持"));
    }

    @Test
    void subplotExceptionUsesActiveLocale() {
        previous = YishapeConfig.getLocale();
        YishapeConfig.setLocale(Locale.ENGLISH);
        PlotException en = assertThrows(PlotException.class, () -> Plots.ofSvg().subplot(0, 0));
        assertTrue(en.getMessage().contains("subplots"));

        YishapeConfig.setLocale(Locale.SIMPLIFIED_CHINESE);
        PlotException zh = assertThrows(PlotException.class, () -> Plots.ofSvg().subplot(0, 0));
        assertTrue(zh.getMessage().contains("subplots"));
        assertFalse(en.getMessage().equals(zh.getMessage()));
    }

    @Test
    void rendererPlaceholderUsesActiveLocale() {
        previous = YishapeConfig.getLocale();
        YishapeConfig.setLocale(Locale.ENGLISH);
        String en = ((SvgPlot) Plots.ofSvg(400, 300).sankey(null, null)).toSvgString();
        assertTrue(en.contains(Messages.getFor(Locale.ENGLISH, "plot.renderer.sankey.data_format")));

        YishapeConfig.setLocale(Locale.SIMPLIFIED_CHINESE);
        String zh = ((SvgPlot) Plots.ofSvg(400, 300).sankey(null, null)).toSvgString();
        assertTrue(zh.contains(Messages.getFor(Locale.SIMPLIFIED_CHINESE, "plot.renderer.sankey.data_format")));
    }

    @Test
    void regplotDefaultTitleFollowsLocale() {
        previous = YishapeConfig.getLocale();
        var x = Linalg.vector(new double[]{1, 2, 3, 4});
        var y = Linalg.vector(new double[]{2, 3, 5, 4});

        YishapeConfig.setLocale(Locale.ENGLISH);
        String en = ((SvgPlot) Plots.ofSvg(400, 300).regplot(x, y)).toSvgString();
        assertTrue(en.contains(Messages.getFor(Locale.ENGLISH, "plot.default_title.regplot")));

        YishapeConfig.setLocale(Locale.SIMPLIFIED_CHINESE);
        String zh = ((SvgPlot) Plots.ofSvg(400, 300).regplot(x, y)).toSvgString();
        assertTrue(zh.contains(Messages.getFor(Locale.SIMPLIFIED_CHINESE, "plot.default_title.regplot")));
    }

    @Test
    void figureWindowTitleFollowsLocale() {
        previous = YishapeConfig.getLocale();
        YishapeConfig.setLocale(Locale.ENGLISH);
        assertEquals(Messages.get("plot.figure.window_title"),
            com.yishape.lab.math.plot.figure.SvgPlotFigureSupport.windowTitle());

        YishapeConfig.setLocale(Locale.SIMPLIFIED_CHINESE);
        String zh = com.yishape.lab.math.plot.figure.SvgPlotFigureSupport.windowTitle();
        assertTrue(zh.contains("图表"));
    }
}
