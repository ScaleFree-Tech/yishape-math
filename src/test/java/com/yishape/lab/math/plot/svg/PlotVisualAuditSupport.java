package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.util.Messages;

import java.io.File;
import java.nio.file.Files;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** 视觉审计测试共用：导出 SVG/PNG 并断言非占位、非空。 */
final class PlotVisualAuditSupport {

    static final String SVG_ROOT = "plot-visual-audit/svg";
    static final String PNG_ROOT = "plot-visual-audit/png";

    private PlotVisualAuditSupport() {}

    static void ensureDir(String dir) {
        new File(dir).mkdirs();
    }

    static void exportBoth(IPlot plot, String svgPath, String pngPath) throws Exception {
        plot.saveAsSvg(svgPath);
        plot.saveAsPng(pngPath);
    }

    static void assertValidExport(String svgPath, String pngPath, String label) throws Exception {
        File svg = new File(svgPath);
        File png = new File(pngPath);
        assertTrue(svg.exists(), "missing svg: " + label);
        assertTrue(png.exists(), "missing png: " + label);
        assertTrue(svg.length() > 180, "svg too small: " + label + " (" + svg.length() + " bytes)");
        assertTrue(png.length() > 64, "png too small: " + label);

        String text = Files.readString(svg.toPath());
        assertTrue(text.contains("<svg"), "not svg: " + label);
        assertFalse(text.contains(Messages.getFor(Locale.ENGLISH, "plot.unsupported_chart", "X")),
            "unsupported en placeholder in " + label);
        assertFalse(text.contains(Messages.getFor(Locale.SIMPLIFIED_CHINESE, "plot.unsupported_chart", "X")),
            "unsupported zh placeholder in " + label);
    }

    static void exportAndAssert(IPlot plot, String subDir, String baseName) throws Exception {
        String svgPath = SVG_ROOT + "/" + subDir + "/" + baseName + ".svg";
        String pngPath = PNG_ROOT + "/" + subDir + "/" + baseName + ".png";
        exportBoth(plot, svgPath, pngPath);
        assertValidExport(svgPath, pngPath, baseName);
    }
}
