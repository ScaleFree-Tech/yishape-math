package com.yishape.lab.math.plot;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Tier3：矢量 PDF + CVD 色盲检测。 */
class Tier3BatchTest {

    @Test
    @DisplayName("T10: saveAsPdf 生成可读 PDF")
    void saveAsPdfWorks(@TempDir Path dir) throws Exception {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}));
        Path pdf = dir.resolve("chart.pdf");
        plot.saveAsPdf(pdf.toString());
        assertTrue(Files.exists(pdf));
        assertTrue(Files.size(pdf) > 100);
        byte[] head = Files.readAllBytes(pdf);
        assertEquals('%', head[0]);
        assertEquals('P', head[1]);
    }

    @Test
    @DisplayName("T11: 亮度相近的红绿对在 protanopia 下不可判为友好")
    void confusablePairNotFriendlyForProtanopia() {
        // #EE6677 vs #44AA99：模拟后 ΔE≈12（亮度接近、色相在红绿轴混淆）
        // 纯 #FF0000/#00FF00 亮度差大，色盲仍可按明度区分——不能断言为不友好
        assertFalse(ColorPalette.isColorBlindFriendly("#EE6677", "#44AA99", "protanopia"),
                "亮度相近的红绿对在红色盲下不应被判为友好");
    }

    @Test
    @DisplayName("T11: 蓝/橙在 protanopia 下可友好")
    void blueOrangeOkForProtanopia() {
        assertTrue(ColorPalette.isColorBlindFriendly("#0000FF", "#FF8800", "protanopia"));
    }

    @Test
    @DisplayName("T11: 调色板数组检查含混淆对时返回 false")
    void paletteArrayCheck() {
        assertFalse(ColorPalette.isColorBlindFriendly(new String[]{"#EE6677", "#44AA99"}));
        assertTrue(ColorPalette.isColorBlindFriendly(new String[]{"#0000FF", "#FF8800"}));
    }
}
