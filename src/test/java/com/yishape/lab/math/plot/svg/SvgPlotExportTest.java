package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SvgPlotExportTest {

    @TempDir
    Path tempDir;

    @Test
    void saveAsHtmlEmbedsSvgWithoutThirdParty() throws Exception {
        var x = Linalg.vector(new double[]{1, 2, 3});
        var y = Linalg.vector(new double[]{2, 4, 3});
        var plot = Plots.ofSvg(400, 300).line(x, y).title("Line");

        String html = plot.toHtml();
        assertTrue(html.contains("<!DOCTYPE html>"));
        assertTrue(html.contains("<svg"));
        assertTrue(html.contains("Line"));

        Path out = tempDir.resolve("chart.html");
        plot.saveAsHtml(out.toString());
        String saved = Files.readString(out);
        assertTrue(saved.contains("<svg"));
    }

    @Test
    void saveAsPngProducesBinaryFile() throws Exception {
        var x = Linalg.vector(new double[]{1, 2, 3});
        var y = Linalg.vector(new double[]{2, 4, 3});
        var plot = Plots.ofSvg(320, 240).line(x, y);

        Path out = tempDir.resolve("chart.png");
        plot.saveAsPng(out.toString());
        byte[] bytes = Files.readAllBytes(out);
        assertTrue(bytes.length > 8);
        assertTrue(bytes[0] == (byte) 0x89 && bytes[1] == 0x50); // PNG magic

        String b64 = plot.toBase64Png();
        assertFalse(b64.isBlank());
    }
}
