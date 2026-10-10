package com.yishape.lab.math.plot.figure;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 65: exportPdf must not silently fall back to a raster PDF.
 *
 * <p>Capture seam: {@code YishapeLogger} delegates to SLF4J; tests run with
 * {@code slf4j-simple} whose default output choice is uncached {@code SYS_ERR},
 * so {@link System#setErr} interception sees every log line at write time.</p>
 */
public class PdfFallbackLoggingTest {

    /** Collects stderr (slf4j-simple writes there at call time, not cached). */
    private static String captureStderr(Runnable action) {
        PrintStream prev = System.err;
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        PrintStream capture = new PrintStream(buf, true, StandardCharsets.UTF_8);
        System.setErr(capture);
        try {
            action.run();
        } finally {
            System.setErr(prev);
            capture.flush();
        }
        return buf.toString(StandardCharsets.UTF_8);
    }

    private static SvgPlot samplePlot() {
        return new SvgPlot(200, 150)
                .line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}));
    }

    @Test
    void exportPdfProducesFileAndEmitsRasterFallbackWarn(@TempDir Path dir) throws Exception {
        Path pdf = dir.resolve("chart.pdf");
        String logs = captureStderr(() -> SvgPlotFigureSupport.exportPdf(samplePlot(), pdf.toFile()));

        assertTrue(Files.exists(pdf), "exportPdf must produce a file");
        assertTrue(Files.size(pdf) > 100, "PDF should not be empty");
        byte[] head = Files.readAllBytes(pdf);
        assertEquals('%', head[0], "PDF magic %");
        assertEquals('P', head[1], "PDF magic P");

        long rasterWarns = logs.lines()
                .filter(l -> l.contains("WARN"))
                .filter(l -> l.toLowerCase().contains("raster") || l.contains("fallback"))
                .count();
        assertEquals(1, rasterWarns,
                "exactly one raster/fallback WARN expected, got logs:\n" + logs);
        assertTrue(logs.toLowerCase().contains("pdf"),
                "fallback warn should mention PDF; logs:\n" + logs);
    }

    @Test
    void vectorPdfFailurePathLogsThrowable(@TempDir Path dir) {
        // Same call; the catch inside tryVectorPdf must surface the Throwable.
        // ClassNotFoundException for org.apache.batik.transcoder.pdf.PDFTranscoder
        // is the expected cause (batik-transcoder 1.17 ships no PDFTranscoder).
        Path pdf = dir.resolve("chart2.pdf");
        String logs = captureStderr(() -> SvgPlotFigureSupport.exportPdf(samplePlot(), pdf.toFile()));

        assertTrue(logs.contains("ClassNotFoundException")
                        || logs.contains("PDFTranscoder")
                        || logs.contains("transcoder"),
                "catch path must surface the failure cause; logs:\n" + logs);
    }
}
