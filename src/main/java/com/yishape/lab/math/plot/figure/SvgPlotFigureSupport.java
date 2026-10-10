package com.yishape.lab.math.plot.figure;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.util.Messages;
import com.yishape.lab.util.YishapeLogger;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.svg.SvgPlot;

import org.apache.batik.transcoder.TranscoderInput;
import org.apache.batik.transcoder.TranscoderOutput;
import org.apache.batik.transcoder.image.PNGTranscoder;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.graphics.image.PDImageXObject;

import javax.imageio.ImageIO;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.StringReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/** {@link com.yishape.lab.math.plot.swing.SvgPlotFigureWindow} 共用：栅格化、导出与属性写入。 */
public final class SvgPlotFigureSupport {

    private static final YishapeLogger log = YishapeLogger.getLogger(SvgPlotFigureSupport.class);

    public static String windowTitle() { return Messages.get("plot.figure.window_title"); }

    private SvgPlotFigureSupport() {}

    public static BufferedImage rasterizeSvg(String svg, int targetW, int targetH) throws Exception {
        PNGTranscoder t = new PNGTranscoder();
        if (targetW > 0) {
            t.addTranscodingHint(PNGTranscoder.KEY_WIDTH, (float) targetW);
        }
        if (targetH > 0) {
            t.addTranscodingHint(PNGTranscoder.KEY_HEIGHT, (float) targetH);
        }
        TranscoderInput input = new TranscoderInput(new StringReader(svg));
        ByteArrayOutputStream o = new ByteArrayOutputStream(Math.max(16_384, targetW * targetH / 2));
        t.transcode(input, new TranscoderOutput(o));
        byte[] png = o.toByteArray();
        BufferedImage decoded = ImageIO.read(new ByteArrayInputStream(png));
        if (decoded == null) {
            throw new IOException("Batik 输出无法被 ImageIO 解析为 PNG");
        }
        if (decoded.getType() != BufferedImage.TYPE_INT_ARGB) {
            BufferedImage argb = new BufferedImage(decoded.getWidth(), decoded.getHeight(), BufferedImage.TYPE_INT_ARGB);
            Graphics2D g = argb.createGraphics();
            try {
                g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g.drawImage(decoded, 0, 0, null);
            } finally {
                g.dispose();
            }
            return argb;
        }
        return decoded;
    }

    public static BufferedImage rasterizePlot(SvgPlot plot) throws Exception {
        return rasterizeSvg(plot.toSvgString(), plot.getWidth(), plot.getHeight());
    }

    public static void exportPng(SvgPlot plot, File file) {
        try {
            ImageIO.write(rasterizePlot(plot), "png", file);
        } catch (Exception ex) {
            throw new PlotException(Messages.get("plot.export.png_save_failed", ex.getMessage()), ex);
        }
    }

    public static void exportSvg(SvgPlot plot, File file) {
        plot.saveAsSvg(file.getPath());
    }

    public static void exportPdf(SvgPlot plot, File file) {
        try {
            // 优先 Batik PDFTranscoder 真矢量路径；失败回退栅格嵌入
            if (tryVectorPdf(plot, file)) {
                return;
            }
            // Silent raster fallback is a §1 violation: the caller asked for PDF and gets
            // a raster embed with no vector content. Say so, every time.
            log.warn("PDF export: vector path unavailable (batik-transcoder has no PDFTranscoder or transcode failed, see previous warn) — raster fallback taken, embedding PNG into PDF: {}", file);
            BufferedImage buf = rasterizePlot(plot);
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            ImageIO.write(buf, "png", baos);
            writePngBytesToPdf(file.toPath(), buf.getWidth(), buf.getHeight(), baos.toByteArray());
        } catch (Exception ex) {
            throw new PlotException(Messages.get("plot.export.pdf_save_failed", ex.getMessage()), ex);
        }
    }

    /** 尝试 SVG→PDF 矢量转码；不可用或失败返回 false。 */
    private static boolean tryVectorPdf(SvgPlot plot, File file) {
        try {
            Class<?> tcClass = Class.forName("org.apache.batik.transcoder.pdf.PDFTranscoder");
            Object tc = tcClass.getDeclaredConstructor().newInstance();
            Class<?> inClass = Class.forName("org.apache.batik.transcoder.TranscoderInput");
            Class<?> outClass = Class.forName("org.apache.batik.transcoder.TranscoderOutput");
            java.io.OutputStream os = new java.io.FileOutputStream(file);
            try {
                Object input = inClass.getConstructor(java.io.Reader.class)
                        .newInstance(new java.io.StringReader(plot.toSvgString()));
                Object output = outClass.getConstructor(java.io.OutputStream.class).newInstance(os);
                tcClass.getMethod("transcode", inClass, outClass).invoke(tc, input, output);
                return file.length() > 100;
            } finally {
                os.close();
            }
        } catch (Throwable t) {
            // Surface the real cause (missing PDFTranscoder class, reflective failure, I/O).
            // Previously swallowed with zero logging — §1 silent failure.
            log.warn("Vector PDF transcode failed; deleting partial file and returning false (caller will fall back)", t);
            if (file.exists()) {
                //noinspection ResultOfMethodCallIgnored
                file.delete();
            }
            return false;
        }
    }

    public static void writePngBytesToPdf(Path path, int w, int h, byte[] png) throws IOException {
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        try (PDDocument doc = new PDDocument()) {
            // LOOP5：页面尺寸按 96dpi 逻辑英寸（PDF 点 = 像素×72/96）。
            // 曾直接 PDRectangle(w,h)——像素数当点数，800×600 图变成 ~11×8 英寸（72dpi 印刷发虚）。
            float pageW = (float) (w * 72.0 / 96.0);
            float pageH = (float) (h * 72.0 / 96.0);
            PDPage page = new PDPage(new PDRectangle(pageW, pageH));
            doc.addPage(page);
            PDImageXObject img = PDImageXObject.createFromByteArray(doc, png, "chart");
            try (PDPageContentStream cs = new PDPageContentStream(doc, page)) {
                cs.drawImage(img, 0, 0, pageW, pageH);
            }
            doc.save(path.toFile());
        }
    }

    public static void applyChartProperties(
            ChartConfig cfg,
            List<SeriesData> series,
            String title,
            String subtitle,
            String xlabel,
            String ylabel,
            List<String> seriesNames) {
        cfg.title = title;
        cfg.subtitle = subtitle;
        cfg.xlabel = xlabel;
        cfg.ylabel = ylabel;
        if (seriesNames != null) {
            for (int i = 0; i < seriesNames.size() && i < series.size(); i++) {
                String nn = seriesNames.get(i);
                series.get(i).name = nn != null ? nn : "";
            }
        }
    }
}
