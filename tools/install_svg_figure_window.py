#!/usr/bin/env python3
"""Install SvgPlot figure window into yishape-math (UTF-8 without BOM)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "src/main/java/com/yishape/lab/math/plot"

SUPPORT = MAIN / "figure/SvgPlotFigureSupport.java"
WINDOW = MAIN / "swing/SvgPlotFigureWindow.java"
SVGPLOT = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
POM = ROOT / "pom.xml"

SUPPORT.parent.mkdir(parents=True, exist_ok=True)
WINDOW.parent.mkdir(parents=True, exist_ok=True)

SUPPORT.write_text(
    """package com.yishape.lab.math.plot.figure;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotException;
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

    public static final String WINDOW_TITLE = "YiShape Math Plots";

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
            throw new PlotException("保存 PNG 失败: " + ex.getMessage(), ex);
        }
    }

    public static void exportSvg(SvgPlot plot, File file) {
        plot.saveAsSvg(file.getPath());
    }

    public static void exportPdf(SvgPlot plot, File file) {
        try {
            BufferedImage buf = rasterizePlot(plot);
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            ImageIO.write(buf, "png", baos);
            writePngBytesToPdf(file.toPath(), buf.getWidth(), buf.getHeight(), baos.toByteArray());
        } catch (Exception ex) {
            throw new PlotException("保存 PDF 失败: " + ex.getMessage(), ex);
        }
    }

    public static void writePngBytesToPdf(Path path, int w, int h, byte[] png) throws IOException {
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        try (PDDocument doc = new PDDocument()) {
            PDPage page = new PDPage(new PDRectangle((float) w, (float) h));
            doc.addPage(page);
            PDImageXObject img = PDImageXObject.createFromByteArray(doc, png, "chart");
            try (PDPageContentStream cs = new PDPageContentStream(doc, page)) {
                cs.drawImage(img, 0, 0, w, h);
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
""",
    encoding="utf-8",
    newline="\n",
)

WINDOW.write_text(
    """package com.yishape.lab.math.plot.swing;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.figure.SvgPlotFigureSupport;
import com.yishape.lab.math.plot.svg.SvgPlot;

import javax.swing.BorderFactory;
import javax.swing.ImageIcon;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JMenu;
import javax.swing.JMenuBar;
import javax.swing.JMenuItem;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.filechooser.FileNameExtensionFilter;

import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.GraphicsEnvironment;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * {@link SvgPlot#show()} 的交互图窗（纯 Swing，不依赖 JavaFX）。
 * Batik 栅格化预览；支持主题切换、标题/轴/图例编辑与 PNG/SVG/PDF 导出。
 */
public final class SvgPlotFigureWindow {

    private static final int TOOLBAR_HEIGHT = 40;

    private SvgPlotFigureWindow() {}

    /**
     * 在非 headless 环境下打开图窗；已调度或已显示时返回 {@code true}。
     */
    public static boolean tryOpen(SvgPlot plot) {
        if (plot == null || GraphicsEnvironment.isHeadless()) {
            return false;
        }
        try {
            SwingUtilities.invokeAndWait(() -> openOnEdt(plot));
            return true;
        } catch (Exception ex) {
            try {
                SwingUtilities.invokeLater(() -> openOnEdt(plot));
                return true;
            } catch (Exception ignored) {
                return false;
            }
        }
    }

    public static void open(SvgPlot plot) {
        if (plot == null || GraphicsEnvironment.isHeadless()) {
            return;
        }
        SwingUtilities.invokeLater(() -> openOnEdt(plot));
    }

    private static void openOnEdt(SvgPlot plot) {
        JFrame frame = new JFrame(SvgPlotFigureSupport.WINDOW_TITLE);
        frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);

        JLabel preview = new JLabel();
        preview.setHorizontalAlignment(JLabel.CENTER);
        JScrollPane scroll = new JScrollPane(preview);
        Runnable refresh = () -> refreshPreview(plot, preview, frame);

        JPanel toolbar = buildToolBar(plot, frame, refresh);
        frame.add(toolbar, BorderLayout.NORTH);
        frame.add(scroll, BorderLayout.CENTER);

        refresh.run();
        frame.setSize(plot.getWidth(), plot.getHeight() + TOOLBAR_HEIGHT);
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
    }

    private static void refreshPreview(SvgPlot plot, JLabel preview, Component parent) {
        try {
            BufferedImage buf = SvgPlotFigureSupport.rasterizePlot(plot);
            preview.setIcon(new ImageIcon(buf));
            preview.setText(null);
        } catch (Exception ex) {
            preview.setIcon(null);
            preview.setText("预览栅格化失败（仍可使用「导出 → SVG」保存矢量图）");
            JOptionPane.showMessageDialog(
                    parent,
                    ex.getMessage() != null ? ex.getMessage() : ex.toString(),
                    "SVG 预览",
                    JOptionPane.WARNING_MESSAGE);
        }
    }

    private static JPanel buildToolBar(SvgPlot plot, JFrame frame, Runnable refresh) {
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 4));
        bar.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));

        JMenuBar exportBar = new JMenuBar();
        JMenu export = new JMenu("导出");
        JMenuItem png = new JMenuItem("PNG（栅格，与图幅同尺寸）…");
        png.addActionListener(e -> chooseAndExport(plot, frame, "png"));
        JMenuItem svg = new JMenuItem("SVG（矢量）…");
        svg.addActionListener(e -> chooseAndExport(plot, frame, "svg"));
        JMenuItem pdf = new JMenuItem("PDF（栅格，与图幅同尺寸）…");
        pdf.addActionListener(e -> chooseAndExport(plot, frame, "pdf"));
        export.add(png);
        export.add(svg);
        export.add(pdf);
        exportBar.add(export);
        bar.add(exportBar);

        bar.add(new JLabel("主题:"));
        JComboBox<String> themeBox = new JComboBox<>(
                ThemeManager.getRegisteredThemeNames().toArray(new String[0]));
        themeBox.setSelectedItem(plot.getTheme());
        themeBox.addActionListener(e -> {
            Object sel = themeBox.getSelectedItem();
            if (sel instanceof String n && !n.isBlank()) {
                plot.theme(n);
                refresh.run();
            }
        });
        bar.add(themeBox);

        JButton props = new JButton("标题 / 轴 / 图例");
        props.addActionListener(e -> openPropertiesDialog(plot, frame, refresh));
        bar.add(props);

        return bar;
    }

    private static void chooseAndExport(SvgPlot plot, Component parent, String kind) {
        JFileChooser ch = new JFileChooser();
        switch (kind) {
            case "png" -> {
                ch.setDialogTitle("导出 PNG");
                ch.setFileFilter(new FileNameExtensionFilter("PNG", "png"));
            }
            case "svg" -> {
                ch.setDialogTitle("导出 SVG");
                ch.setFileFilter(new FileNameExtensionFilter("SVG", "svg"));
            }
            case "pdf" -> {
                ch.setDialogTitle("导出 PDF");
                ch.setFileFilter(new FileNameExtensionFilter("PDF", "pdf"));
            }
            default -> {
                return;
            }
        }
        if (ch.showSaveDialog(parent) != JFileChooser.APPROVE_OPTION) {
            return;
        }
        File f = ch.getSelectedFile();
        if (f == null) {
            return;
        }
        try {
            switch (kind) {
                case "png" -> SvgPlotFigureSupport.exportPng(plot, f);
                case "svg" -> SvgPlotFigureSupport.exportSvg(plot, f);
                case "pdf" -> SvgPlotFigureSupport.exportPdf(plot, f);
                default -> { }
            }
        } catch (PlotException ex) {
            JOptionPane.showMessageDialog(parent, ex.getMessage(), "导出失败", JOptionPane.ERROR_MESSAGE);
        }
    }

    private static void openPropertiesDialog(SvgPlot plot, JFrame owner, Runnable refresh) {
        ChartConfig cfg = plot.getChartConfig();
        List<SeriesData> series = plot.mutableSeriesListForFigureUi();

        JPanel grid = new JPanel(new GridBagLayout());
        grid.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        GridBagConstraints c = new GridBagConstraints();
        c.anchor = GridBagConstraints.WEST;
        c.fill = GridBagConstraints.HORIZONTAL;
        c.insets = new Insets(4, 4, 4, 4);

        JTextField tfTitle = new JTextField(cfg.title, 24);
        JTextField tfSub = new JTextField(cfg.subtitle != null ? cfg.subtitle : "", 24);
        JTextField tfX = new JTextField(cfg.xlabel, 24);
        JTextField tfY = new JTextField(cfg.ylabel, 24);

        int row = 0;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel("标题"), c);
        c.gridx = 1; grid.add(tfTitle, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel("副标题"), c);
        c.gridx = 1; grid.add(tfSub, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel("X 轴"), c);
        c.gridx = 1; grid.add(tfX, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel("Y 轴"), c);
        c.gridx = 1; grid.add(tfY, c); row++;

        List<JTextField> seriesFields = new ArrayList<>();
        if (!series.isEmpty()) {
            JPanel seriesPanel = new JPanel(new GridBagLayout());
            GridBagConstraints sc = new GridBagConstraints();
            sc.gridwidth = 2;
            sc.fill = GridBagConstraints.HORIZONTAL;
            sc.insets = new Insets(2, 0, 2, 0);
            sc.gridy = 0;
            seriesPanel.add(new JLabel("序列名称（图例）"), sc);
            int sy = 1;
            for (SeriesData s : series) {
                sc.gridy = sy++;
                JTextField tf = new JTextField(s.name != null ? s.name : "", 24);
                seriesFields.add(tf);
                seriesPanel.add(tf, sc);
            }
            c.gridx = 0; c.gridy = row; grid.add(new JLabel("图例"), c);
            c.gridx = 1;
            JScrollPane sp = new JScrollPane(seriesPanel);
            sp.setPreferredSize(new Dimension(320, Math.min(220, 40 + series.size() * 32)));
            grid.add(sp, c);
        }

        int result = JOptionPane.showConfirmDialog(
                owner, grid, "图表属性 — 标题、坐标轴标签与图例文字",
                JOptionPane.OK_CANCEL_OPTION, JOptionPane.PLAIN_MESSAGE);
        if (result != JOptionPane.OK_OPTION) {
            return;
        }
        List<String> names = new ArrayList<>(seriesFields.size());
        for (JTextField tf : seriesFields) {
            names.add(tf.getText());
        }
        SvgPlotFigureSupport.applyChartProperties(
                cfg, series, tfTitle.getText(), tfSub.getText(), tfX.getText(), tfY.getText(), names);
        refresh.run();
    }
}
""",
    encoding="utf-8",
    newline="\n",
)

# Update SvgPlot.show()
svg_text = SVGPLOT.read_text(encoding="utf-8")
svg_text = svg_text.replace(
    "import com.yishape.lab.math.plot.PlotFigureBridge;",
    "import com.yishape.lab.math.plot.swing.SvgPlotFigureWindow;",
)
svg_text = svg_text.replace(
    "        if (PlotFigureBridge.tryOpenFigure(this)) {\n            return this;\n        }",
    "        if (SvgPlotFigureWindow.tryOpen(this)) {\n            return this;\n        }",
)
SVGPLOT.write_text(svg_text, encoding="utf-8", newline="\n")

# Add pom dependencies
pom = POM.read_text(encoding="utf-8")
deps = """
        <!-- Batik: SVG rasterization for SvgPlotFigureWindow preview/export -->
        <dependency>
            <groupId>org.apache.xmlgraphics</groupId>
            <artifactId>batik-transcoder</artifactId>
            <version>1.17</version>
        </dependency>
        <dependency>
            <groupId>org.apache.xmlgraphics</groupId>
            <artifactId>batik-codec</artifactId>
            <version>1.17</version>
        </dependency>
        <!-- PDFBox: PDF export from figure window -->
        <dependency>
            <groupId>org.apache.pdfbox</groupId>
            <artifactId>pdfbox</artifactId>
            <version>3.0.4</version>
        </dependency>
"""
if "batik-transcoder" not in pom:
    pom = pom.replace(
        "        <!-- SLF4J API",
        deps + "\n        <!-- SLF4J API",
    )
    POM.write_text(pom, encoding="utf-8", newline="\n")

print("installed:", SUPPORT, WINDOW)
