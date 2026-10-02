package com.yishape.lab.math.plot.swing;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.figure.SvgPlotFigureSupport;
import com.yishape.lab.math.plot.svg.SvgPlot;
import com.yishape.lab.util.Messages;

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
import javax.swing.SwingWorker;
import javax.swing.filechooser.FileNameExtensionFilter;

import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Cursor;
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
import java.util.concurrent.atomic.AtomicLong;

/**
 * {@link SvgPlot#show()} 的交互图窗（纯 Swing，不依赖 JavaFX）。
 * <p>2026-10-02：Batik 栅格化与文件导出移出 EDT（{@link SwingWorker}），
 * 大图不再冻结 UI；连续刷新按序号丢弃过期结果。</p>
 */
public final class SvgPlotFigureWindow {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(SvgPlotFigureWindow.class);

    private static final int TOOLBAR_HEIGHT = 40;

    private SvgPlotFigureWindow() {}

    /**
     * 在非 headless 环境下打开图窗；已调度时返回 {@code true}。
     */
    public static boolean tryOpen(SvgPlot plot) {
        if (plot == null || GraphicsEnvironment.isHeadless()) {
            return false;
        }
        try {
            SwingUtilities.invokeLater(() -> openOnEdt(plot));
            return true;
        } catch (Exception ex) {
            log.warn("tryOpen failed: {}", ex.toString());
            return false;
        }
    }

    public static void open(SvgPlot plot) {
        if (plot == null || GraphicsEnvironment.isHeadless()) {
            return;
        }
        SwingUtilities.invokeLater(() -> openOnEdt(plot));
    }

    private static void openOnEdt(SvgPlot plot) {
        JFrame frame = new JFrame(SvgPlotFigureSupport.windowTitle());
        frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);

        JLabel preview = new JLabel();
        preview.setHorizontalAlignment(JLabel.CENTER);
        JScrollPane scroll = new JScrollPane(preview);
        // 刷新序号：后台完成时若已有更新的请求，丢弃过期结果
        AtomicLong refreshSeq = new AtomicLong();
        Runnable refresh = () -> refreshPreviewAsync(plot, preview, frame, refreshSeq);

        JPanel toolbar = buildToolBar(plot, frame, refresh);
        frame.add(toolbar, BorderLayout.NORTH);
        frame.add(scroll, BorderLayout.CENTER);

        refresh.run();
        frame.pack();
        frame.setMinimumSize(new Dimension(
                Math.max(320, plot.getWidth()),
                Math.max(240, plot.getHeight() + TOOLBAR_HEIGHT)));
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
    }

    /** 后台光栅化预览；仅最新一次请求的结果会被应用到 EDT。 */
    private static void refreshPreviewAsync(SvgPlot plot, JLabel preview, Component parent,
                                            AtomicLong seq) {
        long my = seq.incrementAndGet();
        preview.setCursor(Cursor.getPredefinedCursor(Cursor.WAIT_CURSOR));
        new SwingWorker<BufferedImage, Void>() {
            @Override
            protected BufferedImage doInBackground() throws Exception {
                return SvgPlotFigureSupport.rasterizePlot(plot);
            }

            @Override
            protected void done() {
                preview.setCursor(Cursor.getDefaultCursor());
                if (my != seq.get()) {
                    return; // 已有更新的刷新请求
                }
                try {
                    BufferedImage buf = get();
                    preview.setIcon(new ImageIcon(buf));
                    preview.setText(null);
                } catch (Exception ex) {
                    preview.setIcon(null);
                    preview.setText(Messages.get("plot.figure.preview_failed"));
                    if (log.isWarnEnabled()) {
                        log.warn("Preview rasterization failed: {}", ex.toString());
                    }
                    // 内联错误提示，避免每次刷新弹模态框（对话框风暴）
                }
            }
        }.execute();
    }

    private static JPanel buildToolBar(SvgPlot plot, JFrame frame, Runnable refresh) {
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 4));
        bar.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));

        JMenuBar exportBar = new JMenuBar();
        JMenu export = new JMenu(Messages.get("plot.figure.export"));
        JMenuItem png = new JMenuItem(Messages.get("plot.figure.export_png"));
        png.addActionListener(e -> chooseAndExportAsync(plot, frame, "png"));
        JMenuItem svg = new JMenuItem(Messages.get("plot.figure.export_svg"));
        svg.addActionListener(e -> chooseAndExportAsync(plot, frame, "svg"));
        JMenuItem pdf = new JMenuItem(Messages.get("plot.figure.export_pdf"));
        pdf.addActionListener(e -> chooseAndExportAsync(plot, frame, "pdf"));
        export.add(png);
        export.add(svg);
        export.add(pdf);
        exportBar.add(export);
        bar.add(exportBar);

        bar.add(new JLabel(Messages.get("plot.figure.theme")));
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

        JButton props = new JButton(Messages.get("plot.figure.properties"));
        props.addActionListener(e -> openPropertiesDialog(plot, frame, refresh));
        bar.add(props);

        return bar;
    }

    /** 文件选择在 EDT；实际写盘/栅格化在后台。 */
    private static void chooseAndExportAsync(SvgPlot plot, Component parent, String kind) {
        JFileChooser ch = new JFileChooser();
        switch (kind) {
            case "png" -> {
                ch.setDialogTitle(Messages.get("plot.figure.export_dialog_png"));
                ch.setFileFilter(new FileNameExtensionFilter("PNG", "png"));
            }
            case "svg" -> {
                ch.setDialogTitle(Messages.get("plot.figure.export_dialog_svg"));
                ch.setFileFilter(new FileNameExtensionFilter("SVG", "svg"));
            }
            case "pdf" -> {
                ch.setDialogTitle(Messages.get("plot.figure.export_dialog_pdf"));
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
        // 自动补全扩展名
        if (!f.getName().toLowerCase().endsWith("." + kind)) {
            f = new File(f.getParentFile(), f.getName() + "." + kind);
        }
        final File target = f;
        parent.setCursor(Cursor.getPredefinedCursor(Cursor.WAIT_CURSOR));
        new SwingWorker<Void, Void>() {
            @Override
            protected Void doInBackground() throws Exception {
                switch (kind) {
                    case "png" -> SvgPlotFigureSupport.exportPng(plot, target);
                    case "svg" -> SvgPlotFigureSupport.exportSvg(plot, target);
                    case "pdf" -> SvgPlotFigureSupport.exportPdf(plot, target);
                    default -> { }
                }
                return null;
            }

            @Override
            protected void done() {
                parent.setCursor(Cursor.getDefaultCursor());
                try {
                    get();
                } catch (Exception ex) {
                    Throwable cause = ex.getCause() != null ? ex.getCause() : ex;
                    String msg = cause instanceof PlotException pe
                            ? pe.getMessage() : cause.toString();
                    JOptionPane.showMessageDialog(parent, msg,
                            Messages.get("plot.figure.export_failed"),
                            JOptionPane.ERROR_MESSAGE);
                }
            }
        }.execute();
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
        c.gridx = 0; c.gridy = row; grid.add(new JLabel(Messages.get("plot.figure.label_title")), c);
        c.gridx = 1; grid.add(tfTitle, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel(Messages.get("plot.figure.label_subtitle")), c);
        c.gridx = 1; grid.add(tfSub, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel(Messages.get("plot.figure.label_x")), c);
        c.gridx = 1; grid.add(tfX, c); row++;
        c.gridx = 0; c.gridy = row; grid.add(new JLabel(Messages.get("plot.figure.label_y")), c);
        c.gridx = 1; grid.add(tfY, c); row++;

        List<JTextField> seriesFields = new ArrayList<>();
        if (!series.isEmpty()) {
            JPanel seriesPanel = new JPanel(new GridBagLayout());
            GridBagConstraints sc = new GridBagConstraints();
            sc.gridwidth = 2;
            sc.fill = GridBagConstraints.HORIZONTAL;
            sc.insets = new Insets(2, 0, 2, 0);
            sc.gridy = 0;
            seriesPanel.add(new JLabel(Messages.get("plot.figure.label_series_names")), sc);
            int sy = 1;
            for (SeriesData s : series) {
                sc.gridy = sy++;
                JTextField tf = new JTextField(s.name != null ? s.name : "", 24);
                seriesFields.add(tf);
                seriesPanel.add(tf, sc);
            }
            c.gridx = 0; c.gridy = row; grid.add(new JLabel(Messages.get("plot.figure.label_legend")), c);
            c.gridx = 1;
            JScrollPane sp = new JScrollPane(seriesPanel);
            sp.setPreferredSize(new Dimension(320, Math.min(220, 40 + series.size() * 32)));
            grid.add(sp, c);
        }

        int result = JOptionPane.showConfirmDialog(
                owner, grid, Messages.get("plot.figure.properties_title"),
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
