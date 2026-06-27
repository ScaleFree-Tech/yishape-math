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
            SwingUtilities.invokeLater(() -> openOnEdt(plot));
            return true;
        } catch (Exception ex) {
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
            preview.setText(Messages.get("plot.figure.preview_failed"));
            JOptionPane.showMessageDialog(
                    parent,
                    ex.getMessage() != null ? ex.getMessage() : ex.toString(),
                    Messages.get("plot.figure.preview_title"),
                    JOptionPane.WARNING_MESSAGE);
        }
    }

    private static JPanel buildToolBar(SvgPlot plot, JFrame frame, Runnable refresh) {
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 4));
        bar.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));

        JMenuBar exportBar = new JMenuBar();
        JMenu export = new JMenu(Messages.get("plot.figure.export"));
        JMenuItem png = new JMenuItem(Messages.get("plot.figure.export_png"));
        png.addActionListener(e -> chooseAndExport(plot, frame, "png"));
        JMenuItem svg = new JMenuItem(Messages.get("plot.figure.export_svg"));
        svg.addActionListener(e -> chooseAndExport(plot, frame, "svg"));
        JMenuItem pdf = new JMenuItem(Messages.get("plot.figure.export_pdf"));
        pdf.addActionListener(e -> chooseAndExport(plot, frame, "pdf"));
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

    private static void chooseAndExport(SvgPlot plot, Component parent, String kind) {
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
        try {
            switch (kind) {
                case "png" -> SvgPlotFigureSupport.exportPng(plot, f);
                case "svg" -> SvgPlotFigureSupport.exportSvg(plot, f);
                case "pdf" -> SvgPlotFigureSupport.exportPdf(plot, f);
                default -> { }
            }
        } catch (PlotException ex) {
            JOptionPane.showMessageDialog(parent, ex.getMessage(), Messages.get("plot.figure.export_failed"), JOptionPane.ERROR_MESSAGE);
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
