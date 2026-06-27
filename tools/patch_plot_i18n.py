#!/usr/bin/env python3
"""Add plot i18n keys and replace hardcoded user-visible strings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I18N_EN = ROOT / "src/main/resources/i18n/Messages.properties"
I18N_ZH = ROOT / "src/main/resources/i18n/Messages_zh.properties"

NEW_EN = """
plot.subplots.min_size=subplots: rows and cols must be at least 1
plot.subplots.call_first=Call subplots(rows, cols) first
plot.pairplot.empty_matrix=pairplot: data matrix cannot be empty
plot.parallel.categories_null=categories and values cannot be null
plot.parallel.category_count_mismatch=Number of categories must match matrix column count
plot.export.html_failed=Failed to save HTML: {0}
plot.export.png_failed=Failed to save PNG: {0}
plot.export.png_encode_failed=Failed to encode PNG: {0}
plot.export.pdf_unsupported=SvgPlot does not support PDF export; use saveAsSvg() for vector output and convert separately.
plot.export.png_save_failed=Failed to save PNG: {0}
plot.export.pdf_save_failed=Failed to save PDF: {0}
plot.backend.instantiate_failed=Cannot instantiate {0} plot backend (yishape-plot-ext): {1}
plot.backend.missing_ext=Plot backend {0} requires optional library yishape-plot-ext (Maven: com.yishape.lab:yishape-plot-ext). Add plot-ext to classpath, or use PlotProvider.Svg / Plots.ofSvg().
plot.renderer.subplots.no_grid_data=Subplots requires subplotSeries data
plot.default_title.regplot=Regression plot
plot.figure.window_title=YiShape Math Plots
plot.figure.preview_failed=Preview rasterization failed (you can still use Export → SVG for vector output)
plot.figure.preview_title=SVG Preview
plot.figure.export=Export
plot.figure.export_png=PNG (raster, chart size)…
plot.figure.export_svg=SVG (vector)…
plot.figure.export_pdf=PDF (raster, chart size)…
plot.figure.theme=Theme:
plot.figure.properties=Title / Axes / Legend
plot.figure.export_dialog_png=Export PNG
plot.figure.export_dialog_svg=Export SVG
plot.figure.export_dialog_pdf=Export PDF
plot.figure.export_failed=Export failed
plot.figure.label_title=Title
plot.figure.label_subtitle=Subtitle
plot.figure.label_x=X axis
plot.figure.label_y=Y axis
plot.figure.label_legend=Legend
plot.figure.label_series_names=Series names (legend)
plot.figure.properties_title=Chart properties — title, axis labels, and legend text
"""

NEW_ZH = """
plot.subplots.min_size=subplots: 行列数须至少为 1
plot.subplots.call_first=请先调用 subplots(rows, cols)
plot.pairplot.empty_matrix=pairplot: 数据矩阵不能为空
plot.parallel.categories_null=categories 与 values 不能为 null
plot.parallel.category_count_mismatch=类别数量必须与矩阵列数一致
plot.export.html_failed=HTML 保存失败: {0}
plot.export.png_failed=PNG 保存失败: {0}
plot.export.png_encode_failed=PNG 编码失败: {0}
plot.export.pdf_unsupported=SvgPlot 暂不支持 PDF 导出；请使用 saveAsSvg() 获得矢量图后再转换。
plot.export.png_save_failed=保存 PNG 失败: {0}
plot.export.pdf_save_failed=保存 PDF 失败: {0}
plot.backend.instantiate_failed=无法实例化 {0} 绘图后端（yishape-plot-ext）: {1}
plot.backend.missing_ext=绘图后端 {0} 需要可选库 yishape-plot-ext（Maven 坐标 com.yishape.lab:yishape-plot-ext）。请将 plot-ext 及其传递依赖加入 classpath，或使用 PlotProvider.Svg / Plots.ofSvg()。
plot.renderer.subplots.no_grid_data=子图网格需要 subplotSeries 数据
plot.default_title.regplot=回归图
plot.figure.window_title=YiShape Math 图表
plot.figure.preview_failed=预览栅格化失败（仍可使用「导出 → SVG」保存矢量图）
plot.figure.preview_title=SVG 预览
plot.figure.export=导出
plot.figure.export_png=PNG（栅格，与图幅同尺寸）…
plot.figure.export_svg=SVG（矢量）…
plot.figure.export_pdf=PDF（栅格，与图幅同尺寸）…
plot.figure.theme=主题:
plot.figure.properties=标题 / 轴 / 图例
plot.figure.export_dialog_png=导出 PNG
plot.figure.export_dialog_svg=导出 SVG
plot.figure.export_dialog_pdf=导出 PDF
plot.figure.export_failed=导出失败
plot.figure.label_title=标题
plot.figure.label_subtitle=副标题
plot.figure.label_x=X 轴
plot.figure.label_y=Y 轴
plot.figure.label_legend=图例
plot.figure.label_series_names=序列名称（图例）
plot.figure.properties_title=图表属性 — 标题、坐标轴标签与图例文字
"""


def append_i18n(path: Path, block: str):
    text = path.read_text(encoding="utf-8")
    for line in block.strip().splitlines():
        key = line.split("=", 1)[0]
        if f"{key}=" in text:
            continue
        text = text.rstrip() + "\n" + line + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"updated {path.name}")


def patch_svg_plot():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
    text = path.read_text(encoding="utf-8")
    if "import com.yishape.lab.util.Messages;" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.LegendPositions;",
            "import com.yishape.lab.math.plot.LegendPositions;\nimport com.yishape.lab.util.Messages;",
            1,
        )
    replacements = [
        (
            'throw new RuntimeException("SVG保存失败: " + e.getMessage(), e);',
            'throw new PlotException(Messages.get("plot.save_failed", e.getMessage()), e);',
        ),
        (
            '"SVG暂不支持此图表类型: " + currentChartType + "</text>\\n</svg>\\n";',
            'escapeXmlText(Messages.get("plot.unsupported_chart", currentChartType)) + "</text>\\n</svg>\\n";',
        ),
        (
            'throw new PlotException("categories 与 values 不能为 null");',
            'throw new PlotException(Messages.get("plot.parallel.categories_null"));',
        ),
        (
            'throw new PlotException("类别数量必须与矩阵列数一致");',
            'throw new PlotException(Messages.get("plot.parallel.category_count_mismatch"));',
        ),
        (
            'throw new PlotException("subplots: 行列数须至少为 1");',
            'throw new PlotException(Messages.get("plot.subplots.min_size"));',
        ),
        (
            'throw new PlotException("请先调用 subplots(rows, cols)");',
            'throw new PlotException(Messages.get("plot.subplots.call_first"));',
        ),
        (
            'throw new PlotException("subplot(row,col) 越界");',
            'throw new PlotException(Messages.get("plot.subplot_out_of_bounds", row, col));',
        ),
        (
            'throw new PlotException("pairplot: 数据矩阵不能为空");',
            'throw new PlotException(Messages.get("plot.pairplot.empty_matrix"));',
        ),
        (
            'throw new PlotException("jointplot: x 与 y 不能为 null");',
            'throw new PlotException(Messages.get("plot.data_null", "jointplot x/y"));',
        ),
        (
            'throw new PlotException("jointplot: x 与 y 长度须相同");',
            'throw new PlotException(Messages.get("plot.vector_length_mismatch", x.length(), y.length()));',
        ),
        (
            'throw new PlotException("HTML 保存失败: " + e.getMessage(), e);',
            'throw new PlotException(Messages.get("plot.export.html_failed", e.getMessage()), e);',
        ),
        (
            'throw new PlotException("PNG 保存失败: " + e.getMessage(), e);',
            'throw new PlotException(Messages.get("plot.export.png_failed", e.getMessage()), e);',
        ),
        (
            'throw new PlotException("PNG 编码失败: " + e.getMessage(), e);',
            'throw new PlotException(Messages.get("plot.export.png_encode_failed", e.getMessage()), e);',
        ),
        (
            '"SvgPlot 暂不支持 PDF 导出；请使用 saveAsSvg() 获得矢量图后再转换。");',
            'Messages.get("plot.export.pdf_unsupported"));',
        ),
        (
            'title("回归图");',
            'title(Messages.get("plot.default_title.regplot"));',
        ),
    ]
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"SvgPlot anchor missing: {old[:60]}")
        text = text.replace(old, new, 1)
    if "private static String escapeXmlText" not in text:
        insert = """
    private static String escapeXmlText(String raw) {
        if (raw == null) {
            return "";
        }
        return raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

"""
        text = text.replace("    private String placeholderSvg() {", insert + "    private String placeholderSvg() {", 1)
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlot.java")


def patch_subplots_renderer():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
    text = path.read_text(encoding="utf-8")
    old = 'svg.text(50, 50, "Subplots requires subplotSeries data")'
    new = 'svg.text(50, 50, Messages.get("plot.renderer.subplots.no_grid_data"))'
    if old not in text:
        raise SystemExit("SvgSubplotsRenderer anchor missing")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched SvgSubplotsRenderer.java")


def patch_plot_factory():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/PlotFactory.java"
    text = path.read_text(encoding="utf-8")
    if "import com.yishape.lab.util.Messages;" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.svg.SvgPlot;",
            "import com.yishape.lab.math.plot.svg.SvgPlot;\nimport com.yishape.lab.util.Messages;",
            1,
        )
    text = text.replace(
        '"无法实例化 " + label + " 绘图后端（yishape-plot-ext）: " + e.getMessage(), e);',
        'Messages.get("plot.backend.instantiate_failed", label, e.getMessage()), e);',
    )
    old_missing = """        return new PlotException(
                "绘图后端 "
                        + backend
                        + " 需要可选库 yishape-plot-ext（Maven 坐标 com.yishape.lab:yishape-plot-ext）。"
                        + "请将 plot-ext 及其传递依赖加入 classpath，或使用 PlotProvider.Svg / Plots.ofSvg()。",
                cause);"""
    new_missing = """        return new PlotException(Messages.get("plot.backend.missing_ext", backend), cause);"""
    if old_missing not in text:
        raise SystemExit("PlotFactory missing_ext anchor missing")
    text = text.replace(old_missing, new_missing, 1)
    path.write_text(text, encoding="utf-8")
    print("patched PlotFactory.java")


def patch_figure_support():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/figure/SvgPlotFigureSupport.java"
    text = path.read_text(encoding="utf-8")
    if "import com.yishape.lab.util.Messages;" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.PlotException;",
            "import com.yishape.lab.math.plot.PlotException;\nimport com.yishape.lab.util.Messages;",
            1,
        )
    text = text.replace(
        'public static final String WINDOW_TITLE = "YiShape Math Plots";',
        'public static String windowTitle() { return Messages.get("plot.figure.window_title"); }',
    )
    text = text.replace(
        'throw new PlotException("保存 PNG 失败: " + ex.getMessage(), ex);',
        'throw new PlotException(Messages.get("plot.export.png_save_failed", ex.getMessage()), ex);',
    )
    text = text.replace(
        'throw new PlotException("保存 PDF 失败: " + ex.getMessage(), ex);',
        'throw new PlotException(Messages.get("plot.export.pdf_save_failed", ex.getMessage()), ex);',
    )
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlotFigureSupport.java")


def patch_figure_window():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/swing/SvgPlotFigureWindow.java"
    text = path.read_text(encoding="utf-8")
    if "import com.yishape.lab.util.Messages;" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.svg.SvgPlot;",
            "import com.yishape.lab.math.plot.svg.SvgPlot;\nimport com.yishape.lab.util.Messages;",
            1,
        )
    replacements = [
        ("SvgPlotFigureSupport.WINDOW_TITLE", "SvgPlotFigureSupport.windowTitle()"),
        ('preview.setText("预览栅格化失败（仍可使用「导出 → SVG」保存矢量图）");', 'preview.setText(Messages.get("plot.figure.preview_failed"));'),
        ('"SVG 预览"', 'Messages.get("plot.figure.preview_title")'),
        ('JMenu export = new JMenu("导出");', 'JMenu export = new JMenu(Messages.get("plot.figure.export"));'),
        ('JMenuItem png = new JMenuItem("PNG（栅格，与图幅同尺寸）…");', 'JMenuItem png = new JMenuItem(Messages.get("plot.figure.export_png"));'),
        ('JMenuItem svg = new JMenuItem("SVG（矢量）…");', 'JMenuItem svg = new JMenuItem(Messages.get("plot.figure.export_svg"));'),
        ('JMenuItem pdf = new JMenuItem("PDF（栅格，与图幅同尺寸）…");', 'JMenuItem pdf = new JMenuItem(Messages.get("plot.figure.export_pdf"));'),
        ('bar.add(new JLabel("主题:"));', 'bar.add(new JLabel(Messages.get("plot.figure.theme")));'),
        ('JButton props = new JButton("标题 / 轴 / 图例");', 'JButton props = new JButton(Messages.get("plot.figure.properties"));'),
        ('ch.setDialogTitle("导出 PNG");', 'ch.setDialogTitle(Messages.get("plot.figure.export_dialog_png"));'),
        ('ch.setDialogTitle("导出 SVG");', 'ch.setDialogTitle(Messages.get("plot.figure.export_dialog_svg"));'),
        ('ch.setDialogTitle("导出 PDF");', 'ch.setDialogTitle(Messages.get("plot.figure.export_dialog_pdf"));'),
        ('JOptionPane.showMessageDialog(parent, ex.getMessage(), "导出失败", JOptionPane.ERROR_MESSAGE);',
         'JOptionPane.showMessageDialog(parent, ex.getMessage(), Messages.get("plot.figure.export_failed"), JOptionPane.ERROR_MESSAGE);'),
        ('grid.add(new JLabel("标题"), c);', 'grid.add(new JLabel(Messages.get("plot.figure.label_title")), c);'),
        ('grid.add(new JLabel("副标题"), c);', 'grid.add(new JLabel(Messages.get("plot.figure.label_subtitle")), c);'),
        ('grid.add(new JLabel("X 轴"), c);', 'grid.add(new JLabel(Messages.get("plot.figure.label_x")), c);'),
        ('grid.add(new JLabel("Y 轴"), c);', 'grid.add(new JLabel(Messages.get("plot.figure.label_y")), c);'),
        ('seriesPanel.add(new JLabel("序列名称（图例）"), sc);', 'seriesPanel.add(new JLabel(Messages.get("plot.figure.label_series_names")), sc);'),
        ('grid.add(new JLabel("图例"), c);', 'grid.add(new JLabel(Messages.get("plot.figure.label_legend")), c);'),
        ('owner, grid, "图表属性 — 标题、坐标轴标签与图例文字",',
         'owner, grid, Messages.get("plot.figure.properties_title"),'),
    ]
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"SvgPlotFigureWindow anchor missing: {old[:50]}")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlotFigureWindow.java")


if __name__ == "__main__":
    append_i18n(I18N_EN, NEW_EN)
    append_i18n(I18N_ZH, NEW_ZH)
    patch_svg_plot()
    patch_subplots_renderer()
    patch_plot_factory()
    patch_figure_support()
    patch_figure_window()
