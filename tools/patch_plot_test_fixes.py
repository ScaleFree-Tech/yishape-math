#!/usr/bin/env python3
"""Batik-safe violin fill + test fixes."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def patch_violin_batik():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "        String violinFill = hexAlpha(strokeColor, 0.6);",
        "",
    )
    text = text.replace(
        ".fill(violinFill).stroke(strokeColor)",
        ".fill(strokeColor).fillOpacity(0.6).stroke(strokeColor)",
    )
    old = """
    /** 将 hex 色值加上透明度的 SVG 表示（返回 rgba 格式） */
    private String hexAlpha(String hex, double alpha) {
        if (hex == null) hex = "#5470c6";
        int r = Integer.parseInt(hex.substring(1, 3), 16);
        int g = Integer.parseInt(hex.substring(3, 5), 16);
        int b = Integer.parseInt(hex.substring(5, 7), 16);
        return String.format("rgba(%d,%d,%d,%.2f)", r, g, b, alpha);
    }"""
    if old in text:
        text = text.replace(old, "", 1)
    path.write_text(text, encoding="utf-8")
    print("patched violin batik fill")


def patch_all_chart_throws():
    path = ROOT / "src/test/java/com/yishape/lab/math/plot/svg/AllChartTypesSvgTest.java"
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r"(\s+void test\w+\(\))\s*\{",
        r"\1 throws Exception {",
        text,
    )
    path.write_text(text, encoding="utf-8")
    print("patched AllChartTypesSvgTest throws")


def patch_hist_test():
    path = ROOT / "src/test/java/com/yishape/lab/math/plot/svg/SvgPlotConfigCoverageTest.java"
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        ".hist(Linalg.vector(data), true, 18)",
        ".hist(Linalg.vector(data), true, new com.yishape.lab.math.plot.PlotStyle(), 18)",
    )
    path.write_text(text, encoding="utf-8")
    print("patched hist fitting test")


if __name__ == "__main__":
    patch_violin_batik()
    patch_all_chart_throws()
    patch_hist_test()
