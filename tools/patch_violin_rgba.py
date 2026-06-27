#!/usr/bin/env python3
"""Use fill-opacity instead of rgba() for Batik PNG rasterization."""
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"
text = path.read_text(encoding="utf-8")
text = text.replace(
    '        String violinFill = hexAlpha(colorPalette[0], 0.6);',
    '        String violinColor = colorPalette[0];',
    1,
)
text = text.replace(
    '        svg.path(pathD.toString()).fill(violinFill).stroke(colorPalette[0]).strokeWidth(1.5).done();',
    '        svg.path(pathD.toString()).fill(violinColor).fillOpacity(0.6).stroke(violinColor).strokeWidth(1.5).done();',
    1,
)
old_method = """
    /** 将 hex 色值加上透明度的 SVG 表示（返回 rgba 格式） */
    private String hexAlpha(String hex, double alpha) {
        if (hex == null) hex = "#5470c6";
        int r = Integer.parseInt(hex.substring(1, 3), 16);
        int g = Integer.parseInt(hex.substring(3, 5), 16);
        int b = Integer.parseInt(hex.substring(5, 7), 16);
        return String.format("rgba(%d,%d,%d,%.2f)", r, g, b, alpha);
    }"""
if old_method in text:
    text = text.replace(old_method, "", 1)
path.write_text(text, encoding="utf-8")
print("patched SvgViolinRenderer")
