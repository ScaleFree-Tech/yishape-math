#!/usr/bin/env python3
"""Fix pie label assignment in SvgPlot overloads."""
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
text = path.read_text(encoding="utf-8")
old = """    @Override public IPlot pie(IVector x, List<String> labels, PlotStyle style) {
        return pie(x);
    }
    @Override public IPlot pie(IVector x, List<String> labels, String styleString) {
        return pie(x);
    }"""
new = """    @Override public IPlot pie(IVector x, List<String> labels, PlotStyle style) {
        pie(x);
        applyPieLabels(labels);
        return this;
    }
    @Override public IPlot pie(IVector x, List<String> labels, String styleString) {
        pie(x);
        applyPieLabels(labels);
        return this;
    }

    private void applyPieLabels(List<String> labels) {
        if (labels == null || seriesList.isEmpty()) {
            return;
        }
        seriesList.get(0).labels = new ArrayList<>(labels);
    }"""
if old not in text:
    raise SystemExit("pie labels anchor missing")
path.write_text(text.replace(old, new, 1), encoding="utf-8")
print("patched pie labels")
