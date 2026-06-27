#!/usr/bin/env python3
"""Fix subplots finalize, cartesian empty cells, and sankey ribbon geometry."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_svg_plot():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
    text = path.read_text(encoding="utf-8")
    old = """        boolean any = false;
        for (SeriesData s : facetCells) {
            if (s != null) {
                any = true;
                break;
            }
        }
        if (!any) return;
        List<SeriesData> cellList"""
    new = """        List<SeriesData> cellList"""
    if old not in text:
        raise SystemExit(f"SvgPlot patch anchor missing in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched SvgPlot.java")


def patch_subplots_renderer():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
    text = path.read_text(encoding="utf-8")
    old = """            IVector<Double> xs = sub.x;
            IVector<Double> ys = sub.y;
            if (xs == null || ys == null) continue;

            int n = Math.min(xs.length(), ys.length());"""
    new = """            if (sub == null) {
                svg.rect(x, y, cellW, cellH).fill("none").stroke(axisColor)
                   .strokeWidth(0.5).strokeDasharray("3,2").done();
                continue;
            }
            IVector<Double> xs = sub.x;
            IVector<Double> ys = sub.y;
            if (xs == null || ys == null) {
                svg.rect(x, y, cellW, cellH).fill("none").stroke(axisColor)
                   .strokeWidth(0.5).strokeDasharray("3,2").done();
                continue;
            }

            int n = Math.min(xs.length(), ys.length());"""
    if old not in text:
        raise SystemExit(f"SvgSubplotsRenderer patch anchor missing in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched SvgSubplotsRenderer.java")


def patch_sankey_renderer():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSankeyRenderer.java"
    text = path.read_text(encoding="utf-8")
    old = """        Map<String, double[]> outCursor = new HashMap<>();
        Map<String, double[]> inCursor = new HashMap<>();
        for (int i = 0; i < n; i++) {
            outCursor.put("n" + i, new double[] { nodeTop[i] });
            inCursor.put("n" + i, new double[] { nodeTop[i] });
        }

        for (double[] lg : linkGeom) {
            int s = (int) lg[0];
            int t = (int) lg[1];
            double v = lg[2];
            double[] oc = outCursor.get("n" + s);
            double[] ic = inCursor.get("n" + t);
            double y0a = oc[0];
            double y1a = oc[0] + v;
            oc[0] = y1a;
            double y0b = ic[0];
            double y1b = ic[0] + v;
            ic[0] = y1b;

            double xs = nodeX[s];
            double xt = nodeX[t];
            double dx = Math.max(48, (xt - xs) * 0.42);
            String color = colorPalette[s % colorPalette.length];
            String d = String.format(Locale.US,
                "M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f L %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z",
                xs, y0a, xs + dx, y0a, xt - dx, y0b, xt, y0b,
                xt, y1b, xt - dx, y1b, xs + dx, y1a, xs, y1a);
            svg.path(d).fill(color).fillOpacity(0.38).stroke("none").done();
        }"""
    new = """        Map<String, double[]> outCursor = new HashMap<>();
        Map<String, double[]> inCursor = new HashMap<>();
        for (int i = 0; i < n; i++) {
            outCursor.put("n" + i, new double[] { nodeTop[i] });
            inCursor.put("n" + i, new double[] { nodeTop[i] });
        }

        for (double[] lg : linkGeom) {
            int s = (int) lg[0];
            int t = (int) lg[1];
            double v = lg[2];
            double srcH = nodeBot[s] - nodeTop[s];
            double tgtH = nodeBot[t] - nodeTop[t];
            double srcBand = outSum[s] > 1e-9 ? v / outSum[s] * srcH : v;
            double tgtBand = inSum[t] > 1e-9 ? v / inSum[t] * tgtH : v;

            double[] oc = outCursor.get("n" + s);
            double[] ic = inCursor.get("n" + t);
            double y0a = oc[0];
            double y1a = y0a + srcBand;
            oc[0] = y1a;
            double y0b = ic[0];
            double y1b = y0b + tgtBand;
            ic[0] = y1b;

            double xs = nodeX[s];
            double xt = nodeX[t];
            double span = Math.abs(xt - xs);
            double dx = Math.min(36, Math.max(8, span * 0.28));
            String color = colorPalette[s % colorPalette.length];
            String d = String.format(Locale.US,
                "M %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f L %.2f %.2f C %.2f %.2f %.2f %.2f %.2f %.2f Z",
                xs, y0a, xs + dx, y0a, xt - dx, y0b, xt, y0b,
                xt, y1b, xt - dx, y1b, xs + dx, y1a, xs, y1a);
            svg.path(d).fill(color).fillOpacity(0.42).stroke("none").done();
        }"""
    if old not in text:
        raise SystemExit(f"SvgSankeyRenderer patch anchor missing in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched SvgSankeyRenderer.java")


def patch_gitignore():
    path = ROOT / ".gitignore"
    text = path.read_text(encoding="utf-8")
    if "plot-visual-audit/" not in text:
        text = text.rstrip() + "\nplot-visual-audit/\n"
        path.write_text(text, encoding="utf-8")
        print("patched .gitignore")


if __name__ == "__main__":
    patch_svg_plot()
    patch_subplots_renderer()
    patch_sankey_renderer()
    patch_gitignore()
