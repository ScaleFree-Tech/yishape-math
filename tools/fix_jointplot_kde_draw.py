from pathlib import Path
JR = Path("src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgJointplotRenderer.java")
text = JR.read_text(encoding="utf-8")
if "drawMarginalKdeFromArrays" in text:
    print("already kde methods")
    raise SystemExit(0)
# Replace broken useKde block (128-bin rects) with KDE path drawing via precomputed/extra arrays
start = text.index("        if (useKde) {")
end = text.index("        } else {", start)
kde_block = r'''        if (useKde) {
            drawMarginalKdeFromArrays(series, "kdeXGrid", "kdeXDensity", true,
                scatterX, scatterY, scatterW, scatterH, marginalSize, xMinP, xMaxP, xRangeP, pad, jointColor);
            drawMarginalKdeFromArrays(series, "kdeYGrid", "kdeYDensity", false,
                scatterX, scatterY, scatterW, scatterH, marginalSize, yMinP, yMaxP, yRangeP, pad, jointColor);
        } else {'''
text = text[:start] + kde_block + text[end + len("        } else {"):]
imports = "import com.yishape.lab.math.linalg.IVector;\nimport com.yishape.lab.math.linalg.Linalg;\n"
if "import com.yishape.lab.math.linalg.Linalg" not in text:
    text = text.replace("import com.yishape.lab.math.plot.ChartConfig;\n", imports + "import com.yishape.lab.math.plot.ChartConfig;\n", 1)
methods = r'''
    private void drawMarginalKdeFromArrays(SeriesData series, String gridKey, String densityKey, boolean horizontal,
            double scatterX, double scatterY, double scatterW, double scatterH, double marginalSize,
            double axisMinP, double axisMaxP, double axisRangeP, double pad, String color) {
        double[] grid = series.extraData != null ? (double[]) series.extraData.get(gridKey) : null;
        double[] density = series.extraData != null ? (double[]) series.extraData.get(densityKey) : null;
        if (grid == null || density == null || grid.length < 2 || grid.length != density.length) {
            return;
        }
        IVector<Double> dVec = Linalg.vector(density);
        double maxD = dVec.maxValue();
        if (maxD <= 0 || !Double.isFinite(maxD)) {
            maxD = 1;
        }
        StringBuilder path = new StringBuilder();
        if (horizontal) {
            double margBarH = marginalSize - 10;
            double histBaselineY = scatterY + scatterH + 5;
            double plotW = scatterW - 2 * pad;
            path.append(String.format("M %.2f %.2f", scatterX + pad, histBaselineY));
            for (int k = 0; k < grid.length; k++) {
                double t = (grid[k] - axisMinP) / axisRangeP;
                if (t < 0 || t > 1) continue;
                double px = scatterX + pad + t * plotW;
                double h = density[k] / maxD * margBarH;
                path.append(String.format(" L %.2f %.2f", px, histBaselineY - h));
            }
            path.append(String.format(" L %.2f %.2f Z", scatterX + scatterW - pad, histBaselineY));
        } else {
            double margBarW = marginalSize - 10;
            double histBaselineX = scatterX + scatterW + 5;
            double plotH = scatterH - 2 * pad;
            path.append(String.format("M %.2f %.2f", histBaselineX, scatterY + scatterH - pad));
            for (int k = 0; k < grid.length; k++) {
                double t = (axisMaxP - grid[k]) / axisRangeP;
                if (t < 0 || t > 1) continue;
                double py = scatterY + pad + t * plotH;
                double w = density[k] / maxD * margBarW;
                path.append(String.format(" L %.2f %.2f", histBaselineX + w, py));
            }
            path.append(String.format(" L %.2f %.2f Z", histBaselineX, scatterY + pad));
        }
        svg.path(path.toString()).fill(color).fillOpacity(0.55).stroke(color).strokeWidth(1.2).done();
    }

'''
text = text.replace("    private double min(double[] arr) {", methods + "    private double min(double[] arr) {", 1)
JR.write_text(text, encoding="utf-8", newline="\n")
print("fixed kde marginals")
