from pathlib import Path
SP = Path("src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java")
SUB = Path("src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java")

def patch_plot():
    text = SP.read_text(encoding="utf-8")
    marker = 'holder.extraData.put("marginal", marginal != null ? marginal.name().toLowerCase() : "hist");'
    if "putKdeMarginals(holder" not in text:
        text = text.replace(marker, marker + """
        if (marginal == JointplotMarginal.KDE) {
            putKdeMarginals(holder, xArr, yArr);
        }""", 1)
    if "void putKdeMarginals" not in text:
        helper = """
    private static void putKdeMarginals(SeriesData holder, double[] xArr, double[] yArr) {
        IVector<Double> xv = Linalg.vector(xArr);
        IVector<Double> yv = Linalg.vector(yArr);
        IVector<Double>[] xPair = PlotKde.toVectors(PlotKde.evaluate(xv, 0, 128));
        IVector<Double>[] yPair = PlotKde.toVectors(PlotKde.evaluate(yv, 0, 128));
        holder.extraData.put("kdeXGrid", xPair[0].toArray());
        holder.extraData.put("kdeXDensity", xPair[1].toArray());
        holder.extraData.put("kdeYGrid", yPair[0].toArray());
        holder.extraData.put("kdeYDensity", yPair[1].toArray());
    }

"""
        anchor = "    @Override public IPlot jointplot(IVector x, IVector y, JointplotMarginal marginal) {"
        text = text.replace(anchor, helper + anchor, 1)
    SP.write_text(text, encoding="utf-8", newline="\n")
    print("SvgPlot ok")

def patch_sub():
    text = SUB.read_text(encoding="utf-8")
    old = """        syn.extraData.put("marginal", series.extraData.getOrDefault("marginal", "hist"));
        SvgJointplotRenderer jr = new SvgJointplotRenderer();"""
    new = """        syn.extraData.put("marginal", series.extraData.getOrDefault("marginal", "hist"));
        for (String kdeKey : new String[] { "kdeXGrid", "kdeXDensity", "kdeYGrid", "kdeYDensity" }) {
            if (series.extraData.containsKey(kdeKey)) {
                syn.extraData.put(kdeKey, series.extraData.get(kdeKey));
            }
        }
        SvgJointplotRenderer jr = new SvgJointplotRenderer();"""
    if "kdeXGrid" not in text.split("renderJointplotDelegate")[1][:900]:
        if old not in text:
            raise SystemExit("sub anchor missing")
        text = text.replace(old, new, 1)
        SUB.write_text(text, encoding="utf-8", newline="\n")
    print("Subplots ok")

patch_plot()
patch_sub()
