from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SP = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"

s = SP.read_text(encoding="utf-8")

field_old = "    private List<String> pendingFacetColumnNames;\n"
field_new = (
    "    private List<String> pendingFacetColumnNames;\n"
    "    private double[] pendingPairplotColMin;\n"
    "    private double[] pendingPairplotColMax;\n"
)
if field_old not in s:
    raise SystemExit("field anchor missing")
s = s.replace(field_old, field_new, 1)

abandon_old = "        pendingFacetLayout = null;\n        pendingFacetColumnNames = null;\n"
abandon_new = (
    "        pendingFacetLayout = null;\n"
    "        pendingFacetColumnNames = null;\n"
    "        pendingPairplotColMin = null;\n"
    "        pendingPairplotColMax = null;\n"
)
if abandon_old not in s:
    raise SystemExit("abandon anchor missing")
s = s.replace(abandon_old, abandon_new, 1)

finalize_old = (
    "            if (pendingFacetColumnNames != null) {\n"
    "                holder.extraData.put(\"columnNames\", new ArrayList<>(pendingFacetColumnNames));\n"
    "            }\n"
    "        }\n"
    "        pendingFacetLayout = null;\n"
    "        pendingFacetColumnNames = null;\n"
)
finalize_new = (
    "            if (pendingFacetColumnNames != null) {\n"
    "                holder.extraData.put(\"columnNames\", new ArrayList<>(pendingFacetColumnNames));\n"
    "            }\n"
    "            if (pendingPairplotColMin != null) {\n"
    "                holder.extraData.put(\"pairplotColMin\", pendingPairplotColMin);\n"
    "                holder.extraData.put(\"pairplotColMax\", pendingPairplotColMax);\n"
    "            }\n"
    "        }\n"
    "        pendingFacetLayout = null;\n"
    "        pendingFacetColumnNames = null;\n"
    "        pendingPairplotColMin = null;\n"
    "        pendingPairplotColMax = null;\n"
)
if finalize_old not in s:
    raise SystemExit("finalize anchor missing")
s = s.replace(finalize_old, finalize_new, 1)

pairplot_anchor = (
    "        PairplotDiagonal d = diagonal != null ? diagonal : PairplotDiagonal.KDE;\n"
    "        for (int i = 0; i < p; i++) {\n"
)
pairplot_insert = (
    "        PairplotDiagonal d = diagonal != null ? diagonal : PairplotDiagonal.KDE;\n"
    "        pendingPairplotColMin = new double[p];\n"
    "        pendingPairplotColMax = new double[p];\n"
    "        for (int j = 0; j < p; j++) {\n"
    "            IVector<Double> colRange = matrixColumnForPairplot(data, j);\n"
    "            pendingPairplotColMin[j] = colRange.minValue();\n"
    "            pendingPairplotColMax[j] = colRange.maxValue();\n"
    "            if (pendingPairplotColMax[j] - pendingPairplotColMin[j] == 0) {\n"
    "                pendingPairplotColMax[j] = pendingPairplotColMin[j] + 1;\n"
    "            }\n"
    "        }\n"
    "        for (int i = 0; i < p; i++) {\n"
)
if pairplot_anchor not in s:
    raise SystemExit("pairplot anchor missing")
s = s.replace(pairplot_anchor, pairplot_insert, 1)

SP.write_text(s, encoding="utf-8")
print("step2 ok")
