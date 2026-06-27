#!/usr/bin/env python3
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgCartesianRenderer.java"
text = path.read_text(encoding="utf-8")
text = text.replace("rangeX(dataList)", "rangeX(dataList, config)")
text = text.replace("rangeY(dataList, 0)", "rangeY(dataList, 0, config)")
text = text.replace("rangeY(dataList, 1)", "rangeY(dataList, 1, config)")
text = text.replace(
    "    private double[] rangeX(List<SeriesData> data) {",
    "    private double[] rangeX(List<SeriesData> data, ChartConfig config) {",
    1,
)
text = text.replace(
    "    private double[] rangeY(List<SeriesData> data, int yAxisIndex) {",
    "    private double[] rangeY(List<SeriesData> data, int yAxisIndex, ChartConfig config) {",
    1,
)
path.write_text(text, encoding="utf-8")
print("fixed rangeX/rangeY config param")
