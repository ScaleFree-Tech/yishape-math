#!/usr/bin/env python3
"""Convert remaining saveAsSvg calls in AllChartTypesSvgTest to saveAudit."""
from pathlib import Path
import re

path = Path(__file__).resolve().parents[1] / "src/test/java/com/yishape/lab/math/plot/svg/AllChartTypesSvgTest.java"
text = path.read_text(encoding="utf-8")

text = re.sub(
    r"(\s+)(Plots\.ofSvg\([^;]+\))\s*\.saveAsSvg\(OUTPUT_DIR \+ \"/([^\"]+)\"\);",
    r'\1saveAudit(\2, "\3");',
    text,
)
text = re.sub(
    r"(\s+)(Plots\.ofSvg\([^;]+\)(?:\s*\.\s*[\w]+\([^)]*\))+)\s*\n\s*\.saveAsSvg\(OUTPUT_DIR \+ \"/([^\"]+)\"\);",
    r'\1saveAudit(\2, "\3");',
    text,
)

# add throws Exception to test methods that call saveAudit but lack it
lines = text.splitlines()
out = []
for i, line in enumerate(lines):
    out.append(line)
    if re.match(r"\s+void test\w+\(\)\s*\{", line) and "throws" not in line:
        if i + 1 < len(lines) and "saveAudit" in "".join(lines[i:i+15]):
            out[-1] = line.replace("() {", "() throws Exception {")

path.write_text("\n".join(out) + "\n", encoding="utf-8")
print("converted AllChartTypesSvgTest")
