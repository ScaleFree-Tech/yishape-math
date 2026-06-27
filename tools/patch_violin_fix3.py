#!/usr/bin/env python3
"""Complete renderViolinShape and dedupe single-path KDE."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"


def git_fill_block():
    raw = subprocess.check_output(
        ["git", "show", "HEAD:src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    start = raw.find("        // Violin fill")
    end = raw.find("        appendAxisTitleLabels(config);", start)
    block = raw[start:end]
    return (
        block.replace("colorPalette[0]", "strokeColor")
        .replace("kdeMin", "yMin")
        .replace("kdeMax", "yMax")
    )


def main():
    t = path.read_text(encoding="utf-8")
    fill = git_fill_block()

    # Remove shadowing redeclare inside renderViolinShape
    t = t.replace(
        "        double yMin = min - 3 * bandwidth, yMax = max + 3 * bandwidth;\n",
        "",
        1,
    )

    # Insert fill/box before renderViolinShape closing brace
    needle = "            py[i] = dataToY(config, y, yMin, yMax);\n        }\n\n    }"
    if needle not in t:
        raise SystemExit("kde loop end not found")
    t = t.replace(needle, "            py[i] = dataToY(config, y, yMin, yMax);\n        }\n\n" + fill + "\n    }", 1)

    # Slim single-path: drop duplicate KDE loop before chartWidth
    dup_start = t.find("        double min = sorted[0], max = sorted[sorted.length - 1];")
    chart_start = t.find("        double chartWidth = config.width - config.paddingLeft - config.paddingRight;", dup_start)
    if dup_start < 0 or chart_start < 0:
        raise SystemExit("single path markers missing")

    slim = """        double min = sorted[0], max = sorted[sorted.length - 1];
        double std = calculateStd(sorted);
        double q1 = quantileLinear(sorted, 0.25), q3 = quantileLinear(sorted, 0.75);
        double iqr = q3 - q1;
        double bandwidth = 1.06 * Math.min(std, iqr / 1.34) * Math.pow(series.y.length(), -0.2);
        if (bandwidth <= 0 || Double.isNaN(bandwidth)) bandwidth = (max - min) / 30;
        double kdeMin = min - 3 * bandwidth, kdeMax = max + 3 * bandwidth;

"""
    old_block = t[dup_start:chart_start]
    if "double[] kdeValues" in old_block:
        t = t[:dup_start] + slim + t[chart_start:]

    path.write_text(t, encoding="utf-8")
    print("completed SvgViolinRenderer fix")


if __name__ == "__main__":
    main()
