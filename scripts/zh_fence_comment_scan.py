#!/usr/bin/env python3
"""ZH java-fence comment purity scan.

Usage:
    python scripts/zh_fence_comment_scan.py [--self-test] PATH [PATH ...]

Scans markdown ``java`` fences for ``//`` comment segments that contain no
Han — i.e. English prose left in a Chinese document's code example. Each hit
is classified into the known false-positive classes (not leaks) or
``english-prose`` (a real leak that needs a Chinese comment):

- ``url``                 a URL / link target
- ``value-literal``       a bracketed or bare numeric value list (``[6.0, 8.0]``)
                          or a standalone boolean literal list (``true``, ``false``)
- ``math-notation``       math symbols / LP notation (``minimize 2x1 + 3x2``,
                          ``f(x) = Σ x_i²``, ``x1 ≥ 0``)
- ``commented-out-code``  commented-out statement (``solver.setFoo();``)
- ``english-prose``       English prose — a purity violation

stdout = findings as ``file:line: classification: comment-segment`` plus a
summary. Exit 0 when there are no ``english-prose`` hits, 1 otherwise, 2 on
usage errors.

Semantics promoted from target/doc-probe/zh_fence_scan.py (batch-0
acceptance). Fence scanning uses the canonical rule in scripts/doc_fences.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doc_fences  # noqa: E402

HAN = re.compile(r"[一-鿿]")
COMMENT = re.compile(r"//(.*)$")

URL_RE = re.compile(r"https?://|www\.|mailto:", re.I)
VALUE_RE = re.compile(
    r"^\s*\[[\s\d.,+-]+\]\s*$"
    r"|^\s*[\d.]+(?:\s*[,;]\s*[\d.]+)*\s*$"
    r"|^\s*(?:true|false)(?:\s*[,;]\s*(?:true|false))*\s*$"
)
MATH_SYMBOL = re.compile(r"[=≥≤∈∉Σ²³∫±×÷√∞]")
MATH_WORD = re.compile(
    r"\b(minimize|maximize|subject to|argmin|argmax|s\.?t\.?)\b", re.I
)
MATH_SHAPE = re.compile(r"\w+\s*[+*/]\s*\w+|\w+\s*[=≥≤]\s*\w+")
CODE_SHAPE = re.compile(r";\s*$|^\s*[\w.]+\([^)]*\)\s*;?\s*$")


def classify_comment(seg: str) -> str:
    """Classify a Han-free java-fence comment segment (see module docstring)."""
    seg = seg.strip()
    if not seg:
        return "value-literal"  # empty — never a leak; bucket with harmless
    if URL_RE.search(seg):
        return "url"
    if VALUE_RE.match(seg):
        return "value-literal"
    if MATH_SYMBOL.search(seg) or MATH_WORD.search(seg) or MATH_SHAPE.search(seg):
        return "math-notation"
    if CODE_SHAPE.search(seg):
        return "commented-out-code"
    return "english-prose"


def iter_md_files(paths) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out.extend(sorted(path.rglob("*.md")))
        else:
            raise FileNotFoundError(p)
    seen, uniq = set(), []
    for f in out:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            uniq.append(f)
    return uniq


def scan_paths(paths) -> tuple[list[str], dict[str, int]]:
    """-> (finding lines, classification counts)."""
    findings: list[str] = []
    counts = {
        "url": 0, "value-literal": 0, "math-notation": 0,
        "commented-out-code": 0, "english-prose": 0,
    }
    for file in iter_md_files(paths):
        text = file.read_text(encoding="utf-8")
        for fence in doc_fences.scan(text.splitlines()):
            if not fence.is_java:
                continue
            # body line numbers: open_idx is 0-based, body starts at open_idx+1
            for offset, line in enumerate(fence.body):
                lineno = fence.open_idx + 2 + offset
                m = COMMENT.search(line)
                if not m:
                    continue
                seg = m.group(1)
                if HAN.search(seg):
                    continue  # has Han -> already Chinese, fine
                if not seg.strip():
                    continue
                tag = classify_comment(seg)
                counts[tag] += 1
                findings.append(
                    f"{file.as_posix()}:{lineno}: {tag}: {seg.strip()}"
                )
    return findings, counts


def run_self_tests() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    failures = 0

    def check(name, cond, detail=""):
        nonlocal failures
        if cond:
            print(f"PASS  {name}")
        else:
            failures += 1
            print(f"FAIL  {name}: {detail}")

    # 1) LP objective is math notation, not English prose
    check("lp objective math-notation",
          classify_comment("minimize 2x1 + 3x2") == "math-notation")
    # 2) LP constraints with >= are math notation
    check("lp constraint math-notation",
          classify_comment("subject to x1 + x2 = 5, x1 ≥ 0, x2 ≥ 0")
          == "math-notation")
    # 3) formula with Greek/superscript is math notation
    check("formula math-notation",
          classify_comment("f(x) = Σ x_i²") == "math-notation")
    # 4) commented-out statement is commented-out-code
    check("commented-out-code",
          classify_comment("solver.setAllVariablesInteger();")
          == "commented-out-code")
    # 5) bracketed numeric list is a value literal
    check("value-literal bracket",
          classify_comment("[6.0, 8.0]") == "value-literal")
    # 6) bare number list is a value literal
    check("value-literal numbers",
          classify_comment("1, 2, 3") == "value-literal")
    # 7) URL is url
    check("url",
          classify_comment("see https://example.com/docs for details") == "url")
    # 8) actual English prose is the leak class
    check("english-prose leak",
          classify_comment("Create vectors via the facade")
          == "english-prose")
    # 9) Han-bearing comment is skipped (already Chinese)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "zh.md"
        p.write_text("```java\n// 创建向量（推荐用 Linalg）\nint x = 1;\n```\n",
                     encoding="utf-8")
        findings, counts = scan_paths([p])
        check("han comment skipped by scan",
              not findings and sum(counts.values()) == 0, findings)
    # 10) empty comment is harmless
    check("empty comment harmless",
          classify_comment("   ") == "value-literal")
    # 11) statement without semicolon but with call shape is code
    check("call-shape commented-out-code",
          classify_comment("solver.solve()") == "commented-out-code")
    # 12) math shape without symbols (x1 + x2) is math notation
    check("math shape math-notation",
          classify_comment("x1 + x2") == "math-notation")
    # 13) standalone boolean literals are value literals (expected-output
    #     annotations, same class as numeric value lists)
    check("value-literal boolean",
          classify_comment("false") == "value-literal"
          and classify_comment("true, false") == "value-literal")

    print("self-test failures:", failures)
    return 1 if failures else 0


def main(argv=None) -> int:
    # Windows consoles are often GBK; findings include Σ/²/≥ (proven scratch
    # did the same). Replace rather than crash so a scan always finishes.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="markdown files or directories to scan")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if not args.paths:
        print("usage: zh_fence_comment_scan.py PATH [PATH ...] (or --self-test)")
        return 2
    try:
        findings, counts = scan_paths(args.paths)
    except (OSError, UnicodeDecodeError, FileNotFoundError) as e:
        print(f"usage error: {e}")
        return 2
    for line in findings:
        print(line)
    print(
        "summary url={url} value-literal={value-literal} math-notation={math-notation} "
        "commented-out-code={commented-out-code} english-prose={english-prose}".format(
            **counts
        )
    )
    return 1 if counts["english-prose"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
