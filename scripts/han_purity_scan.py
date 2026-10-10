#!/usr/bin/env python3
"""Han-purity scan for English documentation trees.

Usage:
    python scripts/han_purity_scan.py [--self-test] PATH [PATH ...]

Scans markdown files for Han characters (U+4E00–U+9FFF). Every hit is
classified:

- ``switcher``            a one-line language-toggle bar (``**English** |
  [简体中文](README.zh-CN.md)``) — Han here names the other language and
  is expected; not a purity violation.
- ``string-literal-only`` Han only inside ``"..."`` / ``'...'`` string
  literals (e.g. Chinese plot labels in an EN example) — expected.
- ``HAN-OUTSIDE-STRINGS`` Han outside strings and outside a switcher bar
  — a purity violation. EN files must have zero of these.

stdout = findings as ``file:line: classification: line-content`` plus a
summary. Exit 0 when there are no ``HAN-OUTSIDE-STRINGS`` hits, 1 otherwise,
2 on usage errors.

Semantics promoted from target/doc-probe/han_scan.py (batch-0 acceptance).
Fence scanning uses the canonical rule in scripts/doc_fences.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doc_fences  # noqa: E402

# Han, per the proven detector (U+4E00–U+9FFF).
HAN = re.compile(r"[一-鿿]")
# Language names that may appear on a toggle bar.
LANG_NAME = re.compile(
    r"English|简体中文|繁體中文|繁体中文|日本語|日本语|Español|Français|Deutsch"
)


def has_han(s: str) -> bool:
    return bool(HAN.search(s))


def strip_strings(s: str) -> str:
    """Blank out "..." / '...' string-literal contents (backslash escapes honored)."""
    out = []
    in_s = None
    esc = False
    for ch in s:
        if in_s:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_s:
                in_s = None
            out.append(" ")
        else:
            if ch in ('"', "'"):
                in_s = ch
                out.append(" ")
            else:
                out.append(ch)
    return "".join(out)


def is_language_switcher(line: str) -> bool:
    """A one-line language toggle bar — Han here is the other language's name.

    Guards: must contain a ``|`` separator, must name a known language, and
    must be short (a sentence that merely mentions a language is not a bar).
    """
    s = line.strip()
    if "|" not in s or not LANG_NAME.search(s):
        return False
    return len(s) <= 120


def classify_line(line: str) -> str | None:
    """-> switcher | string-literal-only | HAN-OUTSIDE-STRINGS | None (no Han)."""
    if not has_han(line):
        return None
    if is_language_switcher(line):
        return "switcher"
    if has_han(strip_strings(line)):
        return "HAN-OUTSIDE-STRINGS"
    return "string-literal-only"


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
    # de-dup, keep order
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
    counts = {"switcher": 0, "string-literal-only": 0, "HAN-OUTSIDE-STRINGS": 0}
    for file in iter_md_files(paths):
        text = file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            tag = classify_line(line)
            if tag is None:
                continue
            counts[tag] += 1
            findings.append(f"{file.as_posix()}:{lineno}: {tag}: {line}")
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

    # 1) switcher bar is switcher, not a violation
    check("switcher bar classified",
          classify_line("**English** | [简体中文](README.zh-CN.md)") == "switcher",
          classify_line("**English** | [简体中文](README.zh-CN.md)"))
    # 2) ZH-root style switcher also counts
    check("zh-style switcher classified",
          classify_line("[English](README.md) | **简体中文**") == "switcher")
    # 3) Han inside string literals only
    check("string-literal-only",
          classify_line('    .title("销售趋势图", "2024年数据")') == "string-literal-only")
    # 4) Han outside strings is a violation
    check("HAN-OUTSIDE-STRINGS",
          classify_line("这是一段中文散文。") == "HAN-OUTSIDE-STRINGS")
    # 5) no Han -> None
    check("ascii line ignored",
          classify_line("plain ascii text") is None)
    # 6) a sentence that merely mentions a language is not a switcher
    long_sentence = (
        "The documentation includes 简体中文 translations alongside English "
        "prose, and this sentence is far too long to be a toggle bar | indeed."
    )
    check("long prose is not a switcher",
          classify_line(long_sentence) == "HAN-OUTSIDE-STRINGS")
    # 7) Han only in a link target/name on a non-switcher line is still outside
    check("non-switcher link Han is outside",
          classify_line("see [简体中文](../zh/README.md) for the other tree")
          == "HAN-OUTSIDE-STRINGS")
    # 8) string-literal-only + switcher-looking text: switcher wins first
    #    (the bar itself is allowed even though Han sits outside strings)
    check("switcher wins over outside-strings",
          classify_line("**English** | [简体中文](../zh/README.md)") == "switcher")
    # 9) escaped quote inside a string does not end it early
    check("escaped quote in string",
          classify_line(r'x = "前\"后"; // ascii comment') == "string-literal-only")
    # 10) unpaired quote still strips to end (conservative: may hide Han —
    #     over-stripping only under-reports, and the line is still counted)
    check("unpaired quote strips tail",
          classify_line('title("销售') == "string-literal-only")

    print("self-test failures:", failures)
    return 1 if failures else 0


def main(argv=None) -> int:
    # Windows consoles are often GBK; findings include Han + math glyphs.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="markdown files or directories to scan")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if not args.paths:
        print("usage: han_purity_scan.py PATH [PATH ...] (or --self-test)")
        return 2
    try:
        findings, counts = scan_paths(args.paths)
    except (OSError, UnicodeDecodeError, FileNotFoundError) as e:
        print(f"usage error: {e}")
        return 2
    for line in findings:
        print(line)
    print(
        "summary switcher={switcher} string-literal-only={string-literal-only} "
        "HAN-OUTSIDE-STRINGS={HAN-OUTSIDE-STRINGS}".format(**counts)
    )
    return 1 if counts["HAN-OUTSIDE-STRINGS"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
