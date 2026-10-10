#!/usr/bin/env python3
"""Check the unified doc template (design §2) on bilingual tree docs.

Required per file (§6 结构完整): language switcher line, Table of Contents,
Quick Start, See Also. Language comes from the path: any `zh` path segment
means Chinese headings, else English. Exit 0 = all pass, 1 = findings,
2 = usage error. House style matches scripts/check_doc_links.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SWITCHER = {
    "en": re.compile(r"^\*\*English\*\*\s*\|\s*\[简体中文\]\([^)]+\)\s*$", re.M),
    "zh": re.compile(r"^\[English\]\([^)]+\)\s*\|\s*\*\*简体中文\*\*\s*$", re.M),
}
HEADINGS = {
    "en": [
        ("Table of Contents", re.compile(r"^##\s+Table of Contents\s*$", re.M)),
        ("Quick Start", re.compile(r"^##\s+Quick Start\s*$", re.M)),
        ("See Also", re.compile(r"^##\s+See Also\s*$", re.M)),
    ],
    "zh": [
        ("目录", re.compile(r"^##\s+目录\s*$", re.M)),
        ("快速上手", re.compile(r"^##\s+快速上手\s*$", re.M)),
        ("相关文档", re.compile(r"^##\s+相关文档\s*$", re.M)),
    ],
}


def lang_of(path: Path) -> str:
    return "zh" if "zh" in path.as_posix().split("/") else "en"


def check_file(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    lang = lang_of(path)
    problems = []
    if not SWITCHER[lang].search(src):
        problems.append(f"{path}: missing or wrong-language switcher line")
    for name, pat in HEADINGS[lang]:
        if not pat.search(src):
            problems.append(f"{path}: missing '## {name}'")
    return problems


def iter_md(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.md")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(raw)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="markdown files or directories")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.paths:
        print("usage: check_doc_template.py PATH [PATH ...]", file=sys.stderr)
        return 2
    try:
        files = iter_md(args.paths)
    except FileNotFoundError as e:
        print(f"error: not found: {e.args[0]}", file=sys.stderr)
        return 2
    problems: list[str] = []
    for f in files:
        problems.extend(check_file(f))
    for line in problems:
        print(line)
    print(f"checked {len(files)} markdown file(s): {len(problems)} problem(s)")
    return 1 if problems else 0


def self_test() -> int:
    import tempfile

    en_ok = (
        "# Vector Operations\n\n"
        "**English** | [简体中文](../zh/Vector-Operations.md)\n\n"
        "One-line positioning.\n\n"
        "## Table of Contents\n\n- [Quick Start](#quick-start)\n\n"
        "## Quick Start\n\n```java\npublic class T { public static void main(String[] a) {} }\n```\n\n"
        "## See Also\n\n- [Matrix](Matrix-Operations.md)\n"
    )
    zh_ok = (
        "# 向量运算\n\n"
        "[English](../en/Vector-Operations.md) | **简体中文**\n\n"
        "一句话定位。\n\n"
        "## 目录\n\n- [快速上手](#快速上手)\n\n"
        "## 快速上手\n\n```java\npublic class T { public static void main(String[] a) {} }\n```\n\n"
        "## 相关文档\n\n- [矩阵](Matrix-Operations.md)\n"
    )
    cases = [
        ("en complete passes", en_ok, "en", 0),
        ("zh complete passes", zh_ok, "zh", 0),
        ("en missing TOC is a finding", en_ok.replace("## Table of Contents\n\n- [Quick Start](#quick-start)\n\n", ""), "en", 1),
        ("en with zh switcher is a finding", en_ok.replace(
            "**English** | [简体中文](../zh/Vector-Operations.md)",
            "[English](../en/Vector-Operations.md) | **简体中文**"), "en", 1),
        ("en with zh headings is 3 findings", en_ok.replace("Table of Contents", "目录")
            .replace("Quick Start", "快速上手").replace("See Also", "相关文档"), "en", 3),
        ("zh missing See Also is a finding", zh_ok.replace("## 相关文档\n\n- [矩阵](Matrix-Operations.md)\n", ""), "zh", 1),
    ]
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, (name, body, lang, want) in enumerate(cases):
            f = root / lang / f"case{i}.md"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body, encoding="utf-8")
            got = len(check_file(f))
            ok = got == want
            print(f"{'PASS' if ok else 'FAIL'}  {name} (want {want}, got {got})")
            if not ok:
                failures += 1
    if main([]) != 2:
        print("FAIL  usage error must exit 2")
        failures += 1
    else:
        print("PASS  usage error exits 2")
    total = len(cases) + 1
    print(f"{total - failures}/{total} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
