#!/usr/bin/env python3
"""Canonical markdown fence scanner (batch-0).

Keep the rule in sync with the Java home of the same rule:
  src/test/java/com/yishape/lab/docs/DocSnippetExtractor.java
Named fixture cases are pinned in BOTH:
  scripts/check_doc_links.py --self-test  (fence-rule/* cases)
  src/test/java/com/yishape/lab/docs/DocSnippetExtractorTest.java
  (fenceRule* tests) — same case names, same literal fixtures.

Canonical rule (single source of truth for every doc tool):
- Open:  a line matching ``^\\s*(`{3,}|~{3,})\\s*(info)?\\s*$`` — any indent,
         a run of >=3 backticks or >=3 tildes, optional info string.
         A fence whose info string is exactly ``java`` is a JAVA fence.
- Close: a line matching ``^\\s*(`{3,}|~{3,})\\s*$`` whose character matches
         the open's character and whose run length is >= the open's run length.
         (So ```` closes ```.)

A prose line that merely *mentions* ```java inline is not a fence (the run is
not line-initial after indent). Inside a fence, a line that looks like a close
but fails the close rule (wrong character, run too short, trailing info text)
is body content and does not end the fence early.
"""
from __future__ import annotations

import re
from typing import NamedTuple

# Open: any indent, run of >=3 backticks OR >=3 tildes, then optional info.
# The whole remainder of the line is the info string (may be empty).
OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*(.*?)\s*$")
# Close candidate: run of >=3 backticks OR >=3 tildes and nothing else.
CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")


class Fence(NamedTuple):
    """One fenced region. Indexes are 0-based into the scanned line list."""

    open_idx: int
    close_idx: int  # -1 when the fence runs to end of input (unclosed)
    char: str  # '`' or '~'
    length: int  # run length of the opening fence
    info: str  # info string, stripped; '' when absent
    body: tuple[str, ...]  # lines strictly between open and close

    @property
    def is_java(self) -> bool:
        return self.info == "java"


def parse_open(line: str):
    """-> (char, length, info) when `line` is a fence open, else None."""
    m = OPEN_RE.match(line)
    if not m:
        return None
    run, info = m.group(1), m.group(2)
    return run[0], len(run), info


def parse_close(line: str):
    """-> (char, length) when `line` is a fence-close candidate, else None.

    Whether a candidate actually closes depends on the open it is checked
    against (same char, run length >= open's) — see scan().
    """
    m = CLOSE_RE.match(line)
    if not m:
        return None
    run = m.group(1)
    return run[0], len(run)


def scan(lines) -> list[Fence]:
    """Scan `lines` (already split, no terminators) into fenced regions."""
    out: list[Fence] = []
    i, n = 0, len(lines)
    while i < n:
        op = parse_open(lines[i])
        if op is None:
            i += 1
            continue
        char, length, info = op
        close = -1
        j = i + 1
        while j < n:
            cl = parse_close(lines[j])
            if cl is not None and cl[0] == char and cl[1] >= length:
                close = j
                break
            j += 1
        body = tuple(lines[i + 1 : close]) if close >= 0 else tuple(lines[i + 1 :])
        out.append(Fence(i, close, char, length, info, body))
        i = (close + 1) if close >= 0 else n
    return out


def fenced_mask(lines) -> list[bool]:
    """True on every open, body, and close line of every fenced region.

    Unclosed fences cover through end of input — safety first: over-skipping a
    fence-like region is acceptable, rewriting code is not.
    """
    mask = [False] * len(lines)
    for f in scan(lines):
        end = f.close_idx if f.close_idx >= 0 else len(lines) - 1
        for k in range(f.open_idx, end + 1):
            mask[k] = True
    return mask


def count_fences(lines) -> int:
    """Number of fenced blocks (any info string). Unclosed open counts as 1."""
    return len(scan(lines))


def count_links(lines, *, skip_fences: bool = False) -> int:
    """Inline markdown link/image targets: every ``](target)`` occurrence.

    Counting definition (parity contract, pinned in --self-test):
    each inline link or image (``[text](target)`` / ``![alt](target)``)
    contributes its target; anchors count; external and internal alike.
    A badge ``[![alt](img)](target)`` contributes both ``img`` and
    ``target``. Empty targets (``]()``) are not counted.

    When `skip_fences` is true, link-like text inside fenced regions is not
    counted (it is code, not a prose link). Parity counting uses the default
    (count every line) so a tree cannot hide a gained/lost link in a fence.
    """
    link_re = re.compile(r"\]\([^)\s]+\)")
    mask = fenced_mask(lines) if skip_fences else [False] * len(lines)
    total = 0
    for i, line in enumerate(lines):
        if mask[i]:
            continue
        total += len(link_re.findall(line))
    return total
