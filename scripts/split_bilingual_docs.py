#!/usr/bin/env python3
"""Split a paragraph-level bilingual Markdown file into English and Chinese versions.

Usage:
    python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md
    python scripts/split_bilingual_docs.py --parity A B
    python scripts/split_bilingual_docs.py --self-test

Deterministic: same input -> same outputs (outputs are overwritten). Blocks that
exist in only one language are copied into the other tree prefixed with a
`TODO-i18n` marker; the quality pass replaces each marker with a translation.
A report listing every marker is written to
target/doc-split-report/<en-out-name>.report.md (override with --report).
The report also carries an en/zh parity verdict (see --parity).

--parity A B compares two EXISTING paths without splitting (the batch
pipeline's cross-check step). Two files -> one pair. Two dirs -> every
matching relative `*.md` path. Exit 0 = all pairs parity-equal, 1 = any
mismatch, 2 = usage error.

Parity counting definitions (pinned in --self-test):
- fence = one fenced block per the canonical rule in scripts/doc_fences.py
  (any info string; ```` closes ```).
- link  = one `](target)` occurrence — each inline markdown link or image
  (`[text](target)` / `![alt](target)`); anchors included; external and
  internal alike. A badge `[![alt](img)](target)` contributes both targets.
  Empty targets (`]()`) are not counted.

Marker shapes (Task 2+ tooling must recognise all five):
- `> **TODO-i18n:** untranslated en block — original below:` blockquote
  (missing paragraph / list-tail / en-only-description counterpart)
- inline `**TODO-i18n:** …` prefix inside list items
- comment-prefix rewrite inside code fences: `// TODO-i18n: …`,
  `# TODO-i18n: …`, `/** TODO-i18n: … */` — replace the comment body with the
  translation
- `<!-- TODO-i18n: translate this table -->` before unsplit tables
- `## [TODO-i18n] …` heading rewrite for untranslated titles

Known limitations (deliberate — fall to TODO-i18n for the quality pass, never
silent):
- Unspaced `中文/English` (Han immediately adjacent to Latin at the slash) never
  splits — the alnum-alnum guard protects `docs/en` and `稀疏/复数`.
- `marker_para` blockquotes inserted for a missing list-tail counterpart
  interleave with list items and temporarily break list continuity.
- Headings whose path halves contain spaced-slash siblings.
- Wrapped-pair labels whose bold span also nests a further bilingual slash
  (`**zh1 / en1**：desc` with an inner `zh2 / en2`, e.g. API:62
  `**对外契约 / Public contract**：…`) tear across the two trees — the outer
  pair splits but the nested pair is not re-entered.
- Nested-slash names inside a description (API:169–171 `broadcastShape` rows)
  lose the en-side name; the zh tail keeps both halves.
- Mermaid `<br/>` bilingual nodes and diagram annots are report-noted
  (`code line needs review`), not auto-split.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Canonical fence/link counting lives in doc_fences.py (same rule as
# scripts/check_doc_links.py and DocSnippetExtractor.java).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import doc_fences  # noqa: E402

HAN = re.compile(r"[一-鿿㐀-䶿]")
# CJK punctuation counts as Chinese-script evidence: `SGD、Adam` is zh-side
# material even though it contains no Han characters.
CJK_PUNCT = re.compile(r"[、。，；：？！…（）【】《》「」·]")
TODO = "TODO-i18n"
FENCE_OPEN = re.compile(r"^\s*(?:```|~~~)")
FENCE_CLOSE = re.compile(r"^\s*(?:```|~~~)\s*$")
HEADING_RE = re.compile(r"^(#{1,6})(\s+)(.+)$")
HEADING_START = re.compile(r"^#{1,6}\s")
LIST_ITEM_RE = re.compile(r"^(\s*(?:[-*+]|\d+[.)])\s+)(.*)$")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
# Bold or backtick span, used for structural labels and label pairs.
SPAN = r"(?:\*\*[^*]+\*\*|`[^`]+`)"
LABEL_PAIR_RE = re.compile(rf"^{SPAN}$")
LABEL_PAIR_RIGHT_RE = re.compile(rf"^\s*{SPAN}\s*[:：]")
# Structural label run: spans joined by ` - ` or ` / ` (two-span identifier
# pairs like `**`IVariable`** / **`IMatrixVariable`**`), optional trailing ` - `.
STRUCTURAL_RUN_RE = re.compile(
    rf"^\s*({SPAN}(?:\s+(?:-|/)\s+{SPAN})*)(\s+-)?"
)


def run_self_tests() -> int:
    """Return 0 when every case passes, 1 otherwise. Cases define the public
    contract of split_document(); implementation lives below."""
    cases = []

    def case(name):
        def deco(fn):
            cases.append((name, fn))
            return fn
        return deco

    @case("bilingual heading splits into two titles")
    def _():
        en, zh, _rep = split_document("## 概述 / Overview\n\nzh para.\n\nEnglish para here.\n")
        assert "## Overview" in en and "概述" not in en, en
        assert "## 概述" in zh and "Overview" not in zh, zh

    @case("zh+en paragraph pair routes without markers")
    def _():
        en, zh, rep = split_document("这是中文介绍段落，描述功能与用法。\n\nThis is the English intro paragraph describing features and usage.\n")
        assert "English intro" in en and "中文介绍" not in en, en
        assert "中文介绍" in zh and "English intro" not in zh, zh
        assert "TODO-i18n" not in en and "TODO-i18n" not in zh, (en, zh)

    @case("unpaired zh paragraph gets TODO marker in en")
    def _():
        en, zh, rep = split_document("仅有中文的段落没有任何英文对应内容。\n")
        assert TODO in en and "仅有中文" in en, en
        assert "仅有中文" in zh and TODO not in zh, zh
        assert "translate to en" in rep, rep

    @case("unpaired en paragraph gets TODO marker in zh")
    def _():
        en, zh, rep = split_document("An English-only paragraph with no Chinese twin anywhere nearby.\n")
        assert "English-only" in en and TODO not in en, en
        assert TODO in zh and "English-only" in zh, zh
        assert "translate to zh" in rep, rep

    @case("single-line bilingual para splits on slash")
    def _():
        en, zh, _ = split_document("支持L1、L2正则化 / Supports L1, L2 regularization\n")
        assert zh.strip() == "支持L1、L2正则化", zh
        assert en.strip() == "Supports L1, L2 regularization", en

    @case("bilingual code comment splits per tree")
    def _():
        md = "```java\n// 创建向量（推荐用 Linalg）/ Create vectors (recommended via Linalg)\nint x = 1;\n```\n"
        en, zh, _ = split_document(md)
        assert "// Create vectors" in en and "创建向量" not in en, en
        assert "// 创建向量" in zh and "Create vectors" not in zh, zh
        assert en.count("```") == zh.count("```")

    @case("Han-only code comment marked in en, kept in zh")
    def _():
        md = "```java\n// 归一化返回新向量\nint x = 1;\n```\n"
        en, zh, rep = split_document(md)
        assert TODO in en and "归一化" in en, en
        assert "// 归一化" in zh, zh
        assert "comment needs en translation" in rep, rep

    @case("string literals with Han are untouched in both trees")
    def _():
        md = "```java\nSystem.out.println(\"均值: \" + mean);\n```\n"
        en, zh, _ = split_document(md)
        assert '"均值: "' in en and '"均值: "' in zh

    @case("bilingual table cells split")
    def _():
        md = ("| 后端 / Backend | 说明 / Description |\n"
              "|------|---------|\n"
              "| 纯 Java 标量实现 / Pure Java scalar | 无依赖 / none |\n")
        en, zh, _ = split_document(md)
        assert "纯 Java 标量实现" in zh and "Pure Java scalar" not in zh, zh
        assert "Pure Java scalar" in en and "纯 Java" not in en, en

    @case("Han-only table flagged for en")
    def _():
        md = "| 后端 | 说明 |\n|------|------|\n| SISD | 纯 Java 标量实现 |\n"
        en, zh, rep = split_document(md)
        assert "<!-- TODO-i18n" in en, en
        assert "纯 Java 标量实现" in zh, zh
        assert "translate to en" in rep, rep

    @case("inline bilingual list items split line-wise")
    def _():
        md = "1. Fork 本项目 / Fork this project\n2. 创建特性分支 / Create a feature branch\n"
        en, zh, _ = split_document(md)
        assert "1. Fork 本项目" in zh and "Fork this project" not in zh, zh
        assert "1. Fork this project" in en and "本项目" not in en, en

    @case("unbalanced-paren slash does not split (manual fix marker)")
    def _():
        md = "### 方式一：GitHub Packages（推荐 / Recommended）\n"
        en, zh, rep = split_document(md)
        assert "### 方式一：GitHub Packages（推荐 / Recommended）" in zh, zh
        assert TODO in en, en

    @case("mismatched pair lengths are not falsely paired")
    def _():
        md = "这一段中文非常长" * 10 + "。\n\nOK.\n"
        en, zh, rep = split_document(md)
        assert TODO in en and TODO in zh, (en, zh)

    @case("BOM is stripped")
    def _():
        en, zh, _ = split_document("﻿# 标题 / Title\n\nzh.\n\nen.\n")
        assert en.lstrip().startswith("# Title"), en

    @case("multi-pair list line regroups labels and descriptions")
    def _():
        md = ("- **向量运算** / **Vector Operations**: 向量创建、数学运算 / "
              "Vector creation, mathematical operations\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **向量运算**: 向量创建、数学运算", zh
        assert en.strip() == "- **Vector Operations**: Vector creation, mathematical operations", en
        assert "Vector Operations" not in zh and "Vector creation" not in zh, zh
        assert "向量运算" not in en and "向量创建" not in en, en
        assert TODO not in en and TODO not in zh, (en, zh)

    @case("shared-prefix duplication keeps backtick prefix on both sides")
    def _():
        md = "- **`IMatrix<T>`** - 矩阵操作接口 / Matrix operations\n"
        en, zh, _ = split_document(md)
        assert "**`IMatrix<T>`** -" in zh and "矩阵操作接口" in zh, zh
        assert "**`IMatrix<T>`** -" in en and "Matrix operations" in en, en
        assert "矩阵操作接口" not in en, en
        assert "Matrix operations" not in zh, zh

    @case("monolingual API-identifier list line is not split")
    def _():
        md = "- 后端切换：`Plots.ofEcharts()` / `ofJavaFx()` / `ofSvg()`\n"
        en, zh, rep = split_document(md)
        assert "`Plots.ofEcharts()` / `ofJavaFx()` / `ofSvg()`" in zh, zh
        assert TODO in en, en

    @case("path and url slashes are not split points")
    def _():
        en, zh, _ = split_document("详见 docs/en/x.md / See docs/en/y.md\n")
        assert zh.strip() == "详见 docs/en/x.md", zh
        assert en.strip() == "See docs/en/y.md", en
        en, zh, _ = split_document("访问 https://example.com / Visit https://example.com\n")
        assert zh.strip() == "访问 https://example.com", zh
        assert en.strip() == "Visit https://example.com", en

    @case("blockquote prefix preserved on single-line split")
    def _():
        en, zh, _ = split_document("> 注意 / Note: do this\n")
        assert zh.strip() == "> 注意", zh
        assert en.strip() == "> Note: do this", en

    @case("outputs are LF-only even for CRLF input")
    def _():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.md"
            en_p = Path(td) / "out.en.md"
            zh_p = Path(td) / "out.zh.md"
            rep_p = Path(td) / "out.report.md"
            inp.write_bytes("## 标题 / Title\r\n\r\nzh.\r\n\r\nen.\r\n".encode("utf-8"))
            rc = main([str(inp), "--en-out", str(en_p), "--zh-out", str(zh_p),
                       "--report", str(rep_p)])
            assert rc == 0, rc
            assert b"\r" not in en_p.read_bytes(), en_p.read_bytes()
            assert b"\r" not in zh_p.read_bytes(), zh_p.read_bytes()
            assert rep_p.exists() and b"\r" not in rep_p.read_bytes()

    @case("acronym sibling slashes in a table cell do not split")
    def _():
        md = ("| 组件 | 算法 |\n"
              "|------|------|\n"
              "| faer | 线性代数 SVD / QR / Cholesky / LU |\n")
        en, zh, rep = split_document(md)
        assert "SVD / QR / Cholesky / LU" in zh, zh
        assert "<!-- TODO-i18n" in en, en

    @case("same en-out and zh-out is rejected")
    def _():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.md"
            inp.write_text("hello\n", encoding="utf-8")
            out = Path(td) / "same.md"
            try:
                rc = main([str(inp), "--en-out", str(out), "--zh-out", str(out)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc != 0, rc

    @case("missing en counterpart on trailing zh tail gets TODO marker")
    def _():
        md = ("- **分类算法** / **Classification Algorithms**: "
              "逻辑回归、XGBoost、RandomForest、EnsembleClassifier\n")
        en, zh, rep = split_document(md)
        assert "**分类算法**:" in zh and "逻辑回归" in zh, zh
        assert "Classification Algorithms" in en and "逻辑回归" not in en.split(TODO)[0], en
        assert TODO in en, en
        assert "list tail needs en counterpart: 逻辑回归、XGBoost" in rep, rep

    @case("hash without space is not a heading")
    def _():
        en, zh, rep = split_document("#NoSpace\n")
        assert "heading" not in rep, rep
        assert TODO in zh, zh

    @case("latin algorithm names stay in the zh description")
    def _():
        md = ("- **聚类算法** / **Clustering Algorithms**: "
              "K-Means++聚类、聚类质量评估 / K-Means++ clustering, clustering quality evaluation\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **聚类算法**: K-Means++聚类、聚类质量评估", zh
        assert en.strip() == "- **Clustering Algorithms**: K-Means++ clustering, clustering quality evaluation", en

    @case("non-utf8 input exits 2 with a clear message")
    def _():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "latin1.md"
            inp.write_bytes(b"\xff\xfe caf\xe9 / cafe\n")  # latin-1, not UTF-8
            en_p = Path(td) / "o.en.md"
            zh_p = Path(td) / "o.zh.md"
            try:
                rc = main([str(inp), "--en-out", str(en_p), "--zh-out", str(zh_p)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc == 2, rc
            assert not en_p.exists(), en_p

    # --- corpus-shaped regression tests (verbatim from README.md /
    # docs/API-Reference.md) for spec amendment #2 ---

    @case("README:51 CJK-punct zh desc keeps 3-segment pairing")
    def _():
        md = ("- **在线优化器** / **Online Optimizers**: SGD、Adam / "
              "Online stochastic optimization algorithms\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **在线优化器**: SGD、Adam", zh
        assert en.strip() == ("- **Online Optimizers**: "
                              "Online stochastic optimization algorithms"), en
        assert TODO not in en and TODO not in zh, (en, zh)

    @case("README:53 Han-free colon tail stays in the en segment")
    def _():
        md = ("- **线性规划求解器** / **Linear Programming Solvers**: "
              "单纯形法、内点法、拉格朗日乘数法、整数规划求解器 / "
              "Linear programming solvers*:Simplex, interior point, "
              "Lagrange multiplier, integer programming\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **线性规划求解器**: "
                              "单纯形法、内点法、拉格朗日乘数法、整数规划求解器"), zh
        assert en.strip() == ("- **Linear Programming Solvers**: "
                              "Linear programming solvers*:Simplex, interior point, "
                              "Lagrange multiplier, integer programming"), en
        assert "Simplex" not in zh, zh
        assert "单纯形法" not in en, en

    @case("README:57 activations: softmax Han-free colon tail stays in en")
    def _():
        md = ("- **反向模式 AD** / **Reverse-mode AD**: `AD.vector()` 创建变量，"
              "`loss.backward()` 自动传播梯度，支持 40+ 种运算（含 "
              "softmax/gelu/silu/mish/clamp/dropout/layerNorm 等高级激活函数）/ "
              "`AD.vector()` creates variables, `loss.backward()` auto-propagates "
              "gradients, 40+ ops (advanced activations: softmax/gelu/silu/mish/"
              "clamp/dropout/layerNorm + matmul)\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **反向模式 AD**: `AD.vector()` 创建变量，"
                              "`loss.backward()` 自动传播梯度，支持 40+ 种运算（含 "
                              "softmax/gelu/silu/mish/clamp/dropout/layerNorm "
                              "等高级激活函数）"), zh
        assert en.strip() == ("- **Reverse-mode AD**: `AD.vector()` creates variables, "
                              "`loss.backward()` auto-propagates gradients, 40+ ops "
                              "(advanced activations: softmax/gelu/silu/mish/clamp/"
                              "dropout/layerNorm + matmul)"), en
        assert "activations:" in en and "activations:" not in zh, (en, zh)

    @case("README:61 VJP / vmap label pair keeps inner slash unsplit")
    def _():
        md = ("- **VJP / vmap** / **VJP & vmap**: `AD.vjp()` 可复用向量-Jacobian积算子，"
              "`AD.vmap()` 自动批处理，`AD.batchVjp()` 批量 VJP / "
              "`AD.vjp()` reusable VJP operator, `AD.vmap()` automatic batching, "
              "`AD.batchVjp()` batch VJP\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **VJP / vmap**: `AD.vjp()` 可复用向量-Jacobian积算子，"
                              "`AD.vmap()` 自动批处理，`AD.batchVjp()` 批量 VJP"), zh
        assert en.strip() == ("- **VJP & vmap**: `AD.vjp()` reusable VJP operator, "
                              "`AD.vmap()` automatic batching, "
                              "`AD.batchVjp()` batch VJP"), en
        assert "VJP / vmap" in zh and "VJP / vmap" not in en, (en, zh)

    @case("README:873 bold-span slash rebalances emphasis markers")
    def _():
        md = "**三种执行后端 / Three Execution Backends**:\n"
        en, zh, _ = split_document(md)
        assert zh.strip() == "**三种执行后端**:", zh
        assert en.strip() == "**Three Execution Backends**:", en
        assert zh.count("**") % 2 == 0 and en.count("**") % 2 == 0, (en, zh)

    @case("README:1027 Han-free bold label pair splits")
    def _():
        md = ("- **Bug Fixes** / **Bug Fixes**: 修复了矩阵分解、降维等方面的错误 / "
              "Bug fixes concerning matrix decomposition and dimension reduction\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **Bug Fixes**: 修复了矩阵分解、降维等方面的错误", zh
        assert en.strip() == ("- **Bug Fixes**: Bug fixes concerning matrix "
                              "decomposition and dimension reduction"), en
        assert "修复了" not in en and "Bug fixes" not in zh, (en, zh)

    @case("API:35 acronym en counterpart PCA is accepted")
    def _():
        md = "- **`RerePCA`** - 主成分分析 / PCA\n"
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`RerePCA`** - 主成分分析", zh
        assert en.strip() == "- **`RerePCA`** - PCA", en
        assert "主成分分析" not in en, en

    @case("API:34 shared prefix is structural label only, not Latin prose")
    def _():
        md = "- **`RereLBFGS`** - LBFGS优化器 / L-BFGS optimizer\n"
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`RereLBFGS`** - LBFGS优化器", zh
        assert en.strip() == "- **`RereLBFGS`** - L-BFGS optimizer", en
        assert "LBFGS优化器" in zh and "LBFGS L-BFGS" not in en, (en, zh)
        assert "LBFGS 优化器" not in zh, zh  # join_parts must not insert a seam space

    @case("API:42 Yule-Walker + Toeplitz lead stays in zh description")
    def _():
        md = ("- **`LevinsonDurbinSolver`** - Yule-Walker + Toeplitz 求解器 / "
              "Yule-Walker + Toeplitz solver\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`LevinsonDurbinSolver`** - Yule-Walker + Toeplitz 求解器", zh
        assert en.strip() == "- **`LevinsonDurbinSolver`** - Yule-Walker + Toeplitz solver", en
        assert "Yule-Walker + Toeplitz Yule-Walker" not in en, en

    @case("API:43 Cohen Latin lead stays in zh description")
    def _():
        md = ("- **`CohenClassDistribution`** - Cohen 类时频分布 / "
              "Cohen-class time-frequency distributions\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`CohenClassDistribution`** - Cohen 类时频分布", zh
        assert en.strip() == ("- **`CohenClassDistribution`** - "
                              "Cohen-class time-frequency distributions"), en
        assert "Cohen Cohen" not in en, en

    @case("API:48 Han inside bold label stays in the shared label")
    def _():
        md = "- **`Tuple2` 到 `Tuple9`** - 元组类 / Tuple types\n"
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`Tuple2` 到 `Tuple9`** - 元组类", zh
        assert en.strip() == "- **`Tuple2` 到 `Tuple9`** - Tuple types", en
        assert "`Tuple9`**" in en, en  # EN keeps the closing backtick/bold

    @case("Vector-Operations:638 code-span slash is not a bilingual boundary")
    def _():
        md = ("- **`np.dot` 对照** / **`np.dot` mapping**: 一维×一维内积用 "
              "`innerProduct`/`dot(IVector)`；一维×二维（行向量×矩阵）用 "
              "`mmul(IMatrix)` 或 `dot(IMatrix)`（二者等价）。二维矩阵乘请使用 "
              "`IMatrix.mmul`，不要用 `frobeniusInnerProduct`。/ "
              "For 1D×1D use `innerProduct`/`dot(IVector)`; for 1D×2D row×matrix "
              "use `mmul(IMatrix)` or `dot(IMatrix)` (equivalent). For 2D matrix "
              "multiply use `IMatrix.mmul`, not `frobeniusInnerProduct`.\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **`np.dot` 对照**: 一维×一维内积用 "
                              "`innerProduct`/`dot(IVector)`；一维×二维（行向量×矩阵）用 "
                              "`mmul(IMatrix)` 或 `dot(IMatrix)`（二者等价）。"
                              "二维矩阵乘请使用 `IMatrix.mmul`，"
                              "不要用 `frobeniusInnerProduct`。"), zh
        assert en.strip() == ("- **`np.dot` mapping**: For 1D×1D use "
                              "`innerProduct`/`dot(IVector)`; for 1D×2D row×matrix "
                              "use `mmul(IMatrix)` or `dot(IMatrix)` (equivalent). "
                              "For 2D matrix multiply use `IMatrix.mmul`, "
                              "not `frobeniusInnerProduct`."), en
        assert "对照" not in en, en  # zh label must not leak via backtick shared-prefix
        assert "`innerProduct`/`dot(IVector)`" in zh and "`innerProduct`/`dot(IVector)`" in en

    # --- spec amendment #3 ---

    @case("API:88 colon-terminated identifier label is shared into EN")
    def _():
        md = "- **`ML.reg`**: 回归工厂 — `linear(l1, l2)` 等 / Regression factory\n"
        en, zh, _ = split_document(md)
        assert zh.strip() == "- **`ML.reg`**: 回归工厂 — `linear(l1, l2)` 等", zh
        assert en.strip() == "- **`ML.reg`**: Regression factory", en
        assert "**`ML.reg`**:" in en, en
        assert "回归工厂" not in en, en

    @case("API:28 two-span Pattern-B keeps both spans and connector in EN")
    def _():
        md = ("- **`IVariable`** / **`IMatrixVariable`** - "
              "自动微分变量接口，支持反向模式梯度传播 / "
              "Autodiff variable interfaces for reverse-mode gradient propagation\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **`IVariable`** / **`IMatrixVariable`** - "
                              "自动微分变量接口，支持反向模式梯度传播"), zh
        assert en.strip() == ("- **`IVariable`** / **`IMatrixVariable`** - "
                              "Autodiff variable interfaces for reverse-mode "
                              "gradient propagation"), en
        assert "**`IVariable`** / **`IMatrixVariable`** -" in en, en
        assert "自动微分" not in en, en

    @case("API:128 two-span pair is not torn across trees")
    def _():
        md = ("- **`ISparseVariable`** / **`IComplexVariable`**: "
              "稀疏/复数自动微分接口（sum/mean/sin/cos/tan/grad 等） / "
              "Sparse and complex autodiff interfaces "
              "(sum, mean, sin, cos, tan, grad, etc.)\n")
        en, zh, _ = split_document(md)
        assert "**`ISparseVariable`** / **`IComplexVariable`**:" in zh, zh
        assert "**`ISparseVariable`** / **`IComplexVariable`**:" in en, en
        assert "稀疏/复数" in zh and "Sparse and complex" in en, (en, zh)
        assert "稀疏/复数" not in en and "Sparse and complex" not in zh, (en, zh)

    @case("README:26 full-width colon label boundary keeps colon intact")
    def _():
        md = ("- **CSV文件读写** / **CSV file read/write**："
              "支持自定义分隔符、表头、编码设置 / "
              "custom delimiters, headers, encoding settings\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **CSV文件读写**："
                              "支持自定义分隔符、表头、编码设置"), zh
        assert en.strip() == ("- **CSV file read/write**："
                              "custom delimiters, headers, encoding settings"), en
        assert "CSV文件读写** ：" not in zh, zh  # no seam space before full-width colon
        assert "：" in zh and "：" in en, (en, zh)

    @case("Contact EN-only description is quoted in ZH with TODO marker")
    def _():
        md = ("- 项目维护者 / Project Maintainer: Big Data and Decision Analytics "
              "Research Center of UESTC, Big Data Research Institute of SWUFE, "
              "School of Artificial Intelligence and Big Data of HAUT, and "
              "Chengdu Scale-Free Tech Ltd.\n")
        en, zh, rep = split_document(md)
        assert "Project Maintainer: Big Data and Decision Analytics" in en, en
        assert "项目维护者" in zh, zh
        assert TODO in zh, zh
        assert "Big Data and Decision Analytics" in zh, zh
        assert "en description needs zh counterpart: Big Data and Decision Analytics" in rep, rep

    # --- spec amendment #4 ---

    @case("README:1047 paired label:desc row is not marked as en-only")
    def _():
        md = ("- 📊 DataFrame数据框：CSV读写、数据切片、NumPy风格切片语法 / "
              "DataFrame: CSV I/O, data slicing, NumPy-style slicing\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- 📊 DataFrame数据框："
                              "CSV读写、数据切片、NumPy风格切片语法"), zh
        assert en.strip() == ("- DataFrame: CSV I/O, data slicing, "
                              "NumPy-style slicing"), en
        assert TODO not in zh and TODO not in en, (en, zh)
        assert not zh.strip().endswith(":"), zh
        assert "CSV读写" in zh and "CSV I/O" in en, (en, zh)

    @case("API:110 code-list seam has no space before CJK punctuation")
    def _():
        md = ("  - `weightedSumMclp(weights)`、`lexicographicMclp(order)`、"
              "`goalProgrammingMclp(goals, weights)` 等 7 种策略 / "
              "7 solver strategies\n")
        en, zh, _ = split_document(md)
        assert "`weightedSumMclp(weights)` 、" not in zh, zh
        assert "`weightedSumMclp(weights)`、`lexicographicMclp(order)`" in zh, zh
        assert "等 7 种策略" in zh and "7 solver strategies" in en, (en, zh)

    @case("API:64 code description is shared, not marked")
    def _():
        md = ("- **分布实现类 / Distribution impls**: `NormalDistribution`, "
              "`StudentDistribution`, `UniformDistribution`, etc.\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **分布实现类**: `NormalDistribution`, "
                              "`StudentDistribution`, `UniformDistribution`, "
                              "etc."), zh
        assert en.strip() == ("- **Distribution impls**: `NormalDistribution`, "
                              "`StudentDistribution`, `UniformDistribution`, "
                              "etc."), en
        assert TODO not in zh and TODO not in en, (en, zh)

    @case("nested-colon double space collapses to single space after colon")
    def _():
        # ZH keeps the torn bold label (`实现: JavaFx and SVG**:`) — accepted
        # contract; see module docstring "Wrapped-pair labels whose bold span
        # also nests a further bilingual slash" limitation. Do not "fix".
        md = ("- **绘图系统增加JavaFx和SVG两种新的实现 / Two new "
              "implementations of the plotting system: JavaFx and SVG**:  "
              "增加JavaFx和SVG两种新的绘图实现，增强了kde曲线、回归线、"
              "配对图、联合图等 / Added two new plotting implementations, "
              "JavaFx and SVG, which enhanced KDE curves, regression lines, "
              "scatter plots, joint plots, etc.\n")
        en, zh, _ = split_document(md)
        assert zh.strip() == ("- **绘图系统增加JavaFx和SVG两种新的实现: "
                              "JavaFx and SVG**: 增加JavaFx和SVG两种新的绘图实现，"
                              "增强了kde曲线、回归线、配对图、联合图等"), zh
        assert en.strip() == ("- Two new implementations of the plotting "
                              "system: Added two new plotting implementations, "
                              "JavaFx and SVG, which enhanced KDE curves, "
                              "regression lines, scatter plots, joint plots, "
                              "etc."), en

    @case("API:177 English sentence is not shared as language-neutral")
    def _():
        md = ("- 示例见 [`examples/Matrix-Examples.md`]"
              "(examples/Matrix-Examples.md) 文首「广播与相关 API 速查」"
              "/ Examples: opening **Quick reference: broadcasting and "
              "related APIs** in [`examples/Matrix-Examples.md`]"
              "(examples/Matrix-Examples.md).\n")
        en, zh, rep = split_document(md)
        assert en.strip() == ("- Examples: opening **Quick reference: "
                              "broadcasting and related APIs** in "
                              "[`examples/Matrix-Examples.md`]"
                              "(examples/Matrix-Examples.md)."), en
        assert zh.strip() == ("- 示例见 [`examples/Matrix-Examples.md`]"
                              "(examples/Matrix-Examples.md) "
                              "文首「广播与相关 API 速查」:\n"
                              "> **TODO-i18n:** untranslated en block "
                              "— original below:\n"
                              "> opening **Quick reference: broadcasting "
                              "and related APIs** in "
                              "[`examples/Matrix-Examples.md`]"
                              "(examples/Matrix-Examples.md)."), zh
        assert "counterpart" in rep, rep

    @case("IMatrix fullwidth colon glues to the closing bold mark")
    def _():
        md = ("- **`IMatrix`**：`broadcastShape` / `broadcastTo` / "
              "`broadcastElementWise`（`double[][]` / `IMatrix<Double>` / "
              "`float[][]` 等）；两个操作数均为 **`IMatrix<Float>`** 时用 "
              "**`IFloatMatrix.broadcastElementWise`**（泛型擦除） / "
              "**`IMatrix`** broadcasting; for two **`IMatrix<Float>`** "
              "operands use **`IFloatMatrix.broadcastElementWise`** "
              "(type erasure).\n")
        en, zh, _ = split_document(md)
        assert "**`IMatrix`**：`broadcastShape`" in zh, zh
        assert "**`IMatrix`** ：" not in zh, zh

    # --- spec amendment #6 ---

    @case("bash hash bilingual comment splits per tree")
    def _():
        md = "```bash\n# 安装依赖 / Install dependencies\npip install -e .\n```\n"
        en, zh, _ = split_document(md)
        assert "# Install dependencies" in en and "安装依赖" not in en, en
        assert "# 安装依赖" in zh and "Install dependencies" not in zh, zh
        assert "pip install -e ." in en and "pip install -e ." in zh, (en, zh)

    @case("C block comment is marked in en, kept in zh")
    def _():
        md = "```c\n/* 归一化返回新向量 */\nint x = 1;\n```\n"
        en, zh, rep = split_document(md)
        assert "/* 归一化返回新向量 */" in zh, zh
        assert TODO in en and "归一化" in en, en
        assert "comment needs en translation" in rep, rep

    @case("non-comment Han code line gets a report note")
    def _():
        md = "```mermaid\nA[中文节点<br/>English Node] --> B\n```\n"
        en, zh, rep = split_document(md)
        assert "A[中文节点<br/>English Node] --> B" in en, en
        assert "A[中文节点<br/>English Node] --> B" in zh, zh
        assert "code line needs review" in rep, rep

    # --- spec amendment #7 ---

    @case("shebang stays intact and trailing hash comment is marked")
    def _():
        md = "```bash\n#!/usr/bin/env python3  # 启动入口\npython x.py\n```\n"
        en, zh, rep = split_document(md)
        assert "#!/usr/bin/env python3  # 启动入口" in zh, zh
        assert "#!/usr/bin/env python3  # TODO-i18n: 启动入口" in en, en
        assert "comment needs en translation" in rep, rep

    @case("preprocessor hash include stays untouched code")
    def _():
        md = "```c\n#include 中文头文件.h\nint x = 1;\n```\n"
        en, zh, rep = split_document(md)
        assert "#include 中文头文件.h" in en, en
        assert "#include 中文头文件.h" in zh, zh
        assert TODO not in en, en
        assert "code line needs review" in rep, rep

    @case("protocol slashes in URL are not comment markers")
    def _():
        md = "```text\nhttps://中文.example.com/路径\n```\n"
        en, zh, rep = split_document(md)
        assert "https://中文.example.com/路径" in en, en
        assert "https://中文.example.com/路径" in zh, zh
        assert TODO not in en and TODO not in zh, (en, zh)
        assert "code line needs review" in rep, rep

    # --- --parity: en/zh fence+link count parity (design 对照校验) ---

    @case("parity: equal pair reports PARITY_OK and exits 0")
    def _():
        import tempfile, io, contextlib
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.md"
            b = Path(td) / "b.md"
            a.write_text("```java\nint x = 1;\n```\n[t](a.md)\n", encoding="utf-8")
            b.write_text("```java\nint x = 1;\n```\n[t](a.md)\n", encoding="utf-8")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = main(["--parity", str(a), str(b)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc == 0, (rc, buf.getvalue())
            assert "PARITY_OK" in buf.getvalue(), buf.getvalue()

    @case("parity: fence-count mismatch reports PARITY_MISMATCH and exits 1")
    def _():
        import tempfile, io, contextlib
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.md"
            b = Path(td) / "b.md"
            a.write_text("```java\nint x = 1;\n```\n```java\nint y = 2;\n```\n",
                         encoding="utf-8")
            b.write_text("```java\nint x = 1;\n```\n", encoding="utf-8")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = main(["--parity", str(a), str(b)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc == 1, (rc, buf.getvalue())
            assert "PARITY_MISMATCH fences en=2 zh=1" in buf.getvalue(), buf.getvalue()

    @case("parity: link-count mismatch reports PARITY_MISMATCH and exits 1")
    def _():
        import tempfile, io, contextlib
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.md"
            b = Path(td) / "b.md"
            a.write_text("[t](a.md) [u](b.md)\n", encoding="utf-8")
            b.write_text("[t](a.md)\n", encoding="utf-8")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = main(["--parity", str(a), str(b)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc == 1, (rc, buf.getvalue())
            assert "links en=2 zh=1" in buf.getvalue(), buf.getvalue()

    @case("parity: dir mode names the bad pair among good ones and exits 1")
    def _():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            da, db = Path(td) / "en", Path(td) / "zh"
            da.mkdir()
            db.mkdir()
            (da / "Good.md").write_text("[t](x.md)\n", encoding="utf-8")
            (db / "Good.md").write_text("[t](x.md)\n", encoding="utf-8")
            (da / "Bad.md").write_text("[t](x.md)\n", encoding="utf-8")
            (db / "Bad.md").write_text("[t](x.md) [u](y.md)\n", encoding="utf-8")
            import io, contextlib
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = main(["--parity", str(da), str(db)])
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            out = buf.getvalue()
            assert rc == 1, (rc, out)
            assert "PARITY_MISMATCH" in out and "Bad.md" in out, out
            assert "PARITY_OK" in out and "Good.md" in out, out

    @case("parity: usage error exits 2")
    def _():
        for argv in (["--parity"], ["--parity", "only-one"],
                     ["--parity", "a", "b", "c"]):
            try:
                rc = main(argv)
            except SystemExit as e:
                rc = e.code if e.code is not None else 1
            assert rc == 2, (argv, rc)

    @case("parity: split report carries per-tree counts and the verdict line")
    def _():
        md = ("## 概述 / Overview\n\n"
              "这是中文介绍段落，描述功能与用法。\n\n"
              "This is the English intro paragraph describing features and usage.\n")
        en, zh, rep = split_document(md)
        counts_en, counts_zh = pair_counts(en), pair_counts(zh)
        assert f"parity counts fences en={counts_en[0]} zh={counts_zh[0]}" in rep, rep
        assert f"links en={counts_en[1]} zh={counts_zh[1]}" in rep, rep
        verdict = parity_verdict(counts_en, counts_zh)
        assert verdict in rep, (verdict, rep)
        assert verdict == "PARITY_OK", (verdict, rep)

    failures = 0
    for name, fn in cases:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001 — self-test must report any breakage
            failures += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"{len(cases) - failures}/{len(cases)} passed")
    return 1 if failures else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", metavar="PATH",
                    help="split mode: INPUT.md; --parity mode: two paths A B "
                         "(two files or two dirs)")
    ap.add_argument("--en-out", help="output path for the English version")
    ap.add_argument("--zh-out", help="output path for the Chinese version")
    ap.add_argument("--report", help="report path (default: target/doc-split-report/<en-out>.report.md)")
    ap.add_argument("--parity", action="store_true",
                    help="compare two existing paths (files or dirs) for "
                         "en/zh fence+link count parity and exit 0/1/2")
    ap.add_argument("--self-test", action="store_true", help="run embedded tests and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if args.parity:
        if len(args.paths) != 2:
            ap.error("--parity requires exactly two paths (two files or two dirs)")
        return run_parity(args.paths[0], args.paths[1])
    if not (len(args.paths) == 1 and args.en_out and args.zh_out):
        ap.error("input, --en-out and --zh-out are required unless --self-test or --parity")
    if args.en_out == args.zh_out:
        ap.error("--en-out and --zh-out must be different paths")
    try:
        text = Path(args.paths[0]).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        ap.error(f"cannot read {args.paths[0]}: {e}")
    en, zh, report = split_document(text)
    report_path = Path(args.report) if args.report else Path("target/doc-split-report") / (Path(args.en_out).name + ".report.md")
    try:
        Path(args.en_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.zh_out).parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n": outputs are committed; keep byte-determinism on Windows.
        Path(args.en_out).write_text(en, encoding="utf-8", newline="\n")
        Path(args.zh_out).write_text(zh, encoding="utf-8", newline="\n")
        report_path.write_text(report, encoding="utf-8", newline="\n")
    except OSError as e:
        ap.error(f"cannot write outputs: {e}")
    markers = en.count(TODO) + zh.count(TODO)
    print(f"split {args.paths[0]}: en={len(en.splitlines())} lines, zh={len(zh.splitlines())} lines, "
          f"markers={markers}, report={report_path}")
    return 0


# ---------------------------------------------------------------------------
# Implementation
# ---------------------------------------------------------------------------

def has_han(s: str) -> bool:
    """Chinese-script evidence: Han characters plus CJK punctuation.

    `SGD、Adam` lives on the Chinese side of a bilingual pair even though it
    contains no Han characters — treating `、。！？` as zh evidence keeps the
    sibling-list guard from eating the true zh/en boundary.
    """
    return bool(HAN.search(s) or CJK_PUNCT.search(s))


def balanced_parens(s: str) -> bool:
    return (s.count("(") == s.count(")") and s.count("（") == s.count("）"))


def is_code_like(tok: str) -> bool:
    """Method names, backtick identifiers, short all-caps acronyms."""
    tok = tok.strip()
    return bool(re.search(r"[`()\[\]]", tok) or re.fullmatch(r"[A-Z0-9]{1,6}", tok))


def trailing_token(s: str) -> str:
    parts = s.strip().split()
    return parts[-1] if parts else ""


def is_label_pair(left: str, right: str) -> bool:
    """`**Bug Fixes** / **Bug Fixes**: 中文描述` — Han-free label pair whose
    right label is followed by `:`/`：` and a Chinese description.

    The inner slash of `**VJP / vmap**` is not a label-pair boundary: the left
    side is not a complete bold/backtick span. A backtick on the left means an
    identifier pair (`**`A`** / **`B`**: 中文`) — shared two-span label, not a
    zh/en name pair — so its slash must stay inside the structural run.
    """
    lt = left.strip()
    if "`" in lt:
        return False
    if not LABEL_PAIR_RE.fullmatch(lt):
        return False
    m = LABEL_PAIR_RIGHT_RE.match(right)
    if not m:
        return False
    return has_han(right[m.end():])


def is_accepted_slash(text: str, i: int, seg_start: int) -> bool:
    """True when text[i] == '/' is a bilingual separator.

    `seg_start` is the index just after the previous accepted slash (or 0);
    the left candidate side is text[seg_start:i].
    """
    # Guard 1: `https://`, `docs:/` — slash after ':' or '/'.
    if i > 0 and text[i - 1] in ":/":
        return False
    # Guard 2: unspaced path fragments `docs/en`, `s/e` (also `稀疏/复数`).
    # Alphanumeric adjacency rejects; spaces / CJK punct / `）` / `*` are fine.
    if (i > 0 and i + 1 < len(text)
            and text[i - 1].isalnum() and text[i + 1].isalnum()):
        return False
    # Guard 2b: adjacent code spans `` `innerProduct`/`dot(IVector)` `` —
    # both sides are backtick-wrapped identifiers, not a zh/en boundary.
    if (i > 0 and i + 1 < len(text)
            and text[i - 1] == "`" and text[i + 1] == "`"):
        return False
    left = text[seg_start:i]
    right = text[i + 1:]
    # Label-pair slash accepts a Han-free left (`**Bug Fixes** / **Bug Fixes**:`).
    if is_label_pair(left, right):
        return True
    if not has_han(left):
        return False
    if not re.search(r"[A-Za-z]", right):
        return False
    if not (balanced_parens(left) and balanced_parens(right)):
        return False
    # Sibling-list guard (right side only): `SVD / QR / Cholesky`,
    # `` `ofJavaFx()` / `ofSvg()` ``. A spaced ` / ` in the Han-free right means
    # this slash is one of a sibling run, not a zh/en boundary. Left-side ` / `
    # is NOT rejected — Pattern-B identifier pairs (`**`IVariable`** /
    # **`IMatrixVariable`** - 中文 / English`) keep a non-separator slash left
    # of the real bilingual slash.
    if not has_han(right):
        if " / " in right:
            return False
        # Single-token code identifiers / acronyms (`ofSvg()`, `LU`) are not
        # English phrases — but only when the left trailing token is also
        # code-like (`ofJavaFx()` / `ofSvg()`). `主成分分析 / PCA` must split;
        # plain words (`Overview`, `Title`) always pass.
        rt = right.strip()
        if " " not in rt and is_code_like(rt) and is_code_like(trailing_token(left)):
            return False
    return True


def accepted_slash_positions(text: str):
    positions = []
    seg_start = 0
    for m in re.finditer(r"/", text):
        i = m.start()
        if is_accepted_slash(text, i, seg_start):
            positions.append(i)
            seg_start = i + 1
    return positions


def rebalance_emphasis(zh: str, en: str):
    """Balance `**`/`*` after a slash split of a wrapped pair `**zh / en**`.

    `**三种执行后端 / Three Execution Backends**:` must not leave an unclosed
    opener on one side and a stray closer on the other.
    """
    for mark in ("**", "*"):
        if mark == "*" and "**" in zh + en:
            continue
        if zh.count(mark) % 2 == 1 and en.count(mark) % 2 == 1:
            idx = en.find(mark)
            if idx >= 0 and zh.lstrip().startswith(mark):
                before, after = en[:idx], en[idx + len(mark):]
                zh = zh.rstrip() + mark + after
                en = mark + before.strip() + mark + after
    return zh, en


def split_on_slash(text: str):
    """Split `中文 ... / English ...` at the first accepted slash whose right
    side is Han-free Latin. Returns (zh, en) or None."""
    seg_start = 0
    for m in re.finditer(r"/", text):
        i = m.start()
        if not is_accepted_slash(text, i, seg_start):
            continue
        seg_start = i + 1
        right = text[i + 1:]
        if not has_han(right):
            return rebalance_emphasis(text[:i].rstrip(), right.lstrip())
    return None


def looks_like_translation(zh: str, en: str) -> bool:
    """True when Han paragraph `zh` is immediately followed by its English
    translation: comparable length and same link references."""
    if not has_han(zh) or has_han(en):
        return False
    ratio = len(en) / max(len(zh), 1)
    # Upper bound 6.0 (not 3.0): Han chars are denser than Latin, so a faithful
    # English twin of a short Chinese paragraph is often 4-5x longer by len().
    if not (0.35 <= ratio <= 6.0):
        return False
    return abs(len(LINK_RE.findall(zh)) - len(LINK_RE.findall(en))) <= 1


def parse_blocks(text: str):
    """Return list of (kind, lines) with kind in {code, heading, table, para}.
    Blank lines are separators and are not preserved (re-rendered uniformly).
    Known limitation: 4-space indented code blocks are parsed as paragraphs
    (fence-only detection) — rare in this corpus, left as-is."""
    lines = text.splitlines()
    if lines and lines[0].startswith("﻿"):
        lines[0] = lines[0].lstrip("﻿")
    blocks = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if FENCE_OPEN.match(line):
            j = i + 1
            while j < n and not FENCE_CLOSE.match(lines[j]):
                j += 1
            j = min(j + 1, n)
            blocks.append(("code", lines[i:j]))
            i = j
        elif HEADING_START.match(line):
            blocks.append(("heading", [line]))
            i += 1
        elif line.lstrip().startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            blocks.append(("table", lines[i:j]))
            i = j
        elif not line.strip():
            i += 1
        else:
            j = i
            while (j < n and lines[j].strip() and not FENCE_OPEN.match(lines[j])
                   and not HEADING_START.match(lines[j])
                   and not lines[j].lstrip().startswith("|")):
                j += 1
            blocks.append(("para", lines[i:j]))
            i = j
    return blocks


def split_heading(line: str):
    """`## 中文 / English` -> (hashes, zh_title, en_title); else None."""
    m = HEADING_RE.match(line)
    if not m:
        return None
    sp = split_on_slash(m.group(3))
    if sp:
        return m.group(1), sp[0], sp[1]
    return None


def marker_heading(line: str) -> str:
    m = HEADING_RE.match(line)
    if m:
        return f"{m.group(1)} [{TODO}] {m.group(3)}"
    return line


def marker_para(kind: str, lines) -> list[str]:
    return [f"> **{TODO}:** untranslated {kind} block — original below:",
            *["> " + l for l in lines]]


# C-preprocessor directives after a line-leading `#` (no space) — not comments.
HASH_DIRECTIVES = frozenset({
    "include", "define", "ifdef", "ifndef", "if", "elif", "else", "endif",
    "pragma", "line", "error", "warning", "undef",
})


def comment_prefix_at(ln: str):
    """(prefix, body) if this line carries a `//`, `#`, or `/*` comment; else None.

    `//` and `/*` match anywhere; `/**` is preferred over `/*` so Javadoc keeps
    its `/**` opener. `//` is rejected when it is part of `://` (URL scheme).
    `#` matches at line start (after indent) or after whitespace, except:
    - line-leading `#` + `!` (shebang) — a later trailing ` # ` comment on the
      same line is still matched and marked from that prefix
    - line-leading `#` + a preprocessor directive ident (`include`, `define`,
      `if`, `ifdef`, `pragma`, …, no space) — the whole line stays code
    Intra-token `"a#b"` / `"#中文"` never match (the `(?:^|\\s)` anchor).
    A trailing bash comment `cmd # 中文` still matches.
    """
    idx = -1
    while True:
        idx = ln.find("//", idx + 1)
        if idx < 0:
            break
        if idx > 0 and ln[idx - 1] == ":":
            continue  # `://` URL scheme, not a comment
        return ln[: idx + 2], ln[idx + 2:]
    indent = len(ln) - len(ln.lstrip())
    for m in re.finditer(r"(?:^|\s)(#)", ln):
        start = m.start(1)
        rest = ln[start + 1:]
        line_leading = (start == indent)
        if line_leading and rest.startswith("!"):
            continue  # shebang; a later ` # ` comment may still follow
        if line_leading and re.match(r"[A-Za-z_]\w*", rest) \
                and re.match(r"[A-Za-z_]\w*", rest).group(0) in HASH_DIRECTIVES:
            continue  # `#include` / `#define` … — preprocessor, not a comment
        return ln[: start + 1], ln[start + 1:]
    idx = ln.find("/**")
    if idx >= 0:
        return ln[: idx + 3], ln[idx + 3:]
    idx = ln.find("/*")
    if idx >= 0:
        return ln[: idx + 2], ln[idx + 2:]
    return None


def route_code(lines):
    """Copy code to both trees; split `//`/`#`/`/*` comments line-wise.
    Returns (zh_lines, en_lines, report_note).

    Bilingual `zh / en` comments split per tree. Han-only comments keep the
    original in ZH and get a `TODO-i18n` prefix in EN. Any other Han-bearing
    fence line (mermaid nodes, tree annots, string literals) is copied
    verbatim to both trees and reported as `code line needs review` so the
    quality pass can find it — never silent.
    """
    zh_out, en_out, notes = [], [], []
    for ln in lines:
        if FENCE_OPEN.match(ln) or FENCE_CLOSE.match(ln):
            zh_out.append(ln)
            en_out.append(ln)
            continue
        if has_han(ln):
            cp = comment_prefix_at(ln)
            if cp:
                prefix, body = cp
                sp = split_on_slash(body)
                if sp:
                    # strip(): body usually starts with a space after the
                    # marker; adding another separator space would double it.
                    zh_out.append(prefix + " " + sp[0].strip())
                    en_out.append(prefix + " " + sp[1].strip())
                    continue
                zh_out.append(ln)
                en_out.append(f"{prefix} {TODO}: {body.strip()}")
                notes.append(f"comment needs en translation: {body.strip()[:60]}")
                continue
            zh_out.append(ln)
            en_out.append(ln)
            notes.append(f"code line needs review: {ln.strip()[:60]}")
            continue
        zh_out.append(ln)
        en_out.append(ln)
    return zh_out, en_out, "; ".join(notes)


def split_table(rows):
    """Cell-wise bilingual split -> (zh_rows, en_rows); else None."""
    if len(rows) < 2 or not all(r.lstrip().startswith("|") for r in rows):
        return None
    zh_rows, en_rows = [], []
    for r in rows:
        body = r.strip()
        if re.match(r"^\|[\s:|-]+\|$", body):
            zh_rows.append(r)
            en_rows.append(r)
            continue
        if not body.endswith("|"):
            return None
        cells = body[1:-1].split("|")
        zcells, ecells = [], []
        for c in cells:
            if not has_han(c):
                zcells.append(c)
                ecells.append(c)
                continue
            sp = split_on_slash(c)
            if sp is None:
                return None
            zcells.append(sp[0])
            ecells.append(sp[1])
        zh_rows.append("|" + "|".join(zcells) + "|")
        en_rows.append("|" + "|".join(ecells) + "|")
    return zh_rows, en_rows


def split_segment(seg: str):
    """Split one slash-separated segment into (head, tail).

    head collects in EN (and may be a shared label); tail collects in ZH.
    Three rules, in order:

    1. `label:` boundary — only when the label side is Han-free AND the tail
       has Chinese-script evidence. A Han-free tail (`solvers*:Simplex`,
       `activations: softmax`) is an English description and stays in head.
       The terminator itself is excluded from the Han probe on the label side:
       `has_han` counts `：` as Chinese evidence, so a bold label ending in
       `：` (`**CSV file read/write**：`) must still count as Han-free.
    2. Structural label run — bold/backtick spans plus a ` - ` connector.
       Han inside those spans belongs to the label (never cut). The
       description after the connector is never cut at its first Latin word
       (`LBFGS优化器`, `Cohen 类时频分布`, `Yule-Walker + Toeplitz 求解器`).
    3. Fallback: cut at the first Han character (plain prose like
       `Fork 本项目`).
    """
    for m in re.finditer(r"[:：]", seg):
        left = seg[: m.end()]
        tail = seg[m.end():]
        left_body = left[:-1]  # probe label without its `:`/`：` terminator
        if not has_han(left_body) and has_han(tail):
            return left, tail
    m = STRUCTURAL_RUN_RE.match(seg)
    if m:
        label = (m.group(1) + (m.group(2) or "")).rstrip()
        rest = seg[m.end():]
        if not rest.strip():
            return label, ""
        if has_han(rest):
            return label, rest
        # Han-free remainder: the whole segment is an English head.
        return seg.strip(), ""
    m = HAN.search(seg)
    if not m:
        return seg, ""
    return seg[: m.start()], seg[m.start():]


def is_meaningful_head(head: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", head))


def is_shared_prefix(head: str) -> bool:
    """Identifier/label prefixes duplicated into BOTH trees.

    Shared when the head is a structural label run: a backtick/bold identifier
    (optionally two-span `**`A`** / **`B`**`) or a trailing ` - ` connector,
    AND any Han is confined to identifier spans or the `到` range connector.
    `**`ML.reg`**:`, `**`IVariable`** / **`IMatrixVariable`** -` and
    `**`Tuple2` 到 `Tuple9`** -` are shared. `**`np.dot` 对照**` is not — `对照`
    is an open Chinese word (a zh-side name), so it must stay out of EN.
    """
    h = head.rstrip()
    if not ("`" in h or h.endswith("-")):
        return False
    tmp = re.sub(r"`[^`]+`", "", h)   # drop backtick identifiers
    tmp = tmp.replace("**", "")        # drop bold markers
    tmp = tmp.replace("到", "")        # range connector inside two-span labels
    return not HAN.search(tmp)


def join_parts(*parts) -> str:
    """Join parts at single-space seams only. Never collapse internal spaces
    (would eat intentional doubles) and never invent seams inside a part
    (`LBFGS优化器` must not become `LBFGS 优化器`). A full-width `：` / `，` takes
    no trailing space (`**CSV文件读写**：支持`, not `**CSV文件读写**： 支持`).
    ASCII `: ` keeps the conventional space. Parts starting with CJK
    punctuation glue to the left (`…（weights)`、`…`, not `…（weights)` 、`…`).
    A colon seam collapses runs of spaces to one (`label: desc`)."""
    cleaned = [p.strip() for p in parts if p and p.strip()]
    out = ""
    for i, p in enumerate(cleaned):
        if i == 0:
            out = p
        elif out.endswith(("：", "，", "；", "、")):
            out += p
        elif p.startswith(("、", "，", "；", "：", "）", "》", "」", "】", "…")):
            out += p
        else:
            out += " " + p
    return re.sub(r":\s{2,}", ": ", out)


def zh_has_description(zh_parts) -> bool:
    """True when ZH already carries its own description material.

    Either a separate tail segment (`len(zh_parts) > 1`) or a single
    `label：描述` part (colon followed by content) counts. A bare label
    (`项目维护者`, `**分布实现类**`) does not.
    """
    if len(zh_parts) > 1:
        return True
    return bool(re.search(r"[:：]\s*\S", join_parts(*zh_parts)))


def is_language_neutral(desc: str) -> bool:
    """Code identifiers / class lists appear verbatim in both trees.

    Neutral only when no Latin letter run survives stripping of backtick
    spans, bold marks, list fillers (`etc.`), and structural characters
    (punctuation, brackets, joiners, digits). A class list
    (`NormalDistribution`, `StudentDistribution`, `UniformDistribution`,
    etc.) is neutral; an English sentence that happens to contain a
    markdown link (`opening **Quick reference…** in [path](path)`) is not.
    """
    s = re.sub(r"`[^`]*`", "", desc)          # drop backtick spans
    s = s.replace("**", "")                    # drop bold marks
    s = re.sub(r"\betc\.?", " ", s, flags=re.IGNORECASE)  # list filler, like `…`
    return not re.search(r"[A-Za-z]", s)


def en_only_description(zh_parts, en_content: str) -> str:
    """EN-only `label: description` material with no zh description twin.

    Contact rows (`项目维护者 / Project Maintainer: Big Data …`) leave the long
    English description out of ZH entirely — the module contract requires a
    TODO-i18n marker quoting it there. A paired desc (`Vector creation…` next
    to `向量创建…`) is not EN-only. A single ZH part that already reads
    `label：描述` (README changelog / factory rows) is likewise not EN-only,
    even though it arrives as one segment.
    """
    if not en_content or zh_has_description(zh_parts):
        return ""
    if not zh_parts or not has_han(join_parts(*zh_parts)):
        return ""
    m = re.match(r"^(.+?[:：])\s*(.+)$", en_content)
    if not m:
        return ""
    desc = m.group(2).strip()
    return desc if desc else ""


def route_list_line(prefix: str, content: str):
    """Multi-segment bilingual list split -> (zh_lines, en_lines, note).

    Segments are separated by accepted slashes. Each segment splits at its
    first Han into (head, tail): heads collect in EN, tails in ZH. s0's head is
    a shared prefix when identifier-like (both trees), otherwise folded into
    the zh tail. An en-head ending in `:`/`：` carries that colon onto the
    preceding zh material. A trailing zh tail with no following en segment gets
    a TODO-i18n marker in EN; an EN-only `label: description` with no zh
    description twin gets a TODO-i18n marker in ZH (blockquote style).
    """
    positions = accepted_slash_positions(content)
    if not positions:
        if has_han(content):
            return ([prefix + content],
                    [prefix + f"**{TODO}:** {content}"],
                    f"list item needs en translation: {content[:60]}")
        return ([prefix + f"**{TODO}:** {content}"],
                [prefix + content],
                f"list item needs zh translation: {content[:60]}")

    segs = []
    prev = 0
    for i in positions:
        segs.append(content[prev:i])
        prev = i + 1
    segs.append(content[prev:])

    # Wrapped pair `**zh / en**:` — closer lives in the en segment, so the
    # slash split would leave `**分布实现类` / `Distribution impls**:`. Rebalance
    # first; the tail after the closer (`: shared`) duplicates into both halves.
    if len(segs) == 2:
        z0, e0 = rebalance_emphasis(segs[0], segs[1])
        if (z0, e0) != (segs[0], segs[1]):
            return ([prefix + join_parts(z0.strip())],
                    [prefix + join_parts(e0.strip())],
                    "")

    heads, tails = [], []
    shared = ""
    for idx, seg in enumerate(segs):
        h, t = split_segment(seg)
        if not is_meaningful_head(h):
            t = (h + t) if t else h
            h = ""
        if idx == 0 and h:
            if is_shared_prefix(h):
                shared = h.strip()
            else:
                t = (h + t) if t else h
                h = ""
        heads.append(h)
        tails.append(t)

    zh_parts, en_parts = [], []
    if shared:
        # s0 head is emitted to EN by the loop below; only ZH needs the copy.
        zh_parts.append(shared)
    for h, t in zip(heads, tails):
        hs = h.rstrip()
        if hs.endswith((":", "：")) and zh_parts:
            zprev = zh_parts[-1].rstrip()
            if not zprev.endswith((":", "：")):
                zh_parts[-1] = zprev + hs[-1]
        if h.strip():
            en_parts.append(h)
        if t.strip():
            zh_parts.append(t)

    en_content = join_parts(*en_parts)
    last_tail = tails[-1].strip() if tails else ""
    en_lines = []
    if en_content:
        en_lines.append(prefix + en_content)

    if last_tail:
        zh_line = prefix + join_parts(*zh_parts)
        en_lines += marker_para("zh", [last_tail])
        return [zh_line], en_lines, f"list tail needs en counterpart: {last_tail[:60]}"

    # Symmetric contract: EN-only description is copied into ZH with a marker.
    # Language-neutral code descriptors are shared verbatim instead of marked.
    desc = en_only_description(zh_parts, en_content)
    if desc:
        label_colon = re.search(r"[:：]", en_content)
        if (label_colon and zh_parts
                and not zh_parts[-1].rstrip().endswith((":", "："))):
            zh_parts[-1] = zh_parts[-1].rstrip() + label_colon.group(0)
        if is_language_neutral(desc):
            zh_parts.append(desc)
            zh_line = prefix + join_parts(*zh_parts)
            return [zh_line], en_lines, ""
        zh_line = prefix + join_parts(*zh_parts)
        zh_lines = [zh_line, *marker_para("en", [desc])]
        return (zh_lines, en_lines,
                f"en description needs zh counterpart: {desc[:60]}")
    zh_line = prefix + join_parts(*zh_parts)
    return [zh_line], en_lines, ""


def route_list_block(lines):
    """Per-line multi-segment list split -> (zh_lines, en_lines, notes);
    None if any line is not a list item."""
    zh_out, en_out, notes = [], [], []
    for ln in lines:
        m = LIST_ITEM_RE.match(ln)
        if not m:
            return None
        prefix, content = m.groups()
        zh_lines, en_lines, note = route_list_line(prefix, content)
        zh_out.extend(zh_lines)
        en_out.extend(en_lines)
        if note:
            notes.append(note)
    return zh_out, en_out, notes


def extract_line_prefix(line: str):
    """Leading blockquote/list markers to re-attach after a slash split."""
    m = re.match(r"^((?:>\s*)+)((?:[-*+]|\d+[.)])\s+)?(.*)$", line)
    if m and m.group(1):
        quote, bullet, rest = m.groups()
        return quote + (bullet or ""), rest
    m = LIST_ITEM_RE.match(line)
    if m:
        return m.group(1), m.group(2)
    return "", line


def split_document(text: str):
    """-> (en_text, zh_text, report_text)."""
    blocks = parse_blocks(text)
    en, zh, report = [], [], []
    i, n = 0, len(blocks)
    while i < n:
        kind, lines = blocks[i]
        if kind == "code":
            zl, el, note = route_code(lines)
            zh.append(zl)
            en.append(el)
            if note:
                report.append(f"[block {i} code] {note}")
            i += 1
        elif kind == "heading":
            line = lines[0]
            sp = split_heading(line)
            if sp:
                zh.append([f"{sp[0]} {sp[1]}"])
                en.append([f"{sp[0]} {sp[2]}"])
            elif has_han(line):
                zh.append([line])
                en.append([marker_heading(line)])
                report.append(f"[block {i} heading] translate to en: {line.strip()}")
            else:
                zh.append([line])
                en.append([line])
            i += 1
        elif kind == "table":
            st = split_table(lines)
            if st:
                zh.append(st[0])
                en.append(st[1])
            elif has_han("\n".join(lines)):
                zh.append(lines)
                en.append([f"<!-- {TODO}: translate this table -->", *lines])
                report.append(f"[block {i} table] translate to en ({len(lines)} rows)")
            else:
                zh.append(lines)
                en.append(lines)
            i += 1
        else:  # para
            # 1) translation pair with the next block
            if i + 1 < n and blocks[i + 1][0] == "para":
                a, b = "\n".join(lines), "\n".join(blocks[i + 1][1])
                if looks_like_translation(a, b):
                    zh.append(lines)
                    en.append(blocks[i + 1][1])
                    i += 2
                    continue
                if looks_like_translation(b, a):
                    en.append(lines)
                    zh.append(blocks[i + 1][1])
                    i += 2
                    continue
            # 2) uniform inline-bilingual list
            if all(LIST_ITEM_RE.match(l) for l in lines):
                lb = route_list_block(lines)
                zh.append(lb[0])
                en.append(lb[1])
                report.extend(lb[2])
                if lb[2]:
                    report.append(f"[block {i} list] review line-level splits")
                i += 1
                continue
            # 3) single-line slash split (keep `> ` / list prefixes on both)
            if len(lines) == 1:
                prefix, content = extract_line_prefix(lines[0])
                sp = split_on_slash(content) if content else None
                if sp:
                    zh.append([prefix + sp[0]])
                    en.append([prefix + sp[1]])
                    i += 1
                    continue
            # 4) unpaired prose
            a = "\n".join(lines)
            if has_han(a):
                zh.append(lines)
                en.append(marker_para("zh", lines))
                report.append(f"[block {i} para] translate to en: {lines[0][:60]}")
            else:
                en.append(lines)
                zh.append(marker_para("en", lines))
                report.append(f"[block {i} para] translate to zh: {lines[0][:60]}")
            i += 1
    en_text = render(en)
    zh_text = render(zh)
    return en_text, zh_text, render_report(report, blocks, en_text, zh_text)


def render(parts) -> str:
    if not parts:
        return ""
    return "\n\n".join("\n".join(g).rstrip() for g in parts).strip() + "\n"


# --- en/zh parity (design: 两树的代码块数量、链接数量应相等，不等则报警) ---


def pair_counts(text: str) -> tuple[int, int]:
    """-> (fence_count, link_count) per the --parity counting definitions.

    fence = fenced block per the canonical rule (scripts/doc_fences.py).
    link  = one `](target)` occurrence (inline link or image; anchors and
    external targets alike). See module docstring.
    """
    lines = text.splitlines()
    return doc_fences.count_fences(lines), doc_fences.count_links(lines)


def parity_verdict(counts_a: tuple[int, int], counts_b: tuple[int, int]) -> str:
    """`PARITY_OK` or `PARITY_MISMATCH fences en=N zh=M links en=N zh=M`."""
    fa, la = counts_a
    fb, lb = counts_b
    if fa == fb and la == lb:
        return "PARITY_OK"
    return f"PARITY_MISMATCH fences en={fa} zh={fb} links en={la} zh={lb}"


def render_report(entries, blocks, en_text: str, zh_text: str) -> str:
    counts_en = pair_counts(en_text)
    counts_zh = pair_counts(zh_text)
    verdict = parity_verdict(counts_en, counts_zh)
    head = [
        f"# split report — {len(entries)} item(s), {len(blocks)} block(s)",
        "",
        f"parity counts fences en={counts_en[0]} zh={counts_zh[0]}"
        f" links en={counts_en[1]} zh={counts_zh[1]}",
        verdict,
        "",
    ]
    return "\n".join(head + entries).rstrip() + "\n"


def run_parity(path_a: str, path_b: str) -> int:
    """Compare two existing paths for fence+link count parity.

    Two files -> one pair. Two dirs -> every matching relative `*.md` path
    (a rel path present in only one dir is a mismatch). Exit 0 = all pairs
    parity-equal, 1 = any mismatch, 2 = usage error.
    """
    a, b = Path(path_a), Path(path_b)
    if not a.exists() or not b.exists():
        print(f"PARITY_USAGE path not found: {path_a if not a.exists() else path_b}")
        return 2
    if a.is_file() and b.is_file():
        pairs = [(a, b)]
    elif a.is_dir() and b.is_dir():
        rels_a = {p.relative_to(a).as_posix() for p in a.rglob("*.md")}
        rels_b = {p.relative_to(b).as_posix() for p in b.rglob("*.md")}
        pairs = [(a / r, b / r) for r in sorted(rels_a | rels_b)]
    else:
        print("PARITY_USAGE need two files or two directories")
        return 2
    mismatches = 0
    for pa, pb in pairs:
        if not pa.exists() or not pb.exists():
            missing = pa if not pa.exists() else pb
            print(f"PARITY_MISMATCH missing {missing} {pa} {pb}")
            mismatches += 1
            continue
        try:
            ta = pa.read_text(encoding="utf-8")
            tb = pb.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            print(f"PARITY_USAGE cannot read {pa} / {pb}: {e}")
            return 2
        ca, cb = pair_counts(ta), pair_counts(tb)
        verdict = parity_verdict(ca, cb)
        if verdict == "PARITY_OK":
            print(f"{verdict} {pa} {pb} fences={ca[0]} links={ca[1]}")
        else:
            print(f"{verdict} {pa} {pb}")
            mismatches += 1
    if a.is_dir():
        print(f"{len(pairs)} pair(s): {len(pairs) - mismatches} ok, {mismatches} mismatch")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
