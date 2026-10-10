# Batch 7 (Visualization) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-7 visualization docs (`Visualization-Plotting`, `plot-gallery` + `Visualization-Plotting-Examples`) from `docs/*.md` / `docs/examples/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; then batch acceptance. **The Audio pair is OUT OF SCOPE (register item 44 — user decision pending)** and batch-8 platform docs are out of scope. See §0.

**Architecture:** Same pipeline as batches 1–6 (`...batch1-core-types.md` … `...batch6-signal-timeseries.md` — all executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch 7 has no codegen task and no HPC purge (stale grep measured 0 on all 3 sources). Unique wrinkles this batch: register item 6 (`plot-gallery` quality-raising is the task itself), an unclosed source fence in the examples doc (must be fixed pre-split), 80 complete examples with ZERO imports (compile gate will fail until they are added), and a set of broken `Plots`/`ThemeManager` APIs discovered at plan time (§0 probes).

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows, scratch javac/run outside the repo.

---

## 0. Scope, adjudications, and plan-time probe findings

### 0.1 In scope (3 source docs, all measured 2026-10-07 at tip `063446c`)

| Source (delete at its commit) | Create | Lines | fence markers | java | complete (class+main) | fragments | other | h2 | mixed h2 | mixed all-headings | links in source | images | TODO-i18n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `docs/Visualization-Plotting.md` | `docs/en\|zh/Visualization-Plotting.md` | 2116 | 174 | 86 | **0** | 86 | 1 xml + 87 bare closers | 19 | 19 | **149** (every heading) | 92 | 56 | 0 |
| `docs/plot-gallery.md` | `docs/en\|zh/plot-gallery.md` | 57 | 10 | 5 | 0 | 5 | 5 bare closers | 6 | 0 | 1 (H1 only) | 0 | 0 | 0 |
| `docs/examples/Visualization-Plotting-Examples.md` | `docs/en\|zh/examples/…` | 2477 | 159 | 80 | 80 claimed / **79 extracted** | 0 | 79 bare closers — **1 opener unclosed (L1292)** | 15 | 15 | 115 (every heading) | 0 | 0 | 0 |

Notes on the measured table (all numbers above come from scripts re-run at plan time; controller numbers are cross-checks only — controller's "21 h2" for Visualization-Plotting is superseded by the measured **19 h2 + 66 h3 = 85 section headings**, plus 64 deeper headings = 149 total):

- **Fence arithmetic:** Visualization-Plotting = 86 ` ```java ` + 1 ` ```xml ` + 87 bare ` ``` ` closers = 174 markers, 87 balanced pairs. plot-gallery = 5 java + 5 bare = 10 markers, 5 pairs. Examples = 80 ` ```java ` openers + 79 bare closers = 159 markers → **one unclosed java fence** (see Task 3 Step 1).
- **Complete classes:** Visualization-Plotting and plot-gallery have **ZERO** complete classes — every java fence is a fragment (the compile harness never sees them; Playbook A rule 7 hand-verifies each). Examples: 80 `public class` declarations (one name duplicated: `StyleExpressionExample` ×2 — extractor renames to `DocSnip<hash>` so duplicates are harmless), 79 extracted blocks today because the unclosed fence at L1292 merges two classes into one block; after the pre-split closer is added expect **80 balanced pairs / 80 complete classes / 0 fragments**.
- **ZERO imports in the examples doc** (measured `import ` lines = 0). Migrated neighbors carry imports (e.g. `docs/en/examples/Time-Series-Examples.md` has 64). The compile gate requires imports on every complete example — Task 3 must add them (see probe C).
- **plot-gallery headings are Chinese-only slash pairs** (`## 分组 / 语法`, `## 坐标 / 大数据`, `## 导出 / 交互`) that look bilingual but both sides are Chinese — the split cannot route them as translation pairs. Quality pass (this batch's register item 6) rewrites them into proper single-language headings.
- **H1 forms:** all three sources use the parenthetical form (`# 数据可视化 (Data Visualization)`, `# plot 图库（gallery）`, `# 数据可视化使用示例 (Data Visualization Examples)`). Quality pass must produce a native single-language H1 per tree (strip the parenthetical).
- **Images (56 in Visualization-Plotting):** `images/*.png` relative to `docs/` — after landing under `docs/en|zh/` the path must become `../images/*.png` in BOTH trees (images stay in `docs/images/`, shared).
- **Source-code links (5 unique `../src/main/java/...` targets):** `IPlot.java`, `I3dPlot.java`, `Plots.java`, `ColorPalette.java`, `echarts/EchartsThemeManager.java`, `javafx/JavaFxThemeManager.java` — from `docs/en|zh/` these need `../../src/main/java/...`.
- **Self-anchor links (27 in Visualization-Plotting):** `./Visualization-Plotting.md#<中文-heading-slug>` used by the chart-gallery table (:108–:142). Anchors are **hand-verified per tree** (design §6: `check_doc_links.py` validates files, NOT anchors). EN tree anchors are derived from the EN heading text after the split; ZH tree from the ZH heading text. Do not copy the legacy slug across trees.
- **Stale-content grep measured 0 hits** on all 3 sources (`HpcGraphExecutor|tryHpcExecute|HpcAutodiff|Java 21|column-major|列主序|MCLP/README.md|MCQP/README.md|DML/README.md`). No HPC purge task this batch; the quality pass must not reintroduce any.
- **`new Rere` measured 0** on all 3 sources. Facade style is already `Plots.*` — keep it (Playbook A rule 9).

### 0.2 Out of scope (do not absorb)

- **`docs/Audio-Operations.md` + `docs/examples/Audio-Examples.md`** — register item 44, user decision pending (deleted-at-`8afa37c` package / docs-added-at-`20addc3` / gates structurally impossible). Leave both files and their 4 tree-README links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`) **exactly as-is**. Do not migrate, do not rewrite, do not delete. Capstone evaluates the batch without touching them.
- **Batch-8 platform docs:** `API-DESIGN-PHILOSOPHY.md`, `API-Reference.md`, `HPC-Performance.md`, `YSD-Model-Serialization.md` (+ the Audio pair if the user later approves). Measured: none of them link to any batch-7 target.
- **`promotion/`** (gitignored local file): opportunistic per register 17a, never blocking. Measured 0 hits for all 3 batch-7 names at plan time.
- **Library code (`src/`)** — never modified (CLAUDE.md §7f: fix the doc, never the library). Probe failures are documented as doc-side fixes + register observations.

### 0.3 Audio exclusion (adjudicated design deviation, carried from batch 6)

Design §4 row 6 said "Signal-Processing、Time-Series、Audio（+ 3 篇 examples）" and row 7 is "Visualization-Plotting、plot-gallery（+ 1 篇 example）". Batch 6 took the signal/time-series 4 of 6; batch 7 takes exactly the row-7 trio. The Audio pair is a **standing deferral**, not a batch-7 deviation — this plan simply does not mention it except as out-of-scope. Batch 7 must not silently absorb it (register item 44 closes only on user decision).

### 0.4 Execution-mode preamble (NEW for batch 7)

**Content preparation may run in PARALLEL; file landing and git commits are STRICTLY SERIAL.**

- **Parallel-safe (scratch staging outside the repo):** for each of the 3 docs independently — run the splitter into a scratch dir (NOT `docs/en|zh`), EN quality pass, ZH proofread against finished EN, per-pair gates (template / parity / purity / markers / stale), compile-and-run complete fences in a scratch dir. Three staging trees can proceed concurrently (e.g. `$TMP/batch7/T1`, `$TMP/batch7/T2`, `$TMP/batch7/T3`).
- **Strictly serial (single committer, task order T1 → T2 → T3):** copy the finished pair into `docs/en|zh`, apply link flips, run the global link gate, `git add` exact pathspec, `git rm` the legacy file in the SAME commit, commit. Reason: the global `check_doc_links.py` scan count changes with every landing (+2 files per doc), and the git index allows only one committer. A second committer staging in parallel would corrupt the atomicity check (`git diff --cached --name-only`).
- **Landing order T1 → T2 → T3 and transitional links — verified against the actual links (the "no transitional form needed if T1 lands first" claim is FALSE for this batch):**
  - T1's new `docs/en/Visualization-Plotting.md` **already contains** a forward link to the examples doc (legacy source `:11` → `./examples/Visualization-Plotting-Examples.md`). After the split it lives under `docs/en|zh/`, where `./examples/...` would resolve to `docs/en/examples/Visualization-Plotting-Examples.md` — which does not exist until T3. **T1 must author the transitional form `../examples/Visualization-Plotting-Examples.md`** (resolves to the still-living legacy `docs/examples/Visualization-Plotting-Examples.md`). T3 flips it to the in-tree form `examples/Visualization-Plotting-Examples.md`.
  - If T1's See Also links to `plot-gallery` (not yet migrated at T1 time), use transitional `../plot-gallery.md` (→ legacy `docs/plot-gallery.md`); T2 flips it to bare `plot-gallery.md`. **Recommended:** T1 does NOT link plot-gallery in See Also (there is no such link today); T2's plot-gallery See Also links back to `Visualization-Plotting.md` (already in-tree at T2 time) in direct form. Either way, record what was authored and flip it in the owning task.
  - T2's plot-gallery See Also, if it links the examples doc, uses transitional `../examples/Visualization-Plotting-Examples.md` until T3.
  - T3's examples See Also links the topic guide in direct in-tree form `../Visualization-Plotting.md` (topic already migrated in T1).
  - Net: exactly **one mandatory transitional pair** (T1 → examples forward link, flipped by T3), plus any See Also forward links the quality pass authors (owning task flips them).

### 0.5 Plan-time probe findings (NEW observations — register at batch close; do NOT silently drop the affected examples)

Probes compiled/ran 2026-10-07 in `C:/Users/lteb2/AppData/Local/Temp/b7-probe/` against `target/classes` + slf4j-api (outside the repo; library code untouched). Document each in the quality pass as a bilingual caution blockquote; register as new items.

- **Probe A — `ThemeManager.recommendTheme` / `ThemeManager.applyThemeToStyle` do not exist.** Used in examples §6.4 (`ThemeManagerExample`, legacy L1296/L1328). Measured compile errors: `找不到符号 方法 recommendTheme(String,String,String) 位置: 类 ThemeManager` and `applyThemeToStyle(PlotStyle,String)` likewise. `ThemeManager` exposes `getBuiltinTheme`/`registerCustomTheme`/`getBuiltinThemeNames`/`Theme` nested class and instance `setTheme`/`getCurrentConfig`/`getColorPalette` (verified in `src/main/java/com/yishape/lab/math/plot/ThemeManager.java`). **Doc-side fix:** rewrite §6.4 against the real API (e.g. `ThemeManager.THEME_*` constants + `Plots.of(w,h,theme)` + `PlotStyle` fluent setters), and add a caution blockquote naming the dead call shapes and the working alternative that was actually compiled/run. Do not invent facade methods.
- **Probe B — plot-gallery's `IPlot p` receiver is wrong for 4 of its 5 fences.** Measured compile errors on `IPlot p = Plots.ofSvg(640, 400)`: `histogram(IVector,boolean)`, `facetGrid(int,int,boolean,boolean)`, `maxScatterPoints(int)`, `interactiveHtml(boolean)` — none exist on `IPlot`. Reality: `hist(IVector,boolean)` lives on `Chart2d` (so `IPlot` has it); `histogram(IVector)` / `histogram(IVector,int)` / `facetGrid` / `maxScatterPoints` / `interactiveHtml` live **only on `SvgPlot`** (`svg/SvgPlot.java:451,465,1355,678,684`). Working alternative compiled AND ran (`P4_OK`): `SvgPlot p = Plots.ofSvg(640, 400); p.hist(data, true); p.facetGrid(2, 2, true, false); p.maxScatterPoints(2000); p.interactiveHtml(true);`. Note `histogram(data, fittingLine)` is wrong even on `SvgPlot` (no boolean overload) — the 2-arg `histogram` takes `int bins`.
- **Probe C — all 80 complete examples have ZERO imports.** Compile gate requires them (migrated neighbors carry explicit imports). Task 3 adds the minimal import set per fence (`Linalg`/`IVector`/`IMatrix`/`Plots`/`PlotStyle`/`SvgPlot`/`I3dPlot`/`ThemeManager`/`PlotAxisScale`/… as used). This is doc-side, mechanical but large — budget it.
- **Probe D (runtime facts to state honestly, not bugs):** `Plots.of(w,h)` default provider is **SVG** (probe `P1_OK class=SvgPlot`); `Plots.line(x,y)` static shortcut works (`P1b_OK`). `yishape-plot-ext` is a real optional dependency (also declared in root `README.md:184`) for ECharts/JavaFx — not present in local `.m2` (only `yishape-dl`, `yishape-math`, `yishape-math-gpu`, `yishape-math-hpc`); calling `Plots.ofEcharts()`/`Plots.ofJavaFx()` without it throws `PlotException` (source doc already says this — keep it). `ChartExport.toJson()` **throws on the SVG backend** (`ChartExport.java:6` javadoc) — plot-gallery's `p.toJson()` line must carry that caveat.
- **Probe E — duplicate class name** `StyleExpressionExample` appears twice in the examples doc (measured). Harmless under extractor rename, but a quality-pass smell: rename one if the two examples teach different things, or merge.

Caution magnitudes for any stochastic plot output quoted in text: multi-trial measured (≥8 draws), hedged with `≈`, never a single stochastic draw as a fixed number. Never attribute a failure to the wrong class (register 57 lesson). **Known-broken-at-HEAD APIs must NEVER be presented as working** — use the bilingual caution blockquote house style: broken call + measured failure + working alternative that is actually run.

### 0.6 Deferred-register dispositions for this batch

- **Register item 6 (plot-gallery content quality) → THIS batch, Task 2.** It was kept at HEAD only because the index references it. Task 2 is a substantive quality-raising pass, not a mechanical split.
- **Register item 9 (book/ rule):** `grep -rn 'plot-gallery\|Visualization-Plotting' book/` measured **ZERO hits** at plan time. Re-grep all 3 names in `book/` every task anyway; flip only when the target is deleted in THAT commit.
- **Register item 14 (atomicity) / 17 (b/c/d) / 24–26:** process lessons baked into Playbooks A/B/C.
  - 17a: `promotion/` measured 0 hits for batch-7 names — gitignored, never touched, never blocks.
  - 17b: legacy-form greps are SCOPED — `../X.md` FROM `docs/{en,zh}/examples/` toward a migrated tree file is a VALID in-tree form.
- **Register item 24 (string literals):** data-bearing literals (chart titles compared/counted, theme names, file paths, axis labels used as map keys) byte-identical EN==ZH; pure println/presentation labels translatable. Plot example titles like `"我的第一个图表"` are presentation labels (translatable); theme constants like `"dark"` / `ThemeManager.THEME_SEABORN` are data (not translatable).
- **Register item 25 (plan numbers measured):** every count in this plan was measured by running the command at tip `063446c`. Subagents re-measure and report actuals, never assume.
- **Register item 26 (mvn fallback):** plain → `+ -Dmaven.compiler.encoding=UTF-8` → `mvn compile -q && mvn surefire:test -Dtest=...`. Record which was used.
- **Register item 39 (zh_fence gate):** write measured numbers + per-hit adjudication, never "exit 0". **Current measured summary (2026-10-07): `url=0 value-literal=51 math-notation=94 commented-out-code=10 english-prose=13`.** The 13 english-prose = 8 known FPs in `docs/zh/examples/Autodiff-Examples.md` (item 39 baseline) + 5 from batch-6 `docs/zh/Time-Series-Analysis.md:559,:569,:743,:744,:745` (`r[0], r[1], ..., r[p]` / `[a1, ..., ap]` / `temperature` / `humidity` / `pressure` — math/API identifiers, adjudicated FP, out of batch-7 scope). Acceptance reports the measured number and adjudicates every NEW hit individually.
- **Items 45–60** are signal/time-series-side and mostly NOT in batch-7 scope; the honesty RULE (never present broken APIs as working) applies universally. If a `Plots.*` example is found broken during authoring, register it in this plan's §0 style as a new observation — do not silently drop it.
- **batch-2 cosmetic drift rule:** do NOT retrofit earlier batches; this batch applies its OWN consistent style.

---

## Context you need (read before any task)

### Tooling inventory (green at plan time 2026-10-07, tip `063446c` — re-measure in Task 0)

| Tool | Command | Green value (measured 2026-10-07) |
|------|---------|-----------------------------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface → `scanned 60 file(s): 0 fixed, 0 unresolved` (= 2 roots + 29 en + 29 zh). Progression: **62 (T1) → 64 (T2) → 66 (T3) → 66 (T4)** = 2 roots + 32 en + 32 zh |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never tree READMEs.** Acceptance command `find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md'` → **54** now → **56 (T1) → 58 (T2) → 60 (T3/T4)** |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | dir-mode → `29 pair(s): 29 ok, 0 mismatch`. Progression: **30 → 31 → 32** at T4. Per-doc gate = single-pair run |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/en` run → `switcher=28 string-literal-only=127 HAN-OUTSIDE-STRINGS=0`. switcher grows +1 per migrated doc → **31** at acceptance |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/zh` run → `url=0 value-literal=51 math-notation=94 commented-out-code=10 english-prose=13`. **Gate = report the measured number and adjudicate every NEW hit — never write "exit 0"** |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` green (26+4+1). Fallback order (item 26): (1) plain; (2) `+ -Dmaven.compiler.encoding=UTF-8`; (3) `mvn compile -q && mvn surefire:test -Dtest='...'` — record which used |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns (Windows console mangles CJK) | — |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**. For parallel staging, point `--en-out/--zh-out` at the scratch tree first; only copy into `docs/en|zh` at landing time.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

All 3 batch-7 sources contain ZERO markers and ZERO `无法拆分` blocks at plan time (measured) — but the split may still GENERATE them. Enumerate from the split report.

### Standing rulings carried forward

- **String literals (item 24):** data-bearing literals EN==ZH byte-identical; presentation labels translatable. Plot example chart titles are presentation; theme names / API enum strings are data.
- **Anchors are hand-verified per tree** — `check_doc_links.py` validates files, NOT anchors. Visualization-Plotting carries 27 self-anchor links whose heading text changes on split; every anchor must be re-derived and checked against the actual heading in THAT tree.
- **Plan numbers are measured (item 25)** — every count below was measured by the controller on 2026-10-07 at tip `063446c`; subagents re-measure and report actuals, never assume.
- **EN/ZH parity gate (N7):** fence-internal `](target)` shapes identical between trees; `--parity` counts them. Item 4: a quality-round comment translation that adds/removes `](…)` can trip a false PARITY_MISMATCH; diff link shapes, fix real asymmetry, never pad.
- **Two-phase cross-links (batch-3 proven):** when doc A links doc B and B migrates later in the same batch, A's commit keeps the transitional form; B's own commit flips A's link (A gets re-staged in B's commit — expected and correct).

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1 (strip the parenthetical); switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`Plots` for all three); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; topic docs get an `## Examples` / `## 示例` section linking `examples/<Name>-Examples.md` (two-phase form while the target is legacy — see Task notes), and the example doc links back to its topic guide; `## See Also` / `## 相关文档` links meaningful up/downstream docs. For an example doc, Quick Start = the smallest complete example in the file. For plot-gallery, Quick Start = one complete SVG-saved chart class.
   - **What the sources already have vs what quality pass ADDS (measured h2 inventory):**
     - `Visualization-Plotting.md`: has `概述 / Overview`, `文档导航 / Reading Guide` (a summary table, NOT an anchored TOC), `快速上手 / Quick Start` (multi-snippet fragments, NOT a complete class), `核心类`, `主要实现类`, `3D数据可视化`, `基础图表`…`完善图表`, `图表配置`, `输出和保存`, `样式系统`, `性能特性`, `最佳实践`, `注意事项`, `扩展性`, `应用场景` — **ADD `## Table of Contents` (anchored) + `## See Also`**; **UPGRADE Quick Start to one complete runnable class**; keep Reading Guide as a prose nav if useful or fold into TOC.
     - `plot-gallery.md`: has 6 Chinese-only slash headings (`基础`, `统计`, `分组 / 语法`, `坐标 / 大数据`, `导出 / 交互`, `设计文档`) — **ADD switcher + `## Table of Contents` + `## Quick Start` (complete class) + `## See Also`**; rewrite headings to proper single-language forms; this is the item-6 quality-raising task (see Task 2).
     - `Visualization-Plotting-Examples.md`: has `概述 / Overview` + `文档目录 / Table of Contents` (summary table, **no anchors**) + 9 part headings (`第一部分… (Part 1 …)` parenthetical) + `高级配置和自定义` + `错误处理和性能优化` + `总结 / Summary` + `学习路径建议 / Learning Path Recommendations` — **ADD `## Quick Start` (smallest complete example) + `## See Also`**; keep/upgrade TOC with per-tree hand-verified anchors.
     - H1 forms: all three use parenthetical `# 中文 (English)` — verify the split yields a single-language H1 per tree; if the script cannot resolve the parenthetical form cleanly, fix the H1 in the quality pass (markers resolved, both trees native).
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated (item 24 distinction).
5. **Stale content must not survive.** The batch-5 HPC purge list does NOT apply here — Playbook C grep measured **0 hits on all 3 sources**; the quality pass must not reintroduce any. Also fix in-pass: broken links, wrong years, competitor-library dependency claims, `Java 21`→`Java 25` if any slip in.
6. **N7 watch**: comment translation must keep fence-internal `](target)` shapes identical between trees. If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read `Plots.java` / `IPlot.java` / `Chart2d.java` / `ChartStyleConfig.java` / `ChartExport.java` / `svg/SvgPlot.java` / `I3dPlot.java` / `ThemeManager.java` / `PlotStyle.java`), and recompute every numeric claim in comments (`// ≈0.975` style — `≈` for float results, `=` only for exact values). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo (slf4j-api jar needed at runtime: `~/.m2/repository/org/slf4j/slf4j-api/1.7.36/slf4j-api-1.7.36.jar`).
   - **Measured broken APIs (quality pass MUST fix doc-side + caution blockquote, §0.5 probes A/B):**
     - `ThemeManager.recommendTheme(String,String,String)` / `ThemeManager.applyThemeToStyle(PlotStyle,String)` — do not exist (examples §6.4). Rewrite against real `ThemeManager` API.
     - `IPlot.histogram(IVector,boolean)` — does not exist anywhere. Real: `Chart2d.hist(IVector,boolean)` (on `IPlot`) or `SvgPlot.histogram(IVector)` / `histogram(IVector,int)`.
     - `IPlot.facetGrid` / `IPlot.maxScatterPoints` / `IPlot.interactiveHtml` — `SvgPlot`-only. Declare `SvgPlot p = Plots.ofSvg(...)` (or cast) in plot-gallery.
   - **Imports (probe C):** every complete example must carry explicit imports. Mechanical, large (80 classes in the examples doc).
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals left in a ZH file, English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.
9. **Facade style:** newly authored prose and every Quick Start uses the `Plots` static facade (`Plots.of(...)`, `Plots.ofSvg(...)`, `Plots.of3d(...)`, `Plots.line(...)`, `Plots.setProvider(PlotProvider.Echarts)`) — CLAUDE.md: 外部调用一律使用 `Linalg`/`AD` 等静态工厂，禁止 `new RereXXX()`. `new SvgPlot(w,h)` is a legitimate public constructor (not a `Rere*` impl) and is documented in plot-gallery — keep it, but prefer `Plots.ofSvg` in newly authored prose. Never invent a facade overload.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch7)

**Process ONE doc fully (split → quality pass → gates → commit) before landing the next. Serial landing is a commit-atomicity requirement.** Content prep may be staged in parallel (§0.4) but landing/commits are T1 → T2 → T3.

```bash
# 1. split (deterministic; overwrites drafts — NEVER re-run after the quality pass)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# examples variant: docs/examples/<Name>.md -> docs/en/examples/<Name>.md, docs/zh/examples/<Name>.md

# 2. quality-pass both trees per Playbook A (report at target/doc-split-report/<Name>.report.md;
#    read it first — enumerate every marker and 无法拆分 block)

# 3. template check (content file only — NEVER tree READMEs)
python scripts/check_doc_template.py docs/en/<Name>.md docs/zh/<Name>.md

# 4. parity (hard gate)
python scripts/split_bilingual_docs.py --parity docs/en/<Name>.md docs/zh/<Name>.md

# 5. purity
python scripts/han_purity_scan.py docs/en/<Name>.md
python scripts/zh_fence_comment_scan.py docs/zh/<Name>.md

# 6. no markers left
grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md   # expect empty

# 7. links: flips are MANUAL and EXACT (the per-task flip lists below); then verify:
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py                          # 0 unresolved, exit 0
#   expected scan count grows +2 per migrated doc: T1 → 62, T2 → 64, T3 → 66

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   fallback order: + -Dmaven.compiler.encoding=UTF-8, then mvn compile && surefire:test
#   expect Tests run: 31 green either way

# 8b. book/ + cross-ref flip (register item 9): re-grep ALL 3 batch-7 names every task
#     (book/, root READMEs, tree READMEs, tree docs, remaining legacy files); flip a hit
#     ONLY when the link target is deleted in THIS commit (else leave for its task):
grep -rn 'Visualization-Plotting\.md\|plot-gallery\.md\|Visualization-Plotting-Examples\.md' \
    README.md README.zh-CN.md book/ docs/*.md docs/examples/*.md docs/en docs/zh
#   (drop each name from the pattern as it migrates; promotion/ is gitignored — ignore it)

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus the exact flips from the per-task list. If a NOT-yet-committed doc's
#   files appear → STOP, unstage them (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch7): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

**Links to not-yet-migrated docs** (`../examples/Visualization-Plotting-Examples.md` from T1/T2, `../Audio-Operations.md`, batch-8 platform docs) keep pointing at legacy files until their task — correct, do not flip.

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

Measured 0 hits on all 3 batch-7 sources at plan time (no HPC purge task this batch). Also empty: `grep -n 'new Rere'` on all 3 sources.

### Known reference targets (links INTO these docs — measured flip matrix, 2026-10-07)

Link-form conventions (verified against migrated neighbors): root `README.md` → `docs/en/<Name>.md` / `docs/en/examples/<Name>.md`; root `README.zh-CN.md` → `docs/zh/…`; tree files → same-dir bare form (`Visualization-Plotting.md`, `plot-gallery.md`, `examples/<Name>.md` — no `./`, no `../` after flip). From `docs/{en,zh}/examples/` toward a tree topic file: `../<Name>.md`.

**Task 1 — Visualization-Plotting (6 flips, target dies THIS commit):**
- `README.md:752` → `docs/en/Visualization-Plotting.md`
- `README.zh-CN.md:752` → `docs/zh/Visualization-Plotting.md`
- `docs/en/README.md:44` — **TOPIC link only** (line also holds the Examples link → that half stays transitional)
- `docs/en/README.md:69` — table row
- `docs/zh/README.md:40` — **topic link only** (Examples half stays transitional)
- `docs/zh/README.md:65` — table row

**Task 2 — plot-gallery (2 flips):**
- `docs/en/README.md:70` → table row
- `docs/zh/README.md:66` → table row
- **No root README entry exists for plot-gallery (measured) — do NOT add one** (root READMEs are split-only per design §0/batch-0; the missing entry is pre-existing).
- Plus any See Also forward link to plot-gallery that Task 1 authored (§0.4 — recommended: none).

**Task 3 — Visualization-Plotting-Examples (4 flips + 1 two-phase):**
- `README.md:770` → `docs/en/examples/Visualization-Plotting-Examples.md`
- `README.zh-CN.md:770` → `docs/zh/examples/Visualization-Plotting-Examples.md`
- `docs/en/README.md:44` — **EXAMPLES link** (second link on the line; Task 1 already flipped the topic half)
- `docs/zh/README.md:40` — examples link
- **+ Task 1's forward Examples link** inside the two Visualization-Plotting tree files: `../examples/Visualization-Plotting-Examples.md` → `examples/Visualization-Plotting-Examples.md` (two-phase; those 2 files are re-staged — expected and correct)

**Two-phase pairs created by NEW authored text:** Task 1's `## Examples` section links `../examples/Visualization-Plotting-Examples.md` (transitional until Task 3). Task 2's See Also, if it links the examples doc, same transitional form. Example docs link back to their topic guide in direct in-tree form (`../Visualization-Plotting.md` — topic already migrated).

**Not flipped this batch (correct as-is):** all Audio links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`), links to remaining legacy batch-8 docs, `promotion/` (gitignored, item 17a), `book/` (zero hits). Visualization-Plotting's 27 self-anchor `./Visualization-Plotting.md#…` links and 56 `images/*.png` links are **intra-file / path rewrites**, not flip sites — handled in the quality pass (path prefix change + per-tree anchor re-derivation).

### API context (verified against source on disk 2026-10-07 — re-verify, do not assume)

- **`Plots` facade** (`com.yishape.lab.math.plot.Plots`): static factory methods, NOT a `Rere*` class. Key surface: `of()` / `of(w,h)` / `of(w,h,theme)` / `of(PlotProvider)`, `of3d()` / `of3d(w,h)` / `of3d(w,h,theme)`, `ofJavaFx*`, `ofEcharts*`, `ofSvg()` / `ofSvg(w,h)` / `ofSvg(w,h,theme)` / `svg(w,h)`, `setProvider(PlotProvider)` / `setProvider3d(PlotProvider3d)`, `theme(String)` / `setTheme(String)`, plus static shortcuts `line/scatter/pie/bar/hist/boxplot/polarBar/…`. **Default provider is SVG** (probe `P1_OK class=SvgPlot`). `Plots.ofEcharts()`/`ofJavaFx()` require the optional `yishape-plot-ext` artifact and throw `PlotException` without it.
- **`IPlot`** = `extends Chart2d, ChartStyleConfig, ChartExport, Serializable`. Chart methods (`line/scatter/bar/hist/boxplot/violinplot/candlestick/funnel/sankey/sunburst/themeRiver/tree/treemap/graph/parallel/heatmap/radar/gauge/ecdfplot/regplot/qqplot/pairplot/jointplot/kdeplot/errorbar/area/step/barh/barStacked/barWithTicks/scatterBubble/scatterGrouped/lineWithSecondaryY/subplot/subplots`) live on `Chart2d`. Style/config (`title/xlabel/ylabel/xscale/yscale/legend/size/theme/palette/…`) on `ChartStyleConfig`. Export (`show/saveAsHtml/saveAsSvg/saveAsPng/saveAsPdf/toBase64Svg/toBase64Png/toHtml/toJson`) on `ChartExport`.
- **`SvgPlot`** (`plot/svg/SvgPlot.java`, `public class SvgPlot implements IPlot`, public ctors `(w,h)`, `(w,h,theme)`): the built-in zero-dependency backend. **Extra methods NOT on `IPlot`:** `histogram(IVector)`, `histogram(IVector,int)`, `facetGrid(int,int,boolean,boolean)`, `maxScatterPoints(int)`, `interactiveHtml(boolean)`. `toJson()` on this backend throws (ChartExport javadoc).
- **`I3dPlot`**: `scatter3d/scatterBubble3d/line3d/density3d/bar3d/pie3d/hist3d/…`. Created by `Plots.of3d(...)`. Requires `yishape-plot-ext` for JavaFx/ECharts GL backends.
- **`ThemeManager`**: constants `THEME_DEFAULT/LIGHT/DARK/ACADEMIC/BUSINESS/MINIMAL/RAINBOW/VINTAGE/FUTURISTIC/SEABORN/COLORBLIND`; `getBuiltinTheme(String)`, `registerCustomTheme`, `getBuiltinThemeNames`, `getRegisteredThemeNames`, `createGradientTheme`, nested `Theme`. **NO `recommendTheme` / `applyThemeToStyle`** (probe A).
- **`PlotStyle`**: fluent `color/faceColor/alpha/lineStyle/lineWidth/marker/markerSize/label/fontSize/animation/setProperty` — all return `PlotStyle`.
- **Fragment-heavy docs:** Visualization-Plotting (86/86 fragments) and plot-gallery (5/5) are entirely hand-verified territory — Playbook A rule 7 applies fence-by-fence. Examples: 80 complete classes → compiled AND run in scratch outside the repo; annotated outputs must match actual runs (backend-portable — reword any result that is seed/backend-dependent after checking 3 runs). **`.show()` is interactive** — for run-probes use `saveAsSvg`/`saveAsPng` to a temp file instead of `show()`, or the probe hangs on a display.

---

## Tasks

### Task 0: Pre-flight

**Files:** none

- [ ] **Step 1: Confirm the harness is still green before touching anything**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/check_doc_template.py --self-test            # 7/7 passed
python scripts/han_purity_scan.py --self-test               # self-test failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # self-test failures: 0
python scripts/check_doc_links.py                           # scanned 60 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # 332+ pre-existing WIP files — untouched by us
git log --oneline -3                                        # batch-6 chain intact, tip 063446c
git status --porcelain -- docs/ README.md README.zh-CN.md  # empty — all batch-7 targets clean
ls docs/*.md | wc -l                                        # 7; docs/examples/*.md → 2
grep -rn 'Visualization-Plotting\.md\|plot-gallery\.md\|Visualization-Plotting-Examples\.md' book/   # expect empty
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/Visualization-Plotting.md docs/plot-gallery.md docs/examples/Visualization-Plotting-Examples.md   # expect empty
grep -n 'new Rere' docs/Visualization-Plotting.md docs/plot-gallery.md docs/examples/Visualization-Plotting-Examples.md   # expect empty
python scripts/han_purity_scan.py docs/en | tail -1         # switcher=28 … HAN-OUTSIDE-STRINGS=0
python scripts/zh_fence_comment_scan.py docs/zh | tail -1   # … english-prose=13 (baseline, item 39)
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | wc -l   # 54
python scripts/split_bilingual_docs.py --parity docs/en docs/zh | tail -1   # 29 pair(s): 29 ok, 0 mismatch
```

Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: Visualization-Plotting (topic, 2116 lines — 86 java fragments + 1 xml, 19 h2, 149 mixed headings, 56 images)

**Files:**
- Delete: `docs/Visualization-Plotting.md`
- Create: `docs/en/Visualization-Plotting.md`, `docs/zh/Visualization-Plotting.md`
- Link flips (all targets that die THIS commit): the **6** sites in the Task-1 flip list above

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass per Playbook A). Watch:
  - **H1 parenthetical** `# 数据可视化 (Data Visualization)` → native single-language H1 per tree (`# Data Visualization` / `# 数据可视化`); switcher directly under it.
  - **ADD `## Table of Contents` (anchored) + `## See Also`** to both trees (neither exists in source). Quick Start exists (`快速上手 / Quick Start`) but its body is multi-snippet fragments — **UPGRADE it to one complete runnable class** (imports + `public class` + `main`) using `Plots.of(800, 600)` + `line` + `title/xlabel/ylabel` + `saveAsSvg` (avoid `.show()` in the compile gate; it is interactive). Positioning sentence names `Plots`.
  - **ADD an `## Examples` section** linking `examples/Visualization-Plotting-Examples.md` — **TWO-PHASE form `../examples/Visualization-Plotting-Examples.md`** (resolves to the still-living legacy; Task 3 flips it). Do NOT author `examples/...` yet (that path does not exist until T3 and would fail the link gate).
  - **Path rewrites (measured):** 56 × `images/*.png` → `../images/*.png`; 5 × `../src/main/java/com/yishape/lab/math/plot/...` → `../../src/main/java/...`.
  - **27 self-anchor links** `./Visualization-Plotting.md#<中文-slug>` in the chart-gallery table (:108–:142): keep the same-file form `./Visualization-Plotting.md#...` or `#...`, but **re-derive every anchor from the actual heading text in THAT tree** (EN slugs come from EN headings, ZH from ZH). `check_doc_links.py` does NOT verify anchors — hand-check each.
  - **149 mixed headings** (every heading is `中文 / English`) → clean single-language splits; verify each. The `文档导航 / Reading Guide` table is a summary, not an anchor TOC — either upgrade it into `## Table of Contents` with anchors or keep it as prose and add a separate anchored TOC.
  - **86 fragment fences → hand-verify every API claim** against `Plots.java` / `IPlot` / `Chart2d` / `ChartStyleConfig` / `ChartExport` / `svg/SvgPlot` / `I3dPlot` / `ThemeManager` / `PlotStyle` at HEAD. Convert any wrong receiver type (e.g. `IPlot p` then `p.maxScatterPoints` → declare `SvgPlot p`). The 1 `xml` fence (Maven dependency) keeps its tag; the `yishape-plot-ext` dependency claim is **true and consistent with root README** — keep it, and keep the "throws `PlotException` without it" note.
  - **0 complete fences in source** → Quick Start upgrade is the only complete class; compile AND run it in scratch outside the repo; annotated outputs must match.
  - **Numeric claims** in `性能特性` and every `// ≈…` comment → recompute (`≈` floats, `=` exact). Multi-trial (≥8) for anything stochastic; hedge with `≈`.
  - **Facade rule 9 + item 24 literals.** Chart titles used as labels are presentation (translatable); theme strings like `"dark"` are data (byte-identical EN==ZH).
  - ZH purity sweep (Playbook A rule 8). Mixed headings include table cells with `中文 / English` — split those too (item 24: data cells byte-identical).
- [ ] **Step 2:** Playbook B steps 3–8 (template → parity → purity → markers → links → mvn). Link scan must reach **62**, 0 unresolved.
- [ ] **Step 3:** Playbook B step 8b — flip the **6** Task-1 sites. Keep `docs/en/README.md:44` / `docs/zh/README.md:40` Examples halves transitional; do NOT touch plot-gallery or Audio links.
- [ ] **Step 4:** Playbook B step 9 — atomicity check (`git diff --cached --name-only` must show: `D docs/Visualization-Plotting.md`, the 2 new tree files, exactly the 6 flips — and NOTHING else; **7 paths total**), then commit `docs(batch7): migrate Visualization-Plotting to en/zh trees` with trailer `Co-Authored-By: Claude Code <noreply@anthropic.com>`. Never `git add -A` (332+ WIP files + `pom.xml` must never be staged).

---

### Task 2: plot-gallery (57 lines — 5 java fragments; **THIS IS THE REGISTER-ITEM-6 QUALITY-RAISING TASK**)

**Files:**
- Delete: `docs/plot-gallery.md`
- Create: `docs/en/plot-gallery.md`, `docs/zh/plot-gallery.md`
- Link flips: the **2** sites in the Task-2 flip list above (+ any Task-1 forward link if authored)

- [ ] **Step 1: SUBSTANTIVE QUALITY-RAISING PASS (register item 6) — not a mechanical split.** The legacy file is a thin API cheat-sheet (57 lines) kept at HEAD only because the index references it. The migrated pair must be a usable gallery guide. Required content upgrades (measured facts in §0.5 probes B/D):
  - **Full template:** native single-language H1 (`# Plot Gallery` / `# 绘图图库` — replace the mixed `# plot 图库（gallery）`), switcher under H1, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手` (one complete runnable class: `SvgPlot p = Plots.ofSvg(640, 400);` + `line` + `title` + `saveAsSvg("line.svg")`, with imports and `main`), `## See Also` / `## 相关文档` linking `Visualization-Plotting.md` (direct in-tree form — migrated in T1) and `examples/Visualization-Plotting-Examples.md` (direct in-tree from `docs/en/` → use `../examples/Visualization-Plotting-Examples.md` transitional until T3 if the See Also is authored here; flip in T3).
  - **Fix the broken call shapes (probe B) with bilingual caution blockquotes** (broken call + measured failure + working alternative actually run):
    - `IPlot p = Plots.ofSvg(...)` then `p.histogram(data, fittingLine)` → does not compile. Working: `p.hist(data, true)` (on `IPlot`) or `SvgPlot p` + `p.histogram(data)` / `p.histogram(data, bins)`.
    - `p.facetGrid(2,2,true,false)` / `p.maxScatterPoints(2000)` / `p.interactiveHtml(true)` → `SvgPlot`-only; declare `SvgPlot p = Plots.ofSvg(...)`.
  - **Honesty notes (probe D):** `p.toJson()` **throws on the SVG backend** (`ChartExport.java:6`) — state that, do not present it as working. `saveAsPdf` is "vector-first, raster fallback" (source comment) — keep with that precision. `Plots.of()` default is SVG.
  - **Strip internal tracking labels** `// T1`…`// T10` from fence comments (they are audit tickets, not reader content); keep the reader-meaningful part of each comment.
  - **`## 设计文档` section lists `private_docs/...` paths** — those files are private and not part of the public doc tree. Either drop the section or reframe it as "internal design notes (not shipped)" without linking paths that readers cannot open. Do not present private paths as user documentation.
  - **Headings are Chinese-only slash pairs** (`分组 / 语法`, `坐标 / 大数据`, `导出 / 交互`) that look bilingual but both sides are Chinese — rewrite to proper single-language headings per tree (e.g. EN `## Grouping grammar` / `## Coordinates and large data` / `## Export and interaction`; ZH `## 分组语法` / `## 坐标与大数据` / `## 导出与交互`).
  - **Add imports** to every fence that will be complete-class-ified; the 4 remaining fragments keep their fragment form but get hand-verified signatures (Playbook A rule 7). All plot-gallery fences are currently fragments (0 complete) — after the quality pass, Quick Start is the complete class; other fences may stay fragments if they are honest API excerpts.
  - Facade rule 9 (`Plots.ofSvg` preferred; `new SvgPlot(w,h)` is a valid public ctor — keep one example of it with a note). Item 24 literals (`"line.svg"` paths are data).
  - ZH purity sweep.
- [ ] **Step 2:** Playbook B steps 1–2 for the split-produced pair **only after** the quality content above is written into EN and proofread into ZH. (If you already ran the splitter into scratch, fold the quality pass into those drafts; do not re-run the splitter.)
- [ ] **Step 3:** Playbook B steps 3–8 (template → parity → purity → markers → links → mvn). Link scan must reach **64**.
- [ ] **Step 4:** Playbook B step 8b — flip the **2** Task-2 sites. Audio untouched.
- [ ] **Step 5:** Playbook B step 9 — atomicity (`D docs/plot-gallery.md` + 2 new files + exactly the 2 flip sites in `docs/en/README.md` + `docs/zh/README.md`, nothing else; **5 paths** minimum — if Task 1 authored a forward See Also link to plot-gallery, those Visualization-Plotting tree files are also re-staged → **7 paths**) → commit `docs(batch7): migrate plot-gallery to en/zh trees`.

---

### Task 3: Visualization-Plotting-Examples (examples, 2477 lines — 80 java fences, 1 unclosed source fence, 80 complete classes, 0 imports)

**Files:**
- Delete: `docs/examples/Visualization-Plotting-Examples.md`
- Create: `docs/en/examples/Visualization-Plotting-Examples.md`, `docs/zh/examples/Visualization-Plotting-Examples.md`
- Link flips: the **4** sites in the Task-3 flip list + **Task 1's forward Examples link** (two-phase) = **5 flip sites** (Visualization-Plotting tree files re-staged — expected)

- [ ] **Step 1: FIX THE SOURCE FENCE BEFORE SPLITTING (batch-7 unique step, same class of bug as batch-6 Task 3's 4-backtick anomaly).** Measured anomaly: the ` ```java ` opener at legacy **L1292** (`ThemeManagerExample`) is **never closed** — the class ends at L1341, then L1343 `---`, L1345 `## 第七部分…`, L1347 `### 7.1…`, and L1349 opens another ` ```java ` (`FinancialDataAnalysisExample`). Under CommonMark AND under `DocSnippetExtractor`'s close-run≥open-run rule, the L1292 fence swallows the Part 7 heading and merges two classes into one block (extraction yields 79 blocks for 80 `public class` declarations). **Edit the legacy source in place: add a bare ` ``` ` closer after L1341** (before the `---` at L1343). This is a source-content bugfix done pre-split in the working file; the source is deleted in the final commit, no separate commit needed. Re-enumerate fences after the edit (expect: **80 balanced ` ```java `/` ``` ` pairs, 160 markers**) before running the splitter. Do not touch any other fence — the other 79 pairs are balanced (measured).
- [ ] **Step 2:** Playbook B steps 1–2 (split + quality pass). Watch:
  - **ADD `## Quick Start` (smallest complete example — e.g. `FirstChartExample` upgraded with imports and `saveAsSvg` instead of `show()`) + `## See Also`**. TOC exists (`文档目录 / Table of Contents`) but is a **summary table with no anchors** — keep the summary and/or add per-tree hand-verified anchors (anchors are hand-verified per tree; `check_doc_links.py` does NOT check anchors).
  - **Add imports to ALL 80 complete examples (probe C).** Measured 0 `import ` lines at HEAD; migrated neighbors carry them. Minimal set per fence (typically `com.yishape.lab.math.linalg.Linalg`, `IVector`, `IMatrix`, `com.yishape.lab.math.plot.Plots`, `PlotStyle`, `IPlot`, `svg.SvgPlot`, `I3dPlot`, `ThemeManager`, `PlotAxisScale`, plus `java.util.List`/`Arrays` where used). Without imports the compile gate fails catastrophically.
  - **Probe A (ThemeManager) — rewrite §6.4** against the real API with a bilingual caution blockquote (broken `ThemeManager.recommendTheme` / `applyThemeToStyle` + measured compile error + working alternative actually run). Do not silently drop the example; do not invent facade methods.
  - **80 complete fences → compile AND run in scratch outside the repo**; annotated outputs must match actual runs (3-run stability check for any stochastic result). Replace `.show()` with `saveAsSvg`/`saveAsPng` in run-probes to avoid hanging on a display. 0 fragments expected after the L1292 closer fix (verify; if any remain, hand-verify).
  - **Duplicate class name** `StyleExpressionExample` ×2 (measured) — rename one or merge; cosmetic but avoids reader confusion.
  - Example-doc rule: See Also links back to the topic guide in direct in-tree form — from `docs/en/examples/`, the topic file is `../Visualization-Plotting.md` (resolves to `docs/en/Visualization-Plotting.md`). Match the exact form used by already-migrated example docs (e.g. `docs/en/examples/Time-Series-Examples.md` See Also). If See Also also links `plot-gallery`, from `docs/en/examples/` that is `../../plot-gallery.md` → use `../plot-gallery.md` only if still transitional; at T3 time plot-gallery is already migrated → direct form `../plot-gallery.md` resolves to `docs/en/plot-gallery.md`. **Verify the resolved path before committing** (register 59 lesson: `../X.md` from `examples/` toward a sibling example is wrong; toward a topic one level up is right).
  - Mixed headings (115 total, 15 h2 + 61 h3 all bilingual) — the 9 part headings are long parenthetical `第一部分：入门基础 (Part 1 - Getting Started)` forms; verify clean single-language splits.
  - Facade rule 9 + item 24 string literals (chart titles presentation; theme strings data).
  - Numeric claims in comments → recompute; multi-trial ≥8 for stochastic.
- [ ] **Step 3:** Playbook B steps 3–8. Link scan must reach **66**.
- [ ] **Step 4:** Playbook B step 8b flips — the **4** Task-3 sites + Task 1's forward link (Visualization-Plotting tree files re-staged — expected). Root READMEs flip only `:770` each; plot-gallery links stay as authored; Audio untouched.
- [ ] **Step 5:** Playbook B step 9 — atomicity (`D docs/examples/Visualization-Plotting-Examples.md` + 2 new files + exactly **5** flip sites spanning **6** modified files — 4 inbound (`README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`) + the two-phase forward link in BOTH `docs/en/Visualization-Plotting.md` and `docs/zh/Visualization-Plotting.md`; nothing else; **9 paths** total) → commit `docs(batch7): migrate Visualization-Plotting-Examples to en/zh trees`.

---

### Task 4: Batch-7 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 7 - 2 = 5   (batch 7 deletes Visualization-Plotting + plot-gallery; Audio + 4 batch-8 remain)
ls docs/examples/*.md | wc -l     # 2 - 1 = 1   (Audio-Examples remains)
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Visualization-Plotting.md && test ! -f docs/plot-gallery.md && test ! -f docs/examples/Visualization-Plotting-Examples.md && echo LEGACY_GONE
test -f docs/Audio-Operations.md && test -f docs/examples/Audio-Examples.md && echo AUDIO_UNTOUCHED
```

Expected: `5`, `1`, empty diff, `LEGACY_GONE`, `AUDIO_UNTOUCHED`. (Measured per item 25 — report actuals.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 60 markdown file(s): 0 problem(s), exit 0
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # switcher=31, HAN-OUTSIDE-STRINGS=0
python scripts/zh_fence_comment_scan.py docs/zh                # REPORT the measured summary line;
#   english-prose baseline = 13 (8 known FPs in docs/zh/examples/Autodiff-Examples.md item 39
#   + 5 adjudicated FPs in docs/zh/Time-Series-Analysis.md from batch 6, out of scope);
#   every NEW hit gets individually adjudicated (genuine → fix content; FP → document) — no blanket exit-0 claim
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
grep -rn 'new Rere' docs/en docs/zh                             # empty
```

- [ ] **Step 3: Parity all pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations Optimization-Algorithms MCLP-Operations MCQP-Operations Autodiff-Reference op_schema Signal-Processing Time-Series-Analysis Visualization-Plotting plot-gallery; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples Optimization-Examples MCLP-Examples Autodiff-Examples Signal-Processing-Examples Time-Series-Examples Visualization-Plotting-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
python scripts/split_bilingual_docs.py --parity docs/en docs/zh | tail -1   # 32 pair(s): 32 ok, 0 mismatch
```

Expected: 31× `PARITY_OK`, no FAIL lines (18 topic + 13 examples) + dir-mode `32/32`.

- [ ] **Step 4: Links + legacy-form checks**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 66 file(s): 0 fixed, 0 unresolved (2 roots + 32 en + 32 zh)
# legacy-form check — SCOPED (register item 17b): ../X.md FROM docs/{en,zh}/examples/ toward a migrated file is VALID
grep -rn '\.\./Visualization-Plotting\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # topic-level: expect empty
grep -rn '\.\./plot-gallery\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md             # expect empty
grep -rn '\.\./examples/Visualization-Plotting-Examples\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # empty
grep -rn 'docs/Visualization-Plotting\.md\|docs/plot-gallery\.md\|docs/examples/Visualization-Plotting-Examples\.md' README.md README.zh-CN.md book/ docs/en docs/zh   # empty — all flipped
grep -rn 'Visualization-Plotting\.md\|plot-gallery\.md\|Visualization-Plotting-Examples\.md' book/   # empty (item 9)
# audio links must STILL be present and point at legacy (deferral intact):
grep -n 'Audio-Operations\.md' docs/en/README.md docs/zh/README.md   # :47/:73 and :43/:69 remain
# image path check (Task 1 rewrites):
grep -n '](images/' docs/en/Visualization-Plotting.md docs/zh/Visualization-Plotting.md   # empty (must be ../images/)
# anchor spot-check (hand-verified, not scripted): open 3 gallery-table anchors in each tree
```

Note: links to NOT-yet-migrated Audio/batch-8 legacy docs remaining — correct.

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q   # Tests run: 31 (fallback order applies)
```

- [ ] **Step 6: Tool self-tests still green**

```bash
python scripts/split_bilingual_docs.py --self-test    # 61/61
python scripts/check_doc_links.py --self-test         # failures: 0
python scripts/check_doc_template.py --self-test      # 7/7
python scripts/han_purity_scan.py --self-test         # failures: 0
python scripts/zh_fence_comment_scan.py --self-test   # failures: 0
```

- [ ] **Step 7: Commit any acceptance fixes (ONLY if steps 1–6 surfaced changes)**

```bash
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only   # staged must be only acceptance fixes — anything unexpected = STOP and report
git commit -m "docs(batch7): acceptance fixes for Visualization docs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 7

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit, no WIP contamination (332+ files), fix-survival, register dispositions, plan-deviation evaluation — **especially the Task-3 pre-split source-fence fix (L1292 closer) and the §0.5 probe-driven API rewrites**, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-7 closed; **fold in the §0.5 probe findings as new items** (ThemeManager dead APIs; IPlot-vs-SvgPlot histogram/facetGrid/maxScatterPoints/interactiveHtml receiver split; examples 0-imports + duplicate `StyleExpressionExample`; plot-gallery item 6 quality-raising completed); dispose applied items (6, 9/14/17/24/25/26/39 as exercised); keep item 44 (Audio) open pending user decision.
3. Then batch 8 per design §4: `API-DESIGN-PHILOSOPHY.md`, `API-Reference.md`, `HPC-Performance.md`, `YSD-Model-Serialization.md` + the Audio pair **only if the user decides** (item 44). Batch 8 is the final batch and carries the global link total-check. Plan auto-written per standing authorization (2026-10-05: 「后续批次直接自动开写，别再问我」), no user confirmation. Batch 8 must NOT silently absorb the Audio question.
