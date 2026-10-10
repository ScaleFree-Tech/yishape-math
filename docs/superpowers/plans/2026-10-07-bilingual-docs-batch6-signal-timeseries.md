# Batch 6 (Signal / TimeSeries) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-6 signal/time-series docs (`Signal-Processing`, `Time-Series-Analysis` + `Signal-Processing-Examples`, `Time-Series-Examples`) from `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; then batch acceptance. **The Audio pair is DEFERRED out of this batch** — adjudicated design deviation, see §0.

**Architecture:** Same pipeline as batches 1–5 (`...batch1-core-types.md` … `...batch5-autodiff.md` — all executed and capstone-approved): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch 6 has no codegen task and no HPC purge (stale grep measured 0 on all 4 sources); its unique wrinkles are documented in §0 (Audio deferral) and Task 3 (malformed 4-backtick fences).

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows.

---

## 0. Scope and the Audio deferral (adjudicated design deviation)

**In scope (4 source docs, all measured 2026-10-07 at tip `ae38690`):**

| Source (delete at its commit) | Create | Lines | java fences | complete (class+main) | plain fences | images | links in source | h2 | mixed h2+ |
|---|---|---|---|---|---|---|---|---|---|
| `docs/Signal-Processing.md` | `docs/en\|zh/Signal-Processing.md` | 1456 | 31 | 2 | 0 | 0 | 0 | 11 | 84 |
| `docs/Time-Series-Analysis.md` | `docs/en\|zh/Time-Series-Analysis.md` | 918 | 4 (all fragments) | 0 | 19 (console output) | 0 | 0 | 10 | 61 |
| `docs/examples/Signal-Processing-Examples.md` | `docs/en\|zh/examples/…` | 681 | 10 (8× 3-backtick + **2× 4-backtick, Task 3 anomaly**) | 9 | 0 | 0 | 4 TOC anchors | 7 | 17 |
| `docs/examples/Time-Series-Examples.md` | `docs/en\|zh/examples/…` | 699 | 10 | 9 | 0 | 0 | 0 | 5 | 16 |

"mixed h2+" = headings at ANY level containing both CJK and ASCII (workload indicator for the EN pass). ZERO `TODO-i18n` markers and ZERO `无法拆分` blocks in the sources (measured — the split may still GENERATE markers; enumerate from the split report). The 4 "links" in SPEx are its own `#anchor` TOC entries (4 lines), not cross-file links.

**Audio deferral (design §4 row 6 says "Signal-Processing、Time-Series、Audio（+ 3 篇 examples）" — this batch takes 4 of those 6):**

- Repo fact: `com.yishape.lab.audio.*` (`Audios`, `AudioIO`, `AudioData`, …) was **pure-deleted at commit `8afa37c`** "0.5.0，算法完善版" (2026-05-18, verified ancestor of HEAD; no rename/add in that commit, no audio package, no `AudioInputStream`/`readWav` anywhere at HEAD, last commit touching `Audios.java` = the deletion).
- `docs/Audio-Operations.md` + `docs/examples/Audio-Examples.md` were added LATER at `20addc3` (2026-06-03, "0.5.0") and document the dead API present-tense (`AudioIO.readAudio("input.wav")`, `Audios.createNormalizeProcessor()`, `IAdvancedAudioProcessor` — none exist).
- Gates make migration structurally impossible: `DocExampleCompileTest` scans `docs/en|zh` only (legacy files are invisible to it today); migrating the pair would push its complete examples (references to nonexistent classes) into the compile gate, which must stay green — and CLAUDE.md §7f forbids "fixing" the library to make docs compile. A reality-reflecting rewrite would reduce the doc to a stub, which is not a migration.
- **Disposition this batch (per design §4 preamble「未进批次的旧文档原位不动」):** leave BOTH Audio docs exactly as-is, and do NOT touch their 4 tree-README links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`). Root `README.md`/`README.zh-CN.md` and `book/` have ZERO Audio-doc links (measured) — nothing to leave transitional there.
- The actual disposition (delete-as-stale / restore the audio package / rewrite around `Signals`) is a **user decision** → registered as item 44 at batch close. Batch 7/8 must not silently absorb it.

Capstone evaluates this as an adjudicated design deviation (batch-5 op_schema precedent): deviation is documented, minimal, and reversible (Audio files untouched).

---

## Context you need (read before any task)

### Tooling inventory (green at batch-5 acceptance 2026-10-07; controller-measured)

| Tool | Command | Green value |
|------|---------|-------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface run → `scanned 52 file(s): 0 fixed, 0 unresolved` (grows +2 per migrated doc: T1 → 54, T2 → 56, T3 → 58, T4 → **60** = 2 roots + 29 en + 29 zh) |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never tree READMEs.** Acceptance command: `find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md'` → **46** content files now → **54** at acceptance (46 + 2 per migrated doc) |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | dir-mode now → `25 pair(s): 25 ok, 0 mismatch` (24 content pairs + README pair). Progression: 25 → 26 (T1) → 27 (T2) → 28 (T3) → **29** (T4). Per-doc gate = single-pair run |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/en` run → `switcher=24 … HAN-OUTSIDE-STRINGS=0` (switcher grows +1 per migrated doc → 28 at acceptance) |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/zh` run → `url=0 value-literal=50 math-notation=91 commented-out-code=10 english-prose=8` — the 8 english-prose are ALL known false positives in `docs/zh/examples/Autodiff-Examples.md` (register item 39). **Acceptance gate = report the measured number and adjudicate every NEW hit individually — never write "exit 0"** |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` green (26+4+1), plain invocation worked 2026-10-07. **Fallback order (register item 26):** (1) plain first; (2) `+ -Dmaven.compiler.encoding=UTF-8`; (3) `mvn compile -q && mvn surefire:test -Dtest='...'`. WIP moves — record which fallback was used |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns | — |

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

(All 4 batch-6 sources contain ZERO markers and ZERO `无法拆分` blocks at plan time — but the split may generate them.)

### Standing rulings carried forward

- **String literals (register item 24):** data-bearing literals (labels compared/counted/looked-up, paths, map keys, table counts) must be byte-identical EN==ZH; pure println/presentation labels MAY be translated.
- **Anchors are hand-verified per tree** — `check_doc_links.py` validates files, NOT anchors. SPEx carries 4 TOC anchors (`#1-…`-style) whose heading text changes on split (`## 第一部分… / Part 1…` → per-tree single-language headings) — every anchor must be re-derived and checked against the actual heading in THAT tree.
- **Plan numbers are measured (register item 25)** — every count below was measured by the controller on 2026-10-07 at tip `ae38690`; subagents re-measure and report actuals, never assume.
- **EN/ZH parity gate (N7):** fence-internal `](target)` shapes identical between trees; `--parity` counts them. Item 4: parity counts links inside fences too — a quality-round comment translation that adds/removes `](…)` can trip a false PARITY_MISMATCH; diff link shapes, fix real asymmetry, never pad.
- **Two-phase cross-links (batch-3 proven):** when doc A links doc B and B migrates later in the same batch, A's commit keeps the transitional form (`../…`, valid while B's legacy exists); B's own commit flips A's link (A gets re-staged in B's commit — expected and correct).

### Deferred-register dispositions for this batch

- **Register item 9 (book/ rule):** `book/` grep of all 4 batch-6 names → ZERO hits (measured; `book/Chapter7…7.3. audio processing.md` does not link these docs). Re-grep all 4 names in `book/` every task anyway; flip only when the target is deleted in THAT commit.
- **Register item 14 (atomicity) / 17 (b/c/d) / 24–26:** process lessons baked into Playbooks A/B/C.
  - 17a: `promotion/YiShape-Math-推广文档.md:717,:718,:724,:725` links the 4 names with the ever-wrong `./docs/…` prefix — gitignored local file, **never touched, never blocks** (its targets die during this batch; that is accepted).
  - 17b: legacy-form greps are SCOPED — `../X.md` FROM `docs/{en,zh}/examples/` toward a migrated tree file is a VALID in-tree form, not a leftover.
- **Register item 39:** zh_fence gate as measured-numbers + adjudication (see tool table).
- **Register item 6 (plot-gallery) → batch 7; items 1–5, 7, 8, 10–16, 18–23, 27–43** → tools/watch/owning batches; none concern signal/time-series facades.
- **batch-2 cosmetic drift rule:** do NOT retrofit earlier batches; this batch applies its OWN consistent style.

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1; switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH; examples use `../../zh/examples/<same-name>`); one-line positioning sentence naming the facade (`Signals` for Signal-Processing, `TSA` for Time-Series-Analysis); Quick Start body is a **complete runnable class** (imports + `public class` + `main`); free-form core sections; topic docs get an `## Examples` / `## 示例` section linking `examples/<Name>-Examples.md` (two-phase form while the target is legacy — see Task notes), and the example doc links back to its topic guide; `## See Also` / `## 相关文档` links meaningful up/downstream docs. For an example doc, Quick Start = the smallest complete example in the file.
   - **What the sources already have vs what quality pass ADDS (measured h2 inventory):**
     - `Signal-Processing.md`: has `概述 / Overview`, `快速上手 / Quick Start`, `核心类`, `子包结构`, `主要功能`, `使用示例 / Usage Examples`, `性能特性`, `注意事项`, `与Python库功能对照表`, `最佳实践建议`, `常见问题 / FAQ` — **ADD TOC + See Also** (neither exists); verify Quick Start survives as a complete runnable class (upgrade if fragments).
     - `Time-Series-Analysis.md`: same shape minus 子包结构 — **ADD TOC + See Also**.
     - `Signal-Processing-Examples.md`: has `目录 / Table of Contents` ✓ + 4 part headings + `辅助方法` — **ADD Quick Start + See Also**.
     - `Time-Series-Examples.md`: has 概述 + 3 parts + `辅助方法` — **ADD TOC + Quick Start + See Also**.
     - H1 forms: Signal/SPEx use `中文 / English`; **TS-An/TS-Ex use parenthetical `# 时间序列分析 (Time Series Analysis)`** — verify the split yields a single-language H1 per tree; if the script cannot resolve the parenthetical form cleanly, fix the H1 in the quality pass (markers resolved, both trees native).
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated.
5. **Stale content must not survive.** The batch-5 HPC purge list does NOT apply here — the Playbook C grep measured **0 hits on all 4 sources**; the quality pass must not reintroduce any. Also fix in-pass: broken links, wrong years, competitor-library dependency claims, `Java 21`→`Java 25`.
6. **N7 watch**: comment translation must keep fence-internal `](target)` shapes identical between trees. If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment or complete) against the real API signatures (read the facade/impl sources), and recompute every numeric claim in comments (`// ≈0.975` style — `≈` for float results, `=` only for exact values). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo.
   - **Measured bad-import suspects (quality pass MUST fix doc-side, all three paths are wrong at HEAD):**
     - `com.yishape.lab.math.signal.RereFFT` → real: `com.yishape.lab.math.signal.core.RereFFT` (in `Signal-Processing.md` fragment fence L1099–1113).
     - `com.yishape.lab.math.signal.SignalUtilities` → real: `com.yishape.lab.math.signal.core.SignalUtilities` (`Signal-Processing.md` fragment fence L811–819; ALSO inside SPEx's complete examples — pin the exact fences after the Task 3 fence demotion and fix).
     - `com.yishape.lab.math.signal.WaveletAnalysis` → real: `com.yishape.lab.math.signal.wavele.WaveletAnalysis` (`Signal-Processing.md` fragment L866–881; also somewhere inside SPEx L169–681 region).
     - 7 other nested-type imports (`ISignalAnalyzer.AnalysisParameters`/`AnalysisResult`/`AnalysisType`, `ISignalFilter.FilterImplementation`/`FilterType`, `ISignalGenerator.SignalParameters`/`SignalType`) were verified **correct** (files + members exist) — do not "fix" them. TS docs: all yishape imports verified correct.
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals left in a ZH file, English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.
9. **Facade style:** newly authored prose and every Quick Start uses the `Signals` / `TSA` static facades (`Signals.gen.sineWave(...)`, `TSA.forecast.arima(...)`) — CLAUDE.md: 外部调用一律使用 `Linalg`/`AD` 等静态工厂，禁止 `new RereXXX()`. Existing snippets written as concrete classes may be converted ONLY when an identical-signature facade method exists (verify against the wrapper sources); otherwise KEEP the original form. Never invent a facade overload.
   - **Deprecated-API footgun (verified):** `Signals.java:60+` keeps deprecated top-level statics (`sineWave`, `cosineWave`, `squareWave`, `triangularWave`, …) delegating to the wrappers. Snippets citing the deprecated form are stale usage — convert to `Signals.gen.*` when signature-identical, else document the deprecation honestly.

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch6)

**Process ONE doc fully (split → quality pass → gates → commit) before starting the next. Serial execution is a commit-atomicity requirement.**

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
#   expected scan count grows +2 per migrated doc: T1 → 54, T2 → 56, T3 → 58, T4 → 60

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   fallback order: + -Dmaven.compiler.encoding=UTF-8, then mvn compile && surefire:test
#   expect Tests run: 31 green either way

# 8b. book/ + cross-ref flip (register item 9): re-grep ALL 4 batch-6 names every task
#     (book/, root READMEs, tree READMEs, tree docs, remaining legacy files); flip a hit
#     ONLY when the link target is deleted in THIS commit (else leave for its task):
grep -rn 'Signal-Processing\.md\|Time-Series-Analysis\.md\|Signal-Processing-Examples\.md\|Time-Series-Examples\.md' \
    README.md README.zh-CN.md book/ docs/*.md docs/examples/*.md docs/en docs/zh
#   (drop each name from the pattern as it migrates; promotion/ is gitignored — ignore it)

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md (or D docs/examples/<Name>.md), A exactly that pair's
#   2 files, plus the exact flips from the per-task list. If a NOT-yet-committed doc's
#   files appear → STOP, unstage them (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch6): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

**Links to not-yet-migrated docs** (`../Audio-Operations.md`, `../Visualization-Plotting.md`, `../Time-Series-Analysis.md` before Task 2, …) keep pointing at legacy files until their task — correct, do not flip.

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

Measured 0 hits on all 4 batch-6 sources at plan time (no HPC purge task this batch).

### Known reference targets (links INTO these docs — measured flip matrix)

Link-form conventions (verified against migrated neighbors): root `README.md` → `docs/en/<Name>.md` / `docs/en/examples/<Name>.md`; root `README.zh-CN.md` → `docs/zh/…`; tree files → same-dir bare form (`Signal-Processing.md`, `examples/<Name>.md` — no `./`, no `../` after flip).

**Task 1 — Signal-Processing (8 flips, target dies THIS commit):**
- `README.md:759` → `docs/en/Signal-Processing.md`
- `README.zh-CN.md:759` → `docs/zh/Signal-Processing.md`
- `docs/en/README.md:46` — TOPIC link only (line also holds the Examples link → stays transitional)
- `docs/en/README.md:72` — table row
- `docs/zh/README.md:42` — topic link only (Examples half stays transitional)
- `docs/zh/README.md:68` — table row
- `docs/en/Complex-Operations.md:306` → `Signal-Processing.md`
- `docs/zh/Complex-Operations.md:298` → `Signal-Processing.md`

**Task 2 — Time-Series-Analysis (6 flips):**
- `README.md:760` → `docs/en/Time-Series-Analysis.md`
- `README.zh-CN.md:760` → `docs/zh/Time-Series-Analysis.md`
- `docs/en/README.md:45` — topic link only
- `docs/en/README.md:71` — table row
- `docs/zh/README.md:41` — topic link only
- `docs/zh/README.md:67` — table row

**Task 3 — Signal-Processing-Examples (4 flips):**
- `README.md:776` → `docs/en/examples/Signal-Processing-Examples.md`
- `README.zh-CN.md:776` → `docs/zh/examples/Signal-Processing-Examples.md`
- `docs/en/README.md:46` — EXAMPLES link (second link on the line; Task 1 already flipped the topic half)
- `docs/zh/README.md:42` — examples link

**Task 4 — Time-Series-Examples (2 flips):**
- `docs/en/README.md:45` — examples link (second link; Task 2 flipped the topic half)
- `docs/zh/README.md:41` — examples link
- **No root README entry exists for Time-Series-Examples (measured) — do NOT add one** (root READMEs are split-only per design §0/batch-0; the missing entry is pre-existing).

**Two-phase pairs created by NEW authored text:** Task 1's `## Examples` section links `../examples/Signal-Processing-Examples.md` (transitional until Task 3); Task 2's links `../examples/Time-Series-Examples.md` (until Task 4). If See Also cross-links topic↔topic are authored in Tasks 1–2, use transitional form for the not-yet-migrated target. Example docs link back to their topic guide in direct in-tree form (topic already migrated).

**Not flipped this batch (correct as-is):** all Audio links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`), links to other remaining legacy docs, `promotion/` (gitignored, item 17a), `book/` (zero hits).

### API context (verified against source on disk 2026-10-07 — re-verify, do not assume)

- **`Signals` facade** (`com.yishape.lab.math.signal.Signals`): two-tier facade — `public static` (NOT final) subfacade fields `gen`, `filt`, `xform`, `analyze`, `plot` backed by `GenWrapper`/`FiltWrapper`/`XformWrapper`/`AnalyzeWrapper`/`PlotWrapper` in `signal/`; subpackages `analysis core factory filter generation transform wavele`. Deprecated top-level static waveform generators at `Signals.java:60+` → `Signals.gen.*`. Generic style is `IVector<Double>` (e.g. `plotWaveletCoefficients(IVector<Double> signal, …)` at `:399`). Supporting classes referenced by docs live at real paths: `signal.core.SignalUtilities`, `signal.core.RereFFT`, `signal.wavele.WaveletAnalysis` (see bad-import list).
- **`TSA` facade** (`com.yishape.lab.math.timeseries.TSA`): `public static final` subfacade fields `forecast`, `filter`, `decompose`, `cointegrate`, `plot` backed by `ForecastWrapper`/`FilterWrapper`/`DecomposeWrapper`/`CointegrateWrapper`/`PlotWrapper`; result/analyzer classes (`ForecastResult`, `FilterResult`, `AnalysisResult`, `TimeSeriesAnalyzer`, …) and `model`/`solver` subpackages in `timeseries/`.
- **Fragment-heavy docs**: Signal (29/31 fragment fences) and Time-Series (4/4 fragments) are almost entirely hand-verified territory — Playbook A rule 7 applies fence-by-fence against `Signals.java`/`TSA.java`/wrappers at HEAD. Complete examples: Signal 2, SPEx 9, TS-Ex 9 → compiled AND run in scratch outside the repo; annotated outputs must match actual runs (backend-portable — reword any result that is seed/backend-dependent after checking 3 runs).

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
python scripts/check_doc_links.py                           # scanned 52 file(s): 0 fixed, 0 unresolved
git status --short | wc -l                                  # 332 pre-existing WIP files — untouched by us
git log --oneline -3                                        # batch-5 chain intact, tip ae38690
git status --porcelain -- docs/ README.md README.zh-CN.md  # empty — all batch-6 targets clean
ls docs/*.md | wc -l                                        # 9; docs/examples/*.md → 4
grep -rn 'Signal-Processing\.md\|Time-Series-Analysis\.md\|Signal-Processing-Examples\.md\|Time-Series-Examples\.md' book/   # expect empty
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/Signal-Processing.md docs/Time-Series-Analysis.md docs/examples/Signal-Processing-Examples.md docs/examples/Time-Series-Examples.md   # expect empty
```

Any deviation → STOP and report (do not "fix" pre-existing drift silently). No commit (Task 0 creates nothing).

---

### Task 1: Signal-Processing (topic, 1456 lines — 31 java fences, 11 h2)

**Files:**
- Delete: `docs/Signal-Processing.md`
- Create: `docs/en/Signal-Processing.md`, `docs/zh/Signal-Processing.md`
- Link flips (all targets that die THIS commit): the 8 sites in the Task-1 flip list above

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass per Playbook A). Watch:
  - **ADD `## Table of Contents` + `## See Also`** to both trees (neither exists in source); verify the split produced `## Quick Start` / `## 快速上手` and upgrade its body to a complete runnable class if it is fragments; single-language H1 + switcher directly under it; positioning sentence names `Signals`.
  - **ADD an `## Examples` section** linking `examples/Signal-Processing-Examples.md` — TWO-PHASE form `../examples/Signal-Processing-Examples.md` (Task 3 flips it).
  - **Bad imports (Playbook A rule 7):** fix `signal.RereFFT`→`signal.core.RereFFT` (fence L1099–1113), `signal.SignalUtilities`→`signal.core.SignalUtilities` (fence L811–819), `signal.WaveletAnalysis`→`signal.wavele.WaveletAnalysis` (fence L866–881). Do not touch the 7 verified nested-type imports.
  - 29 fragment fences → hand-verify every API claim against `Signals.java` + wrappers at HEAD; convert deprecated `Signals.sineWave(...)`-style calls to `Signals.gen.*` when signature-identical.
  - 2 complete fences → compile AND run in scratch outside the repo; annotated outputs must match.
  - Numeric claims in `性能特性` (:1287) and every `// ≈…` comment → recompute (`≈` floats, `=` exact).
  - `与Python库功能对照表` table: data-bearing cells byte-identical across trees (item 24); no dependency claims.
  - Mixed headings (84 measured) split into single-language headings — verify each; FAQ/Notes/Best Practices prose fully translated, no English leftovers in ZH.
- [ ] **Step 2:** Playbook B steps 3–8 (template → parity → purity → markers → links → mvn). Link scan must reach **54**, 0 unresolved.
- [ ] **Step 3:** Playbook B step 8b — flip the 8 Task-1 sites. Keep `docs/en/README.md:46`/`docs/zh/README.md:42` Examples halves transitional; do NOT touch Time-Series or Audio links.
- [ ] **Step 4:** Playbook B step 9 — atomicity check (`git diff --cached --name-only` must show: `D docs/Signal-Processing.md`, the 2 new tree files, exactly the 8 flips — and NOTHING else), then commit `docs(batch6): migrate Signal-Processing to en/zh trees`.

---

### Task 2: Time-Series-Analysis (topic, 918 lines — 4 fragment fences + 19 console fences, 10 h2)

**Files:**
- Delete: `docs/Time-Series-Analysis.md`
- Create: `docs/en/Time-Series-Analysis.md`, `docs/zh/Time-Series-Analysis.md`
- Link flips: the 6 sites in the Task-2 flip list above

- [ ] **Step 1:** Playbook B steps 1–2. Watch:
  - **H1 parenthetical form** `# 时间序列分析 (Time Series Analysis)` — verify per-tree H1 is single-language and native; fix in quality pass if the split mangles it.
  - **ADD `## Table of Contents` + `## See Also`**; Quick Start exists (`快速上手 / Quick Start`) — verify/upgrade to complete runnable class; positioning sentence names `TSA`.
  - **ADD an `## Examples` section** linking `../examples/Time-Series-Examples.md` (two-phase; Task 4 flips).
  - All 4 java fences are fragments → hand-verify against `TSA.java` + `ForecastWrapper`/`FilterWrapper`/`DecomposeWrapper`/`CointegrateWrapper` at HEAD. The 19 console-output fences are plain fences: keep outputs byte-consistent EN==ZH (they are data), verify claimed outputs against a real run where feasible.
  - All yishape imports verified correct — still hand-check every `TSA.*` method signature claim (fragments do not compile).
  - Numeric claims in `性能特性` (:774) → recompute/hedge; `与Python库功能对照表` cells byte-identical across trees.
  - Mixed headings (61 measured) — verify split; ZH purity sweep.
- [ ] **Step 2:** Playbook B steps 3–8. Link scan must reach **56**.
- [ ] **Step 3:** Step 8b flips — the 6 Task-2 sites. Keep `:45`/`:41` Examples halves transitional; Audio untouched.
- [ ] **Step 4:** Step 9 atomicity (`D docs/Time-Series-Analysis.md` + 2 new files + exactly 6 flips, nothing else) → commit `docs(batch6): migrate Time-Series-Analysis to en/zh trees`.

---

### Task 3: Signal-Processing-Examples (examples, 681 lines — 10 java fences incl. the 4-backtick anomaly, 9 complete)

**Files:**
- Delete: `docs/examples/Signal-Processing-Examples.md`
- Create: `docs/en/examples/Signal-Processing-Examples.md`, `docs/zh/examples/Signal-Processing-Examples.md`
- Link flips: the 4 sites in the Task-3 flip list above + Task 1's forward Examples link (`../examples/Signal-Processing-Examples.md` → `examples/Signal-Processing-Examples.md`, two-phase)

- [ ] **Step 1: FIX THE SOURCE FENCES BEFORE SPLITTING (batch-6 unique step).** Measured anomaly: openers at legacy `:169` and `:383` are FOUR-backtick ````java, and the file contains NO 4-run closing line anywhere — under CommonMark AND under `DocSnippetExtractor`'s rule (close run ≥ open run, `DocSnippetExtractor.java:48-50`), the L169 fence swallows the entire rest of the file (all later headings become code content; extraction post-migration would produce one giant java block to EOF and fail the compile gate catastrophically). Both bodies were verified free of bare ``` lines (L170–236, L384–534) → **edit the legacy source in place: demote L169 and L383 to 3-backtick ```` ```java ````** (the existing L237/L535 ` ``` ` closers then pair correctly). This is a source-content bugfix done pre-split in the working file; the source is deleted in the final commit, no separate commit needed. Re-enumerate fences after the edit (expect: 10 balanced ```java/``` pairs) before running the splitter.
- [ ] **Step 2:** Playbook B steps 1–2 (split + quality pass). Watch:
  - **ADD `## Quick Start` (smallest complete example) + `## See Also`**; TOC exists (`目录 / Table of Contents`) — verify its 4 anchors are re-derived for each tree's actual heading text (anchors are hand-verified per tree; `check_doc_links.py` does NOT check anchors).
  - **Bad imports:** after demotion, pin which fences carry `com.yishape.lab.math.signal.SignalUtilities` (at least the L169 complete block — measured) and `…signal.WaveletAnalysis` — fix to `signal.core.SignalUtilities` / `signal.wavele.WaveletAnalysis` doc-side; they are inside COMPLETE examples → the compile gate fails until fixed.
  - 9 complete fences → compile AND run in scratch outside the repo; annotated outputs must match actual runs (3-run stability check for any stochastic result). 1 fragment → hand-verify.
  - Example-doc rule: See Also links back to the topic guide in direct in-tree form — from `docs/en/examples/`, the topic file is `../Signal-Processing.md` (resolves to `docs/en/Signal-Processing.md`; the legacy file would need `../../`, do NOT use that). Match the exact form used by already-migrated example docs (e.g. `docs/en/examples/Autodiff-Examples.md` See Also).
  - Mixed headings (17) — the 4 part headings are long bilingual `第一部分… / Part 1…` forms; verify clean single-language splits.
  - Facade rule 9 + item 24 string literals.
- [ ] **Step 3:** Playbook B steps 3–8. Link scan must reach **58**.
- [ ] **Step 4:** Step 8b flips — the 4 Task-3 sites + Task 1's forward link (Signal-Processing tree files re-staged — expected). Root READMEs flip only `:776` each; Time-Series links stay transitional; Audio untouched.
- [ ] **Step 5:** Step 9 atomicity (`D docs/examples/Signal-Processing-Examples.md` + 2 new files + exactly 5 flip sites (4 + the Task-1 forward link), nothing else) → commit `docs(batch6): migrate Signal-Processing-Examples to en/zh trees`.

---

### Task 4: Time-Series-Examples (examples, 699 lines — 10 java fences, 9 complete, no root README entry)

**Files:**
- Delete: `docs/examples/Time-Series-Examples.md`
- Create: `docs/en/examples/Time-Series-Examples.md`, `docs/zh/examples/Time-Series-Examples.md`
- Link flips: the 2 sites in the Task-4 flip list + Task 2's forward Examples link (two-phase flip)

- [ ] **Step 1:** Playbook B steps 1–2. Watch:
  - **ADD `## Table of Contents` + `## Quick Start` (smallest complete example) + `## See Also`** — none exist; H1 parenthetical form like the topic doc — verify per-tree.
  - 9 complete fences → compile AND run in scratch; annotated outputs must match (3-run stability for stochastic results). 1 fragment → hand-verify. All imports verified correct at plan time — still verify every signature claim.
  - See Also links back to topic (`../Time-Series-Analysis.md` relative from `docs/en/examples/` — verify against migrated example-doc precedent) + possibly `../Signal-Processing-Examples.md` (migrated in Task 3 → direct in-tree form).
  - **No root README entry exists (measured) — do NOT create one.**
  - Mixed headings (16); part headings bilingual long-form; ZH purity sweep; item 24 literals (console outputs byte-consistent).
- [ ] **Step 2:** Playbook B steps 3–8. Link scan must reach **60**.
- [ ] **Step 3:** Step 8b flips — the 2 Task-4 sites + Task 2's forward link (Time-Series-Analysis tree files re-staged — expected).
- [ ] **Step 4:** Step 9 atomicity (`D docs/examples/Time-Series-Examples.md` + 2 new files + exactly 3 flip sites, nothing else) → commit `docs(batch6): migrate Time-Series-Examples to en/zh trees`.

---

### Task 5: Batch-6 acceptance

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 9 - 2 = 7   (batch 6 deletes 2 TOP-LEVEL files; Audio stays)
ls docs/examples/*.md | wc -l     # 4 - 2 = 2   (Audio-Examples + Visualization-Plotting-Examples remain)
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/Signal-Processing.md && test ! -f docs/Time-Series-Analysis.md && test ! -f docs/examples/Signal-Processing-Examples.md && test ! -f docs/examples/Time-Series-Examples.md && echo LEGACY_GONE
test -f docs/Audio-Operations.md && test -f docs/examples/Audio-Examples.md && echo AUDIO_UNTOUCHED
```

Expected: `7`, `2`, empty diff, `LEGACY_GONE`, `AUDIO_UNTOUCHED`. (Measured per register item 25 — report actuals.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 54 markdown file(s): 0 problem(s), exit 0
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # switcher=28, HAN-OUTSIDE-STRINGS=0
python scripts/zh_fence_comment_scan.py docs/zh                # REPORT the measured summary line;
#   english-prose baseline = 8 (all known FPs in docs/zh/examples/Autodiff-Examples.md, item 39);
#   every NEW hit gets individually adjudicated (genuine → fix content; FP → document) — no blanket exit-0 claim
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty
```

- [ ] **Step 3: Parity all pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations Optimization-Algorithms MCLP-Operations MCQP-Operations Autodiff-Reference op_schema Signal-Processing Time-Series-Analysis; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples Optimization-Examples MCLP-Examples Autodiff-Examples Signal-Processing-Examples Time-Series-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
python scripts/split_bilingual_docs.py --parity docs/en docs/zh | tail -1   # 29 pair(s): 29 ok, 0 mismatch
```

Expected: 28× `PARITY_OK`, no FAIL lines (16 topic + 12 examples) + dir-mode `29/29`.

- [ ] **Step 4: Links + legacy-form checks**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 60 file(s): 0 fixed, 0 unresolved (2 roots + 29 en + 29 zh)
# legacy-form check — SCOPED (register item 17b): ../X.md FROM docs/{en,zh}/examples/ toward a migrated file is VALID
grep -rn '\.\./Signal-Processing\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # topic-level: expect empty
grep -rn '\.\./Time-Series-Analysis\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md # expect empty
grep -rn '\.\./examples/Signal-Processing-Examples\.md\|\.\./examples/Time-Series-Examples\.md' README.md README.zh-CN.md docs/en/*.md docs/zh/*.md   # empty
grep -rn 'docs/Signal-Processing\.md\|docs/Time-Series-Analysis\.md\|docs/examples/Signal-Processing-Examples\.md\|docs/examples/Time-Series-Examples\.md' README.md README.zh-CN.md book/ docs/en docs/zh   # empty — all flipped
grep -rn 'Signal-Processing\.md\|Time-Series-Analysis\.md\|Signal-Processing-Examples\.md\|Time-Series-Examples\.md' book/   # empty (item 9)
# audio links must STILL be present and point at legacy (deferral intact):
grep -n 'Audio-Operations\.md' docs/en/README.md docs/zh/README.md   # :47/:73 and :43/:69 remain
```

Note: links to NOT-yet-migrated Audio/Visualization/YSD legacy docs remaining — correct.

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
git commit -m "docs(batch6): acceptance fixes for Signal/TimeSeries docs

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

If steps 1–6 produced NO changes, commit nothing and say so.

---

## After batch 6

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit, no WIP contamination (332 files), fix-survival, register dispositions, plan-deviation evaluation — **especially the Audio deferral** and the Task-3 pre-split source-fence fix, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-6 closed; **add item 44: Audio pair disposition is a user decision** (evidence: deleted-at `8afa37c`, docs created-after at `20addc3`, gates structurally impossible; options: delete-as-stale / restore package / rewrite around Signals); dispose applied items (9/14/17/24/25/26/39); fold any src observations from this batch's reviews (expected: none new — the 3 bad imports are doc-side fixes).
3. Then batch 7 per design §4 (Visualization-Plotting, plot-gallery + 1 example — plot-gallery is register item 6) — plan auto-written per standing authorization (2026-10-05: 「后续批次直接自动开写，别再问我」), no user confirmation. Batch 7 must NOT silently absorb the Audio question.
