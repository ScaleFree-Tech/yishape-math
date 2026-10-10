# Batch 8 (Platform docs) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Each task must be dispatched with its own text PLUS the Playbook sections it references (A/B/C) pasted inline — subagents never read this file.

**Goal:** Migrate batch-8 platform docs (`API-DESIGN-PHILOSOPHY`, `API-Reference`, `HPC-Performance`, `YSD-Model-Serialization`) from `docs/*.md` into the `docs/en/` + `docs/zh/` mirror trees with quality passes, deleting each legacy file in the same commit that lands its bilingual pair; then batch acceptance (global link total-check). **The Audio pair is OUT OF SCOPE (register item 44 — user decision pending) and must NOT be absorbed by this batch.** See §0.2.

**Architecture:** Same pipeline as batches 1–7 (`...batch1-core-types.md` … `...batch7-visualization.md` — all executed and capstone-approved except batch 7 which lands first): split → quality-pass EN (authority) → proofread ZH from finished EN → gates → legacy `git rm` in the same commit → one commit per source doc. Batch 8 is the final content batch and carries the design §6 global close-out checks. Unique wrinkles this batch: four platform docs with **zero mutual links at HEAD** (sibling See Also links are all newly authored), a large API-drift surface in `API-Reference` (probe A: `RerePlot` does not exist — full rewrite adjudicated in §0.2 Q2), HPC-Performance migrated as-is per the **adjudicated** §0.2 Q1 (2026-10-07: no hold), and `API-DESIGN-PHILOSOPHY`'s 425 split markers (the largest quality-pass load of any batch so far).

**Tech Stack:** Python 3 stdlib scripts (`scripts/`), JUnit 5 doc-example compile harness (`src/test/java/com/yishape/lab/docs/`), Maven, git-bash on Windows, scratch javac/run outside the repo.

---

## 0. Scope, adjudications, and plan-time probe findings

### 0.1 In scope (4 source docs, all measured 2026-10-07 at tip `0026e5e`, before batch-7 lands)

| Source (delete at its commit) | Create | Lines | fence markers | java | complete (class+main) | class-only | fragments | other fences | h2 | mixed h2 | mixed all-headings | links | images | split markers (en/zh TODO) | imports |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `docs/API-DESIGN-PHILOSOPHY.md` | `docs/en\|zh/API-DESIGN-PHILOSOPHY.md` | 1457 | 112 (55 java + 1 bare-open + 56 closers) | 55 | **0** | 0 | 55 | 1 bare | 17 | 0 | 15 | 14 (all self-anchors) | 0 | **425** (en 408 / zh 17) | 35 |
| `docs/API-Reference.md` | `docs/en\|zh/API-Reference.md` | 1751 | 78 (39 java + 39 closers) | 39 | **0** | 33 | 6 | 0 | 17 | **17 (all)** | 78 | 2 (`examples/Matrix-Examples.md` ×2) | 0 | 45 (en 43 / zh 2) | **0** |
| `docs/HPC-Performance.md` | `docs/en\|zh/HPC-Performance.md` | 448 | 20 (4 java + 2 bash + 2 mermaid + 1 xml + 1 bare-open + 10 closers) | 4 | **0** | 0 | 4 | 6 | 8 | **8 (all)** | 16 | 3 (all external) | 0 | 106 (en 97 / zh 9) | 0 |
| `docs/YSD-Model-Serialization.md` | `docs/en\|zh/YSD-Model-Serialization.md` | 472 | 28 (9 java + 1 json + 4 bare-open + 14 closers) | 9 | **0** | 3 | 6 | 5 | 10 | **10 (all)** | 32 | **0** | 0 | 93 (en 84 / zh 9) | 14 |

Notes on the measured table (all numbers above come from scripts re-run at plan time; run `python /c/Users/lteb2/AppData/Local/Temp/batch8/measure.py` logic or the equivalent greps to re-derive):

- **Fence arithmetic:** every source is balanced (no unclosed fence — unlike batch-7 Task 3). API-DESIGN = 55 ` ```java ` + 1 bare ` ``` ` opener + 56 bare closers = 112 markers. API-Reference = 39 java + 39 bare = 78. HPC-Performance = 4 java + 6 others (`bash`×2, `mermaid`×2, `xml`×1, bare×1) + 10 bare closers = 20. YSD = 9 java + 5 others (`json`×1, bare×4) + 14 bare closers = 28.
- **ZERO complete classes in ALL FOUR sources.** The compile harness (`DocExampleCompileTest`) compiles only `class`+`main` fences — it will see **nothing** from batch-8 until quality pass wraps a Quick Start. Every fence is therefore Playbook A rule 7 hand-verified territory (or upgraded into a complete class). API-Reference's 33 "class-only" fences are API signature listings (`public class RerePlot implements IPlot { ... }`) — they are documentation shapes, not runnable examples; the harness never sees them and they must be rewritten against real types (probe A).
- **API-Reference has ZERO `import ` lines** across 39 fences (measured). Same disease as batch-7 probe C. Any fence promoted to a complete class must gain imports.
- **API-DESIGN-PHILOSOPHY carries 35 `import ` lines** — all in two appendix fences (`附录 A：完整导入示例` at L1339 and one earlier block at L113). One of those imports is **broken** (probe H: `com.yishape.lab.math.ml.dr.IDimReduction` does not exist).
- **Splitter marker load (measured by running the splitter into scratch `C:/Users/lteb2/AppData/Local/Temp/batch8/split/`, NOT into `docs/en|zh`):** API-DESIGN **425** markers (en 408 / zh 17) — the largest of any batch so far; API-Reference 45 (en 43 / zh 2); HPC-Performance 106 (en 97 / zh 9); YSD 93 (en 84 / zh 9). Split line counts: DESIGN en=1495/zh=1472; Reference en=1693/zh=1695; HPC en=513/zh=456; YSD en=496/zh=481.
- **Splitter parity at split time (measured):** DESIGN `PARITY_OK` fences 56/56 links 14/14; YSD `PARITY_OK` fences 14/14 links 0/0; **API-Reference `PARITY_MISMATCH` links en=1 zh=2** (the two `examples/Matrix-Examples.md` links route asymmetrically across the paragraph/list split — register item 4 / N7: fix real asymmetry, never pad); HPC-Performance links en=3 zh=3 (external only).
- **Headings:** API-DESIGN H2s are Chinese-only numbered sections (`## 1. 核心设计哲学` … `## 附录 B：快速参考卡`) with bilingual table cells in the body — its 15 "mixed" headings are h3+ `中文 (English)`/`中文 - English` forms (e.g. `### 2.1 Linalg - 线性代数入口`). API-Reference / HPC-Performance / YSD use the `中文 / English` slash-pair form on **every** h2 (17/8/10).
- **Links:** API-DESIGN's 14 links are **all self-anchor TOC links** (`#1-核心设计哲学` … `#14-性能注意事项`) — anchors are hand-verified per tree (design §6: `check_doc_links.py` validates files, NOT anchors). API-Reference has 2 file links (`examples/Matrix-Examples.md`) which are **already in correct tree-relative form** after landing under `docs/en|zh/` (target `docs/en/examples/Matrix-Examples.md` exists). HPC-Performance has 3 external links (faer / HiGHS / hnsw_rs docs.rs). **YSD has ZERO links** — its `## 相关文件 / Related Files` section lists file paths as plain text.
- **No images in any of the 4** (measured 0 `![](…)` and 0 `<img`). No path-prefix rewrites needed (unlike batch-7's 56 `images/*.png`).
- **No mutual links among the 4 docs at HEAD** (measured: none of the 4 references any of the other 3). Sibling See Also links are therefore **newly authored text** and follow the two-phase transitional rule (§0.4).
- **`new Rere` measured 2 hits each in API-DESIGN (L100, L273) and YSD (L96, L107).** API-DESIGN's two are **intentional anti-pattern illustrations** (`// ❌ 错误：直接实例化实现类` / `// ❌ 错误：依赖具体实现类`) — KEEP them (Playbook A rule 9 nuance); the `new Rere` grep must be adjudicated, not emptied. YSD's two (`RereXGboost xgb = new RereXGboost()`) are facade-rule violations — rewrite to `ML.clf.xGboost()` (probe G).
- **Stale-content grep measured 0 hits** on all 4 sources for the batch-5 HPC purge list (`HpcGraphExecutor|tryHpcExecute|HpcAutodiff`) and for `column-major|列主序` and `MCLP/README.md|MCQP/README.md|DML/README.md`. **`JDK 21+` measured 1 hit** in HPC-Performance L10 (Playbook C greps `Java 21` and would MISS this variant — extend the grep, probe J).
- **`promotion/` measured 1 hit** (`promotion/YiShape-Math-推广文档.md:713` → `./docs/API-Reference.md`) — gitignored local file, opportunistic per register 17a, never blocking.

### 0.2 Out of scope (do not absorb) + adjudications (Q1–Q3 decided 2026-10-07)

- **`docs/Audio-Operations.md` + `docs/examples/Audio-Examples.md`** — register item 44, user decision pending (Audio src was deleted at `8afa37c` **before** the docs were created at `20addc3`; migration is structurally impossible — there is no API surface left to verify the docs against). **Batch-8 must NOT absorb Audio in any form** (no migrate, no rewrite, no delete, no "while we're here" quality pass). Leave both files and their 4 tree-README links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`) **exactly as-is**. Register item 44 stays open pending user decision. This is the single most important scope guard in this plan.
- **Batch-7 content** (`Visualization-Plotting`, `plot-gallery`, `Visualization-Plotting-Examples`) — already prepped, lands first. Batch-8 takes nothing batch-7 owns. **Batch-8 plan line numbers for README flips are measured BEFORE batch-7 lands and MUST be re-verified at landing time** (batch-7 flips the same four index files in place; line numbers are expected to be stable but quality-pass reflow is possible — never trust a stale line number, register 25 / batch-7 probe D lesson).
- **`promotion/`** (gitignored local file): opportunistic per register 17a, never touched, never blocks. Measured 1 hit for `API-Reference` (see §0.1).
- **Library code (`src/`)** — never modified (CLAUDE.md §7f: fix the doc, never the library). Probe failures are documented as doc-side fixes + register observations.
- **`file_structure.md`, `book/`, `model_zoo/`, `private_docs/`** — design §0 范围外. `book/` is link-flip-only (register item 9).

#### Q1 — HPC-Performance vs the HPC DL/AD removal plan — **DECIDED 2026-10-07: migrate-as-is, NOT blocked**

**Adjudication (controller, 2026-10-07):** migrate `HPC-Performance.md` as-is with bilingual caution blockquotes for the probe D/F/I/J drift items. **No hold** for any hypothetical HPC documentation rewrite — none is scheduled. The alternative (hold T2) is dropped. T2 proceeds unconditionally; the former "confirm with the controller before authoring" gate is removed.

**Evidence accepted (retained for the record):**

**Evidence gathered at plan time (2026-10-07):**

1. **The removal plan's Phase 6 does NOT schedule `docs/HPC-Performance.md` content changes.** `private_docs/2026.10.1/hpc-dl-ad-removal-plan.md` Phase 6「文档与规范收口」checklist is: (1) rewrite CLAUDE.md §4 / archive the faer-column-major + dimension-inference + Shape/Dim sections, (2) archive-note `docs/op_schema.md`, (3) update `autodiff-audit-checklist-2026-10-01.md`, (4) append an implementation record to the plan file, (5) verification gate. It never names `HPC-Performance.md`. Phase 6 is marked **✅ complete** in the plan's 实施记录 (「Phase 6 — 文档收口 ✅」) — CLAUDE.md §2a/§4/§7a rewritten, three sections archive-tagged.
2. **HPC-Performance has ZERO DL/AD/graph content.** Measured grep for `HpcGraphExecutor|tryHpcExecute|HpcAutodiff|HpcIm2col|HpcPool|HpcNorm|execute_graph|DL|深度学习|autodiff|自动微分|backward|im2col|conv2d|layernorm|pool` on the source = **0 hits**. The doc covers only SISD / SIMD / HPC **linalg-LP-HNSW-optimization** backends — exactly the KEPT surface (removal plan 附录 B: faer dgemm + SVD/eigen/QR/LU/Cholesky, LP/simplex, L-BFGS/OwlQN, HNSW, panic guard).
3. **The doc's four Rust components match the kept C ABI surface** (faer / HiGHS / hnsw_rs / gosh-lbfgs — removal plan 附录 B keeps all four).
4. **What IS stale in HPC-Performance is ordinary API drift, fixable in the quality pass** (probes D/F/I/J): `JDK 21+` → Java 25; system-property names `yishape.math.hpc.*` → actual `yishape.hpc.*`; `HpcLapackDecomps.trySvd(double[][])` → actual `trySvd(IMatrix<Double>)` returning `Tuple3<…>` and **null on HPC-unavailable**; `benchmarks/` directory does not exist at HEAD; `--enable-native-access` is listed under the SIMD section but is an FFM/HPC flag.
5. **No other Phase of the removal plan touches docs/HPC-Performance either** (Phases 0–5 and 7 are code/Rust/test/cross-library; Phase 7 is still ⏳ on yishape-dl).

**Decision rationale (retained):** the HPC DL/AD removal does not invalidate this doc's narrative because the doc never described the removed surface. Blocking would leave the final batch incomplete on a doc whose problems are local API drift. No post-removal HPC documentation rewrite is scheduled in `private_docs/2026.10.1/hpc-dl-ad-removal-plan.md` or anywhere else.

#### Q2 — API-Reference is an API-surface reference that is substantially wrong at HEAD — **DECIDED 2026-10-07: full rewrite against `src/main/java`**

**Adjudication (controller, 2026-10-07):** full rewrite of the wrong/fictional API surfaces against `src/main/java` at HEAD. The alternative of shrinking API-Reference into a thin index that links the topic docs is **rejected** (house precedent: fix content honestly, keep scope). Every fictional or wrong API found by probes A/B/B2/C/D/E/E2/H/G gets the bilingual caution blockquote house style — broken call + measured failure + working alternative actually run — citing the measured outputs recorded in §0.5 (`P_A_OK class=SvgPlot`, `P_B_OK result=null`, `P_C_OK labels_len=30 centers=3`, `P_E2_OK xgb=RereXGboost`, and the compile-failure messages for A2/B2/C/D/E2/H). T4 remains the highest-risk task and lands last.

`API-Reference.md` documents types that do not exist (`RerePlot`, `ClassificationResult`) and signatures that do not match (`Plots.of()` returning `RerePlot`, `HpcLapackDecomps.trySvd` — see §0.5). This is not "stale wording" — it is a reference manual that will not compile against the library. Quality pass rewrites these sections against `src/main/java` at HEAD, with caution blockquotes per Playbook A rule 7.

#### Q3 — `API-DESIGN-PHILOSOPHY` split marker load (425) — **budget note (not a blocker)**

425 markers is 4–9× any other source this batch and larger than batch-7's per-doc loads. Quality-pass budget for T3 must be sized accordingly (the markers are mostly `translate to en:` on Chinese-only headings/paragraphs and `comment needs en translation:` on the 55 fragment fences' `// ✅ 正确 / ❌ 错误` comments). No action needed beyond budgeting; plan numbers are re-measured per item 25.

### 0.3 Audio exclusion (standing deferral — batch-8 must not absorb)

Design §4 row 6 said "Signal-Processing、Time-Series、Audio（+ 3 篇 examples）" and row 8 is the platform quartet. Batch 6 took the signal/time-series 4 of 6; batch 7 takes the row-7 trio; **batch 8 takes exactly the row-8 quartet**. The Audio pair is a **standing deferral**, not a batch-8 deviation. Batch 8 does not mention Audio except as out-of-scope and in the acceptance checks that assert it is still untouched. Register item 44 closes only on user decision.

### 0.4 Execution-mode preamble (parallel prep, serial landing)

**Content preparation may run in PARALLEL; file landing and git commits are STRICTLY SERIAL.**

- **Parallel-safe (scratch staging outside the repo):** for each of the 4 docs independently — run the splitter into a scratch dir (NOT `docs/en|zh`), EN quality pass, ZH proofread against finished EN, per-pair gates (template / parity / purity / markers / stale), compile-and-run any complete fences in a scratch dir. Four staging trees can proceed concurrently (`$TMP/batch8/T1` … `T4`).
- **Strictly serial (single committer, task order T1 → T2 → T3 → T4):** copy the finished pair into `docs/en|zh`, apply link flips, run the global link gate, `git add` exact pathspec, `git rm` the legacy file in the SAME commit, commit. Reason: the global `check_doc_links.py` scan count changes with every landing (+2 files per doc), and the git index allows only one committer. A second committer staging in parallel would corrupt the atomicity check (`git diff --cached --name-only`).
- **Landing order T1 → T2 → T3 → T4 and transitional links (sibling See Also are NEW text — none exist at HEAD):**
  - There are **zero** existing links among the four docs. Any sibling link is authored during the quality pass. Rule: author a sibling link in **bare in-tree form** (`API-Reference.md`) **only if that target has already landed**; otherwise author the **transitional form** `../API-Reference.md` (resolves to the still-living legacy `docs/API-Reference.md`) and let the target's landing task flip it to bare.
  - Because all four land in one batch, the net effect after T4 is bare names everywhere among siblings. Record every authored sibling link in the owning task's flip list (two-phase, batch-3 proven).
  - **Recommended simplification (adjudicated):** T1–T3 See Also links only **already-migrated** topic docs (bare form) plus, if desired, the Audio pair in transitional `../Audio-Operations.md` form (stays forever — Audio is not migrating). Sibling platform links are authored in **T4** when all four are in-tree, in bare form. This avoids all sibling transitional pairs. If a task authors a forward sibling link anyway, treat it as the standard two-phase pair and flip it in the target's task.
  - **Examples links:** API-Reference already links `examples/Matrix-Examples.md` (already migrated — keep the bare tree-relative form). Newly authored `## Examples` sections link already-migrated example docs in bare form (`examples/Vector-Examples.md` etc.). Do not author links to non-existent example docs.

### 0.5 Plan-time probe findings (NEW observations — register at batch close; do NOT silently drop the affected examples)

Probes compiled/ran 2026-10-07 in `C:/Users/lteb2/AppData/Local/Temp/batch8/probe/` against `target/classes` + `slf4j-api-1.7.36.jar` (outside the repo; library code untouched). **Lesson from batch-7 probe D (register 61): verify by EXECUTION, never by reading Javadoc/comments.** Every probe below was executed. Document each in the quality pass as a bilingual caution blockquote (broken call + measured failure + working alternative that was actually run); register as new items.

- **Probe A — `RerePlot` does not exist; `Plots.of()` returns `IPlot` (backed by `SvgPlot`).** `API-Reference.md` devotes a full section to `### RerePlot 类` (L962–) with `public class RerePlot implements IPlot` and constructors `RerePlot()` / `RerePlot(int,int)` / `RerePlot(int,int,String)`, and its `Plots` block declares `static RerePlot of();` / `static RerePlot of(int,int)` / `static RerePlot line(...)` / `scatter` / `pie` / `bar` / `hist` / `polarBar` / … all returning `RerePlot` (L304–348). **Measured:** compile of `import com.yishape.lab.math.plot.RerePlot;` → `找不到符号 类 RerePlot 位置: 程序包 com.yishape.lab.math.plot`. Runtime `Plots.of(640, 400)` → `P_A_OK class=SvgPlot`. Actual surface: `Plots.of()` / `of(w,h)` / `of(w,h,theme)` / `of(PlotProvider)` and static shortcuts all return `IPlot` (`Plots.java:110,114,125,137,236,…`). **Doc-side fix:** rewrite the whole Plots/RerePlot surface against `IPlot` (+ note `SvgPlot` extras per batch-7 probe B: `histogram(IVector)` / `histogram(IVector,int)` / `facetGrid` / `maxScatterPoints` / `interactiveHtml` are `SvgPlot`-only). Caution blockquote naming `RerePlot` as a non-existent type and showing `IPlot plot = Plots.of(800, 600);` (compiled + run).
- **Probe B — `ClassificationResult` does not exist; actual is `ClfResult`.** `API-Reference.md` documents `### ClassificationResult 类` and `ClassificationResult getResult()` (L736, L1381, L1387). **Measured:** `Class.forName("com.yishape.lab.math.ml.ClassificationResult")` → `java.lang.ClassNotFoundException`. Actual: `com.yishape.lab.math.ml.clf.ClfResult` (`ClfResult.java`); `IClassifier.getResult()` is `default ClfResult getResult()` (`IClassifier.java:119`). Also note `IClassifier extends ISerializableModel` (so `RereLogisticRegression implements IClassifier, IGradientFunction, IObjectiveFunction` is transitively serializable — API-Reference's explicit `+ ISerializableModel` in the implements list is redundant but not wrong).
- **Probe C — `ML.clu.kMeans(3).fit(X).getResult()` does not compile.** Used in API-DESIGN-PHILOSOPHY L198, L618, L623, L1402. **Measured:** compile of that exact expression → `找不到符号 方法 getResult() 位置: 接口 IClustering`. `IClustering` exposes `fit` / `fitPredict` / `predict` / `getClusterCenters` — **no `getResult()`**. Working alternative compiled AND ran (`P_C_OK labels_len=30 centers=3`): `int[] labels = ML.clu.kMeans(3).fitPredict(X);` and `var km = ML.clu.kMeans(3); km.fit(X); var centers = km.getClusterCenters();`. Caution must also fix L619's `result.getClusters()` / `result.getResult()` (neither exists on the clustering path — `KMeansPlusPlus.KMeansResult` has `getAssignments()` / `getCenters()`, and it is not returned by `fit`).
- **Probe D — `HpcLapackDecomps.trySvd` signature is wrong in HPC-Performance L127.** Doc claims `double[][] result = HpcLapackDecomps.trySvd(matrixData);`. **Measured:** compile → `不兼容的类型: double[][]无法转换为IMatrix<Double>`. Actual: `Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> trySvd(IMatrix<Double> matrix)` (`HpcLapackDecomps.java:420`). Runtime with HPC unavailable returned **null** (probe NPE on `r.getClass()`) — matches the CLAUDE.md contract "HPC 不可用时…返回 null/false/-1 表示失败". Caution must state the real signature AND the null-on-failure contract (do not present `trySvd` as always succeeding).
- **Probe E — `RereMLP` / `RereCrossAttention` do not exist.** YSD-Model-Serialization L391–393 claims `RereMLP.load()` and `RereCrossAttention.load()` implement a three-level fallback. **Measured:** `Class.forName("com.yishape.lab.math.ml.RereMLP")` → `ClassNotFoundException`. `find src/main/java -name '*MLP*' -o -name '*CrossAttention*'` → empty. **Doc-side fix:** drop or rewrite the migration subsection against whatever actually persists (tree models via `ISerializableModel`; DL modules live in yishape-dl's `ModuleSerializer`). Do not present non-existent classes.
- **Probe F — HPC system-property names in HPC-Performance L149–153 are wrong.** Doc: `yishape.math.hpc.enable`, `yishape.math.hpc.svd.minTotalElements`, `yishape.math.hpc.gemm.minFlops`. **Measured** (reflection on `HpcConfig`): `PROP_ENABLE=yishape.hpc`, `PROP_SVD=yishape.hpc.svd.minTotalElements`, `PROP_GEMM=yishape.hpc.gemm.minFlops`. Note `PROP_ENABLE` is literally `"yishape.hpc"` (no `.enable` suffix) and is read at `HpcConfig.java:79`. `HpcSwitch.enable()` is a runtime boolean toggle, not a system-property reader. **Doc-side fix:** correct the three property names and describe `HpcSwitch.enable()/disable()` accurately.
- **Probe G — `ML.clf.xgboost()` has the wrong case; actual is `xGboost()`.** YSD L96/L107 use `new RereXGboost()` (facade-rule violation). **Measured:** compile of `ML.clf.xgboost()` → `找不到符号 方法 xgboost() 位置: 类型为ClfWrapper的变量 clf`. Working alternative compiled AND ran (`P_E2_OK xgb=RereXGboost`): `var xgb = ML.clf.xGboost();` (`ClfWrapper.java:100`).
- **Probe H — `com.yishape.lab.math.ml.dr.IDimReduction` does not exist.** API-DESIGN appendix A imports it (L1353). **Measured:** `find src -name '*DimReduction*'` → empty; `ml/dr/` contains `RereFA/RereKernelPCA/RereNMF/RerePCA/RereSVD/RereTSNE/RereUMAP` only. Actual transform interface: `com.yishape.lab.math.ml.preprocessing.ITransform` (has `fit(IMatrix)` / `transform(IMatrix)` / `fitTransform(IMatrix)`). **Doc-side fix:** replace the import and any `IDimReduction` type references with `ITransform`.
- **Probe I — `benchmarks/` directory does not exist.** HPC-Performance §7「性能数据来源 / Benchmark Source」lists `benchmarks/out/*.csv`, `benchmarks/generate_report.py`, `benchmarks/out/全面对比测试报告-最终版.md`. **Measured:** `ls benchmarks/` → empty/missing. **Doc-side fix:** either drop the section's path list or reframe as "benchmark methodology (data not shipped)" — do not present unopenable paths as reader-facing docs (same rule batch-7 applied to `private_docs/` paths in plot-gallery).
- **Probe J — `JDK 21+` is stale (should be Java 25).** HPC-Performance L10: `JDK 21+ --add-modules jdk.incubator.vector`. The standard Playbook C grep is `Java 21` and **misses** this `JDK 21+` variant — extend the grep to `Java 21|JDK 21`. Also `--enable-native-access=ALL-UNNAMED` is listed under the SIMD enable block (L58) but is an FFM/HPC flag; move it to the HPC enable section. The doc already says `Java 25.0.3` in the benchmark environment line (L160) — keep that.
- **Probe K — `IClassifier.getResult()` is null after `fit()` (register item 19, re-measured).** Runtime probe on `ML.clf.logisticRegression()` + `fit` + `getResult()` → `P_B_OK result=null`. API-DESIGN L190–192 and API-Reference L1381/L1387 present `getResult()` as the way to read training output. **Doc-side fix:** caution blockquote (register 19) pointing at the `fit()` return value / `predict` as the working path; do not present `getResult()` as reliable post-fit.
- **Probe L — HPC DL/AD removal vs HPC-Performance narrative (see §0.2 Q1, DECIDED 2026-10-07).** Content scan measured 0 DL/graph hits; kept surfaces match removal-plan 附录 B. Not a bug in the doc — adjudicated as migrate-as-is with cautions.

Caution magnitudes for any stochastic output quoted in text: multi-trial measured (≥8 draws), hedged with `≈`, never a single stochastic draw as a fixed number. Never attribute a failure to the wrong class (register 57 lesson). **Known-broken-at-HEAD APIs must NEVER be presented as working** — bilingual caution blockquote house style: broken call + measured failure + working alternative that is actually run.

### 0.6 Deferred-register dispositions for this batch

Dispose (address or explicitly carry) every item that pertains to the 4 docs:

- **Item 2 (stale-content grep unscripted):** exercised this batch; **extend the grep** with `JDK 21` (probe J found the variant the current recipe misses). Keep as a recipe (still unscripted) — do not invent a new tool.
- **Item 3 (no-space `中文/English` pairs → TODO-i18n):** applicable — API-DESIGN table cells use `中文 / English` (with spaces, 32 mixed-inline lines measured); API-Reference is saturated (201 mixed-inline lines, 415 slash-pair markers). Quality pass resolves every marker shape.
- **Item 4 (`--parity` counts fence-internal links):** **live this batch** — API-Reference splits to `PARITY_MISMATCH links en=1 zh=2` at plan time. Fix real asymmetry (the two `examples/Matrix-Examples.md` links must exist in both trees), never pad.
- **Item 5 (`DocSnippetExtractor.stripComments` limits):** applies to the 107 total java fences; watch string-literal class+main false claims in appendix fences.
- **Item 8 (`check_doc_template` edges):** bake in — run the checker only on content files (never tree READMEs), relative to `docs/en|zh`, never on absolute paths with `zh` ancestors.
- **Item 9 (`book/` link-flip rule):** measured **ZERO hits** for all 4 names in `book/` at plan time. Re-grep all 4 names every task anyway; flip only when the target is deleted in THAT commit. Expected to stay zero (still re-measure).
- **Item 14 (atomicity / mvn scope / surefire limitation / WIP testCompile):** process rules baked into Playbook B. `git diff --cached --name-only` before every commit; never `git add -A` (WIP contamination — batch-7's 332+ files note still applies at plan time: `git status --short | wc -l` must be re-measured in Task 0).
- **Item 17a (`promotion/` opportunistic):** measured 1 hit (`API-Reference`); gitignored, never blocks. 17b: legacy-form greps are SCOPED. 17c: mvn fallback order. 17d: never template-check tree READMEs.
- **Item 18 (linear `fit()` ignores L1/L2):** pertains to API-Reference's `RereLinearRegression` section and API-DESIGN's ML patterns — carry as caution where the docs show regularization, do not re-litigate the src bug.
- **Item 19 (logistic `getResult()`/`getMetrics()` null after fit):** **re-measured (probe K)**. Caution blockquote in API-Reference's classifier section + API-DESIGN's ML.clf example.
- **Item 22 (`ML.java:47` Javadoc stale `fit().getResult()`):** same family as 19/22 — doc-side cautions only; src Javadoc stays a carry.
- **Item 24 (string literals):** data-bearing literals EN==ZH byte-identical; presentation labels translatable. Applies to YSD property/param names (`ysd.json`, `p/{name}`, `serving.properties`), HPC property keys (`yishape.hpc.*` — data, byte-identical), API names.
- **Item 25 (plan numbers measured):** every count in this plan was measured by running the command at tip `0026e5e`. Subagents re-measure and report actuals, never assume. **This plan's numbers were produced by an actual measurement script and actual probe runs — not by subtraction.**
- **Item 26 (mvn fallback):** plain → `+ -Dmaven.compiler.encoding=UTF-8` → `mvn compile -q && mvn surefire:test -Dtest=...`. Record which was used.
- **Item 29 (`ILinProgSolver` minimize contract):** API-DESIGN §7 Opts patterns must keep the negate-to-maximize pattern; do not "fix" it into a Maximize+positive-coefficients error (batch-4 BLOCKING family).
- **Items 27/30–37 (optimization src gotchas):** carry — API-DESIGN §7 and API-Reference's optimization sections get honesty notes where they touch the affected solvers (InteriorPoint, Interactive callback, Topsis degeneracy, McqpResult shapes) but batch-8 does not re-audit those src bugs.
- **Item 38 (`op_schema.md` ZH snapshot sync):** out of batch-8 scope (op_schema already landed in batch-5). Carry untouched.
- **Item 39 (AMENDED — zh_fence measured numbers, never "exit 0"):** whole-tree baseline = **`english-prose=13`** = 8 known FPs in `docs/zh/examples/Autodiff-Examples.md` + 5 known FPs in `docs/zh/Time-Series-Analysis.md:559,569,743,744,745` (array notation / bare column names — batch-6 acceptance adjudicated individually, 0 real defects). Current measured summary (2026-10-07): `url=0 value-literal=51 math-notation=94 commented-out-code=10 english-prose=13`. Acceptance writes the measured number + per-hit adjudication, **never "exit 0"**.
- **Item 43 (`AD.fuse` / `FusedOps` deprecated):** API-DESIGN does not demo `AD.fuse`; API-Reference's AD module section is a one-paragraph index. Carry untouched unless the quality pass touches those lines.
- **Item 44 (Audio):** **EXPLICITLY out of scope — batch-8 must not absorb.** Carry open.
- **Item 62 (batch-6 capstone ruling — NEW, apply to every caution/note authored in batch-8):** severity label mapping is **FIXED house policy: Caution → 警告, Note → 注意** (NOT flattened to a single 注意). Every bilingual caution/note blockquote authored in batch-8 MUST use this mapping in the ZH tree. The batch-6 flattening pattern must **not** be copied. Per-file measurement (register item 62): `Time-Series-Analysis.md` 3×, `Signal-Processing-Examples.md` 7×, `Time-Series-Examples.md` 11× (= Note 3 + Caution 8) all flattened to 注意. The register's **18 label tokens requiring change** = the Caution-flattened subset (3 + 7 + 8; the 3 Note labels are already correct as 注意). Map each by its EN counterpart's severity, do not guess. These 18 are either fixed by a dedicated docs commit or folded into a batch-8 sweep — **this plan elects: fold into the Task 5 acceptance sweep** (single commit, see Task 5 Step 8) so they cannot linger as "fix when touched".
- **Item 63 (batch-6 capstone NEW-1 — NEW, house pattern):** **EN-tree presentation `println` labels MUST be English.** Tightened from item 24's "may translate": in EN content files, `System.out.println` presentation labels are translated to English; data-bearing literals (item 24) stay byte-identical EN==ZH. Every EN tree file in batch-8 states this explicitly in its quality-pass checklist. The 120 Chinese labels in `docs/en/examples/Time-Series-Examples.md` (the only EN file still violating) are fixed by a dedicated docs commit or folded into the batch-8 sweep — same election as item 62: **fold into the Task 5 acceptance sweep** (may share the item-62 commit).
- **Items 45–60 (signal/TSA side):** out of batch-8 scope. The honesty RULE (never present broken APIs as working) applies universally; if any of the 4 docs touches a `Signals.*`/`TSA.*` claim, verify it and register as a new observation — do not silently drop.
- **Item 61 (batch-7 probe D stale Javadoc lesson):** **baked into §0.5** — every probe above was executed, not read. Keep this standard for batch-8 authoring (re-verify every "working alternative" by running it).
- **Item 1 (template checker) / item 7 (stale numbers) / item 6 (plot-gallery) / item 13 (index completeness):** resolved in earlier batches or owned by batch-7. Not batch-8's.

---

## Context you need (read before any task)

### Tooling inventory (green at plan time 2026-10-07, tip `0026e5e` — re-measure in Task 0)

| Tool | Command | Green value (measured 2026-10-07) |
|------|---------|-----------------------------------|
| Splitter | `python scripts/split_bilingual_docs.py INPUT.md --en-out EN.md --zh-out ZH.md` | `--self-test` → `61/61 passed` |
| Link checker | `python scripts/check_doc_links.py [--fix]` | `--self-test` → `self-test failures: 0`; surface → `scanned 60 file(s): 0 fixed, 0 unresolved` (= 2 roots + 29 en + 29 zh). **After batch-7 lands: 66.** Batch-8 progression: **68 (T1) → 70 (T2) → 72 (T3) → 74 (T4/A)** = 2 roots + 36 en + 36 zh |
| Template checker | `python scripts/check_doc_template.py PATH...` | `--self-test` → `7/7 passed`. **Run ONLY on content files — never tree READMEs.** Acceptance command `find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md'` → **54** now → **60 after batch-7** → **62 (T1) → 64 (T2) → 66 (T3) → 68 (T4/A)** |
| Parity | `python scripts/split_bilingual_docs.py --parity A B` | dir-mode → `29 pair(s): 29 ok, 0 mismatch` now → **32 after batch-7**. Batch-8 progression: **33 → 34 → 35 → 36** at T4. Per-doc gate = single-pair run |
| Han purity | `python scripts/han_purity_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/en` run → `switcher=28 string-literal-only=121 HAN-OUTSIDE-STRINGS=0` now → **31 after batch-7** → **35 at batch-8 acceptance** (+1 switcher per migrated doc) |
| ZH fence comments | `python scripts/zh_fence_comment_scan.py PATH...` | `--self-test` → `self-test failures: 0`. `docs/zh` run → `url=0 value-literal=51 math-notation=94 commented-out-code=10 english-prose=13` (item 39 baseline: 8 FP in `docs/zh/examples/Autodiff-Examples.md` + 5 FP in `docs/zh/Time-Series-Analysis.md:559,569,743,744,745`). **Gate = report the measured number and adjudicate every NEW hit — never write "exit 0"** |
| Compile harness | `mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q` | `Tests run: 31` green (26+4+1) at plan time. Fallback order (item 26): (1) plain; (2) `+ -Dmaven.compiler.encoding=UTF-8`; (3) `mvn compile -q && mvn surefire:test -Dtest='...'` — record which used. **Note: all 4 sources have 0 complete classes today, so the harness only starts seeing batch-8 content after Quick Start upgrades** |
| CJK greps | Python fallback when shell grep misbehaves on CJK patterns (Windows console mangles CJK) | — |

**Link-gate formula (derivable from `check_doc_links.py:collect`):** default targets are `README.md README.zh-CN.md docs/en docs/zh`; a directory contributes `sorted(p.rglob("*.md"))`. So

```
scanned = 2 + N_en + N_zh      (N_en == N_zh = # of **/*.md under each tree)
        = 2 + 2*N
```

Measured inputs: N = 29 now → 32 after batch-7 (3 docs × 2 trees) → **36 after batch-8** (4 docs × 2 trees) → scanned **74**. Legacy `docs/*.md` are NOT in the default scan (`--include-legacy` would add them; do not use it).

Split report lands at `target/doc-split-report/<en-out-name>.report.md`. Split is deterministic and **overwrites its outputs — never re-run the splitter after the quality pass**. For parallel staging, point `--en-out/--zh-out` at the scratch tree first; only copy into `docs/en|zh` at landing time.

**Surefire limitation (batch-1 lesson):** surefire does NOT surface `TestReporter.publishEntry` output. To report snippet counts, run `DocSnippetExtractor.scanFile` in a scratch class OUTSIDE the repo.

### The five TODO-i18n marker shapes (every one must be resolved in quality pass)

1. `> **TODO-i18n:** … original below:` blockquote (missing counterpart paragraph / list-tail / description)
2. inline `**TODO-i18n:** …` prefix inside list items
3. code-comment rewrite: `// TODO-i18n: …`, `# TODO-i18n: …`, `/** TODO-i18n: … */` → replace comment body with the translation
4. `<!-- TODO-i18n: translate this table -->` before unsplit tables
5. `## [TODO-i18n] …` heading rewrite for untranslated titles

All 4 batch-8 sources contain ZERO markers at HEAD (measured) — but the split GENERATES them (measured counts in §0.1). Enumerate from the split report. API-DESIGN's 425 and HPC's 106 are mostly heading/paragraph `translate to en:` + code-comment `comment needs en translation:` shapes.

### Standing rulings carried forward

- **String literals (item 24):** data-bearing literals EN==ZH byte-identical; presentation labels translatable. YSD ZIP entry names / JSON keys / HPC property keys are data; println labels are presentation.
- **Anchors are hand-verified per tree** — `check_doc_links.py` validates files, NOT anchors. API-DESIGN carries 14 self-anchor TOC links whose heading text changes on split; every anchor must be re-derived and checked against the actual heading in THAT tree (EN slugs from EN headings, ZH from ZH).
- **Plan numbers are measured (item 25)** — every count above was measured by the controller on 2026-10-07 at tip `0026e5e`; subagents re-measure and report actuals, never assume.
- **EN/ZH parity gate (N7):** fence-internal `](target)` shapes identical between trees; `--parity` counts them. Item 4: a quality-round comment translation that adds/removes `](…)` can trip a false PARITY_MISMATCH; diff link shapes, fix real asymmetry, never pad. API-Reference's split-time `links en=1 zh=2` is a real asymmetry to resolve.
- **Two-phase cross-links (batch-3 proven):** when doc A links doc B and B migrates later in the same batch, A's commit keeps the transitional form; B's own commit flips A's link (A gets re-staged in B's commit — expected and correct). See §0.4 for the recommended T1–T3/T4 simplification.
- **`new Rere` grep is adjudicated, not emptied (new ruling this batch):** intentional `// ❌ 错误：new RereDoubleMatrix(...)` anti-pattern illustrations in API-DESIGN L100/L273 are pedagogically required (they teach the facade rule). Keep them. Only fix `new Rere` that appears as working code (YSD L96/L107).
- **Severity label mapping (item 62 — FIXED house policy, batch-6 capstone):** in the ZH tree, `Caution` → **警告**, `Note` → **注意**. Do NOT flatten both to 注意. Every caution/note blockquote authored in batch-8 uses this mapping. Reviewers reject a ZH tree that flattens the two-tier taxonomy.
- **EN-tree presentation println labels MUST be English (item 63 — house pattern, tightened from item 24):** in EN content files, `System.out.println("...")` presentation labels are English. Data-bearing literals (item 24) stay byte-identical EN==ZH. Apply to every EN tree file authored in this batch (T1–T4).

### Playbook A — quality-pass rules (applies to every migrated file)

1. **EN is the authority.** Fix structure/content in the EN version first; then proofread the ZH version **against the finished EN version** (not merely against the split draft). ZH must read as native Chinese prose — no leftover English paragraphs (design §6 语言纯度), no translationese where avoidable.
2. **Resolve every TODO-i18n marker** (all five shapes above). End state of `grep -rn "TODO-i18n" docs/en/<Name>.md docs/zh/<Name>.md` is empty.
3. **Template** (design §2), two tiers:
   - **Scripted** (checker green required): switcher line in the correct language form, `## Table of Contents` / `## 目录`, `## Quick Start` / `## 快速上手`, `## See Also` / `## 相关文档`.
   - **Quality-pass owned** (judgment; reviewers verify): single-language H1 (strip the parenthetical); switcher line **directly under H1** (`**English** | [简体中文](../zh/<same-name>)` in EN, mirrored in ZH); one-line positioning sentence naming the relevant facade (`Plots`/`Linalg`/`ML`/… as appropriate; for YSD name `ISerializableModel`/`YsdFormat`; for HPC name the backend story); Quick Start body is a **complete runnable class** (imports + `public class` + `main`) — **all four sources currently have ZERO complete classes, so the Quick Start upgrade is mandatory and is the only thing the compile harness will see**; free-form core sections; topic docs get an `## Examples` / `## 示例` section linking an existing `examples/<Name>-Examples.md` if one exists (none of the four has a matching examples doc — see below), and `## See Also` / `## 相关文档` links meaningful up/downstream docs.
   - **What the sources already have vs what quality pass ADDS (measured h2 inventory):**
     - `API-DESIGN-PHILOSOPHY.md`: has `## 目录` (anchor TOC — keep, re-derive per tree) + 14 numbered h2 + 2 appendices. **ADD switcher + `## Quick Start` (complete class) + `## See Also`**; H1 `# yishape-math API 设计哲学与最佳使用实践` → native single-language H1 per tree (`# API Design Philosophy and Best Practices` / `# yishape-math API 设计哲学与最佳使用实践` — decide the EN H1 in the quality pass; do not keep a mixed H1).
     - `API-Reference.md`: has `## 概述 / Overview` … `## 时间序列分析 / Time Series Analysis` (17 slash-pair h2) including `## 快速开始指南 / Quick Start Guide` (multi-snippet, no complete class) — **ADD switcher + `## Table of Contents` (anchored) + upgrade Quick Start to one complete runnable class + `## See Also`**; rewrite the `RerePlot` / `ClassificationResult` / `Plots`-returns-`RerePlot` surfaces (probes A/B).
     - `HPC-Performance.md`: has `## 概述` + 7 numbered h2 (SISD / SIMD / HPC / benchmarks / selection / validation / source) — **ADD switcher + `## Table of Contents` + `## Quick Start` (complete class: e.g. `HpcSwitch.enable()` + a small `svd()` with a printed norm) + `## See Also`**; fix probes D/F/I/J; keep the 2 `mermaid` fences and 1 `xml` fence with their tags; keep the 3 external links.
     - `YSD-Model-Serialization.md`: has `## 概述` … `## 版本历史` (10 slash-pair h2) including `## 快速上手 / Quick Start` (fenced fragments with imports but no complete class) and `## 相关文件 / Related Files` (plain-text paths, **zero links**) — **ADD switcher + `## Table of Contents` + upgrade Quick Start to one complete class (the save/load pair from probes, actually run) + `## See Also`** (turn Related Files into real links where the target is a doc we ship; yishape-dl paths stay plain text with a note that they live in another repo).
     - H1 forms: API-Reference / HPC / YSD use `# 中文 (English)` parenthetical; API-DESIGN uses mixed `# yishape-math API 中文`. Verify the split yields a single-language H1 per tree; fix in the quality pass if not.
4. **Code comments follow file language**: EN files English comments, ZH files Chinese comments. Code identifiers, API names, math symbols, string literals stay untranslated (item 24 distinction). The `// ✅ 正确 / ❌ 错误` comment pairs in API-DESIGN are content, not cruft — translate the prose half, keep the check/cross markers.
5. **Stale content must not survive.** Playbook C below. Also fix in-pass: broken links, wrong years, competitor-library dependency claims, `Java 21`→`Java 25` / `JDK 21+`→`JDK 25+`, wrong system-property names (probe F), non-existent classes (probes A/B/E/H).
6. **N7 watch**: comment translation must keep fence-internal `](target)` shapes identical between trees. If a pair fails `--parity`, diff the link shapes; fix real asymmetry, never pad.
7. **Compile errors are alarms**: `DocExampleCompileTest` failures are API-drift clues. Per CLAUDE.md §7f three-phase: find root cause, fix the **documentation example**, never the library code. **The compile harness only compiles complete classes — fragment fences are API-checked by hand**: before the gate step, verify EVERY snippet (fragment, class-only, or complete) against the real API signatures (read `Plots.java` / `IPlot.java` / `IClassifier.java` / `ClfResult.java` / `IClustering.java` / `ITransform.java` / `ISerializableModel.java` / `YsdArchive.java` / `YsdFormat.java` / `HpcConfig.java` / `HpcSwitch.java` / `HpcLapackDecomps.java` / `ClfWrapper.java` / `ml/dr/*`), and recompute every numeric claim in comments (`// ≈0.975` style — `≈` for float results, `=` only for exact values). Non-compiling fragments, wrong return-type assumptions, and wrong annotated outputs are review blockers. When in doubt, wrap the snippet in a real class and `javac -cp target/classes` it in a scratch dir OUTSIDE the repo (slf4j-api jar needed at runtime: `~/.m2/repository/org/slf4j/slf4j-api/1.7.36/slf4j-api-1.7.36.jar` — Windows classpath needs backslashes or a Windows-style path; a unix-style `/c/...` path yields `NoClassDefFoundError: org/slf4j/LoggerFactory`).
   - **Caution house style (Q2 adjudication 2026-10-07, applies to every measured-broken API below):** bilingual blockquote in both trees, containing (1) the broken call exactly as the legacy doc wrote it, (2) the **measured** failure (compile message / `ClassNotFoundException` / `result=null` — quote the probe output from §0.5, do not paraphrase vaguely), (3) the working alternative that was **actually run**, with its measured output (`P_A_OK class=SvgPlot`, `P_C_OK labels_len=30 centers=3`, `P_E2_OK xgb=RereXGboost`, …). Severity label in the ZH tree: **警告** for a broken/crashing API, **注意** for a caveat (item 62). Never present a known-broken API as working.
   - **Measured broken APIs (quality pass MUST fix doc-side + caution blockquote, §0.5 probes):**
     - `RerePlot` + all `static RerePlot …` Plots signatures (probe A) → `IPlot`.
     - `ClassificationResult` (probe B) → `ClfResult`.
     - `IClustering.getResult()` / `result.getClusters()` (probe C) → `fitPredict` / `getClusterCenters` / `KMeansResult.getAssignments()`.
     - `HpcLapackDecomps.trySvd(double[][])` (probe D) → `trySvd(IMatrix<Double>)` → `Tuple3`, null on failure.
     - `RereMLP` / `RereCrossAttention` (probe E) → drop/rewrite.
     - `yishape.math.hpc.*` property names (probe F) → `yishape.hpc.*`.
     - `ML.clf.xgboost()` (probe G) → `ML.clf.xGboost()`.
     - `IDimReduction` (probe H) → `ITransform`.
     - `benchmarks/…` paths (probe I) → reframe or drop.
     - `JDK 21+` (probe J) → Java 25.
   - **Imports (API-Reference, 0 measured):** any fence promoted to a complete class must carry explicit imports. API-DESIGN appendix imports must be corrected (probe H).
8. **ZH purity manual sweep (the automated scans MISS these classes)**: bilingual string literals left in a ZH file, English prose comments inside ZH fences, whole leftover English paragraphs in ZH prose. Sweep both files by hand before gates.
9. **Facade style:** newly authored prose and every Quick Start uses the static facades (`Linalg`/`Stats`/`ML`/`Opts`/`AD`/`VI`/`Signals`/`TSA`/`Plots`) — CLAUDE.md: 外部调用一律使用 `Linalg`/`AD` 等静态工厂，禁止 `new RereXXX()`. Exception: intentional `// ❌ 错误` anti-pattern illustrations (API-DESIGN L100/L273) stay. YSD's `new RereXGboost()` becomes `ML.clf.xGboost()` (probe G). Never invent a facade overload (`ML.clf.xgboost()` is wrong — case matters).

### Playbook B — per-doc pipeline commands (parameterize `<Name>`; batch = batch8)

**Process ONE doc fully (split → quality pass → gates → commit) before landing the next. Serial landing is a commit-atomicity requirement.** Content prep may be staged in parallel (§0.4) but landing/commits are T1 → T2 → T3 → T4.

```bash
# 1. split (deterministic; overwrites drafts — NEVER re-run after the quality pass)
python scripts/split_bilingual_docs.py docs/<Name>.md --en-out docs/en/<Name>.md --zh-out docs/zh/<Name>.md
# (for parallel staging: point --en-out/--zh-out at scratch first, copy in at landing)

# 2. quality-pass both trees per Playbook A (report at target/doc-split-report/<Name>.en.md.report.md;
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
#   expected scan count grows +2 per migrated doc (after batch-7's 66):
#   T1 → 68, T2 → 70, T3 → 72, T4 → 74

# 8. compile harness (fix DOC on failure, per Playbook A rule 7)
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q
#   fallback order: + -Dmaven.compiler.encoding=UTF-8, then mvn compile && surefire:test
#   expect Tests run: 31 green either way
#   NOTE: sources have 0 complete classes until Quick Start is upgraded — the harness
#   only sees the new Quick Start class per doc (and any fence you complete-ify)

# 8b. book/ + cross-ref flip (register item 9): re-grep ALL 4 batch-8 names every task
#     (book/, root READMEs, tree READMEs, tree docs, remaining legacy files); flip a hit
#     ONLY when the link target is deleted in THIS commit (else leave for its task):
grep -rn 'API-DESIGN-PHILOSOPHY\.md\|API-Reference\.md\|HPC-Performance\.md\|YSD-Model-Serialization\.md' \
    README.md README.zh-CN.md book/ docs/*.md docs/examples/*.md docs/en docs/zh
#   (drop each name from the pattern as it migrates; promotion/ is gitignored — ignore it)

# 9. commit (one commit per source doc) — ATOMICITY CHECK first:
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only
#   MUST contain: D docs/<Name>.md, A exactly that pair's 2 files, plus the exact flips
#   from the per-task list. If a NOT-yet-committed doc's files appear → STOP, unstage them
#   (`git restore --staged <path>` — safe), then commit.
git commit -m "docs(batch8): migrate <Name> to en/zh trees

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

**Links to not-yet-migrated docs** (`../Audio-Operations.md`, `../examples/Audio-Examples.md`, and any sibling platform doc not yet landed) keep pointing at legacy files — correct, do not flip.

### Playbook C — stale-content grep (must be empty on migrated files)

```bash
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|JDK 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh
```

**Note the `JDK 21` addition (probe J)** — the batch-5 recipe only had `Java 21` and misses `JDK 21+`. Also check, as adjudicated per-doc (not part of the global grep):
- `RerePlot|ClassificationResult|IDimReduction|RereMLP|RereCrossAttention|yishape\.math\.hpc` on the migrated batch-8 files — expect empty after quality pass.
- `new Rere` on the migrated files — **adjudicate** (API-DESIGN's two `// ❌` anti-pattern lines are KEEP; any other hit is a facade-rule violation).

Measured 0 hits for the standard list on all 4 sources at plan time except `JDK 21` (1 hit, HPC L10). `new Rere` = 2 (DESIGN, intentional) + 2 (YSD, to fix).

### Known reference targets (links INTO these docs — measured flip matrix, 2026-10-07 at tip `0026e5e`)

Link-form conventions (verified against migrated neighbors): root `README.md` → `docs/en/<Name>.md`; root `README.zh-CN.md` → `docs/zh/<Name>.md`; tree files → same-dir bare form (`API-Reference.md`, `HPC-Performance.md` — no `./`, no `../` after flip). From `docs/{en,zh}/` toward a sibling platform doc: bare name. From `docs/{en,zh}/examples/` toward a tree topic file: `../<Name>.md`.

> **RE-VERIFY every line number at landing time** (register 25 / batch-7 probe D lesson). Batch-7 flips the same four index files first; in-place link flips keep line numbers stable, but quality-pass reflow is possible. The L-numbers below are the pre-batch-7 measurement.

**Task 1 — YSD-Model-Serialization (2 flips; target dies THIS commit):**
- `docs/en/README.md:75` → `YSD-Model-Serialization.md` (table row)
- `docs/zh/README.md:71` → `YSD-Model-Serialization.md` (table row)
- **No root README entry exists for YSD (measured) — do NOT add one** (root READMEs are split-only per design §0; the missing entry is pre-existing).

**Task 2 — HPC-Performance (6 flips; target dies THIS commit):**
- `README.md:761` → `docs/en/HPC-Performance.md` (Core Classes Documentation list)
- `README.md:944` → `docs/en/HPC-Performance.md` (blockquote "Full documentation")
- `README.zh-CN.md:761` → `docs/zh/HPC-Performance.md`
- `README.zh-CN.md:944` → `docs/zh/HPC-Performance.md`
- `docs/en/README.md:74` → table row
- `docs/zh/README.md:70` → table row

**Task 3 — API-DESIGN-PHILOSOPHY (4 flips; target dies THIS commit):**
- `README.md:744` → `docs/en/API-DESIGN-PHILOSOPHY.md`
- `README.zh-CN.md:744` → `docs/zh/API-DESIGN-PHILOSOPHY.md`
- `docs/en/README.md:55` → table row
- `docs/zh/README.md:51` → table row

**Task 4 — API-Reference (4 flips; target dies THIS commit):**
- `docs/en/README.md:48` → prose link "**API details**"
- `docs/en/README.md:54` → table row
- `docs/zh/README.md:44` → prose link
- `docs/zh/README.md:50` → table row
- **No root README entry exists for API-Reference (measured) — do NOT add one.**

**Total: 16 flip sites** (2 + 6 + 4 + 4). Plus any newly-authored sibling See Also transitional pairs (§0.4 — recommended: none, siblings authored in T4).

**Two-phase pairs created by NEW authored text:** only if a task authors a forward sibling link (§0.4 recommended avoidance). Example-doc back-links and topic `## Examples` links: none of the four has a matching `examples/<Name>-Examples.md`, so do not invent one. API-Reference's existing `examples/Matrix-Examples.md` links are already correct bare form (verify they still resolve after landing).

**Not flipped this batch (correct as-is):** all Audio links (`docs/en/README.md:47,:73`, `docs/zh/README.md:43,:69`), `promotion/` (gitignored, item 17a — opportunistic only), `book/` (zero hits, item 9), any batch-7 target (batch-7 flips those). API-DESIGN's 14 self-anchor `#…` links are **intra-file** — hand-verified per tree, not flip sites.

### API context (verified against source on disk AND by execution 2026-10-07 — re-verify, do not assume)

- **`Plots` facade** returns `IPlot` everywhere (`Plots.of()` `Plots.java:110` → `IPlot`; runtime class `SvgPlot`). **There is no `RerePlot`** (probe A). `IPlot` = `extends Chart2d, ChartStyleConfig, ChartExport, Serializable`. `SvgPlot` extras not on `IPlot`: `histogram(IVector)`, `histogram(IVector,int)`, `facetGrid`, `maxScatterPoints`, `interactiveHtml` (batch-7 probe B).
- **`IClassifier`** (`ml/clf/IClassifier.java`): `fit(IMatrix, String[])` → `IClassifier`; `getMetrics()` → `ClassificationMetrics`; **`default ClfResult getResult()`** (NOT `ClassificationResult`). Extends `ISerializableModel`. `ML.clf` factories: `logisticRegression()`, `randomForest()`, **`xGboost()`** (capital G), `kNN(k)`, `ensembleClassifier(...)`, `decisionTree()`, `linearSvm()`, `loadClassifier(path)`.
- **`IRegression`**: `fit(IMatrix, IVector)` → `IRegression`; `getResult()` → `RegressionResult`. (Register 18: linear fit ignores L1/L2 — caution only.)
- **`IClustering`**: `fit` / `fitPredict` / `predict` / `getClusterCenters` — **no `getResult()`** (probe C). `ML.clu.kMeans(...)` → `KMeansPlusPlus`.
- **`ml/dr/`**: `RereFA/RereKernelPCA/RereNMF/RerePCA/RereSVD/RereTSNE/RereUMAP`. No `IDimReduction` (probe H). `ML.dr.pca(n)` etc. return `com.yishape.lab.math.ml.preprocessing.ITransform` (`fit`/`transform`/`fitTransform`).
- **YSD surface (probes E/G verified working):** `ISerializableModel` (`toYsd`/`fromYsd`/`toParams`/`fromParams`/`save`/`load`/`load(path,target)`/`loadLegacyJson`), `YsdArchive` (`create()`/`putParam`/`putParamFloat`/`putMeta`/`setYsdVersion`/…; `YSD_VERSION = 3`), `YsdFormat` (`save`/`load`/`loadParams`/`loadServingProperties`/`loadSynset`/`extractParamShapes`). `ClfWrapper.loadClassifier` wraps `ISerializableModel.load`. Version history table claims `0.6.0 | 2026-07` — pom is `0.6.0-SNAPSHOT`; state honestly (SNAPSHOT line, not a released 0.6.0).
- **HPC surface (probes D/F verified):** `HpcSwitch.enable()/disable()/isEnabled()` (runtime toggle; `PROP_ENABLE = "yishape.hpc"` read at `HpcConfig.java:79`); `HpcConfig` thresholds `yishape.hpc.svd.minTotalElements`, `yishape.hpc.gemm.minFlops`, `yishape.hpc.qr.minTotalElements`, etc. **`HpcConfig` still declares DL threshold constants** (`PROP_CONV_MIN_ELEMENTS`, `PROP_POOL_MIN_ELEMENTS`, `PROP_MHA_MIN_ELEMENTS`, …) at HEAD — the removal plan Phase 2 said to delete DL thresholds but they remain as unused constants; HPC-Performance does not mention them (do not add them; if the quality pass notes them, it is a carry/observation, not a doc rewrite).
- **`HpcLapackDecomps`**: `trySvd(IMatrix<Double>)` → `Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>>`, returns **null** on HPC-unavailable (probe D). Also `tryQr`/`tryLu`/`tryCholeskyL`/`tryEigenSymmetric`/`tryEigenNonsymmetric`/`trySolveSquareRhs`/`trySolveMultiRhs`/`tryInverse`/`tryDet`/`tryCond`/`tryRank`.
- **Fragment-heavy docs:** all four are fragment/class-only territory (0 complete classes) — Playbook A rule 7 applies fence-by-fence. Only the four Quick Start upgrades become compile-gated complete classes (plus anything else you complete-ify). Annotated outputs must match actual runs (backend-portable — reword any result that is seed/backend-dependent after checking 3 runs).
- **pom version:** `0.6.0-SNAPSHOT` (root). HPC-Performance's `yishape-math-hpc` dependency block says `<version>0.3.x</version>` (L138) — verify against the bridge's actual version and fix or hedge.

---

## Tasks

### Task 0: Pre-flight

**Files:** none

- [ ] **Step 1: Confirm the harness is still green and batch-7 has landed (or is landing first)**

```bash
python scripts/split_bilingual_docs.py --self-test          # 61/61 passed
python scripts/check_doc_links.py --self-test               # self-test failures: 0
python scripts/check_doc_template.py --self-test            # 7/7 passed
python scripts/han_purity_scan.py --self-test               # self-test failures: 0
python scripts/zh_fence_comment_scan.py --self-test         # self-test failures: 0
python scripts/check_doc_links.py                           # scanned 66 file(s) if batch-7 landed (60 if not)
git status --short | wc -l                                  # re-measure WIP count — untouched by us
git log --oneline -5                                        # batch-7 chain intact
git status --porcelain -- docs/ README.md README.zh-CN.md   # empty — all batch-8 targets clean
ls docs/*.md | wc -l                                        # 5 after batch-7 (Audio + 4 batch-8)
ls docs/examples/*.md | wc -l                               # 1 (Audio-Examples only)
grep -rn 'API-DESIGN-PHILOSOPHY\.md\|API-Reference\.md\|HPC-Performance\.md\|YSD-Model-Serialization\.md' book/   # expect empty
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|JDK 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' \
    docs/API-DESIGN-PHILOSOPHY.md docs/API-Reference.md docs/HPC-Performance.md docs/YSD-Model-Serialization.md
#   expect only JDK 21 (HPC L10) — record it
grep -n 'new Rere' docs/API-DESIGN-PHILOSOPHY.md docs/API-Reference.md docs/HPC-Performance.md docs/YSD-Model-Serialization.md
#   expect 4 hits (2 DESIGN anti-pattern + 2 YSD to fix) — record them
python scripts/han_purity_scan.py docs/en | tail -1         # switcher=31 after batch-7 … HAN-OUTSIDE-STRINGS=0
python scripts/zh_fence_comment_scan.py docs/zh | tail -1   # … english-prose=13 (baseline, item 39)
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | wc -l   # 60 after batch-7
python scripts/split_bilingual_docs.py --parity docs/en docs/zh | tail -1   # 32 pair(s): 32 ok, 0 mismatch
```

Any deviation → STOP and report (do not "fix" pre-existing drift silently). If batch-7 has NOT landed, either land batch-7 first or record the 60-baseline and adjust every "+2 per doc" target by −6. No commit (Task 0 creates nothing).

---

### Task 1: YSD-Model-Serialization (472 lines — 9 java + 1 json, 0 links, 3 class-only, 93 split markers)

**Files:**
- Delete: `docs/YSD-Model-Serialization.md`
- Create: `docs/en/YSD-Model-Serialization.md`, `docs/zh/YSD-Model-Serialization.md`
- Link flips: the **2** sites in the Task-1 flip list above

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass per Playbook A). Watch:
  - **Item 62 severity mapping (Caution → 警告 / Note → 注意) and item 63 EN println labels English** apply to every blockquote and every EN fence in this doc.
  - **H1 parenthetical** `# YSD 模型序列化协议 (YSD Model Serialization Protocol)` → native single-language H1 per tree; switcher directly under it.
  - **ADD `## Table of Contents` + `## See Also`**; **UPGRADE `快速上手 / Quick Start` to one complete runnable class** (imports + `public class` + `main`) using the save/load pair from probe E — `YsdArchive.create().putParam(...)` + `YsdFormat.save` + `YsdFormat.load` — **compile AND run it in scratch outside the repo**; annotated outputs must match.
  - **Probe G (facade + case):** rewrite `RereXGboost xgb = new RereXGboost()` (L96, L107) to `var xgb = ML.clf.xGboost();` (or `IClassifier xgb = ML.clf.xGboost();`). Caution blockquote: broken `new RereXGboost()` / `ML.clf.xgboost()` + measured failures + the working `ML.clf.xGboost()` actually run (`P_E2_OK xgb=RereXGboost`).
  - **Probe E (dead classes):** `RereMLP` / `RereCrossAttention` (L391–393) do not exist. Rewrite the「从旧自定义 ZIP 迁移」subsection against reality (tree/ML models via `ISerializableModel`; DL modules are yishape-dl's `ModuleSerializer`) or drop it with a caution. Do not present non-existent classes as working.
  - **Related Files (L459–464) is plain text with zero links.** Convert in-repo entries to real links (`ISerializableModel.java` etc. via `../../src/main/java/com/yishape/lab/math/ml/...` — verify the `../../` depth from `docs/en|zh/`); yishape-dl entries stay plain text + a note that they live in another repository. Then `## See Also` links meaningful neighbors (e.g. `Machine-Learning.md`, `API-Reference.md` — **transitional `../API-Reference.md` if T4 has not landed, else bare**; see §0.4).
  - **Version history (L472) claims `0.6.0 | 2026-07`.** pom is `0.6.0-SNAPSHOT` — state the snapshot status honestly; do not present a released 0.6.0.
  - **Numeric/byte claims** (`count × 8` bytes, little-endian, `YSD_VERSION = 3`) → verify against `YsdArchive.java`/`YsdFormat.java`.
  - **Item 24 literals:** ZIP entry names (`ysd.json`, `p/…`, `serving.properties`, `synset.txt`) and JSON keys are data (byte-identical EN==ZH). The `=== 训练并保存 ===` style comments are presentation (translatable).
  - Facade rule 9 + ZH purity sweep. 3 class-only fences are API signature listings — hand-verify against `ISerializableModel.java` (default `toYsd`/`fromYsd`/`save` match the doc; `load(String)` returns null on failure — the doc already says this; keep it).
- [ ] **Step 2:** Playbook B steps 3–8 (template → parity → purity → markers → links → mvn). Link scan must reach **68**.
- [ ] **Step 3:** Playbook B step 8b — flip the **2** Task-1 sites. Audio untouched. `book/` re-grep (expect empty).
- [ ] **Step 4:** Playbook B step 9 — atomicity check (`git diff --cached --name-only` must show: `D docs/YSD-Model-Serialization.md`, the 2 new tree files, exactly the 2 flips in `docs/en/README.md` + `docs/zh/README.md` — and NOTHING else; **5 paths total**), then commit `docs(batch8): migrate YSD-Model-Serialization to en/zh trees` with trailer `Co-Authored-By: Claude Code <noreply@anthropic.com>`. Never `git add -A`.

---

### Task 2: HPC-Performance (448 lines — 4 java fragments + 2 bash + 2 mermaid + 1 xml, 152 table rows, 8 mixed h2)

**Files:**
- Delete: `docs/HPC-Performance.md`
- Create: `docs/en/HPC-Performance.md`, `docs/zh/HPC-Performance.md`
- Link flips: the **6** sites in the Task-2 flip list above

- [ ] **Step 0: (removed — Q1 decided 2026-10-07: migrate-as-is, NOT blocked).** T2 proceeds unconditionally. Do not hold for any HPC documentation rewrite; none is scheduled.
- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass). Watch:
  - **Item 62 severity mapping (Caution → 警告 / Note → 注意) and item 63 EN println labels English** apply to every blockquote and every EN fence in this doc.
  - **H1** `# HPC 高性能计算模式 / HPC High Performance Computing Mode` → native single-language H1 per tree; switcher under it.
  - **ADD `## Table of Contents` + `## Quick Start` (complete class) + `## See Also`.** Quick Start suggestion: `HpcSwitch.enable()` + build a small matrix + `matrix.svd()` + print a residual, with imports and `main`. Compile AND run in scratch (HPC may be unavailable → the example must be honest that `trySvd`/native paths return null and the Java path still works).
  - **Probe J (stale JDK + misplaced flag):** L10 `JDK 21+` → `JDK 25+` (or "Java 25"); move `--enable-native-access=ALL-UNNAMED` out of the SIMD block (L58) into the HPC enable section (it is an FFM flag). Keep `Java 25.0.3` in the benchmark environment line.
  - **Probe F (property names):** L149–153 `yishape.math.hpc.enable` / `yishape.math.hpc.svd.minTotalElements` / `yishape.math.hpc.gemm.minFlops` → measured `yishape.hpc` / `yishape.hpc.svd.minTotalElements` / `yishape.hpc.gemm.minFlops`. Also describe `HpcSwitch.enable()/disable()` as the runtime toggle (it is not a system-property reader). Caution blockquote with the wrong and right names (byte-identical property keys across trees — item 24 data literal).
  - **Probe D (trySvd signature + null contract):** L127 `double[][] result = HpcLapackDecomps.trySvd(matrixData);` → real signature `Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> trySvd(IMatrix<Double> matrix)` returning **null** when HPC is unavailable. Caution with measured compile failure + working alternative actually run.
  - **Probe I (benchmarks/ missing):** §7 lists `benchmarks/out/*.csv` etc. — directory does not exist. Reframe as "methodology (raw data not shipped)" or drop the paths. Do not present unopenable paths.
  - **Maven block (L134–140)** says `yishape-math-hpc` `<version>0.3.x</version>` — verify against the bridge artifact version; fix or hedge (`0.3.x` may be stale).
  - **Keep** the two `mermaid` fences (architecture + backend-selection flowchart) and the `xml` dependency fence with their tags; translate only the node labels' prose half in the ZH tree (item 24: keep identifiers). The 3 external links stay external.
  - **Fallback narrative (L121, L425):** `matrix.svd()` "回退 SIMD → SISD" — CLAUDE.md linalg chain is `GPU → HPC → SIMD → SISD`. Hedge to match reality (mention GPU as the first tier if GPU is in the chain for this op, or say "falls back through the Java tiers"); do not invent a chain.
  - **Benchmark numbers:** 152 table rows of measured timings. Do NOT re-run the full benchmark suite; keep the numbers but add a provenance note (measured on the stated machine/JDK, not guaranteed on other hardware). Any number you do re-quote in prose must come from the table (never re-derive by subtraction).
  - Item 24 literals (property keys, crate names) + ZH purity sweep.
- [ ] **Step 2:** Playbook B steps 3–8. Link scan must reach **70**.
- [ ] **Step 3:** Playbook B step 8b — flip the **6** Task-2 sites (4 root + 2 tree). Audio untouched.
- [ ] **Step 4:** Playbook B step 9 — atomicity (`D docs/HPC-Performance.md` + 2 new files + exactly the 6 flips spanning 4 files — `README.md`, `README.zh-CN.md`, `docs/en/README.md`, `docs/zh/README.md`; nothing else; **7 paths** total = 1 D + 2 A + 4 M — count distinct FILES, not flip sites) → commit `docs(batch8): migrate HPC-Performance to en/zh trees`.

---

### Task 3: API-DESIGN-PHILOSOPHY (1457 lines — 55 java fragments, 14 self-anchors, **425 split markers**)

**Files:**
- Delete: `docs/API-DESIGN-PHILOSOPHY.md`
- Create: `docs/en/API-DESIGN-PHILOSOPHY.md`, `docs/zh/API-DESIGN-PHILOSOPHY.md`
- Link flips: the **4** sites in the Task-3 flip list above

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass). Watch:
  - **Item 62 severity mapping (Caution → 警告 / Note → 注意) and item 63 EN println labels English** apply to every blockquote and every EN fence in this doc.
  - **H1** `# yishape-math API 设计哲学与最佳使用实践` → native single-language H1 per tree (decide the EN H1 in the quality pass; do not keep mixed). Switcher under it.
  - **`## 目录` is an anchored TOC with 14 self-links** (`#1-核心设计哲学` … `#14-性能注意事项`). Keep it as `## Table of Contents` / `## 目录`; **re-derive every anchor from the actual heading text in THAT tree** (EN slugs come from EN headings, ZH from ZH — do not copy the legacy Chinese slug into EN). `check_doc_links.py` does NOT verify anchors — hand-check each of the 14.
  - **ADD `## Quick Start` (complete class) + `## See Also`.** Quick Start: a minimal facade-tour class (`Linalg.eye` + `ML.clf.logisticRegression` or just `Linalg` + one op) with imports and `main`. Compile AND run.
  - **425 split markers** (en 408 / zh 17) — the quality-pass budget for this task is the largest in the batch. Most are `translate to en:` on Chinese-only headings/paragraphs and `comment needs en translation:` on the `// ✅ 正确 / ❌ 错误` comments. Translate the comment prose, keep the markers.
  - **Probe H (dead import):** appendix A L1353 `import com.yishape.lab.math.ml.dr.IDimReduction;` — type does not exist. Replace with `com.yishape.lab.math.ml.preprocessing.ITransform` and fix any `IDimReduction` type mentions (L153 area).
  - **Probe C (kMeans getResult):** L198, L618–624, L1402 claim `ML.clu.kMeans(3).fit(X).getResult()` and `result.getClusters()` / `result.getResult()`. Rewrite to `fitPredict` / `getClusterCenters` (working alternative actually run: `P_C_OK labels_len=30 centers=3`) with a caution blockquote.
  - **Probe K (logistic getResult null):** L190–192 present `ML.clf.logisticRegression()` as ready to read results via `getResult()`. Add the register-19 caution (measured `result=null`) pointing at the `fit()` return value / `predict`.
  - **`new Rere` L100/L273 are intentional `// ❌ 错误` anti-patterns — KEEP** (adjudicated; see Playbook A rule 9 exception). Do not "clean them up".
  - **Mixed headings (15):** `### 2.1 Linalg - 线性代数入口` style (`中文 - English` / `中文（English）`) → clean single-language splits per tree. The 17 H2s are Chinese-only numbered — EN tree gets English numbered H2s, ZH keeps Chinese.
  - **Table cells with `中文 / English`** (e.g. the 十大入口类 facade table) — split per cell (item 24: data cells like package paths byte-identical).
  - **Register 29 (minimize contract):** §7 Opts patterns must keep the negate-to-maximize note. Do not convert them into Maximize+positive-coefficients.
  - **Register 28 caution** if the §7 online-optimizer example passes `double[]` to `RereOnlineSGD/Adam.step()` (measured CCE on double) — use `float[]` or add the caution.
  - Facade rule 9 + ZH purity sweep. 55 fragment fences → hand-verify every API claim (Playbook A rule 7) against `Linalg`/`ML`/`Opts`/`VI`/`Signals`/`TSA`/`Plots`/`Stats`/`DataFrame` facades at HEAD. Recompute every `// ≈…` numeric claim.
- [ ] **Step 2:** Playbook B steps 3–8. Link scan must reach **72**.
- [ ] **Step 3:** Playbook B step 8b — flip the **4** Task-3 sites. Audio untouched.
- [ ] **Step 4:** Playbook B step 9 — atomicity (`D docs/API-DESIGN-PHILOSOPHY.md` + 2 new files + exactly the 4 flips spanning 4 files; nothing else; **7 paths** total) → commit `docs(batch8): migrate API-DESIGN-PHILOSOPHY to en/zh trees`.

---

### Task 4: API-Reference (1751 lines — 39 java fences, 33 class-only API listings, **RerePlot/ClassificationResult rewrite**, 45 split markers)

**Files:**
- Delete: `docs/API-Reference.md`
- Create: `docs/en/API-Reference.md`, `docs/zh/API-Reference.md`
- Link flips: the **4** sites in the Task-4 flip list above

- [ ] **Step 1:** Playbook B steps 1–2 (split + quality pass per Playbook A). Watch:
  - **Item 62 severity mapping (Caution → 警告 / Note → 注意) and item 63 EN println labels English** apply to every blockquote and every EN fence in this doc.
  - **Q2 adjudication (2026-10-07): FULL REWRITE of every fictional/wrong API against `src/main/java`. Do NOT shrink the doc into an index.** Every probe finding gets the caution house style (broken call + measured failure + working alternative actually run — cite the §0.5 probe outputs verbatim). Probes applying to this doc: A, B, B2/K (and any further wrong return types found while hand-verifying the 33 class-only fences).
  - **H1** `# API 参考手册 (API Reference)` → native single-language H1 per tree. Switcher under it.
  - **ADD `## Table of Contents` (anchored) + `## See Also`**; **UPGRADE `快速开始指南 / Quick Start Guide` to one complete runnable class** (imports + `public class` + `main` — the source's quick-start snippets have **0 imports measured**). Compile AND run.
  - **Probe A (the big one — `RerePlot` does not exist):** rewrite the `### RerePlot 类` section (L962–) and the whole `Plots` factory block (L304–348, `static RerePlot of()/line()/scatter()/…`) against `IPlot` (`Plots.java` returns `IPlot`; runtime `SvgPlot`). Caution blockquote (severity 警告 in ZH): broken `RerePlot` + measured compile failure `找不到符号 类 RerePlot 位置: 程序包 com.yishape.lab.math.plot` + working `IPlot plot = Plots.of(800, 600);` actually run → `P_A_OK class=SvgPlot`. Note `SvgPlot`-only methods (batch-7 probe B) where the doc shows `histogram`/`facetGrid`/`maxScatterPoints`/`interactiveHtml`.
  - **Probe B / B2 (`ClassificationResult` does not exist):** rewrite `### ClassificationResult 类` (and every `ClassificationResult getResult()` mention: L736, L1381, L1387) against `ClfResult` (`IClassifier.getResult()` is `default ClfResult getResult()`). Caution (警告): broken name + measured `Class.forName(...) → java.lang.ClassNotFoundException` + the real type name and package.
  - **Probe K (register 19):** L1381/L1387 present `lr.getResult()` / `logReg.getResult()` after fit as the way to read output — measured `P_B_OK result=null`. Caution (警告) + point at the `fit()` return value / `predict` as the working path actually exercised.
  - **`examples/Matrix-Examples.md` links (L176 area, ×2):** already correct bare tree-relative form after landing — verify they resolve to `docs/en/examples/Matrix-Examples.md`; no flip needed.
  - **0 imports across 39 fences (measured).** Any fence you complete-ify gets imports. The 33 class-only fences are signature listings — hand-verify each against `src/main/java` (Playbook A rule 7): `RereLBFGS`, `RerePCA`, `RereTSNE`, `RereUMAP`, `RereLinearRegression`, `RereLogisticRegression` (note: implements `IClassifier, IGradientFunction, IObjectiveFunction` — `ISerializableModel` comes via `IClassifier`), `RereMathUtil` (**exists** at `src/main/java/com/yishape/lab/math/RereMathUtil.java`), `IRegression`/`IClassifier`, `RegressionResult`, `DataFrame`/`Column`/`ColumnType`, `TimeSeriesData`/`TimeSeriesAnalyzer`/`TimeSeriesForecasting`/`TimeSeriesFiltering`/`TimeSeriesDecomposition` (all exist — verified). Fix any other wrong return types the way probes A/B were fixed.
  - **17 mixed h2 / 78 mixed headings** — every heading is `中文 / English`; clean single-language splits per tree.
  - **`## 高性能计算 / High-Performance Computing` section** overlaps HPC-Performance — keep it as a short index and link `HPC-Performance.md` (bare, already landed in T2) rather than duplicating benchmark tables.
  - **Facade rule 9** (no `new Rere` as working code — measured 0 in this source; keep it that way) + item 24 literals + ZH purity sweep.
- [ ] **Step 2:** Playbook B steps 3–8. Link scan must reach **74**.
- [ ] **Step 3:** Playbook B step 8b — flip the **4** Task-4 sites. Audio untouched. **Also author any remaining sibling See Also links among the four platform docs in bare form** (§0.4 — recommended that T4 is where these land) and re-stage any file whose See Also you touch (expected and correct).
- [ ] **Step 4:** Playbook B step 9 — atomicity (`D docs/API-Reference.md` + 2 new files + exactly the 4 Task-4 flips spanning `docs/en/README.md` + `docs/zh/README.md` + any authored sibling See Also re-stages; nothing else; **5 paths** minimum = 1 D + 2 A + 2 M, more if sibling links authored) → commit `docs(batch8): migrate API-Reference to en/zh trees`.

---

### Task 5: Batch-8 acceptance (global link total-check)

**Files:** none new — verification only, plus any fixes it surfaces (commit only if changes appear).

- [ ] **Step 1: Structure & deletion gates**

```bash
ls docs/*.md | wc -l              # 5 - 4 = 1   (only Audio-Operations.md remains)
ls docs/examples/*.md | wc -l     # 1           (Audio-Examples.md remains)
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
test ! -f docs/API-DESIGN-PHILOSOPHY.md && test ! -f docs/API-Reference.md && \
test ! -f docs/HPC-Performance.md && test ! -f docs/YSD-Model-Serialization.md && echo LEGACY_GONE
test -f docs/Audio-Operations.md && test -f docs/examples/Audio-Examples.md && echo AUDIO_UNTOUCHED
```

Expected: `1`, `1`, empty diff, `LEGACY_GONE`, `AUDIO_UNTOUCHED`. (Measured per item 25 — report actuals.)

- [ ] **Step 2: Template + markers + purity + stale**

```bash
find docs/en docs/zh -name '*.md' ! -name 'README.md' ! -name 'op_schema.md' | sort | xargs python scripts/check_doc_template.py
# expected: checked 68 markdown file(s): 0 problem(s), exit 0
grep -rn "TODO-i18n" docs/en docs/zh                            # empty
python scripts/han_purity_scan.py docs/en                       # switcher=35, HAN-OUTSIDE-STRINGS=0
python scripts/zh_fence_comment_scan.py docs/zh                # REPORT the measured summary line;
#   english-prose baseline = 13 = 8 FPs in docs/zh/examples/Autodiff-Examples.md
#   + 5 FPs in docs/zh/Time-Series-Analysis.md:559,569,743,744,745 (item 39 amended);
#   every NEW hit gets individually adjudicated (genuine → fix content; FP → document) — no blanket exit-0 claim
grep -rn 'HpcGraphExecutor\|tryHpcExecute\|HpcAutodiff\|Java 21\|JDK 21\|column-major\|列主序\|MCLP/README.md\|MCQP/README.md\|DML/README.md' docs/en docs/zh   # empty (JDK 21 included)
grep -rn 'RerePlot\|ClassificationResult\|IDimReduction\|RereMLP\|RereCrossAttention\|yishape\.math\.hpc' docs/en docs/zh   # empty
grep -rn 'new Rere' docs/en docs/zh                             # adjudicate: expect only API-DESIGN's 2 intentional ❌ anti-pattern lines (EN+ZH = 4 hits); anything else = fix
```

- [ ] **Step 3: Parity all pairs**

```bash
for p in Vector-Operations Matrix-Operations Math-Utilities Complex-Operations Sparse-Operations DataFrame-Operations Statistics-Operations Machine-Learning DML-Operations Optimization-Algorithms MCLP-Operations MCQP-Operations Autodiff-Reference op_schema Signal-Processing Time-Series-Analysis Visualization-Plotting plot-gallery API-DESIGN-PHILOSOPHY API-Reference HPC-Performance YSD-Model-Serialization; do python scripts/split_bilingual_docs.py --parity docs/en/$p.md docs/zh/$p.md || echo "FAIL $p"; done
for p in Vector-Examples Matrix-Examples Math-Utilities-Examples DataFrame-Examples Statistics-Examples Machine-Learning-Examples DML-Examples Optimization-Examples MCLP-Examples Autodiff-Examples Signal-Processing-Examples Time-Series-Examples Visualization-Plotting-Examples; do python scripts/split_bilingual_docs.py --parity docs/en/examples/$p.md docs/zh/examples/$p.md || echo "FAIL $p"; done
python scripts/split_bilingual_docs.py --parity docs/en docs/zh | tail -1   # 36 pair(s): 36 ok, 0 mismatch
```

Expected: 35× `PARITY_OK` in the loops, no FAIL lines (22 topic + 13 examples) + dir-mode `36/36`. Adjust the topic list if batch-7 named differ — re-derive from `ls docs/en/*.md`.

- [ ] **Step 4: Links + legacy-form checks (global total-check)**

```bash
python scripts/check_doc_links.py --fix
python scripts/check_doc_links.py    # expect scanned 74 file(s): 0 fixed, 0 unresolved (2 roots + 36 en + 36 zh)
# legacy-form check — SCOPED (register item 17b)
grep -rn '\.\./API-DESIGN-PHILOSOPHY\.md\|\.\./API-Reference\.md\|\.\./HPC-Performance\.md\|\.\./YSD-Model-Serialization\.md' README.md README.zh-CN.md docs/en docs/zh   # empty
grep -rn 'docs/API-DESIGN-PHILOSOPHY\.md\|docs/API-Reference\.md\|docs/HPC-Performance\.md\|docs/YSD-Model-Serialization\.md' README.md README.zh-CN.md book/ docs/en docs/zh   # empty — all flipped
grep -rn 'API-DESIGN-PHILOSOPHY\.md\|API-Reference\.md\|HPC-Performance\.md\|YSD-Model-Serialization\.md' book/   # empty (item 9)
# audio links must STILL be present and point at legacy (deferral intact):
grep -n 'Audio-Operations\.md' docs/en/README.md docs/zh/README.md   # :47/:73 and :43/:69 remain
# anchor spot-check (hand-verified, not scripted): open 3 of API-DESIGN's 14 TOC anchors in each tree
```

Note: links to NOT-yet-migrated Audio remaining — correct.

- [ ] **Step 5: Compile harness**

```bash
mvn test -Dtest='DocSnippetExtractorTest,DocSnippetCompilerTest,DocExampleCompileTest' -q   # Tests run: 31 (fallback order applies)
```

Each migrated doc's Quick Start class should now be visible to the harness (4 new complete classes across EN+ZH = 8 extracted, renamed `DocSnip<hash>`).

- [ ] **Step 6: Tool self-tests still green**

```bash
python scripts/split_bilingual_docs.py --self-test    # 61/61
python scripts/check_doc_links.py --self-test         # failures: 0
python scripts/check_doc_template.py --self-test      # 7/7
python scripts/han_purity_scan.py --self-test         # failures: 0
python scripts/zh_fence_comment_scan.py --self-test   # failures: 0
```

- [ ] **Step 7: Global close-out checks (design §6 全局收尾验收)**

```bash
ls docs/                                             # only en/ zh/ images/ (plus the two Audio legacy files — user decision pending)
diff <(cd docs/en && find . -name '*.md' | sort) <(cd docs/zh && find . -name '*.md' | sort)   # empty
# root README interlanguage switchers still correct (batch-0 form)
grep -n '简体中文\|English' README.md README.zh-CN.md | head
```

Expected: the two Audio legacy files remain (not `en/ zh/ images/` alone — that global check passes only after the user decides item 44); trees mirror; switchers intact. **State this deviation from design §6 explicitly in the acceptance report** — it is caused by the Audio deferral, not by batch-8 sloppiness.

- [ ] **Step 8: Item 62/63 sweep (batch-6 leftovers) + any acceptance fixes**

Items 62 and 63 elect the batch-8 sweep path (§0.6). Apply, in one commit:

1. **Item 62 — severity mapping:** in the three batch-6 ZH files that flattened the two-tier taxonomy, restore `Caution → 警告`. Measured breakdown (register item 62): `docs/zh/examples/Time-Series-Examples.md` 8 Caution labels wrongly flattened (its 3 Note labels are already correct as 注意), `docs/zh/Time-Series-Analysis.md` 3×, `docs/zh/Signal-Processing-Examples.md` 7× — register total = **18 tokens requiring change (3 + 7 + 8)**. Map each token by its EN counterpart's severity, do not guess; if an EN counterpart turns out to be `Note`, that token is already correct — report it as a register-count correction in the close-out, never silently under-deliver against the 18. Verify no batch-8 ZH file flattened anything (the T1–T4 checklists forbid it).
2. **Item 63 — EN println labels:** translate the 120 Chinese presentation labels in `docs/en/examples/Time-Series-Examples.md` to English (data-bearing literals unchanged). Verify every batch-8 EN file already has English presentation labels (T1–T4 checklists).

```bash
# verify the sweep worked (record measured numbers in the report)
grep -c '警告' docs/zh/Time-Series-Analysis.md docs/zh/Signal-Processing-Examples.md docs/zh/examples/Time-Series-Examples.md
grep -n 'System.out.println' docs/en/examples/Time-Series-Examples.md | grep -P '[\x{4e00}-\x{9fff}]'   # expect empty
git add -- README.md README.zh-CN.md docs/en docs/zh
git diff --cached --name-only   # staged must be only sweep/acceptance fixes — anything unexpected = STOP and report
git commit -m "docs(batch8): apply Caution/Note severity mapping and EN println labels (items 62/63)

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

If steps 1–7 produced no other changes and the 62/63 sweep is the only content, that commit IS the acceptance-fix commit (one commit total). If nothing at all changed, commit nothing and say so.

---

## After batch 8

1. Two-stage reviews were per-task; capstone review for the WHOLE batch (fresh agent, seam checks: atomicity per commit, no WIP contamination, fix-survival, register dispositions, plan-deviation evaluation — **especially the §0.5 probe-driven API rewrites (probes A–K), the §0.2 Q1/Q2 adjudications (migrate-as-is HPC; full API-Reference rewrite), the `new Rere` anti-pattern adjudication, the item 62/63 sweep commit, and the 425-marker quality pass on API-DESIGN**, batch consistency, nothing dangling).
2. Update register (`memory/batch0-bilingual-docs-deferred-register.md`): mark batch-8 closed; **fold in the §0.5 probe findings as new items** (RerePlot/ClassificationResult/IDimReduction/RereMLP dead types; IClustering.getResult dead call; HpcLapackDecomps.trySvd signature + null contract; HPC property-name drift; ML.clf.xGboost casing; benchmarks/ missing; JDK 21+ variant; logistic getResult null re-measure); dispose applied items (2/3/4/5/8/9/14/17/18/19/22/24/25/26/29/39/61/62/63 as exercised — 62/63 via the Task 5 sweep commit); carry items 27/30–37/38/40–43/45–60 untouched; **keep item 44 (Audio) open pending user decision**.
3. **What remains after batch 8: only the Audio pair + the user decision (register item 44).** Design §4 row 6's Audio half is the last unmigrated content. Once the user decides (delete the stale docs / restore the src / rewrite), the design §6 global check "`docs/` 下仅剩 en/ zh/ images/" completes. No further batches are planned. (The Q1 branch "if the controller held T2" is closed — Q1 decided 2026-10-07: migrate-as-is.)

---

## Appendix — measurement provenance (register item 25)

All numbers in §0.1 and the tool inventory were produced on 2026-10-07 at tip `0026e5e` by:

- `wc -l` on the four sources (1457 / 1751 / 448 / 472)
- a Python measurement script (`C:/Users/lteb2/AppData/Local/Temp/batch8/measure.py`) counting fences/heads/links/images/markers/imports
- `python scripts/split_bilingual_docs.py docs/<Name>.md --en-out <scratch>/<Name>.en.md --zh-out <scratch>/<Name>.zh.md` into scratch (never into `docs/en|zh`) for marker/line counts and split-time parity
- probe compiles/runs in `C:/Users/lteb2/AppData/Local/Temp/batch8/probe/` against `target/classes` + `slf4j-api-1.7.36.jar`
- `grep`/`find` for class existence, property names, flip-site line numbers, `book/` and `promotion/` hits
- tool self-tests and the surface link scan (`scanned 60 file(s): 0 fixed, 0 unresolved`)

Subagents must re-measure and report actuals. Never assume; never subtract to derive a count.
