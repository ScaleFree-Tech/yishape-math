# Src Bug Fix Session Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Verify every registered src defect against the current tree ("真有 65 个 BUGS 的话"), fix all confirmed ones, and maintain a tracking checklist recording each problem and its fix status.

**Architecture:** Read-only verification wave (7 parallel verifiers, one family each, every claim execution-measured) → fix waves (parallel edit on disjoint files, controller-only git with a WIP-hunk split protocol) → curated regression. Single source of truth for status: `private_docs/src-bug-tracker.md` (gitignored, same home as other audit reports; memory index points to it).

**Tech Stack:** Java 25, JUnit 5 via programmatic launcher (`/tmp/ytr`), `javac` incremental compile into `target/classes`, register `C:\Users\lteb2\.claude\projects\E--work-yishape-math\memory\batch0-bilingual-docs-deferred-register.md` (items 10–76).

---

## Ground truth (measured 2026-10-07)

- **Register src candidates:** items **10, 11, 12, 15, 16, 18, 19, 20, 21, 22, 23, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 40, 41, 42, 43, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55, 56, 58, 60, 61, 65, 66, 67** (~42 items; several bundle multiple defects — item 15 = 3, item 60 = 2, signal family is dense — "65 bugs" is the item+sub-defect total the tracker must reconcile exactly). Item **23** is known WIP-only (verify, then mark `wip-only`). Items **13, 44, 57, 62, 63, 68, 70–76** are done/docs/process — not in scope.
- **WIP overlap:** `git status --porcelain src/main/java | wc -l` → **197 / 703** modified; `src/test` → **116** modified; `src/main/resources` → 2. The P0 trio (`SvgPlotFigureSupport.java`, `RereXGboost.java`, `YsdArchive.java`) are ALL ` M` — every fix must pass through the WIP-PROTOCOL below to avoid sweeping user WIP (HPC-removal work, pom 0.6.0) into fix commits. `pom.xml` is never touched; never fabricate 0.6.0 artifacts.
- **mvn is broken** (user WIP pom: 0.6.0 vs m2 0.5.0, register item 73) — all validation uses the launcher recipe below.
- **Precedent:** §7f three-phase discipline (root-cause first, never weaken tests, fix production only, curated final regression). Doc-side cautions already landed in earlier batches are context, not substitutes, for src fixes.

## Tracker (Task 0 deliverable, kept current every task)

File: `private_docs/src-bug-tracker.md` (gitignored — private_docs confirmed via `git check-ignore`). Schema, one row per defect (sub-defects get their own row):

```markdown
| ID | Register item | Defect | Location (file:line) | Status | Evidence / fix commit | Verification | WIP |
```

Status vocabulary (only these values):
- `unverified` → `confirmed` / `not-repro` (with evidence) / `fixed-in-wip` (already fixed by user WIP — record diff pointer) / `wip-only` (does not exist at HEAD, caused by WIP — deferred to WIP owner) / `docs-only` / `wontfix+documented` (semantic decision recorded)
- `confirmed` → `fixing` → `fixed` (commit sha) / `fixed-uncommitted` (rides with WIP per PROTOCOL rung 4 — say so explicitly) / `deferred` (reason)

Rules: every row carries measured evidence (command + observed output, never "looks broken"); the tracker is updated at verification time AND at every status transition; final report reconciles counts (total = sum of terminal statuses, zero `unverified` left).

## WIP-PROTOCOL (landing a fix on a file)

**Rung 0 — clean file** (`git status --porcelain -- F` empty): normal `git add -- F` → verify `git diff --cached --no-renames --name-status` → commit.

**Rung 1 — ` M` file:** before editing, snapshot: `mkdir -p /tmp/wipbase && cp F /tmp/wipbase/<flatname>` AND save `git diff -- F > /tmp/wipbase/<flatname>.wip.patch`.
After the fix:
```bash
# my-fix-only patch (WIP as context), headers rewritten to repo paths
git diff --no-index -- /tmp/wipbase/<flatname> F > /tmp/fix.patch || true
python rewrite headers: '--- /tmp/wipbase/<flatname>' → '--- a/F', '+++ ...' → '+++ b/F'
git apply --cached --recount /tmp/fix.patch     # applies to INDEX (=HEAD content)
git diff --cached --name-status                 # MUST show exactly F (+its new test file if any)
git commit -m "fix(...): ..."                   # commit = HEAD + my hunks only
git diff -- F > /tmp/after.patch                 # MUST be byte-equal to <flatname>.wip.patch
```
If `git apply --cached` fails: regenerate with `diff -U1` context (`git diff --no-index -U1`), retry once. Verify invariant after every landing: residual `git diff -- F` == original WIP patch.

**Rung 2 — ` M` and fix hunks overlap WIP hunks** (apply fails at -U1 too, or residual != original): do NOT force it. Leave the fix in the working tree, status `fixed-uncommitted` in tracker, flag in the batch report. Never stash-drop, never checkout, never reset (§7z).

**Rung 3 — before ANY git mutation:** assert `git diff --cached --name-only` is empty (nothing staged globally). index.lock protocol: 5s retry → `tasklist //FI "IMAGENAME eq git.exe"` empty → remove stale `.git/index.lock`.

**Rung 4 — new files** (tests, scratch): new test files under `src/test/...` are added with precise `git add -- <path>`; scratch/verification files live OUTSIDE the repo (`/tmp/...`) and are never committed; never `rm` untracked files (§7z).

Commit message: `fix(<pkg>): <what> (register #<item>)` + `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Test recipe (validated 2026-10-07)

```bash
CP=$(cat /tmp/ytr/full_cp.txt)     # target/classes;target/test-classes;junit-5.11.4 set;commons-csv;snakeyaml;slf4j;/tmp/ytr
java -cp "$CP" RunTests <fully.qualified.TestClass>          # exit 1 + failures dump on any failure
# recompile a changed src file in place:
javac -encoding UTF-8 -cp "E:/work/yishape-math/target/classes" -d target/classes src/main/java/<path>.java
# add -sourcepath src/main/java when the single-file compile needs WIP-changed deps
# compile a new/changed test:
javac -encoding UTF-8 -cp "E:/work/yishape-math/target/classes;E:/work/yishape-math/target/test-classes;$(cat /tmp/ytr/junit_cp.txt)" -d target/test-classes src/test/java/<path>.java
```
Measured: `DocExampleCompileTest` 1/1 (≈2m42s), `DataFrameTest` 42/42. JAVA_TOOL_OPTIONS already supplies `--add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Dfile.encoding=UTF-8`.

Verification-agent repro recipe (READ-ONLY wrt repo): repro source goes to `/tmp/repro/<name>/`, compiled with `javac -d /tmp/repro/out -cp target/classes` (fallback: add `-sourcepath src/main/java`), run with `java -cp "/tmp/repro/out;$CP" <Main>`. Never edit `src/**` during verification.

## Rules every fix must obey

- **§7f:** Phase 1 root cause (repro + data/control flow) → Phase 2 production code only (never touch/weaken test assertions to go green) → Phase 3 regression. Existing failing tests are alarms, not obstacles.
- **§1 (P0):** no silent failure — fallback/degradation paths get `log.warn` via `YishapeLogger` (`log` variable, guarded `isDebugEnabled` for hot paths). Items 65/66/67 are §1 violations at their core.
- **§7a:** numeric elementwise/matrix loops in `src/main` go through the acceleration facilities (`DoubleFlatGemm`, `DoubleVectorComputer`, `GpuActivation.try*`) — new fix code must not introduce hand-rolled hot loops; structural loops (filter kernel assembly etc.) are exempt with a comment.
- **§7b:** any file under `com.yishape.lab.math.autodiff` (items 41, 43) → full-file gradient-flow review after the edit; run the relevant contract suite (`find src/test -name 'DefensiveRegressionTest.java' -o -name '*ContractTest.java'`).
- **i18n:** user-visible exception/message text via `Messages.get()` with keys added to BOTH `src/main/resources/i18n/Messages.properties` and `Messages_zh.properties` (those files are WIP-` M`? → WIP-PROTOCOL applies). Internal log messages: plain English.
- **Exceptions:** decomposition/solver failures use the `DecompositionFailedException` family; argument misuse → `IllegalArgumentException` with measured-accurate text.
- **Semantic-decision items (16 rate-vs-scale, 18 regularize-or-document, 19/20/21 accessor-contract, 32/33 document-or-implement, 43 FusedOps direction):** verify first, then choose the behavior that matches documented/least-surprise semantics; record the decision + rationale in the tracker row. Only genuinely open API-shape questions that resist a reasoned default get `deferred` + appear in the final report for the user.
- **Scope guard:** each fixer touches only its assigned files; `git status` checked per file before edit (unexpected ` M` on a file outside the plan → report, don't improvise).

## Tasks

### Task 0: Create tracker skeleton (controller, now)

- [ ] Write `private_docs/src-bug-tracker.md` with all ~42 register items as rows, status `unverified`, columns per schema; add pointer line in memory `batch0-bilingual-docs-deferred-register.md` header area (one line: tracker location + purpose).
- [ ] Commit nothing (private_docs is gitignored); record creation in session report.

### Task B: Baseline regression (controller, background, BEFORE first fix lands)

- [ ] Discover tests: `find target/test-classes -name '*Test.class' ! -name '*$*'` → FQCNs; exclude names matching `Benchmark|Perf|Stress` and known long-running classes.
- [ ] Run in batches via `RunTests` (multiple FQCNs per JVM invocation are supported — pass them all); save per-batch output to `/tmp/regress/baseline/`.
- [ ] Record baseline failing-class list in tracker appendix. Failures in this list are **pre-existing** (WIP/prebuilt skew) — a fix must not be blamed for them, and their presence never blocks a fix landing; failures NOT in the baseline list after the session = session-caused, must be resolved.

### Verification wave (V1–V7) — parallel, read-only, execution-measured

Each verifier: read register items listed (file above) → confirm location at current tree → repro per recipe → write tracker-ready rows (status + evidence + root-cause hypothesis ≤2 sentences + fix sketch + WIP flag from `git status --porcelain -- <files>`) → report. **No repo edits, no git mutations.** Unreproducible = `not-repro` with the attempted command + output — never "probably fixed".

- [ ] **V1 — §1 P0 trio:** items **65** (tryVectorPdf silent raster fallback, `SvgPlotFigureSupport.java:101-124`, verify no `log.warn` on fallback), **66** (XGBoost `initialPredictions` round-trip NPE, `RereXGboost.java:1204-1284` + predict:342), **67** (YSD lenient silent load, `YsdArchive.java:149,156` — re-run missing-manifest lenient vs strict repro).
- [ ] **V2 — ML/misc:** **11** (sparseILU no-factor AIOOBE), **16** (Gamma rate/scale), **18** (linear fit ignores L1/L2 — λ=0 vs λ=100 bit-identical), **19** (logistic `getResult()` null after fit → `P_B_OK result=null` re-run), **20** (EnsembleClassifier placeholder accuracies), **21** (XGBoost `-1.0` train accuracy).
- [ ] **V3 — signal:** **45** (powerSpectralDensity CCE), **46** (snr ignores noise arg — identity repro), **49** (BandpassFilter ctor self-invalidating `:114`), **53** (FiltWrapper drops tuning args — check all 6 methods), **54** (Butterworth instability sweep), **55** (Bandpass ctor throws on valid params), **56** (BandStop not band-stop — 80/200 Hz attenuation repro).
- [ ] **V4 — TSA/wavelet:** **47** (IDWT explosion), **48** (stateSpace always throws, `StateSpaceModel.forecast:138`), **51** (getMse()==0.0), **52** (stationarity/seasonality false positives), **58** (arima all-zero predictions), **60** (wavelet param ignored + reconstructTrend degenerate — both sub-issues).
- [ ] **V5 — optimization:** **27** (InteriorPoint Mixed-IP wrong), **28** (step() bare CCE on double vector), **30** (dead `getAspirationLevels`), **31** (AHP CR lie), **32** (Lexicographic NaN ideal/nadir), **33** (hypervolume solver-limited), **34** (Topsis degenerate backend-dependence + collapsed intermediate weights), **35** (InteriorPointQp constrained bi-objective no-converge), **36** (McqpResult Javadoc copied-API — check which of the 4 methods Javadoc actually claims), **37** (interactiveQp no-callback asymmetry → IllegalStateException).
- [ ] **V6 — DataFrame:** **15a** (shuffle seed ignored, `DataFrame.java:927-940` + trainTestSplit), **15b** (fillNaWithMean NaN no-op), **15c** (platform charset readCsv/toCsv).
- [ ] **V7 — Javadoc/API/misc:** **10** (SVD threshold Javadoc), **12** (IDiffSparseMatrix sparse-grad overclaim), **22** (ML.java:47), **40** (IDiffMatrix IDoubleMatrix.sum), **41** (checkGradientDetailed no zeroing — behavioral repro: two consecutive checks → false fail), **42** (RereFloatMatrix no toString), **43** (AD.fuse @Deprecated FusedOps — decide fix-vs-document after verify), **61** (ChartExport toJson Javadoc), **23** (confirm CCE exists only in WIP, not HEAD → `wip-only`).

- [ ] Controller consolidates all V reports into tracker rows; counts reconciled; fix-wave grouping derived from confirmed set.

### Fix waves (F1–F5) — parallel edit on disjoint files; controller lands serially via WIP-PROTOCOL

Per fix: Phase 1 (repro from V row; deepen root cause until the ONE root cause is named) → Phase 2 (production fix per Rules; add/extend a targeted JUnit 5 test proving the fix — test written after root cause, run before/after to show it catches the defect) → report (files, root cause, fix, test class + counts, WIP rung used). Controller: compile in place → run targeted tests → two-stage review (spec: root cause correct & production-only; quality: §1/§7a/§7b/i18n compliance) → land → tracker status update.

- [ ] **F1 — §1 P0 trio** (65, 66, 67): log.warn on PDF fallback; persist `initialPredictions` through toParams/fromParams (or documented re-init if semantics demand — record choice); lenient YSD load warns loudly (or rejects — record choice), strict path unchanged.
- [ ] **F2 — DataFrame + ML misc** (15a/b/c, 19, 20, 21, 18, 16, 11): seed actually used in shuffle/trainTestSplit; fillNaWithMean excludes NaN properly (NaN-aware mean); charset → explicit UTF-8 (register item 15 consequences: FAQ/docs claims may need sync — flag if so); accessor contracts (19/20/21) per Rules; 18 wire L1/L2 into objective+gradient (§7a — use vector computers, no hand loops); 16 rate/scale decision; 11 auto-factor or fail-fast with clear exception.
- [ ] **F3 — signal** (45, 46, 49, 53, 54, 55, 56): type-correct PSD return; snr uses the noise arg; filter coefficient/ctor bugs — root-cause the Butterworth/bandpass math (54/55/49/56 likely share one root cause — fix once, register-row each); FiltWrapper passes tuning args through.
- [ ] **F4 — TSA/wavelet** (47, 48, 51, 52, 58, 60): state-flag fix in StateSpaceModel; wavelet param actually parsed + reconstructTrend not identity; arima zero-prediction root cause; getMse computed or honestly absent; heuristic false positives (52) — tune with measured thresholds or document+warn; IDWT normalization root cause.
- [ ] **F5 — optimization + API** (27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 10, 12, 22, 40, 41, 42, 43, 61): Mixed-IP solve correctness; step() accept double or fail-fast (§1); dead API wired or removed-with-deprecation; CR reporting honesty; ideal/nadir either computed or null-documented; hypervolume solver scope documented in Javadoc; Topsis intermediate weights made distinct + backend note; QP convergence investigation (35 may end `deferred` if numerical redesign needed — then document precisely); McqpResult Javadoc corrected to real API; interactiveQp callback overload added (matches MclpWrapper asymmetry, with test); Javadoc stale fixes (10/12/22/40/61); checkGradientDetailed zeroes leaves first (§7b: gradient flow of the checker itself reviewed; contract suite run); RereFloatMatrix.toString; 43 decision per Rules.

### Task P: Phase 3 curated regression (after all fix waves)

**User triage ruling (2026-10-07, verbatim):**
> 以下方面功能是有变更，如果测试涉及此方面问题，可以删除测试：1、逐算子和GPU交互，现在该类功能已取消，为yishape-dl端整图和GPU交互；2、AD和DL功能全部为f32精度，以前是f64，如果涉及这方面问题，全部转f32

Disposition order for any failing class (baseline or NEW):
1. **Feature removed** — test exercises per-operator ↔ GPU interaction (cancelled; whole-graph GPU now lives in yishape-dl) → **DELETE the test** (delete whole class only if every test is about that feature; otherwise delete just the affected `@Test` methods) + note in tracker.
2. **Precision era changed** — AD/DL is f32 (was f64): precision/tolerance assertion failures (f64-grade epsilons, exact-reproducibility, f64-vs-f32 value equality) → **convert to f32 expectations** (f32-grade tolerance ≈1e-5/1e-6 relative; expected values regenerated under f32). Never "fix" production code to restore f64.
3. Everything else → standard §7f triage (session-caused → fix; pre-existing WIP/skew → report as baseline).

- [ ] Run full test-class set (same discovery as Task B) in batches; save `/tmp/regress/final/`.
- [ ] Diff vs baseline: every NEW failing class → triage per the three dispositions above → resolve and re-run until no unresolved failures; report baseline failures as pre-existing (or deleted/converted per ruling) with counts.
- [ ] Autodiff-touching fixes (41/43) additionally run: `RunTests com.yishape.lab.math.autodiff.DefensiveRegressionTest` + found contract tests, green required.

### Task Z: Close-out

- [ ] Tracker: zero `unverified`; every confirmed row `fixed`/`fixed-uncommitted`/`wontfix+documented`/`deferred` with evidence; counts reconciled in header summary.
- [ ] Memory: register items updated in place (fix status + commit shas); `MEMORY.md` index line refreshed; session lessons appended to the register (only genuinely new ones).
- [ ] Final report to user: totals (verified / fixed / documented / deferred / not-repro / wip-only), the `fixed-uncommitted` list (rides with user WIP), and any `deferred` API-shape questions needing their ruling.

## Self-review notes

- Coverage: user directive "真有 65 个 BUGS 的话，全面修 + 跟踪清单" → Task 0 (checklist), V-wave (真有?), F-waves (全面修), Task Z (记录+状态). Item 23 handled explicitly; done/docs-only items excluded with reason.
- Placeholders: fix sketches are directional by §7f design (root cause names the fix); every command, path, and status value is concrete. No TBDs.
- Consistency: launcher paths match `/tmp/ytr/full_cp.txt` + `/tmp/ytr/junit_cp.txt` (both written today); WIP rung numbering referenced identically in Plan 1 Task 11.
