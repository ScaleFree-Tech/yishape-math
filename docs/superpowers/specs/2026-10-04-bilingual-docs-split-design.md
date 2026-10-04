# 中英文文档分离与质量提升设计

**日期**：2026-10-04
**状态**：已批准（设计评审通过，待实施）

## 背景与目标

当前 `README.md` 及 `docs/` 下约 40 个 markdown 文件（共约 33,000 行）采用"段落级双语重复"写法：中文段落紧跟英文译文，标题为 `中文 / English` 形式，代码注释同样双语混写。除 `docs/op_schema.md` 外全部 38 个文件均为混杂文档。

目标（用户确认的决策）：

1. **目录结构采用语言子目录方案**：根 `README.md` 为英文主文档 + `README.zh-CN.md` 中文版；`docs/` 下分 `en/` 与 `zh/` 镜像目录。
2. **质量范围**：修复坏链与过时内容、统一文档结构模板、示例代码可编译性验证（README 不做内容精简，仅做语言拆分）。
3. **分批推进**：每批独立可验收，中途停止不留半成品。
4. **代码注释随文档语言**：`docs/en/` 示例用英文注释，`docs/zh/` 用中文注释。
5. **执行方式为方案一**：脚本辅助切分 + 质量修订（不逐文件从零重写，不用机器翻译）。

## 第 1 节：目录结构与语言切换

```
yishape-math/
├── README.md                  # 英文主文档（顶部语言切换条）
├── README.zh-CN.md            # 中文版，顶部：[English](README.md) | 简体中文
└── docs/
    ├── images/                # 图片两语言共用，保持现位置不动
    ├── en/                    # 英文文档树（权威主版本）
    │   ├── README.md          # 英文文档索引
    │   ├── Vector-Operations.md
    │   ├── ...（24 篇主题文档）
    │   └── examples/          # 14 篇示例文档
    └── zh/                    # 中文镜像，目录结构与 en/ 一一对应
        ├── README.md
        ├── Vector-Operations.md
        ├── ...
        └── examples/
```

关键约定：

1. **文件名两语言完全一致**（`en/Vector-Operations.md` ↔ `zh/Vector-Operations.md`），便于脚本对照与链接映射。
2. **每篇文档顶部语言切换条**：
   - 英文版：`**English** | [简体中文](../zh/Vector-Operations.md)`（examples 下用 `../../zh/examples/...`）
   - 中文版：`[English](../en/Vector-Operations.md) | **简体中文**`
3. **根 README 切换条**置顶（badges 下方）：英文版 `**English** | [简体中文](README.zh-CN.md)`，反之亦然。
4. **图片引用**：两棵树都用相对路径 `../images/xxx.png`；根 README 保持 `docs/images/mindmap.png` 不变。
5. **旧文件处置**：某文档的双语版本在同一批次落地后，**同一提交内删除**旧 `docs/*.md`，不留空壳（避免双份内容漂移）；批次未完成的文档保持原位不动。
6. `file_structure.md` 是仓库内部维护文档，不在本次范围。

## 第 2 节：统一文档模板

每篇 `docs/en|zh/*.md` 强制以下结构（脚本拆分后由质量修订阶段套用）：

```markdown
# <标题：仅单一语言>

**English** | [简体中文](...)          ← 语言切换条

一句话定位：本文档覆盖哪个门面/入口（如 `Linalg`、`Stats`）。

## 目录 / Table of Contents
（自动锚点列表）

## 快速上手 / Quick Start
最小可运行示例（完整类，含 import 与 main）

## 核心内容（正文，按主题分节，无固定名）

## 示例 / Examples
指向 examples/ 对应文档，或内嵌节选

## 相关文档 / See Also
- 上下游文档链接（如 Vector → Matrix → Statistics）
```

内容规则：

- 标题、正文、表格单元格只用单一语言（`中文 / English` 式标题拆成两份）。
- 代码注释随文档语言（已确认）。
- 代码块、API 标识符、数学符号保持原样不翻译。
- `See Also` 与语言切换条是模板必填项，拆分脚本无法生成的部分由质量修订补齐。

## 第 3 节：拆分脚本设计

一次性 Python 脚本（`scripts/split_bilingual_docs.py`，本仓库提交，后续新文档也可复用）。

处理流程：把 markdown 解析为块序列（标题 / 段落 / 代码块 / 表格 / 列表），逐块路由：

| 块类型 | 判定 | 路由 |
|--------|------|------|
| `## 中文标题 / English Title` | 含 `/` 分隔的双语标题 | 各自进入对应语言树 |
| 相邻段落对：中文段 + 英文段 | 前块含汉字，后块纯拉丁，且长度相近、链接/代码标记数一致 | 判为翻译对，分别路由 |
| 单独的含汉字段落 | 无配对英文 | 进 `zh/`，并记入**待翻译清单** |
| 单独的纯拉丁段落 | 无配对中文 | 进 `en/`，并记入**待翻译清单**（反向） |
| 代码块 | 不判语言 | 两棵树各放一份；`// 中文 / English` 形式的行内注释由脚本按行拆分；单语言注释在目标树以 `TODO-i18n` 标记，翻译在质量修订阶段做 |
| 表格行 `中文 / English` 单元格 | 单元格内双语 | 按单元格拆分；无法拆的整表复制 + 标记人工处理 |
| 纯中文表格（如 HPC-Performance 的后端表） | 整表含汉 | 进 `zh/`，`en/` 由质量修订翻译 |

输出：`docs/en/`、`docs/zh/` 初稿 + 三份报告（`/tmp/doc-split-report/`）：

1. **待翻译清单** — 单语言块及其目标位置，供质量修订逐条处理。
2. **无法拆分块清单** — 需人工判断的表格/混合块。
3. **对照校验** — 两树的代码块数量、链接数量应相等，不等则报警。

质量修订阶段（每个文件）：套模板 → 消化待翻译清单 → 修坏链/过时内容 → 代码注释翻译 → 跑链接检查与示例编译。

确定性：脚本对同一输入输出稳定，拆分动作可重跑（先删输出再生成），不会产生半复制状态。

## 第 4 节：分批计划

每批 = 拆分 + 质量修订 + 双语落地 + 删除旧文件，独立可验收，中途停止不留半成品（未进批次的旧文档原位不动，仍是中英混杂但完整可用）：

| 批次 | 内容 | 说明 |
|------|------|------|
| **0. 脚手架** | 拆分脚本、模板定稿、`README.md`/`README.zh-CN.md` 拆分、`docs/en/README.md` + `docs/zh/README.md` 索引、图片路径约定 | 顺带修复索引坏链（`MCLP/` → `MCLP-Operations.md` 等）、Java 21→25；此后所有批次直接引用新索引 |
| **1. 基础类型** | Vector、Matrix、Math-Utilities、Complex、Sparse（+ 3 篇 examples；Complex/Sparse 无独立示例文档） | 使用频率最高 |
| **2. 数据统计** | DataFrame、Statistics（+ 2 篇 examples） | |
| **3. 机器学习** | Machine-Learning、DML-Operations（+ 2 篇 examples） | 含 DDML 论文表述核对 |
| **4. 最优化** | Optimization-Algorithms、MCLP、MCQP（+ 2 篇 examples；MCQP 无独立示例文档） | |
| **5. 自动微分** | Autodiff-Reference、op_schema（+ 1 篇 example） | 重点：删除 `HpcGraphExecutor` 等 HPC DL 裁撤残留 |
| **6. 信号时序** | Signal-Processing、Time-Series、Audio（+ 3 篇 examples） | |
| **7. 可视化** | Visualization-Plotting、plot-gallery（+ 1 篇 example） | 体积最大（2116+2477 行），单独成批 |
| **8. 平台文档** | API-Reference、API-DESIGN-PHILOSOPHY、HPC-Performance、YSD-Model-Serialization | 收尾 + 全局链接总检查 |

批次内顺序：先跑脚本出初稿 → 修订英文版（权威版）→ 由英文版校对中文版（而非只依赖拆出的初稿）→ 验收。

## 第 5 节：示例代码可编译性验证

机制：新增测试类 `DocExampleCompileTest`（`src/test/java/...`，JUnit 5），无需外部脚本，`mvn test` 即可跑：

1. **扫描**：遍历 `docs/en/**/*.md` 与 `docs/zh/**/*.md`，提取所有 ` ```java ` 代码块。
2. **分类**：
   - **完整示例**（含 `public class` + `main`）→ 写入 `target/doc-examples/`，用 `javax.tools.JavaCompiler` 带项目完整 classpath 编译，**编译失败即测试失败**，报错指明文件与块序号。
   - **片段**（无 class，如 API 调用节选）→ 不编译，仅统计数量输出到测试报告；片段的 API 漂移在质量修订阶段人工核对。
3. **类名唯一化**：每个完整示例的类名替换为 `DocSnip<hash>`（由来源文件与块序号派生），`en/` 与 `zh/` 两份示例各自编译，天然避免类名冲突，无需去重。
4. **测试开关**：`-Dyishape.docs.compile=false` 跳过（CI 环境 docs 不存在时优雅跳过，非静默——打印 skip 原因）。

质量修订时的用法：每批文档修订完成后跑 `mvn test -Dtest=DocExampleCompileTest`，把编译错误当作 API 漂移线索逐个修复（文档改示例，不是改库代码）。编译错误是"报警器"，按 CLAUDE.md §7f 三阶段流程定位是文档陈旧还是真实 API 变更。

## 第 6 节：验收标准与质量清单

链接检查：配套脚本 `scripts/check_doc_links.py`（提交入库，可入 CI）：

- 提取所有相对链接，验证目标文件存在（自动适配 `en/`↔`zh/` 语言前缀）。
- 检测指向已删除旧路径（`docs/Vector-Operations.md` 等）的残留链接。

每批验收清单（全部通过才算批次完成）：

- [ ] **语言纯度**：`docs/en/` 下 CJK 字符数 = 0（代码中中文字符串字面量除外）；`docs/zh/` 下无成段未翻译英文。
- [ ] **结构完整**：语言切换条、目录、Quick Start、See Also 齐备（模板检查可脚本化）。
- [ ] **链接有效**：`check_doc_links.py` 全绿。
- [ ] **示例可编译**：`DocExampleCompileTest` 全绿。
- [ ] **过时内容清零**（专项 grep 清单）：
  - `HpcGraphExecutor` / `AD.tryHpcExecute` / `HpcAutodiff`（HPC DL 裁撤残留，见 CLAUDE.md 注记）
  - `Java 21`（应为 Java 25）
  - `column-major` / 列主序描述（GPU 全链路已行主序，类 Javadoc 已废弃该说法）
  - 坏链模式：`MCLP/README.md`、`MCQP/README.md`、`DML/README.md`
- [ ] **旧文件已删**：该批对应的原 `docs/*.md` 在同一提交中删除。

全局收尾验收（第 8 批后）：

- [ ] `docs/` 下仅剩 `en/`、`zh/`、`images/`。
- [ ] 两树文件清单一一对应（脚本 diff 目录结构）。
- [ ] 根 README 双语版互链正确，`docs/README.md` 旧索引已随批次 0 移除。

## 范围外

- `file_structure.md`（仓库内部文档）
- README 内容精简（用户未选择该项；仅做语言拆分）
- `book/`、`model_zoo/` 内部内容
- 私有文档 `private_docs/`
