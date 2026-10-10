# YSD 模型序列化协议

[English](../en/YSD-Model-Serialization.md) | **简体中文**

YSD（YiShape Data）是 yishape-math 的统一模型持久化格式，通过 `ISerializableModel`、`YsdArchive` 与 `YsdFormat` 对外提供。

## 目录

- [概述](#概述)
  - [设计目标](#设计目标)
  - [YSD vs 其他序列化方式](#ysd-vs-其他序列化方式)
- [快速上手](#快速上手)
- [文件格式规范](#文件格式规范)
  - [ysd.json 结构](#ysdjson-结构)
  - [二进制权重格式](#二进制权重格式)
- [核心 API](#核心-api)
  - [`ISerializableModel` 接口](#iserializablemodel-接口)
  - [`YsdArchive` — 内存数据容器](#ysdarchive--内存数据容器)
  - [`YsdFormat` — 文件读写引擎](#ysdformat--文件读写引擎)
- [兼容性设计](#兼容性设计)
  - [核心机制：按名匹配](#核心机制按名匹配)
  - [版本兼容](#版本兼容)
- [与 yishape-dl 集成](#与-yishape-dl-集成)
- [迁移指南](#迁移指南)
  - [从 Java `Serializable` 迁移](#从-java-serializable-迁移)
  - [从旧 `@type` JSON 迁移](#从旧-type-json-迁移)
  - [从旧自定义 ZIP 迁移](#从旧自定义-zip-迁移)
- [注意事项](#注意事项)
  - [参数命名](#参数命名)
  - [JSON 值的类型保真](#json-值的类型保真)
  - [线程安全](#线程安全)
  - [大数据量](#大数据量)
  - [错误恢复](#错误恢复)
  - [安全](#安全)
- [相关文件](#相关文件)
- [版本历史](#版本历史)
- [相关文档](#相关文档)

---

## 概述

**YSD**（YiShape Data）是 yishape-math 的统一模型持久化格式。`.ysd` 文件是一个标准 **ZIP 压缩包**，内部包含 JSON 清单、二进制权重，以及可选的推理元数据。

### 设计目标

| 目标 | 实现方式 |
|------|---------|
| **代码变更兼容** | 参数按**名称**匹配加载，类结构变化不影响已有模型文件 |
| **零外部依赖** | 纯 JDK（`java.util.zip` + 内置 JSON 解析），无需任何第三方库 |
| **混合模型统一** | 同一个 `.ysd` 文件可同时容纳神经网络权重（`double[]` blob）和传统 ML 结构（树、概率表等 JSON） |
| **自描述** | 文件内包含模型类名、参数表、shape 信息，无需外部配置文件即可理解模型结构 |

### YSD vs 其他序列化方式

| 方式 | 类改名 | 加字段 | 删字段 | 文件格式 |
|------|--------|--------|--------|---------|
| **Java `Serializable`** | ❌ 崩溃 | ❌ `serialVersionUID` 不匹配 | ❌ 同上 | 二进制 opaque |
| **旧 `ISerializableModel` JSON + `@type`** | ❌ `Class.forName` 失败 | ⚠️ `fromParams` 需处理缺失 key | ⚠️ 同上 | 纯 JSON |
| **YSD（推荐）** | ✅ `moduleClass` 仅作信息记录 | ✅ 新参数保持默认值 | ✅ 旧参数被忽略 | ZIP(JSON + binary) |

---

## 快速上手

保存并重新加载一个 YSD 归档——一个具名参数、一条元数据。这是持久化 API 上最小的完整可运行程序：

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.YsdFormat;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public class YsdQuickStart {
    public static void main(String[] args) throws Exception {
        // 构建 archive：一个具名参数 + 一条元数据
        Map<String, Object> config = new LinkedHashMap<>();
        config.put("lr", 0.001);
        config.put("epoch", 100);

        YsdArchive archive = YsdArchive.create()
                .setModuleClass("my.Experiment")
                .putParam("weights", new double[]{0.1, 0.2, 0.3}, new int[]{3})
                .putMeta("config", config);

        // 保存
        YsdFormat.save(archive, Path.of("experiment.ysd"));
        System.out.println("已保存: experiment.ysd");

        // 加载
        YsdArchive loaded = YsdFormat.load(Path.of("experiment.ysd"));
        double[] w = loaded.params().get("weights");
        System.out.println("weights[0]=" + w[0] + " shape=" + loaded.shapes().get("weights")[0]
                + " ysd_version=" + loaded.ysdVersion()
                + " module=" + loaded.moduleClass());
        Map<String, Object> cfg = loaded.getMeta("config", Map.class);
        System.out.println("config=" + cfg);
    }
}
```

实测输出：

```text
已保存: experiment.ysd
weights[0]=0.1 shape=3 ysd_version=3 module=my.Experiment
config={lr=0.001, epoch=100}
```

### 保存和加载 ML 分类器

通过 `ML` 门面创建分类器——不要写 `new RereXGboost()`。

```java
import com.yishape.lab.math.ml.ISerializableModel;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;
import com.yishape.lab.math.linalg.Linalg;

// === 训练并保存 ===
IClassifier xgb = ML.clf.xGboost();          // 门面工厂（注意大写 G）
xgb.fit(Linalg.matrix(features), labels);
xgb.save("model.ysd");                       // 自动写入 YSD 格式

// === 方式一：反射构造加载（适合 yishape-math 库内类） ===
ISerializableModel loaded = ISerializableModel.load("model.ysd");
IClassifier restored = (IClassifier) loaded;

// === 方式二：实例填充加载（推荐，无反射） ===
IClassifier target = ML.clf.xGboost();
ISerializableModel.load("model.ysd", target);
// target 的字段已被填充
```

> **警告 — 门面工厂与 XGBoost 往返：** 旧文档写的是 `RereXGboost xgb = new RereXGboost();` 和 `ML.clf.xgboost()`，两者都是错的。`new RereXGboost()` 绕过了门面规则（只允许 `ML.clf` 工厂）；`ML.clf.xgboost()` 根本无法编译——实测：`错误: 找不到符号` / `符号: 方法 xgboost()` / `位置: 类型为ClfWrapper的变量 clf`。正确写法是 `var xgb = ML.clf.xGboost();`（大写 `G`，`ClfWrapper.java:100`）；实测标准输出：`P_E2_OK xgb=RereXGboost`。
>
> 另外，`RereXGboost` 完整的 `save` → `ML.clf.loadClassifier` → `predictBatch` 往返目前是坏的：`toParams()` / `fromParams()` 从未持久化 `initialPredictions` 字段。实测标准输出：`xgb after load: java.lang.NullPointerException: Cannot invoke "com.yishape.lab.math.linalg.IMatrix.get(int, int)" because "this.initialPredictions" is null`（抛出点 `RereXGboost.predictProbInternal`）。加载本身成功，只有加载后的预测会崩溃。在同一 8 样本集上实际跑通的替代方案：`ML.clf.logisticRegression()` → `lr after load preds[0]=neg preds[6]=pos`，以及 `ML.clf.randomForest()` → `rf after load preds[0]=neg preds[6]=pos`。需要重新加载后仍可预测的持久化模型时，请优先用这两个分类器。

### 保存和加载自定义模型

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.ISerializableModel;
import java.util.Map;
import java.util.LinkedHashMap;

public class MyCustomModel implements ISerializableModel {

    private double threshold;
    private double[] weights;

    // --- ISerializableModel 实现 ---

    @Override
    public Map<String, Object> toParams() {
        Map<String, Object> p = new LinkedHashMap<>();
        p.put("threshold", threshold);
        return p;
    }

    @Override
    public void fromParams(Map<String, Object> params) {
        threshold = ((Number) params.getOrDefault("threshold", 0.5)).doubleValue();
    }

    // 如果有神经网络权重，覆盖 toYsd 写入 binary blob
    @Override
    public YsdArchive toYsd() {
        YsdArchive archive = ISerializableModel.super.toYsd(); // 含 toParams() 数据
        if (weights != null) {
            archive.putParam("weights", weights, new int[]{weights.length});
        }
        return archive;
    }

    @Override
    public void fromYsd(YsdArchive archive) {
        ISerializableModel.super.fromYsd(archive); // 恢复 toParams() 数据
        double[] loaded = archive.params().get("weights");
        if (loaded != null && loaded.length > 0) {
            this.weights = loaded;
        }
    }
}

// 使用
MyCustomModel model = new MyCustomModel();
model.save("my_model.ysd");

MyCustomModel restored = new MyCustomModel();
ISerializableModel.load("my_model.ysd", restored);
```

---

## 文件格式规范

`.ysd` 文件是标准 ZIP 压缩包，内部结构如下：

```text
model.ysd
├── ysd.json              ← 清单文件（必选）
├── p/                    ← 神经网络权重目录（可选）
│   ├── layer1.weight     ← 每个参数一个文件，little-endian double[] 原始二进制
│   ├── layer1.bias
│   └── ...
├── serving.properties    ← 推理服务配置（可选）
├── synset.txt            ← 类别标签（可选）
└── <extra entries>       ← 用户自定义数据（可选）
```

### ysd.json 结构

```json
{
  "ysd_version": 3,
  "module": "com.yishape.lab.math.ml.clf.tree.RereXGboost",
  "created": "2026-07-13T00:00:00Z",
  "parameters": [
    {
      "name": "layer1.weight",
      "count": 32,
      "shape": [4, 8],
      "size_bytes": 256
    }
  ],
  "metadata": {
    "params": { "learningRate": 0.03, "maxDepth": 5 },
    "inferenceOptimized": true,
    "sequentialChildren": ["com.yishape.lab.dl.nn.Linear", "..."]
  },
  "has_serving": false,
  "has_synset": true
}
```

| 字段 | 类型 | 必选 | 说明 |
|------|------|------|------|
| `ysd_version` | int | 是 | 格式版本号。当前写入值为 `YsdArchive.YSD_VERSION = 3` |
| `module` | string | 推荐 | 模型类名（**仅作信息记录**，加载时不做反射构造） |
| `created` | string | 否 | ISO 时间戳 |
| `parameters` | array | 否 | 参数描述符列表（name / count / shape / size_bytes），不含原始数据 |
| `metadata` | object | 否 | 扩展元数据：超参数、树结构、推理标记、子模块列表等 |
| `has_serving` | bool | 否 | 是否内嵌 serving.properties |
| `has_synset` | bool | 否 | 是否内嵌 synset.txt |

v3 额外接受以下可选顶层段（仅在设置时写出）：`identity`、`modelType`、`dataType`、`framework`、`inputs`、`outputs`、`dependencies`、`pipeline`、`capabilities`、`modelCard`、`inputShape`、`outputShape`、`inputType`、`outputType`、`preprocessing`。不含这些键的旧文件仍可正常加载。

### 二进制权重格式

- 存储在 `p/{name}` ZIP 条目中
- 原始 `double[]`，little-endian 字节序
- 每个参数一个独立文件；默认 `FLOAT64` 路径下大小 = `count × 8` 字节。设置 `YsdArchive.DataType.FLOAT32` 时，blob 以 4 字节 float 写出，大小 = `count × 4` 字节
- 分离设计使得加载时可以按名匹配、跳过不需要的参数

---

## 核心 API

### `ISerializableModel` 接口

所有可持久化模型的最上层接口。

```java
public interface ISerializableModel {

    // === 推荐：YSD API ===

    /** 导出为 YsdArchive。默认将 toParams() 放入 metadata["params"]。 */
    default YsdArchive toYsd();

    /** 从 YsdArchive 恢复。默认从 metadata["params"] 调用 fromParams()。 */
    default void fromYsd(YsdArchive archive);

    /** 保存为 YSD 文件。 */
    default void save(String path);

    // === 加载 ===

    /** 加载并反射构造（需 moduleClass + 无参构造器）。失败返回 null。 */
    static ISerializableModel load(String path);

    /** 加载到已有实例（推荐，无反射）。失败抛出 RuntimeException。 */
    static void load(String path, ISerializableModel target);

    // === 传统 JSON 参数（树结构、超参数等） ===

    /** 导出 JSON 友好的参数 Map。 */
    Map<String, Object> toParams();

    /** 从参数 Map 恢复。 */
    void fromParams(Map<String, Object> params);

    // === 向后兼容 ===

    /** 加载旧版 @type 格式 JSON。失败返回 null。 */
    static ISerializableModel loadLegacyJson(String path);
}
```

**使用建议**：
- 只有 JSON 参数的模型（XGBoost、RandomForest 等）：只需实现 `toParams()` / `fromParams()`，`toYsd()` / `fromYsd()` 默认已可用
- 有神经网络权重的模型（MLP、CrossAttention 等）：额外覆盖 `toYsd()` / `fromYsd()`，调用 `archive.putParam()` / `archive.params().get()`

### `YsdArchive` — 内存数据容器

```java
// 构建
YsdArchive archive = YsdArchive.create()
    .setModuleClass("com.example.MyModel");   // 类名（仅作信息记录）
```

| 方法 | 说明 |
|------|------|
| `putParam(name, double[] data, int[] shape)` | 添加神经网络权重（f64） |
| `putParamFloat(name, float[] data, int[] shape)` | 添加 f32 权重（`dataType` 为 `FLOAT32` 时按 4 字节 float 写出） |
| `putMeta(key, Object value)` | 添加元数据（任意 JsonUtil 可序列化的类型） |
| `setMetadata(Map<String, Object>)` | 替换全部元数据 |
| `setServingProperties(byte[])` | 设置 serving.properties |
| `setSynset(byte[])` | 设置 synset.txt |
| `putExtra(name, byte[] data)` | 添加任意二进制附件 |
| `params()` / `floatParams()` / `shapes()` / `metadata()` | 读取数据 |
| `getMeta(key, Class<T>)` | 类型安全地读取元数据 |
| `getExtra(name)` | 读取二进制附件 |
| `ysdVersion()` / `setYsdVersion(int)` | 读/写格式版本号（默认 `YSD_VERSION = 3`） |

### `YsdFormat` — 文件读写引擎

```java
// 保存
YsdFormat.save(archive, Path.of("model.ysd"));

// 加载
YsdArchive loaded = YsdFormat.load(Path.of("model.ysd"));

// 按名匹配加载参数到目标模型（兼容性核心）
int count = YsdFormat.loadParams(archive, targetNamedData, targetShapes);

// 快速提取元数据（不加载参数）
String props = YsdFormat.loadServingProperties(Path.of("model.ysd"));
String synset = YsdFormat.loadSynset(Path.of("model.ysd"));
Map<String, int[]> shapes = YsdFormat.extractParamShapes(Path.of("model.ysd"));
```

---

## 兼容性设计

### 核心机制：按名匹配

`YsdFormat.loadParams()` 是所有向前/向后兼容的基石：

```text
              存档中的参数                模型中的参数
              ─────────────               ─────────────
  名称匹配 →  复制数据（或 resize）        ✅ 加载成功
  存档有，模型无 → 跳过（旧参数已删除）        ─
  模型有，存档无 → 保持默认值（新参数）        ─
```

**这意味着**：
- 给模型**增加**字段 → 新字段获得初始化默认值，旧模型文件仍可加载 ✅
- 给模型**删除**字段 → 旧数据被忽略，不影响其余参数 ✅
- **重命名**参数 → 视为"删除旧 + 新增"，不会报错但该参数值会丢失 ⚠️
- **改变参数形状** → `loadParams` 分配新数组并替换 map 条目，调用方需将 resize 后的数组同步回 `Parameter` 对象

### 版本兼容

| 操作 | 兼容策略 |
|------|---------|
| 从 `v0`（旧 JSON + `@type`）迁移 | 使用 `loadLegacyJson()`，之后 `save()` 自动写入 YSD |
| 从 Java 序列化迁移 | 一次性 `load()` 旧文件 → `save()` 为 YSD |
| 未来格式升级 | `ysd_version` 字段区分版本，加载时按版本走不同解析路径。当前写入版本为 3 |

---

## 与 yishape-dl 集成

yishape-dl 的 `Module` 类通过 `ModuleSerializer` 把 YSD 用作原生格式（该项目在独立的 yishape-dl 仓库中）：

```java
// yishape-dl 中
import com.yishape.lab.dl.nn.Module;
import com.yishape.lab.dl.nn.Linear;
import com.yishape.lab.dl.nn.Sequential;
import com.yishape.lab.dl.nn.activation.Activations;

var model = new Sequential(
    Linear.of(4, 8),
    new Activations.ReLU(),
    Linear.of(8, 2)
);

// 基础保存/加载
model.save("model.ysd");
Module.load("model.ysd", restoredModel);

// 带推理元数据的保存（嵌入 serving.properties + synset.txt）
model.save("model.ysd",
    "translatorFactory=ImageClassificationTranslator\nwidth=224\nheight=224\n",
    "cat\ndog\nbird");

// 推理优化保存（加载时自动融合算子）
model.saveForInference("model.ysd", servingProps, synset);

// 通过 ModelZoo 加载为推理引擎
var inferenceModel = DL.inference.load("model.ysd");
```

yishape-dl 的 `ModuleSerializer` 在保存时：
1. 通过 `module.namedParameters()` 提取所有权重
2. 将权重写入 `p/{name}` binary blob
3. `writeExtraState` 机制允许子类（如 `BatchNorm2d`）写入额外状态
4. `saveForInference()` 额外写入 `inferenceOptimized` 和 `sequentialChildren`

加载时 `ModuleSerializer.loadYsd()` 在 `loadParams` 后自动将 resize 过的参数同步回 `Parameter` 对象，确保 lazy-init 占位参数能正确接收权重。

---

## 迁移指南

### 从 Java `Serializable` 迁移

```java
// 旧代码（不要再用）
// PretrainedImageClassifier implements Serializable  ← 已移除

// 新代码
public class PretrainedImageClassifier {
    // 配置通过 JSON 持久化
    public void dumpConfig() { ... }
    public static PretrainedImageClassifier loadClassifier(String configPath) { ... }

    // 模型通过 ISerializableModel 持久化
    private void initClassifier() {
        this.classifier = ML.clf.loadClassifier(path); // 内部使用 ISerializableModel
    }
}
```

### 从旧 `@type` JSON 迁移

旧格式文件仍可读取，之后保存会自动转为 YSD：

```java
// 读取旧格式
ISerializableModel model = ISerializableModel.loadLegacyJson("old_format.json");

// 写入新格式
model.save("new_format.ysd");
```

`ClfWrapper.loadClassifier()`、`RegWrapper.loadRegression()`、`CluWrapper.loadClustering()` 已自动支持两种格式的 fallback：

```text
加载流程: 尝试 YSD → 失败则尝试旧 JSON → 仍失败则抛异常
```

### 从旧自定义 ZIP 迁移

> **警告 — 已删除的自定义 ZIP 加载器：** 旧文档宣称 `RereMLP.load()` 和 `RereCrossAttention.load()` 实现了三级 fallback（YSD → 旧自定义 ZIP `config.json+weights.params` → Java 序列化）。实测这两个类在 yishape-math 中**不存在**：`Class.forName("com.yishape.lab.math.ml.RereMLP")` → `java.lang.ClassNotFoundException: com.yishape.lab.math.ml.RereMLP`，`Class.forName("com.yishape.lab.math.ml.RereCrossAttention")` → `java.lang.ClassNotFoundException: com.yishape.lab.math.ml.RereCrossAttention`（`find src -name '*MLP*' -o -name '*CrossAttention*'` 结果为空）。**不要再引用这两个类。** 本仓库的模型持久化一律走 `ISerializableModel`（见上方快速上手；自定义模型保存/加载已实际编译并运行；实测标准输出：`threshold=0.7 w0=1.5 w1=-0.5`）。DL 模块的 YSD 适配在 yishape-dl 的 `ModuleSerializer`（独立仓库）。

新保存的文件统一为 YSD 格式。

---

## 注意事项

### 参数命名

- 参数名 `/` 是合法的，但会在 ZIP 中创建嵌套目录结构（不影响功能）
- 相同名称会覆盖，建议使用唯一前缀（如 `encoder.layer0.weight`、`decoder.layer0.weight`）
- 兼容性依赖于名称稳定，**重命名参数等同于删除旧+新增**——数据会丢失

### JSON 值的类型保真

`JsonUtil` 在序列化/反序列化时可能进行类型转换：

| 原始类型 | JSON 表示 | 解析后类型 |
|---------|----------|-----------|
| `int` | `42` | `Integer(42)` |
| `long` (超出 `int` 范围) | `3000000000` | `Long` |
| `double` | `3.14` | `Double` |
| `String` | `"hello"` | `String` |
| `boolean` | `true` | `Boolean` |
| `double[]` | `[1.0, 2.0]` | `double[]` |
| `int[]` | `[1, 2]` | `double[]` ⚠️ |
| `List<String>` | `["a", "b"]` | `List<String>` |
| `String[]` | `["a", "b"]` | `List<String>` ⚠️ |

同构 `String` 数组有意保留为 `List<String>`（与 Jackson 默认行为一致，供 `fromParams` 强转），因此 `List<String>` 往返不变，放进来的 `String[]` 取回时同样是 `List<String>`。取值落在 `int` 范围内的 `Long` 同样解析回 `Integer`（实测 `Long(1752345678)` → `Integer`）。

读取端使用 `Number.intValue()`/`Number.doubleValue()` 等宽接口可以屏蔽这些差异。

### 线程安全

- `YsdFormat` 和 `YsdArchive` 的读 API 是无状态的，天然线程安全
- 对**同一个文件**的并发写需要外部同步
- `YsdArchive` 可变的写 API（`putParam`、`putMeta` 等）**不是**线程安全的——通常只在单个保存操作中使用

### 大数据量

- 单个参数 blob 上限 ≈ 2GB（`int` 索引限制，含溢出保护检查）
- 总文件大小受 ZIP 格式和文件系统限制
- 超大模型建议使用 BF16 变体（yishape-dl 的 `Module.saveBf16()`）可将体积缩减 4 倍

### 错误恢复

> **警告 — 缺失清单与垃圾文件不会抛异常：** 旧文档写的是「缺失 `ysd.json` → `readYsdJson` 抛出 `RuntimeException`」。该方法与该行为都不存在。实测：对只含 `p/w`、没有 `ysd.json` 的 ZIP 调用 `YsdFormat.load` 会成功——标准输出 `MISSING-MANIFEST ok ysdVersion=3 module=null params=[w]`。实测：对 5 字节非 ZIP 文件调用 `YsdFormat.load` 同样不抛异常——标准输出 `CORRUPT ok (no throw)`，得到空归档（`ZipInputStream` 只是读不到任何条目）。`YsdFormat` 中不存在 `readYsdJson`（清单解析是私有方法 `parseManifestInto`）。需要硬失败的调用方应在加载后自行检查 `archive.moduleClass()` / `archive.params()`。
>
> 实际运行过的可用替代——加载后防御性检查：
> ```java
> import com.yishape.lab.math.ml.YsdArchive;
> import com.yishape.lab.math.ml.YsdFormat;
> import java.io.FileOutputStream;
> import java.nio.file.Files;
> import java.nio.file.Path;
> import java.util.zip.ZipEntry;
> import java.util.zip.ZipOutputStream;
>
> public class YsdDefensiveLoad {
>     // readYsdJson 硬失败的可用替代（该方法并不存在）：
>     // YsdFormat.load 对缺失清单不会抛异常——加载后必须自行检查归档。
>     static YsdArchive loadStrict(Path path) throws Exception {
>         YsdArchive archive = YsdFormat.load(path);
>         if (archive.moduleClass() == null || archive.params().isEmpty()) {
>             throw new IllegalStateException("incomplete YSD: moduleClass="
>                 + archive.moduleClass() + " params=" + archive.params().keySet());
>         }
>         return archive;
>     }
>
>     static void probe(String label, Path path) throws Exception {
>         YsdArchive archive = YsdFormat.load(path);
>         System.out.println(label + " ok ysdVersion=" + archive.ysdVersion()
>             + " module=" + archive.moduleClass() + " params=" + archive.params().keySet());
>         try {
>             loadStrict(path);
>             System.out.println(label + " strict: accept");
>         } catch (IllegalStateException e) {
>             System.out.println(label + " strict: " + e.getMessage());
>         }
>     }
>
>     public static void main(String[] args) throws Exception {
>         Path dir = Files.createTempDirectory("ysd-guard");
>
>         Path missing = dir.resolve("missing-manifest.ysd");
>         try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(missing.toFile()))) {
>             zos.putNextEntry(new ZipEntry("p/w"));
>             zos.write(new byte[8]);
>             zos.closeEntry();
>         }
>         probe("MISSING-MANIFEST", missing);
>
>         Path corrupt = dir.resolve("garbage.bin");
>         Files.write(corrupt, new byte[]{1, 2, 3, 4, 5});
>         probe("CORRUPT", corrupt);
>
>         Path good = dir.resolve("good.ysd");
>         YsdArchive a = YsdArchive.create().setModuleClass("demo.Model")
>             .putParam("w", new double[]{1.5, -0.5}, new int[]{2});
>         YsdFormat.save(a, good);
>         probe("HEALTHY", good);
>     }
> }
> ```
> 实测输出：
> ```
> MISSING-MANIFEST ok ysdVersion=3 module=null params=[w]
> MISSING-MANIFEST strict: incomplete YSD: moduleClass=null params=[w]
> CORRUPT ok ysdVersion=3 module=null params=[]
> CORRUPT strict: incomplete YSD: moduleClass=null params=[]
> HEALTHY ok ysdVersion=3 module=demo.Model params=[w]
> HEALTHY strict: accept
> ```

- 真正的 I/O 错误（目标不可写、目录不存在）→ `YsdFormat.save` / `load` 抛出 `IOException`，内部异常链保留
- 部分参数缺失 → 已加载的参数正常，缺失参数保持默认值
- 已存在的条目内容 JSON 损坏 → `JsonUtil.fromJson` 抛异常，调用方应捕获

### 安全

- YSD 加载**不会**自动执行代码——`moduleClass` 仅作为元数据记录
- `ISerializableModel.load(path)` 使用 `Class.forName()` 反射构造，仅适用于可信来源的库内类
- 来自不可信来源的 YSD 文件，使用 `ISerializableModel.load(path, target)`（无反射）

---

## 相关文件

| 文件 | 说明 |
|------|------|
| [`YsdArchive.java`](../../src/main/java/com/yishape/lab/math/ml/YsdArchive.java) | YSD 数据容器 |
| [`YsdFormat.java`](../../src/main/java/com/yishape/lab/math/ml/YsdFormat.java) | YSD 文件读写引擎 |
| [`ISerializableModel.java`](../../src/main/java/com/yishape/lab/math/ml/ISerializableModel.java) | 统一模型持久化接口 |
| [`JsonUtil.java`](../../src/main/java/com/yishape/lab/util/JsonUtil.java) | 内置 JSON 解析/序列化 |
| yishape-dl: `ModuleSerializer.java` | DL 模块的 YSD 适配层（独立仓库） |
| yishape-dl: `ModelZoo.java` | 推理加载（解析 YSD + 自动配置 Translator；独立仓库） |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 0.6.0-SNAPSHOT | 2026-07 | 初始 YSD 协议：`YsdArchive`、`YsdFormat`、`ISerializableModel` 重构，替代 Java `Serializable` 和 `@type` JSON。尚未正式发布——项目版本号为 `0.6.0-SNAPSHOT`。 |

---

## 相关文档

- [API-Reference.md](API-Reference.md) —— 门面表面的公共类与方法参考
- [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) —— 门面 / 接口分离背后的设计规则
- [HPC-Performance.md](HPC-Performance.md) —— 原生后端、SIMD 与基准细节
- [机器学习算法](Machine-Learning.md) —— 上文保存的分类器来自 `ML.clf` / `ML.reg` 工厂
- [统计运算](Statistics-Operations.md) —— 与持久化模型配合使用的分布与检验
- [DataFrame 运算](DataFrame-Operations.md) —— 加载传给 `fit` 的特征矩阵
- [自动微分参考](Autodiff-Reference.md) —— 消费持久化参数的训练循环
