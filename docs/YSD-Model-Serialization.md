# YSD 模型序列化协议 (YSD Model Serialization Protocol)

## 概述 / Overview

**YSD**（YiShape Data）是 yishape-math 的统一模型持久化格式。它是一个标准 **ZIP 压缩包**（`.ysd`），内部包含 JSON 清单、二进制权重、以及可选的推理元数据。

### 设计目标 / Design Goals

| 目标 | 实现方式 |
|------|---------|
| **代码变更兼容** | 参数按**名称**匹配加载，类结构变化不影响已有模型文件 |
| **零外部依赖** | 纯 JDK（`java.util.zip` + 内置 JSON 解析），无需任何第三方库 |
| **混合模型统一** | 同一个 `.ysd` 文件可同时容纳神经网络权重（`double[]` blob）和传统 ML 结构（树、概率表等 JSON） |
| **自描述** | 文件内包含模型类名、参数表、shape 信息，无需外部配置文件即可理解模型结构 |

### YSD vs 其他序列化方式 / YSD vs Other Approaches

| 方式 | 类改名 | 加字段 | 删字段 | 文件格式 |
|------|--------|--------|--------|---------|
| **Java `Serializable`** | ❌ 崩溃 | ❌ `serialVersionUID` 不匹配 | ❌ 同上 | 二进制 opaque |
| **旧 `ISerializableModel` JSON + `@type`** | ❌ `Class.forName` 失败 | ⚠️ `fromParams` 需处理缺失 key | ⚠️ 同上 | 纯 JSON |
| **YSD（推荐）** | ✅ `moduleClass` 仅作信息记录 | ✅ 新参数保持默认值 | ✅ 旧参数被忽略 | ZIP(JSON + binary) |

---

## 文件格式规范 / File Format Specification

一个 `.ysd` 文件是一个标准 ZIP 压缩包，内部结构：

```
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

### ysd.json 结构 / ysd.json Structure

```json
{
  "ysd_version": 1,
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
| `ysd_version` | int | 是 | 格式版本号（当前为 1） |
| `module` | string | 推荐 | 模型类名（**仅作信息记录**，不用于反射构造） |
| `created` | string | 否 | ISO 时间戳 |
| `parameters` | array | 否 | 参数描述符列表（name / count / shape / size_bytes），不含原始数据 |
| `metadata` | object | 否 | 扩展元数据：超参数、树结构、推理标记、子模块列表等 |
| `has_serving` | bool | 否 | 是否内嵌 serving.properties |
| `has_synset` | bool | 否 | 是否内嵌 synset.txt |

### 二进制权重格式 / Binary Weight Format

- 存储在 `p/{参数名}` ZIP 条目中
- 原始 `double[]`，little-endian 字节序
- 每个参数一个独立文件，大小 = `count × 8` 字节
- 分离设计使得加载时可以按名匹配、跳过不需要的参数

---

## 快速上手 / Quick Start

### 保存和加载 ML 分类器 / Save & Load ML Classifier

```java
import com.yishape.lab.math.ml.ISerializableModel;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.tree.RereXGboost;

// === 训练并保存 ===
RereXGboost xgb = new RereXGboost();
xgb.setLearningRate(0.03);
xgb.setMaxDepth(5);
xgb.fit(features, labels);
xgb.save("model.ysd");          // 自动写入 YSD 格式

// === 方式一：反射构造加载（适合 yishape-math 库内类） ===
ISerializableModel loaded = ISerializableModel.load("model.ysd");
RereXGboost restored = (RereXGboost) loaded;

// === 方式二：实例填充加载（推荐，避免 Class.forName 脆弱性） ===
RereXGboost target = new RereXGboost();
ISerializableModel.load("model.ysd", target);
// target 的字段已被填充
```

### 保存和加载自定义模型 / Save & Load Custom Model

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.YsdFormat;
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

### 只导出/读取 YSD 数据（不涉及模型类） / Raw YSD I/O

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.YsdFormat;
import java.nio.file.Path;

// 构建 archive
YsdArchive archive = YsdArchive.create()
    .setModuleClass("my.Experiment")
    .putParam("weights", new double[]{0.1, 0.2, 0.3}, new int[]{3})
    .putMeta("config", Map.of("lr", 0.001, "epoch", 100));

// 保存
YsdFormat.save(archive, Path.of("experiment.ysd"));

// 加载
YsdArchive loaded = YsdFormat.load(Path.of("experiment.ysd"));
double[] w = loaded.params().get("weights");        // {0.1, 0.2, 0.3}
int[] shape = loaded.shapes().get("weights");       // {3}
Map<String, Object> config = loaded.getMeta("config", Map.class);
```

---

## 核心 API / Core API

### `ISerializableModel` 接口 / ISerializableModel Interface

所有可持久化模型的最上层接口。

```java
public interface ISerializableModel {

    // === 推荐：YSD API ===

    /** 导出为 YsdArchive。默认将 toParams() 放入 metadata["params"]。 */
    YsdArchive toYsd();

    /** 从 YsdArchive 恢复。默认从 metadata["params"] 调用 fromParams()。 */
    void fromYsd(YsdArchive archive);

    /** 保存为 YSD 文件。 */
    default void save(String path) { YsdFormat.save(toYsd(), Path.of(path)); }

    // === 加载 ===

    /** 加载并反射构造（需 moduleClass + 无参构造器）。返回 null 表示失败。 */
    static ISerializableModel load(String path);

    /** 加载到已有实例（推荐方式，无反射）。 */
    static void load(String path, ISerializableModel target);

    // === 传统 JSON 参数（树结构、超参数等） ===

    /** 导出 JSON 友好的参数 Map。 */
    Map<String, Object> toParams();

    /** 从参数 Map 恢复。 */
    void fromParams(Map<String, Object> params);

    // === 向后兼容 ===

    /** 加载旧版 @type 格式 JSON。 */
    static ISerializableModel loadLegacyJson(String path);
}
```

**使用建议**：
- 只有 JSON 参数的模型（XGBoost、RandomForest 等）：只需实现 `toParams()` / `fromParams()`，`toYsd()` / `fromYsd()` 默认已可用
- 有神经网络权重的模型（MLP、CrossAttention 等）：额外覆盖 `toYsd()` / `fromYsd()`，调用 `archive.putParam()` / `archive.params().get()`

### `YsdArchive` — 内存数据容器 / In-Memory Data Container

```java
// 构建
YsdArchive archive = YsdArchive.create()
    .setModuleClass("com.example.MyModel");   // 类名（信息性）
```

| 方法 | 说明 |
|------|------|
| `putParam(name, double[] data, int[] shape)` | 添加神经网络权重 |
| `putMeta(key, Object value)` | 添加元数据（任意 JsonUtil 可序列化的类型） |
| `setMetadata(Map<String, Object>)` | 替换全部元数据 |
| `setServingProperties(byte[])` | 设置 serving.properties |
| `setSynset(byte[])` | 设置 synset.txt |
| `putExtra(name, byte[] data)` | 添加任意二进制附件 |
| `params()` / `shapes()` / `metadata()` | 读取数据 |
| `getMeta(key, Class<T>)` | 类型安全地读取元数据 |
| `getExtra(name)` | 读取二进制附件 |

### `YsdFormat` — 文件读写引擎 / File I/O Engine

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

## 兼容性设计 / Compatibility Design

### 核心机制：按名匹配 / Name-Based Matching

`YsdFormat.loadParams()` 是所有向前/向后兼容的基石：

```
　　　　　　　　　　存档中的参数　　　　　　模型中的参数
　　　　　　　　　　─────────────　　　　　─────────────
　　名称匹配　→　　复制数据（或 resize）　　✅ 加载成功
　　存档有，模型无　→　跳过（旧参数已删除）　　　　─
　　模型有，存档无　→　保持默认值（新参数）　　　　─
```

**这意味着**：
- 给模型**增加**字段 → 新字段获得初始化默认值，旧模型文件仍可加载 ✅
- 给模型**删除**字段 → 旧数据被忽略，不影响其余参数 ✅
- **重命名**参数 → 视为"删除旧 + 新增"，不会报错但该参数值会丢失 ⚠️
- **改变参数形状** → `loadParams` 分配新数组并替换，调用方需将 resize 同步回 `Parameter` 对象

### 版本兼容 / Version Compatibility

| 操作 | 兼容策略 |
|------|---------|
| 从 `v0`（旧 JSON + `@type`）迁移 | 使用 `loadLegacyJson()`，之后 `save()` 自动写入 YSD |
| 从 Java 序列化迁移 | 一次性 `load()` 旧文件 → `save()` 为新 YSD |
| YSD v1 未来升级 | `ysd_version` 字段区分，加载时根据版本走不同解析路径 |

---

## 与 yishape-dl 集成 / Integration with yishape-dl

yishape-dl 的 `Module` 类通过 `ModuleSerializer` 使用 YSD 作为其原生格式：

```java
// yishape-dl 中
import com.yishape.lab.dl.nn.Module;
import com.yishape.lab.dl.nn.Linear;
import com.yishape.lab.dl.nn.Sequential;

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

## 迁移指南 / Migration Guide

### 从 Java `Serializable` 迁移 / From Java Serializable

```java
// 旧代码（不要再用） / Old code (deprecated)
// PretrainedImageClassifier implements Serializable  ← 已移除

// 新代码 / New code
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

### 从旧 `@type` JSON 迁移 / From Legacy @type JSON

旧格式文件仍可读取，之后保存会自动转为 YSD：

```java
// 读取旧格式 / Read legacy format
ISerializableModel model = ISerializableModel.loadLegacyJson("old_format.json");

// 写入新格式 / Write new format
model.save("new_format.ysd");
```

`ClfWrapper.loadClassifier()`、`RegWrapper.loadRegression()`、`CluWrapper.loadClustering()` 已自动支持两种格式的 fallback：

```
加载流程: 尝试 YSD → 失败则尝试旧 JSON → 仍失败则抛异常
```

### 从旧自定义 ZIP 迁移（RereMLP/RereCrossAttention） / From Custom ZIP

`RereMLP.load()` 和 `RereCrossAttention.load()` 已实现三级 fallback：

```
加载流程: 尝试 YSD → 失败则尝试旧自定义 ZIP(config.json+weights.params) → 失败则尝试 Java 序列化
```

新保存的文件统一为 YSD 格式。

---

## 注意事项 / Caveats & Best Practices

### 参数命名 / Parameter Naming

- 参数名 `/` 是合法的，但会在 ZIP 中创建嵌套目录结构（不影响功能）
- 相同名称会覆盖，建议使用唯一前缀（如 `encoder.layer0.weight`、`decoder.layer0.weight`）
- 兼容性依赖于名称稳定，**重命名参数等同于删除旧+新增**——数据会丢失

### JSON 值的类型保真 / JSON Value Type Fidelity

`JsonUtil` 在序列化/反序列化时可能进行类型转换：

| 原始类型 | JSON 表示 | 解析后类型 |
|---------|----------|-----------|
| `int` (≤ 2³¹-1) | `42` | `Integer(42)` |
| `int` (大值) | `1752345678` | `Long` |
| `double` | `3.14` | `Double` |
| `String` | `"hello"` | `String` |
| `boolean` | `true` | `Boolean` |
| `double[]` | `[1.0, 2.0]` | `double[]` |
| `int[]` | `[1, 2]` | `double[]` ⚠️ |
| `List<String>` | `["a", "b"]` | `String[]` ⚠️ |

读取端使用 `Number.intValue()`/`Number.doubleValue()` 等宽接口可以屏蔽这些差异。

### 线程安全 / Thread Safety

- `YsdFormat` 和 `YsdArchive` 的读 API 是无状态的，天然线程安全
- 对**同一个文件**的并发写需要外部同步
- `YsdArchive` 可变的写 API（`putParam`、`putMeta` 等）**不是**线程安全的——通常只在单个保存操作中使用

### 大数据量 / Large Data

- 单个参数 blob 上限 ≈ 2GB（`int` 索引限制，含溢出保护检查）
- 总文件大小受 ZIP 格式和文件系统限制
- 超大模型建议使用 BF16 变体（yishape-dl 的 `Module.saveBf16()`）可将体积缩减 4 倍

### 错误恢复 / Error Recovery

- 损坏的 `.ysd` 文件 → `IOException`，内部异常链保留
- 缺失 `ysd.json` → `readYsdJson` 抛出 `RuntimeException`
- 部分参数缺失 → 已加载的参数正常，缺失参数保持默认值
- JSON 解析失败 → `JsonUtil.fromJson` 抛异常，调用方应捕获

### 安全 / Security

- YSD 加载**不会**自动执行代码——`moduleClass` 仅作为元数据记录
- `ISerializableModel.load(path)` 使用 `Class.forName()` 反射构造，仅适用于可信来源的库内类
- 来自不可信来源的 YSD 文件，使用 `ISerializableModel.load(path, target)`（无反射）

---

## 相关文件 / Related Files

| 文件 | 说明 |
|------|------|
| `com.yishape.lab.math.ml.YsdArchive` | YSD 数据容器 |
| `com.yishape.lab.math.ml.YsdFormat` | YSD 文件读写引擎 |
| `com.yishape.lab.math.ml.ISerializableModel` | 统一模型持久化接口 |
| `com.yishape.lab.util.JsonUtil` | 内置 JSON 解析/序列化 |
| yishape-dl: `ModuleSerializer.java` | DL 模块的 YSD 适配层 |
| yishape-dl: `ModelZoo.java` | 推理加载（解析 YSD + 自动配置 Translator） |

---

## 版本历史 / Version History

| 版本 | 日期 | 变更 |
|------|------|------|
| 0.6.0 | 2026-07 | 初始 YSD 协议：YsdArchive, YsdFormat, ISerializableModel 重构。替代 Java Serializable 和 @type JSON。 |
