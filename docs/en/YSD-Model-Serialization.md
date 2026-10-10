# YSD Model Serialization Protocol

**English** | [简体中文](../zh/YSD-Model-Serialization.md)

YSD (YiShape Data) is yishape-math's unified model persistence format, exposed through `ISerializableModel`, `YsdArchive`, and `YsdFormat`.

## Table of Contents

- [Overview](#overview)
  - [Design Goals](#design-goals)
  - [YSD vs Other Approaches](#ysd-vs-other-approaches)
- [Quick Start](#quick-start)
- [File Format Specification](#file-format-specification)
  - [ysd.json Structure](#ysdjson-structure)
  - [Binary Weight Format](#binary-weight-format)
- [Core API](#core-api)
  - [ISerializableModel Interface](#iserializablemodel-interface)
  - [YsdArchive — In-Memory Data Container](#ysdarchive--in-memory-data-container)
  - [YsdFormat — File I/O Engine](#ysdformat--file-io-engine)
- [Compatibility Design](#compatibility-design)
  - [Name-Based Matching](#name-based-matching)
  - [Version Compatibility](#version-compatibility)
- [Integration with yishape-dl](#integration-with-yishape-dl)
- [Migration Guide](#migration-guide)
  - [From Java Serializable](#from-java-serializable)
  - [From Legacy @type JSON](#from-legacy-type-json)
  - [From Legacy Custom ZIP](#from-legacy-custom-zip)
- [Caveats & Best Practices](#caveats--best-practices)
  - [Parameter Naming](#parameter-naming)
  - [JSON Value Type Fidelity](#json-value-type-fidelity)
  - [Thread Safety](#thread-safety)
  - [Large Data](#large-data)
  - [Error Recovery](#error-recovery)
  - [Security](#security)
- [Related Files](#related-files)
- [Version History](#version-history)
- [See Also](#see-also)

---

## Overview

**YSD** (YiShape Data) is the unified model persistence format of yishape-math. A `.ysd` file is a standard **ZIP archive** containing a JSON manifest, binary weights, and optional inference metadata.

### Design Goals

| Goal | How it is achieved |
|------|--------------------|
| **Code-change compatible** | Parameters are loaded by **name**; class-structure changes do not break existing model files |
| **Zero external dependencies** | Pure JDK (`java.util.zip` + built-in JSON parsing); no third-party libraries |
| **Hybrid models** | One `.ysd` file can hold neural-network weights (`double[]` blobs) and traditional ML structures (trees, probability tables as JSON) together |
| **Self-describing** | The file carries the model class name, parameter table, and shape info — no external config file needed to understand the structure |

### YSD vs Other Approaches

| Approach | Class rename | Add field | Remove field | File format |
|----------|--------------|-----------|--------------|-------------|
| **Java `Serializable`** | ❌ crashes | ❌ `serialVersionUID` mismatch | ❌ same | opaque binary |
| **Legacy `ISerializableModel` JSON + `@type`** | ❌ `Class.forName` fails | ⚠️ `fromParams` must handle missing keys | ⚠️ same | pure JSON |
| **YSD (recommended)** | ✅ `moduleClass` is informational only | ✅ new parameters keep defaults | ✅ old parameters are ignored | ZIP(JSON + binary) |

---

## Quick Start

Save and reload a YSD archive — one named parameter, one metadata entry. This is the smallest complete program against the persistence API:

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.YsdFormat;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public class YsdQuickStart {
    public static void main(String[] args) throws Exception {
        // Build an archive: one named parameter + one metadata entry
        Map<String, Object> config = new LinkedHashMap<>();
        config.put("lr", 0.001);
        config.put("epoch", 100);

        YsdArchive archive = YsdArchive.create()
                .setModuleClass("my.Experiment")
                .putParam("weights", new double[]{0.1, 0.2, 0.3}, new int[]{3})
                .putMeta("config", config);

        // Save
        YsdFormat.save(archive, Path.of("experiment.ysd"));
        System.out.println("saved: experiment.ysd");

        // Load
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

Measured output:

```text
saved: experiment.ysd
weights[0]=0.1 shape=3 ysd_version=3 module=my.Experiment
config={lr=0.001, epoch=100}
```

### Save & Load ML Classifier

Create classifiers through the `ML` facade — never `new RereXGboost()`.

```java
import com.yishape.lab.math.ml.ISerializableModel;
import com.yishape.lab.math.ml.ML;
import com.yishape.lab.math.ml.clf.IClassifier;
import com.yishape.lab.math.linalg.Linalg;

// === Train and save ===
IClassifier xgb = ML.clf.xGboost();          // facade factory (note the capital G)
xgb.fit(Linalg.matrix(features), labels);
xgb.save("model.ysd");                       // writes YSD format automatically

// === Option 1: reflective construction (suits library-internal classes) ===
ISerializableModel loaded = ISerializableModel.load("model.ysd");
IClassifier restored = (IClassifier) loaded;

// === Option 2: fill an existing instance (recommended; no reflection) ===
IClassifier target = ML.clf.xGboost();
ISerializableModel.load("model.ysd", target);
// target's fields are now populated
```

> **Caution — facade factory and XGBoost round-trip:** the legacy docs wrote `RereXGboost xgb = new RereXGboost();` and `ML.clf.xgboost()`. Both are wrong. `new RereXGboost()` bypasses the facade rule (`ML.clf` factories only); `ML.clf.xgboost()` does not compile — measured (`javac -J-Duser.language=en`): `error: cannot find symbol` / `symbol:   method xgboost()` / `location: variable clf of type ClfWrapper`. The working call is `var xgb = ML.clf.xGboost();` (capital `G`, `ClfWrapper.java:100`); measured stdout: `P_E2_OK xgb=RereXGboost`.
>
> Separately, a full `RereXGboost` save → `ML.clf.loadClassifier` → `predictBatch` round-trip is currently broken: `toParams()`/`fromParams()` never persist the `initialPredictions` field. Measured stdout: `xgb after load: java.lang.NullPointerException: Cannot invoke "com.yishape.lab.math.linalg.IMatrix.get(int, int)" because "this.initialPredictions" is null` (throw site `RereXGboost.predictProbInternal`). Load itself succeeds; only post-load prediction crashes. Working alternatives actually run on the same 8-sample set: `ML.clf.logisticRegression()` → `lr after load preds[0]=neg preds[6]=pos` and `ML.clf.randomForest()` → `rf after load preds[0]=neg preds[6]=pos`. Prefer those classifiers when you need a persisted model that still predicts after reload.

### Save & Load Custom Model

```java
import com.yishape.lab.math.ml.YsdArchive;
import com.yishape.lab.math.ml.ISerializableModel;
import java.util.Map;
import java.util.LinkedHashMap;

public class MyCustomModel implements ISerializableModel {

    private double threshold;
    private double[] weights;

    // --- ISerializableModel implementation ---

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

    // If you have neural network weights, override toYsd to write binary blobs
    @Override
    public YsdArchive toYsd() {
        YsdArchive archive = ISerializableModel.super.toYsd(); // includes toParams() data
        if (weights != null) {
            archive.putParam("weights", weights, new int[]{weights.length});
        }
        return archive;
    }

    @Override
    public void fromYsd(YsdArchive archive) {
        ISerializableModel.super.fromYsd(archive); // restores toParams() data
        double[] loaded = archive.params().get("weights");
        if (loaded != null && loaded.length > 0) {
            this.weights = loaded;
        }
    }
}

// Usage
MyCustomModel model = new MyCustomModel();
model.save("my_model.ysd");

MyCustomModel restored = new MyCustomModel();
ISerializableModel.load("my_model.ysd", restored);
```

---

## File Format Specification

A `.ysd` file is a standard ZIP archive with this layout:

```text
model.ysd
├── ysd.json              <- manifest (required)
├── p/                    <- neural-network weight directory (optional)
│   ├── layer1.weight     <- one file per parameter, little-endian double[] raw binary
│   ├── layer1.bias
│   └── ...
├── serving.properties    <- inference server config (optional)
├── synset.txt            <- class labels (optional)
└── <extra entries>       <- user-defined data (optional)
```

### ysd.json Structure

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

| Field | Type | Required | Description |
|------|------|----------|-------------|
| `ysd_version` | int | yes | Format version. `YsdArchive.YSD_VERSION = 3` is the version currently written |
| `module` | string | recommended | Model class name (**informational only**; never used for reflective construction on load) |
| `created` | string | no | ISO timestamp |
| `parameters` | array | no | Parameter descriptors (name / count / shape / size_bytes); raw data is not included |
| `metadata` | object | no | Extension metadata: hyperparameters, tree structures, inference flags, child-module lists, … |
| `has_serving` | bool | no | Whether `serving.properties` is embedded |
| `has_synset` | bool | no | Whether `synset.txt` is embedded |

Version 3 additionally accepts optional top-level sections written only when set: `identity`, `modelType`, `dataType`, `framework`, `inputs`, `outputs`, `dependencies`, `pipeline`, `capabilities`, `modelCard`, `inputShape`, `outputShape`, `inputType`, `outputType`, `preprocessing`. Older files without these keys load unchanged.

### Binary Weight Format

- Stored in `p/{name}` ZIP entries
- Raw `double[]`, little-endian byte order
- One file per parameter; size = `count × 8` bytes for the default `FLOAT64` path. When `YsdArchive.DataType.FLOAT32` is set, blobs are written as 4-byte floats and size = `count × 4` bytes
- The split design lets loading match by name and skip unneeded parameters

---

## Core API

### ISerializableModel Interface

Top-level interface implemented by every persistable model.

```java
public interface ISerializableModel {

    // === Recommended: YSD API ===

    /** Export to a YsdArchive. Default puts toParams() into metadata["params"]. */
    default YsdArchive toYsd();

    /** Restore from a YsdArchive. Default calls fromParams() with metadata["params"]. */
    default void fromYsd(YsdArchive archive);

    /** Save as a YSD file. */
    default void save(String path);

    // === Loading ===

    /** Load and construct reflectively (needs moduleClass + no-arg constructor). Returns null on failure. */
    static ISerializableModel load(String path);

    /** Load into an existing instance (recommended; no reflection). Throws RuntimeException on failure. */
    static void load(String path, ISerializableModel target);

    // === Legacy JSON parameters (tree structures, hyperparameters, ...) ===

    /** Export a JSON-friendly parameter Map. */
    Map<String, Object> toParams();

    /** Restore from a parameter Map. */
    void fromParams(Map<String, Object> params);

    // === Backward compatibility ===

    /** Load a legacy @type envelope JSON file. Returns null on failure. */
    static ISerializableModel loadLegacyJson(String path);
}
```

**Recommendations**:
- Models with JSON parameters only (XGBoost, RandomForest, …): implement `toParams()` / `fromParams()` only — `toYsd()` / `fromYsd()` already work via defaults
- Models with neural-network weights (MLP, CrossAttention, …): additionally override `toYsd()` / `fromYsd()`, calling `archive.putParam()` / `archive.params().get()`

### YsdArchive — In-Memory Data Container

```java
// Build
YsdArchive archive = YsdArchive.create()
    .setModuleClass("com.example.MyModel");   // class name (informational)
```

| Method | Description |
|--------|-------------|
| `putParam(name, double[] data, int[] shape)` | Add a neural-network weight (f64) |
| `putParamFloat(name, float[] data, int[] shape)` | Add an f32 weight (written as 4-byte floats when `dataType` is `FLOAT32`) |
| `putMeta(key, Object value)` | Add metadata (any `JsonUtil`-serializable type) |
| `setMetadata(Map<String, Object>)` | Replace all metadata |
| `setServingProperties(byte[])` | Set `serving.properties` |
| `setSynset(byte[])` | Set `synset.txt` |
| `putExtra(name, byte[] data)` | Add an arbitrary binary attachment |
| `params()` / `floatParams()` / `shapes()` / `metadata()` | Read data |
| `getMeta(key, Class<T>)` | Type-safe metadata read |
| `getExtra(name)` | Read a binary attachment |
| `ysdVersion()` / `setYsdVersion(int)` | Read/write the format version (default `YSD_VERSION = 3`) |

### YsdFormat — File I/O Engine

```java
// Save
YsdFormat.save(archive, Path.of("model.ysd"));

// Load
YsdArchive loaded = YsdFormat.load(Path.of("model.ysd"));

// Name-matched parameter loading into a target model (the compatibility core)
int count = YsdFormat.loadParams(archive, targetNamedData, targetShapes);

// Quick metadata extraction (parameters not loaded)
String props = YsdFormat.loadServingProperties(Path.of("model.ysd"));
String synset = YsdFormat.loadSynset(Path.of("model.ysd"));
Map<String, int[]> shapes = YsdFormat.extractParamShapes(Path.of("model.ysd"));
```

---

## Compatibility Design

### Name-Based Matching

`YsdFormat.loadParams()` is the foundation of all forward/backward compatibility:

```text
                  archive parameters          model parameters
                  -----------------           -----------------
   name match  -> copy data (or resize)       OK — loaded
   archive only -> skip (old param removed)        -
   model only   -> keep defaults (new param)       -
```

**This means**:
- **Add** a field to the model → the new field keeps its initialized default; old model files still load ✅
- **Remove** a field → old data is ignored; the remaining parameters are unaffected ✅
- **Rename** a parameter → treated as "delete old + add new": no error, but that parameter's value is lost ⚠️
- **Change a parameter's shape** → `loadParams` allocates a new array and replaces the map entry; the caller must sync the resized array back into its `Parameter` object

### Version Compatibility

| Operation | Compatibility strategy |
|-----------|------------------------|
| Migrate from `v0` (legacy JSON + `@type`) | Use `loadLegacyJson()`; subsequent `save()` writes YSD automatically |
| Migrate from Java serialization | One-off `load()` of the old file → `save()` as YSD |
| Future format upgrades | `ysd_version` distinguishes versions; loaders branch on the value. The version currently written is 3 |

---

## Integration with yishape-dl

yishape-dl's `Module` class uses YSD as its native format through `ModuleSerializer` (that project lives in the separate yishape-dl repository):

```java
// In yishape-dl
import com.yishape.lab.dl.nn.Module;
import com.yishape.lab.dl.nn.Linear;
import com.yishape.lab.dl.nn.Sequential;
import com.yishape.lab.dl.nn.activation.Activations;

var model = new Sequential(
    Linear.of(4, 8),
    new Activations.ReLU(),
    Linear.of(8, 2)
);

// Basic save/load
model.save("model.ysd");
Module.load("model.ysd", restoredModel);

// Save with inference metadata (embeds serving.properties + synset.txt)
model.save("model.ysd",
    "translatorFactory=ImageClassificationTranslator\nwidth=224\nheight=224\n",
    "cat\ndog\nbird");

// Inference-optimized save (operator fusion applied on load)
model.saveForInference("model.ysd", servingProps, synset);

// Load as an inference engine via ModelZoo
var inferenceModel = DL.inference.load("model.ysd");
```

yishape-dl's `ModuleSerializer` on save:
1. Extracts all weights via `module.namedParameters()`
2. Writes the weights into `p/{name}` binary blobs
3. The `writeExtraState` mechanism lets subclasses (e.g. `BatchNorm2d`) write extra state
4. `saveForInference()` additionally writes `inferenceOptimized` and `sequentialChildren`

On load, `ModuleSerializer.loadYsd()` syncs resized parameters back into `Parameter` objects after `loadParams`, so lazy-init placeholder parameters receive their weights correctly.

---

## Migration Guide

### From Java Serializable

```java
// Old code (do not use)
// PretrainedImageClassifier implements Serializable  <- removed

// New code
public class PretrainedImageClassifier {
    // Configuration persisted as JSON
    public void dumpConfig() { ... }
    public static PretrainedImageClassifier loadClassifier(String configPath) { ... }

    // Model persisted via ISerializableModel
    private void initClassifier() {
        this.classifier = ML.clf.loadClassifier(path); // uses ISerializableModel internally
    }
}
```

### From Legacy @type JSON

Legacy files remain readable; the next save converts them to YSD automatically:

```java
// Read legacy format
ISerializableModel model = ISerializableModel.loadLegacyJson("old_format.json");

// Write new format
model.save("new_format.ysd");
```

`ClfWrapper.loadClassifier()`, `RegWrapper.loadRegression()`, and `CluWrapper.loadClustering()` already fall back across both formats:

```text
load flow: try YSD -> on failure try legacy JSON -> on failure throw
```

### From Legacy Custom ZIP

> **Caution — removed custom ZIP loaders:** the legacy docs claimed `RereMLP.load()` and `RereCrossAttention.load()` implement a three-level fallback (YSD → legacy custom ZIP `config.json+weights.params` → Java serialization). Measured: both classes are **absent** from yishape-math — `Class.forName("com.yishape.lab.math.ml.RereMLP")` → `java.lang.ClassNotFoundException: com.yishape.lab.math.ml.RereMLP`, `Class.forName("com.yishape.lab.math.ml.RereCrossAttention")` → `java.lang.ClassNotFoundException: com.yishape.lab.math.ml.RereCrossAttention` (`find src -name '*MLP*' -o -name '*CrossAttention*'` is empty). **Do not reference these classes.** Model persistence in this repository goes through `ISerializableModel` (see Quick Start above; the custom-model save/load pair was compiled and run; measured stdout: `threshold=0.7 w0=1.5 w1=-0.5`). DL-module YSD adaptation lives in yishape-dl's `ModuleSerializer` (separate repository).

New saves are always written in YSD format.

---

## Caveats & Best Practices

### Parameter Naming

- `/` in a parameter name is legal, but creates a nested directory structure inside the ZIP (harmless)
- Duplicate names overwrite; prefer unique prefixes (e.g. `encoder.layer0.weight`, `decoder.layer0.weight`)
- Compatibility depends on stable names — **renaming a parameter is equivalent to delete-old + add-new**; the data is lost

### JSON Value Type Fidelity

`JsonUtil` may coerce types during serialization/deserialization:

| Original type | JSON representation | Parsed type |
|---------------|---------------------|-------------|
| `int` | `42` | `Integer(42)` |
| `long` (out of `int` range) | `3000000000` | `Long` |
| `double` | `3.14` | `Double` |
| `String` | `"hello"` | `String` |
| `boolean` | `true` | `Boolean` |
| `double[]` | `[1.0, 2.0]` | `double[]` |
| `int[]` | `[1, 2]` | `double[]` ⚠️ |
| `List<String>` | `["a", "b"]` | `List<String>` |
| `String[]` | `["a", "b"]` | `List<String>` ⚠️ |

Homogeneous `String` arrays stay `List<String>` on purpose (Jackson-default parity for `fromParams`), so `List<String>` round-trips unchanged and a `String[]` you put in also comes back as `List<String>`. A `Long` whose value fits in `int` also parses back as `Integer` (measured `Long(1752345678)` → `Integer`).

On the read side, wide accessors such as `Number.intValue()` / `Number.doubleValue()` paper over these differences.

### Thread Safety

- The read APIs of `YsdFormat` and `YsdArchive` are stateless and naturally thread-safe
- Concurrent writes to the **same file** need external synchronization
- The mutable write APIs of `YsdArchive` (`putParam`, `putMeta`, …) are **not** thread-safe — normally used only within a single save operation

### Large Data

- A single parameter blob is capped at ≈ 2 GB (`int` index limit, with overflow-protection checks)
- Total file size is bounded by the ZIP format and the filesystem
- For very large models prefer the BF16 variant (yishape-dl's `Module.saveBf16()`), which cuts size by 4×

### Error Recovery

> **Caution — missing manifest and garbage files do not throw:** the legacy docs said "missing `ysd.json` → `readYsdJson` throws `RuntimeException`". Neither the method nor the behavior exists. Measured: `YsdFormat.load` on a ZIP that contains only `p/w` (no `ysd.json`) succeeds — stdout `MISSING-MANIFEST ok ysdVersion=3 module=null params=[w]`. Measured: `YsdFormat.load` on a 5-byte non-ZIP file also succeeds without throwing — stdout `CORRUPT ok (no throw)`, yielding an empty archive (the `ZipInputStream` simply sees no entries). There is no `readYsdJson` in `YsdFormat` (the manifest parser is the private `parseManifestInto`). Callers who need a hard failure must check `archive.moduleClass()` / `archive.params()` themselves after load.
>
> Working alternative actually run — defensive check after load:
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
>     // Working alternative to the (nonexistent) readYsdJson hard-fail:
>     // YsdFormat.load never throws on a missing manifest — check the archive after load.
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
> Measured output:
> ```
> MISSING-MANIFEST ok ysdVersion=3 module=null params=[w]
> MISSING-MANIFEST strict: incomplete YSD: moduleClass=null params=[w]
> CORRUPT ok ysdVersion=3 module=null params=[]
> CORRUPT strict: incomplete YSD: moduleClass=null params=[]
> HEALTHY ok ysdVersion=3 module=demo.Model params=[w]
> HEALTHY strict: accept
> ```

- True I/O errors (unwritable target, missing directory) → `IOException` from `YsdFormat.save` / `load`, with the internal exception chain preserved
- Missing parameters → loaded parameters are fine; missing ones keep their defaults
- JSON parse failure of an entry that *is* present but malformed → `JsonUtil.fromJson` throws; callers should catch it

### Security

- YSD loading **never** executes code automatically — `moduleClass` is recorded as metadata only
- `ISerializableModel.load(path)` uses `Class.forName()` reflection; only use it for trusted, library-internal classes
- For YSD files from untrusted sources use `ISerializableModel.load(path, target)` (no reflection)

---

## Related Files

| File | Description |
|------|-------------|
| [`YsdArchive.java`](../../src/main/java/com/yishape/lab/math/ml/YsdArchive.java) | YSD data container |
| [`YsdFormat.java`](../../src/main/java/com/yishape/lab/math/ml/YsdFormat.java) | YSD file read/write engine |
| [`ISerializableModel.java`](../../src/main/java/com/yishape/lab/math/ml/ISerializableModel.java) | Unified model persistence interface |
| [`JsonUtil.java`](../../src/main/java/com/yishape/lab/util/JsonUtil.java) | Built-in JSON parse/serialize |
| yishape-dl: `ModuleSerializer.java` | YSD adapter for DL modules (separate repository) |
| yishape-dl: `ModelZoo.java` | Inference loading (parses YSD + auto-configures Translator; separate repository) |

---

## Version History

| Version | Date | Change |
|---------|------|--------|
| 0.6.0-SNAPSHOT | 2026-07 | Initial YSD protocol: `YsdArchive`, `YsdFormat`, `ISerializableModel` rework. Replaces Java `Serializable` and `@type` JSON. Not yet a released artifact — the project version is `0.6.0-SNAPSHOT`. |

---

## See Also

- [API-Reference.md](API-Reference.md) — public class and method reference for the facade surface
- [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) — design rules behind the facade / interface split
- [HPC-Performance.md](HPC-Performance.md) — native backends, SIMD, and benchmark detail
- [Machine Learning Algorithms](Machine-Learning.md) — `ML.clf` / `ML.reg` factories for the classifiers saved above
- [Statistics Operations](Statistics-Operations.md) — distributions and tests used alongside persisted models
- [DataFrame Operations](DataFrame-Operations.md) — loading the feature matrices passed to `fit`
- [Autodiff Reference](Autodiff-Reference.md) — training loops that consume persisted parameters
