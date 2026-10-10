# 自动微分算子协议

> **同步提示**：本文件为自动生成文件 `docs/en/op_schema.md` 的人工翻译快照。当 `OpRegistry` 变更并重新运行 CodegenTool 后，须同步更新本文件。请勿手工编辑 `docs/en/op_schema.md`——生成内容以 `OpRegistry` 为准。

## 概要

| 指标 | 数值 |
|---|---|
| 算子总数（注册表） | 92 |
| 叶子/常量节点（元数 0） | 2 |
| 可执行算子（元数 ≥ 1） | 90 |
| GPU 支持 | 86 |
| HPC 支持 | 92 |
| 融合基础算子（`{unary}{Reduce}`） | 19 |
| 复合特殊算子 | 6 |

## 算子矩阵

列说明：**元数** = 消费的张量输入数（0 = 叶子/常量，不执行）；**GPU** / **HPC** = 后端实现了该算子；**融合变体** = 派生的 `{unary}{Reduce}` 标签；**参数** = 可选标量参数名。

### Binary

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `add`  | 2 | ✅ | ✅ | — |  | 逐元素加法 |
| `div`  | 2 | ✅ | ✅ | — |  | 逐元素除法 |
| `mul`  | 2 | ✅ | ✅ | `mulMean`, `mulSum` |  | 逐元素乘法 |
| `sub`  | 2 | ✅ | ✅ | — |  | 逐元素减法 |

### Binary scalar

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `addScalar`  | 1 | ✅ | ✅ | — |  | 加标量 |
| `divScalar`  | 1 | ✅ | ✅ | — |  | 除以标量 |
| `mulScalar`  | 1 | ✅ | ✅ | — |  | 乘以标量 |
| `rdivScalar`  | 1 | ✅ | ✅ | — |  | 反向除标量 |
| `rsubScalar`  | 1 | ✅ | ✅ | — |  | 反向减标量 |
| `subScalar`  | 1 | ✅ | ✅ | — |  | 减标量 |

### Unary

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `abs`  | 1 | ✅ | ✅ | `absMean`, `absSum` |  | 绝对值 |
| `neg`  | 1 | ✅ | ✅ | — |  | 取负 |
| `pow`  | 1 | ✅ | ✅ | `powMean`, `powSum` | `exponent` | 幂运算 |
| `reciprocal`  | 1 | — | ✅ | — |  | 倒数（1/x） |
| `sqrt`  | 1 | ✅ | ✅ | — |  | 平方根 |
| `square`  | 1 | ✅ | ✅ | `squareMean`, `squareSum` |  | 平方 |

### Activation

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `clamp`  | 1 | ✅ | ✅ | — |  | 截断 |
| `cos`  | 1 | ✅ | ✅ | `cosMean`, `cosSum` |  | 余弦 |
| `elu`  | 1 | ✅ | ✅ | `eluMean`, `eluSum` | `alpha` | ELU 激活 |
| `exp`  | 1 | ✅ | ✅ | `expMean`, `expSum` |  | 指数 |
| `gelu`  | 1 | ✅ | ✅ | `geluMean`, `geluSum` |  | GELU 激活 |
| `hardtanh`  | 1 | ✅ | ✅ | `hardtanhMean`, `hardtanhSum` |  | HardTanh 激活 |
| `leakyRelu`  | 1 | ✅ | ✅ | `leakyReluMean`, `leakyReluSum` | `alpha` | Leaky ReLU 激活 |
| `log`  | 1 | ✅ | ✅ | `logMean`, `logSum` |  | 自然对数 |
| `logSoftmax`  | 1 | ✅ | ✅ | — |  | 对数 Softmax |
| `mish`  | 1 | ✅ | ✅ | `mishMean`, `mishSum` |  | Mish 激活 |
| `normalize`  | 1 | ✅ | ✅ | — |  | L2 归一化 |
| `relu`  | 1 | ✅ | ✅ | `reluMean`, `reluSum` |  | ReLU 激活 |
| `selu`  | 1 | ✅ | ✅ | `seluMean`, `seluSum` |  | SELU 激活 |
| `sigmoid`  | 1 | ✅ | ✅ | `sigmoidMean`, `sigmoidSum` |  | Sigmoid 激活 |
| `silu`  | 1 | ✅ | ✅ | `siluMean`, `siluSum` |  | SiLU/Swish 激活 |
| `sin`  | 1 | ✅ | ✅ | `sinMean`, `sinSum` |  | 正弦 |
| `softmax`  | 1 | ✅ | ✅ | — |  | Softmax |
| `softplus`  | 1 | ✅ | ✅ | `softplusMean`, `softplusSum` | `beta` | Softplus 激活 |
| `tan`  | 1 | ✅ | ✅ | — |  | 正切 |
| `tanh`  | 1 | ✅ | ✅ | `tanhMean`, `tanhSum` |  | Tanh 激活 |

### Reduce

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `logSumExp`  | 1 | ✅ | ✅ | — |  | 对数指数和 |
| `mean`  | 1 | ✅ | ✅ | — |  | 均值归约 |
| `sum`  | 1 | ✅ | ✅ | — |  | 求和归约 |

### Linalg

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `bmm`  | 2 | — | ✅ | — |  | 批量矩阵乘 |
| `cross`  | 2 | ✅ | ✅ | — |  | 叉积 |
| `dot`  | 2 | ✅ | ✅ | — |  | 点积 |
| `matmul`  | 2 | ✅ | ✅ | — |  | 矩阵乘法 |
| `mmul`  | 2 | ✅ | ✅ | — |  | 矩阵乘（别名） |

### View

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `broadcast`  | 1 | ✅ | ✅ | — |  | 广播 |
| `cat`  | 2 | ✅ | ✅ | — |  | 拼接 |
| `concat`  | 2 | ✅ | ✅ | — |  | 拼接（别名） |
| `contiguous`  | 1 | ✅ | ✅ | — |  | 连续化 |
| `expand`  | 1 | ✅ | ✅ | — |  | 扩展 |
| `flatten`  | 1 | ✅ | ✅ | — |  | 展平 |
| `gather`  | 2 | ✅ | ✅ | — |  | 收集 |
| `gridSample`  | 1 | ✅ | ✅ | — |  | 网格采样 |
| `interpolate`  | 1 | ✅ | ✅ | — |  | 插值 |
| `permute`  | 1 | ✅ | ✅ | — |  | 置换 |
| `reshape`  | 1 | ✅ | ✅ | — |  | 重塑 |
| `resize`  | 1 | ✅ | ✅ | — |  | 缩放 |
| `scatter`  | 2 | — | ✅ | — |  | 散布 |
| `select`  | 2 | ✅ | ✅ | — |  | 选择 |
| `shape`  | 1 | ✅ | ✅ | — |  | 形状 |
| `slice`  | 1 | ✅ | ✅ | — |  | 切片 |
| `split`  | 1 | ✅ | ✅ | — |  | 拆分 |
| `squeeze`  | 1 | ✅ | ✅ | — |  | 压缩维度 |
| `transpose`  | 1 | ✅ | ✅ | — |  | 转置 |
| `unsqueeze`  | 1 | ✅ | ✅ | — |  | 扩展维度 |

### Random

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `dropout`  | 1 | ✅ | ✅ | — |  | 随机失活 |

### Normalization

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `batchNorm`  | 3 | — | ✅ | — |  | 批归一化 1D |
| `batchNorm2d`  | 3 | ✅ | ✅ | — |  | 批归一化 2D |
| `groupNorm`  | 3 | ✅ | ✅ | — |  | 组归一化 |
| `instanceNorm`  | 3 | ✅ | ✅ | — |  | 实例归一化 |
| `layerNorm`  | 3 | ✅ | ✅ | — | `epsilon` | 层归一化 |
| `rmsNorm`  | 2 | ✅ | ✅ | — | `epsilon` | RMS 归一化 |

### Dl

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `adaptiveAvgPool2d`  | 1 | ✅ | ✅ | — |  | 自适应平均池化 2D |
| `avgpool2d`  | 1 | ✅ | ✅ | — |  | 平均池化 2D |
| `conv2d`  | 3 | ✅ | ✅ | — |  | 2D 卷积 |
| `convTranspose2d`  | 3 | ✅ | ✅ | — |  | 2D 转置卷积 |
| `depthwiseConv1d`  | 3 | ✅ | ✅ | — |  | 深度可分离 1D 卷积 |
| `linear`  | 3 | ✅ | ✅ | — |  | 线性（全连接） |
| `lstmStep`  | 5 | ✅ | ✅ | — |  | LSTM 时间步 |
| `maxpool2d`  | 1 | ✅ | ✅ | — |  | 最大池化 2D |

### Attention

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `mha`  | 3 | ✅ | ✅ | — |  | 多头注意力 |
| `scaledDotProductAttention`  | 4 | ✅ | ✅ | — |  | 缩放点积注意力 |

### Ssm

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `selectiveScan`  | 6 | ✅ | ✅ | — |  | 选择性扫描（Mamba SSM） |
| `selectiveScan2`  | 6 | ✅ | ✅ | — |  | 选择性扫描 2（分块） |
| `trapezoidalScan`  | 6 | ✅ | ✅ | — |  | 梯形扫描（Mamba SSM） |

### Embedding

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `embedding`  | 2 | ✅ | ✅ | — |  | 嵌入查找 |

### Loss

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `bceLoss`  | 2 | ✅ | ✅ | — |  | 二元交叉熵损失 |
| `diceLoss`  | 2 | — | ✅ | — |  | Dice 损失 |
| `focalLoss`  | 2 | — | ✅ | — |  | Focal 损失 |
| `softmaxCrossEntropy`  | 2 | ✅ | ✅ | — |  | Softmax 交叉熵损失 |
| `softmaxCrossEntropySparse`  | 2 | ✅ | ✅ | — |  | 稀疏 Softmax 交叉熵损失 |

### Graph

| 标签 | 元数 | GPU | HPC | 融合变体 | 参数 | 描述 |
|---|---:|:---:|:---:|---|---|---|
| `constant` 🍃 | 0 | ✅ | ✅ | — |  | 常量 |
| `leaf` 🍃 | 0 | ✅ | ✅ | — |  | 叶子变量 |

## 融合模式

除基础算子外，另有两类融合算子具备 GPU/HPC 原生实现：

### `{unary}{Reduce}` 模式

任意融合基础一元算子与 `sum` 或 `mean` 组合后，会归约为单个融合节点，其命名由二者拼接而成（例如 `square().sum()` → `squareSum`，`exp().mean()` → `expMean`）。由 `OpRegistry.fuseTag(unary, reduce)` 构建。

融合基础一元算子 (19)：

| 一元标签 | 融合标签 |
|---|---|
| `mul` | `mulMean`, `mulSum` |
| `abs` | `absMean`, `absSum` |
| `square` | `squareMean`, `squareSum` |
| `pow` | `powMean`, `powSum` |
| `exp` | `expMean`, `expSum` |
| `log` | `logMean`, `logSum` |
| `relu` | `reluMean`, `reluSum` |
| `sigmoid` | `sigmoidMean`, `sigmoidSum` |
| `tanh` | `tanhMean`, `tanhSum` |
| `gelu` | `geluMean`, `geluSum` |
| `silu` | `siluMean`, `siluSum` |
| `mish` | `mishMean`, `mishSum` |
| `leakyRelu` | `leakyReluMean`, `leakyReluSum` |
| `elu` | `eluMean`, `eluSum` |
| `selu` | `seluMean`, `seluSum` |
| `softplus` | `softplusMean`, `softplusSum` |
| `hardtanh` | `hardtanhMean`, `hardtanhSum` |
| `sin` | `sinMean`, `sinSum` |
| `cos` | `cosMean`, `cosSum` |

### 复合特殊算子

不遵循 `{unary}{Reduce}` 模式的损失/归约复合算子。它们被排除在 `BASE` 之外，并通过 `FusedTagRegistry.<BACKEND>_COMPOUND` 进入 `SUPPORTED`。

| 标签 | GPU | HPC | 描述 |
|---|:---:|:---:|---|
| `logSumExp` | ✅ | ✅ | 对数指数和 |
| `softmaxCrossEntropy` | ✅ | ✅ | Softmax 交叉熵损失 |
| `softmaxCrossEntropySparse` | ✅ | ✅ | 稀疏 Softmax 交叉熵损失 |
| `bceLoss` | ✅ | ✅ | 二元交叉熵损失 |
| `focalLoss` | — | ✅ | Focal 损失 |
| `diceLoss` | — | ✅ | Dice 损失 |

## 后端覆盖

`SUPPORTED = BASE ∪ <BACKEND>_PATTERN ∪ <BACKEND>_COMPOUND`。`BASE ∩ FUSED = ∅` 按构造成立（复合特殊算子被排除在 BASE 之外）。

| 后端 | BASE 算子 | 模式融合 | 复合特殊 | SUPPORTED 总计 |
|---|---:|---:|---:|---:|
| GPU | 82 | 38 | 4 | 124 |
| HPC | 86 | 38 | 6 | 130 |

---
*由 `com.yishape.lab.math.codegen.DocGenerator` 从 `OpRegistry` 生成（92 个算子）。*
