# 信号处理模块文档

[English](../en/Signal-Processing.md) | **简体中文**

通过 `Signals` 门面完成数字信号处理——信号生成、滤波、分析与变换，
采用工厂模式与策略模式，具备良好的扩展性。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [核心类](#核心类)
- [子包结构](#子包结构)
- [主要功能](#主要功能)
  - [1. 信号生成](#1-信号生成)
  - [2. 信号滤波](#2-信号滤波)
  - [3. 信号分析](#3-信号分析)
  - [4. 信号工具](#4-信号工具)
  - [5. 小波分析](#5-小波分析)
  - [6. 快速傅里叶变换 (FFT)](#6-快速傅里叶变换-fft)
  - [7. 复数运算](#7-复数运算)
  - [8. 扩展性：自定义变换与处理器](#8-扩展性自定义变换与处理器)
- [使用示例](#使用示例)
- [性能特性](#性能特性)
- [注意事项](#注意事项)
- [与Python库功能对照表](#与python库功能对照表)
- [最佳实践](#最佳实践)
- [常见问题](#常见问题)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

YiShape-Math 信号处理模块提供了一套完整的数字信号处理功能，包括信号生成、
滤波、分析、变换等核心操作。该模块采用工厂模式和策略模式设计，具有良好的
扩展性和灵活性。

## 快速上手

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.util.Tuple3;

public class SignalQuickStart {
    public static void main(String[] args) {
        // 1000 采样点，50 Hz 正弦波，1000 Hz 采样率，幅度 2
        IVector<Double> sine = Signals.gen.sineWave(1000, 50.0, 1000.0, 2.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisy = sine.add(noise);

        // 高斯平滑：sigma 1.0（HEAD 上稳定；sigma 参数会被真实使用）
        IVector<Double> filtered = Signals.filt.gaussianFilter(noisy, 1.0);

        // 频谱：频率 / 幅度 / 相位
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrum =
                Signals.analyze.spectrum(filtered, 1000.0);
        System.out.println("滤波后长度: " + filtered.length());
        // 幅度保持在 O(1) 量级——这是稳定性检查（见下方警告）
        System.out.println("滤波后 max|y|: " + filtered.abs().maxValue());
        System.out.println("频谱点数: " + spectrum._2.length());
    }
}
```

> **警告**：本快速上手刻意不使用 `Signals.filt.butterworthLowPass(...)`。
> 该调用在 HEAD 上会发散——对上述 1000 采样点正弦+噪声信号，4 阶、截止 200 Hz、
> fs 1000 Hz 时 6 次噪声抽样得到 max|y| ≈4e307–9e307（其中一次溢出为 Infinity）。
> 发散后的数组长度仍然正确，因此只检查长度会 exit 0 并掩盖失败——这正是示例打印
> `max|y|` 而非只打印长度的原因。`Signals.filt.gaussianFilter(noisy, 1.0)` 在 10 次
> 独立运行中保持 max|y| ≈2.24–2.40。同一输入下
> `Signals.filt.movingAverage(...)`（max|y| ≈2.11–2.17）与
> `Signals.filt.medianFilter(...)`（max|y| ≈2.13–2.29）同样稳定。

## 核心类

### Signals 类

信号处理入口工厂类，提供统一的信号处理接口，封装了信号生成、滤波、分析、
变换等核心功能。功能方法分布在 `gen`、`filt`、`analyze`、`xform`、`plot`
子门面上。

### ISignalProcessor 接口

信号处理器基础接口，定义了一维和二维信号处理的标准接口。

### ISignalFilter 接口

信号滤波器接口，定义滤波器的标准接口和框架。

### ISignalAnalyzer 接口

信号分析器接口，提供频谱分析、功率谱密度、自相关、互相关等功能。

### ISignalGenerator 接口

信号生成器接口，支持各种信号类型的生成。

### ISignalTransform 接口

信号变换接口，定义信号变换的标准接口。

### SignalProcessorFactory 类

信号处理器工厂类，使用单例模式管理所有信号处理器的创建。

### TimeSeriesFiltering 类

时间序列滤波类，提供时间序列数据的滤波功能。

### SignalUtilities 类

信号工具类，提供各种信号处理工具函数，包括窗函数、重采样、信号拼接、
信号检测等。

### WaveletAnalysis 类

小波分析类，提供各种小波变换功能，包括连续小波变换 (CWT)、离散小波变换
(DWT)、小波包变换等。

### RereFFT 类

快速傅里叶变换类，提供 FFT 和 IFFT 功能，以及相关的频谱分析功能。

### Complex 类

复数类，提供复数运算功能，支持各种复数数学操作。

### RereDCT 类

离散余弦变换类，提供各种类型的 DCT 变换，用于信号压缩和频域分析。

### RereHilbert 类

希尔伯特变换类，提供希尔伯特变换和解析信号分析功能。

### SignalPlots 类

信号可视化类，提供信号数据的可视化功能。

## 子包结构

### 1. analysis 包 - 信号分析接口

**功能**：定义信号分析的标准接口和框架。

**核心类**：
- `ISignalAnalyzer<T>` - 信号分析器接口
  - 支持多种分析类型：频谱、功率谱、自相关、互相关、相干性、包络、瞬时频率、
    时频分析等
  - 提供分析参数配置和结果封装
  - 支持批量分析和比较分析

### 2. core 包 - 核心框架

**功能**：提供信号处理的核心框架和基础类。

**核心类**：
- `ISignalProcessor<T>` - 信号处理器基础接口
  - 定义一维和二维信号处理接口
  - 提供参数验证和处理器管理功能
- `AbstractSignalProcessor<T>` - 抽象信号处理器基类
  - 实现模板方法模式，定义标准处理流程
  - 提供预处理、核心处理、后处理的框架
  - 包含输入输出验证和错误处理
- `SignalProcessingException` - 信号处理异常类

### 3. factory 包 - 工厂模式

**功能**：提供信号处理器的创建和管理。

**核心类**：
- `SignalProcessorFactory` - 信号处理器工厂类
  - 使用单例模式管理处理器创建
  - 支持插件式注册新的处理器实现
  - 提供按分类查询处理器功能
  - 支持变换器、滤波器、生成器、分析器的创建

### 4. filter 包 - 滤波器实现

**功能**：提供各种高级滤波器的具体实现。

**核心类**：
- `ISignalFilter<T>` - 信号滤波器接口
  - 定义滤波器类型和实现类型枚举
  - 提供滤波器系数和频率响应计算
  - 支持 FIR 和 IIR 滤波器
- `ChebyshevFilter` - 切比雪夫滤波器实现
  - 支持 I 型和 II 型切比雪夫滤波器
  - 提供低通、高通、带通、带阻滤波
  - 包含滤波器系数计算和频率响应分析
- `EllipticFilter` - 椭圆滤波器实现

### 5. generation 包 - 信号生成接口

**功能**：定义信号生成的标准接口。

**核心类**：
- `ISignalGenerator<T>` - 信号生成器接口
  - 支持多种信号类型：正弦、余弦、方波、三角波、锯齿波、脉冲、调频、噪声等
  - 提供信号参数配置和验证
  - 支持多分量信号生成和噪声添加

### 6. transform 包 - 信号变换实现

**功能**：提供各种信号变换的具体实现。

**核心类**：
- `ISignalTransform<T, R>` - 信号变换接口
  - 定义正向和逆向变换接口
  - 支持一维和二维变换
  - 提供变换核大小和长度支持检查
- `ChirpZTransform` - Chirp-Z 变换实现
  - 高效计算 Z 变换在任意复平面路径上的值
  - 特别适用于高分辨率频谱分析
  - 支持频率范围和对数频率扫描
- `WalshHadamardTransform` - 沃尔什-哈达玛变换
- `ZTransform` - Z 变换实现

## 主要功能

### 1. 信号生成

#### 1.1 基本波形生成

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

// 正弦波
IVector<Double> sineWave = Signals.gen.sineWave(
        1000,      // 信号长度
        50.0,      // 频率 (Hz)
        1000.0,    // 采样率 (Hz)
        1.0,       // 幅度
        0.0        // 相位 (弧度)
);

// 余弦波
IVector<Double> cosineWave = Signals.gen.cosineWave(1000, 50.0, 1000.0, 1.0, 0.0);

// 方波
IVector<Double> squareWave = Signals.gen.squareWave(
        1000,      // 信号长度
        50.0,      // 频率 (Hz)
        1000.0,    // 采样率 (Hz)
        1.0,       // 幅度
        0.5        // 占空比 (0-1)
);

// 三角波
IVector<Double> triangularWave = Signals.gen.triangularWave(
        1000, 50.0, 1000.0, 1.0, 0.5   // 0.5 为对称三角波
);

// 锯齿波
IVector<Double> sawtoothWave = Signals.gen.sawtoothWave(1000, 50.0, 1000.0, 1.0);
```

使用工厂模式创建信号生成器：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.math.signal.generation.ISignalGenerator;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalType;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalParameters;

// 内置生成器名称："sine"（正弦）、"cosine"（余弦）、"square"（方波）、
// "triangle"（三角波）、"sawtooth"（锯齿波）、"noise"（噪声）、
// "chirp"（调频）、"pulse"（脉冲）、"signal"（通用）
try {
    SignalProcessorFactory factory = SignalProcessorFactory.getInstance();

    ISignalGenerator<Double> sineGenerator = factory.createGenerator("sine");
    ISignalGenerator<Double> squareGenerator = factory.createGenerator("square");
    ISignalGenerator<Double> noiseGenerator = factory.createGenerator("noise");

    // 参数化生成
    SignalParameters params = new SignalParameters()
            .amplitude(1.0)
            .frequency(50.0)
            .phase(0.0)
            .samplingRate(1000.0)
            .dutyCycle(0.5);

    IVector<Double> sineSignal = sineGenerator.generate(SignalType.SINE, 1000, params);
    IVector<Double> squareSignal = squareGenerator.generate(SignalType.SQUARE, 1000, params);
    IVector<Double> noiseSignal = noiseGenerator.generate(SignalType.WHITE_NOISE, 1000, params);

    System.out.println("工厂创建生成器成功");
    System.out.println("正弦波信号长度: " + sineSignal.length());
    System.out.println("方波信号长度: " + squareSignal.length());
    System.out.println("噪声信号长度: " + noiseSignal.length());
} catch (Exception e) {
    System.err.println("工厂创建生成器失败: " + e.getMessage());
}
```

生成器链模式构造复合信号：

```java
import java.util.ArrayList;
import java.util.List;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.math.signal.generation.ISignalGenerator;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalType;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalParameters;

class SignalGeneratorChain {
    private final List<ISignalGenerator<Double>> generators;

    public SignalGeneratorChain() {
        this.generators = new ArrayList<>();
    }

    public SignalGeneratorChain addGenerator(ISignalGenerator<Double> generator) {
        generators.add(generator);
        return this;
    }

    public IVector<Double> generateComposite(SignalType[] types, int length, SignalParameters[] params)
            throws SignalProcessingException {
        if (types.length != generators.size() || types.length != params.length) {
            throw new IllegalArgumentException("类型、生成器和参数数量必须匹配");
        }
        IVector<Double> result = Linalg.zeros(length);
        for (int i = 0; i < types.length; i++) {
            IVector<Double> component = generators.get(i).generate(types[i], length, params[i]);
            result = result.add(component);
        }
        return result;
    }
}
```

```java
SignalProcessorFactory factory = SignalProcessorFactory.getInstance();

SignalGeneratorChain chain = new SignalGeneratorChain()
        .addGenerator(factory.createGenerator("sine"))
        .addGenerator(factory.createGenerator("square"))
        .addGenerator(factory.createGenerator("noise"));

SignalType[] types = {SignalType.SINE, SignalType.SQUARE, SignalType.WHITE_NOISE};
SignalParameters[] paramArray = {
        new SignalParameters().frequency(10.0).amplitude(1.0).samplingRate(1000.0),
        new SignalParameters().frequency(50.0).amplitude(0.5).samplingRate(1000.0),
        new SignalParameters().noiseVariance(0.1).samplingRate(1000.0)
};

IVector<Double> compositeSignal = chain.generateComposite(types, 1000, paramArray);
System.out.println("复合信号长度: " + compositeSignal.length());
```

#### 1.2 噪声信号生成

```java
// 白噪声
IVector<Double> whiteNoise = Signals.gen.whiteNoise(
    1000,      // 信号长度
    0.1        // 噪声功率
);

// 粉红噪声
IVector<Double> pinkNoise = Signals.gen.pinkNoise(
    1000,      // 信号长度
    0.1        // 噪声功率
);
```

#### 1.3 复合信号生成

```java
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.generation.ISignalGenerator;

// 复合信号（多个正弦波叠加）
ISignalGenerator.SignalType[] signalTypes = {
    ISignalGenerator.SignalType.SINE,
    ISignalGenerator.SignalType.SINE,
    ISignalGenerator.SignalType.SINE
};

ISignalGenerator.SignalParameters[] parameters = {
    new ISignalGenerator.SignalParameters().frequency(10.0).amplitude(1.0).samplingRate(1000.0),
    new ISignalGenerator.SignalParameters().frequency(50.0).amplitude(0.5).samplingRate(1000.0),
    new ISignalGenerator.SignalParameters().frequency(100.0).amplitude(0.3).samplingRate(1000.0)
};

IVector<Double> compositeSignal = Signals.gen.compositeSignal(signalTypes, 1000, parameters);

// 添加噪声
IVector<Double> noisySignal = Signals.gen.addNoise(
    compositeSignal,
    ISignalGenerator.SignalType.WHITE_NOISE,
    new ISignalGenerator.SignalParameters().noiseVariance(0.1).samplingRate(1000.0)
);
```

#### 1.4 特殊信号生成

```java
// 阶跃信号
IVector<Double> stepSignal = Signals.gen.stepSignal(1000, 1.0, 0.5, 1000.0);

// 单位阶跃信号
IVector<Double> unitStep = Signals.gen.unitStep(1000, 0.5, 1000.0);

// 脉冲信号
IVector<Double> pulseSignal = Signals.gen.pulseSignal(1000, 1.0, 10, 10.0, 1000.0);

// 单位脉冲信号
IVector<Double> unitImpulse = Signals.gen.unitImpulse(1000, 500);

// 线性调频信号
IVector<Double> chirpSignal = Signals.gen.chirpSignal(1000, 10.0, 100.0, 1000.0, 1.0);

// 狄拉克 δ 函数
IVector<Double> diracDelta = Signals.gen.diracDelta(1000, 100, 1.0);
```

### 2. 信号滤波

#### 算法原理

滤波的本质是**对信号每个时刻的值进行加权平均**，权重由滤波器类型决定。

**时域视角**：
- 移动平均：窗口内 N 个点取算术平均，等权重
- 高斯滤波：窗口内按高斯分布加权（中间点权重大，两边小）
- 中值滤波：取窗口内排序后的中值，**对脉冲噪声（尖刺）鲁棒**

**频域视角**：
滤波器让某些频率通过（通带），阻止另一些（阻带）：
- **低通**：保留低频，去高频（平滑、去噪）
- **高通**：保留高频，去低频（去基线漂移、边缘检测）
- **带通**：只保留某一频段（提取特定信号成分）
- **带阻**：去除某一频段（去除工频干扰 50/60 Hz）

**滤波器阶数的含义**：阶数越高，通带与阻带之间的过渡越陡峭（越接近理想滤波器），
但计算量越大，数值稳定性可能下降。Butterworth 滤波器在通带内最平坦（无纹波）。

**选型建议**：

| 需求 | 推荐滤波器 |
|------|----------|
| 一般去噪、平滑 | 移动平均或高斯滤波 |
| 去除脉冲噪声 | 中值滤波 |
| 保留边缘同时去噪 | 高斯滤波（优于移动平均）|
| 提取特定频段 | Butterworth 带通/带阻（见警告） |
| 去除基线漂移 | Butterworth 高通（见警告） |
| 跟踪时变信号最优估计 | 卡尔曼滤波 |

> **警告**：上表 Butterworth 两行指向的是 HEAD 上已损坏的 API 族。
> `Signals.filt.bandPass(...)` 总是抛出 `RuntimeException: Failed to apply
> bandpass filter`（`FiltWrapper.bandPass` → `BandpassFilter` 无法计算滤波器
> 系数；截止频率参数在工厂侧也会被丢弃）。
> `Signals.filt.bandStop(...)` 能运行但并非带阻——对单位幅度单音信号，
> 名义阻带内的 80 Hz 单音 RMS 仅从 0.707 降到 0.618，而通带 200 Hz 单音却
> 降到 0.230。
> `Signals.filt.butterworthHighPass(...)` 对截止频率不稳定（截止 10 Hz / 2 阶 /
> fs 1000 时有限，但截止 20 Hz 时发散：max|y| ≈5e2–5e3，截止 50 Hz 时
> max|y| ≈4e29–1e30，8 次噪声抽样）。
> HEAD 上需要选频时，建议先用 `Signals.filt.gaussianFilter(...)` /
> `Signals.filt.movingAverage(...)` 平滑，再用 `Signals.analyze.spectrum(...)`
> 观察；这两者实测稳定（max|y| ≈2.24–2.40 与 ≈2.11–2.17）。

#### 2.1 基础滤波方法

```java
import com.yishape.lab.math.signal.Signals;

// 移动平均滤波
IVector<Double> filtered = Signals.filt.movingAverage(signal, 5);

// 中值滤波
IVector<Double> medianFiltered = Signals.filt.medianFilter(signal, 5);

// 高斯滤波
IVector<Double> gaussianFiltered = Signals.filt.gaussianFilter(signal, 1.0);
```

#### 选型指南

| 需求 | 推荐滤波器 | 关键参数 |
|------|----------|---------|
| 一般去噪、平滑 | 移动平均 | 窗口大小（越大越平滑）|
| 去除脉冲噪声（尖刺）| 中值滤波 | 窗口大小 |
| 保留边缘同时去噪 | 高斯滤波 | σ 值（越大越平滑）|
| 提取低频（去高频）| Butterworth 低通（不稳定——见警告） | `cutoffFreq`, `order` |
| 提取高频（去低频/基线漂移）| Butterworth 高通（截止频率不稳定——见警告） | `cutoffFreq`, `order` |
| 只保留某频段 | Butterworth 带通（已损坏——见警告） | `lowFreq`, `highFreq`, `order` |
| 去除工频干扰 50/60 Hz | Butterworth 带阻（并非真正带阻——见警告） | `lowFreq`, `highFreq`, `order` |
| 跟踪动态系统最优估计 | 卡尔曼滤波 | `processNoise`, `measurementNoise` |

> **警告**：上表四行 Butterworth 仅是 API 形态参考，不是可运行的推荐。
> `FiltWrapper.butterworthLowPass`（→ `ButterworthFilter` 低通）对几乎所有测试
> 截止频率都会发散——本次实测 4 阶 / 截止 200 Hz / fs 1000 Hz 得到 max|y|
> ≈4e307–9e307（6 次噪声抽样），批量探测在 1–4 阶下记录到截止 10 时
> ≈1e17–1e26、截止 100 时 ≈1e191–4e292。`FiltWrapper.butterworthHighPass`
> 仅在 fs 1000 / 2 阶 / 截止 10 Hz 附近稳定（max|y| ≈2.65–3.24，6 次抽样），
> 更高截止频率会发散。`FiltWrapper.bandPass` 总是抛异常；
> `FiltWrapper.bandStop` 会丢弃调参参数，且不衰减名义阻带。
> 实测可运行的替代（对 1000 采样点正弦+噪声信号，编译自 `target/classes`）：
> `Signals.filt.gaussianFilter(signal, 1.0)` → max|y| ≈2.24–2.40，
> `Signals.filt.movingAverage(signal, 5)` → ≈2.11–2.17，
> `Signals.filt.medianFilter(signal, 5)` → ≈2.13–2.29。

**参数快速参考**：
- 截止频率 `cutoffFreq`：通常取信号最高频率的 1.2~2 倍
- 采样率 `samplingRate`：必须 > 2× 信号最高频率（Nyquist）
- 阶数 `order`：越高越陡峭，但计算量越大、稳定性越差（通常 2~6）

#### 2.2 频域滤波方法

> **警告**：下面四个调用仅展示 API 形态——在 HEAD 上不要当作可运行的配方。
> 对 1000 采样点正弦+白噪声信号、基于 `target/classes` 实测：
> `Signals.filt.butterworthLowPass(signal, 200.0, 1000.0, 4)` 发散
> （6 次噪声抽样 max|y| ≈4e307–9e307，其中一次溢出为 Infinity；1–4 阶批量
> 探测记录到截止 10 时 ≈1e17–1e26、截止 100 时 ≈1e191–4e292——
> `FiltWrapper.butterworthLowPass` → `ButterworthFilter` 低通）。
> `Signals.filt.butterworthHighPass(signal, 10.0, 1000.0, 2)` 在截止 10 Hz 附近
> 有限（6 次抽样 max|y| ≈2.65–3.24），但截止 20 Hz 时发散（≈5e2–5e3）、
> 50 Hz 时发散（8 次抽样 ≈4e29–1e30）——`FiltWrapper.butterworthHighPass`。
> `Signals.filt.bandPass(...)` 总是抛出 `RuntimeException: Failed to apply
> bandpass filter`（`FiltWrapper.bandPass` 经工厂构造截止频率为 nyquist 的
> Butterworth，无法计算系数）。
> `Signals.filt.bandStop(...)` 能运行但并非带阻（`FiltWrapper.bandStop` 丢弃
> 其参数；单音测试：80 Hz 阻带单音 RMS 0.707 → 0.618，200 Hz 通带单音
> → 0.230）。
> 同一输入上实测稳定的替代：
> `Signals.filt.gaussianFilter(signal, 1.0)`（max|y| ≈2.24–2.40）、
> `Signals.filt.movingAverage(signal, 5)`（≈2.11–2.17）、
> `Signals.filt.medianFilter(signal, 5)`（≈2.13–2.29）。

```java
// 巴特沃斯低通滤波
// HEAD 上会发散——仅 API 形态；请改用 gaussianFilter / movingAverage
IVector<Double> lowPassFiltered = Signals.filt.butterworthLowPass(
    signal, 50.0, 1000.0, 1   // 信号, 截止频率, 采样率, 阶数
);

// 巴特沃斯高通滤波
// HEAD 上截止频率不稳定——仅在截止 10 Hz / 2 阶 / fs 1000 附近有限
IVector<Double> highPassFiltered = Signals.filt.butterworthHighPass(
    signal, 10.0, 1000.0, 1
);

// 带通滤波
// HEAD 上总是抛异常——BandpassFilter 无法计算系数
IVector<Double> bandPassFiltered = Signals.filt.bandPass(
    signal, 10.0, 50.0, 1000.0, 1   // 信号, 低截止频率, 高截止频率, 采样率, 阶数
);

// 带阻滤波
// HEAD 上能运行但并非带阻——调参参数被丢弃，阻带不被衰减
IVector<Double> bandStopFiltered = Signals.filt.bandStop(
    signal, 45.0, 55.0, 1000.0, 1   // 信号, 低截止频率, 高截止频率, 采样率, 阶数
);
```

#### 2.3 滤波器功能

```java
// 卡尔曼滤波
IVector<Double> kalmanFiltered = Signals.filt.kalmanFilter(
    signal, 1.0, 1.0   // 信号, 过程噪声方差, 测量噪声方差
);

// 维纳滤波
IVector<Double> wienerFiltered = Signals.filt.wienerFilter(
    signal, 1.0, 0.1, 10   // 信号, 信号功率, 噪声功率, 滤波器长度
);
```

使用高级滤波器接口：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.filter.ChebyshevFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter.FilterType;
import com.yishape.lab.math.signal.filter.ISignalFilter.FilterImplementation;

try {
    ChebyshevFilter chebyshevFilter = new ChebyshevFilter(
        ChebyshevFilter.ChebyshevType.TYPE_I,   // I 型切比雪夫滤波器
        4,                                      // 滤波器阶数
        50.0,                                   // 截止频率
        1000.0,                                 // 采样率
        0.5                                     // 波纹参数 (dB)
    );

    // 应用滤波器
    IVector<Double> chebyshevFiltered = chebyshevFilter.filter(signal);

    // 获取滤波器信息
    System.out.println("滤波器类型: " + chebyshevFilter.getFilterType());
    System.out.println("实现类型: " + chebyshevFilter.getImplementationType());
    System.out.println("滤波器阶数: " + chebyshevFilter.getOrder());
    System.out.println("截止频率: " + chebyshevFilter.getCutoffFrequencies()[0]);

    // 计算频率响应
    double[] frequencies = {10.0, 25.0, 50.0, 75.0, 100.0};
    ISignalFilter.FrequencyResponse response = chebyshevFilter.getFrequencyResponse(frequencies);

    System.out.println("频率响应:");
    for (int i = 0; i < frequencies.length; i++) {
        System.out.printf("频率: %.1f Hz, 幅度: %.3f, 相位: %.3f rad%n",
            frequencies[i], response.getMagnitude()[i], response.getPhase()[i]);
    }
} catch (Exception e) {
    System.err.println("滤波器创建失败: " + e.getMessage());
}
```

通过工厂创建滤波器：

```java
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.math.signal.filter.ChebyshevFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;

try {
    SignalProcessorFactory factory = SignalProcessorFactory.getInstance();

    // 注册切比雪夫滤波器（内置名 "chebyshev" 已注册）
    factory.registerProcessor("chebyshev", ChebyshevFilter.class,
        SignalProcessorFactory.ProcessorCategory.FILTER,
        "Chebyshev Filter", "1.0.0");

    ISignalFilter<Double> filter = factory.createFilter("chebyshev");
    IVector<Double> filteredSignal = filter.filter(signal);
} catch (Exception e) {
    System.err.println("工厂创建滤波器失败: " + e.getMessage());
}
```

### 3. 信号分析

#### 3.1 频谱分析

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.util.Tuple3;

// 功率谱密度 (PSD)
Tuple2<IVector<Double>, IVector<Double>> psdResult = Signals.analyze.powerSpectralDensity(
    signal, 256, 0.5, 1000.0   // 信号, 窗大小, 重叠比例, 采样率
);
IVector<Double> frequencies = psdResult._1;
IVector<Double> psd = psdResult._2;

// 信号频谱
Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
    Signals.analyze.spectrum(signal, 1000.0);
IVector<Double> freq = spectrumResult._1;
IVector<Double> magnitude = spectrumResult._2;
IVector<Double> phase = spectrumResult._3;

// 短时傅里叶变换 (STFT)
IMatrix<Double> stft = Signals.analyze.shortTimeFourierTransform(
    signal, 256, 64, SignalUtilities.WindowType.HANNING
);
```

#### 3.1.1 频谱图

```java
// 幅度频谱图
IMatrix<Double> spec = Signals.analyze.spectrogram(
    signal, 256, 128, SignalUtilities.WindowType.HANNING
);

// 功率频谱图
IMatrix<Double> pSpec = Signals.analyze.powerSpectrogram(
    signal, 256, 128, SignalUtilities.WindowType.HAMMING
);

// 对数频谱图 (dB)
IMatrix<Double> logSpec = Signals.analyze.logSpectrogram(
    signal, 256, 128, SignalUtilities.WindowType.BLACKMAN, -120.0
);
```

#### 3.1.2 Wigner-Ville 分布

```java
// Wigner-Ville 分布（默认最大频率 bins）
IMatrix<Double> wvd = Signals.analyze.wignerVilleDistribution(signal);

// 指定频率分辨率
IMatrix<Double> wvdCustom = Signals.analyze.wignerVilleDistribution(signal, 128);
```

Wigner-Ville 分布提供最高的时频分辨率，但存在交叉项干扰。对于多分量信号，
推荐使用 Cohen 类分布抑制交叉项。

#### 3.1.3 Cohen 类时频分布

```java
// Choi-Williams 分布（指数核，抑制交叉项）
IMatrix<Double> cw = Signals.analyze.choiWilliams(signal, 1.0);  // sigma 控制平滑程度

// Born-Jordan 分布（sinc 核）
IMatrix<Double> bj = Signals.analyze.bornJordan(signal);

// Margenau-Hill 分布（cos 核）
IMatrix<Double> mh = Signals.analyze.margenauHill(signal);

// 伪 Wigner-Ville 分布（时域加窗）
IMatrix<Double> pwvd = Signals.analyze.pseudoWignerVille(signal, 32);  // 平滑窗口大小

// 通用 Cohen 类框架
IMatrix<Double> custom = Signals.analyze.cohenClass(signal, kernel, maxLag);

// 获取幅度谱（复数矩阵 → 幅度）
IMatrix<Double> mag = CohenClassDistribution.magnitude(tfMatrix);
```

**核函数选择指南**：

| 分布 | 核函数 | 特点 |
|------|--------|------|
| Wigner-Ville | 1 (无核) | 最高分辨率，交叉项严重 |
| Choi-Williams | exp(-(ξτ)²/σ) | 指数抑制交叉项，σ 越大抑制越弱（越接近 WVD），σ 越小抑制越强 |
| Born-Jordan | sinc(ξτ) | 中等平滑，保留自项 |
| Margenau-Hill | cos(ξτ/2) | Rihaczek 分布的实部 |
| Pseudo WVD | 时域窗函数 | 频域平滑，结构简单 |

#### 3.2 相关分析

```java
// 自相关函数
IVector<Double> autocorr = Signals.analyze.autocorrelation(signal);

// 互相关函数
IVector<Double> crossCorr = Signals.analyze.crossCorrelation(signal1, signal2);

// 带最大滞后的互相关函数
IVector<Double> crossCorrLimited = Signals.analyze.crossCorrelation(signal1, signal2, 100);
```

#### 3.3 信噪比分析

```java
// 信噪比 (SNR)
double snr = Signals.analyze.signalToNoiseRatio(originalSignal, noiseSignal);

// 峰值信噪比 (PSNR)
double psnr = Signals.analyze.peakSignalToNoiseRatio(originalSignal, reconstructedSignal);
```

使用信号分析器接口的高级分析：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.AnalyzeWrapper;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.analysis.ISignalAnalyzer;
import com.yishape.lab.math.signal.analysis.ISignalAnalyzer.AnalysisType;
import com.yishape.lab.math.signal.analysis.ISignalAnalyzer.AnalysisParameters;
import com.yishape.lab.math.signal.analysis.ISignalAnalyzer.AnalysisResult;
import com.yishape.lab.math.signal.core.ISignalProcessor;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.util.Tuple3;

// 自定义信号分析器
ISignalAnalyzer<Double> analyzer = new ISignalAnalyzer<Double>() {
    @Override
    public <R> AnalysisResult<R> analyze(IVector<Double> signal, AnalysisType analysisType, AnalysisParameters parameters) {
        switch (analysisType) {
            case SPECTRUM:
                Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
                        Signals.analyze.spectrum(signal, parameters.getSamplingRate());
                return new AnalysisResult<>(analysisType, (R) spectrumResult,
                        new String[]{"frequencies", "magnitude", "phase"},
                        "Signal spectrum analysis", parameters.getConfidenceLevel());

            case POWER_SPECTRUM:
                Tuple2<IVector<Double>, IVector<Double>> psdResult =
                        Signals.analyze.powerSpectralDensity(signal, parameters.getWindowSize(),
                                parameters.getOverlap(), parameters.getSamplingRate());
                return new AnalysisResult<>(analysisType, (R) psdResult,
                        new String[]{"frequencies", "psd"},
                        "Power spectral density analysis", parameters.getConfidenceLevel());

            case AUTOCORRELATION:
                IVector<Double> autocorr = Signals.analyze.autocorrelation(signal);
                return new AnalysisResult<>(analysisType, (R) autocorr,
                        new String[]{"autocorrelation"},
                        "Autocorrelation analysis", parameters.getConfidenceLevel());

            case SNR:
                // 本接口只收到一条信号、没有噪声向量，故使用单向量 FFT 噪底启发式。
                // 双参数形式 Signals.analyze.signalToNoiseRatio(signal, noise) 会真实
                // 使用 noise 参数，计算 10*log10(mean(signal²)/mean(noise²))。
                double snr = AnalyzeWrapper.signalToNoiseRatio(signal);
                return new AnalysisResult<>(analysisType, (R) Double.valueOf(snr),
                        new String[]{"snr"},
                        "Signal-to-noise ratio analysis", parameters.getConfidenceLevel());

            default:
                throw new UnsupportedOperationException("Unsupported analysis type: " + analysisType);
        }
    }

    @Override
    public AnalysisResult<?>[] batchAnalyze(IVector<Double> signal, AnalysisType[] analysisTypes, AnalysisParameters parameters) {
        AnalysisResult<?>[] results = new AnalysisResult[analysisTypes.length];
        for (int i = 0; i < analysisTypes.length; i++) {
            results[i] = analyze(signal, analysisTypes[i], parameters);
        }
        return results;
    }

    @Override
    public <R> AnalysisResult<R> compareAnalyze(IVector<Double> signal1, IVector<Double> signal2, AnalysisType analysisType, AnalysisParameters parameters) {
        // 单信号接口：两侧各自使用 FFT 噪底启发式。
        // （双参数 signalToNoiseRatio(signal, noise) 确实会使用 noise；
        // 若把信号自身当作噪声传入，SNR 恒为 0 dB。）
        double snr1 = AnalyzeWrapper.signalToNoiseRatio(signal1);
        double snr2 = AnalyzeWrapper.signalToNoiseRatio(signal2);
        double snrDiff = snr1 - snr2;

        return new AnalysisResult<>(analysisType, (R) Double.valueOf(snrDiff),
                new String[]{"snr_difference"},
                "SNR comparison analysis", parameters.getConfidenceLevel());
    }

    @Override
    public AnalysisType[] getSupportedAnalysisTypes() {
        return new AnalysisType[]{AnalysisType.SPECTRUM, AnalysisType.POWER_SPECTRUM,
                AnalysisType.AUTOCORRELATION, AnalysisType.SNR};
    }

    @Override
    public boolean validateParameters(AnalysisType analysisType, AnalysisParameters parameters) {
        return parameters.getSamplingRate() > 0 && parameters.getWindowSize() > 0;
    }

    @Override
    public AnalysisParameters getRecommendedParameters(IVector<Double> signal, AnalysisType analysisType) {
        AnalysisParameters params = new AnalysisParameters();
        params.samplingRate(1000.0)
                .windowSize(Math.min(256, signal.length() / 4))
                .overlap(0.5)
                .confidenceLevel(0.95);
        return params;
    }

    @Override
    public boolean validateInput(IVector<Double> input) {
        return input != null && input.length() > 0;
    }

    @Override
    public String getName() {
        return "Custom Signal Analyzer";
    }

    @Override
    public ISignalProcessor<Double> clone() {
        return this; // 简化：共享此实例
    }
};
```

```java
AnalysisParameters analysisParams = new AnalysisParameters()
        .samplingRate(1000.0)
        .windowSize(256)
        .overlap(0.5)
        .confidenceLevel(0.95);

// 单个分析
AnalysisResult<Tuple3<IVector<Double>, IVector<Double>, IVector<Double>>> spectrumResult =
        analyzer.analyze(signal, AnalysisType.SPECTRUM, analysisParams);

// 批量分析
AnalysisType[] analysisTypes = {AnalysisType.SPECTRUM, AnalysisType.POWER_SPECTRUM, AnalysisType.SNR};
AnalysisResult<?>[] batchResults = analyzer.batchAnalyze(signal, analysisTypes, analysisParams);

// 比较分析
AnalysisResult<Double> comparisonResult = analyzer.compareAnalyze(signal1, signal2, AnalysisType.SNR, analysisParams);
```

### 4. 信号工具

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.SignalUtilities;

// 窗函数
IVector<Double> hanningWindow = SignalUtilities.window(256, SignalUtilities.WindowType.HANNING);
IVector<Double> hammingWindow = SignalUtilities.window(256, SignalUtilities.WindowType.HAMMING);
IVector<Double> blackmanWindow = SignalUtilities.window(256, SignalUtilities.WindowType.BLACKMAN);
IVector<Double> kaiserWindow = SignalUtilities.window(256, SignalUtilities.WindowType.KAISER, 5.0);

// 重采样
IVector<Double> resampled = SignalUtilities.resample(signal, 2000);

// 信号拼接
IVector<Double> concatenated = SignalUtilities.concatenate(signal1, signal2);

// 信号分段
IVector<Double>[] segments = SignalUtilities.segment(signal, 256, 128);

// 峰值检测
int[] peaks = SignalUtilities.detectPeaks(signal, 0.5, 10);

// 过零检测
int[] zeroCrossings = SignalUtilities.detectZeroCrossings(signal);

// 变点检测
int[] changePoints = SignalUtilities.detectChangePoints(signal, 50, 0.1);

// 归一化
IVector<Double> normalized = SignalUtilities.normalize(signal, -1.0, 1.0);

// 去趋势
IVector<Double> detrended = SignalUtilities.detrend(signal);

// 平滑
IVector<Double> smoothed = SignalUtilities.smooth(signal, 5);
```

### 5. 小波分析

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

// 离散小波变换 (DWT)
WaveletCoefficients dwtCoeffs = WaveletAnalysis.discreteWaveletTransform(
    signal, WaveletType.DAUBECHIES, 3, 4.0
);

// 逆 DWT
IVector<Double> reconstructed = WaveletAnalysis.inverseDiscreteWaveletTransform(
    dwtCoeffs, WaveletType.DAUBECHIES, 4.0
);

// 连续小波变换 (CWT)
IVector<Double> scales = Linalg.linspace(1.0, 50.0, 20);   // 尺度向量
IMatrix<Double> cwtResult = WaveletAnalysis.continuousWaveletTransform(
    signal, WaveletType.MORLET, scales, 1.0
);

// 小波去噪
IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
    signal, WaveletType.DAUBECHIES, 3, 0.1, 4.0
);

// 小波压缩
IVector<Double> compressed = WaveletAnalysis.waveletCompression(
    signal, WaveletType.DAUBECHIES, 3, 0.5, 4.0
);

// 小波能量分析
IVector<Double> energies = WaveletAnalysis.waveletEnergyAnalysis(dwtCoeffs);

// 小波特征提取
IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(dwtCoeffs);
```

小波包变换：

```java
WaveletAnalysis.WaveletPacketTree packetTree = WaveletAnalysis.waveletPacketTransform(
    signal, WaveletType.DAUBECHIES, 3, 4.0
);
```

小波选型参考：

| 小波类型 | 特点 | 典型用途 |
|--------------|-----------------|-------------|
| `HAAR` | 最简单，不连续 | 阶跃类信号 |
| `DAUBECHIES` | 紧支撑，光滑度可调 | 通用，突变信号 |
| `COIFLETS` | 近似对称 | 保持相位的分析 |
| `BIORTHOGONAL` | 线性相位，完全重构 | 压缩、去噪 |
| `MORLET` | 良好的时频局部化 | 振荡信号 |
| `MEXICAN_HAT` | 高斯函数二阶导 | 边缘/奇异性检测 |
| `GAUSSIAN` | 高斯窗 | 时域局部化 |

### 6. 快速傅里叶变换 (FFT)

#### 算法原理

FFT（快速傅里叶变换）是离散傅里叶变换（DFT）的加速算法，将 O(n²) 的复杂度
降到 O(n log n)。

**DFT 的核心思想**：任何周期信号都可以表示为一系列正弦和余弦波的叠加。DFT
把时域信号转换为频域，得到每个频率成分的幅度和相位。

**为什么 FFT 输出不对称？**

FFT 输出的是复数频谱，通常包含正频率和负频率两部分（共轭对称）。对于实数
输入信号，正负频率的幅度互为镜像，相位互为相反数。直观上：一个实数正弦波
`sin(2πft)` 只对应频谱上频率 f 和 -f 两个冲激，而不是一个。这是数学上正交
基变换的必然结果，**不是 bug**。

实际应用中只取前半部分（N/2 个频率点）即可：
- 第 0 点：直流分量（DC，偏置）
- 第 1 ~ N/2-1 点：正频率部分
- 第 N/2 点：Nyquist 频率（采样率的 1/2）

**幅度谱的物理含义**：第 k 点对应的频率 = `k × Fs / N`，其中 Fs 是采样率，
N 是信号长度。

**使用建议**：

| 场景 | 建议 |
|------|------|
| 只想看正频率幅度 | 取前半段 `spectrum[0:length/2]` |
| 信号有直流偏移（均值不为0）| 先去均值：`signal = signal - signal.mean()` |
| 频谱分辨率不够 | 增加信号长度（补零不能提高真实分辨率，只能插值）|
| 分析非平稳信号 | 用短时傅里叶变换（STFT）或小波分析 |

#### 6.1 基本 FFT 操作

> **关于 `Complex`**：库中有两个 `Complex` 类。`RereFFT` 与 `ChirpZTransform` 的类型
> 基于已弃用的 `com.yishape.lab.math.signal.core.Complex`，因此 FFT 与 Chirp-Z 示例
> 必须使用它。第 7 节使用未弃用的 `com.yishape.lab.math.core.Complex`。请勿在同一
> 程序中混用两者。

```java
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.core.RereFFT;

// 将实数信号转换为复数数组
Complex[] complexSignal = new Complex[signal.length()];
for (int i = 0; i < signal.length(); i++) {
    complexSignal[i] = new Complex(signal.get(i), 0);
}

// 执行 FFT
Complex[] fftResult = RereFFT.fft(complexSignal);

// 执行逆 FFT
Complex[] ifftResult = RereFFT.ifft(fftResult);
```

#### 6.2 频谱分析

```java
// 幅度谱
double[] magnitude = RereFFT.magnitudeSpectrum(fftResult);

// 相位谱
double[] phase = RereFFT.phaseSpectrum(fftResult);

// 功率谱
double[] power = RereFFT.powerSpectrum(fftResult);
```

### 7. 复数运算

#### 7.1 基本复数操作

```java
import com.yishape.lab.math.core.Complex;

// 创建复数
Complex c1 = new Complex(3.0, 4.0);  // 3 + 4i
Complex c2 = new Complex(1.0, 2.0);  // 1 + 2i

// 基本运算
Complex sum = c1.add(c2);           // 加法
Complex diff = c1.subtract(c2);     // 减法
Complex product = c1.multiply(c2);  // 乘法
Complex quotient = c1.divide(c2);   // 除法

// 标量运算
Complex scaled = c1.scale(2.0);     // 标量乘法

// 复数属性
double magnitude = c1.magnitude();  // 幅度
double phase = c1.phase();          // 相位
Complex conjugate = c1.conjugate(); // 共轭
```

#### 7.2 高级复数操作

```java
// 幂运算
Complex square = c1.square();       // 平方
Complex power = c1.power(3);        // 3 次幂
Complex sqrt = c1.sqrt();           // 平方根

// 三角函数
Complex sin = c1.sin();             // 正弦
Complex cos = c1.cos();             // 余弦

// 指数和对数
Complex exp = c1.exp();             // 指数
Complex log = c1.log();             // 对数

// 从极坐标创建复数
Complex fromPolar = Complex.fromPolar(5.0, Math.PI / 4);   // 幅度 5，相位 π/4
Complex unit = Complex.unit(Math.PI / 3);                  // 单位复数，相位 π/3
```

### 8. 扩展性：自定义变换与处理器

模块采用工厂模式与策略模式，具备良好的扩展性。以下三个完整示例分别演示了
如何插入自定义变换、如何使用 Chirp-Z 变换进行高分辨率频谱分析，以及如何
继承核心处理器基类。

#### 8.1 自定义 `ISignalTransform` 小波变换器

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.ISignalProcessor;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.transform.ISignalTransform;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

// 创建自定义小波变换器
ISignalTransform<Double, WaveletCoefficients> waveletTransformer =
        new ISignalTransform<Double, WaveletCoefficients>() {

            @Override
            public WaveletCoefficients forward(IVector<Double> signal) throws SignalProcessingException {
                return WaveletAnalysis.discreteWaveletTransform(
                        signal, WaveletType.DAUBECHIES, 4, 4.0);
            }

            @Override
            public IVector<Double> inverse(WaveletCoefficients transformed) throws SignalProcessingException {
                return WaveletAnalysis.inverseDiscreteWaveletTransform(
                        transformed, WaveletType.DAUBECHIES, 4.0);
            }

            @Override
            public boolean validateInput(IVector<Double> input) {
                return input != null && input.length() > 0;
            }

            @Override
            public String getName() {
                return "Custom Wavelet Transformer";
            }

            @Override
            public ISignalProcessor<Double> clone() {
                return this; // 简化实现
            }
        };

// 使用变换器
try {
    WaveletCoefficients coeffs = waveletTransformer.forward(signal);
    IVector<Double> reconstructed = waveletTransformer.inverse(coeffs);
    System.out.println("小波变换完成，分解层数: " + coeffs.levels);
    System.out.println("近似系数长度: " + coeffs.approximation.length());
    System.out.println("细节系数数量: " + coeffs.details.length);
} catch (SignalProcessingException e) {
    System.err.println("小波变换失败: " + e.getMessage());
}
```

#### 8.2 Chirp-Z 变换高分辨率频谱分析

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.transform.ChirpZTransform;

try {
    // 在归一化频率范围内创建 Chirp-Z 变换器
    ChirpZTransform czt = ChirpZTransform.forFrequencyRange(0.01, 0.5, 1000);

    // 执行变换
    Complex[] cztResult = czt.forward(signal);

    // 计算幅度谱
    IVector<Double> magnitude = Linalg.zeros(cztResult.length);
    for (int i = 0; i < cztResult.length; i++) {
        magnitude.set(i, cztResult[i].magnitude());
    }

    System.out.println("Chirp-Z 变换完成，输出点数: " + cztResult.length);
} catch (SignalProcessingException e) {
    System.err.println("Chirp-Z 变换失败: " + e.getMessage());
}
```

#### 8.3 自定义 `AbstractSignalProcessor`

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.AbstractSignalProcessor;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;

AbstractSignalProcessor<Double> customProcessor = new AbstractSignalProcessor<Double>("Custom Processor", "1.0.0") {
    @Override
    protected IVector<Double> doProcess(IVector<Double> input) throws SignalProcessingException {
        // 预处理：归一化
        IVector<Double> normalized = SignalUtilities.normalize(input, -1.0, 1.0);

        // 核心处理：小波去噪
        IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
                normalized, WaveletType.DAUBECHIES, 4, 0.1, 4.0);

        // 后处理：平滑
        return SignalUtilities.smooth(denoised, 3);
    }

    @Override
    protected boolean validateSpecificInput(IVector<Double> input) {
        return input.length() >= 16; // 最小长度要求
    }

    @Override
    public AbstractSignalProcessor<Double> clone() {
        // 返回一个使用相同流水线的第二个实例。
        // protected 成员只能在子类代码内部访问（this.doProcess 等），
        // 不可通过另一个实例的引用访问——那属于 Java 访问控制违规。
        return new AbstractSignalProcessor<Double>("Custom Processor", "1.0.0") {
            @Override
            protected IVector<Double> doProcess(IVector<Double> input) throws SignalProcessingException {
                IVector<Double> normalized = SignalUtilities.normalize(input, -1.0, 1.0);
                IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
                        normalized, WaveletType.DAUBECHIES, 4, 0.1, 4.0);
                return SignalUtilities.smooth(denoised, 3);
            }

            @Override
            protected boolean validateSpecificInput(IVector<Double> input) {
                return input.length() >= 16;
            }

            @Override
            public AbstractSignalProcessor<Double> clone() {
                return this; // 简化：共享此实例
            }
        };
    }
};

// 使用自定义处理器
try {
    IVector<Double> processed = customProcessor.process(signal);
    System.out.println("自定义处理器处理完成，输出长度: " + processed.length());
} catch (SignalProcessingException e) {
    System.err.println("自定义处理器处理失败: " + e.getMessage());
}
```

## 使用示例

### 完整信号处理流程

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;
import com.yishape.lab.util.Tuple3;

public class CompleteSignalProcessingExample {
    public static void main(String[] args) {
        // 1. 生成测试信号
        IVector<Double> signal1 = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> signal2 = Signals.gen.sineWave(1000, 50.0, 1000.0, 0.5, 0.0);
        IVector<Double> signal3 = Signals.gen.sineWave(1000, 100.0, 1000.0, 0.3, 0.0);
        IVector<Double> signal = signal1.add(signal2).add(signal3);

        // 添加噪声
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = signal.add(noise);

        System.out.println("=== 完整信号处理流程 ===");

        // 2. 信号预处理
        System.out.println("\n--- 步骤1: 信号预处理 ---");
        IVector<Double> normalized = SignalUtilities.normalize(noisySignal, -1.0, 1.0);
        IVector<Double> detrended = SignalUtilities.detrend(normalized);
        System.out.println("预处理完成，信号长度: " + detrended.length());

        // 3. 信号滤波
        // 使用 gaussianFilter，因为 butterworthLowPass 在 HEAD 上会发散
        // （截止 80 时 max|y| ≈3e153–7e227）——见「2. 信号滤波」中的警告。
        System.out.println("\n--- 步骤2: 信号滤波 ---");
        IVector<Double> filtered = Signals.filt.gaussianFilter(detrended, 1.0);
        System.out.println("滤波完成");

        // 4. 频谱分析
        System.out.println("\n--- 步骤3: 频谱分析 ---");
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
            Signals.analyze.spectrum(filtered, 1000.0);
        System.out.println("频谱计算完成，频点数: " + spectrumResult._2.length());

        // 5. 小波分析
        System.out.println("\n--- 步骤4: 小波分析 ---");
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            filtered, WaveletType.DAUBECHIES, 4, 4.0
        );
        System.out.println("小波分解完成，层数: " + coeffs.levels);

        // 6. 特征提取
        System.out.println("\n--- 步骤5: 特征提取 ---");
        IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(coeffs);
        System.out.println("特征提取完成，特征数量: " + features.length());

        // 7. 信号重建
        System.out.println("\n--- 步骤6: 信号重建 ---");
        IVector<Double> reconstructed = WaveletAnalysis.inverseDiscreteWaveletTransform(
            coeffs, WaveletType.DAUBECHIES, 4.0
        );
        System.out.println("信号重建完成");

        // 8. 性能评估
        // 逆 DWT 在边界处有延拓（此处长度 1006），与原信号比较重叠前缀
        int n = signal.length();
        IVector<Double> reconPrefix = Linalg.zeros(n);
        for (int i = 0; i < n; i++) {
            reconPrefix.set(i, reconstructed.get(i));
        }
        System.out.println("\n--- 步骤7: 性能评估 ---");
        double snr = Signals.analyze.signalToNoiseRatio(signal, signal.sub(reconPrefix));
        double psnr = Signals.analyze.peakSignalToNoiseRatio(signal, reconPrefix);
        System.out.println("信噪比: " + snr + " dB");
        System.out.println("峰值信噪比: " + psnr + " dB");
    }
}
```

### 实时信号处理示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple3;

public class RealTimeSignalProcessingExample {
    public static void main(String[] args) {
        // 模拟实时信号处理
        int bufferSize = 256;
        int numBuffers = 10;

        System.out.println("=== 实时信号处理示例 ===");

        for (int buffer = 0; buffer < numBuffers; buffer++) {
            // 生成当前缓冲区的信号（频率逐缓冲区递增）
            IVector<Double> currentSignal = Signals.gen.sineWave(
                bufferSize,
                50.0 + buffer * 5.0,
                1000.0,
                1.0,
                0.0
            );

            // 添加噪声
            IVector<Double> noise = Signals.gen.whiteNoise(bufferSize, 0.05);
            IVector<Double> noisySignal = currentSignal.add(noise);

            // 实时滤波
            IVector<Double> filtered = Signals.filt.movingAverage(noisySignal, 5);

            // 实时频谱分析
            Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
                Signals.analyze.spectrum(filtered, 1000.0);

            // 峰值检测
            int[] peaks = SignalUtilities.detectPeaks(filtered, 0.3, 10);

            System.out.printf("缓冲区 %d: 检测到 %d 个峰值%n",
                            buffer + 1, peaks.length);
        }
    }
}
```

## 性能特性

### 计算效率

- 高效的 FFT 实现
- 优化的滤波算法
- 向量化操作支持
- 内存友好的数据结构

### 数值稳定性

- 稳定的数值算法
- 边界情况处理
- 精度控制
- 异常处理

### 扩展性

- 模块化设计
- 接口抽象
- 插件式架构
- 自定义滤波器支持

## 注意事项

1. **采样率选择**：确保采样率满足奈奎斯特定理
2. **窗函数选择**：根据应用选择合适的窗函数
3. **滤波器设计**：注意滤波器的稳定性和线性相位特性
4. **小波选择**：根据信号特性选择合适的小波基
5. **内存管理**：对于大规模信号，注意内存使用

## 与Python库功能对照表

与常见 Python 库的功能对照（便于移植参考；不表示任何依赖关系）。

| 功能类别 | yishape-math | Python库 | 说明 |
|---------|-------------|-------------------|------|
| **信号生成** | | | |
| 正弦波 | `Signals.gen.sineWave()` | `numpy.sin()` | 正弦波生成 |
| 方波 | `Signals.gen.squareWave()` | `scipy.signal.square()` | 方波生成 |
| 三角波 | `Signals.gen.triangularWave()` | `scipy.signal.sawtooth()` | 三角波生成 |
| 白噪声 | `Signals.gen.whiteNoise()` | `numpy.random.normal()` | 白噪声生成 |
| 粉红噪声 | `Signals.gen.pinkNoise()` | `colorednoise` | 粉红噪声生成 |
| **信号滤波** | | | |
| 移动平均 | `Signals.filt.movingAverage()` | `pandas.Series.rolling().mean()` | 移动平均滤波 |
| 中值滤波 | `Signals.filt.medianFilter()` | `scipy.signal.medfilt()` | 中值滤波 |
| 高斯滤波 | `Signals.filt.gaussianFilter()` | `scipy.ndimage.gaussian_filter1d()` | 高斯滤波 |
| 巴特沃斯滤波 | `Signals.filt.butterworthLowPass()` | `scipy.signal.butter()` | 巴特沃斯滤波（HEAD 上发散——见警告） |
| 卡尔曼滤波 | `Signals.filt.kalmanFilter()` | `filterpy.kalman` | 卡尔曼滤波 |
| 维纳滤波 | `Signals.filt.wienerFilter()` | `scipy.signal.wiener()` | 维纳滤波 |
| 带通滤波 | `Signals.filt.bandPass()` | `scipy.signal.butter()` | 带通滤波（HEAD 上总是抛异常——见警告） |
| 带阻滤波 | `Signals.filt.bandStop()` | `scipy.signal.butter()` | 带阻滤波（HEAD 上并非真正带阻——见警告） |
| **信号分析** | | | |
| PSD | `Signals.analyze.powerSpectralDensity()` | `scipy.signal.welch()` | 功率谱密度计算 |
| 自相关 | `Signals.analyze.autocorrelation()` | `numpy.correlate()` | 自相关函数 |
| 互相关 | `Signals.analyze.crossCorrelation()` | `numpy.correlate()` | 互相关函数 |
| STFT | `Signals.analyze.shortTimeFourierTransform()` | `scipy.signal.stft()` | 短时傅里叶变换 |
| 频谱图 | `Signals.analyze.spectrogram()` | `scipy.signal.spectrogram()` | 幅度频谱图 |
| 功率频谱图 | `Signals.analyze.powerSpectrogram()` | `scipy.signal.spectrogram()` | 功率频谱图 |
| 对数频谱图 | `Signals.analyze.logSpectrogram()` | `librosa.power_to_db()` | 对数(dB)频谱图 |
| Wigner-Ville 分布 | `Signals.analyze.wignerVilleDistribution()` | `tftb.WignerVilleDistribution()` | Wigner-Ville 时频分布 |
| Choi-Williams 分布 | `Signals.analyze.choiWilliams()` | `tftb.ChoiWilliamsDistribution()` | Choi-Williams 时频分布 |
| Born-Jordan 分布 | `Signals.analyze.bornJordan()` | `tftb.BornJordanDistribution()` | Born-Jordan 时频分布 |
| 伪 Wigner-Ville | `Signals.analyze.pseudoWignerVille()` | `tftb.SmoothedPseudoWignerVilleDistribution()` | 平滑伪 Wigner-Ville 分布 |
| **小波分析** | | | |
| DWT | `WaveletAnalysis.discreteWaveletTransform()` | `pywt.dwt()` | 离散小波变换 |
| CWT | `WaveletAnalysis.continuousWaveletTransform()` | `pywt.cwt()` | 连续小波变换 |
| 小波去噪 | `WaveletAnalysis.waveletDenoising()` | `pywt.threshold()` | 小波去噪 |
| 小波包变换 | `WaveletAnalysis.waveletPacketTransform()` | `pywt.WaveletPacket()` | 小波包变换 |
| **FFT变换** | | | |
| FFT | `RereFFT.fft()` | `numpy.fft.fft()` | 快速傅里叶变换 |
| IFFT | `RereFFT.ifft()` | `numpy.fft.ifft()` | 逆快速傅里叶变换 |
| 幅度谱 | `RereFFT.magnitudeSpectrum()` | `numpy.abs()` | 幅度谱计算 |
| 相位谱 | `RereFFT.phaseSpectrum()` | `numpy.angle()` | 相位谱计算 |
| **信号工具** | | | |
| 窗函数 | `SignalUtilities.window()` | `scipy.signal.windows` | 窗函数生成 |
| 信号重采样 | `SignalUtilities.resample()` | `scipy.signal.resample()` | 信号重采样 |
| 峰值检测 | `SignalUtilities.detectPeaks()` | `scipy.signal.find_peaks()` | 峰值检测 |
| 过零检测 | `SignalUtilities.detectZeroCrossings()` | `librosa.zero_crossings()` | 过零检测 |

> **警告**：上表三个滤波行在 HEAD 上并非其 Python 列的功能等价物。
> `Signals.filt.butterworthLowPass(...)` 发散（截止 200 / 4 阶 / fs 1000 时
> 6 次噪声抽样 max|y| ≈4e307–9e307；1–4 阶批量探测：截止 10 时 ≈1e17–1e26、
> 截止 80 时 ≈3e153–7e227、截止 100 时 ≈1e191–4e292）。
> `Signals.filt.bandPass(...)` 总是抛出 `RuntimeException: Failed to apply
> bandpass filter`。`Signals.filt.bandStop(...)` 能运行但不衰减名义阻带
> （80 Hz 单音 RMS 0.707 → 0.618，200 Hz 通带单音降到 0.230）。
> yishape-math 列仅保留名称映射。对 1000 采样点正弦+噪声信号实测可用的
> 对应实现：`Signals.filt.gaussianFilter(signal, 1.0)`（max|y| ≈2.24–2.40）、
> `Signals.filt.movingAverage(signal, 5)`（≈2.11–2.17）、
> `Signals.filt.medianFilter(signal, 5)`（≈2.13–2.29）。

## 最佳实践

### 信号预处理

1. **去趋势处理**：去除信号中的线性趋势
2. **归一化**：将信号归一化到合适的范围
3. **异常值处理**：检测并处理异常值
4. **窗函数选择**：根据应用选择合适的窗函数

### 滤波器设计

1. **截止频率选择**：根据信号特性选择合适的截止频率
2. **滤波器阶数**：平衡滤波效果和计算复杂度
3. **稳定性检查**：确保滤波器的稳定性
4. **相位特性**：考虑滤波器的相位特性

### 频谱分析

1. **窗函数选择**：选择合适的窗函数减少频谱泄漏
2. **重叠处理**：使用重叠窗口提高频谱估计精度
3. **零填充**：使用零填充提高频率分辨率
4. **平均化**：使用平均化减少噪声影响

### 小波分析

1. **小波选择**：根据信号特性选择合适的小波基
2. **分解层数**：选择合适的分解层数
3. **阈值选择**：选择合适的阈值进行去噪
4. **边界处理**：注意边界效应的影响

---

**信号处理** — 让数字信号处理更简单、更高效！

## 常见问题

### Q1: FFT 结果不对称，正负频率都有？

**原因**：FFT 对实数输入的输出是共轭对称的，正负频率幅度相同，这是数学性质，
不是错误。

**解决**：如果只需要正频率，取前半段即可：

```java
int halfN = fftResult.length / 2;
for (int i = 0; i < halfN; i++) {
    System.out.println("频率 " + i + ": " + fftResult[i].magnitude());
}
```

### Q2: 滤波后信号幅值变小了？

**原因**：某些滤波器（如 Butterworth）在通带内有小于 1 的增益，导致整体幅值衰减。

**解决**：滤波后进行幅值归一化：

```java
IVector<Double> filtered = filter.process(signal);
double maxAmp = filtered.abs().maxValue();
IVector<Double> normalized = filtered.multiplyByScalar(1.0 / maxAmp);
```

### Q3: 小波去噪后信号看起来还是噪？

**排查顺序**：
1. 阈值是否过大 → 尝试更小的软阈值：`WaveletAnalysis.waveletDenoising(signal, type, level, 0.1, 4.0)`
2. 小波类型是否合适 → `DAUBECHIES` 适合突变信号，`MORLET` 适合振荡信号
3. 分解层数是否合适 → 层数过多会丢失细节，一般 3~5 层足够

### Q4: 卡尔曼滤波和维纳滤波该用哪个？

| 场景 | 推荐 |
|------|------|
| 跟踪动态系统（雷达、导航）| 卡尔曼滤波（状态空间模型）|
| 已知噪声统计特性的平稳信号 | 维纳滤波 |
| 实时跟踪、时变系统 | 卡尔曼滤波 |
| 非平稳噪声 | 卡尔曼滤波（自适应）|

### Q5: 采样率设多少合适？

**Nyquist 采样定理**：采样率 Fs 必须 > 2 × 信号最高频率成分。

- 若信号最高频率为 1000 Hz，采样率至少 2000 Hz，建议 4000 Hz 以上
- 采样率过低会导致频谱混叠（aliasing），信号失真无法恢复
- 实际中通常取信号最高频率的 3~5 倍

### Q6: 移动平均和中值滤波哪个好？

| 噪声类型 | 推荐 |
|---------|------|
| 高斯噪声（连续随机扰动）| 移动平均或高斯滤波 |
| 脉冲噪声（偶尔的尖刺）| 中值滤波 |
| 混合噪声 | 先中值滤波去脉冲，再移动平均去高斯噪声 |

## 示例

更多完整可运行的示例见
[Signal-Processing-Examples.md](examples/Signal-Processing-Examples.md)。

## 相关文档

- [Vector-Operations.md](Vector-Operations.md) — 实数向量 API（`IVector`、`Linalg`）
- [Matrix-Operations.md](Matrix-Operations.md) — 实数矩阵 API（`IMatrix`、`Linalg`）
- [Complex-Operations.md](Complex-Operations.md) — FFT 结果所用的复数运算
- [Autodiff-Reference.md](Autodiff-Reference.md) — 可微信号流水线
- [Time-Series-Analysis.md](Time-Series-Analysis.md) — 预测与时序滤波
