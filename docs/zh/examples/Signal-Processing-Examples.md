# 信号处理示例

[English](../../en/examples/Signal-Processing-Examples.md) | **简体中文**

`Signals` 门面的完整可运行示例——信号生成、滤波、频谱分析、小波、实时流水线与工厂滤波器。

## 目录

- [快速上手](#快速上手)
- [概述](#概述)
- [第一部分：基础信号处理示例](#第一部分基础信号处理示例)
  - [1.1 基本信号生成](#11-基本信号生成)
  - [1.2 复合信号生成](#12-复合信号生成)
  - [1.3 基础滤波](#13-基础滤波)
- [第二部分：高级信号处理示例](#第二部分高级信号处理示例)
  - [2.1 完整信号处理流程](#21-完整信号处理流程)
  - [2.2 高级小波分析](#22-高级小波分析)
- [第三部分：实时信号处理](#第三部分实时信号处理)
  - [3.1 实时信号处理](#31-实时信号处理)
- [第四部分：滤波器功能示例](#第四部分滤波器功能示例)
  - [4.1 卡尔曼滤波](#41-卡尔曼滤波)
  - [4.2 维纳滤波](#42-维纳滤波)
  - [4.3 带阻滤波](#43-带阻滤波)
- [辅助方法](#辅助方法)
- [相关文档](#相关文档)

## 快速上手

最小完整示例——生成正弦波、加噪声、滑动平均滤波并打印一个统计量：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class SignalProcessingQuickStart {
    public static void main(String[] args) {
        // 1000 采样点，50Hz 正弦波，采样率 1000Hz
        IVector<Double> sine = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> noisy = sine.add(Signals.gen.whiteNoise(1000, 0.1));
        IVector<Double> filtered = Signals.filt.movingAverage(noisy, 5);

        System.out.println("滤波后长度: " + filtered.length());
        System.out.println("均值: " + String.format("%.3f", filtered.meanValue()));
    }
}
```

## 概述

本文档提供 YiShape-Math 信号处理模块的完整使用示例，从基础到高级，帮助用户快速掌握各种信号处理功能的使用方法。功能方法分布在 `Signals.gen`、`Signals.filt`、`Signals.analyze`、`Signals.xform` 与 `Signals.plot` 子门面上。

## 第一部分：基础信号处理示例

### 1.1 基本信号生成

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class BasicSignalGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== 基本信号生成 ===");

        // 生成各种基本波形
        IVector<Double> sineWave = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> cosineWave = Signals.gen.cosineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> squareWave = Signals.gen.squareWave(1000, 50.0, 1000.0, 1.0, 0.5);
        IVector<Double> triangularWave = Signals.gen.triangularWave(1000, 50.0, 1000.0, 1.0, 0.5);
        IVector<Double> sawtoothWave = Signals.gen.sawtoothWave(1000, 50.0, 1000.0, 1.0);

        // 生成噪声信号
        IVector<Double> whiteNoise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> pinkNoise = Signals.gen.pinkNoise(1000, 0.1);

        // 输出信号统计信息
        printSignalStatistics(sineWave, "正弦波");
        printSignalStatistics(cosineWave, "余弦波");
        printSignalStatistics(whiteNoise, "白噪声");

        System.out.println("基本信号生成完成");
    }

    private static void printSignalStatistics(IVector<Double> signal, String signalName) {
        System.out.println(signalName + " 统计信息:");
        System.out.println("  长度: " + signal.length());
        System.out.println("  均值: " + String.format("%.3f", signal.meanValue()));
        System.out.println("  标准差: " + String.format("%.3f", signal.stdValue()));
        System.out.println("  最大值: " + String.format("%.3f", signal.maxValue()));
        System.out.println("  最小值: " + String.format("%.3f", signal.minValue()));
        System.out.println("  方差: " + String.format("%.3f", signal.varValue()));
    }
}
```

### 1.2 复合信号生成

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.generation.ISignalGenerator;

public class CompositeSignalGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== 复合信号生成 ===");

        // 生成阶跃信号
        IVector<Double> stepSignal = Signals.gen.stepSignal(1000, 1.0, 0.5, 1000.0);
        System.out.println("阶跃信号生成完成，长度: " + stepSignal.length());

        // 生成单位阶跃信号
        IVector<Double> unitStep = Signals.gen.unitStep(1000, 0.5, 1000.0);
        System.out.println("单位阶跃信号生成完成，长度: " + unitStep.length());

        // 生成脉冲信号
        IVector<Double> pulseSignal = Signals.gen.pulseSignal(1000, 1.0, 10, 10.0, 1000.0);
        System.out.println("脉冲信号生成完成，长度: " + pulseSignal.length());

        // 生成单位脉冲信号
        IVector<Double> unitImpulse = Signals.gen.unitImpulse(1000, 500);
        System.out.println("单位脉冲信号生成完成，长度: " + unitImpulse.length());

        // 生成线性调频信号
        IVector<Double> chirpSignal = Signals.gen.chirpSignal(1000, 10.0, 100.0, 1000.0, 1.0);
        System.out.println("线性调频信号生成完成，长度: " + chirpSignal.length());

        // 生成狄拉克δ函数
        IVector<Double> diracDelta = Signals.gen.diracDelta(1000, 100, 1.0);
        System.out.println("狄拉克δ函数生成完成，长度: " + diracDelta.length());

        // 用类型化生成器构造复合信号
        ISignalGenerator.SignalType[] signalTypes = {
            ISignalGenerator.SignalType.SINE,
            ISignalGenerator.SignalType.COSINE
        };

        ISignalGenerator.SignalParameters[] parameters = {
            new ISignalGenerator.SignalParameters().frequency(10.0).amplitude(1.0).samplingRate(1000.0),
            new ISignalGenerator.SignalParameters().frequency(20.0).amplitude(0.5).samplingRate(1000.0)
        };

        IVector<Double> compositeSignal = Signals.gen.compositeSignal(signalTypes, 1000, parameters);
        System.out.println("复合信号生成完成，长度: " + compositeSignal.length());

        // 添加噪声
        IVector<Double> noisySignal = Signals.gen.addNoise(
            compositeSignal,
            ISignalGenerator.SignalType.WHITE_NOISE,
            new ISignalGenerator.SignalParameters().noiseVariance(0.1).samplingRate(1000.0)
        );
        System.out.println("带噪声信号生成完成，长度: " + noisySignal.length());

        System.out.println("所有复合信号生成完成");
    }
}
```

### 1.3 基础滤波

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class BasicFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== 基础滤波 ===");

        // 生成测试信号
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.3);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        System.out.println("测试信号生成完成");

        // 应用各种基础滤波器
        IVector<Double> movingAvgFiltered = Signals.filt.movingAverage(noisySignal, 5);
        System.out.println("移动平均滤波完成");

        IVector<Double> medianFiltered = Signals.filt.medianFilter(noisySignal, 5);
        System.out.println("中值滤波完成");

        IVector<Double> gaussianFiltered = Signals.filt.gaussianFilter(noisySignal, 1.0);
        System.out.println("高斯滤波完成");

        // Butterworth 高通：截止 10 Hz / 阶数 2 / fs=1000 时输出有限。
        // 其他截止频率可能发散——见下方注意。
        IVector<Double> highPassFiltered = Signals.filt.butterworthHighPass(noisySignal, 10.0, 1000.0, 2);
        System.out.println("巴特沃斯高通滤波完成");

        // 质量指标：相对干净参考的残差 RMS。
        // Signals.analyze.signalToNoiseRatio(signal, noise) 会真实使用 noise 参数
        // （10*log10(mean(signal²)/mean(noise²))）；此处用残差 RMS 是因为已有干净
        // 参考信号，RMS 越低可直接解读为重建误差越小。
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, movingAvgFiltered);

        System.out.println("噪声残差 RMS: " + String.format("%.4f", noisyRms));
        System.out.println("滤波后残差 RMS: " + String.format("%.4f", filteredRms));
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

> **警告**：`Signals.filt.butterworthLowPass(...)` 在 HEAD 上会发散。
> 对本文 1000 采样点正弦+whiteNoise(0.3) 信号、阶数 1–4 跑 8 次：
> 截止 10 时 max|y| ≈1e17–1e26，截止 80 时 ≈3e153–7e227，截止 100 时
> ≈1e191–4e292（与阶数相关）——取决于噪声抽样。请改用
> `Signals.filt.movingAverage(...)`、`Signals.filt.gaussianFilter(...)` 或
> `Signals.filt.medianFilter(...)`（上文均已演示）。
>
> **警告**：`Signals.filt.butterworthHighPass(...)` 在 HEAD 上随截止频率不稳定。
> 阶数 2、fs=1000、截止 10 Hz（上文所用值）时输出有限，但截止 20 Hz
> （8 次噪声抽样 max|y| ≈5e2–5e3）与截止 50 Hz（8 次噪声抽样
> max|y| ≈4e29–1e30）会发散。换截止频率前请先核验输出。
>
> **警告**：`Signals.filt.bandPass(...)` 在 HEAD 上抛出
> `RuntimeException: Failed to apply bandpass filter`（原因：`BandpassFilter`
> 无法计算滤波器系数）。4.3 节演示的 `bandStop` 可以运行，但**不能**可靠地
> 衰减其阻带——见该节注意。
>
> **说明**：`Signals.analyze.signalToNoiseRatio(signal, noise)` 会真实使用 `noise`
> 参数，计算 `10*log10(mean(signal²) / mean(noise²))`。下文示例使用残差 RMS 或
> `peakSignalToNoiseRatio`，因为已有干净参考信号，这些指标可直接解读为重建误差。
>
> **警告**：工厂模式的 `Signals.filt` 方法当前**丢弃其调参参数**，一律使用硬编码的
> 工厂默认值（`movingAverage`/`medianFilter` → 窗口 5；`bandPass`/`bandStop` →
> 阶数 4、50–150 Hz、fs=1000；`kalmanFilter` → (1.0, 1.0)；`wienerFilter` →
> (1.0, 0.1, 10)）。只有 `gaussianFilter`、`butterworthLowPass` 与
> `butterworthHighPass` 会把参数传给构造函数。
> 下文示例传入的参数与实际默认值一致，因此调用如实反映真实行为。

## 第二部分：高级信号处理示例

### 2.1 完整信号处理流程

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
        System.out.println("=== 完整信号处理流程 ===");

        // 1. 生成测试信号
        IVector<Double> signal1 = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> signal2 = Signals.gen.sineWave(1000, 50.0, 1000.0, 0.5, 0.0);
        IVector<Double> signal3 = Signals.gen.sineWave(1000, 100.0, 1000.0, 0.3, 0.0);
        IVector<Double> signal = signal1.add(signal2).add(signal3);

        // 添加噪声
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = signal.add(noise);

        // 2. 信号预处理
        System.out.println("\n--- 步骤1: 信号预处理 ---");
        IVector<Double> normalized = SignalUtilities.normalize(noisySignal, -1.0, 1.0);
        IVector<Double> detrended = SignalUtilities.detrend(normalized);
        System.out.println("预处理完成，信号长度: " + detrended.length());

        // 3. 信号滤波
        System.out.println("\n--- 步骤2: 信号滤波 ---");
        IVector<Double> filtered = Signals.filt.gaussianFilter(detrended, 1.0);
        System.out.println("滤波完成");

        // 4. 频谱分析
        // powerSpectralDensity() 在 HEAD 上会抛 ClassCastException
        // （AnalyzeWrapper 将分析器结果转型时——RereDoubleVector 无法转为
        // Tuple2），spectrum() 是可用替代。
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
        // 逆 DWT 会在边界外延，用重叠前缀与原信号比较
        // （完整往返长度不稳定）。
        int n = signal.length();
        IVector<Double> reconPrefix = Linalg.zeros(n);
        for (int i = 0; i < n; i++) {
            reconPrefix.set(i, reconstructed.get(i));
        }
        System.out.println("\n--- 步骤7: 性能评估 ---");
        // peakSignalToNoiseRatio 基于 MSE 且长度安全。不要把该值当作
        // 往返保真度结论——IDWT 长度不稳定。
        double psnr = Signals.analyze.peakSignalToNoiseRatio(signal, reconPrefix);
        System.out.println("峰值信噪比（前缀）: " + psnr + " dB");
    }
}
```

### 2.2 高级小波分析

> **警告**：`WaveletAnalysis.waveletDenoising` / `waveletCompression` /
> `inverseDiscreteWaveletTransform` 在 HEAD 上可以运行，但**不是**忠实重建。
> 实测去噪后相对干净输入的残差 RMS 反而升高（HAAR/DAUBECHIES/MORLET 约
> 0.38 → 1.6–1.9），且 Daubechies 会改变长度（2048 采样点输入得到 2054）。
> 下文打印残差 RMS 与前缀 PSNR 以便你自行度量差距——这些不是往返保真度结论。

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

public class AdvancedWaveletAnalysisExample {
    public static void main(String[] args) {
        System.out.println("=== 高级小波分析 ===");

        // 生成复杂测试信号
        IVector<Double> signal = generateComplexTestSignal();

        // 添加噪声
        IVector<Double> noise = Signals.gen.whiteNoise(signal.length(), 0.15);
        IVector<Double> noisySignal = signal.add(noise);

        System.out.println("测试信号生成完成，长度: " + signal.length());

        // 比较不同小波类型
        WaveletType[] waveletTypes = {
            WaveletType.HAAR,
            WaveletType.DAUBECHIES,
            WaveletType.MORLET
        };

        for (WaveletType waveletType : waveletTypes) {
            System.out.println("\n--- 使用 " + waveletType + " 小波 ---");

            // 小波分解
            WaveletCoefficients coeffs = Signals.xform.discreteWaveletTransform(
                noisySignal, waveletType, 5, getWaveletParameter(waveletType)
            );

            // 小波去噪
            IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
                noisySignal, waveletType, 5, 0.1, getWaveletParameter(waveletType)
            );

            // 小波压缩
            IVector<Double> compressed = WaveletAnalysis.waveletCompression(
                noisySignal, waveletType, 5, 0.3, getWaveletParameter(waveletType)
            );

            // 小波包变换
            WaveletAnalysis.WaveletPacketTree packetTree = WaveletAnalysis.waveletPacketTransform(
                noisySignal, waveletType, 4, getWaveletParameter(waveletType)
            );

            // 分析结果
            analyzeWaveletResults(signal, noisySignal, denoised, compressed, coeffs, waveletType);
        }

        // 连续小波变换分析
        System.out.println("\n--- 连续小波变换分析 ---");
        performContinuousWaveletAnalysis(noisySignal);
    }

    private static IVector<Double> generateComplexTestSignal() {
        // 包含瞬态和调频的复杂信号
        IVector<Double> baseSignal1 = Signals.gen.sineWave(2048, 20.0, 2048.0, 1.0, 0.0);
        IVector<Double> baseSignal2 = Signals.gen.sineWave(2048, 60.0, 2048.0, 0.8, 0.0);
        IVector<Double> baseSignal3 = Signals.gen.sineWave(2048, 120.0, 2048.0, 0.6, 0.0);
        IVector<Double> baseSignal = baseSignal1.add(baseSignal2).add(baseSignal3);

        // 添加调频信号
        IVector<Double> fmSignal = Signals.gen.chirpSignal(2048, 10.0, 50.0, 2048.0, 0.5);

        // 添加瞬态信号
        IVector<Double> transient1 = Signals.gen.diracDelta(2048, 512, 2.0);
        IVector<Double> transient2 = Signals.gen.diracDelta(2048, 1024, 1.5);
        IVector<Double> transient3 = Signals.gen.diracDelta(2048, 1536, 1.8);

        return baseSignal.add(fmSignal).add(transient1).add(transient2).add(transient3);
    }

    private static double getWaveletParameter(WaveletType waveletType) {
        switch (waveletType) {
            case DAUBECHIES:
                return 4.0;  // 4 阶
            case MORLET:
                return 5.0;  // 中心频率
            case GAUSSIAN:
                return 2.0;  // 高斯阶数
            default:
                return 0.0;
        }
    }

    private static void analyzeWaveletResults(IVector<Double> original, IVector<Double> noisy,
                                            IVector<Double> denoised, IVector<Double> compressed,
                                            WaveletCoefficients coeffs,
                                            WaveletType waveletType) {
        // 相对干净参考的残差 RMS。去噪/压缩后的向量可能比输入更长
        // （Daubechies 边界延拓），因此在重叠前缀上比较。
        double originalRms = residualRms(original, noisy);
        double denoisedRms = residualRms(original, alignLength(original, denoised));
        double compressedRms = residualRms(original, alignLength(original, compressed));

        // 峰值信噪比基于 MSE，对齐后长度安全
        double originalPSNR = Signals.analyze.peakSignalToNoiseRatio(original, noisy);
        double denoisedPSNR = Signals.analyze.peakSignalToNoiseRatio(original, alignLength(original, denoised));
        double compressedPSNR = Signals.analyze.peakSignalToNoiseRatio(original, alignLength(original, compressed));

        // 小波能量分析
        IVector<Double> energy = WaveletAnalysis.waveletEnergyAnalysis(coeffs);

        // 小波特征提取
        IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(coeffs);

        System.out.println("小波类型: " + waveletType);
        System.out.println("原始残差 RMS: " + String.format("%.4f", originalRms));
        System.out.println("去噪后残差 RMS: " + String.format("%.4f", denoisedRms));
        System.out.println("压缩后残差 RMS: " + String.format("%.4f", compressedRms));
        System.out.println("原始峰值信噪比: " + String.format("%.2f", originalPSNR) + " dB");
        System.out.println("去噪后峰值信噪比: " + String.format("%.2f", denoisedPSNR) + " dB");
        System.out.println("压缩后峰值信噪比: " + String.format("%.2f", compressedPSNR) + " dB");
        System.out.println("小波能量分布: " + energy);
        System.out.println("小波特征数量: " + features.length());
    }

    private static void performContinuousWaveletAnalysis(IVector<Double> signal) {
        // 生成尺度数组
        IVector<Double> scales = Linalg.linspace(1.0, 100.0, 50);

        // 连续小波变换
        IMatrix<Double> cwt = WaveletAnalysis.continuousWaveletTransform(
            signal, WaveletType.MORLET, scales, 5.0
        );

        System.out.println("连续小波变换完成");
        System.out.println("CWT矩阵大小: " + cwt.getRowNum() + " x " + cwt.getColNum());
        System.out.println("尺度范围: " + scales.get(0) + " - " + scales.get(scales.length() - 1));

        // 分析 CWT 结果
        double maxCWT = cwt.max();
        double minCWT = cwt.min();
        System.out.println("CWT最大值: " + String.format("%.3f", maxCWT));
        System.out.println("CWT最小值: " + String.format("%.3f", minCWT));
    }

    /** 按参考长度对齐（取重叠前缀）。 */
    private static IVector<Double> alignLength(IVector<Double> reference, IVector<Double> other) {
        int n = reference.length();
        IVector<Double> out = Linalg.zeros(n);
        for (int i = 0; i < n; i++) {
            out.set(i, other.get(i));
        }
        return out;
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

## 第三部分：实时信号处理

### 3.1 实时信号处理

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple3;

public class RealTimeSignalProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== 实时信号处理 ===");

        // 模拟实时信号处理
        int bufferSize = 512;
        int numBuffers = 20;
        double samplingRate = 1000.0;

        // 初始化滤波器状态
        IVector<Double> previousBuffer = Linalg.zeros(bufferSize);

        for (int buffer = 0; buffer < numBuffers; buffer++) {
            System.out.println("\n--- 处理缓冲区 " + (buffer + 1) + " ---");

            // 生成当前缓冲区的信号
            IVector<Double> currentSignal = generateRealTimeSignal(buffer, bufferSize, samplingRate);

            // 添加噪声
            IVector<Double> noise = Signals.gen.whiteNoise(bufferSize, 0.05);
            IVector<Double> noisySignal = currentSignal.add(noise);

            // 实时滤波
            IVector<Double> filtered = performRealTimeFiltering(noisySignal, previousBuffer);

            // 实时频谱分析
            RealTimeSpectralResult spectralResult = performRealTimeSpectralAnalysis(filtered, samplingRate);

            // 实时特征提取
            IVector<Double> features = performRealTimeFeatureExtraction(filtered, spectralResult);

            // 实时检测
            RealTimeDetectionResult detectionResult = performRealTimeDetection(filtered);

            // 输出结果
            System.out.println("信号长度: " + filtered.length());
            System.out.println("主要频率: " + String.format("%.1f", spectralResult.dominantFreq) + " Hz");
            System.out.println("信号功率: " + String.format("%.3f", spectralResult.power));
            System.out.println("检测到峰值: " + detectionResult.peakCount + " 个");
            System.out.println("特征数量: " + features.length());

            // 更新状态
            previousBuffer = filtered.copy();
        }
    }

    private static IVector<Double> generateRealTimeSignal(int bufferIndex, int bufferSize, double samplingRate) {
        // 随时间变化的信号
        double baseFreq = 50.0 + bufferIndex * 2.0;  // 频率递增
        double amplitude = 1.0 + 0.1 * Math.sin(bufferIndex * 0.1);  // 幅度调制

        return Signals.gen.sineWave(
            bufferSize,
            baseFreq,
            samplingRate,
            amplitude,
            0.0
        );
    }

    private static IVector<Double> performRealTimeFiltering(IVector<Double> signal, IVector<Double> previousBuffer) {
        // 简单的移动平均滤波
        return Signals.filt.movingAverage(signal, 5);
    }

    private static RealTimeSpectralResult performRealTimeSpectralAnalysis(IVector<Double> signal, double samplingRate) {
        // powerSpectralDensity() 在 HEAD 上会抛 ClassCastException
        // （AnalyzeWrapper 将分析器结果转型时——RereDoubleVector 无法转为
        // Tuple2），spectrum() 是可用替代。
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
            Signals.analyze.spectrum(signal, samplingRate);

        IVector<Double> frequencies = spectrumResult._1;
        IVector<Double> magnitudes = spectrumResult._2;

        // 从幅度谱中找主要频率
        int maxIndex = 0;
        double maxPower = magnitudes.get(0);
        for (int i = 1; i < magnitudes.length(); i++) {
            if (magnitudes.get(i) > maxPower) {
                maxPower = magnitudes.get(i);
                maxIndex = i;
            }
        }

        double dominantFreq = frequencies.get(maxIndex);
        double power = magnitudes.sumValue();

        return new RealTimeSpectralResult(dominantFreq, power, magnitudes);
    }

    private static IVector<Double> performRealTimeFeatureExtraction(IVector<Double> signal,
                                                                   RealTimeSpectralResult spectralResult) {
        java.util.List<Double> features = new java.util.ArrayList<>();

        // 时域特征
        features.add(signal.meanValue());
        features.add(signal.stdValue());
        features.add(signal.maxValue());
        features.add(signal.minValue());

        // 频域特征
        features.add(spectralResult.dominantFreq);
        features.add(spectralResult.power);

        // 转换为向量
        double[] featureArray = new double[features.size()];
        for (int i = 0; i < features.size(); i++) {
            featureArray[i] = features.get(i);
        }

        return Linalg.vector(featureArray);
    }

    private static RealTimeDetectionResult performRealTimeDetection(IVector<Double> signal) {
        // 峰值检测
        int[] peaks = SignalUtilities.detectPeaks(signal, 0.3, 20);

        // 过零检测
        int[] zeroCrossings = SignalUtilities.detectZeroCrossings(signal);

        return new RealTimeDetectionResult(peaks.length, zeroCrossings.length);
    }

    // 结果类
    private static class RealTimeSpectralResult {
        double dominantFreq;
        double power;
        IVector<Double> spectrum;

        RealTimeSpectralResult(double dominantFreq, double power, IVector<Double> spectrum) {
            this.dominantFreq = dominantFreq;
            this.power = power;
            this.spectrum = spectrum;
        }
    }

    private static class RealTimeDetectionResult {
        int peakCount;
        int zeroCrossingCount;

        RealTimeDetectionResult(int peakCount, int zeroCrossingCount) {
            this.peakCount = peakCount;
            this.zeroCrossingCount = zeroCrossingCount;
        }
    }
}
```

## 第四部分：滤波器功能示例

### 4.1 卡尔曼滤波

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class KalmanFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== 卡尔曼滤波 ===");

        // 生成带噪声的测试信号
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        // 应用卡尔曼滤波
        // 参数与工厂默认 KalmanFilter(1.0, 1.0) 一致——包装器当前会丢弃参数（见 1.3 节注意）。
        IVector<Double> kalmanFiltered = Signals.filt.kalmanFilter(noisySignal, 1.0, 1.0);

        // 相对干净参考的残差 RMS（越小越好）。
        // signalToNoiseRatio(signal, noise) 会真实使用 noise 参数；此处用残差 RMS
        // 是因为已有干净参考信号。
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, kalmanFiltered);

        System.out.println("噪声残差 RMS: " + String.format("%.4f", noisyRms));
        System.out.println("滤波后残差 RMS: " + String.format("%.4f", filteredRms));

        // 通过工厂注册表使用同一滤波器
        try {
            ISignalFilter<Double> kalmanFilter = Signals.createFilter("kalman");
            IVector<Double> factoryFiltered = kalmanFilter.process(noisySignal);
            System.out.println("工厂模式卡尔曼滤波完成");
        } catch (Exception e) {
            System.err.println("工厂模式卡尔曼滤波失败: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

### 4.2 维纳滤波

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class WienerFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== 维纳滤波 ===");

        // 生成带噪声的测试信号
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        // 应用维纳滤波
        IVector<Double> wienerFiltered = Signals.filt.wienerFilter(noisySignal, 1.0, 0.1, 10);

        // 相对干净参考的残差 RMS（越小越好）。
        // signalToNoiseRatio(signal, noise) 会真实使用 noise 参数；此处用残差 RMS
        // 是因为已有干净参考信号。
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, wienerFiltered);

        System.out.println("噪声残差 RMS: " + String.format("%.4f", noisyRms));
        System.out.println("滤波后残差 RMS: " + String.format("%.4f", filteredRms));

        // 通过工厂注册表使用同一滤波器
        try {
            ISignalFilter<Double> wienerFilter = Signals.createFilter("wiener");
            IVector<Double> factoryFiltered = wienerFilter.process(noisySignal);
            System.out.println("工厂模式维纳滤波完成");
        } catch (Exception e) {
            System.err.println("工厂模式维纳滤波失败: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

### 4.3 带阻滤波

> **警告**：`Signals.filt.bandStop(...)` / `Signals.createFilter("bandstop")` 在 HEAD
> 上可以无错运行，但 `BandStopFilter(order=4, 50–150 Hz, fs=1000)` **并不**表现为
> 带阻滤波器。对单位幅值纯音实测：阻带内 80 Hz 仅将 RMS 从 0.707 降到 0.618，
> 而通带内 200 Hz 反被降到 0.230。下文示例展示调用形态与工厂路径；请勿把残差
> 数值当作滤波质量结论。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class BandStopFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== 带阻滤波 ===");

        // 期望信号：10 Hz + 200 Hz。干扰：80 Hz + 120 Hz（落在阻带内）。
        // 采样率 1000 Hz 与工厂默认滤波器配置一致。
        IVector<Double> desired = Signals.gen.sineWave(2000, 10.0, 1000.0, 1.0, 0.0)
            .add(Signals.gen.sineWave(2000, 200.0, 1000.0, 0.6, 0.0));
        IVector<Double> interference = Signals.gen.sineWave(2000, 80.0, 1000.0, 0.8, 0.0)
            .add(Signals.gen.sineWave(2000, 120.0, 1000.0, 0.4, 0.0));
        IVector<Double> noise = Signals.gen.whiteNoise(2000, 0.05);
        IVector<Double> noisySignal = desired.add(interference).add(noise);

        // FiltWrapper.bandStop 在 HEAD 上忽略其参数，实际应用工厂默认
        // BandStopFilter(order=4, 50–150 Hz, fs=1000)。下方参数与该默认值一致，
        // 因此调用如实反映真实运行行为。
        IVector<Double> bandStopFiltered = Signals.filt.bandStop(noisySignal, 50.0, 150.0, 1000.0, 4);

        // 相对期望信号的残差 RMS。HEAD 上滤波后残差并未降低——见上方注意。
        // 打印数值以便你自行度量差距。
        // signalToNoiseRatio(signal, noise) 会真实使用 noise 参数；此处用残差 RMS
        // 是因为已有干净参考信号。
        double noisyRms = residualRms(desired, noisySignal);
        double filteredRms = residualRms(desired, bandStopFiltered);

        System.out.println("噪声残差 RMS: " + String.format("%.4f", noisyRms));
        System.out.println("滤波后残差 RMS: " + String.format("%.4f", filteredRms)
            + "  （HEAD 上并非改善——见注意）");

        // 通过工厂注册表使用同一滤波器
        try {
            ISignalFilter<Double> bandStopFilter = Signals.createFilter("bandstop");
            IVector<Double> factoryFiltered = bandStopFilter.process(noisySignal);
            System.out.println("工厂模式带阻滤波完成");
        } catch (Exception e) {
            System.err.println("工厂模式带阻滤波失败: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

## 辅助方法

可复用片段（非独立程序——粘贴到类体中使用）：

```java
// 生成时间轴
private static IVector<Double> generateTimeAxis(int length, double samplingRate) {
    return Linalg.range(length).multiplyByScalar(1.0 / samplingRate);
}

// 打印信号统计信息
private static void printSignalStatistics(IVector<Double> signal, String signalName) {
    System.out.println(signalName + " 统计信息:");
    System.out.println("  长度: " + signal.length());
    System.out.println("  均值: " + String.format("%.3f", signal.meanValue()));
    System.out.println("  标准差: " + String.format("%.3f", signal.stdValue()));
    System.out.println("  最大值: " + String.format("%.3f", signal.maxValue()));
    System.out.println("  最小值: " + String.format("%.3f", signal.minValue()));
    System.out.println("  方差: " + String.format("%.3f", signal.varValue()));
}

// 带阻滤波辅助方法。Signals.filt.bandStop 在 HEAD 上接收调参参数但会丢弃它们
// （见 1.3 节注意），因此辅助方法只传入信号。
private static IVector<Double> applyBandstopFilter(IVector<Double> signal) {
    return Signals.filt.bandStop(signal, 50.0, 150.0, 1000.0, 4);
}
```

---

**信号处理示例**——从基础到高级的完整学习路径！

## 相关文档

- [Signal-Processing](../Signal-Processing.md) — `Signals` 门面主题指南
- [Time-Series-Analysis](../Time-Series-Analysis.md) — 预测与时序滤波
- [Complex-Operations](../Complex-Operations.md) — FFT 结果所用的复数运算
- [Vector-Operations](../Vector-Operations.md) — 实数向量 API（`IVector`、`Linalg`）
