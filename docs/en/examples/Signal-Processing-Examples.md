# Signal Processing Examples

**English** | [简体中文](../../zh/examples/Signal-Processing-Examples.md)

Runnable end-to-end examples for the `Signals` facade — signal generation,
filtering, spectral analysis, wavelets, real-time pipelines, and factory-built
filters.

## Table of Contents

- [Quick Start](#quick-start)
- [Overview](#overview)
- [Part 1: Basic Signal Processing Examples](#part-1-basic-signal-processing-examples)
  - [1.1 Basic Signal Generation](#11-basic-signal-generation)
  - [1.2 Composite Signal Generation](#12-composite-signal-generation)
  - [1.3 Basic Filtering](#13-basic-filtering)
- [Part 2: Advanced Signal Processing Examples](#part-2-advanced-signal-processing-examples)
  - [2.1 Complete Signal Processing Workflow](#21-complete-signal-processing-workflow)
  - [2.2 Advanced Wavelet Analysis](#22-advanced-wavelet-analysis)
- [Part 3: Real-time Signal Processing](#part-3-real-time-signal-processing)
  - [3.1 Real-time Signal Processing](#31-real-time-signal-processing)
- [Part 4: Filter Functionality Examples](#part-4-filter-functionality-examples)
  - [4.1 Kalman Filtering](#41-kalman-filtering)
  - [4.2 Wiener Filtering](#42-wiener-filtering)
  - [4.3 Band-stop Filtering](#43-band-stop-filtering)
- [Helper Methods](#helper-methods)
- [See Also](#see-also)

## Quick Start

The smallest complete example — generate a sine wave, add noise, low-pass
filter, and print a statistic:

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class SignalProcessingQuickStart {
    public static void main(String[] args) {
        // 1000 samples, 50 Hz sine at 1000 Hz sampling rate
        IVector<Double> sine = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> noisy = sine.add(Signals.gen.whiteNoise(1000, 0.1));
        IVector<Double> filtered = Signals.filt.movingAverage(noisy, 5);

        System.out.println("Filtered length: " + filtered.length());
        System.out.println("Mean: " + String.format("%.3f", filtered.meanValue()));
    }
}
```

## Overview

This document provides complete usage examples of the YiShape-Math signal
processing module, from basic to advanced, helping users quickly master the
use of various signal processing functions. Feature methods live on the
`Signals.gen`, `Signals.filt`, `Signals.analyze`, `Signals.xform`, and
`Signals.plot` sub-facades.

## Part 1: Basic Signal Processing Examples

### 1.1 Basic Signal Generation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class BasicSignalGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== Basic Signal Generation ===");

        // Generate various basic waveforms
        IVector<Double> sineWave = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> cosineWave = Signals.gen.cosineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> squareWave = Signals.gen.squareWave(1000, 50.0, 1000.0, 1.0, 0.5);
        IVector<Double> triangularWave = Signals.gen.triangularWave(1000, 50.0, 1000.0, 1.0, 0.5);
        IVector<Double> sawtoothWave = Signals.gen.sawtoothWave(1000, 50.0, 1000.0, 1.0);

        // Generate noise signals
        IVector<Double> whiteNoise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> pinkNoise = Signals.gen.pinkNoise(1000, 0.1);

        // Output signal statistics
        printSignalStatistics(sineWave, "Sine Wave");
        printSignalStatistics(cosineWave, "Cosine Wave");
        printSignalStatistics(whiteNoise, "White Noise");

        System.out.println("Basic signal generation completed");
    }

    private static void printSignalStatistics(IVector<Double> signal, String signalName) {
        System.out.println(signalName + " Statistics:");
        System.out.println("  length: " + signal.length());
        System.out.println("  mean: " + String.format("%.3f", signal.meanValue()));
        System.out.println("  std: " + String.format("%.3f", signal.stdValue()));
        System.out.println("  max: " + String.format("%.3f", signal.maxValue()));
        System.out.println("  min: " + String.format("%.3f", signal.minValue()));
        System.out.println("  var: " + String.format("%.3f", signal.varValue()));
    }
}
```

### 1.2 Composite Signal Generation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.generation.ISignalGenerator;

public class CompositeSignalGenerationExample {
    public static void main(String[] args) {
        System.out.println("=== Composite Signal Generation ===");

        // Generate step signal
        IVector<Double> stepSignal = Signals.gen.stepSignal(1000, 1.0, 0.5, 1000.0);
        System.out.println("Step signal done, length: " + stepSignal.length());

        // Generate unit step signal
        IVector<Double> unitStep = Signals.gen.unitStep(1000, 0.5, 1000.0);
        System.out.println("Unit step done, length: " + unitStep.length());

        // Generate pulse signal
        IVector<Double> pulseSignal = Signals.gen.pulseSignal(1000, 1.0, 10, 10.0, 1000.0);
        System.out.println("Pulse signal done, length: " + pulseSignal.length());

        // Generate unit impulse signal
        IVector<Double> unitImpulse = Signals.gen.unitImpulse(1000, 500);
        System.out.println("Unit impulse done, length: " + unitImpulse.length());

        // Generate linear chirp signal
        IVector<Double> chirpSignal = Signals.gen.chirpSignal(1000, 10.0, 100.0, 1000.0, 1.0);
        System.out.println("Chirp signal done, length: " + chirpSignal.length());

        // Generate Dirac delta function
        IVector<Double> diracDelta = Signals.gen.diracDelta(1000, 100, 1.0);
        System.out.println("Dirac delta done, length: " + diracDelta.length());

        // Composite signal from typed generators
        ISignalGenerator.SignalType[] signalTypes = {
            ISignalGenerator.SignalType.SINE,
            ISignalGenerator.SignalType.COSINE
        };

        ISignalGenerator.SignalParameters[] parameters = {
            new ISignalGenerator.SignalParameters().frequency(10.0).amplitude(1.0).samplingRate(1000.0),
            new ISignalGenerator.SignalParameters().frequency(20.0).amplitude(0.5).samplingRate(1000.0)
        };

        IVector<Double> compositeSignal = Signals.gen.compositeSignal(signalTypes, 1000, parameters);
        System.out.println("Composite signal done, length: " + compositeSignal.length());

        // Add noise
        IVector<Double> noisySignal = Signals.gen.addNoise(
            compositeSignal,
            ISignalGenerator.SignalType.WHITE_NOISE,
            new ISignalGenerator.SignalParameters().noiseVariance(0.1).samplingRate(1000.0)
        );
        System.out.println("Noisy signal done, length: " + noisySignal.length());

        System.out.println("All composite signals generation completed");
    }
}
```

### 1.3 Basic Filtering

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

public class BasicFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== Basic Filtering ===");

        // Generate test signal
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 50.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.3);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        System.out.println("Test signal generation completed");

        // Apply various basic filters
        IVector<Double> movingAvgFiltered = Signals.filt.movingAverage(noisySignal, 5);
        System.out.println("Moving average filtering completed");

        IVector<Double> medianFiltered = Signals.filt.medianFilter(noisySignal, 5);
        System.out.println("Median filtering completed");

        IVector<Double> gaussianFiltered = Signals.filt.gaussianFilter(noisySignal, 1.0);
        System.out.println("Gaussian filtering completed");

        // Butterworth high-pass: finite at cutoff 10 Hz / order 2 / fs=1000.
        // Other cutoffs may diverge — see caution below.
        IVector<Double> highPassFiltered = Signals.filt.butterworthHighPass(noisySignal, 10.0, 1000.0, 2);
        System.out.println("Butterworth high-pass filtering completed");

        // Quality metric: residual RMS against the clean reference.
        // Signals.analyze.signalToNoiseRatio(signal, noise) honors its noise argument
        // (10*log10(mean(signal²)/mean(noise²))); residual RMS is used here because a
        // clean reference is available and lower RMS is directly interpretable.
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, movingAvgFiltered);

        System.out.println("Noisy residual RMS: " + String.format("%.4f", noisyRms));
        System.out.println("Filtered residual RMS: " + String.format("%.4f", filteredRms));
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

> **Caution**: `Signals.filt.butterworthLowPass(...)` currently diverges at HEAD.
> 8 trials on the doc's 1000-sample sine+whiteNoise(0.3) signal, order 1–4:
> max|y| ≈1e17–1e26 at cutoff 10, ≈3e153–7e227 at cutoff 80, ≈1e191–4e292 at
> cutoff 100 (order-dependent) — depending on the noise draw. Prefer
> `Signals.filt.movingAverage(...)`, `Signals.filt.gaussianFilter(...)`, or
> `Signals.filt.medianFilter(...)` (all shown above).
>
> **Caution**: `Signals.filt.butterworthHighPass(...)` is cutoff-unstable at HEAD.
> Order 2 at fs=1000 stays finite at cutoff 10 Hz (the value used above) but
> diverges at cutoff 20 Hz (max|y| ≈5e2–5e3 over 8 noise draws) and cutoff 50 Hz
> (max|y| ≈4e29–1e30 over 8 noise draws).
> Do not copy the call with other cutoffs without re-checking the output.
>
> **Caution**: `Signals.filt.bandPass(...)` currently fails at HEAD with
> `RuntimeException: Failed to apply bandpass filter` (cause: `BandpassFilter`
> fails to compute filter coefficients). Section 4.3 shows `bandStop`, which
> runs but does **not** reliably attenuate its stop-band — see the caution there.
>
> **Note**: `Signals.analyze.signalToNoiseRatio(signal, noise)` honors its `noise`
> argument and computes `10*log10(mean(signal²) / mean(noise²))`. The examples
> below use residual RMS or `peakSignalToNoiseRatio` because a clean reference is
> available and those metrics are directly interpretable as reconstruction error.
>
> **Caution**: factory-backed `Signals.filt` methods currently **discard their
> tuning arguments** and apply hardcoded factory defaults
> (`movingAverage`/`medianFilter` → window 5; `bandPass`/`bandStop` → order 4,
> 50–150 Hz at fs=1000; `kalmanFilter` → (1.0, 1.0); `wienerFilter` →
> (1.0, 0.1, 10)). Only `gaussianFilter`, `butterworthLowPass`, and
> `butterworthHighPass` forward their parameters to the constructor.
> Examples below pass arguments that match
> the actual defaults so the calls are honest about what runs.

## Part 2: Advanced Signal Processing Examples

### 2.1 Complete Signal Processing Workflow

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
        System.out.println("=== Complete Signal Processing Workflow ===");

        // 1. Generate test signal
        IVector<Double> signal1 = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> signal2 = Signals.gen.sineWave(1000, 50.0, 1000.0, 0.5, 0.0);
        IVector<Double> signal3 = Signals.gen.sineWave(1000, 100.0, 1000.0, 0.3, 0.0);
        IVector<Double> signal = signal1.add(signal2).add(signal3);

        // Add noise
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = signal.add(noise);

        // 2. Signal preprocessing
        System.out.println("\n--- Step 1: Signal Preprocessing ---");
        IVector<Double> normalized = SignalUtilities.normalize(noisySignal, -1.0, 1.0);
        IVector<Double> detrended = SignalUtilities.detrend(normalized);
        System.out.println("Preprocessing done, signal length: " + detrended.length());

        // 3. Signal filtering
        System.out.println("\n--- Step 2: Signal Filtering ---");
        IVector<Double> filtered = Signals.filt.gaussianFilter(detrended, 1.0);
        System.out.println("Filtering done");

        // 4. Spectral analysis
        // powerSpectralDensity() is broken at HEAD (ClassCastException in
        // AnalyzeWrapper casting the analyzer result — RereDoubleVector cannot
        // be cast to Tuple2); spectrum() is the working alternative.
        System.out.println("\n--- Step 3: Spectral Analysis ---");
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
            Signals.analyze.spectrum(filtered, 1000.0);
        System.out.println("Spectrum computed, bins: " + spectrumResult._2.length());

        // 5. Wavelet analysis
        System.out.println("\n--- Step 4: Wavelet Analysis ---");
        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
            filtered, WaveletType.DAUBECHIES, 4, 4.0
        );
        System.out.println("Wavelet decomposition done, levels: " + coeffs.levels);

        // 6. Feature extraction
        System.out.println("\n--- Step 5: Feature Extraction ---");
        IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(coeffs);
        System.out.println("Feature extraction done, feature count: " + features.length());

        // 7. Signal reconstruction
        System.out.println("\n--- Step 6: Signal Reconstruction ---");
        IVector<Double> reconstructed = WaveletAnalysis.inverseDiscreteWaveletTransform(
            coeffs, WaveletType.DAUBECHIES, 4.0
        );
        System.out.println("Signal reconstruction done");

        // 8. Performance evaluation
        // Inverse DWT extends at the boundary; compare the overlapping prefix
        // against the original signal (full round-trip is not length-stable).
        int n = signal.length();
        IVector<Double> reconPrefix = Linalg.zeros(n);
        for (int i = 0; i < n; i++) {
            reconPrefix.set(i, reconstructed.get(i));
        }
        System.out.println("\n--- Step 7: Performance Evaluation ---");
        // peakSignalToNoiseRatio is MSE-based and length-safe. Do not treat the
        // value as a round-trip fidelity claim — IDWT is not length-stable.
        double psnr = Signals.analyze.peakSignalToNoiseRatio(signal, reconPrefix);
        System.out.println("PSNR (prefix): " + psnr + " dB");
    }
}
```

### 2.2 Advanced Wavelet Analysis

> **Caution**: `WaveletAnalysis.waveletDenoising` / `waveletCompression` /
> `inverseDiscreteWaveletTransform` run at HEAD but are **not** faithful
> reconstructions. Measured residual RMS against the clean input *increases*
> after denoising (≈0.38 → ≈1.6–1.9 across HAAR/DAUBECHIES/MORLET), and
> Daubechies also changes the length (2054 for a 2048-sample input). The
> example prints residual RMS and prefix PSNR so you can measure the gap —
> these are not round-trip fidelity claims.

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
        System.out.println("=== Advanced Wavelet Analysis ===");

        // Generate complex test signal
        IVector<Double> signal = generateComplexTestSignal();

        // Add noise
        IVector<Double> noise = Signals.gen.whiteNoise(signal.length(), 0.15);
        IVector<Double> noisySignal = signal.add(noise);

        System.out.println("Test signal generation completed, length: " + signal.length());

        // Compare different wavelet types
        WaveletType[] waveletTypes = {
            WaveletType.HAAR,
            WaveletType.DAUBECHIES,
            WaveletType.MORLET
        };

        for (WaveletType waveletType : waveletTypes) {
            System.out.println("\n--- Using " + waveletType + " Wavelet ---");

            // Wavelet decomposition
            WaveletCoefficients coeffs = Signals.xform.discreteWaveletTransform(
                noisySignal, waveletType, 5, getWaveletParameter(waveletType)
            );

            // Wavelet denoising
            IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
                noisySignal, waveletType, 5, 0.1, getWaveletParameter(waveletType)
            );

            // Wavelet compression
            IVector<Double> compressed = WaveletAnalysis.waveletCompression(
                noisySignal, waveletType, 5, 0.3, getWaveletParameter(waveletType)
            );

            // Wavelet packet transform
            WaveletAnalysis.WaveletPacketTree packetTree = WaveletAnalysis.waveletPacketTransform(
                noisySignal, waveletType, 4, getWaveletParameter(waveletType)
            );

            // Analyze results
            analyzeWaveletResults(signal, noisySignal, denoised, compressed, coeffs, waveletType);
        }

        // Continuous wavelet transform analysis
        System.out.println("\n--- Continuous Wavelet Transform Analysis ---");
        performContinuousWaveletAnalysis(noisySignal);
    }

    private static IVector<Double> generateComplexTestSignal() {
        // Complex signal with transients and frequency modulation
        IVector<Double> baseSignal1 = Signals.gen.sineWave(2048, 20.0, 2048.0, 1.0, 0.0);
        IVector<Double> baseSignal2 = Signals.gen.sineWave(2048, 60.0, 2048.0, 0.8, 0.0);
        IVector<Double> baseSignal3 = Signals.gen.sineWave(2048, 120.0, 2048.0, 0.6, 0.0);
        IVector<Double> baseSignal = baseSignal1.add(baseSignal2).add(baseSignal3);

        // Add frequency modulated signal
        IVector<Double> fmSignal = Signals.gen.chirpSignal(2048, 10.0, 50.0, 2048.0, 0.5);

        // Add transient signals
        IVector<Double> transient1 = Signals.gen.diracDelta(2048, 512, 2.0);
        IVector<Double> transient2 = Signals.gen.diracDelta(2048, 1024, 1.5);
        IVector<Double> transient3 = Signals.gen.diracDelta(2048, 1536, 1.8);

        return baseSignal.add(fmSignal).add(transient1).add(transient2).add(transient3);
    }

    private static double getWaveletParameter(WaveletType waveletType) {
        switch (waveletType) {
            case DAUBECHIES:
                return 4.0;  // db4
            case MORLET:
                return 5.0;  // center frequency
            case GAUSSIAN:
                return 2.0;  // Gaussian order
            default:
                return 0.0;
        }
    }

    private static void analyzeWaveletResults(IVector<Double> original, IVector<Double> noisy,
                                            IVector<Double> denoised, IVector<Double> compressed,
                                            WaveletCoefficients coeffs,
                                            WaveletType waveletType) {
        // Residual RMS against the clean reference. Denoised / compressed
        // vectors may be longer than the input (Daubechies boundary extension),
        // so compare on the overlapping prefix.
        double originalRms = residualRms(original, noisy);
        double denoisedRms = residualRms(original, alignLength(original, denoised));
        double compressedRms = residualRms(original, alignLength(original, compressed));

        // Peak SNR is MSE-based and length-safe once aligned
        double originalPSNR = Signals.analyze.peakSignalToNoiseRatio(original, noisy);
        double denoisedPSNR = Signals.analyze.peakSignalToNoiseRatio(original, alignLength(original, denoised));
        double compressedPSNR = Signals.analyze.peakSignalToNoiseRatio(original, alignLength(original, compressed));

        // Wavelet energy analysis
        IVector<Double> energy = WaveletAnalysis.waveletEnergyAnalysis(coeffs);

        // Wavelet feature extraction
        IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(coeffs);

        System.out.println("Wavelet type: " + waveletType);
        System.out.println("Original residual RMS: " + String.format("%.4f", originalRms));
        System.out.println("Denoised residual RMS: " + String.format("%.4f", denoisedRms));
        System.out.println("Compressed residual RMS: " + String.format("%.4f", compressedRms));
        System.out.println("Original PSNR: " + String.format("%.2f", originalPSNR) + " dB");
        System.out.println("Denoised PSNR: " + String.format("%.2f", denoisedPSNR) + " dB");
        System.out.println("Compressed PSNR: " + String.format("%.2f", compressedPSNR) + " dB");
        System.out.println("Wavelet energy: " + energy);
        System.out.println("Wavelet feature count: " + features.length());
    }

    private static void performContinuousWaveletAnalysis(IVector<Double> signal) {
        // Generate scale array
        IVector<Double> scales = Linalg.linspace(1.0, 100.0, 50);

        // Continuous wavelet transform
        IMatrix<Double> cwt = WaveletAnalysis.continuousWaveletTransform(
            signal, WaveletType.MORLET, scales, 5.0
        );

        System.out.println("Continuous wavelet transform done");
        System.out.println("CWT matrix size: " + cwt.getRowNum() + " x " + cwt.getColNum());
        System.out.println("Scale range: " + scales.get(0) + " - " + scales.get(scales.length() - 1));

        // Analyze CWT results
        double maxCWT = cwt.max();
        double minCWT = cwt.min();
        System.out.println("CWT max: " + String.format("%.3f", maxCWT));
        System.out.println("CWT min: " + String.format("%.3f", minCWT));
    }

    /** Align to the reference length via the overlapping prefix. */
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

## Part 3: Real-time Signal Processing

### 3.1 Real-time Signal Processing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple3;

public class RealTimeSignalProcessingExample {
    public static void main(String[] args) {
        System.out.println("=== Real-time Signal Processing ===");

        // Simulate real-time signal processing
        int bufferSize = 512;
        int numBuffers = 20;
        double samplingRate = 1000.0;

        // Initialize filter state
        IVector<Double> previousBuffer = Linalg.zeros(bufferSize);

        for (int buffer = 0; buffer < numBuffers; buffer++) {
            System.out.println("\n--- Processing Buffer " + (buffer + 1) + " ---");

            // Generate signal for current buffer
            IVector<Double> currentSignal = generateRealTimeSignal(buffer, bufferSize, samplingRate);

            // Add noise
            IVector<Double> noise = Signals.gen.whiteNoise(bufferSize, 0.05);
            IVector<Double> noisySignal = currentSignal.add(noise);

            // Real-time filtering
            IVector<Double> filtered = performRealTimeFiltering(noisySignal, previousBuffer);

            // Real-time spectral analysis
            RealTimeSpectralResult spectralResult = performRealTimeSpectralAnalysis(filtered, samplingRate);

            // Real-time feature extraction
            IVector<Double> features = performRealTimeFeatureExtraction(filtered, spectralResult);

            // Real-time detection
            RealTimeDetectionResult detectionResult = performRealTimeDetection(filtered);

            // Output results
            System.out.println("Signal length: " + filtered.length());
            System.out.println("Dominant frequency: " + String.format("%.1f", spectralResult.dominantFreq) + " Hz");
            System.out.println("Signal power: " + String.format("%.3f", spectralResult.power));
            System.out.println("Detected peaks: " + detectionResult.peakCount);
            System.out.println("Feature count: " + features.length());

            // Update state
            previousBuffer = filtered.copy();
        }
    }

    private static IVector<Double> generateRealTimeSignal(int bufferIndex, int bufferSize, double samplingRate) {
        // Time-varying signal
        double baseFreq = 50.0 + bufferIndex * 2.0;  // increasing frequency
        double amplitude = 1.0 + 0.1 * Math.sin(bufferIndex * 0.1);  // amplitude modulation

        return Signals.gen.sineWave(
            bufferSize,
            baseFreq,
            samplingRate,
            amplitude,
            0.0
        );
    }

    private static IVector<Double> performRealTimeFiltering(IVector<Double> signal, IVector<Double> previousBuffer) {
        // Simple moving average filtering
        return Signals.filt.movingAverage(signal, 5);
    }

    private static RealTimeSpectralResult performRealTimeSpectralAnalysis(IVector<Double> signal, double samplingRate) {
        // powerSpectralDensity() is broken at HEAD (ClassCastException in
        // AnalyzeWrapper casting the analyzer result — RereDoubleVector cannot
        // be cast to Tuple2); spectrum() is the working alternative.
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
            Signals.analyze.spectrum(signal, samplingRate);

        IVector<Double> frequencies = spectrumResult._1;
        IVector<Double> magnitudes = spectrumResult._2;

        // Find dominant frequency from the magnitude spectrum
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

        // Time domain features
        features.add(signal.meanValue());
        features.add(signal.stdValue());
        features.add(signal.maxValue());
        features.add(signal.minValue());

        // Frequency domain features
        features.add(spectralResult.dominantFreq);
        features.add(spectralResult.power);

        // Convert to vector
        double[] featureArray = new double[features.size()];
        for (int i = 0; i < features.size(); i++) {
            featureArray[i] = features.get(i);
        }

        return Linalg.vector(featureArray);
    }

    private static RealTimeDetectionResult performRealTimeDetection(IVector<Double> signal) {
        // Peak detection
        int[] peaks = SignalUtilities.detectPeaks(signal, 0.3, 20);

        // Zero crossing detection
        int[] zeroCrossings = SignalUtilities.detectZeroCrossings(signal);

        return new RealTimeDetectionResult(peaks.length, zeroCrossings.length);
    }

    // Result classes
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

## Part 4: Filter Functionality Examples

### 4.1 Kalman Filtering

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class KalmanFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== Kalman Filtering ===");

        // Generate noisy test signal
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        // Apply Kalman filtering
        // Arguments match the factory default KalmanFilter(1.0, 1.0) — the wrapper
        // currently discards them (see caution in 1.3).
        IVector<Double> kalmanFiltered = Signals.filt.kalmanFilter(noisySignal, 1.0, 1.0);

        // Residual RMS against the clean reference (lower is better).
        // signalToNoiseRatio(signal, noise) honors its noise argument; residual RMS
        // is used here because a clean reference is available.
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, kalmanFiltered);

        System.out.println("Noisy residual RMS: " + String.format("%.4f", noisyRms));
        System.out.println("Filtered residual RMS: " + String.format("%.4f", filteredRms));

        // Same filter via the factory registry
        try {
            ISignalFilter<Double> kalmanFilter = Signals.createFilter("kalman");
            IVector<Double> factoryFiltered = kalmanFilter.process(noisySignal);
            System.out.println("Factory Kalman filtering completed");
        } catch (Exception e) {
            System.err.println("Factory Kalman filtering failed: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

### 4.2 Wiener Filtering

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class WienerFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== Wiener Filtering ===");

        // Generate noisy test signal
        IVector<Double> cleanSignal = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = cleanSignal.add(noise);

        // Apply Wiener filtering
        IVector<Double> wienerFiltered = Signals.filt.wienerFilter(noisySignal, 1.0, 0.1, 10);

        // Residual RMS against the clean reference (lower is better).
        // signalToNoiseRatio(signal, noise) honors its noise argument; residual RMS
        // is used here because a clean reference is available.
        double noisyRms = residualRms(cleanSignal, noisySignal);
        double filteredRms = residualRms(cleanSignal, wienerFiltered);

        System.out.println("Noisy residual RMS: " + String.format("%.4f", noisyRms));
        System.out.println("Filtered residual RMS: " + String.format("%.4f", filteredRms));

        // Same filter via the factory registry
        try {
            ISignalFilter<Double> wienerFilter = Signals.createFilter("wiener");
            IVector<Double> factoryFiltered = wienerFilter.process(noisySignal);
            System.out.println("Factory Wiener filtering completed");
        } catch (Exception e) {
            System.err.println("Factory Wiener filtering failed: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

### 4.3 Band-stop Filtering

> **Caution**: `Signals.filt.bandStop(...)` / `Signals.createFilter("bandstop")` run
> without error at HEAD, but `BandStopFilter(order=4, 50–150 Hz, fs=1000)` does
> **not** behave as a band-stop. Measured on unit-amplitude tones: an 80 Hz tone
> inside the stop-band is only reduced RMS 0.707 → 0.618, while a 200 Hz tone in
> the pass-band is reduced to 0.230. The example below shows the call shape and
> the factory path; do not treat the residual figures as a filtering-quality claim.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.filter.ISignalFilter;

public class BandStopFilteringExample {
    public static void main(String[] args) {
        System.out.println("=== Band-stop Filtering ===");

        // Desired: 10 Hz + 200 Hz. Interference: 80 Hz + 120 Hz (inside the stop-band).
        // Sampling 1000 Hz matches the factory default filter configuration.
        IVector<Double> desired = Signals.gen.sineWave(2000, 10.0, 1000.0, 1.0, 0.0)
            .add(Signals.gen.sineWave(2000, 200.0, 1000.0, 0.6, 0.0));
        IVector<Double> interference = Signals.gen.sineWave(2000, 80.0, 1000.0, 0.8, 0.0)
            .add(Signals.gen.sineWave(2000, 120.0, 1000.0, 0.4, 0.0));
        IVector<Double> noise = Signals.gen.whiteNoise(2000, 0.05);
        IVector<Double> noisySignal = desired.add(interference).add(noise);

        // FiltWrapper.bandStop ignores its arguments at HEAD and applies the factory
        // default BandStopFilter(order=4, 50–150 Hz, fs=1000). Arguments below match
        // that default so the call is honest about what actually runs.
        IVector<Double> bandStopFiltered = Signals.filt.bandStop(noisySignal, 50.0, 150.0, 1000.0, 4);

        // Residual RMS against the DESIRED signal. At HEAD the filtered residual
        // is NOT lower — see the caution above. Printed so you can measure the gap.
        // signalToNoiseRatio(signal, noise) honors its noise argument; residual RMS
        // is used here because a clean reference is available.
        double noisyRms = residualRms(desired, noisySignal);
        double filteredRms = residualRms(desired, bandStopFiltered);

        System.out.println("Noisy residual RMS: " + String.format("%.4f", noisyRms));
        System.out.println("Filtered residual RMS: " + String.format("%.4f", filteredRms)
            + "  (not an improvement at HEAD — see caution)");

        // Same filter via the factory registry
        try {
            ISignalFilter<Double> bandStopFilter = Signals.createFilter("bandstop");
            IVector<Double> factoryFiltered = bandStopFilter.process(noisySignal);
            System.out.println("Factory band-stop filtering completed");
        } catch (Exception e) {
            System.err.println("Factory band-stop filtering failed: " + e.getMessage());
        }
    }

    private static double residualRms(IVector<Double> reference, IVector<Double> actual) {
        IVector<Double> err = reference.sub(actual);
        return err.norm2Value() / Math.sqrt(err.length());
    }
}
```

## Helper Methods

Reusable fragments (not standalone — paste into a class body):

```java
// Generate a time axis
private static IVector<Double> generateTimeAxis(int length, double samplingRate) {
    return Linalg.range(length).multiplyByScalar(1.0 / samplingRate);
}

// Print signal statistics
private static void printSignalStatistics(IVector<Double> signal, String signalName) {
    System.out.println(signalName + " Statistics:");
    System.out.println("  length: " + signal.length());
    System.out.println("  mean: " + String.format("%.3f", signal.meanValue()));
    System.out.println("  std: " + String.format("%.3f", signal.stdValue()));
    System.out.println("  max: " + String.format("%.3f", signal.maxValue()));
    System.out.println("  min: " + String.format("%.3f", signal.minValue()));
    System.out.println("  var: " + String.format("%.3f", signal.varValue()));
}

// Band-stop filtering helper. Signals.filt.bandStop takes tuning args but
// discards them at HEAD (see caution in 1.3), so the helper only passes the signal.
private static IVector<Double> applyBandstopFilter(IVector<Double> signal) {
    return Signals.filt.bandStop(signal, 50.0, 150.0, 1000.0, 4);
}
```

---

**Signal Processing Examples** — complete learning path from basic to advanced!

## See Also

- [Signal-Processing](../Signal-Processing.md) — topic guide for the `Signals` facade
- [Time-Series-Analysis](../Time-Series-Analysis.md) — forecasting and time-series filtering
- [Complex-Operations](../Complex-Operations.md) — complex arithmetic used by FFT results
- [Vector-Operations](../Vector-Operations.md) — real vector API (`IVector`, `Linalg`)
