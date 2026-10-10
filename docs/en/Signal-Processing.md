# Signal Processing Module Documentation

**English** | [简体中文](../zh/Signal-Processing.md)

Digital signal processing through the `Signals` facade — generation, filtering,
analysis, and transforms, with factory and strategy patterns for extensibility.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
- [Subpackage Structure](#subpackage-structure)
- [Main Features](#main-features)
  - [1. Signal Generation](#1-signal-generation)
  - [2. Signal Filtering](#2-signal-filtering)
  - [3. Signal Analysis](#3-signal-analysis)
  - [4. Signal Utilities](#4-signal-utilities)
  - [5. Wavelet Analysis](#5-wavelet-analysis)
  - [6. Fast Fourier Transform (FFT)](#6-fast-fourier-transform-fft)
  - [7. Complex Number Operations](#7-complex-number-operations)
  - [8. Extensibility: Custom Transforms and Processors](#8-extensibility-custom-transforms-and-processors)
- [Usage Examples](#usage-examples)
- [Performance Features](#performance-features)
- [Notes](#notes)
- [Python Library Functionality Comparison](#python-library-functionality-comparison)
- [Best Practices](#best-practices)
- [FAQ](#faq)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The YiShape-Math signal processing module provides a complete set of digital
signal processing functions, including signal generation, filtering, analysis,
and transformation. The module uses factory and strategy patterns for
extensibility and flexibility.

## Quick Start

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.util.Tuple3;

public class SignalQuickStart {
    public static void main(String[] args) {
        // 1000 samples, 50 Hz sine at 1000 Hz sampling rate, amplitude 2
        IVector<Double> sine = Signals.gen.sineWave(1000, 50.0, 1000.0, 2.0, 0.0);
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisy = sine.add(noise);

        // Gaussian smoothing: sigma 1.0 (stable at HEAD; sigma is honored)
        IVector<Double> filtered = Signals.filt.gaussianFilter(noisy, 1.0);

        // Spectrum: frequency / magnitude / phase
        Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrum =
                Signals.analyze.spectrum(filtered, 1000.0);
        System.out.println("Filtered length: " + filtered.length());
        // Amplitude stays O(1) — this is the stability check (see caution below)
        System.out.println("Filtered max|y|: " + filtered.abs().maxValue());
        System.out.println("Spectrum bins: " + spectrum._2.length());
    }
}
```

> **Caution**: this Quick Start deliberately avoids `Signals.filt.butterworthLowPass(...)`.
> That call currently diverges at HEAD — on the 1000-sample sine+noise signal
> above, order 4 at cutoff 200 Hz / fs 1000 Hz gives max|y| ≈4e307–9e307 over 6
> noise draws (one draw overflowed to Infinity). The diverged array still has the
> right length, so a length-only check exits 0 and hides the failure; that is why
> the example prints `max|y|` instead. `Signals.filt.gaussianFilter(noisy, 1.0)`
> stays at max|y| ≈2.24–2.40 over 10 independent runs. The same holds for
> `Signals.filt.movingAverage(...)` (max|y| ≈2.11–2.17) and
> `Signals.filt.medianFilter(...)` (max|y| ≈2.13–2.29) on the same input.

## Core Classes

### Signals Class

Signal processing entry factory class providing a unified signal processing
interface that encapsulates core functions such as signal generation, filtering,
analysis, and transformation. Feature methods live on the `gen`, `filt`,
`analyze`, `xform`, and `plot` sub-facades.

### ISignalProcessor Interface

Base interface for signal processors, defining standard interfaces for
one-dimensional and two-dimensional signal processing.

### ISignalFilter Interface

Signal filter interface, defining standard interfaces and framework for filters.

### ISignalAnalyzer Interface

Signal analyzer interface providing spectral analysis, power spectral density,
autocorrelation, cross-correlation and other functions.

### ISignalGenerator Interface

Signal generator interface supporting generation of various signal types.

### ISignalTransform Interface

Signal transform interface, defining standard interfaces for signal
transformation.

### SignalProcessorFactory Class

Signal processor factory class using singleton pattern to manage creation of all
signal processors.

### TimeSeriesFiltering Class

Time series filtering class providing filtering functionality for time series
data.

### SignalUtilities Class

Signal utilities class providing various signal processing utility functions
including window functions, resampling, signal concatenation, signal detection,
etc.

### WaveletAnalysis Class

Wavelet analysis class providing various wavelet transform functionality
including Continuous Wavelet Transform (CWT), Discrete Wavelet Transform (DWT),
Wavelet Packet Transform, etc.

### RereFFT Class

Fast Fourier Transform class providing FFT and IFFT functionality, as well as
related spectral analysis functions.

### Complex Class

Complex number class providing complex number operations, supporting various
complex mathematical operations.

### RereDCT Class

Discrete Cosine Transform class providing various types of DCT transforms for
signal compression and frequency domain analysis.

### RereHilbert Class

Hilbert Transform class providing Hilbert transform and analytic signal analysis
functionality.

### SignalPlots Class

Signal visualization class providing signal data visualization functionality.

## Subpackage Structure

### 1. analysis Package — Signal Analysis Interfaces

**Role**: defines the standard interfaces and framework for signal analysis.

**Core classes**:
- `ISignalAnalyzer<T>` — signal analyzer interface
  - supports many analysis types: spectrum, power spectrum, autocorrelation,
    cross-correlation, coherence, envelope, instantaneous frequency,
    time-frequency analysis
  - provides analysis parameter configuration and result wrapping
  - supports batch analysis and comparison analysis

### 2. core Package — Core Framework

**Role**: core framework and base types for signal processing.

**Core classes**:
- `ISignalProcessor<T>` — base signal processor interface
  - defines one- and two-dimensional signal processing interfaces
  - provides parameter validation and processor management
- `AbstractSignalProcessor<T>` — abstract signal processor base class
  - template-method pattern with a standard processing pipeline
  - pre-process / core-process / post-process skeleton
  - input/output validation and error handling
- `SignalProcessingException` — signal processing exception type

### 3. factory Package — Factory Pattern

**Role**: creation and management of signal processors.

**Core classes**:
- `SignalProcessorFactory` — signal processor factory
  - singleton management of processor creation
  - plugin-style registration of new processor implementations
  - query processors by category
  - create transformers, filters, generators, and analyzers

### 4. filter Package — Filter Implementations

**Role**: concrete implementations of advanced filters.

**Core classes**:
- `ISignalFilter<T>` — signal filter interface
  - filter type and implementation type enums
  - filter coefficients and frequency response
  - FIR and IIR filters
- `ChebyshevFilter` — Chebyshev filter implementation
  - Type I and Type II Chebyshev filters
  - low-pass, high-pass, band-pass, and band-stop filtering
  - filter coefficient calculation and frequency response analysis
- `EllipticFilter` — elliptic filter implementation

### 5. generation Package — Signal Generation Interfaces

**Role**: standard interfaces for signal generation.

**Core classes**:
- `ISignalGenerator<T>` — signal generator interface
  - many signal types: sine, cosine, square, triangle, sawtooth, pulse, chirp,
    noise
  - signal parameter configuration and validation
  - multi-component signal generation and noise addition

### 6. transform Package — Signal Transform Implementations

**Role**: concrete implementations of signal transforms.

**Core classes**:
- `ISignalTransform<T, R>` — signal transform interface
  - forward and inverse transform interfaces
  - one- and two-dimensional transforms
  - transform kernel size and length support checks
- `ChirpZTransform` — Chirp-Z transform implementation
  - efficiently evaluates the Z-transform along arbitrary paths in the complex
    plane
  - especially suited to high-resolution spectral analysis
  - frequency range and log-frequency sweeps
- `WalshHadamardTransform` — Walsh-Hadamard transform
- `ZTransform` — Z-transform implementation

## Main Features

### 1. Signal Generation

#### 1.1 Basic Waveform Generation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;

// Sine wave
IVector<Double> sineWave = Signals.gen.sineWave(
        1000,      // signal length
        50.0,      // frequency (Hz)
        1000.0,    // sampling rate (Hz)
        1.0,       // amplitude
        0.0        // phase (radians)
);

// Cosine wave
IVector<Double> cosineWave = Signals.gen.cosineWave(1000, 50.0, 1000.0, 1.0, 0.0);

// Square wave
IVector<Double> squareWave = Signals.gen.squareWave(
        1000,      // signal length
        50.0,      // frequency (Hz)
        1000.0,    // sampling rate (Hz)
        1.0,       // amplitude
        0.5        // duty cycle (0-1)
);

// Triangular wave
IVector<Double> triangularWave = Signals.gen.triangularWave(
        1000, 50.0, 1000.0, 1.0, 0.5   // 0.5 for a symmetric triangular wave
);

// Sawtooth wave
IVector<Double> sawtoothWave = Signals.gen.sawtoothWave(1000, 50.0, 1000.0, 1.0);
```

Factory-pattern creation of signal generators:

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.math.signal.generation.ISignalGenerator;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalType;
import com.yishape.lab.math.signal.generation.ISignalGenerator.SignalParameters;

// Built-in generator names: "sine", "cosine", "square", "triangle",
// "sawtooth", "noise", "chirp", "pulse", "signal"
try {
    SignalProcessorFactory factory = SignalProcessorFactory.getInstance();

    ISignalGenerator<Double> sineGenerator = factory.createGenerator("sine");
    ISignalGenerator<Double> squareGenerator = factory.createGenerator("square");
    ISignalGenerator<Double> noiseGenerator = factory.createGenerator("noise");

    // Parameterized generation
    SignalParameters params = new SignalParameters()
            .amplitude(1.0)
            .frequency(50.0)
            .phase(0.0)
            .samplingRate(1000.0)
            .dutyCycle(0.5);

    IVector<Double> sineSignal = sineGenerator.generate(SignalType.SINE, 1000, params);
    IVector<Double> squareSignal = squareGenerator.generate(SignalType.SQUARE, 1000, params);
    IVector<Double> noiseSignal = noiseGenerator.generate(SignalType.WHITE_NOISE, 1000, params);

    System.out.println("Factory generator creation succeeded");
    System.out.println("Sine signal length: " + sineSignal.length());
    System.out.println("Square signal length: " + squareSignal.length());
    System.out.println("Noise signal length: " + noiseSignal.length());
} catch (Exception e) {
    System.err.println("Factory generator creation failed: " + e.getMessage());
}
```

Generator chain pattern for composite signals:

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
            throw new IllegalArgumentException("types, generators, and params must have the same length");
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
System.out.println("Composite signal length: " + compositeSignal.length());
```

#### 1.2 Noise Signal Generation

```java
// White noise
IVector<Double> whiteNoise = Signals.gen.whiteNoise(
    1000,      // signal length
    0.1        // noise power
);

// Pink noise
IVector<Double> pinkNoise = Signals.gen.pinkNoise(
    1000,      // signal length
    0.1        // noise power
);
```

#### 1.3 Composite Signal Generation

```java
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.generation.ISignalGenerator;

// Composite signal (superposition of sine waves)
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

// Add noise
IVector<Double> noisySignal = Signals.gen.addNoise(
    compositeSignal,
    ISignalGenerator.SignalType.WHITE_NOISE,
    new ISignalGenerator.SignalParameters().noiseVariance(0.1).samplingRate(1000.0)
);
```

#### 1.4 Special Signal Generation

```java
// Step signal
IVector<Double> stepSignal = Signals.gen.stepSignal(1000, 1.0, 0.5, 1000.0);

// Unit step signal
IVector<Double> unitStep = Signals.gen.unitStep(1000, 0.5, 1000.0);

// Pulse signal
IVector<Double> pulseSignal = Signals.gen.pulseSignal(1000, 1.0, 10, 10.0, 1000.0);

// Unit impulse signal
IVector<Double> unitImpulse = Signals.gen.unitImpulse(1000, 500);

// Linear chirp signal
IVector<Double> chirpSignal = Signals.gen.chirpSignal(1000, 10.0, 100.0, 1000.0, 1.0);

// Dirac delta
IVector<Double> diracDelta = Signals.gen.diracDelta(1000, 100, 1.0);
```

### 2. Signal Filtering

#### Algorithm Principles

Filtering is **a weighted average of the signal value at each time step**; the
weights are determined by the filter type.

**Time-domain view**:
- Moving average: arithmetic mean of the N points in the window, equal weights
- Gaussian filter: Gaussian weighting inside the window (center points weigh
  more, edges less)
- Median filter: median of the sorted window values, **robust to impulse noise
  (spikes)**

**Frequency-domain view**:
A filter lets some frequencies pass (pass-band) and blocks others (stop-band):
- **Low-pass**: keep low frequencies, remove high ones (smoothing, denoising)
- **High-pass**: keep high frequencies, remove low ones (baseline drift removal,
  edge detection)
- **Band-pass**: keep only one frequency band (extract a specific component)
- **Band-stop**: remove one frequency band (mains interference at 50/60 Hz)

**What filter order means**: higher order gives a steeper transition between
pass-band and stop-band (closer to an ideal filter), at the cost of more
computation and possibly worse numerical stability. Butterworth filters are
maximally flat in the pass-band (no ripple).

**Filter Selection Guide**:

| Need | Recommended filter |
|------|--------------------|
| General denoising / smoothing | Moving average or Gaussian filter |
| Remove impulse noise | Median filter |
| Denoise while preserving edges | Gaussian filter (better than moving average) |
| Extract a specific frequency band | Butterworth band-pass / band-stop (see caution) |
| Remove baseline drift | Butterworth high-pass (see caution) |
| Optimal tracking of a time-varying signal | Kalman filter |

> **Caution**: the Butterworth rows name a broken API family at HEAD.
> `Signals.filt.bandPass(...)` always throws `RuntimeException: Failed to apply
> bandpass filter` (`FiltWrapper.bandPass` → `BandpassFilter` fails to compute
> coefficients; the cutoff arguments are also discarded factory-side).
> `Signals.filt.bandStop(...)` runs but is not a band-stop — on unit-amplitude
> tones an 80 Hz tone in the nominal stop-band is only reduced RMS 0.707 → 0.618
> while a 200 Hz pass-band tone drops to 0.230.
> `Signals.filt.butterworthHighPass(...)` is cutoff-unstable (finite at
> cutoff 10 Hz / order 2 / fs 1000, but diverges at cutoff 20 Hz: max|y| ≈5e2–5e3,
> and cutoff 50 Hz: max|y| ≈4e29–1e30 over 8 noise draws).
> For band selection at HEAD, prefer narrowing via `Signals.analyze.spectrum(...)`
> on a `Signals.filt.gaussianFilter(...)` / `Signals.filt.movingAverage(...)`-smoothed
> signal; those two were measured stable (max|y| ≈2.24–2.40 and ≈2.11–2.17).

#### 2.1 Basic Filtering Methods

```java
import com.yishape.lab.math.signal.Signals;

// Moving average filtering
IVector<Double> filtered = Signals.filt.movingAverage(signal, 5);

// Median filtering
IVector<Double> medianFiltered = Signals.filt.medianFilter(signal, 5);

// Gaussian filtering
IVector<Double> gaussianFiltered = Signals.filt.gaussianFilter(signal, 1.0);
```

#### Filter Selection Guide

| Need | Recommended filter | Key parameters |
|------|--------------------|----------------|
| General denoising / smoothing | Moving average | window size (larger = smoother) |
| Remove impulse noise (spikes) | Median filter | window size |
| Denoise while preserving edges | Gaussian filter | σ (larger = smoother) |
| Extract low frequencies (remove high) | Butterworth low-pass (unstable — see caution) | `cutoffFreq`, `order` |
| Extract high frequencies (remove low / baseline drift) | Butterworth high-pass (cutoff-unstable — see caution) | `cutoffFreq`, `order` |
| Keep only one frequency band | Butterworth band-pass (broken — see caution) | `lowFreq`, `highFreq`, `order` |
| Remove mains interference 50/60 Hz | Butterworth band-stop (not a real band-stop — see caution) | `lowFreq`, `highFreq`, `order` |
| Optimal tracking of a dynamic system | Kalman filter | `processNoise`, `measurementNoise` |

> **Caution**: the four Butterworth rows are API-shape references, not runnable
> recommendations. `FiltWrapper.butterworthLowPass` (→ `ButterworthFilter`
> low-pass) diverges for essentially all tested cutoffs — order 4 / cutoff 200 Hz
> / fs 1000 Hz gave max|y| ≈4e307–9e307 over 6 noise draws here, and batch probing
> recorded ≈1e17–1e26 (cutoff 10) through ≈1e191–4e292 (cutoff 100) across orders
> 1–4. `FiltWrapper.butterworthHighPass` is stable only near cutoff 10 Hz at
> fs 1000 / order 2 (max|y| ≈2.65–3.24 over 6 draws) and diverges at higher
> cutoffs. `FiltWrapper.bandPass` always throws; `FiltWrapper.bandStop` discards
> its tuning arguments and does not attenuate its nominal stop-band.
> Working alternatives actually run against `target/classes`:
> `Signals.filt.gaussianFilter(signal, 1.0)` → max|y| ≈2.24–2.40,
> `Signals.filt.movingAverage(signal, 5)` → ≈2.11–2.17,
> `Signals.filt.medianFilter(signal, 5)` → ≈2.13–2.29 (1000-sample sine+noise).

**Parameter quick reference**:
- Cutoff frequency `cutoffFreq`: usually 1.2–2× the highest signal frequency
- Sampling rate `samplingRate`: must be > 2× the highest signal frequency
  (Nyquist)
- Order `order`: higher is steeper, but more computation and worse stability
  (typically 2–6)

#### 2.2 Frequency Domain Filtering Methods

> **Caution**: the four calls below are shown for API shape only — do not treat
> them as runnable recipes at HEAD. Measured on a 1000-sample sine+whiteNoise
> signal against `target/classes`:
> `Signals.filt.butterworthLowPass(signal, 200.0, 1000.0, 4)` diverges
> (max|y| ≈4e307–9e307 over 6 noise draws, one overflow to Infinity; batch
> probing across orders 1–4 recorded ≈1e17–1e26 at cutoff 10 and ≈1e191–4e292 at
> cutoff 100 — `FiltWrapper.butterworthLowPass` → `ButterworthFilter` low-pass).
> `Signals.filt.butterworthHighPass(signal, 10.0, 1000.0, 2)` stays finite near
> cutoff 10 Hz (max|y| ≈2.65–3.24 over 6 draws) but diverges at cutoff 20 Hz
> (≈5e2–5e3) and 50 Hz (≈4e29–1e30 over 8 draws) — `FiltWrapper.butterworthHighPass`.
> `Signals.filt.bandPass(...)` always throws `RuntimeException: Failed to apply
> bandpass filter` (`FiltWrapper.bandPass` constructs a Butterworth with
> cutoff = nyquist via the factory and fails to compute coefficients).
> `Signals.filt.bandStop(...)` runs but is not a band-stop (`FiltWrapper.bandStop`
> discards its arguments; unit-tone test: 80 Hz stop-band tone RMS 0.707 → 0.618,
> 200 Hz pass-band tone → 0.230).
> Stable alternatives that were actually run on the same input:
> `Signals.filt.gaussianFilter(signal, 1.0)` (max|y| ≈2.24–2.40),
> `Signals.filt.movingAverage(signal, 5)` (≈2.11–2.17),
> `Signals.filt.medianFilter(signal, 5)` (≈2.13–2.29).

```java
// Butterworth low-pass filtering
// DIVERGES AT HEAD — API shape only; prefer gaussianFilter/movingAverage
IVector<Double> lowPassFiltered = Signals.filt.butterworthLowPass(
    signal, 50.0, 1000.0, 1   // signal, cutoff frequency, sampling rate, order
);

// Butterworth high-pass filtering
// CUTOFF-UNSTABLE AT HEAD — finite near cutoff 10 Hz / order 2 / fs 1000 only
IVector<Double> highPassFiltered = Signals.filt.butterworthHighPass(
    signal, 10.0, 1000.0, 1
);

// Band-pass filtering
// ALWAYS THROWS AT HEAD — BandpassFilter cannot compute coefficients
IVector<Double> bandPassFiltered = Signals.filt.bandPass(
    signal, 10.0, 50.0, 1000.0, 1   // signal, low cutoff, high cutoff, sampling rate, order
);

// Band-stop filtering
// RUNS BUT NOT A BAND-STOP AT HEAD — tuning args discarded, stop-band not attenuated
IVector<Double> bandStopFiltered = Signals.filt.bandStop(
    signal, 45.0, 55.0, 1000.0, 1   // signal, low cutoff, high cutoff, sampling rate, order
);
```

#### 2.3 Filter Functionality

```java
// Kalman filtering
IVector<Double> kalmanFiltered = Signals.filt.kalmanFilter(
    signal, 1.0, 1.0   // signal, process noise variance, measurement noise variance
);

// Wiener filtering
IVector<Double> wienerFiltered = Signals.filt.wienerFilter(
    signal, 1.0, 0.1, 10   // signal, signal power, noise power, filter length
);
```

Advanced filter interface:

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.filter.ChebyshevFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter.FilterType;
import com.yishape.lab.math.signal.filter.ISignalFilter.FilterImplementation;

try {
    ChebyshevFilter chebyshevFilter = new ChebyshevFilter(
        ChebyshevFilter.ChebyshevType.TYPE_I,   // Type I Chebyshev filter
        4,                                      // filter order
        50.0,                                   // cutoff frequency
        1000.0,                                 // sampling rate
        0.5                                     // ripple (dB)
    );

    // Apply the filter
    IVector<Double> chebyshevFiltered = chebyshevFilter.filter(signal);

    // Filter information
    System.out.println("Filter type: " + chebyshevFilter.getFilterType());
    System.out.println("Implementation type: " + chebyshevFilter.getImplementationType());
    System.out.println("Filter order: " + chebyshevFilter.getOrder());
    System.out.println("Cutoff frequency: " + chebyshevFilter.getCutoffFrequencies()[0]);

    // Frequency response
    double[] frequencies = {10.0, 25.0, 50.0, 75.0, 100.0};
    ISignalFilter.FrequencyResponse response = chebyshevFilter.getFrequencyResponse(frequencies);

    System.out.println("Frequency response:");
    for (int i = 0; i < frequencies.length; i++) {
        System.out.printf("freq: %.1f Hz, magnitude: %.3f, phase: %.3f rad%n",
            frequencies[i], response.getMagnitude()[i], response.getPhase()[i]);
    }
} catch (Exception e) {
    System.err.println("Filter creation failed: " + e.getMessage());
}
```

Creating filters through the factory:

```java
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.math.signal.filter.ChebyshevFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;

try {
    SignalProcessorFactory factory = SignalProcessorFactory.getInstance();

    // Register the Chebyshev filter (also built-in under "chebyshev")
    factory.registerProcessor("chebyshev", ChebyshevFilter.class,
        SignalProcessorFactory.ProcessorCategory.FILTER,
        "Chebyshev Filter", "1.0.0");

    ISignalFilter<Double> filter = factory.createFilter("chebyshev");
    IVector<Double> filteredSignal = filter.filter(signal);
} catch (Exception e) {
    System.err.println("Factory filter creation failed: " + e.getMessage());
}
```

### 3. Signal Analysis

#### 3.1 Spectral Analysis

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple2;
import com.yishape.lab.util.Tuple3;

// Power Spectral Density (PSD)
Tuple2<IVector<Double>, IVector<Double>> psdResult = Signals.analyze.powerSpectralDensity(
    signal, 256, 0.5, 1000.0   // signal, window size, overlap ratio, sampling rate
);
IVector<Double> frequencies = psdResult._1;
IVector<Double> psd = psdResult._2;

// Signal spectrum
Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
    Signals.analyze.spectrum(signal, 1000.0);
IVector<Double> freq = spectrumResult._1;
IVector<Double> magnitude = spectrumResult._2;
IVector<Double> phase = spectrumResult._3;

// Short-Time Fourier Transform (STFT)
IMatrix<Double> stft = Signals.analyze.shortTimeFourierTransform(
    signal, 256, 64, SignalUtilities.WindowType.HANNING
);
```

#### 3.1.1 Spectrogram

```java
// Magnitude spectrogram
IMatrix<Double> spec = Signals.analyze.spectrogram(
    signal, 256, 128, SignalUtilities.WindowType.HANNING
);

// Power spectrogram
IMatrix<Double> pSpec = Signals.analyze.powerSpectrogram(
    signal, 256, 128, SignalUtilities.WindowType.HAMMING
);

// Log spectrogram (dB)
IMatrix<Double> logSpec = Signals.analyze.logSpectrogram(
    signal, 256, 128, SignalUtilities.WindowType.BLACKMAN, -120.0
);
```

#### 3.1.2 Wigner-Ville Distribution

```java
// Wigner-Ville distribution (default max frequency bins)
IMatrix<Double> wvd = Signals.analyze.wignerVilleDistribution(signal);

// With specified frequency bins
IMatrix<Double> wvdCustom = Signals.analyze.wignerVilleDistribution(signal, 128);
```

The Wigner-Ville distribution provides the highest time-frequency resolution but
suffers from cross-term interference. For multi-component signals, Cohen-class
distributions are recommended to suppress cross-terms.

#### 3.1.3 Cohen-Class Time-Frequency Distributions

```java
// Choi-Williams distribution (exponential kernel, suppresses cross-terms)
IMatrix<Double> cw = Signals.analyze.choiWilliams(signal, 1.0);  // sigma controls smoothing

// Born-Jordan distribution (sinc kernel)
IMatrix<Double> bj = Signals.analyze.bornJordan(signal);

// Margenau-Hill distribution (cosine kernel)
IMatrix<Double> mh = Signals.analyze.margenauHill(signal);

// Pseudo Wigner-Ville distribution (lag windowing)
IMatrix<Double> pwvd = Signals.analyze.pseudoWignerVille(signal, 32);  // smoothing window size

// Generic Cohen-class framework
IMatrix<Double> custom = Signals.analyze.cohenClass(signal, kernel, maxLag);

// Magnitude of a complex TF matrix
IMatrix<Double> mag = CohenClassDistribution.magnitude(tfMatrix);
```

**Kernel Selection Guide**:

| Distribution | Kernel | Characteristics |
|--------------|--------|-----------------|
| Wigner-Ville | 1 (no kernel) | highest resolution, severe cross-terms |
| Choi-Williams | exp(-(ξτ)²/σ) | exponential cross-term suppression; larger σ suppresses less (closer to WVD), smaller σ suppresses more |
| Born-Jordan | sinc(ξτ) | moderate smoothing, keeps auto-terms |
| Margenau-Hill | cos(ξτ/2) | real part of the Rihaczek distribution |
| Pseudo WVD | time-domain window | frequency smoothing, simple structure |

#### 3.2 Correlation Analysis

```java
// Autocorrelation function
IVector<Double> autocorr = Signals.analyze.autocorrelation(signal);

// Cross-correlation function
IVector<Double> crossCorr = Signals.analyze.crossCorrelation(signal1, signal2);

// Cross-correlation with a maximum lag
IVector<Double> crossCorrLimited = Signals.analyze.crossCorrelation(signal1, signal2, 100);
```

#### 3.3 Signal-to-Noise Ratio Analysis

```java
// Signal-to-Noise Ratio (SNR)
double snr = Signals.analyze.signalToNoiseRatio(originalSignal, noiseSignal);

// Peak Signal-to-Noise Ratio (PSNR)
double psnr = Signals.analyze.peakSignalToNoiseRatio(originalSignal, reconstructedSignal);
```

Advanced analysis through the signal analyzer interface:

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

// Custom signal analyzer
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
                // This interface receives one signal and no noise vector, so use the
                // single-vector FFT noise-floor heuristic. The two-argument form
                // Signals.analyze.signalToNoiseRatio(signal, noise) honors its noise
                // parameter and computes 10*log10(mean(signal²)/mean(noise²)).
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
        // Single-signal interface: each side uses the FFT noise-floor heuristic.
        // (The two-argument signalToNoiseRatio(signal, noise) form does honor noise;
        // passing a signal as its own noise would force SNR = 0 dB.)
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
        return this; // simplified: share this instance
    }
};
```

```java
AnalysisParameters analysisParams = new AnalysisParameters()
        .samplingRate(1000.0)
        .windowSize(256)
        .overlap(0.5)
        .confidenceLevel(0.95);

// Single analysis
AnalysisResult<Tuple3<IVector<Double>, IVector<Double>, IVector<Double>>> spectrumResult =
        analyzer.analyze(signal, AnalysisType.SPECTRUM, analysisParams);

// Batch analysis
AnalysisType[] analysisTypes = {AnalysisType.SPECTRUM, AnalysisType.POWER_SPECTRUM, AnalysisType.SNR};
AnalysisResult<?>[] batchResults = analyzer.batchAnalyze(signal, analysisTypes, analysisParams);

// Comparison analysis
AnalysisResult<Double> comparisonResult = analyzer.compareAnalyze(signal1, signal2, AnalysisType.SNR, analysisParams);
```

### 4. Signal Utilities

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.SignalUtilities;

// Window functions
IVector<Double> hanningWindow = SignalUtilities.window(256, SignalUtilities.WindowType.HANNING);
IVector<Double> hammingWindow = SignalUtilities.window(256, SignalUtilities.WindowType.HAMMING);
IVector<Double> blackmanWindow = SignalUtilities.window(256, SignalUtilities.WindowType.BLACKMAN);
IVector<Double> kaiserWindow = SignalUtilities.window(256, SignalUtilities.WindowType.KAISER, 5.0);

// Resampling
IVector<Double> resampled = SignalUtilities.resample(signal, 2000);

// Concatenation
IVector<Double> concatenated = SignalUtilities.concatenate(signal1, signal2);

// Segmentation
IVector<Double>[] segments = SignalUtilities.segment(signal, 256, 128);

// Peak detection
int[] peaks = SignalUtilities.detectPeaks(signal, 0.5, 10);

// Zero-crossing detection
int[] zeroCrossings = SignalUtilities.detectZeroCrossings(signal);

// Change-point detection
int[] changePoints = SignalUtilities.detectChangePoints(signal, 50, 0.1);

// Normalization
IVector<Double> normalized = SignalUtilities.normalize(signal, -1.0, 1.0);

// Detrending
IVector<Double> detrended = SignalUtilities.detrend(signal);

// Smoothing
IVector<Double> smoothed = SignalUtilities.smooth(signal, 5);
```

### 5. Wavelet Analysis

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

// Discrete Wavelet Transform (DWT)
WaveletCoefficients dwtCoeffs = WaveletAnalysis.discreteWaveletTransform(
    signal, WaveletType.DAUBECHIES, 3, 4.0
);

// Inverse DWT
IVector<Double> reconstructed = WaveletAnalysis.inverseDiscreteWaveletTransform(
    dwtCoeffs, WaveletType.DAUBECHIES, 4.0
);

// Continuous Wavelet Transform (CWT)
IVector<Double> scales = Linalg.linspace(1.0, 50.0, 20);   // scale vector
IMatrix<Double> cwtResult = WaveletAnalysis.continuousWaveletTransform(
    signal, WaveletType.MORLET, scales, 1.0
);

// Wavelet denoising
IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
    signal, WaveletType.DAUBECHIES, 3, 0.1, 4.0
);

// Wavelet compression
IVector<Double> compressed = WaveletAnalysis.waveletCompression(
    signal, WaveletType.DAUBECHIES, 3, 0.5, 4.0
);

// Wavelet energy analysis
IVector<Double> energies = WaveletAnalysis.waveletEnergyAnalysis(dwtCoeffs);

// Wavelet feature extraction
IVector<Double> features = WaveletAnalysis.waveletFeatureExtraction(dwtCoeffs);
```

Wavelet packet transform:

```java
WaveletAnalysis.WaveletPacketTree packetTree = WaveletAnalysis.waveletPacketTransform(
    signal, WaveletType.DAUBECHIES, 3, 4.0
);
```

Wavelet selection reference:

| Wavelet type | Characteristics | Typical use |
|--------------|-----------------|-------------|
| `HAAR` | simplest, discontinuous | step-like signals |
| `DAUBECHIES` | compact support, adjustable smoothness | general purpose, transients |
| `COIFLETS` | near-symmetric | phase-preserving analysis |
| `BIORTHOGONAL` | linear phase, perfect reconstruction | compression, denoising |
| `MORLET` | good time-frequency localization | oscillatory signals |
| `MEXICAN_HAT` | second derivative of Gaussian | edge / singularity detection |
| `GAUSSIAN` | Gaussian window | time-domain localization |

### 6. Fast Fourier Transform (FFT)

#### Algorithm Principles

FFT (Fast Fourier Transform) accelerates the Discrete Fourier Transform (DFT),
reducing the complexity from O(n²) to O(n log n).

**Core idea of the DFT**: any periodic signal can be written as a sum of sines
and cosines. The DFT converts a time-domain signal into the frequency domain,
giving the amplitude and phase of every frequency component.

**Why is the FFT output not symmetric?**

The FFT output is a complex spectrum that contains both positive and negative
frequencies (conjugate pairs). For real-valued input, the magnitudes at +f and
-f mirror each other and the phases are negatives of each other. Intuitively: a
real sine wave `sin(2πft)` produces impulses at both f and −f, not at one. That
is a consequence of the orthogonal basis change, **not a bug**.

In practice, keep the first half (N/2 frequency bins):
- Bin 0: DC component (offset)
- Bins 1 … N/2−1: positive frequencies
- Bin N/2: Nyquist frequency (half the sampling rate)

**Physical meaning of the magnitude spectrum**: the frequency of bin k is
`k × Fs / N`, where Fs is the sampling rate and N is the signal length.

**Usage Tips**:

| Scenario | Advice |
|----------|--------|
| Only positive-frequency magnitudes wanted | keep the first half `spectrum[0:length/2]` |
| Signal has a DC offset (non-zero mean) | remove the mean first: `signal = signal - signal.mean()` |
| Not enough frequency resolution | increase signal length (zero padding only interpolates; it does not add resolution) |
| Non-stationary signal | use STFT or wavelet analysis |

#### 6.1 Basic FFT Operations

> **Note on `Complex`**: the library has two `Complex` classes. `RereFFT` and `ChirpZTransform` are typed against the deprecated `com.yishape.lab.math.signal.core.Complex`, so the FFT and Chirp-Z examples must use it. Section 7 uses the non-deprecated `com.yishape.lab.math.core.Complex` instead. Do not mix the two in one program.

```java
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.core.RereFFT;

// Convert a real signal to a complex array
Complex[] complexSignal = new Complex[signal.length()];
for (int i = 0; i < signal.length(); i++) {
    complexSignal[i] = new Complex(signal.get(i), 0);
}

// FFT
Complex[] fftResult = RereFFT.fft(complexSignal);

// Inverse FFT
Complex[] ifftResult = RereFFT.ifft(fftResult);
```

#### 6.2 Spectral Analysis

```java
// Magnitude spectrum
double[] magnitude = RereFFT.magnitudeSpectrum(fftResult);

// Phase spectrum
double[] phase = RereFFT.phaseSpectrum(fftResult);

// Power spectrum
double[] power = RereFFT.powerSpectrum(fftResult);
```

### 7. Complex Number Operations

#### 7.1 Basic Complex Operations

```java
import com.yishape.lab.math.core.Complex;

// Create complex numbers
Complex c1 = new Complex(3.0, 4.0);  // 3 + 4i
Complex c2 = new Complex(1.0, 2.0);  // 1 + 2i

// Basic operations
Complex sum = c1.add(c2);           // addition
Complex diff = c1.subtract(c2);     // subtraction
Complex product = c1.multiply(c2);  // multiplication
Complex quotient = c1.divide(c2);   // division

// Scalar operations
Complex scaled = c1.scale(2.0);     // scalar multiplication

// Complex properties
double magnitude = c1.magnitude();  // magnitude
double phase = c1.phase();          // phase
Complex conjugate = c1.conjugate(); // conjugate
```

#### 7.2 Advanced Complex Operations

```java
// Power operations
Complex square = c1.square();       // square
Complex power = c1.power(3);        // 3rd power
Complex sqrt = c1.sqrt();           // square root

// Trigonometric functions
Complex sin = c1.sin();             // sine
Complex cos = c1.cos();             // cosine

// Exponential and logarithm
Complex exp = c1.exp();             // exponential
Complex log = c1.log();             // logarithm

// Create from polar coordinates
Complex fromPolar = Complex.fromPolar(5.0, Math.PI / 4);   // magnitude 5, phase π/4
Complex unit = Complex.unit(Math.PI / 3);                  // unit complex, phase π/3
```

### 8. Extensibility: Custom Transforms and Processors

The module uses factory and strategy patterns for extensibility. The three
worked examples below show how to plug in a custom transform, how to use the
Chirp-Z transform for high-resolution spectral analysis, and how to subclass
the core processor base class.

#### 8.1 Custom `ISignalTransform` Wavelet Transformer

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.ISignalProcessor;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.transform.ISignalTransform;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis.WaveletType;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

// Create a custom wavelet transformer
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
                return this; // simplified
            }
        };

// Use the transformer
try {
    WaveletCoefficients coeffs = waveletTransformer.forward(signal);
    IVector<Double> reconstructed = waveletTransformer.inverse(coeffs);
    System.out.println("Wavelet transform done, levels: " + coeffs.levels);
    System.out.println("Approximation length: " + coeffs.approximation.length());
    System.out.println("Detail count: " + coeffs.details.length);
} catch (SignalProcessingException e) {
    System.err.println("Wavelet transform failed: " + e.getMessage());
}
```

#### 8.2 Chirp-Z Transform for High-Resolution Spectral Analysis

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.core.SignalProcessingException;
import com.yishape.lab.math.signal.transform.ChirpZTransform;

try {
    // Create a Chirp-Z transformer over a normalized frequency range
    ChirpZTransform czt = ChirpZTransform.forFrequencyRange(0.01, 0.5, 1000);

    // Perform the transform
    Complex[] cztResult = czt.forward(signal);

    // Magnitude spectrum
    IVector<Double> magnitude = Linalg.zeros(cztResult.length);
    for (int i = 0; i < cztResult.length; i++) {
        magnitude.set(i, cztResult[i].magnitude());
    }

    System.out.println("Chirp-Z done, output points: " + cztResult.length);
} catch (SignalProcessingException e) {
    System.err.println("Chirp-Z failed: " + e.getMessage());
}
```

#### 8.3 Custom `AbstractSignalProcessor`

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
        // Preprocessing: normalization
        IVector<Double> normalized = SignalUtilities.normalize(input, -1.0, 1.0);

        // Core processing: wavelet denoising
        IVector<Double> denoised = WaveletAnalysis.waveletDenoising(
                normalized, WaveletType.DAUBECHIES, 4, 0.1, 4.0);

        // Postprocessing: smoothing
        return SignalUtilities.smooth(denoised, 3);
    }

    @Override
    protected boolean validateSpecificInput(IVector<Double> input) {
        return input.length() >= 16; // minimum length requirement
    }

    @Override
    public AbstractSignalProcessor<Double> clone() {
        // Return a second instance with the same pipeline.
        // Protected members are only touched from within subclass code (this.doProcess etc.),
        // never via another instance's reference — that is a Java access-control violation.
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
                return this; // simplified: share this instance
            }
        };
    }
};

// Use the custom processor
try {
    IVector<Double> processed = customProcessor.process(signal);
    System.out.println("Custom processor done, output length: " + processed.length());
} catch (SignalProcessingException e) {
    System.err.println("Custom processor failed: " + e.getMessage());
}
```

## Usage Examples

### Complete Signal Processing Workflow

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
        // 1. Generate test signals
        IVector<Double> signal1 = Signals.gen.sineWave(1000, 10.0, 1000.0, 1.0, 0.0);
        IVector<Double> signal2 = Signals.gen.sineWave(1000, 50.0, 1000.0, 0.5, 0.0);
        IVector<Double> signal3 = Signals.gen.sineWave(1000, 100.0, 1000.0, 0.3, 0.0);
        IVector<Double> signal = signal1.add(signal2).add(signal3);

        // Add noise
        IVector<Double> noise = Signals.gen.whiteNoise(1000, 0.1);
        IVector<Double> noisySignal = signal.add(noise);

        System.out.println("=== Complete Signal Processing Workflow ===");

        // 2. Signal preprocessing
        System.out.println("\n--- Step 1: Signal Preprocessing ---");
        IVector<Double> normalized = SignalUtilities.normalize(noisySignal, -1.0, 1.0);
        IVector<Double> detrended = SignalUtilities.detrend(normalized);
        System.out.println("Preprocessing done, signal length: " + detrended.length());

        // 3. Signal filtering
        // gaussianFilter is used because butterworthLowPass diverges at HEAD
        // (max|y| ≈3e153–7e227 at cutoff 80) — see the caution in 2. Signal Filtering.
        System.out.println("\n--- Step 2: Signal Filtering ---");
        IVector<Double> filtered = Signals.filt.gaussianFilter(detrended, 1.0);
        System.out.println("Filtering done");

        // 4. Spectral analysis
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
        // Inverse DWT extends at the boundary (length 1006 here); compare the
        // overlapping prefix against the original signal.
        int n = signal.length();
        IVector<Double> reconPrefix = Linalg.zeros(n);
        for (int i = 0; i < n; i++) {
            reconPrefix.set(i, reconstructed.get(i));
        }
        System.out.println("\n--- Step 7: Performance Evaluation ---");
        double snr = Signals.analyze.signalToNoiseRatio(signal, signal.sub(reconPrefix));
        double psnr = Signals.analyze.peakSignalToNoiseRatio(signal, reconPrefix);
        System.out.println("SNR: " + snr + " dB");
        System.out.println("PSNR: " + psnr + " dB");
    }
}
```

### Real-time Signal Processing Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.Signals;
import com.yishape.lab.math.signal.core.SignalUtilities;
import com.yishape.lab.util.Tuple3;

public class RealTimeSignalProcessingExample {
    public static void main(String[] args) {
        // Simulate real-time signal processing
        int bufferSize = 256;
        int numBuffers = 10;

        System.out.println("=== Real-time Signal Processing Example ===");

        for (int buffer = 0; buffer < numBuffers; buffer++) {
            // Generate the current buffer's signal (frequency steps up each buffer)
            IVector<Double> currentSignal = Signals.gen.sineWave(
                bufferSize,
                50.0 + buffer * 5.0,
                1000.0,
                1.0,
                0.0
            );

            // Add noise
            IVector<Double> noise = Signals.gen.whiteNoise(bufferSize, 0.05);
            IVector<Double> noisySignal = currentSignal.add(noise);

            // Real-time filtering
            IVector<Double> filtered = Signals.filt.movingAverage(noisySignal, 5);

            // Real-time spectral analysis
            Tuple3<IVector<Double>, IVector<Double>, IVector<Double>> spectrumResult =
                Signals.analyze.spectrum(filtered, 1000.0);

            // Peak detection
            int[] peaks = SignalUtilities.detectPeaks(filtered, 0.3, 10);

            System.out.printf("Buffer %d: %d peaks detected%n",
                            buffer + 1, peaks.length);
        }
    }
}
```

## Performance Features

### Computational Efficiency

- Efficient FFT implementation
- Optimized filtering algorithms
- Vectorized operation support
- Memory-friendly data structures

### Numerical Stability

- Stable numerical algorithms
- Boundary case handling
- Precision control
- Exception handling

### Extensibility

- Modular design
- Interface abstraction
- Plugin architecture
- Custom filter support

## Notes

1. **Sampling Rate Selection**: ensure the sampling rate satisfies the Nyquist theorem
2. **Window Function Selection**: choose an appropriate window function for the application
3. **Filter Design**: pay attention to filter stability and linear phase characteristics
4. **Wavelet Selection**: choose an appropriate wavelet basis for the signal characteristics
5. **Memory Management**: for large-scale signals, watch memory usage

## Python Library Functionality Comparison

Functionality mapping to common Python libraries (for reference when porting;
no dependency relationship is implied).

| Function Category | yishape-math | Python Libraries | Description |
|---------|-------------|-------------------|------|
| **Signal Generation** | | | |
| Sine wave | `Signals.gen.sineWave()` | `numpy.sin()` | Sine wave generation |
| Square wave | `Signals.gen.squareWave()` | `scipy.signal.square()` | Square wave generation |
| Triangular wave | `Signals.gen.triangularWave()` | `scipy.signal.sawtooth()` | Triangular wave generation |
| White noise | `Signals.gen.whiteNoise()` | `numpy.random.normal()` | White noise generation |
| Pink noise | `Signals.gen.pinkNoise()` | `colorednoise` | Pink noise generation |
| **Signal Filtering** | | | |
| Moving average | `Signals.filt.movingAverage()` | `pandas.Series.rolling().mean()` | Moving average filtering |
| Median filter | `Signals.filt.medianFilter()` | `scipy.signal.medfilt()` | Median filtering |
| Gaussian filter | `Signals.filt.gaussianFilter()` | `scipy.ndimage.gaussian_filter1d()` | Gaussian filtering |
| Butterworth filter | `Signals.filt.butterworthLowPass()` | `scipy.signal.butter()` | Butterworth filtering (diverges at HEAD — see caution) |
| Kalman filter | `Signals.filt.kalmanFilter()` | `filterpy.kalman` | Kalman filtering |
| Wiener filter | `Signals.filt.wienerFilter()` | `scipy.signal.wiener()` | Wiener filtering |
| Bandpass filter | `Signals.filt.bandPass()` | `scipy.signal.butter()` | Bandpass filtering (always throws at HEAD — see caution) |
| Band-stop filter | `Signals.filt.bandStop()` | `scipy.signal.butter()` | Band-stop filtering (not a real band-stop at HEAD — see caution) |
| **Signal Analysis** | | | |
| PSD | `Signals.analyze.powerSpectralDensity()` | `scipy.signal.welch()` | Power spectral density calculation |
| Autocorrelation | `Signals.analyze.autocorrelation()` | `numpy.correlate()` | Autocorrelation function |
| Cross-correlation | `Signals.analyze.crossCorrelation()` | `numpy.correlate()` | Cross-correlation function |
| STFT | `Signals.analyze.shortTimeFourierTransform()` | `scipy.signal.stft()` | Short-time Fourier transform |
| Spectrogram | `Signals.analyze.spectrogram()` | `scipy.signal.spectrogram()` | Magnitude spectrogram |
| Power spectrogram | `Signals.analyze.powerSpectrogram()` | `scipy.signal.spectrogram()` | Power spectrogram |
| Log spectrogram | `Signals.analyze.logSpectrogram()` | `librosa.power_to_db()` | Log-scale spectrogram |
| Wigner-Ville distribution | `Signals.analyze.wignerVilleDistribution()` | `tftb.WignerVilleDistribution()` | Wigner-Ville distribution |
| Choi-Williams distribution | `Signals.analyze.choiWilliams()` | `tftb.ChoiWilliamsDistribution()` | Choi-Williams distribution |
| Born-Jordan distribution | `Signals.analyze.bornJordan()` | `tftb.BornJordanDistribution()` | Born-Jordan distribution |
| Pseudo WVD | `Signals.analyze.pseudoWignerVille()` | `tftb.SmoothedPseudoWignerVilleDistribution()` | Smoothed pseudo Wigner-Ville distribution |
| **Wavelet Analysis** | | | |
| DWT | `WaveletAnalysis.discreteWaveletTransform()` | `pywt.dwt()` | Discrete wavelet transform |
| CWT | `WaveletAnalysis.continuousWaveletTransform()` | `pywt.cwt()` | Continuous wavelet transform |
| Wavelet denoising | `WaveletAnalysis.waveletDenoising()` | `pywt.threshold()` | Wavelet denoising |
| Wavelet packet | `WaveletAnalysis.waveletPacketTransform()` | `pywt.WaveletPacket()` | Wavelet packet transform |
| **FFT Transform** | | | |
| FFT | `RereFFT.fft()` | `numpy.fft.fft()` | Fast Fourier transform |
| IFFT | `RereFFT.ifft()` | `numpy.fft.ifft()` | Inverse FFT |
| Magnitude spectrum | `RereFFT.magnitudeSpectrum()` | `numpy.abs()` | Magnitude spectrum calculation |
| Phase spectrum | `RereFFT.phaseSpectrum()` | `numpy.angle()` | Phase spectrum calculation |
| **Signal Utilities** | | | |
| Window functions | `SignalUtilities.window()` | `scipy.signal.windows` | Window function generation |
| Resampling | `SignalUtilities.resample()` | `scipy.signal.resample()` | Signal resampling |
| Peak detection | `SignalUtilities.detectPeaks()` | `scipy.signal.find_peaks()` | Peak detection |
| Zero crossing | `SignalUtilities.detectZeroCrossings()` | `librosa.zero_crossings()` | Zero crossing detection |

> **Caution**: three filtering rows above are not functional equivalents of their
> Python columns at HEAD. `Signals.filt.butterworthLowPass(...)` diverges
> (max|y| ≈4e307–9e307 over 6 noise draws at cutoff 200 / order 4 / fs 1000; batch
> probing across orders 1–4: ≈1e17–1e26 at cutoff 10, ≈3e153–7e227 at cutoff 80,
> ≈1e191–4e292 at cutoff 100). `Signals.filt.bandPass(...)` always throws
> `RuntimeException: Failed to apply bandpass filter`. `Signals.filt.bandStop(...)`
> runs but does not attenuate its nominal stop-band (80 Hz tone RMS 0.707 → 0.618
> while a 200 Hz pass-band tone falls to 0.230). The yishape-math column is kept
> as a name mapping only. Working counterparts measured on a 1000-sample
> sine+noise signal: `Signals.filt.gaussianFilter(signal, 1.0)` (max|y| ≈2.24–2.40),
> `Signals.filt.movingAverage(signal, 5)` (≈2.11–2.17),
> `Signals.filt.medianFilter(signal, 5)` (≈2.13–2.29).

## Best Practices

### Signal Preprocessing

1. **Detrending**: remove linear trends from signals
2. **Normalization**: normalize signals to an appropriate range
3. **Outlier Handling**: detect and handle outliers
4. **Window Function Selection**: choose an appropriate window function for the application

### Filter Design

1. **Cutoff Frequency Selection**: choose an appropriate cutoff frequency for the signal characteristics
2. **Filter Order**: balance filtering effect and computational complexity
3. **Stability Check**: ensure filter stability
4. **Phase Characteristics**: consider filter phase characteristics

### Spectral Analysis

1. **Window Function Selection**: choose an appropriate window function to reduce spectral leakage
2. **Overlap Processing**: use overlapping windows to improve spectral estimation accuracy
3. **Zero Padding**: use zero padding to improve frequency resolution
4. **Averaging**: use averaging to reduce noise effects

### Wavelet Analysis

1. **Wavelet Selection**: choose an appropriate wavelet basis for the signal characteristics
2. **Decomposition Levels**: choose an appropriate number of decomposition levels
3. **Threshold Selection**: choose an appropriate threshold for denoising
4. **Boundary Handling**: pay attention to boundary effects

---

**Signal Processing** — making digital signal processing simpler and more efficient!

## FAQ

### Q1: FFT results are not symmetric — why are both positive and negative frequencies present?

**Cause**: the FFT of a real input is conjugate-symmetric. Positive and negative
frequencies have the same magnitude. This is a mathematical property, not an
error.

**Fix**: if you only need positive frequencies, keep the first half:

```java
int halfN = fftResult.length / 2;
for (int i = 0; i < halfN; i++) {
    System.out.println("frequency " + i + ": " + fftResult[i].magnitude());
}
```

### Q2: Signal amplitude shrank after filtering. Why?

**Cause**: some filters (Butterworth, for example) have pass-band gain slightly
below 1, which attenuates the overall amplitude.

**Fix**: normalize the amplitude after filtering:

```java
IVector<Double> filtered = filter.process(signal);
double maxAmp = filtered.abs().maxValue();
IVector<Double> normalized = filtered.multiplyByScalar(1.0 / maxAmp);
```

### Q3: The signal still looks noisy after wavelet denoising. What now?

**Debugging order**:
1. Is the threshold too large? → try a smaller soft threshold:
   `WaveletAnalysis.waveletDenoising(signal, type, level, 0.1, 4.0)`
2. Is the wavelet type appropriate? → `DAUBECHIES` suits transient signals,
   `MORLET` suits oscillatory signals
3. Is the decomposition depth appropriate? → too many levels lose detail;
   3–5 levels is usually enough

### Q4: Kalman filter or Wiener filter?

| Scenario | Recommendation |
|------|------|
| Tracking a dynamic system (radar, navigation) | Kalman filter (state-space model) |
| Stationary signal with known noise statistics | Wiener filter |
| Real-time tracking, time-varying systems | Kalman filter |
| Non-stationary noise | Kalman filter (adaptive) |

### Q5: What sampling rate should I choose?

**Nyquist sampling theorem**: the sampling rate Fs must be > 2 × the highest
frequency component of the signal.

- If the highest signal frequency is 1000 Hz, the sampling rate must be at least
  2000 Hz; 4000 Hz or more is recommended
- Too low a sampling rate causes spectral aliasing — the distortion cannot be
  undone
- In practice, take 3–5× the highest signal frequency

### Q6: Moving average or median filter?

| Noise type | Recommendation |
|---------|------|
| Gaussian noise (continuous random perturbation) | Moving average or Gaussian filter |
| Impulse noise (occasional spikes) | Median filter |
| Mixed noise | Median filter first to remove spikes, then moving average for the Gaussian part |

## Examples

More complete, runnable examples live in
[Signal-Processing-Examples.md](examples/Signal-Processing-Examples.md).

## See Also

- [Vector-Operations.md](Vector-Operations.md) — real vector API (`IVector`, `Linalg`)
- [Matrix-Operations.md](Matrix-Operations.md) — real matrix API (`IMatrix`, `Linalg`)
- [Complex-Operations.md](Complex-Operations.md) — complex arithmetic used by FFT results
- [Autodiff-Reference.md](Autodiff-Reference.md) — differentiable signal pipelines
- [Time-Series-Analysis.md](Time-Series-Analysis.md) — forecasting and time-series filtering
