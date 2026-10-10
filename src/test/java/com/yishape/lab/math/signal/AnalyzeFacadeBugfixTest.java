package com.yishape.lab.math.signal;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.analysis.ISignalAnalyzer;
import com.yishape.lab.math.signal.factory.SignalProcessorFactory;
import com.yishape.lab.util.Tuple2;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression tests for src-bug-tracker rows 45/46 (wave F3a).
 *
 * <ul>
 *   <li>#45 — {@code AnalyzeWrapper.powerSpectralDensity} declared {@code Tuple2} but the
 *       analyzer returns {@code IVector} power only, so every call threw
 *       {@code ClassCastException} (wrapped). Documented contract is
 *       {@code Tuple2<freq, power>}.</li>
 *   <li>#46 — {@code AnalyzeWrapper.signalToNoiseRatio(signal, noise)} ignored the noise
 *       argument and always returned the single-vector FFT-floor heuristic.</li>
 * </ul>
 */
class AnalyzeFacadeBugfixTest {

    private static final double EPS = 1e-9;

    private static IVector<Double> testSignal(int n, double samplingRate) {
        return Signals.sineWave(n, 10.0, samplingRate, 1.0, 0.0);
    }

    // ------------------------------------------------------------------
    // #45 powerSpectralDensity return contract
    // ------------------------------------------------------------------

    @Test
    @DisplayName("45: powerSpectralDensity does not throw and returns (freq, power)")
    void psdDoesNotThrowAndMatchesAnalyzerPower() throws Exception {
        int n = 256;
        double samplingRate = 1000.0;
        IVector<Double> signal = testSignal(n, samplingRate);

        Tuple2<IVector<Double>, IVector<Double>> psd =
                Signals.analyze.powerSpectralDensity(signal, 128, 0.5, samplingRate);

        assertNotNull(psd, "PSD result must not be null");
        assertNotNull(psd._1, "frequency axis must not be null");
        assertNotNull(psd._2, "power vector must not be null");
        assertEquals(n / 2, psd._2.length(), "power length must be n/2");

        // power (_2) must match a direct analyzer POWER_SPECTRUM call
        ISignalAnalyzer<Double> analyzer =
                SignalProcessorFactory.getInstance().createAnalyzer("psd");
        ISignalAnalyzer.AnalysisParameters params = new ISignalAnalyzer.AnalysisParameters()
                .windowSize(128).overlap(0.5).samplingRate(samplingRate);
        ISignalAnalyzer.AnalysisResult<IVector<Double>> direct =
                analyzer.analyze(signal, ISignalAnalyzer.AnalysisType.POWER_SPECTRUM, params);
        IVector<Double> expectedPower = direct.getResult();

        assertEquals(expectedPower.length(), psd._2.length(),
                "power length must match direct analyzer result");
        for (int i = 0; i < expectedPower.length(); i++) {
            assertEquals(expectedPower.get(i), psd._2.get(i), EPS,
                    "power[" + i + "] must match direct analyzer result");
        }
    }

    @Test
    @DisplayName("45: frequency axis built from sampleRate spans 0..Nyquist")
    void psdFrequencyAxisFromSampleRate() {
        int n = 256;
        double samplingRate = 1000.0;
        IVector<Double> signal = testSignal(n, samplingRate);

        Tuple2<IVector<Double>, IVector<Double>> psd =
                Signals.analyze.powerSpectralDensity(signal, 128, 0.5, samplingRate);

        assertEquals(psd._2.length(), psd._1.length(),
                "freq axis length must equal power length");
        assertEquals(0.0, psd._1.get(0), 1e-9, "freq axis must start at 0");
        assertEquals(samplingRate / 2.0, psd._1.get(psd._1.length() - 1), 1e-6,
                "freq axis must end at Nyquist");
        for (int i = 1; i < psd._1.length(); i++) {
            assertTrue(psd._1.get(i) > psd._1.get(i - 1),
                    "freq axis must be strictly increasing at index " + i);
        }
        // power is non-negative
        for (int i = 0; i < psd._2.length(); i++) {
            assertTrue(psd._2.get(i) >= 0.0, "power[" + i + "] must be non-negative");
        }
    }

    // ------------------------------------------------------------------
    // #46 signalToNoiseRatio must use the noise argument
    // ------------------------------------------------------------------

    @Test
    @DisplayName("46: snr(sig, 0.1*sig) == 20 dB")
    void snrScaledNoiseIs20dB() {
        IVector<Double> sig = testSignal(1000, 1000.0);
        IVector<Double> noise = sig.multiplyByScalar(0.1);
        double snr = Signals.analyze.signalToNoiseRatio(sig, noise);
        assertEquals(20.0, snr, 0.5, "snr(sig, 0.1*sig) must be ~20 dB");
    }

    @Test
    @DisplayName("46: snr(sig, sig) == 0 dB")
    void snrEqualSignalsIs0dB() {
        IVector<Double> sig = testSignal(1000, 1000.0);
        double snr = Signals.analyze.signalToNoiseRatio(sig, sig);
        assertEquals(0.0, snr, 0.5, "snr(sig, sig) must be ~0 dB");
    }

    @Test
    @DisplayName("46: snr(sig, zeros) is +inf and differs from snr(sig, sig)")
    void snrZeroNoiseIsInfinite() {
        IVector<Double> sig = testSignal(1000, 1000.0);
        IVector<Double> zeros = Linalg.zeros(sig.length());
        double snrZero = Signals.analyze.signalToNoiseRatio(sig, zeros);
        double snrSame = Signals.analyze.signalToNoiseRatio(sig, sig);

        assertTrue(Double.isInfinite(snrZero) && snrZero > 0,
                "snr(sig, zeros) must be +inf, got " + snrZero);
        assertFalse(snrZero == snrSame,
                "snr(sig, zeros) must differ from snr(sig, sig) — noise arg was ignored?");
    }

    @Test
    @DisplayName("46: snr(zeros, zeros) is NaN (undefined 0/0)")
    void snrBothZeroIsNaN() {
        IVector<Double> zeros = Linalg.zeros(1000);
        double snr = Signals.analyze.signalToNoiseRatio(zeros, zeros);
        assertTrue(Double.isNaN(snr),
                "snr(zeros, zeros) must be NaN (undefined 0/0), got " + snr);
    }

    @Test
    @DisplayName("46: identity repro — residual vs zeros vs huge noise give different SNR")
    void snrUsesNoiseArgumentNotConstant() {
        IVector<Double> sig = testSignal(1000, 1000.0);
        // residual noise with known power ratio: noise = 0.25*sig → 10*log10(1/0.0625) ≈ 12.04 dB
        IVector<Double> residual = sig.multiplyByScalar(0.25);
        IVector<Double> zeros = Linalg.zeros(sig.length());
        IVector<Double> huge = sig.multiplyByScalar(100.0);

        double snrResidual = Signals.analyze.signalToNoiseRatio(sig, residual);
        double snrZeros = Signals.analyze.signalToNoiseRatio(sig, zeros);
        double snrHuge = Signals.analyze.signalToNoiseRatio(sig, huge);

        // before the fix all three were identical constants
        assertFalse(snrResidual == snrZeros && snrResidual == snrHuge,
                "snr(signal, noise) must depend on the noise argument");
        assertEquals(10.0 * Math.log10(1.0 / 0.0625), snrResidual, 0.5,
                "snr(sig, 0.25*sig) must be ~12.04 dB");
        assertTrue(snrHuge < snrResidual,
                "huge noise must yield lower SNR than residual noise");
    }

    // ------------------------------------------------------------------
    // single-vector FFT-floor heuristic (SpectrumAnalyzer.analyzeSNR) unchanged
    // ------------------------------------------------------------------

    @Test
    @DisplayName("46: single-vector SNR heuristic overload still works (unchanged)")
    void singleVectorHeuristicUnchanged() throws Exception {
        IVector<Double> sig = testSignal(1000, 1000.0);
        ISignalAnalyzer<Double> analyzer =
                SignalProcessorFactory.getInstance().createAnalyzer("spectrum");
        ISignalAnalyzer.AnalysisParameters params =
                new ISignalAnalyzer.AnalysisParameters().samplingRate(1000.0);
        ISignalAnalyzer.AnalysisResult<Double> result =
                analyzer.analyze(sig, ISignalAnalyzer.AnalysisType.SNR, params);
        Double heuristic = result.getResult();

        assertNotNull(heuristic, "single-vector heuristic must return a value");
        assertTrue(Double.isFinite(heuristic),
                "single-vector heuristic must be finite for a pure sine, got " + heuristic);
        // pure sine has an extremely low noise floor → heuristic SNR is high
        assertTrue(heuristic > 0.0,
                "single-vector heuristic should report positive SNR for a clean sine, got " + heuristic);
        double viaOverload = Signals.analyze.signalToNoiseRatio(sig);
        assertEquals(heuristic, viaOverload, 0.0,
                "AnalyzeWrapper.signalToNoiseRatio(IVector) must delegate to SpectrumAnalyzer SNR");
        // golden value produced by SpectrumAnalyzer.analyzeSNR on this exact 1000-sample
        // 10 Hz sine @ 1 kHz; pinned so the preserved heuristic cannot drift silently
        assertEquals(57.8775439975055, viaOverload, 1e-9,
                "single-vector heuristic must stay pinned (byte-preserved path)");
    }

    @Test
    @DisplayName("46: two-arg snr is independent of the single-vector heuristic")
    void twoArgSnrIsNotHeuristic() {
        IVector<Double> sig = testSignal(1000, 1000.0);
        IVector<Double> noise = sig.multiplyByScalar(0.1);
        double twoArg = Signals.analyze.signalToNoiseRatio(sig, noise);
        // formula result is exactly 20 dB; the old FFT-floor heuristic was not
        assertEquals(20.0, twoArg, 0.05,
                "two-arg snr must follow 10*log10(mean(sig^2)/mean(noise^2))");
    }

    @Test
    @DisplayName("46: null/empty inputs throw IAE on both overloads")
    void snrNullEmptyThrowIae() {
        IVector<Double> sig = testSignal(100, 1000.0);
        IVector<Double> zeros = Linalg.zeros(100);
        assertThrows(IllegalArgumentException.class,
                () -> Signals.analyze.signalToNoiseRatio(null, sig));
        assertThrows(IllegalArgumentException.class,
                () -> Signals.analyze.signalToNoiseRatio(sig, Linalg.zeros(0)));
        assertThrows(IllegalArgumentException.class,
                () -> Signals.analyze.signalToNoiseRatio(null));
        assertThrows(IllegalArgumentException.class,
                () -> Signals.analyze.signalToNoiseRatio(Linalg.zeros(0)));
    }
}
