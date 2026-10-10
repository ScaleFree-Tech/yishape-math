package com.yishape.lab.math.timeseries;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.wavele.WaveletAnalysis;
import com.yishape.lab.math.signal.wavele.WaveletCoefficients;

/**
 * 时间序列分解类 / Time Series Decomposition Class
 *
 * @author lteb2
 * @version 2.0
 * @since 1.0
 */
public class TimeSeriesDecomposition {

    public enum DecompositionModel {
        ADDITIVE,
        MULTIPLICATIVE
    }

    public static DecompositionResult classicalDecomposition(IVector<Double> data,
            int period, DecompositionModel model) {
        int length = data.length();
        if (period >= length) {
            throw new IllegalArgumentException("季节周期不能大于等于数据长度");
        }
        IVector<Double> trend = calculateTrend(data, period);
        IVector<Double> detrended = detrend(data, trend, model);
        IVector<Double> seasonal = calculateSeasonal(detrended, period);
        IVector<Double> residual = calculateResidual(data, trend, seasonal, model);

        double trendStrength = calculateComponentStrength(trend, data);
        double seasonalStrength = calculateComponentStrength(seasonal, data);
        double residualStrength = calculateComponentStrength(residual, data);

        return new DecompositionResult(trend, seasonal, residual, data, model, period,
                trendStrength, seasonalStrength, residualStrength);
    }

    public static DecompositionResult x13Decomposition(IVector<Double> data, int period) {
        int length = data.length();
        if (period >= length) {
            throw new IllegalArgumentException("季节周期不能大于等于数据长度");
        }
        IVector<Double> prewhitened = prewhiten(data);
        IVector<Double> trend = estimateTrend(prewhitened, period);
        IVector<Double> seasonal = estimateSeasonal(prewhitened, trend, period);
        IVector<Double> residual = data.sub(trend).sub(seasonal);

        double trendStrength = calculateComponentStrength(trend, data);
        double seasonalStrength = calculateComponentStrength(seasonal, data);
        double residualStrength = calculateComponentStrength(residual, data);

        return new DecompositionResult(trend, seasonal, residual, data, DecompositionModel.ADDITIVE, period,
                trendStrength, seasonalStrength, residualStrength);
    }

    public static DecompositionResult stlDecomposition(IVector<Double> data,
            int period, int seasonalWindow, int trendWindow) {
        int length = data.length();
        if (period >= length) {
            throw new IllegalArgumentException("季节周期不能大于等于数据长度");
        }
        IVector<Double> trend = Linalg.zeros(length);
        IVector<Double> seasonal = Linalg.zeros(length);
        IVector<Double> residual = data.copy();

        for (int iter = 0; iter < 10; iter++) {
            IVector<Double> detrended = residual.sub(trend);
            seasonal = smoothSeasonal(detrended, period, seasonalWindow);
            IVector<Double> deseasonalized = residual.sub(seasonal);
            trend = smoothTrend(deseasonalized, trendWindow);
            residual = data.sub(trend).sub(seasonal);
        }

        double trendStrength = calculateComponentStrength(trend, data);
        double seasonalStrength = calculateComponentStrength(seasonal, data);
        double residualStrength = calculateComponentStrength(residual, data);

        return new DecompositionResult(trend, seasonal, residual, data, DecompositionModel.ADDITIVE, period,
                trendStrength, seasonalStrength, residualStrength);
    }

    /**
     * 小波分解 / Wavelet decomposition
     * <p>
     * 用真实 DWT（正交 QMF 滤波器组）把序列拆成三个频带成分：
     * <ul>
     *   <li><b>trend</b> — 最粗尺度近似系数的低通重建（周期 &gt; 2^levels）</li>
     *   <li><b>seasonal</b> — 中频细节带重建（{@code details[1..levels-1]}，即除最细
     *       带以外的细节；调用方通过 {@code levels} 控制季节尺度落在 2^levels 附近）</li>
     *   <li><b>residual</b> — {@code data − trend − seasonal}，即最细细节带等未被
     *       趋势/季节吸收的剩余（自然余项，不强制耦合）</li>
     * </ul>
     * {@code levels == 1} 时没有中频带，seasonal 为零向量，residual 为最细细节带。
     * </p>
     * <p>
     * Decomposes the series into three frequency-band components using a real DWT
     * (orthogonal QMF bank): trend from the coarsest approximation (low-pass
     * reconstruction), seasonal from the mid-band details (all detail bands except
     * the finest), residual as the natural remainder {@code data − trend − seasonal}.
     * With {@code levels == 1} there is no mid band: seasonal is zero and residual
     * holds the single (finest) detail band.
     * </p>
     *
     * @param data 输入序列 / Input series
     * @param wavelet 小波名称：{@code "haar"}、{@code "db1"}..{@code "db10"}（大小写不敏感）
     *                / wavelet name: {@code "haar"}, {@code "db1"}..{@code "db10"} (case-insensitive)
     * @param levels 分解层数（≥1）/ number of decomposition levels (≥1)
     * @return 分解结果 / decomposition result
     * @throws IllegalArgumentException 未知小波名、levels &lt; 1 或数据为空 / unknown
     *         wavelet name, levels &lt; 1, or empty data
     */
    public static DecompositionResult waveletDecomposition(IVector<Double> data,
            String wavelet, int levels) {
        if (data == null) {
            throw new IllegalArgumentException("data must not be null");
        }
        if (data.length() < 1) {
            throw new IllegalArgumentException("data must contain at least one sample");
        }
        if (levels < 1) {
            throw new IllegalArgumentException("levels must be >= 1, got " + levels);
        }
        ParsedWavelet parsed = parseWaveletName(wavelet);
        int n = data.length();

        WaveletCoefficients coeffs = WaveletAnalysis.discreteWaveletTransform(
                data, parsed.type, levels, parsed.param);

        // trend: coarsest approximation only (all details zeroed)
        IVector<Double> trend = WaveletAnalysis.inverseDiscreteWaveletTransform(
                bandCoefficients(coeffs, true, allFalse(levels)),
                parsed.type, parsed.param, n);

        // seasonal: mid-band details — everything except the finest band
        boolean[] midBand = allFalse(levels);
        for (int i = 1; i < levels; i++) {
            midBand[i] = true;
        }
        IVector<Double> seasonal = WaveletAnalysis.inverseDiscreteWaveletTransform(
                bandCoefficients(coeffs, false, midBand),
                parsed.type, parsed.param, n);

        // residual: natural remainder, no forced coupling to the other two
        IVector<Double> residual = data.sub(trend).sub(seasonal);

        double trendStrength = calculateComponentStrength(trend, data);
        double seasonalStrength = calculateComponentStrength(seasonal, data);
        double residualStrength = calculateComponentStrength(residual, data);

        return new DecompositionResult(trend, seasonal, residual, data, DecompositionModel.ADDITIVE, 0,
                trendStrength, seasonalStrength, residualStrength);
    }

    // ========== private helpers ==========

    private static IVector<Double> calculateTrend(IVector<Double> data, int period) {
        int length = data.length();
        IVector<Double> trend = Linalg.zeros(length);
        int windowSize = Math.max(period, 3);
        for (int i = 0; i < length; i++) {
            int start = Math.max(0, i - windowSize / 2);
            int end = Math.min(length, i + windowSize / 2 + 1);
            trend.set(i, data.slice(start, end).meanValue());
        }
        return trend;
    }

    private static IVector<Double> detrend(IVector<Double> data, IVector<Double> trend, DecompositionModel model) {
        return model == DecompositionModel.ADDITIVE ? data.sub(trend) : data.divide(trend);
    }

    private static IVector<Double> calculateSeasonal(IVector<Double> detrended, int period) {
        int length = detrended.length();
        IVector<Double> seasonal = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            int seasonalIndex = i % period;
            double seasonalValue = 0.0;
            int count = 0;
            for (int j = seasonalIndex; j < length; j += period) {
                seasonalValue += detrended.get(j);
                count++;
            }
            if (count > 0) {
                seasonal.set(i, seasonalValue / count);
            }
        }
        double mean = seasonal.meanValue();
        return seasonal.subScalar(mean);
    }

    private static IVector<Double> calculateResidual(IVector<Double> data, IVector<Double> trend,
            IVector<Double> seasonal, DecompositionModel model) {
        return model == DecompositionModel.ADDITIVE
                ? data.sub(trend).sub(seasonal)
                : data.divide(trend).divide(seasonal);
    }

    private static double calculateComponentStrength(IVector<Double> component, IVector<Double> original) {
        double componentVar = component.varValue();
        double originalVar = original.varValue();
        return originalVar == 0 ? 0.0 : Math.max(0, 1 - componentVar / originalVar);
    }

    private static IVector<Double> prewhiten(IVector<Double> data) {
        double mean = data.meanValue();
        double std = data.stdValue();
        return std == 0 ? data : data.subScalar(mean).divideByScalar(std);
    }

    private static IVector<Double> estimateTrend(IVector<Double> data, int period) {
        return calculateTrend(data, period);
    }

    private static IVector<Double> estimateSeasonal(IVector<Double> data, IVector<Double> trend, int period) {
        return calculateSeasonal(data.sub(trend), period);
    }

    private static IVector<Double> smoothSeasonal(IVector<Double> data, int period, int window) {
        int length = data.length();
        IVector<Double> smoothed = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            int seasonalIndex = i % period;
            double value = 0.0;
            int count = 0;
            for (int j = seasonalIndex; j < length; j += period) {
                int start = Math.max(0, j - window / 2);
                int end = Math.min(length, j + window / 2 + 1);
                value += data.slice(start, end).meanValue();
                count++;
            }
            if (count > 0) {
                smoothed.set(i, value / count);
            }
        }
        return smoothed;
    }

    private static IVector<Double> smoothTrend(IVector<Double> data, int window) {
        int length = data.length();
        IVector<Double> smoothed = Linalg.zeros(length);
        for (int i = 0; i < length; i++) {
            int start = Math.max(0, i - window / 2);
            int end = Math.min(length, i + window / 2 + 1);
            smoothed.set(i, data.slice(start, end).meanValue());
        }
        return smoothed;
    }

    // ========== wavelet helpers ==========

    /** 解析后的小波 / A parsed wavelet name. */
    private static final class ParsedWavelet {
        final WaveletAnalysis.WaveletType type;
        final double param;

        ParsedWavelet(WaveletAnalysis.WaveletType type, double param) {
            this.type = type;
            this.param = param;
        }
    }

    /**
     * 把小波名解析为信号端小波类型与参数 / Parse a wavelet name into the signal-side
     * wavelet type and parameter. Accepted (case-insensitive): {@code "haar"} and
     * {@code "db1"}..{@code "db10"}. Anything else raises {@link IllegalArgumentException}
     * naming the offending value and the supported set — the name is never silently
     * ignored or mapped to a different wavelet.
     */
    private static ParsedWavelet parseWaveletName(String wavelet) {
        if (wavelet == null) {
            throw new IllegalArgumentException(
                "Unknown wavelet name: null. Supported names: " + SUPPORTED_WAVELET_NAMES);
        }
        String key = wavelet.trim().toLowerCase(java.util.Locale.ROOT);
        if (key.isEmpty()) {
            throw new IllegalArgumentException(
                "Unknown wavelet name: \"" + wavelet + "\". Supported names: " + SUPPORTED_WAVELET_NAMES);
        }
        if (key.equals("haar")) {
            return new ParsedWavelet(WaveletAnalysis.WaveletType.HAAR, 0);
        }
        for (int order = 1; order <= 10; order++) {
            if (key.equals("db" + order)) {
                // db1 has the Haar taps; DAUBECHIES order 1 is exactly that
                return new ParsedWavelet(WaveletAnalysis.WaveletType.DAUBECHIES, order);
            }
        }
        throw new IllegalArgumentException(
            "Unknown wavelet name: \"" + wavelet + "\". Supported names: " + SUPPORTED_WAVELET_NAMES);
    }

    private static final String SUPPORTED_WAVELET_NAMES = "haar, db1..db10";

    /**
     * 按频带掩码构造系数集合（未选中的带置零）/ Build a coefficient set with the
     * unselected bands zeroed, so IDWT reconstructs only the selected bands.
     */
    private static WaveletCoefficients bandCoefficients(WaveletCoefficients src,
            boolean useApproximation, boolean[] useDetail) {
        IVector<Double> approx = useApproximation
                ? src.approximation
                : Linalg.zeros(src.approximation.length());
        @SuppressWarnings("unchecked")
        IVector<Double>[] details = new IVector[src.levels];
        for (int i = 0; i < src.levels; i++) {
            details[i] = useDetail[i] ? src.details[i] : Linalg.zeros(src.details[i].length());
        }
        return new WaveletCoefficients(approx, details, src.levels);
    }

    private static boolean[] allFalse(int n) {
        return new boolean[n];
    }
}
