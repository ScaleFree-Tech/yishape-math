package com.yishape.lab.math.signal.filter;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.core.AbstractSignalProcessor;
import com.yishape.lab.math.signal.core.Complex;
import com.yishape.lab.math.signal.core.SignalProcessingException;

/**
 * 巴特沃斯滤波器实现类 / Butterworth Filter Implementation Class
 * <p>
 * 实现巴特沃斯滤波器，这是一种具有最大平坦幅频响应的滤波器。
 * 巴特沃斯滤波器在通带内具有非常平坦的响应，在阻带内单调下降。
 * </p>
 * <p>
 * Implements Butterworth filter, a filter with maximally flat frequency response.
 * Butterworth filter has very flat response in passband and monotonic decrease in stopband.
 * </p>
 *
 * @author lteb2
 * @version 1.0
 * @since 1.0
 */
public class ButterworthFilter extends AbstractSignalProcessor<Double> implements ISignalFilter<Double> {
    
    private FilterType filterType;
    private FilterImplementation implementationType;
    private int order;
    private double[] cutoffFrequencies;
    private double samplingRate;
    private FilterCoefficients coefficients;
    /** 二阶级联，每行 [b0, b1, b2, a1, a2] */
    private double[][] sections;
    
    /**
     * 构造函数 / Constructor
     * <p>
     * 创建巴特沃斯低通滤波器。
     * Create Butterworth low-pass filter.
     * </p>
     *
     * @param order 滤波器阶数 / Filter order
     * @param cutoffFreq 截止频率 / Cutoff frequency
     * @param samplingRate 采样率 / Sampling rate
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public ButterworthFilter(int order, double cutoffFreq, double samplingRate) throws SignalProcessingException {
        super("Butterworth Filter", "1.0.0");
        
        validateParameters(order, new double[]{cutoffFreq}, samplingRate);
        
        this.filterType = FilterType.LOW_PASS;
        this.implementationType = FilterImplementation.BUTTERWORTH;
        this.order = order;
        this.cutoffFrequencies = new double[]{cutoffFreq};
        this.samplingRate = samplingRate;
        
        computeCoefficients();
    }
    
    /**
     * 构造函数 / Constructor
     * <p>
     * 创建指定类型的巴特沃斯滤波器。
     * Create Butterworth filter of specified type.
     * </p>
     *
     * @param filterType 滤波器类型 / Filter type
     * @param order 滤波器阶数 / Filter order
     * @param cutoffFreqs 截止频率数组 / Cutoff frequency array
     * @param samplingRate 采样率 / Sampling rate
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public ButterworthFilter(FilterType filterType, int order, double[] cutoffFreqs, double samplingRate) throws SignalProcessingException {
        super("Butterworth Filter", "1.0.0");
        
        validateParameters(order, cutoffFreqs, samplingRate);
        validateFilterType(filterType, cutoffFreqs);
        
        this.filterType = filterType;
        this.implementationType = FilterImplementation.BUTTERWORTH;
        this.order = order;
        this.cutoffFrequencies = cutoffFreqs.clone();
        this.samplingRate = samplingRate;
        
        computeCoefficients();
    }
    
    /**
     * 验证参数 / Validate parameters
     */
    private void validateParameters(int order, double[] cutoffFreqs, double samplingRate) throws SignalProcessingException {
        if (order <= 0) {
            throw new SignalProcessingException("滤波器阶数必须大于0 / Filter order must be greater than 0");
        }
        if (samplingRate <= 0) {
            throw new SignalProcessingException("采样率必须大于0 / Sampling rate must be greater than 0");
        }
        
        double nyquist = samplingRate / 2;
        for (double freq : cutoffFreqs) {
            if (freq <= 0 || freq >= nyquist) {
                throw new SignalProcessingException(
                    String.format("截止频率必须在(0, %f)范围内 / Cutoff frequency must be in (0, %f) range", nyquist, nyquist));
            }
        }
    }
    
    /**
     * 验证滤波器类型 / Validate filter type
     */
    private void validateFilterType(FilterType filterType, double[] cutoffFreqs) throws SignalProcessingException {
        if ((filterType == FilterType.BAND_PASS || filterType == FilterType.BAND_STOP) && cutoffFreqs.length != 2) {
            throw new SignalProcessingException("带通和带阻滤波器需要两个截止频率 / Band-pass and band-stop filters require two cutoff frequencies");
        }
        if ((filterType == FilterType.LOW_PASS || filterType == FilterType.HIGH_PASS) && cutoffFreqs.length != 1) {
            throw new SignalProcessingException("低通和高通滤波器需要一个截止频率 / Low-pass and high-pass filters require one cutoff frequency");
        }
    }
    
    /**
     * 计算巴特沃斯滤波器系数 / Compute Butterworth filter coefficients
     * <p>
     * 设计路径：数字极点/零点 → 二阶级联（SOS）→ 展开传递函数。
     * </p>
     */
    private void computeCoefficients() throws SignalProcessingException {
        try {
            Complex[] digitalPoleRoots = digitalPoles();
            Complex[] digitalZeroRoots = digitalZeros();
            this.sections = buildSections(digitalPoleRoots, digitalZeroRoots, normalizationPoint());
            this.coefficients = expandSections(this.sections);
        } catch (Exception e) {
            throw new SignalProcessingException("计算滤波器系数失败 / Failed to compute filter coefficients", e);
        }
    }

    /**
     * 数字域极点 / Digital-domain poles.
     * <p>
     * 模拟原型极点 → 类型相关的 s 域变换 → 双线性变换。
     * </p>
     */
    private Complex[] digitalPoles() {
        double[] cuts = cutoffFrequencies;
        double fs = samplingRate;
        Complex[] lpPoles = computeButterworthPoles(order);
        switch (filterType) {
            case LOW_PASS: {
                double omegaC = 2 * Math.PI * cuts[0] / fs;
                double warped = 2.0 * Math.tan(omegaC / 2.0);
                Complex[] out = new Complex[order];
                for (int i = 0; i < order; i++) {
                    out[i] = bilinearMap(new Complex(lpPoles[i].real * warped, lpPoles[i].imag * warped));
                }
                return out;
            }
            case HIGH_PASS: {
                double omegaC = 2 * Math.PI * cuts[0] / fs;
                double warped = 2.0 * Math.tan(omegaC / 2.0);
                double w2 = warped * warped;
                Complex[] out = new Complex[order];
                for (int i = 0; i < order; i++) {
                    // s_lp = w^2 / s_hp  =>  s_hp = w^2 / s_lp = w^2 * conj(p) / |p|^2; normalized |p|=1
                    double re = lpPoles[i].real;
                    double im = lpPoles[i].imag;
                    double mag2 = re * re + im * im;
                    out[i] = bilinearMap(new Complex(w2 * re / mag2, -w2 * im / mag2));
                }
                return out;
            }
            case BAND_PASS: {
                double[] wa = prewarpedBand();
                double w0 = Math.sqrt(wa[0] * wa[1]);
                double bw = wa[1] - wa[0];
                // each low-pass pole yields a band-pass pole pair: s = (p*B +/- sqrt(p^2*B^2 - 4*w0^2)) / 2
                Complex[] out = new Complex[order * 2];
                for (int i = 0; i < order; i++) {
                    double a = lpPoles[i].real * bw;
                    double b = lpPoles[i].imag * bw;
                    Complex disc = new Complex(a * a - b * b - 4.0 * w0 * w0, 2.0 * a * b).sqrt();
                    out[2 * i] = bilinearMap(new Complex((a + disc.real) / 2.0, (b + disc.imag) / 2.0));
                    out[2 * i + 1] = bilinearMap(new Complex((a - disc.real) / 2.0, (b - disc.imag) / 2.0));
                }
                return out;
            }
            case BAND_STOP: {
                double[] wa = prewarpedBand();
                double w0 = Math.sqrt(wa[0] * wa[1]);
                double bw = wa[1] - wa[0];
                // s^2 - (B/p)*s + w0^2 = 0  =>  s = (B/p +/- sqrt(B^2/p^2 - 4*w0^2)) / 2
                Complex[] out = new Complex[order * 2];
                for (int i = 0; i < order; i++) {
                    Complex p = lpPoles[i];
                    double mag2 = p.real * p.real + p.imag * p.imag;
                    double br = bw * p.real / mag2;
                    double bi = -bw * p.imag / mag2;
                    Complex disc = new Complex(br * br - bi * bi - 4.0 * w0 * w0, 2.0 * br * bi).sqrt();
                    out[2 * i] = bilinearMap(new Complex((br + disc.real) / 2.0, (bi + disc.imag) / 2.0));
                    out[2 * i + 1] = bilinearMap(new Complex((br - disc.real) / 2.0, (bi - disc.imag) / 2.0));
                }
                return out;
            }
            default:
                throw new IllegalStateException("不支持的滤波器类型 / Unsupported filter type: " + filterType);
        }
    }

    /**
     * 数字域零点 / Digital-domain zeros.
     * <p>
     * 低通零点全在 z=-1，高通全在 z=+1，带通在 ±1，带阻落在模拟陷波点 s=±j*w0 的双线性像上。
     * 带阻零点必须用 omega_z = 2*atan(w0/2)（数字频率）；用 (wc1+wc2)/2 会把陷波中心放偏。
     * </p>
     */
    private Complex[] digitalZeros() {
        Complex plusOne = new Complex(1.0, 0.0);
        Complex minusOne = new Complex(-1.0, 0.0);
        switch (filterType) {
            case LOW_PASS:
                return repeatComplex(minusOne, order);
            case HIGH_PASS:
                return repeatComplex(plusOne, order);
            case BAND_PASS: {
                Complex[] out = new Complex[order * 2];
                for (int i = 0; i < order; i++) {
                    out[2 * i] = plusOne;
                    out[2 * i + 1] = minusOne;
                }
                return out;
            }
            case BAND_STOP: {
                double[] wa = prewarpedBand();
                double w0 = Math.sqrt(wa[0] * wa[1]);
                double omegaZero = 2.0 * Math.atan(w0 / 2.0);
                Complex zPos = Complex.unit(omegaZero);
                Complex zNeg = zPos.conjugate();
                Complex[] out = new Complex[order * 2];
                for (int i = 0; i < order; i++) {
                    out[2 * i] = zPos;
                    out[2 * i + 1] = zNeg;
                }
                return out;
            }
            default:
                throw new IllegalStateException("不支持的滤波器类型 / Unsupported filter type: " + filterType);
        }
    }

    /**
     * 增益归一化点 / Gain normalization point on the unit circle.
     */
    private Complex normalizationPoint() {
        switch (filterType) {
            case HIGH_PASS:
                return new Complex(-1.0, 0.0);
            case BAND_PASS: {
                double wc1 = 2.0 * Math.PI * cutoffFrequencies[0] / samplingRate;
                double wc2 = 2.0 * Math.PI * cutoffFrequencies[1] / samplingRate;
                return Complex.unit((wc1 + wc2) / 2.0);
            }
            default:
                // low-pass and band-stop normalize DC gain
                return Complex.ONE;
        }
    }

    /**
     * 双线性预畸变的模拟带边频率 [wa1, wa2] / Prewarped analog band edges.
     */
    private double[] prewarpedBand() {
        double wc1 = 2.0 * Math.PI * cutoffFrequencies[0] / samplingRate;
        double wc2 = 2.0 * Math.PI * cutoffFrequencies[1] / samplingRate;
        return new double[]{2.0 * Math.tan(wc1 / 2.0), 2.0 * Math.tan(wc2 / 2.0)};
    }

    private static Complex[] repeatComplex(Complex value, int count) {
        Complex[] out = new Complex[count];
        java.util.Arrays.fill(out, value);
        return out;
    }

    /**
     * 把根整理成实系数二次（或一次）因子 [1, c1, c2]（按 z^-1 的升幂）。
     * 共轭复根对合并为 1 - 2*Re(p)*z^-1 + |p|^2*z^-2；实根保持一次。
     */
    private static double[][] realQuadraticFactors(Complex[] roots) {
        java.util.ArrayList<double[]> out = new java.util.ArrayList<>();
        for (int i = 0; i < roots.length; i++) {
            Complex r = roots[i];
            if (Math.abs(r.imag) < 1e-15) {
                out.add(new double[]{1.0, -r.real, 0.0});
            } else if (r.imag > 0) {
                out.add(new double[]{1.0, -2.0 * r.real, r.real * r.real + r.imag * r.imag});
            }
            // negative-imaginary roots are handled as the conjugate half of a pair
        }
        return out.toArray(new double[0][]);
    }

    /**
     * 合并一次因子使数量与对侧一致 / Merge linear factors so counts match the other side.
     * <p>
     * 把两个一次因子乘成一个二次因子不改变总传递函数，只改变级联分段方式。
     * </p>
     */
    private static double[][] mergeLinearFactors(double[][] factors, int target) {
        java.util.ArrayList<double[]> list = new java.util.ArrayList<>(java.util.Arrays.asList(factors));
        while (list.size() > target) {
            int first = -1, second = -1;
            for (int i = 0; i < list.size(); i++) {
                if (list.get(i)[2] == 0.0) {
                    if (first < 0) first = i;
                    else { second = i; break; }
                }
            }
            if (first < 0 || second < 0) {
                throw new IllegalStateException(
                    "无法配对滤波器因子 / Cannot pair filter factors: have " + list.size() + ", need " + target);
            }
            double[] a = list.get(first);
            double[] b = list.get(second);
            // (1 + a1 z^-1)(1 + b1 z^-1) = 1 + (a1+b1) z^-1 + a1*b1 z^-2
            double[] merged = new double[]{1.0, a[1] + b[1], a[1] * b[1]};
            list.remove(second);
            list.remove(first);
            list.add(merged);
        }
        return list.toArray(new double[0][]);
    }

    /**
     * 由极点/零点构造二阶级联，每节在归一化点增益为 1。
     * <p>
     * 每节系数直接由一对共轭根给出，不经过高阶多项式展开——展开后的单项式系数在极点聚集时
     * 病态（舍入把根推到单位圆外），Direct Form 递归随即发散。逐节归一化避免用
     * sum(系数) 求增益时的灾难性相消（零点贴近 z=1 时 num(1) 会被求和抹成 0 → 增益溢出）。
     * </p>
     */
    private static double[][] buildSections(Complex[] poles, Complex[] zeros, Complex normZ) {
        double[][] poleFactors = realQuadraticFactors(poles);
        double[][] zeroFactors = realQuadraticFactors(zeros);
        // 配对节时两侧因子数必须相同。总次数恒等，故必有 rp ≡ rz (mod 2)，
        // 多出因子的一侧一定还能再合并两个一次因子（全二次时两侧数量必然相等）。
        if (poleFactors.length > zeroFactors.length) {
            poleFactors = mergeLinearFactors(poleFactors, zeroFactors.length);
        } else if (zeroFactors.length > poleFactors.length) {
            zeroFactors = mergeLinearFactors(zeroFactors, poleFactors.length);
        }
        // zeta = e^{-jw} = conj(normZ) (normalization point lies on the unit circle)
        double zRe = normZ.real;
        double zIm = -normZ.imag;
        double z2Re = zRe * zRe - zIm * zIm;
        double z2Im = 2.0 * zRe * zIm;
        double[][] out = new double[poleFactors.length][5];
        for (int k = 0; k < poleFactors.length; k++) {
            double a1 = poleFactors[k][1], a2 = poleFactors[k][2];
            double b1 = zeroFactors[k][1], b2 = zeroFactors[k][2];
            double numRe = 1.0 + b1 * zRe + b2 * z2Re;
            double numIm = b1 * zIm + b2 * z2Im;
            double denRe = 1.0 + a1 * zRe + a2 * z2Re;
            double denIm = a1 * zIm + a2 * z2Im;
            double numMag = Math.sqrt(numRe * numRe + numIm * numIm);
            double denMag = Math.sqrt(denRe * denRe + denIm * denIm);
            if (numMag == 0.0 || !Double.isFinite(numMag) || !Double.isFinite(denMag)) {
                throw new IllegalStateException("滤波器因子增益退化 / Degenerate section gain at normalization point");
            }
            double scale = denMag / numMag;
            out[k][0] = scale;
            out[k][1] = scale * b1;
            out[k][2] = scale * b2;
            out[k][3] = a1;
            out[k][4] = a2;
        }
        return out;
    }

    /**
     * 级联展开为单分子/分母传递函数（仅供 {@link #getCoefficients()} 暴露）。
     */
    private static FilterCoefficients expandSections(double[][] sectionArray) {
        double[] num = new double[]{1.0};
        double[] den = new double[]{1.0};
        for (double[] s : sectionArray) {
            boolean secondOrder = s[2] != 0.0 || s[4] != 0.0;
            double[] numFactor = secondOrder ? new double[]{s[0], s[1], s[2]} : new double[]{s[0], s[1]};
            double[] denFactor = secondOrder ? new double[]{1.0, s[3], s[4]} : new double[]{1.0, s[3]};
            num = convolve(num, numFactor);
            den = convolve(den, denFactor);
        }
        return new FilterCoefficients(num, den);
    }

    private static double[] convolve(double[] a, double[] b) {
        double[] out = new double[a.length + b.length - 1];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < b.length; j++) {
                out[i + j] += a[i] * b[j];
            }
        }
        return out;
    }

    /**
     * 双线性变换: 模拟 s 域映射到数字 z 域。
     * Bilinear transform: map analog s-domain to digital z-domain.
     * z = (2 + s) / (2 - s)，使用归一化采样周期 T=1.
     */
    private static Complex bilinearMap(Complex s) {
        double denRe = 2.0 - s.real;
        double denIm = -s.imag;
        double den2 = denRe * denRe + denIm * denIm;
        double zRe = ((2.0 + s.real) * denRe + s.imag * denIm) / den2;
        double zIm = (s.imag * denRe - (2.0 + s.real) * denIm) / den2;
        return new Complex(zRe, zIm);
    }

    /**
     * 计算巴特沃斯模拟原型极点（归一化截止频率 = 1 rad/s）。
     * Compute Butterworth analog prototype poles (normalized cutoff = 1 rad/s).
     */
    private Complex[] computeButterworthPoles(int n) {
        Complex[] poles = new Complex[n];
        for (int k = 0; k < n; k++) {
            // angle in (pi/2, 3pi/2) => cos(angle) < 0: poles land in the left half plane (stable).
            // Negating cos/sin here would mirror every pole into the right half plane,
            // and the bilinear map then places them outside the unit circle and the recursion diverges.
            double angle = Math.PI * (2 * k + n + 1) / (2 * n);
            poles[k] = new Complex(Math.cos(angle), Math.sin(angle));
        }
        return poles;
    }
    
    /**
     * 滤波信号 / Filter signal
     * <p>
     * 对输入信号进行滤波处理。
     * Apply filtering to input signal.
     * </p>
     *
     * @param signal 输入信号 / Input signal
     * @return 滤波后的信号 / Filtered signal
     * @throws SignalProcessingException 滤波过程中发生错误时抛出 / Thrown when errors occur during filtering
     */
    @Override
    public IVector<Double> filter(IVector<Double> signal) throws SignalProcessingException {
        if (signal == null || signal.length() == 0) {
            throw new SignalProcessingException("输入信号不能为空 / Input signal cannot be empty");
        }

        try {
            double[] buf = signal.toDoubleArray();
            applyCascade(buf);
            return Linalg.vector(buf);
        } catch (Exception e) {
            throw new SignalProcessingException("滤波处理失败 / Filtering failed", e);
        }
    }

    /**
     * 逐节转置直接 II 型递推 / Cascaded transposed direct-form II.
     * <p>
     * SISD: sequential IIR recursion, structurally serial.
     * 单分子高阶 Direct Form 递归在极点聚集时会因展开系数舍入发散（order≥5 且截止贴近
     * 0/nyquist 时实测 1e17+）；二阶级联的 a1/a2 直接来自一对共轭极点，不经多项式展开。
     * </p>
     */
    private void applyCascade(double[] buf) {
        for (double[] s : sections) {
            double b0 = s[0], b1 = s[1], b2 = s[2], a1 = s[3], a2 = s[4];
            double d1 = 0.0, d2 = 0.0;
            for (int i = 0; i < buf.length; i++) {
                double x = buf[i];
                double y = b0 * x + d1;
                d1 = b1 * x - a1 * y + d2;
                d2 = b2 * x - a2 * y;
                buf[i] = y;
            }
        }
    }
    
    @Override
    public FilterType getFilterType() {
        return filterType;
    }

    /**
     * 获取滤波器实现类型 / Get filter implementation type
     * @return 滤波器实现类型 / Filter implementation type
     */
    @Override
    public FilterImplementation getImplementationType() {
        return implementationType;
    }

    /**
     * 获取滤波器阶数 / Get filter order
     * @return 滤波器阶数 / Filter order
     */
    @Override
    public int getOrder() {
        return order;
    }

    /**
     * 获取截止频率 / Get cutoff frequencies
     * @return 截止频率数组 / Cutoff frequency array
     */
    @Override
    public double[] getCutoffFrequencies() {
        return cutoffFrequencies.clone();
    }

    /**
     * 设置截止频率 / Set cutoff frequencies
     * @param frequencies 截止频率数组 / Cutoff frequency array
     * @throws SignalProcessingException 频率设置无效时抛出 / Thrown when frequency setting is invalid
     */
    @Override
    public void setCutoffFrequencies(double... frequencies) throws SignalProcessingException {
        validateParameters(order, frequencies, samplingRate);
        this.cutoffFrequencies = frequencies.clone();
        computeCoefficients(); // 重新计算系数 / Recalculate coefficients
    }
    
    @Override
    public double getSamplingRate() {
        return samplingRate;
    }

    /**
     * 设置采样率 / Set sampling rate
     * @param samplingRate 采样率 / Sampling rate
     * @throws SignalProcessingException 采样率设置无效时抛出 / Thrown when sampling rate setting is invalid
     */
    @Override
    public void setSamplingRate(double samplingRate) throws SignalProcessingException {
        validateParameters(order, cutoffFrequencies, samplingRate);
        this.samplingRate = samplingRate;
        computeCoefficients(); // 重新计算系数 / Recalculate coefficients
    }

    /**
     * 获取滤波器系数 / Get filter coefficients
     * @return 滤波器系数 / Filter coefficients
     */
    @Override
    public FilterCoefficients getCoefficients() {
        return coefficients;
    }

    /**
     * 计算滤波器的频率响应 / Calculate frequency response of filter
     * <p>
     * 通过计算 H(e^{jw}) = sum(b_k·e^{-jwk}) / sum(a_k·e^{-jwk}) 得到幅频和相频响应。
     * Compute magnitude and phase response by evaluating H(e^{jw}) at each frequency.
     * </p>
     *
     * @param frequencies 频率点数组 (Hz) / Frequency point array (Hz)
     * @return 频率响应 / Frequency response
     */
    @Override
    public FrequencyResponse getFrequencyResponse(double[] frequencies) throws SignalProcessingException {
        double[] magnitude = new double[frequencies.length];
        double[] phase = new double[frequencies.length];

        // H(e^{jw}) = prod_k (b0 + b1 zeta + b2 zeta^2) / (1 + a1 zeta + a2 zeta^2), zeta = e^{-jw}.
        // 幅值在 log 域累加：高阶级联各节增益可能跨越多个数量级，直接连乘会溢出/下溢。
        for (int i = 0; i < frequencies.length; i++) {
            double omega = 2.0 * Math.PI * frequencies[i] / samplingRate;
            double zRe = Math.cos(-omega);
            double zIm = Math.sin(-omega);
            double z2Re = zRe * zRe - zIm * zIm;
            double z2Im = 2.0 * zRe * zIm;
            double logMag = 0.0;
            double totalPhase = 0.0;
            for (double[] s : sections) {
                double numRe = s[0] + s[1] * zRe + s[2] * z2Re;
                double numIm = s[1] * zIm + s[2] * z2Im;
                double denRe = 1.0 + s[3] * zRe + s[4] * z2Re;
                double denIm = s[3] * zIm + s[4] * z2Im;
                double numMag = Math.sqrt(numRe * numRe + numIm * numIm);
                double denMag = Math.sqrt(denRe * denRe + denIm * denIm);
                if (numMag == 0.0) {
                    logMag = Double.NEGATIVE_INFINITY;
                } else if (Double.isFinite(logMag)) {
                    logMag += Math.log(numMag) - Math.log(denMag);
                }
                totalPhase += Math.atan2(numIm, numRe) - Math.atan2(denIm, denRe);
            }
            magnitude[i] = Math.exp(logMag);
            phase[i] = totalPhase;
        }

        return new FrequencyResponse(frequencies, magnitude, phase);
    }
    
    @Override
    protected IVector<Double> doProcess(IVector<Double> input) throws SignalProcessingException {
        return filter(input);
    }

    /**
     * 克隆巴特沃斯滤波器 / Clone Butterworth filter
     * @return 巴特沃斯滤波器副本 / Butterworth filter copy
     */
    @Override
    public ButterworthFilter clone() {
        try {
            return new ButterworthFilter(filterType, order, cutoffFrequencies, samplingRate);
        } catch (SignalProcessingException e) {
            // 这不应该发生，因为我们已经验证了参数 / This should not happen since we've validated parameters
            throw new RuntimeException("克隆巴特沃斯滤波器失败 / Failed to clone Butterworth filter", e);
        }
    }
}