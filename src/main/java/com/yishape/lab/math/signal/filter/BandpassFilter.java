package com.yishape.lab.math.signal.filter;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.AbstractSignalProcessor;
import com.yishape.lab.math.signal.core.SignalProcessingException;

/**
 * 带通滤波器实现类 / Bandpass Filter Implementation Class
 * <p>
 * 实现带通滤波器，允许特定频率范围内的信号通过，同时抑制其他频率的信号。
 * 可以使用不同的设计方法，如巴特沃斯、切比雪夫或椭圆设计。
 * </p>
 * <p>
 * Implements bandpass filter that allows signals within a specific frequency range to pass
 * while suppressing signals at other frequencies. Can use different design methods such as
 * Butterworth, Chebyshev, or elliptic design.
 * </p>
 *
 * @author lteb2
 * @version 1.0
 * @since 1.0
 */
public class BandpassFilter extends AbstractSignalProcessor<Double> implements ISignalFilter<Double> {
    
    private FilterType filterType;
    private FilterImplementation implementationType;
    private int order;
    private double[] cutoffFrequencies; // [lowFreq, highFreq]
    private double samplingRate;
    private FilterCoefficients coefficients;
    // 实际设计与递归由 ButterworthFilter 的 BAND_PASS 路径承担，
    // 避免在本类重复一份高阶 Direct Form 递归（极点聚集时展开系数病态会发散）。
    private ButterworthFilter design;
    
    /**
     * 构造函数 / Constructor
     * <p>
     * 创建巴特沃斯带通滤波器。
     * Create Butterworth bandpass filter.
     * </p>
     *
     * @param order 滤波器阶数 / Filter order
     * @param lowFreq 低频截止 / Low frequency cutoff
     * @param highFreq 高频截止 / High frequency cutoff
     * @param samplingRate 采样率 / Sampling rate
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public BandpassFilter(int order, double lowFreq, double highFreq, double samplingRate) throws SignalProcessingException {
        super("Bandpass Filter", "1.0.0");
        
        validateParameters(order, new double[]{lowFreq, highFreq}, samplingRate);
        
        this.filterType = FilterType.BAND_PASS;
        this.implementationType = FilterImplementation.BUTTERWORTH;
        this.order = order;
        this.cutoffFrequencies = new double[]{lowFreq, highFreq};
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
        if (cutoffFreqs.length != 2) {
            throw new SignalProcessingException("带通滤波器需要两个截止频率 / Bandpass filter requires two cutoff frequencies");
        }
        
        double lowFreq = cutoffFreqs[0];
        double highFreq = cutoffFreqs[1];
        double nyquist = samplingRate / 2;
        
        if (lowFreq <= 0 || lowFreq >= nyquist) {
            throw new SignalProcessingException(
                String.format("低频截止必须在(0, %f)范围内 / Low frequency cutoff must be in (0, %f) range", nyquist, nyquist));
        }
        if (highFreq <= 0 || highFreq >= nyquist) {
            throw new SignalProcessingException(
                String.format("高频截止必须在(0, %f)范围内 / High frequency cutoff must be in (0, %f) range", nyquist, nyquist));
        }
        if (lowFreq >= highFreq) {
            throw new SignalProcessingException("低频截止必须小于高频截止 / Low frequency cutoff must be less than high frequency cutoff");
        }
    }
    
    /**
     * 计算带通滤波器系数 / Compute bandpass filter coefficients
     */
    private void computeCoefficients() throws SignalProcessingException {
        try {
            coefficients = computeButterworthBandpassCoefficients();
        } catch (Exception e) {
            throw new SignalProcessingException("计算滤波器系数失败 / Failed to compute filter coefficients", e);
        }
    }
    
    /**
     * 计算巴特沃斯带通滤波器系数 / Compute Butterworth bandpass filter coefficients
     * <p>
     * 低通→带通变换（模拟原型极点 → s 平面带通变换 → 双线性变换）由
     * {@link ButterworthFilter} 的 BAND_PASS 路径统一实现，此处直接复用，
     * 以保证极点公式与归一化约定只有一份实现。
     * </p>
     */
    private FilterCoefficients computeButterworthBandpassCoefficients() throws SignalProcessingException {
        // 用调用方真实的 lo/hi/fs 委托给 ButterworthFilter 的 LP→BP 变换。
        // 旧实现构造 prototype = new ButterworthFilter(order, 1.0, 2.0)（fs=2 ⇒ nyquist=1，
        // 而 cutoff=1 触发 validateParameters 拒绝），构造即抛异常；且 transformLowpassToBandpass
        // 是占位桩（numerator=[1,0…], denominator=[1,1,…,1]）。两者一并由真实变换取代。
        ButterworthFilter bandpassDesign = new ButterworthFilter(
                FilterType.BAND_PASS, order, cutoffFrequencies, samplingRate);
        this.design = bandpassDesign;
        return bandpassDesign.getCoefficients();
    }
    
    /**
     * 滤波信号 / Filter signal
     * <p>
     * 对输入信号进行带通滤波处理。
     * Apply bandpass filtering to input signal.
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
        // 委托给 ButterworthFilter 的二阶级联递推，与 BandStopFilter 同一实现
        return design.filter(signal);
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
     * @param frequencies 频率点数组 / Frequency point array
     * @return 频率响应 / Frequency response
     * @throws SignalProcessingException 计算过程中发生错误时抛出 / Thrown when errors occur during calculation
     */
    @Override
    public FrequencyResponse getFrequencyResponse(double[] frequencies) throws SignalProcessingException {
        // 由真实系数求 H(e^{jw})，与 ButterworthFilter.getFrequencyResponse 同一约定。
        return design.getFrequencyResponse(frequencies);
    }
    
    @Override
    protected IVector<Double> doProcess(IVector<Double> input) throws SignalProcessingException {
        return filter(input);
    }

    /**
     * 克隆带通滤波器 / Clone Bandpass filter
     * @return 带通滤波器副本 / Bandpass filter copy
     */
    @Override
    public BandpassFilter clone() {
        try {
            return new BandpassFilter(order, cutoffFrequencies[0], cutoffFrequencies[1], samplingRate);
        } catch (SignalProcessingException e) {
            // 这不应该发生，因为我们已经验证了参数 / This should not happen since we've validated parameters
            throw new RuntimeException("克隆带通滤波器失败 / Failed to clone bandpass filter", e);
        }
    }
}