package com.yishape.lab.math.signal.filter;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.signal.core.AbstractSignalProcessor;
import com.yishape.lab.math.signal.core.SignalProcessingException;

/**
 * 带阻滤波器实现类 / Band-stop Filter Implementation Class
 * <p>
 * 实现带阻滤波器（陷波滤波器），用于滤除特定频率范围内的信号。
 * 基于二阶节的巴特沃斯带阻滤波器设计。
 * </p>
 * <p>
 * Implements band-stop filter (notch filter) for filtering out signals within a specific frequency range.
 * Based on second-order sections Butterworth band-stop filter design.
 * </p>
 *
 * @author lteb2
 * @version 1.0
 * @since 1.0
 */
public class BandStopFilter extends AbstractSignalProcessor<Double> implements ISignalFilter<Double> {
    
    private ISignalFilter.FilterType filterType;
    private ISignalFilter.FilterImplementation implementationType;
    private int order;  // 滤波器阶数 / Filter order
    private double lowCutoffFrequency;  // 低截止频率 / Low cutoff frequency
    private double highCutoffFrequency;  // 高截止频率 / High cutoff frequency
    private double samplingRate; // 采样率 / Sampling rate
    // 实际设计由 ButterworthFilter 的 BAND_STOP 路径承担（模拟原型极点 → 带阻变换 → 双线性），
    // 保证与 BandpassFilter 共用同一套归一化/预畸变约定，且 order 真正参与设计。
    private ButterworthFilter design;
    
    /**
     * 构造函数 / Constructor
     * <p>
     * 创建带阻滤波器。
     * Create band-stop filter.
     * </p>
     *
     * @param order 滤波器阶数 / Filter order
     * @param lowCutoffFrequency 低截止频率 / Low cutoff frequency
     * @param highCutoffFrequency 高截止频率 / High cutoff frequency
     * @param samplingRate 采样率 / Sampling rate
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public BandStopFilter(int order, double lowCutoffFrequency, double highCutoffFrequency, double samplingRate) throws SignalProcessingException {
        super("Band-stop Filter", "1.0.0");

        validateParameters(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);

        this.filterType = ISignalFilter.FilterType.BAND_STOP;
        this.implementationType = ISignalFilter.FilterImplementation.BUTTERWORTH;
        this.order = order;
        this.lowCutoffFrequency = lowCutoffFrequency;
        this.highCutoffFrequency = highCutoffFrequency;
        this.samplingRate = samplingRate;
        this.design = buildDesign();
    }

    /**
     * 构建底层巴特沃斯带阻设计 / Build underlying Butterworth band-stop design
     */
    private ButterworthFilter buildDesign() throws SignalProcessingException {
        return new ButterworthFilter(
                ISignalFilter.FilterType.BAND_STOP,
                order,
                new double[]{lowCutoffFrequency, highCutoffFrequency},
                samplingRate);
    }
    
    /**
     * 验证参数 / Validate parameters
     */
    private void validateParameters(int order, double lowCutoffFrequency, double highCutoffFrequency, double samplingRate) throws SignalProcessingException {
        if (order <= 0) {
            throw new SignalProcessingException("滤波器阶数必须大于0 / Filter order must be greater than 0");
        }
        if (samplingRate <= 0) {
            throw new SignalProcessingException("采样率必须大于0 / Sampling rate must be greater than 0");
        }
        // 与 ButterworthFilter/BandpassFilter 同一约定：截止频率必须严格落在 (0, nyquist)。
        // 旧校验允许 low==0 / high==nyquist，会绕过底层设计的参数检查。
        double nyquist = samplingRate / 2.0;
        if (lowCutoffFrequency <= 0 || lowCutoffFrequency >= nyquist) {
            throw new SignalProcessingException(
                String.format("低截止频率必须在(0, %f)范围内 / Low cutoff frequency must be in (0, %f) range", nyquist, nyquist));
        }
        if (highCutoffFrequency <= 0 || highCutoffFrequency >= nyquist) {
            throw new SignalProcessingException(
                String.format("高截止频率必须在(0, %f)范围内 / High cutoff frequency must be in (0, %f) range", nyquist, nyquist));
        }
        if (lowCutoffFrequency >= highCutoffFrequency) {
            throw new SignalProcessingException("低截止频率必须小于高截止频率 / Low cutoff frequency must be less than high cutoff frequency");
        }
    }
    
    /**
     * 滤波信号 / Filter signal
     * <p>
     * 对输入信号进行带阻滤波处理。
     * Apply band-stop filtering to input signal.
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
        // 委托给 ButterworthFilter 的 DF-I 递推（SISD: sequential IIR recursion, structurally serial）
        return design.filter(signal);
    }
    
    @Override
    public ISignalFilter.FilterType getFilterType() {
        return filterType;
    }
    
    @Override
    public ISignalFilter.FilterImplementation getImplementationType() {
        return implementationType;
    }
    
    @Override
    public int getOrder() {
        return order;
    }
    
    @Override
    public double[] getCutoffFrequencies() {
        return new double[]{lowCutoffFrequency, highCutoffFrequency};
    }
    
    @Override
    public void setCutoffFrequencies(double... frequencies) throws SignalProcessingException {
        if (frequencies.length != 2) {
            throw new SignalProcessingException("带阻滤波器需要两个截止频率 / Band-stop filter requires two cutoff frequencies");
        }
        validateParameters(order, frequencies[0], frequencies[1], samplingRate);
        this.lowCutoffFrequency = frequencies[0];
        this.highCutoffFrequency = frequencies[1];
        this.design = buildDesign();
    }

    @Override
    public double getSamplingRate() {
        return samplingRate;
    }

    @Override
    public void setSamplingRate(double samplingRate) throws SignalProcessingException {
        validateParameters(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
        this.samplingRate = samplingRate;
        this.design = buildDesign();
    }
    
    @Override
    public ISignalFilter.FilterCoefficients getCoefficients() {
        return design.getCoefficients();
    }

    @Override
    public ISignalFilter.FrequencyResponse getFrequencyResponse(double[] frequencies) throws SignalProcessingException {
        return design.getFrequencyResponse(frequencies);
    }
    
    /**
     * 获取低截止频率 / Get low cutoff frequency
     */
    public double getLowCutoffFrequency() {
        return lowCutoffFrequency;
    }
    
    /**
     * 设置低截止频率 / Set low cutoff frequency
     *
     * @param lowCutoffFrequency 低截止频率 / Low cutoff frequency
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public void setLowCutoffFrequency(double lowCutoffFrequency) throws SignalProcessingException {
        validateParameters(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
        this.lowCutoffFrequency = lowCutoffFrequency;
        this.design = buildDesign();
    }
    
    /**
     * 获取高截止频率 / Get high cutoff frequency
     */
    public double getHighCutoffFrequency() {
        return highCutoffFrequency;
    }
    
    /**
     * 设置高截止频率 / Set high cutoff frequency
     *
     * @param highCutoffFrequency 高截止频率 / High cutoff frequency
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public void setHighCutoffFrequency(double highCutoffFrequency) throws SignalProcessingException {
        validateParameters(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
        this.highCutoffFrequency = highCutoffFrequency;
        this.design = buildDesign();
    }
    
  
    /**
     * 设置滤波器阶数 / Set filter order
     *
     * @param order 滤波器阶数 / Filter order
     * @throws SignalProcessingException 参数无效时抛出 / Thrown when parameters are invalid
     */
    public void setOrder(int order) throws SignalProcessingException {
        validateParameters(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
        this.order = order;
        this.design = buildDesign();
    }
    
    @Override
    protected IVector<Double> doProcess(IVector<Double> input) throws SignalProcessingException {
        return filter(input);
    }
    
    @Override
    public BandStopFilter clone() {
        try {
            return new BandStopFilter(order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
        } catch (SignalProcessingException e) {
            // This should not happen as we're cloning valid parameters
            throw new RuntimeException("克隆带阻滤波器失败 / Failed to clone band-stop filter", e);
        }
    }
    
    @Override
    public String toString() {
        return String.format("BandStopFilter{order=%d, lowCutoffFrequency=%f, highCutoffFrequency=%f, samplingRate=%f}", 
                           order, lowCutoffFrequency, highCutoffFrequency, samplingRate);
    }
}