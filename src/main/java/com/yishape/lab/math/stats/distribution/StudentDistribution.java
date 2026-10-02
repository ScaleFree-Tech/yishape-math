package com.yishape.lab.math.stats.distribution;

import com.yishape.lab.math.RereMathUtil;
import java.io.Serializable;
import com.yishape.lab.math.linalg.IDoubleVector;

/**
 * t分布 (Student's t-Distribution)
 *
 * t分布是统计学中用于小样本推断的重要分布，特别是在总体方差未知时。 其概率密度函数为：f(x) = Γ((ν+1)/2) / (√(νπ) *
 * Γ(ν/2)) * (1 + x²/ν)^(-(ν+1)/2) 其中ν是自由度。
 *
 * Student's t-distribution is an important distribution in statistics for small
 * sample inference, especially when the population variance is unknown. Its
 * probability density function is: f(x) = Γ((ν+1)/2) / (√(νπ) * Γ(ν/2)) * (1 +
 * x²/ν)^(-(ν+1)/2) where ν is the degrees of freedom.
 *
 * @author lteb2
 */
public class StudentDistribution implements IContinuousDistribution, Serializable {

    private static final long serialVersionUID = 1L;

    /**
     * 自由度 / Degrees of freedom
     */
    private final double degreesOfFreedom;

    /**
     * 位置参数 / Location parameter
     */
    private final double location;

    /**
     * 尺度参数 / Scale parameter
     */
    private final double scale;

    /**
     * 预计算的常数 / Precomputed constants
     */
    private final double normalizationConstant;
    private final double halfDof;
    private final double halfDofPlusHalf;

    /**
     * 构造函数 Constructor
     *
     * @param degreesOfFreedom 自由度，必须大于0 / Degrees of freedom, must be greater
     * than 0
     * @throws IllegalArgumentException 如果自由度小于等于0 / If degrees of freedom is
     * less than or equal to 0
     */
    public StudentDistribution(double degreesOfFreedom) {
        this(degreesOfFreedom, 0.0, 1.0);
    }

    /**
     * 构造函数，创建位置-尺度t分布 Constructor for location-scale t-distribution
     *
     * @param dof 自由度，必须大于0 / Degrees of freedom, must be greater than 0
     * @param location 位置参数 / Location parameter
     * @param scale 尺度参数，必须大于0 / Scale parameter, must be greater than 0
     * @throws IllegalArgumentException 如果参数无效 / If parameters are invalid
     */
    public StudentDistribution(double dof, double location, double scale) {
        if (dof <= 0) {
            throw new IllegalArgumentException("自由度必须大于0 / Degrees of freedom must be greater than 0");
        }
        if (scale <= 0) {
            throw new IllegalArgumentException("尺度参数必须大于0 / Scale parameter must be greater than 0");
        }

        this.degreesOfFreedom = dof;
        this.location = location;
        this.scale = scale;
        this.halfDof = dof / 2.0;
        this.halfDofPlusHalf = (dof + 1.0) / 2.0;

        // 归一化常数经 logGamma 计算：df 较大时直接 gamma() 会溢出（gamma(172+) = Inf），
        // 导致 pdf 的 Inf/Inf = NaN——这是历史上 df>=30 回退正态近似的根源。
        this.normalizationConstant = Math.exp(
                RereMathUtil.logGamma(halfDofPlusHalf)
                - RereMathUtil.logGamma(halfDof)
                - 0.5 * Math.log(dof * Math.PI));
    }

    /**
     * 计算概率密度函数值 Calculate probability density function value
     *
     * @param x 输入值 / Input value
     * @return 概率密度函数值 / PDF value
     */
    @Override
    public double pdf(double x) {
        // 对于位置-尺度变换: 如果Z~t(ν), 则X = μ + σ*Z 的PDF为 (1/σ) * f_Z((x-μ)/σ)
        double standardized = (x - location) / scale;
        double power = -(halfDofPlusHalf);
        double base = 1.0 + (standardized * standardized) / degreesOfFreedom;
        return (normalizationConstant / scale) * Math.pow(base, power);
    }

    /**
     * 计算累积分布函数值（使用近似方法） Calculate cumulative distribution function value (using
     * approximation)
     *
     * @param x 输入值 / Input value
     * @return 累积分布函数值 / CDF value
     */
    @Override
    public double cdf(double x) {
        // 对于位置-尺度变换: 如果Z~t(ν), 则X = μ + σ*Z 的CDF为 F_Z((x-μ)/σ)
        double standardized = (x - location) / scale;
        return standardCdf(standardized);
    }

    /**
     * 计算百分点函数值（分位数函数） Calculate percent point function value (quantile
     * function)
     *
     * @param p 概率值，范围[0,1] / Probability value, range [0,1]
     * @return 百分点函数值 / PPF value
     */
    @Override
    public double ppf(double p) {
        if (p < 0.0 || p > 1.0) {
            throw new IllegalArgumentException("概率值必须在[0,1]范围内 / Probability must be in range [0,1]");
        }

        if (p == 0.0) {
            return Double.NEGATIVE_INFINITY;
        }
        if (p == 1.0) {
            return Double.POSITIVE_INFINITY;
        }

        // 对于位置-尺度变换: 如果Z~t(ν), 则X = μ + σ*Z 的PPF为 μ + σ*F_Z^(-1)(p)。
        // LOOP4：全自由度数值反演（df≥1000 曾用正态近似，t_{0.975,1000}=1.9623 vs 1.96 偏差 0.12%）。
        // 仅 df≥1e5 时正态近似（误差 ~1/(4·df) < 3e-7，机器精度量级）。
        double standardPpf;
        if (degreesOfFreedom >= 1e5) {
            standardPpf = RereMathUtil.inverseNormalCDF(p);
        } else {
            standardPpf = inverseTCDF(p);
        }

        return location + scale * standardPpf;
    }

    /**
     * 计算生存函数值（1 - CDF） Calculate survival function value (1 - CDF)
     *
     * @param x 输入值 / Input value
     * @return 生存函数值 / Survival function value
     */
    @Override
    public double sf(double x) {
        return 1.0f - cdf(x);
    }

    /**
     * 计算逆生存函数值 Calculate inverse survival function value
     *
     * @param p 概率值，范围[0,1] / Probability value, range [0,1]
     * @return 逆生存函数值 / Inverse survival function value
     */
    @Override
    public double isf(double p) {
        return ppf(1.0f - p);
    }

    /**
     * 获取自由度 Get degrees of freedom
     *
     * @return 自由度 / Degrees of freedom
     */
    public double getDegreesOfFreedom() {
        return degreesOfFreedom;
    }

    // 使用RereMathUtil中的gamma函数
    // Using gamma function from RereMathUtil
    // 使用RereMathUtil中的incompleteBeta函数
    // Using incompleteBeta function from RereMathUtil
    // 使用RereMathUtil中的betaCF函数
    // Using betaCF function from RereMathUtil
    // 使用RereMathUtil中的erf和inverseNormalCDF函数
    // Using erf and inverseNormalCDF functions from RereMathUtil
    /**
     * 逆t分布累积分布函数的数值求解（二分法，基于精确 standardCdf）。
     * Numerical inverse of the standard t CDF (bisection on {@link #standardCdf}).
     */
    private double inverseTCDF(double p) {
        double left = -10.0;
        double right = 10.0;
        final double tolerance = 1e-10;
        final int maxIter = 200;

        // 调整边界以确保包含解（重尾：小 p 时分位数可远超 10）
        while (standardCdf(left) > p && left > -1e6) {
            left *= 2.0;
        }
        while (standardCdf(right) < p && right < 1e6) {
            right *= 2.0;
        }

        for (int i = 0; i < maxIter; i++) {
            double mid = (left + right) / 2.0;
            double cdfMid = standardCdf(mid);

            if (Math.abs(cdfMid - p) < tolerance || right - left < tolerance) {
                return mid;
            }

            if (cdfMid < p) {
                left = mid;
            } else {
                right = mid;
            }
        }

        return (left + right) / 2.0;
    }

    /**
     * 标准t分布的累积分布函数（全自由度精确路径）。
     * <p>历史 bug：df≥30 时用正态 erf 近似，df=30 处 CDF/PPF 偏差可达 4%。
     * 根因是 {@code RereMathUtil.beta()} 用 gamma() 直接计算，df 大时溢出；
     * 本方法改用 logGamma + 连分式（Lentz）计算正则化不完全 Beta，数值稳定。</p>
     *
     * @param t 标准化后的输入 (x-location)/scale
     * @return CDF 值
     */
    private double standardCdf(double t) {
        double x = degreesOfFreedom / (degreesOfFreedom + t * t);
        double ib = regularizedIncompleteBetaStable(halfDof, 0.5, x);
        return t >= 0 ? 1.0 - 0.5 * ib : 0.5 * ib;
    }

    /**
     * 数值稳定的正则化不完全 Beta 函数 I_x(a,b) = B_x(a,b)/B(a,b)。
     * 前因子与 Beta 比值全部经 logGamma 计算，避免 gamma 上溢。
     * Uses the modified Lentz continued fraction (Numerical Recipes betacf).
     */
    private static double regularizedIncompleteBetaStable(double a, double b, double x) {
        if (x <= 0.0) {
            return 0.0;
        }
        if (x >= 1.0) {
            return 1.0;
        }
        // 对称化：x 靠近 1 时用 I_x(a,b) = 1 - I_{1-x}(b,a)，加速收敛
        boolean useSymmetry = x > (a + 1.0) / (a + b + 2.0);
        double aa = useSymmetry ? b : a;
        double bb = useSymmetry ? a : b;
        double xx = useSymmetry ? 1.0 - x : x;

        double lbeta = RereMathUtil.logGamma(aa) + RereMathUtil.logGamma(bb)
                - RereMathUtil.logGamma(aa + bb);
        // front = xx^aa * (1-xx)^bb / B(aa,bb)
        double front = Math.exp(aa * Math.log(xx) + bb * Math.log1p(-xx) - lbeta);

        double cf = betaContinuedFraction(aa, bb, xx);
        double ib = front * cf / aa;
        if (useSymmetry) {
            ib = 1.0 - ib;
        }
        if (ib < 0.0) {
            return 0.0;
        }
        return Math.min(1.0, ib);
    }

    /**
     * 不完全 Beta 连分式展开（modified Lentz 算法）。
     */
    private static double betaContinuedFraction(double a, double b, double x) {
        final double tiny = 1e-300;
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.abs(d) < tiny) {
            d = tiny;
        }
        d = 1.0 / d;
        double h = d;

        for (int m = 1; m <= 300; m++) {
            int m2 = 2 * m;
            // 偶数步
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < tiny) {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if (Math.abs(c) < tiny) {
                c = tiny;
            }
            d = 1.0 / d;
            h *= d * c;
            // 奇数步
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < tiny) {
                d = tiny;
            }
            c = 1.0 + aa / c;
            if (Math.abs(c) < tiny) {
                c = tiny;
            }
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.abs(del - 1.0) < 1e-14) {
                break;
            }
        }
        return h;
    }

    /**
     * 获取均值 Get mean
     *
     * @return 均值 / Mean
     */
    @Override
    public double mean() {
        if (degreesOfFreedom > 1) {
            return location; // 位置-尺度t分布的均值为location参数
        }
        return Double.NaN; // 当自由度 <= 1 时均值不存在
    }

    /**
     * 获取方差 Get variance
     *
     * @return 方差 / Variance
     */
    @Override
    public double var() {
        if (degreesOfFreedom > 2) {
            // 对于位置-尺度变换: 如果Z~t(ν), 则Var(X) = σ² * Var(Z)
            double standardVar = degreesOfFreedom / (degreesOfFreedom - 2.0);
            return scale * scale * standardVar;
        }
        return Double.NaN; // 当自由度 <= 2 时方差不存在
    }

    /**
     * 获取标准差 Get standard deviation
     *
     * @return 标准差 / Standard deviation
     */
    @Override
    public double std() {
        double variance = var();
        if (Double.isNaN(variance)) {
            return Double.NaN;
        }
        return Math.sqrt(variance);
    }

    /**
     * 获取中位数 Get median
     *
     * @return 中位数 / Median
     */
    @Override
    public double median() {
        return location; // 位置-尺度t分布的中位数为location参数
    }

    /**
     * 获取众数 Get mode
     *
     * @return 众数 / Mode
     */
    @Override
    public double mode() {
        return location; // 位置-尺度t分布的众数为location参数
    }

    /**
     * 获取第一四分位数（Q1） Get first quartile (Q1)
     *
     * @return 第一四分位数 / First quartile
     */
    @Override
    public double q1() {
        return ppf(0.25f);
    }

    /**
     * 获取第三四分位数（Q3） Get third quartile (Q3)
     *
     * @return 第三四分位数 / Third quartile
     */
    @Override
    public double q3() {
        return ppf(0.75f);
    }

    /**
     * 获取偏度 Get skewness
     *
     * @return 偏度 / Skewness
     */
    @Override
    public double skewness() {
        return 0.0; // 位置-尺度t分布仍是对称的，偏度为0
    }

    /**
     * 获取峰度 Get kurtosis
     *
     * @return 峰度 / Kurtosis
     */
    @Override
    public double kurtosis() {
        if (degreesOfFreedom > 4) {
            // 位置-尺度t分布的峰度与标准t分布相同（尺度变换不影响峰度）
            return 6.0 / (degreesOfFreedom - 4.0);
        }
        return Double.NaN; // 当自由度 <= 4 时峰度不存在
    }

    // 缓存的分布对象，避免重复创建
    // Cached distribution objects to avoid repeated creation
    private NormalDistribution normal;
    private Chi2Distribution chi2;

    /**
     * 生成一个随机样本 Generate a random sample
     *
     * @return 随机样本 / Random sample
     */
    @Override
    public double sample() {
        // 使用正态分布和卡方分布生成t分布随机数
        // Using normal and chi-squared distributions to generate t-distribution random numbers
        if (normal == null) {
            normal = new NormalDistribution(0.0, 1.0);
        }
        if (chi2 == null) {
            chi2 = new Chi2Distribution(degreesOfFreedom);
        }

        double z = normal.sample();
        double chi2Sample = chi2.sample();

        // 对于位置-尺度变换: 如果Z~t(ν), 则X = μ + σ*Z
        double standardT = z / Math.sqrt(chi2Sample / degreesOfFreedom);
        return location + scale * standardT;
    }

    /**
     * 生成n个随机样本 Generate n random samples
     *
     * @param n 样本数量 / Number of samples
     * @return 随机样本数组 / Array of random samples
     */
    @Override
    public double[] sample(int n) {
        if (n <= 0) {
            throw new IllegalArgumentException("样本数量必须大于0 / Sample size must be greater than 0");
        }

        // 使用IVector进行数组操作
        // Using IDoubleVector for array operations
        IDoubleVector samples = IDoubleVector.zeros(n);
        for (int i = 0; i < n; i++) {
            samples.set(i, sample());
        }
        return samples.getData();
    }

    @Override
    public String toString() {
        return String.format("StudentDistribution(degreesOfFreedom=%.3f, location=%.3f, scale=%.3f)",
                degreesOfFreedom, location, scale);
    }
}
