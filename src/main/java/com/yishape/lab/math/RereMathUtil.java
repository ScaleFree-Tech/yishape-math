package com.yishape.lab.math;

import com.yishape.lab.math.random.RngFactory;
import com.yishape.lab.math.random.RngProvider;
import com.yishape.lab.util.YishapeLogger;

/**
 * 数学工具类，提供各种数学相关的实用方法 包括类型转换、随机数生成等功能
 *
 * @author lteb2
 */
public class RereMathUtil {

    private static final YishapeLogger log = YishapeLogger.getLogger(RereMathUtil.class);


    /**
     * 将float数组转换为double数组
     *
     * @param array 要转换的float数组
     * @return 转换后的double数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static double[] floatToDouble(float[] array) {
        double[] darr = new double[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = array[i];
        }
        return darr;
    }

    /**
     * 将double数组转换为float数组
     *
     * @param array 要转换的double数组
     * @return 转换后的float数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static float[] doubleToFloat(double[] array) {
        float[] darr = new float[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = (float) array[i];
        }
        return darr;
    }

    /**
     * 将int数组转换为float数组
     *
     * @param array 要转换的int数组
     * @return 转换后的float数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static float[] intToFloat(int[] array) {
        float[] darr = new float[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = (float) array[i];
        }
        return darr;
    }

    /**
     * 将float数组转换为int数组（截断小数部分）
     *
     * @param array 要转换的float数组
     * @return 转换后的int数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static int[] floatToInt(float[] array) {
        int[] darr = new int[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = (int) array[i];
        }
        return darr;
    }
    
    
        /**
     * 将int数组转换为double数组
     *
     * @param array 要转换的int数组
     * @return 转换后的double数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static double[] intToDouble(int[] array) {
        double[] darr = new double[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = (double) array[i];
        }
        return darr;
    }

    /**
     * 将double数组转换为int数组（截断小数部分）
     *
     * @param array 要转换的double数组
     * @return 转换后的int数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static int[] doubleToInt(double[] array) {
        int[] darr = new int[array.length];
        for (int i = 0; i < array.length; i++) {
            darr[i] = (int) array[i];
        }
        return darr;
    }

    /**
     * 将Float包装类数组转换为float基本类型数组
     *
     * @param v 要转换的Float数组
     * @return 转换后的float数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static float[] toPrimitive(Float[] v) {
        if (v == null) {
            throw new NullPointerException("Input array cannot be null");
        }
        float[] vv = new float[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = (v[i] == null) ? 0.0f : v[i];
        }
        return vv;
    }
    
    /**
     * 将Float包装类二维数组转换为float基本类型二维数组
     *
     * @param v 要转换的Float二维数组
     * @return 转换后的float二维数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static float[][] toPrimitive(Float[][] v) {
        if (v == null) {
            throw new NullPointerException("Input array cannot be null");
        }
        
        float[][] result = new float[v.length][];
        for (int i = 0; i < v.length; i++) {
            if (v[i] == null) {
                result[i] = new float[0]; // Empty row for null rows
                continue;
            }
            result[i] = new float[v[i].length];
            for (int j = 0; j < v[i].length; j++) {
                result[i][j] = (v[i][j] == null) ? 0.0f : v[i][j];
            }
        }
        return result;
    }
    
    public static Float[] toClassArray(float[] v) {
        Float[] vv = new Float[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = v[i];
        }
        return vv;
    }

    /**
     * 将Double包装类数组转换为double基本类型数组
     *
     * @param v 要转换的Double数组
     * @return 转换后的double数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static double[] toPrimitive(Double[] v) {
        if (v == null) {
            throw new NullPointerException("Input array cannot be null");
        }
        double[] vv = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = (v[i] == null) ? 0.0 : v[i];
        }
        return vv;
    }
    
    /**
     * 将Double包装类二维数组转换为double基本类型二维数组
     *
     * @param v 要转换的Double二维数组
     * @return 转换后的double二维数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static double[][] toPrimitive(Double[][] v) {
        if (v == null) {
            throw new NullPointerException("Input array cannot be null");
        }
        
        double[][] result = new double[v.length][];
        for (int i = 0; i < v.length; i++) {
            if (v[i] == null) {
                result[i] = new double[0]; // Empty row for null rows
                continue;
            }
            result[i] = new double[v[i].length];
            for (int j = 0; j < v[i].length; j++) {
                result[i][j] = (v[i][j] == null) ? 0.0 : v[i][j];
            }
        }
        return result;
    }
    
    public static Double[] toClassArray(double[] v) {
        Double[] vv = new Double[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = v[i];
        }
        return vv;
    }

    /**
     * 将Integer包装类数组转换为int基本类型数组
     *
     * @param v 要转换的Integer数组
     * @return 转换后的int数组
     * @throws NullPointerException 如果输入数组为null
     */
    public static int[] toPrimitive(Integer[] v) {
        if (v == null) {
            throw new NullPointerException("Input array cannot be null");
        }
        int[] vv = new int[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = (v[i] == null) ? 0 : v[i];
        }
        return vv;
    }
    
    public static Integer[] toClassArray(int[] v) {
        Integer[] vv = new Integer[v.length];
        for (int i = 0; i < v.length; i++) {
            vv[i] = v[i];
        }
        return vv;
    }

    /**
     * 生成从start（包括）到end（不包括）之间的伪随机整数序列 使用指定的种子值，确保每次调用时使用相同的种子会产生相同的随机序列
     *
     * @param seed 随机种子，用于初始化随机数生成器
     * @param start 起始数（包括）
     * @param end 结束数（不包括）
     * @param num 要生成的随机整数数量
     * @return 包含num个随机整数的数组，每个整数都在[start, end)范围内
     * @throws IllegalArgumentException 如果start &gt;= end 或 num &lt; 0
     */
    public static int[] generateRandomInts(long seed, int start, int end, int num) {
        if (start >= end) {
            throw new IllegalArgumentException("start (" + start + ") must be less than end (" + end + ")");
        }
        if (num < 0) {
            throw new IllegalArgumentException("num (" + num + ") must be non-negative");
        }

        RngProvider rng = RngFactory.createSeeded(seed);
        int[] result = new int[num];
        int range = end - start;

        for (int i = 0; i < num; i++) {
            result[i] = start + rng.nextInt(range);
        }

        return result;
    }

    /** @deprecated 使用 {@link #generateRandomInts(long, int, int, int)} */
    @Deprecated
    public static int[] generateRandomInts(int seed, int start, int end, int num) {
        return generateRandomInts((long) seed, start, end, num);
    }

    /**
     * 生成从start（包括）到end（不包括）之间的随机整数序列 使用系统当前时间作为随机种子，每次调用产生不同的随机序列
     *
     * @param start 起始数（包括）
     * @param end 结束数（不包括）
     * @param num 要生成的随机整数数量
     * @return 包含num个随机整数的数组，每个整数都在[start, end)范围内
     * @throws IllegalArgumentException 如果start &gt;= end 或 num &lt; 0
     */
    public static int[] generateRandomInts(int start, int end, int num) {
        if (start >= end) {
            throw new IllegalArgumentException("start (" + start + ") must be less than end (" + end + ")");
        }
        if (num < 0) {
            throw new IllegalArgumentException("num (" + num + ") must be non-negative");
        }

        RngProvider rng = RngFactory.createDefault();
        int[] result = new int[num];
        int range = end - start;

        for (int i = 0; i < num; i++) {
            result[i] = start + rng.nextInt(range);
        }

        return result;
    }

    // ========== 概率分布相关数学函数 / Probability Distribution Mathematical Functions ==========
    
    /**
     * 伽马函数的近似实现
     * Approximation implementation of gamma function
     * 
     * @param x 输入值 / Input value
     * @return 伽马函数值 / Gamma function value
     */
    public static double gamma(double x) {
        // Stirling's approximation for gamma function
        if (x < 0.5f) {
            return Math.PI / (Math.sin(Math.PI * x) * gamma(1.0f - x));
        }
        
        x = x - 1.0f;
        double result = 0.99999999999980993;
        double[] coefficients = {
            676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012,
            9.9843695780195716e-6, 1.5056327351493116e-7
        };
        
        for (int i = 0; i < coefficients.length; i++) {
            result += coefficients[i] / (x + i + 1);
        }
        
        double t = x + coefficients.length - 0.5;
        return Math.sqrt(2 * Math.PI) * Math.pow(t, x + 0.5) * Math.exp(-t) * result;
    }

    /**
     * ln Γ(x)，x &gt; 0。与 {@link #gamma(double)} 使用同一 Lanczos 系数，避免 Γ 上溢时仍可稳定计算。
     */
    public static double logGamma(double x) {
        if (x <= 0) {
            throw new IllegalArgumentException("logGamma requires x > 0");
        }
        if (x < 0.5) {
            return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1.0 - x);
        }
        double z = x - 1.0;
        double ser = 0.99999999999980993;
        double[] coefficients = {
            676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012,
            9.9843695780195716e-6, 1.5056327351493116e-7
        };
        for (int i = 0; i < coefficients.length; i++) {
            ser += coefficients[i] / (z + i + 1);
        }
        double t = z + coefficients.length - 0.5;
        return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(ser);
    }
    
    /**
     * 不完全贝塔函数 B_x(a,b)=∫₀ˣ t^{a-1}(1-t)^{b-1}dt，a,b&gt;0。
     * 经正则化形式与 log-space Beta 值组合计算：旧实现用自适应 Simpson 数值积分，
     * 在 a 或 b &lt; 1 的端点奇异被积函数上误差估计收敛慢于容差收缩，
     * 递归深度打满后指数爆炸（F(1,1).cdf(4.0) 实测挂死 &gt;60s）。连分式无数值积分环节，
     * 不存在该失效模式。logBeta 超出 double 范围时按方向饱和：a、b 大时 logBeta 为大负数，
     * B_x 下溢为 0.0（如 B(1000,1000)≈10⁻⁶⁰⁷，低于最小正 double 5e-324）；
     * a、b 极小时上溢为 +∞。旧实现经原始 gamma 得 Inf/Inf=NaN。
     *
     * @param a 参数a / Parameter a
     * @param b 参数b / Parameter b
     * @param x 输入值 / Input value
     * @return 不完全贝塔函数值 / Incomplete beta function value
     */
    public static double incompleteBeta(double a, double b, double x) {
        if (x < 0.0f || x > 1.0f) {
            throw new IllegalArgumentException("x必须在[0,1]范围内 / x must be in range [0,1]");
        }

        if (x == 0.0f) return 0.0;
        if (x == 1.0f) return 1.0;
        if (a <= 0.0 || b <= 0.0) {
            throw new IllegalArgumentException("不完全贝塔的形状参数必须为正 / Beta shape parameters must be positive");
        }

        double logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);
        return regularizedIncompleteBeta(a, b, x) * Math.exp(logBeta);
    }
    
    /**
     * 误差函数的近似实现
     * Approximation implementation of error function
     * 
     * @param x 输入值 / Input value
     * @return 误差函数值 / Error function value
     */
    public static double erf(double x) {
        // Abramowitz and Stegun approximation
        double a1 =  0.254829592;
        double a2 = -0.284496736;
        double a3 =  1.421413741;
        double a4 = -1.453152027;
        double a5 =  1.061405429;
        double p  =  0.3275911;
        
        int sign = x < 0 ? -1 : 1;
        x = Math.abs(x);
        
        double t = 1.0 / (1.0 + p * x);
        double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
        
        return sign * y;
    }
    
    /**
     * 下不完全伽马 γ(a,x)=∫₀ˣ t^{a-1}e^{-t}dt，a&gt;0, x≥0。
     * 使用级数（x 较小）与连分数 Q（x 较大）稳定计算，避免梯形积分在整数形状参数下的 ~1e-3 级误差。
     */
    public static double incompleteGamma(double a, double x) {
        if (x < 0.0) {
            throw new IllegalArgumentException("x必须大于等于0 / x must be greater than or equal to 0");
        }
        if (x == 0.0) {
            return 0.0;
        }
        if (a == 0.0) {
            return 1.0;
        }
        if (a < 0) {
            throw new IllegalArgumentException("不完全伽马的形状参数 a 必须大于 0");
        }
        double p = incompleteGammaP(a, x);
        return p * Math.exp(logGamma(a));
    }

    /**
     * 正则化下不完全伽马 P(a,x)=γ(a,x)/Γ(a)。
     */
    public static double regularizedIncompleteGamma(double a, double x) {
        if (x < 0.0) {
            throw new IllegalArgumentException("x必须大于等于0 / x must be greater than or equal to 0");
        }
        if (x == 0.0) {
            return 0.0;
        }
        if (a <= 0.0) {
            throw new IllegalArgumentException("a 必须为正 / a must be positive");
        }
        return incompleteGammaP(a, x);
    }

    /**
     * 正则化上不完全伽马 Q(a,x)=1−P(a,x)=Γ(a,x)/Γ(a)。Poisson 的 CDF 满足 F(k)=Q(k+1,λ)。
     */
    public static double regularizedIncompleteGammaQ(double a, double x) {
        if (x < 0.0) {
            throw new IllegalArgumentException("x必须大于等于0 / x must be greater than or equal to 0");
        }
        if (x == 0.0) {
            return 1.0;
        }
        if (a <= 0.0) {
            throw new IllegalArgumentException("a 必须为正 / a must be positive");
        }
        if (x < a + 1.0) {
            return 1.0 - incompleteGammaP(a, x);
        }
        return incompleteGammaQContinuedFraction(a, x);
    }

    private static double incompleteGammaP(double a, double x) {
        if (x <= 0.0) {
            return 0.0;
        }
        if (x < a + 1.0) {
            return incompleteGammaSeriesP(a, x);
        }
        return 1.0 - incompleteGammaQContinuedFraction(a, x);
    }

    /** 级数展开求 P(a,x)，适用于 x &lt; a+1（Press et al., Numerical Recipes） */
    private static double incompleteGammaSeriesP(double a, double x) {
        double gln = logGamma(a);
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 10000; n++) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (Math.abs(del) < Math.abs(sum) * 1e-14) {
                break;
            }
        }
        return sum * Math.exp(-x + a * Math.log(x) - gln);
    }

    /** 连分数求 Q(a,x)，适用于 x ≥ a+1 */
    private static double incompleteGammaQContinuedFraction(double a, double x) {
        double gln = logGamma(a);
        return Math.exp(-x + a * Math.log(x) - gln) * gammaCF(a, x);
    }
    
    /**
     * 伽马函数的连分数展开（用于上不完全伽马 Q）
     */
    private static double gammaCF(double a, double x) {
        int maxIter = 200;
        double eps = 1e-12;
        
        double b = x + 1.0 - a;
        double c = 1e30;
        double d = 1.0 / b;
        double h = d;
        
        for (int i = 1; i <= maxIter; i++) {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (Math.abs(d) < eps) d = eps;
            c = b + an / c;
            if (Math.abs(c) < eps) c = eps;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            
            if (Math.abs(del - 1.0) < eps) break;
        }
        
        return h;
    }
    
    /**
     * 逆正态累积分布函数的近似实现
     * Approximation implementation of inverse normal CDF
     * 
     * @param p 概率值，范围[0,1] / Probability value, range [0,1]
     * @return 逆正态CDF值 / Inverse normal CDF value
     */
    public static double inverseNormalCDF(double p) {
        if (p < 0.0f || p > 1.0f) {
            throw new IllegalArgumentException("概率值必须在[0,1]范围内 / Probability must be in range [0,1]");
        }
        
        if (p == 0.0f) return Double.NEGATIVE_INFINITY;
        if (p == 1.0f) return Double.POSITIVE_INFINITY;
        
        // Beasley-Springer-Moro algorithm
        double[] a = {0, -3.969683028665376e+01, 2.209460984245205e+02,
                     -2.759285104469687e+02, 1.383577518672690e+02,
                     -3.066479806614716e+01, 2.506628277459239e+00};
        
        double[] b = {0, -5.447609879822406e+01, 1.615858368580409e+02,
                     -1.556989798598866e+02, 6.680131188771972e+01,
                     -1.328068155288572e+01};
        
        double[] c = {0, -7.784894002430293e-03, -3.223964580411365e-01,
                     -2.400758277161838e+00, -2.549732539343734e+00,
                     4.374664141464968e+00, 2.938163982698783e+00};
        
        double[] d = {0, 7.784695709041462e-03, 3.224671290700398e-01,
                     2.445134137142996e+00, 3.754408661907416e+00};
        
        double x = 0.0;
        
        if (p < 0.02425) {
            // Lower tail
            double q = Math.sqrt(-2.0 * Math.log(p));
            x = (((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]) /
                ((((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1.0);
        } else if (p < 0.97575) {
            // Central region
            double q = p - 0.5;
            double r = q * q;
            x = (((((a[1] * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * r + a[6]) * q /
                (((((b[1] * r + b[2]) * r + b[3]) * r + b[4]) * r + b[5]) * r + 1.0);
        } else {
            // Upper tail
            double q = Math.sqrt(-2.0 * Math.log(1.0 - p));
            x = -(((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]) /
                ((((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1.0);
        }
        
        return x;
    }
    
    /**
     * 生成随机浮点数数组
     * Generate random double array
     * 
     * @param n 数组长度 / Array length
     * @return 随机浮点数数组 / Random float array
     */
    public static float[] generateRandomFloats(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("数组长度必须大于等于0 / Array length must be greater than or equal to 0");
        }

        RngProvider rng = RngFactory.createDefault();
        float[] result = new float[n];
        for (int i = 0; i < n; i++) {
            result[i] = rng.nextFloat();
        }
        return result;
    }

    /**
     * 生成随机浮点数数组（带种子）
     * Generate random float array with seed
     *
     * @param seed 随机种子 / Random seed
     * @param n 数组长度 / Array length
     * @return 随机浮点数数组 / Random float array
     */
    public static float[] generateRandomFloats(long seed, int n) {
        if (n < 0) {
            throw new IllegalArgumentException("数组长度必须大于等于0 / Array length must be greater than or equal to 0");
        }

        RngProvider rng = RngFactory.createSeeded(seed);
        float[] result = new float[n];
        for (int i = 0; i < n; i++) {
            result[i] = rng.nextFloat();
        }
        return result;
    }

    /** @deprecated 使用 {@link #generateRandomFloats(long, int)} */
    @Deprecated
    public static float[] generateRandomFloats(int seed, int n) {
        return generateRandomFloats((long) seed, n);
    }

    // ========== 组合数学和统计函数 / Combinatorics and Statistical Functions ==========
    
    /**
     * 计算组合数C(n,k)
     * Calculate combination C(n,k)
     * 
     * @param n 总数 / Total number
     * @param k 选择数 / Number of choices
     * @return 组合数 / Combination number
     */
    public static long combination(int n, int k) {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        
        // 使用对称性减少计算量
        if (k > n - k) k = n - k;
        
        long result = 1;
        for (int i = 0; i < k; i++) {
            result = result * (n - i) / (i + 1);
        }
        return result;
    }
    
    /**
     * 计算组合数的对数（避免溢出）
     * Calculate logarithm of combination (avoid overflow)
     * 
     * @param n 总数 / Total number
     * @param k 选择数 / Number of choices
     * @return 组合数的对数 / Logarithm of combination
     */
    public static double logCombination(int n, int k) {
        if (k < 0 || k > n) return Double.NEGATIVE_INFINITY;
        if (k == 0 || k == n) return 0.0;
        
        return logFactorial(n) - logFactorial(k) - logFactorial(n - k);
    }
    
    /**
     * 计算阶乘的对数
     * Calculate logarithm of factorial
     * 
     * @param n 输入值 / Input value
     * @return 阶乘的对数 / Logarithm of factorial
     */
    public static double logFactorial(int n) {
        if (n < 0) return Double.NaN;
        if (n <= 1) return 0.0;
        
        // 使用Stirling近似
        if (n > 20) {
            return 0.5 * Math.log(2 * Math.PI * n) + n * Math.log(n) - n;
        }
        
        // 对于小的n，直接计算
        double result = 0.0;
        for (int i = 2; i <= n; i++) {
            result += Math.log(i);
        }
        return result;
    }
    
    /**
     * 计算阶乘
     * Calculate factorial
     * 
     * @param n 输入值 / Input value
     * @return 阶乘值 / Factorial value
     */
    public static long factorial(int n) {
        if (n < 0) return 0;
        if (n <= 1) return 1;
        
        long result = 1;
        for (int i = 2; i <= n; i++) {
            result *= i;
        }
        return result;
    }
    
    /**
     * 计算Stirling数S(n,k)
     * Calculate Stirling number S(n,k)
     * 
     * @param n 第一个参数 / First parameter
     * @param k 第二个参数 / Second parameter
     * @return Stirling数 / Stirling number
     */
    public static double stirlingNumber2(int n, int k) {
        if (k < 0 || k > n) return 0.0;
        if (k == 0) return n == 0 ? 1.0 : 0.0;
        if (k == 1 || k == n) return 1.0;
        
        // 使用递推公式 S(n,k) = k*S(n-1,k) + S(n-1,k-1)
        double[][] dp = new double[n + 1][k + 1];
        dp[0][0] = 1.0;
        
        for (int i = 1; i <= n; i++) {
            for (int j = 1; j <= Math.min(i, k); j++) {
                dp[i][j] = j * dp[i - 1][j] + dp[i - 1][j - 1];
            }
        }
        
        return dp[n][k];
    }
    
    /**
     * 正则化不完全Beta函数
     * Regularized incomplete beta function
     * 
     * @param a 参数a / Parameter a
     * @param b 参数b / Parameter b
     * @param x 输入值 / Input value
     * @return 正则化不完全Beta函数值 / Regularized incomplete beta function value
     */
    public static double regularizedIncompleteBeta(int a, int b, double x) {
        return regularizedIncompleteBeta((double) a, (double) b, x);
    }

    /**
     * 正则化不完全Beta函数 I_x(a,b)=B_x(a,b)/B(a,b)。
     * <p>历史根因（2026-10-08 调查）：旧实现为 {@code incompleteBeta/beta}，
     * 两半各自失效——(1) {@code beta()} 用原始 gamma，a+b≳340 时 gamma 溢出 →
     * Inf/Inf=NaN，F(11,9988).cdf/ppf 全 NaN、ppf 二分被 NaN 比较静默压成 0.0、
     * Binomial(1000).cdf=NaN；(2) incompleteBeta 的自适应 Simpson 在奇异被积函数上
     * 挂死。现改用 logGamma 前因子 + modified Lentz 连分式（与 StudentDistribution
     * 历史稳定实现同款，此处为唯一权威版本），无 gamma 溢出、无积分挂死。</p>
     *
     * @param a 参数a / Parameter a
     * @param b 参数b / Parameter b
     * @param x 输入值 / Input value
     * @return 正则化不完全Beta函数值 / Regularized incomplete beta function value
     */
    public static double regularizedIncompleteBeta(double a, double b, double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x < 0.0 || x > 1.0) {
            throw new IllegalArgumentException("x必须在[0,1]范围内 / x must be in range [0,1]");
        }
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;
        // WHY 极限约定（a→0⁺ 时 Beta(a,b) 质量坍缩到 0，任意 x∈(0,1) 的 CDF→1；
        // b→0⁺ 同理→0）：scipy beta.cdf(0.5,1e-6,5)=0.99999999 已核验。
        // NegativeBinomialDistribution.cdf(k<r) 的 1−I_p(k−r+1,r) 依赖此行为，
        // 改为抛异常或 NaN 会把现有 cdf=0.0 破坏掉。
        if (a <= 0.0) return x > 0.0 ? 1.0 : 0.0;
        if (b <= 0.0) return 0.0;

        // 对称化：x 靠近 1 时用 I_x(a,b) = 1 - I_{1-x}(b,a)，两侧都远离端点奇性、连分式收敛快
        boolean useSymmetry = x > (a + 1.0) / (a + b + 2.0);
        double aa = useSymmetry ? b : a;
        double bb = useSymmetry ? a : b;
        double xx = useSymmetry ? 1.0 - x : x;

        // 前因子 x^a (1-x)^b / B(a,b) 全程 log 空间，避免 gamma(a+b) 上溢
        double lbeta = logGamma(aa) + logGamma(bb) - logGamma(aa + bb);
        double front = Math.exp(aa * Math.log(xx) + bb * Math.log1p(-xx) - lbeta);

        double cf = betaContinuedFraction(aa, bb, xx);
        double ib = front * cf / aa;
        if (useSymmetry) {
            ib = 1.0 - ib;
        }
        if (Double.isNaN(ib)) {
            return Double.NaN;
        }
        if (ib < 0.0) {
            return 0.0;
        }
        return Math.min(1.0, ib);
    }

    /**
     * 不完全 Beta 连分式展开（modified Lentz 算法，Numerical Recipes betacf 形式）。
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
     * 正则化不完全Gamma函数 P(a,x)=γ(a,x)/Γ(a)（整数形状参数版本）。
     */
    public static double regularizedIncompleteGamma(int a, double x) {
        return regularizedIncompleteGamma((double) a, x);
    }
    
    /**
     * Beta函数
     * Beta function
     * 
     * @param a 参数a / Parameter a
     * @param b 参数b / Parameter b
     * @return Beta函数值 / Beta function value
     */
    public static double beta(double a, double b) {
        return gamma(a) * gamma(b) / gamma(a + b);
    }
    
    /**
     * 生成正态分布随机数
     * Generate normal distribution random number
     * 
     * @param mean 均值 / Mean
     * @param stdDev 标准差 / Standard deviation
     * @return 正态分布随机数 / Normal distribution random number
     */
    public static double normalSample(double mean, double stdDev) {
        RngProvider rng = RngFactory.createDefault();
        return mean + stdDev * rng.nextGaussian();
    }
    
    
    /**
     * Sigmoid函数
     * @param x
     * @return 
     */
    public static double sigmoid(double x) {
        if (x > 500) {
            return 1.0;
        }
        if (x < -500) {
            return 0.0;
        }
        return 1.0 / (1.0 + Math.exp(-x));
    }
    
    /**
     * 安全地将Number对象转换为double值
     * Safely convert a Number object to a double value
     * 
     * @param number 要转换的Number对象 / Number object to convert
     * @return 转换后的double值 / Converted double value
     * @throws IllegalArgumentException 如果输入为null / If input is null
     */
    public static double safeDoubleValue(Number number) {
        if (number == null) {
            throw new IllegalArgumentException("Number cannot be null");
        }
        return number.doubleValue();
    }
    
    /**
     * 安全地将Number对象转换为double值，带有默认值
     * Safely convert a Number object to a double value with default value
     * 
     * @param number 要转换的Number对象 / Number object to convert
     * @param defaultValue 默认值 / Default value
     * @return 转换后的double值或默认值 / Converted double value or default value
     */
    public static double safeDoubleValue(Number number, double defaultValue) {
        if (number == null) {
            return defaultValue;
        }
        return number.doubleValue();
    }
    
    /**
     * 近似相等（对齐 NumPy {@code numpy.isclose} 默认 rtol/atol）/ Element-wise closeness
     */
    public static boolean isClose(double a, double b, double rtol, double atol) {
        return Math.abs(a - b) <= atol + rtol * Math.abs(b);
    }

    /**
     * 默认 rtol=1e-5, atol=1e-8，与 NumPy {@code isclose} 默认一致。
     */
    public static boolean isClose(double a, double b) {
        return isClose(a, b, 1e-5, 1e-8);
    }

    /**
     * 两数组逐元素近似相等（对齐 {@code numpy.allclose}）。
     */
    public static boolean allClose(double[] a, double[] b, double rtol, double atol) {
        if (a == null || b == null || a.length != b.length) {
            return false;
        }
        for (int i = 0; i < a.length; i++) {
            if (!isClose(a[i], b[i], rtol, atol)) {
                return false;
            }
        }
        return true;
    }

    public static boolean allClose(double[] a, double[] b) {
        return allClose(a, b, 1e-5, 1e-8);
    }

    public static void main(String args[]) {
        var r1 = RereMathUtil.generateRandomInts(0, 0, 10, 5);
        for (var i : r1) {
            log.debug("{}", i);
        }

    }

}
