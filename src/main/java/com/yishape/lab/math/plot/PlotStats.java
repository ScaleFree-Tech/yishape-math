package com.yishape.lab.math.plot;

import com.yishape.lab.math.RereMathUtil;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.stats.distribution.StudentDistribution;

/**
 * 绘图统计辅助类 / Plot Statistical Helpers
 * <p>
 * 提供绘图层的统计辅助方法（OLS、正态分位数等）。
 * Small statistical helpers for plot layers (OLS, normal quantiles).
 * </p>
 *
 * @author RereMouse
 * @version 1.0
 * @since 1.0
 */
public final class PlotStats {

    private PlotStats() {
    }

    /**
     * OLS mean-response confidence band at observed x (95%, two-sided t on residual df).
     */
    public static final class OlsMeanBand {
        public final IVector<Double> x;
        public final IVector<Double> yHat;
        public final IVector<Double> yLow;
        public final IVector<Double> yHigh;

        public OlsMeanBand(IVector<Double> x, IVector<Double> yHat,
                          IVector<Double> yLow, IVector<Double> yHigh) {
            this.x = x;
            this.yHat = yHat;
            this.yLow = yLow;
            this.yHigh = yHigh;
        }
    }

    /**
     * Two-sided t critical for 95% CI: t_{0.975, df}.
     * <p>历史 bug（2026-10-02）：手写 t 表在 df≥60 后向 1.96 收敛过快
     * （df=60 表值 1.998 vs 真值 2.0003；df=100 表值 1.976 vs 1.984），
     * 置信带系统性偏窄。现委托 {@link StudentDistribution} 精确计算。</p>
     */
    public static double studentTCrit975(int df) {
        if (df < 1) {
            return Double.NaN;
        }
        return new StudentDistribution(df, 0.0, 1.0).ppf(0.975);
    }

    /**
     * Simple least-squares regression y ≈ slope * x + intercept.
     *
     * @return { slope, intercept }
     */
    public static double[] ols(IVector<Double> x, IVector<Double> y) {
        int n = x.length();
        if (n != y.length() || n < 2) {
            return new double[] { 0.0, y.length() > 0 ? y.get(0) : 0.0 };
        }
        double mx = 0.0;
        double my = 0.0;
        for (int i = 0; i < n; i++) {
            mx += x.get(i);
            my += y.get(i);
        }
        mx /= n;
        my /= n;
        double sxy = 0.0;
        double sxx = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = x.get(i) - mx;
            sxy += dx * (y.get(i) - my);
            sxx += dx * dx;
        }
        if (sxx == 0.0) {
            return new double[] { 0.0, my };
        }
        double slope = sxy / sxx;
        double intercept = my - slope * mx;
        return new double[] { slope, intercept };
    }

    /**
     * 95% confidence band for E[y|x] at each {@code x} point (requires n ≥ 3).
     * For n &lt; 3 returns empty band (zero-width intervals at fitted line).
     */
    public static OlsMeanBand olsMeanResponseBand95(IVector<Double> x, IVector<Double> y) {
        int n = x.length();
        if (x == null || y == null || n != y.length() || n < 3) {
            IVector<Double> empty = Linalg.vector(new double[0]);
            return new OlsMeanBand(empty, empty, empty, empty);
        }
        double[] coef = ols(x, y);
        double slope = coef[0];
        double icept = coef[1];
        double mx = 0.0;
        for (int i = 0; i < n; i++) {
            mx += x.get(i);
        }
        mx /= n;
        double sxx = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = x.get(i) - mx;
            sxx += dx * dx;
        }
        double[] yHat = new double[n];
        double sse = 0.0;
        for (int i = 0; i < n; i++) {
            yHat[i] = slope * x.get(i) + icept;
            double r = y.get(i) - yHat[i];
            sse += r * r;
        }
        double[] lo = new double[n];
        double[] hi = new double[n];
        if (n < 3 || sxx <= 0) {
            for (int i = 0; i < n; i++) {
                lo[i] = yHat[i];
                hi[i] = yHat[i];
            }
            return new OlsMeanBand(x, Linalg.vector(yHat), Linalg.vector(lo), Linalg.vector(hi));
        }
        int df = n - 2;
        double mse = sse / df;
        double tc = studentTCrit975(df);
        for (int i = 0; i < n; i++) {
            double xi = x.get(i);
            double se = Math.sqrt(mse * (1.0 / n + (xi - mx) * (xi - mx) / sxx));
            lo[i] = yHat[i] - tc * se;
            hi[i] = yHat[i] + tc * se;
        }
        return new OlsMeanBand(x, Linalg.vector(yHat), Linalg.vector(lo), Linalg.vector(hi));
    }

    /**
     * Inverse of standard normal CDF (quantile function), 0 &lt; p &lt; 1.
     * <p>历史 bug（2026-10-02）：本地 Acklam 实现尾部使用 {@code sqrt(-ln r)}，
     * 漏掉因子 2（应为 {@code sqrt(-2 ln r)}），p=1e-10 时返回 +4.26 而非 −6.36。
     * 现委托 {@link RereMathUtil#inverseNormalCDF}（BSM，已对标准分位数表验证 &lt;1e-7），
     * 保持单一实现源。</p>
     */
    public static double normalPpf(double p) {
        if (p <= 0.0 || p >= 1.0) {
            throw new IllegalArgumentException("p must be in (0,1), got " + p);
        }
        return RereMathUtil.inverseNormalCDF(p);
    }
}
