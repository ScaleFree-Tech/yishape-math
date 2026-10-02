package com.yishape.lab.math;

import com.yishape.lab.math.plot.PlotStats;
import com.yishape.lab.math.stats.distribution.NormalDistribution;
import com.yishape.lab.math.stats.distribution.StudentDistribution;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 逆正态 CDF / t 分位数数值精度回归（2026-10-02 plot 包审查）。
 *
 * <p>参照值为标准正态分位数与 Student-t 0.975 分位数的高精度常数（Abramowitz-Stegun /
 * NIST 口径，保留 12+ 有效数字）。commons-math4-legacy 4.0-beta1 不含单变量分布类，
 * 故不依赖外部对照库。</p>
 *
 * <p>背景：{@code RereMathUtil.inverseNormalCDF}（BSM 形式，中心区 r=q²）与
 * {@code PlotStats.normalPpf}（Acklam 原始形式，r=0.180625-q²）并存；本测试钉死两者
 * 必须同时达到 1e-7 精度。StudentDistribution 在 df≥30 时曾用正态近似 t 分位数
 * （df=30 真值 2.042 vs 1.96，偏差 4%），本测试钉死 t 表精度。</p>
 */
class InverseNormalCdfAccuracyTest {

    /** p → Φ⁻¹(p) 高精度参照 */
    private static final double[][] NORMAL_QUANTILES = {
        {1e-10,  -6.361340902404056},
        {1e-6,   -4.753424308822899},
        {0.001,  -3.090232306167813},
        {0.01,   -2.3263478740408408},
        {0.025,  -1.9599639845400545},
        {0.05,   -1.6448536269514722},
        {0.1,    -1.2815515655446004},
        {0.25,   -0.6744897501960817},
        {0.5,     0.0},
        {0.75,    0.6744897501960817},
        {0.9,     1.2815515655446004},
        {0.95,    1.6448536269514722},
        {0.975,   1.9599639845400545},
        {0.99,    2.3263478740408408},
        {0.995,   2.5758293035489004},
        {0.999,   3.090232306167813},
        {1-1e-6,  4.753424308822899},
        {1-1e-10, 6.361340902404056},
    };

    @Test
    @DisplayName("RereMathUtil.inverseNormalCDF 对照标准正态分位数，|err| < 1e-7")
    void rereMathUtilInverseNormalCdfMatchesReference() {
        for (double[] row : NORMAL_QUANTILES) {
            double p = row[0];
            double expected = row[1];
            double actual = RereMathUtil.inverseNormalCDF(p);
            assertEquals(expected, actual, 1e-7,
                "inverseNormalCDF mismatch at p=" + p + ": got " + actual + ", want " + expected);
        }
    }

    @Test
    @DisplayName("PlotStats.normalPpf 对照标准正态分位数，|err| < 1e-7")
    void plotStatsNormalPpfMatchesReference() {
        for (double[] row : NORMAL_QUANTILES) {
            double p = row[0];
            double expected = row[1];
            double actual = PlotStats.normalPpf(p);
            assertEquals(expected, actual, 1e-7,
                "normalPpf mismatch at p=" + p + ": got " + actual + ", want " + expected);
        }
    }

    @Test
    @DisplayName("NormalDistribution.ppf 往返 cdf(ppf(p)) ≈ p")
    void normalDistributionPpfRoundTrip() {
        NormalDistribution norm = new NormalDistribution(0.0, 1.0);
        for (double[] row : NORMAL_QUANTILES) {
            double p = row[0];
            double x = norm.ppf(p);
            double back = norm.cdf(x);
            assertEquals(p, back, 1e-6, "round-trip failed at p=" + p + ", x=" + x);
        }
    }

    @Test
    @DisplayName("StudentDistribution.ppf(0.975) 对照标准 t 表")
    void studentTCriticalMatchesStandardTable() {
        int[] dfs = {5, 10, 20, 30, 60, 100, 1000};
        double[] expected = {2.5706, 2.2281, 2.0860, 2.0423, 2.0003, 1.9840, 1.9623};
        for (int i = 0; i < dfs.length; i++) {
            StudentDistribution t = new StudentDistribution(dfs[i], 0.0, 1.0);
            double actual = t.ppf(0.975);
            double tol = dfs[i] >= 1000 ? 5e-3 : 2e-3;
            assertEquals(expected[i], actual, tol,
                "t(0.975, df=" + dfs[i] + ") got " + actual + ", want " + expected[i]);
        }
    }

    @Test
    @DisplayName("PlotStats.studentTCrit975 对照标准 t 表")
    void plotStatsStudentTCrit975MatchesStandardTable() {
        int[] dfs = {5, 10, 20, 30, 60, 100};
        double[] expected = {2.5706, 2.2281, 2.0860, 2.0423, 2.0003, 1.9840};
        for (int i = 0; i < dfs.length; i++) {
            double actual = PlotStats.studentTCrit975(dfs[i]);
            assertEquals(expected[i], actual, 2e-3,
                "studentTCrit975(df=" + dfs[i] + ") got " + actual + ", want " + expected[i]);
        }
    }

    @Test
    @DisplayName("inverseNormalCDF 单调且边界正确")
    void monotonicAndBoundary() {
        assertEquals(Double.NEGATIVE_INFINITY, RereMathUtil.inverseNormalCDF(0.0));
        assertEquals(Double.POSITIVE_INFINITY, RereMathUtil.inverseNormalCDF(1.0));
        double prev = Double.NEGATIVE_INFINITY;
        for (int i = 1; i < 1000; i++) {
            double p = i / 1000.0;
            double x = RereMathUtil.inverseNormalCDF(p);
            assertTrue(x > prev, "not monotonic at p=" + p);
            prev = x;
        }
    }
}
