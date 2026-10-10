package com.yishape.lab.math.stats.distribution;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * BetaDistribution.ppf 精度回归（scipy 1.15.2 为基准）。
 *
 * <p>历史根因：旧 {@code inverseBetaCDF} 为线性空间二分 + |cdf−p|&lt;1e-6
 * <b>绝对</b>早退——小分位数停在 cdf≈1e-6 的 x 处而非真值
 * （Beta(1,1).ppf(1e-100) 返回 ~1e-6，错 94 个数量级），精度还受 pdf 斜率限制。
 * 修复为 log 空间二分（log 宽度 ≤1e-12 ⇒ x 相对精度 1e-12，与分位数量级无关）。
 * 本测试钉死：scipy 基准、极端分位数不被绝对容差截断、往返一致性、不挂死。</p>
 */
class BetaPpfPrecisionTest {

    private static void assertRel(double expected, double actual) {
        double tol = Math.abs(expected) * 1e-8 + 1e-300;
        assertEquals(expected, actual, tol,
                "expected " + expected + " but was " + actual);
    }

    @Test
    void ppfMatchesScipyGrid() {
        double[][] cases = {
                // {alpha, beta, p, scipy ppf}
                {0.5, 0.5, 0.75, 0.8535533905932737},
                {2, 3, 0.5, 0.3857275681323895},
                {5, 10, 0.01, 0.10192859572185088},
                {2, 3, 0.99, 0.859132457305454},
                {1.5, 2.5, 0.25, 0.19936893980092432},
                {1, 1, 0.5, 0.5},
                {4, 1, 0.9, 0.9740037464252967},   // scipy 实测（= 0.9**0.25）
                {2, 5, 0.01, 0.02676319114275506},
        };
        for (double[] c : cases) {
            BetaDistribution b = new BetaDistribution(c[0], c[1]);
            assertRel(c[3], b.ppf(c[2]));
        }
    }

    @Test
    void extremeSmallQuantileNotTruncatedByAbsoluteTolerance() {
        // 旧实现：|cdf−p|<1e-6 绝对早退 → ppf(1e-100) 返回 ~1e-6（错 94 个数量级）
        assertRel(1e-100, new BetaDistribution(1, 1).ppf(1e-100));
        assertRel(4.082482904638631e-151, new BetaDistribution(2, 3).ppf(1e-300));
        // 旧实现任何 p<~1e-6 都被绝对容差截断在 ~3.7e-4 平台（Beta(2,3) cdf≈6x² 处）
        assertRel(4.082484015750327e-07, new BetaDistribution(2, 3).ppf(1e-12));
        assertRel(1e-12, new BetaDistribution(1, 1).ppf(1e-12));
    }

    @Test
    void ppfNearOneNotTruncated() {
        // arcsine 在 x=1 处 pdf 发散，旧绝对容差同样停在错误位置；
        // log 二分给出相对 1e-12 → x 与 1 的差距正确量级（scipy 双精度饱和返回 1.0）
        double q = new BetaDistribution(0.5, 0.5).ppf(1.0 - 1e-10);
        assertEquals(1.0, q, 1e-12);
        assertRel(0.859132457305454, new BetaDistribution(2, 3).ppf(0.99));
    }

    @Test
    void ppfRoundTripCdf() {
        double[][] dists = {{0.5, 0.5}, {1, 1}, {2, 3}, {5, 10}, {1.5, 2.5}, {4, 1}};
        double[] ps = {1e-100, 1e-12, 0.01, 0.25, 0.5, 0.75, 0.99};
        for (double[] d : dists) {
            BetaDistribution b = new BetaDistribution(d[0], d[1]);
            for (double p : ps) {
                double x = b.ppf(p);
                double back = b.cdf(x);
                // 相对容差：小 p 上绝对容差无意义
                double tol = p * 1e-6 + 1e-15;
                assertEquals(p, back, tol,
                        "round-trip Beta(" + d[0] + "," + d[1] + ") p=" + p + " → x=" + x);
            }
        }
    }

    @Test
    @Timeout(10)
    void ppfDoesNotHangAtExtremeQuantiles() {
        BetaDistribution b = new BetaDistribution(0.5, 0.5);
        assertTrue(Double.isFinite(b.ppf(1e-300)));
        assertTrue(Double.isFinite(b.ppf(1.0 - 1e-10)));
        assertTrue(Double.isFinite(new BetaDistribution(2, 3).ppf(1e-100)));
    }

    @Test
    void endpointsAndValidation() {
        BetaDistribution b = new BetaDistribution(2, 3);
        assertEquals(0.0, b.ppf(0.0));
        assertEquals(1.0, b.ppf(1.0));
        assertThrows(IllegalArgumentException.class, () -> b.ppf(-0.1));
        assertThrows(IllegalArgumentException.class, () -> b.ppf(1.1));
        assertEquals(b.ppf(0.25), b.isf(0.75));
        assertEquals(b.median(), b.ppf(0.5), 0.0);
    }
}
