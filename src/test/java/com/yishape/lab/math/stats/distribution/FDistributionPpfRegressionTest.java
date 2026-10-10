package com.yishape.lab.math.stats.distribution;

import com.yishape.lab.math.RereMathUtil;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * FDistribution.ppf / regularizedIncompleteBeta 数值回归（scipy 1.15.2 为基准）。
 *
 * <p>历史根因：{@code RereMathUtil.regularizedIncompleteBeta} 旧实现为
 * incompleteBeta/beta（原始 gamma + 自适应 Simpson），在 a 或 b&lt;1 的奇异区间
 * Simpson 不收敛导致挂死（F(1,1).cdf(4.0) &gt;60s），a+b≳340 时 gamma 溢出
 * Inf/Inf=NaN（F(11,9988)）。inverseFCDF 对 NaN 的比较全部为 false，二分把
 * right 压到 0，静默返回 0.0。本测试同时钉死：精度、不挂死、不静默返回 0。</p>
 */
class FDistributionPpfRegressionTest {

    private static final double REL = 1e-8;

    private static void assertRel(double expected, double actual) {
        double tol = Math.abs(expected) * REL + 1e-300;
        assertEquals(expected, actual, tol,
                "expected " + expected + " but was " + actual);
    }

    // ---------- ppf：scipy 基准（d1,d2,p → scipy.stats.f.ppf） ----------

    @Test
    void ppfMatchesScipyGrid() {
        double[][] cases = {
                // {d1, d2, p, scipy ppf}
                {11, 12, 0.99, 4.219819998398951},
                {11, 12, 0.95, 2.7173314409728944},
                {11, 9988, 0.99, 2.249494531078839},   // 旧实现全 p 返回 0.0
                {11, 9988, 0.5, 0.9401538454999466},
                {11, 9988, 0.01, 0.2775068697364873},
                {1, 1, 0.99, 4052.1806954768217},      // 旧实现 cdf 挂死
                {1, 1, 0.5, 1.0000000000000013},
                {5, 10, 0.99, 5.636326187669078},
                {3, 7, 0.99, 8.451285053079983},
                {2, 30, 0.99, 5.390345863177875},
                {10, 3, 0.999, 129.24668157507836},
                {10, 12, 0.99, 4.296054404009051},
                {2, 5, 0.01, 0.01007056480226848},
                {60, 60, 0.975, 1.6667907632148773},
                {100, 200, 0.99, 1.4810559192611943},
        };
        for (double[] c : cases) {
            FDistribution f = new FDistribution(c[0], c[1]);
            assertRel(c[3], f.ppf(c[2]));
        }
    }

    @Test
    void ppfOfF11_9988IsNotSilentZero() {
        // 旧实现：NaN cdf → 所有比较 false → 二分压到 0 → 静默返回 0.0（全 p）
        FDistribution f = new FDistribution(11, 9988);
        for (double p : new double[]{0.01, 0.5, 0.99}) {
            double q = f.ppf(p);
            assertTrue(q > 0.0, "F(11,9988).ppf(" + p + ") collapsed to " + q);
            assertFalse(Double.isNaN(q), "ppf(" + p + ") is NaN");
        }
    }

    @Test
    void ppfRoundTripCdfPpf() {
        double[][] dists = {{11, 12}, {11, 9988}, {1, 1}, {10, 3}, {60, 60}};
        double[] ps = {1e-6, 0.01, 0.5, 0.99, 0.999};
        for (double[] d : dists) {
            FDistribution f = new FDistribution(d[0], d[1]);
            for (double p : ps) {
                double q = f.ppf(p);
                double back = f.cdf(q);
                assertEquals(p, back, 1e-9,
                        "round-trip F(" + (int) d[0] + "," + (int) d[1] + ") p=" + p);
            }
        }
    }

    @Test
    void ppfEndpointsAndValidation() {
        FDistribution f = new FDistribution(11, 12);
        assertEquals(0.0, f.ppf(0.0));
        assertEquals(Double.POSITIVE_INFINITY, f.ppf(1.0));
        assertThrows(IllegalArgumentException.class, () -> f.ppf(-0.1));
        assertThrows(IllegalArgumentException.class, () -> f.ppf(1.1));
        assertEquals(f.ppf(0.99), f.isf(0.01));
    }

    // ---------- 挂死回归：旧实现 Simpson 深度爆炸（>60s / 永不返回） ----------

    @Test
    @Timeout(10)
    void cdfOfF1At4DoesNotHang() {
        // F(1,1) cdf 闭式解 2/π·atan(√x)
        FDistribution f = new FDistribution(1, 1);
        double expected = 2.0 / Math.PI * Math.atan(2.0);
        assertEquals(expected, f.cdf(4.0), 1e-12);
        assertEquals(0.14004869609310205, f.cdf(0.05), 1e-12);
    }

    @Test
    @Timeout(10)
    void ppfOfF1AtExtremeQuantileDoesNotHang() {
        FDistribution f = new FDistribution(1, 1);
        assertRel(4052.1806954768217, f.ppf(0.99));
    }

    @Test
    @Timeout(10)
    void betaArcsineCdfDoesNotHang() {
        // Beta(0.5,0.5) 奇异区间：cdf(0.8) 旧 Simpson 路径可挂死；闭式 2/π·asin(√x)
        BetaDistribution b = new BetaDistribution(0.5, 0.5);
        assertEquals(2.0 / Math.PI * Math.asin(Math.sqrt(0.8)), b.cdf(0.8), 1e-12);
        assertEquals(0.5, b.cdf(0.5), 1e-12);
        // ppf 不挂死且大致正确（Beta ppf 自带 1e-6 容差二分）
        assertEquals(0.8535533905932737, b.ppf(0.75), 5e-6);
    }

    // ---------- cdf / pdf：大自由度 NaN 族 ----------

    @Test
    void cdfOfLargeDenominatorDofIsFinite() {
        FDistribution f = new FDistribution(11, 9988);
        double c2 = f.cdf(2.0);
        assertFalse(Double.isNaN(c2), "F(11,9988).cdf(2) is NaN");
        assertRel(0.9755157733242967, c2);
        assertRel(0.5, f.cdf(0.9401538454999466));
        assertRel(0.99, f.cdf(2.249494531078839));
    }

    @Test
    void cdfOfStandardPins() {
        assertRel(0.9932173700093829, new FDistribution(11, 12).cdf(4.64));
        assertRel(0.95, new FDistribution(11, 12).cdf(2.7173314409728944));
    }

    @Test
    void pdfNotNanOnLargeDof() {
        // 旧实现 normalizationConstant 经原始 gamma，d2 大时溢出 → pdf 全 NaN
        assertRel(0.08542944585835757, new FDistribution(11, 9988).pdf(2.0));
        assertRel(0.6612489935187067, new FDistribution(11, 12).pdf(1.0));
        assertEquals(0.0, new FDistribution(11, 12).pdf(-1.0));
    }

    // ---------- 同根因共享方：Binomial / Beta / Student ----------

    @Test
    void binomialLargeNCdfNotNan() {
        // binom cdf 经 1−I_p(x+1,n−x)：旧 beta() gamma 溢出 → Inf/Inf=NaN
        BinomialDistribution b = new BinomialDistribution(1000, 0.5);
        double c500 = b.cdf(500);
        assertFalse(Double.isNaN(c500), "Binomial(1000,0.5).cdf(500) is NaN");
        assertRel(0.51261250908918, c500);
        assertEquals(0.171875, new BinomialDistribution(10, 0.5).cdf(3), 1e-12);
    }

    @Test
    void betaCdfPins() {
        BetaDistribution arcsine = new BetaDistribution(0.5, 0.5);
        assertRel(0.5000000000000001, arcsine.cdf(0.5));
        assertRel(0.6875, new BetaDistribution(2, 3).cdf(0.5));
    }

    @Test
    void studentCdfAfterDedupUnchanged() {
        // StudentDistribution 已去重到 RereMathUtil.regularizedIncompleteBeta，数值不回归
        StudentDistribution t = new StudentDistribution(11);
        assertRel(0.9750006480237914, t.cdf(2.201));
    }

    // ---------- NegativeBinomial：极限分支行为保留（NB 依赖 a≤0 → 1.0） ----------

    @Test
    void negativeBinomialBelowRPreserved() {
        NegativeBinomialDistribution nb = new NegativeBinomialDistribution(5, 0.5);
        for (int k = 0; k <= 4; k++) {
            assertEquals(0.0, nb.cdf(k), "cdf(" + k + ") must stay 0.0");
        }
        assertRel(0.03125, nb.cdf(5));
        assertRel(0.2265625, nb.cdf(7));
    }

    // ---------- regularizedIncompleteBeta 契约 ----------

    @Test
    void regularizedIncompleteBetaDomain() {
        assertEquals(0.0, RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 0.0));
        assertEquals(1.0, RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 1.0));
        assertTrue(Double.isNaN(RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, Double.NaN)));
        assertThrows(IllegalArgumentException.class,
                () -> RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, -0.1));
        assertThrows(IllegalArgumentException.class,
                () -> RereMathUtil.regularizedIncompleteBeta(2.0, 3.0, 1.1));
        // 极限约定（与 scipy 一致，NegativeBinomial.cdf(k<r) 依赖 a≤0 → 1.0）：
        // I_x(a→0⁺, b) → 1；I_x(a, b→0⁺) → 0
        assertEquals(1.0, RereMathUtil.regularizedIncompleteBeta(0.0, 5.0, 0.5));
        assertEquals(0.0, RereMathUtil.regularizedIncompleteBeta(5.0, 0.0, 0.5));
    }

    @Test
    void regularizedIncompleteBetaSymmetry() {
        double[] as = {0.5, 1.0, 5.5};
        double[] bs = {0.5, 2.0, 4994.0};
        double[] xs = {0.1, 0.5, 0.9};
        for (double a : as) {
            for (double b : bs) {
                for (double x : xs) {
                    double s = RereMathUtil.regularizedIncompleteBeta(a, b, x)
                            + RereMathUtil.regularizedIncompleteBeta(b, a, 1.0 - x);
                    assertEquals(1.0, s, 1e-12, "symmetry a=" + a + " b=" + b + " x=" + x);
                }
            }
        }
    }

    @Test
    @Timeout(10)
    void incompleteBetaSingularNoHangNoNaN() {
        // b<1 奇异区间：旧 Simpson 可挂死。B_x(2,0.5,0.5) scipy = 0.15482203135575406
        assertEquals(0.15482203135575406,
                RereMathUtil.incompleteBeta(2.0, 0.5, 0.5), 1e-12);
        // 大参数：B(1000,1000)≈10⁻⁶⁰⁷（log10≈−606.7，scipy betainc·B 核验），
        // 低于最小正 double（5e-324）→ 正确下溢为 0.0；旧实现经原始 gamma 得 Inf/Inf=NaN
        double big = RereMathUtil.incompleteBeta(1000.0, 1000.0, 0.5);
        assertFalse(Double.isNaN(big), "incompleteBeta(1000,1000,0.5) is NaN");
        assertEquals(0.0, big, "true value ~1e-607 must underflow to 0.0, got " + big);
    }
}
