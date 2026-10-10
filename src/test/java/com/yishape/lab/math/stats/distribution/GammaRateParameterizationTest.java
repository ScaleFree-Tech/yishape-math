package com.yishape.lab.math.stats.distribution;

import com.yishape.lab.math.stats.Stats;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 16: Gamma must be internally consistent under RATE parameterization
 * (β is rate = 1/scale), matching the written density
 * f(x) = (β^α/Γ(α)) x^(α-1) e^{-βx}.
 */
public class GammaRateParameterizationTest {

    private static final double TOL = 1e-9;

    /** Stats.gamma(2,3): mean=α/β, var=α/β², mode=(α−1)/β under rate. */
    @Test
    public void gamma_2_3_rateMoments() {
        GammaDistribution g = Stats.gamma(2, 3);
        assertEquals(2.0 / 3.0, g.mean(), TOL, "mean must be α/β = 2/3 under rate");
        assertEquals(2.0 / 9.0, g.var(), TOL, "var must be α/β² = 2/9 under rate");
        assertEquals(1.0 / 3.0, g.mode(), TOL, "mode must be (α−1)/β = 1/3 under rate");
    }

    /** pdf/cdf were already rate; they must stay unchanged. */
    @Test
    public void gamma_2_3_pdfCdfUnchanged() {
        GammaDistribution g = Stats.gamma(2, 3);
        // f(1) = (3^2/Γ(2)) * 1 * e^{-3} = 9 * e^{-3}
        double expectedPdf = 9.0 * Math.exp(-3.0);
        assertEquals(expectedPdf, g.pdf(1.0), 1e-12, "pdf is rate-form and must be unchanged");

        // cdf(1) = P(2, 3*1) = 1 - e^{-3}(1+3)
        double expectedCdf = 1.0 - Math.exp(-3.0) * (1.0 + 3.0);
        assertEquals(expectedCdf, g.cdf(1.0), 1e-12, "cdf is rate-form and must be unchanged");
    }

    /** Sampling must follow rate semantics: E[sample] ≈ α/β. */
    @Test
    public void gamma_2_3_sampleMeanMatchesRate() {
        GammaDistribution g = Stats.gamma(2, 3);
        double[] s = g.sample(20000);
        double m = 0;
        for (double v : s) {
            m += v;
        }
        m /= s.length;
        assertEquals(2.0 / 3.0, m, 0.02, "sample mean must approximate α/β = 2/3 under rate");
    }

    /** ppf bracket is derived from mean/std; verify it still brackets under rate. */
    @Test
    public void gamma_2_3_ppfRoundTrip() {
        GammaDistribution g = Stats.gamma(2, 3);
        for (double p : new double[]{0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99}) {
            double x = g.ppf(p);
            assertEquals(p, g.cdf(x), 1e-4, "ppf/cdf round-trip failed at p=" + p);
        }
    }

    /** Extreme right tail: mean+10σ may not bracket p→1; expansion must handle it. */
    @Test
    public void gamma_ppf_extremeQuantile_brackets() {
        GammaDistribution g = Stats.gamma(1, 0.01); // mean=100, std=100
        double x = g.ppf(0.999999);
        assertTrue(Double.isFinite(x) && x > 0);
        assertEquals(0.999999, g.cdf(x), 1e-5);
    }

    /** Sanity: alpha=1 (exponential) with rate β has mean 1/β. */
    @Test
    public void gamma_alpha1_isExponentialWithRate() {
        GammaDistribution g = Stats.gamma(1, 4);
        assertEquals(0.25, g.mean(), TOL);
        assertEquals(1.0 / 16.0, g.var(), TOL);
        assertEquals(0.0, g.mode(), TOL);
    }
}
