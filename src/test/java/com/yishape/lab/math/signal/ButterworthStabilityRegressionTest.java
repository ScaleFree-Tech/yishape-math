package com.yishape.lab.math.signal;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.filter.BandStopFilter;
import com.yishape.lab.math.signal.filter.BandpassFilter;
import com.yishape.lab.math.signal.filter.ButterworthFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression tests for ButterworthFilter numerical stability beyond the
 * originally reported order 1-4 range: the monolithic high-order Direct Form
 * realization diverged (1e17+ / NaN / Inf) whenever poles clustered, which is
 * exactly what extreme cutoffs (near 0 or Nyquist) and narrow low-frequency
 * bands produce. Also pins the band-stop edge / notch geometry, which is
 * bilinear-warped and therefore NOT at the digital geometric mean for wide
 * bands.
 */
public class ButterworthStabilityRegressionTest {

    private static final double FS = 1000.0;

    private static IVector<Double> impulse(int n) {
        double[] d = new double[n];
        d[0] = 1.0;
        return Linalg.vector(d);
    }

    private static IVector<Double> sine(int n, double fs, double f) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = Math.sin(2.0 * Math.PI * f * i / fs);
        }
        return Linalg.vector(d);
    }

    private static boolean allFiniteBounded(IVector<Double> v, double bound) {
        for (int i = 0; i < v.length(); i++) {
            double x = v.get(i);
            if (Double.isNaN(x) || Double.isInfinite(x) || Math.abs(x) > bound) {
                return false;
            }
        }
        return true;
    }

    private static String describe(IVector<Double> v) {
        double mx = 0;
        boolean bad = false;
        for (int i = 0; i < v.length(); i++) {
            double x = v.get(i);
            if (Double.isNaN(x) || Double.isInfinite(x)) {
                bad = true;
            }
            mx = Math.max(mx, Math.abs(x));
        }
        return (bad ? "NaN/Inf present, " : "") + "maxAbs=" + mx;
    }

    /**
     * The #54 acceptance criterion is a full order sweep free of NaN/Inf.
     * Orders 5-8 at cutoffs near 0 or Nyquist previously blew up to 1e17+
     * because the expanded high-order denominator is ill-conditioned when the
     * poles cluster.
     */
    @Test
    public void lowPassHighOrdersStayBounded() throws Exception {
        for (int order = 1; order <= 8; order++) {
            for (double cut : new double[]{1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 400.0, 499.0}) {
                ButterworthFilter lp = new ButterworthFilter(order, cut, FS);
                String tag = "LP o=" + order + " cut=" + cut + " ";
                IVector<Double> imp = lp.filter(impulse(2000));
                assertTrue(allFiniteBounded(imp, 50.0), tag + " impulse " + describe(imp));
                IVector<Double> sin = lp.filter(sine(2000, FS, Math.min(cut / 2.0, 200.0)));
                assertTrue(allFiniteBounded(sin, 50.0), tag + " sine " + describe(sin));
            }
        }
    }

    @Test
    public void highPassHighOrdersStayBounded() throws Exception {
        for (int order = 1; order <= 8; order++) {
            for (double cut : new double[]{1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 400.0, 499.0}) {
                ButterworthFilter hp = new ButterworthFilter(
                        ISignalFilter.FilterType.HIGH_PASS, order, new double[]{cut}, FS);
                String tag = "HP o=" + order + " cut=" + cut + " ";
                IVector<Double> imp = hp.filter(impulse(2000));
                assertTrue(allFiniteBounded(imp, 50.0), tag + " impulse " + describe(imp));
                IVector<Double> sin = hp.filter(sine(2000, FS, Math.min(cut * 2.0, 400.0)));
                assertTrue(allFiniteBounded(sin, 50.0), tag + " sine " + describe(sin));
            }
        }
    }

    /**
     * A narrow low-frequency stop band (1-20 Hz @ fs=1000) at order 5 produced
     * a numerator of +/-Infinity: the DC gain was computed by summing the
     * expanded coefficients, and num(1) cancels to 0 when the notch zeros sit
     * next to z=1.
     */
    @Test
    public void narrowLowBandDesignIsFinite() throws Exception {
        for (int order = 1; order <= 6; order++) {
            BandStopFilter bs = new BandStopFilter(order, 1.0, 20.0, FS);
            ISignalFilter.FilterCoefficients c = bs.getCoefficients();
            for (double x : c.getNumerator()) {
                assertFalse(Double.isNaN(x) || Double.isInfinite(x),
                        "BS o=" + order + " numerator not finite: " + x);
            }
            for (double x : c.getDenominator()) {
                assertFalse(Double.isNaN(x) || Double.isInfinite(x),
                        "BS o=" + order + " denominator not finite: " + x);
            }
            IVector<Double> y = bs.filter(sine(2000, FS, 100.0));
            assertTrue(allFiniteBounded(y, 50.0),
                    "BS o=" + order + " 1-20Hz output " + describe(y));
        }
    }

    @Test
    public void bandPassAndBandStopHighOrdersStayBounded() throws Exception {
        double[][] bands = {{20, 80}, {50, 150}, {100, 300}, {5, 50}, {200, 400}, {1, 20}};
        for (int order = 1; order <= 6; order++) {
            for (double[] band : bands) {
                BandpassFilter bp = new BandpassFilter(order, band[0], band[1], FS);
                String tag = "BP o=" + order + " " + band[0] + "-" + band[1] + " ";
                IVector<Double> y = bp.filter(impulse(2000));
                assertTrue(allFiniteBounded(y, 200.0), tag + " impulse " + describe(y));

                BandStopFilter bs = new BandStopFilter(order, band[0], band[1], FS);
                tag = "BS o=" + order + " " + band[0] + "-" + band[1] + " ";
                IVector<Double> z = bs.filter(impulse(2000));
                assertTrue(allFiniteBounded(z, 200.0), tag + " impulse " + describe(z));
            }
        }
    }

    /**
     * High orders must still attenuate the stop band / pass the pass band, not
     * merely stay finite, and the attenuation must deepen with order.
     * 120 Hz sits 30 Hz from the 150 Hz edge, where a order-3 Butterworth
     * roll-off is legitimately still around 0.16; the strict &lt;0.1 edge-of-band
     * criterion is the order-4 contract.
     */
    @Test
    public void highOrderBandStopStillStopsTheBand() throws Exception {
        double prevDeep = Double.POSITIVE_INFINITY;
        for (int order = 3; order <= 6; order++) {
            BandStopFilter bs = new BandStopFilter(order, 50.0, 150.0, FS);
            // well inside the 50-150 Hz stop band
            for (double f : new double[]{80.0, 100.0}) {
                double g = bs.getFrequencyResponse(new double[]{f}).getMagnitude()[0];
                assertTrue(g < 0.05, "BS o=" + order + " gain@" + f + "Hz = " + g);
            }
            // 30 Hz from the upper edge: order 4+ must already be under 0.1
            double edge = bs.getFrequencyResponse(new double[]{120.0}).getMagnitude()[0];
            double edgeBound = order >= 4 ? 0.1 : 0.25;
            assertTrue(edge < edgeBound, "BS o=" + order + " gain@120Hz = " + edge);

            for (double f : new double[]{20.0, 200.0, 400.0}) {
                double g = bs.getFrequencyResponse(new double[]{f}).getMagnitude()[0];
                assertTrue(g > 0.8, "BS o=" + order + " gain@" + f + "Hz = " + g);
            }

            double deep = bs.getFrequencyResponse(new double[]{80.0}).getMagnitude()[0];
            assertTrue(deep < prevDeep,
                    "stop-band gain must deepen with order, o=" + order + " gain=" + deep);
            prevDeep = deep;
        }
    }

    /**
     * Band-stop edges are exactly -3 dB at the requested cutoffs, but the notch
     * sits at the bilinear image of the geometric-mean analog frequency, which
     * for a wide band is well above the digital geometric mean. For 200-400 Hz
     * @ fs=1000 the notch is at 2*atan(w0/2) = 312.5 Hz, not sqrt(200*400).
     */
    @Test
    public void bandStopEdgesAndNotchArePlacedByBilinearWarping() throws Exception {
        BandStopFilter bs = new BandStopFilter(1, 200.0, 400.0, FS);
        double[] edges = bs.getFrequencyResponse(new double[]{200.0, 400.0}).getMagnitude();
        assertEquals(0.7071, edges[0], 0.02, "200Hz edge gain was " + edges[0]);
        assertEquals(0.7071, edges[1], 0.02, "400Hz edge gain was " + edges[1]);

        double[] probe = bs.getFrequencyResponse(
                new double[]{282.8, 300.0, 312.5, 320.0}).getMagnitude();
        double notch = probe[2];
        assertTrue(notch < 0.05, "notch at 312.5Hz was " + notch);
        assertTrue(notch < probe[0], "notch should be deeper than the digital geometric mean");
        assertTrue(notch < probe[1], "notch should be deeper than 300Hz");
        assertTrue(notch < probe[3], "notch should be deeper than 320Hz");
    }

    /**
     * The time-domain realization and the frequency response must agree: a
     * cascade/TF disagreement is the classic symptom of a gain-normalization
     * bug, and the expanded-coefficient DC gain sum is where it showed up.
     */
    @Test
    public void realizedGainMatchesFrequencyResponse() throws Exception {
        BandStopFilter bs = new BandStopFilter(4, 50.0, 150.0, FS);
        int n = 40000;
        for (double f : new double[]{50.0, 100.0, 200.0, 250.0, 400.0}) {
            double omega = 2.0 * Math.PI * f / FS;
            double[] x = new double[n];
            for (int i = 0; i < n; i++) {
                x[i] = Math.sin(omega * i);
            }
            double[] y = bs.filter(Linalg.vector(x)).toDoubleArray();
            // coherent detection over the second half, immune to startup transient
            double yr = 0, yi = 0, xr = 0, xi = 0;
            for (int i = n / 2; i < n; i++) {
                double c = Math.cos(omega * i);
                double s = Math.sin(omega * i);
                yr += y[i] * c;
                yi += y[i] * s;
                xr += x[i] * c;
                xi += x[i] * s;
            }
            double den = xr * xr + xi * xi;
            double gr = (yr * xr + yi * xi) / den;
            double gi = (yi * xr - yr * xi) / den;
            double measured = Math.sqrt(gr * gr + gi * gi);
            double reported = bs.getFrequencyResponse(new double[]{f}).getMagnitude()[0];
            assertEquals(reported, measured, 0.01,
                    "realized vs reported gain disagree at " + f + "Hz");
        }
    }

    /**
     * DC gain normalization must survive poles clustered next to the unit
     * circle: the naive sum of expanded denominator coefficients for den(1)
     * loses every significant digit there and mis-scales the filter.
     * A high-order cutoff at 1 Hz needs ~1100 samples to settle, so both the
     * analytic |H(0)| and a well-settled time-domain sample are checked.
     */
    @Test
    public void extremeCutoffDcGainIsUnity() throws Exception {
        for (int order = 1; order <= 8; order++) {
            for (double cut : new double[]{1.0, 5.0, 495.0, 499.0}) {
                ButterworthFilter lp = new ButterworthFilter(order, cut, FS);
                double h0 = lp.getFrequencyResponse(new double[]{0.0}).getMagnitude()[0];
                assertEquals(1.0, h0, 1e-9,
                        "LP o=" + order + " cut=" + cut + " |H(0)|=" + h0);
                double[] dc = new double[20000];
                java.util.Arrays.fill(dc, 1.0);
                double gain = lp.filter(Linalg.vector(dc)).get(19999);
                assertEquals(1.0, gain, 0.01,
                        "LP o=" + order + " cut=" + cut + " settled DC gain=" + gain);
            }
        }
    }
}
