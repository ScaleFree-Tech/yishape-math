package com.yishape.lab.math.signal;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.signal.filter.BandStopFilter;
import com.yishape.lab.math.signal.filter.BandpassFilter;
import com.yishape.lab.math.signal.filter.ButterworthFilter;
import com.yishape.lab.math.signal.filter.GaussianFilter;
import com.yishape.lab.math.signal.filter.ISignalFilter;
import com.yishape.lab.math.signal.filter.KalmanFilter;
import com.yishape.lab.math.signal.filter.MedianFilter;
import com.yishape.lab.math.signal.filter.MovingAverageFilter;
import com.yishape.lab.math.signal.filter.WienerFilter;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Proving tests for wave F3b signal-filter family defects:
 * #54 Butterworth poles in RHP → divergence,
 * #49/#55 BandpassFilter self-invalidating ctor + stub LP→BP transform,
 * #56 BandStopFilter not a band-stop,
 * #53 FiltWrapper drops caller tuning args.
 */
public class FilterFamilyBugfixTest {

    private static final double FS = 1000.0;
    private static final int N = 2000;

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

    private static IVector<Double> ramp(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            d[i] = i * 0.01 + Math.sin(0.07 * i);
        }
        return Linalg.vector(d);
    }

    private static double maxAbs(IVector<Double> v) {
        double m = 0;
        for (int i = 0; i < v.length(); i++) {
            m = Math.max(m, Math.abs(v.get(i)));
        }
        return m;
    }

    private static double maxDiff(IVector<Double> a, IVector<Double> b) {
        double m = 0;
        for (int i = 0; i < a.length(); i++) {
            m = Math.max(m, Math.abs(a.get(i) - b.get(i)));
        }
        return m;
    }

    /** Steady-state amplitude of the second half of the response to a unit sine. */
    private static double steadyGain(ISignalFilter<Double> filt, double f) throws Exception {
        IVector<Double> in = sine(N, FS, f);
        IVector<Double> out = filt.filter(in);
        double maxIn = 0, maxOut = 0;
        for (int i = N / 2; i < N; i++) {
            maxIn = Math.max(maxIn, Math.abs(in.get(i)));
            maxOut = Math.max(maxOut, Math.abs(out.get(i)));
        }
        return maxOut / maxIn;
    }

    private static double[] gainsAt(ISignalFilter<Double> filt, double... freqs) throws Exception {
        double[] g = new double[freqs.length];
        for (int i = 0; i < freqs.length; i++) {
            g[i] = steadyGain(filt, freqs[i]);
        }
        return g;
    }

    private static void assertFiniteBounded(IVector<Double> v, double bound, String label) {
        for (int i = 0; i < v.length(); i++) {
            double x = v.get(i);
            assertFalse(Double.isNaN(x), label + " NaN at " + i);
            assertFalse(Double.isInfinite(x), label + " Inf at " + i);
            assertTrue(Math.abs(x) < bound,
                    label + " |out[" + i + "]|=" + Math.abs(x) + " exceeds " + bound);
        }
    }

    // ---------- #54 Butterworth stability ----------

    @Test
    public void butterworthLowPassImpulseAndSineBounded() throws Exception {
        for (int order = 1; order <= 4; order++) {
            for (double cutoff : new double[]{10, 50, 100}) {
                ButterworthFilter lp = new ButterworthFilter(order, cutoff, FS);
                String tag = "LP o=" + order + " c=" + cutoff;
                assertFiniteBounded(lp.filter(impulse(N)), 10.0, tag + " impulse");
                assertFiniteBounded(lp.filter(sine(N, FS, 10.0)), 10.0, tag + " sine10Hz");
            }
        }
    }

    @Test
    public void butterworthHighPassImpulseAndSineBounded() throws Exception {
        for (int order = 1; order <= 4; order++) {
            for (double cutoff : new double[]{10, 20, 50, 100}) {
                ButterworthFilter hp = new ButterworthFilter(
                        ISignalFilter.FilterType.HIGH_PASS, order, new double[]{cutoff}, FS);
                String tag = "HP o=" + order + " c=" + cutoff;
                assertFiniteBounded(hp.filter(impulse(N)), 10.0, tag + " impulse");
                assertFiniteBounded(hp.filter(sine(N, FS, 10.0)), 10.0, tag + " sine10Hz");
            }
        }
    }

    @Test
    public void butterworthLowPassDcGainApproximatelyOne() throws Exception {
        for (int order = 1; order <= 4; order++) {
            for (double cutoff : new double[]{10, 50, 100}) {
                ButterworthFilter lp = new ButterworthFilter(order, cutoff, FS);
                double[] freqs = {0.0};
                double dc = lp.getFrequencyResponse(freqs).getMagnitude()[0];
                assertEquals(1.0, dc, 0.05,
                        "LP DC gain o=" + order + " c=" + cutoff + " was " + dc);
            }
        }
    }

    // ---------- #49 / #55 BandpassFilter ----------

    @Test
    public void bandpassConstructsOnValidParameters() throws Exception {
        BandpassFilter bp = new BandpassFilter(4, 50, 150, FS);
        assertEquals(4, bp.getOrder());
        double[] cuts = bp.getCutoffFrequencies();
        assertEquals(50.0, cuts[0], 1e-9);
        assertEquals(150.0, cuts[1], 1e-9);
    }

    @Test
    public void bandpassPassesInBandAndRejectsOutOfBand() throws Exception {
        BandpassFilter bp = new BandpassFilter(4, 50, 150, FS);
        double g100 = steadyGain(bp, 100.0);
        assertEquals(1.0, g100, 0.15, "100Hz gain should be ~1, was " + g100);
        double g20 = steadyGain(bp, 20.0);
        double g300 = steadyGain(bp, 300.0);
        assertTrue(g20 < 0.1, "20Hz gain should be <0.1, was " + g20);
        assertTrue(g300 < 0.1, "300Hz gain should be <0.1, was " + g300);
    }

    @Test
    public void bandpassResponseIsNotBrickWallStub() throws Exception {
        BandpassFilter bp = new BandpassFilter(4, 50, 150, FS);
        double[] freqs = {20, 50, 100, 150, 300};
        double[] mag = bp.getFrequencyResponse(freqs).getMagnitude();
        // Real Butterworth roll-off: edges at -3dB (~0.707), not the old 1/0 step stub.
        assertEquals(0.7071, mag[1], 0.08, "50Hz edge gain was " + mag[1]);
        assertEquals(0.7071, mag[3], 0.08, "150Hz edge gain was " + mag[3]);
        assertTrue(mag[2] > mag[1] && mag[2] > mag[3],
                "100Hz should peak above both edges: " + mag[1] + "," + mag[2] + "," + mag[3]);
    }

    // ---------- #56 BandStopFilter ----------

    @Test
    public void bandStopSuppressesInsideBandAndPassesOutside() throws Exception {
        BandStopFilter bs = new BandStopFilter(4, 50, 150, FS);
        double[] inside = gainsAt(bs, 80, 100, 120);
        for (int i = 0; i < inside.length; i++) {
            assertTrue(inside[i] < 0.1,
                    "in-band gain@" + new double[]{80, 100, 120}[i] + " = " + inside[i]);
        }
        double[] outside = gainsAt(bs, 20, 200, 400);
        for (int i = 0; i < outside.length; i++) {
            assertTrue(outside[i] > 0.8,
                    "out-of-band gain@" + new double[]{20, 200, 400}[i] + " = " + outside[i]);
        }
    }

    @Test
    public void bandStopMinimumGainLiesInsideStopBand() throws Exception {
        BandStopFilter bs = new BandStopFilter(4, 50, 150, FS);
        double bestF = -1, bestG = Double.MAX_VALUE;
        for (double f = 10; f <= 450; f += 5) {
            double g = steadyGain(bs, f);
            if (g < bestG) {
                bestG = g;
                bestF = f;
            }
        }
        assertTrue(bestF > 50 && bestF < 150,
                "minimum-gain frequency " + bestF + " Hz outside 50-150 Hz stop band");
        assertTrue(bestG < 0.1, "minimum gain " + bestG + " not suppressed");
    }

    @Test
    public void bandStopOrderParticipatesInDesign() throws Exception {
        BandStopFilter o2 = new BandStopFilter(2, 50, 150, FS);
        BandStopFilter o4 = new BandStopFilter(4, 50, 150, FS);
        double g2 = steadyGain(o2, 100.0);
        double g4 = steadyGain(o4, 100.0);
        assertNotEquals(g2, g4, 1e-6, "order-2 and order-4 band-stop produce identical response");
        assertTrue(g4 <= g2 + 1e-6,
                "order-4 should not be shallower than order-2 at the notch: " + g2 + " vs " + g4);
    }

    // ---------- #53 FiltWrapper argument pass-through ----------

    @Test
    public void movingAverageHonoursWindowSize() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> w3 = fw.movingAverage(s, 3);
        IVector<Double> w51 = fw.movingAverage(s, 51);
        assertTrue(maxDiff(w3, w51) > 1e-6,
                "window 3 and 51 produced identical output (args dropped)");
        IVector<Double> ref3 = new MovingAverageFilter(3).filter(s);
        assertEquals(0.0, maxDiff(w3, ref3), 1e-12,
                "FiltWrapper MA(3) must match MovingAverageFilter(3) exactly");
    }

    @Test
    public void medianFilterHonoursWindowSize() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> w3 = fw.medianFilter(s, 3);
        IVector<Double> w21 = fw.medianFilter(s, 21);
        assertTrue(maxDiff(w3, w21) > 1e-6,
                "median window 3 and 21 produced identical output (args dropped)");
        IVector<Double> ref3 = new MedianFilter(3).filter(s);
        assertEquals(0.0, maxDiff(w3, ref3), 1e-12,
                "FiltWrapper median(3) must match MedianFilter(3) exactly");
    }

    @Test
    public void bandPassHonoursCutoffsAndOrder() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> narrow = fw.bandPass(s, 50, 150, FS, 4);
        IVector<Double> wide = fw.bandPass(s, 20, 300, FS, 4);
        assertTrue(maxDiff(narrow, wide) > 1e-6,
                "different band-pass cutoffs produced identical output (args dropped)");
        IVector<Double> ref = new BandpassFilter(4, 50, 150, FS).filter(s);
        assertEquals(0.0, maxDiff(narrow, ref), 1e-12,
                "FiltWrapper bandPass must match BandpassFilter(4,50,150,1000) exactly");
    }

    @Test
    public void bandStopHonoursCutoffsAndOrder() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> narrow = fw.bandStop(s, 50, 150, FS, 4);
        IVector<Double> wide = fw.bandStop(s, 20, 300, FS, 4);
        assertTrue(maxDiff(narrow, wide) > 1e-6,
                "different band-stop cutoffs produced identical output (args dropped)");
        IVector<Double> ref = new BandStopFilter(4, 50, 150, FS).filter(s);
        assertEquals(0.0, maxDiff(narrow, ref), 1e-12,
                "FiltWrapper bandStop must match BandStopFilter(4,50,150,1000) exactly");
    }

    @Test
    public void kalmanFilterHonoursNoiseVariances() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> a = fw.kalmanFilter(s, 1e-4, 1.0);
        IVector<Double> b = fw.kalmanFilter(s, 1.0, 1e-4);
        assertTrue(maxDiff(a, b) > 1e-6,
                "different Kalman noise ratios produced identical output (args dropped)");
        IVector<Double> ref = new KalmanFilter(1e-4, 1.0).filter(s);
        assertEquals(0.0, maxDiff(a, ref), 1e-12,
                "FiltWrapper kalman must match KalmanFilter(1e-4,1.0) exactly");
    }

    @Test
    public void wienerFilterHonoursPowersAndLength() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);
        IVector<Double> shortL = fw.wienerFilter(s, 1.0, 0.1, 5);
        IVector<Double> longL = fw.wienerFilter(s, 1.0, 0.1, 41);
        assertTrue(maxDiff(shortL, longL) > 1e-6,
                "different Wiener lengths produced identical output (args dropped)");
        IVector<Double> ref = new WienerFilter(1.0, 0.1, 5).filter(s);
        assertEquals(0.0, maxDiff(shortL, ref), 1e-12,
                "FiltWrapper wiener must match WienerFilter(1.0,0.1,5) exactly");
    }

    // ---------- regressions: pre-existing correct paths stay green ----------

    @Test
    public void gaussianAndButterworthWrapperPathsStillMatchDirectConstruction() throws Exception {
        FiltWrapper fw = new FiltWrapper();
        IVector<Double> s = ramp(N);

        IVector<Double> g3 = fw.gaussianFilter(s, 2.0, 5);
        IVector<Double> refG = new GaussianFilter(2.0, 5).filter(s);
        assertEquals(0.0, maxDiff(g3, refG), 1e-12, "gaussianFilter path regressed");

        IVector<Double> lp = fw.butterworthLowPass(s, 50, FS, 4);
        IVector<Double> refLp = new ButterworthFilter(
                ISignalFilter.FilterType.LOW_PASS, 4, new double[]{50}, FS).filter(s);
        assertEquals(0.0, maxDiff(lp, refLp), 1e-12, "butterworthLowPass path regressed");

        IVector<Double> hp = fw.butterworthHighPass(s, 50, FS, 4);
        IVector<Double> refHp = new ButterworthFilter(
                ISignalFilter.FilterType.HIGH_PASS, 4, new double[]{50}, FS).filter(s);
        assertEquals(0.0, maxDiff(hp, refHp), 1e-12, "butterworthHighPass path regressed");
    }
}
