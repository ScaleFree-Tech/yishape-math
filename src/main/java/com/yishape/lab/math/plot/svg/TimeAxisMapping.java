package com.yishape.lab.math.plot.svg;

import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;

/**
 * Epoch-millis to screen-coordinate mapping with calendar-aligned ticks.
 */
public final class TimeAxisMapping {

    private static final double HOUR_MS = 3_600_000.0;
    private static final double DAY_MS = 86_400_000.0;
    private static final DateTimeFormatter FMT =
            DateTimeFormatter.ofPattern("MM-dd HH:mm").withZone(ZoneOffset.UTC);

    private TimeAxisMapping() {}

    /** Data value (epoch ms) to screen X. */
    public static double mapX(int width, int paddingLeft, int paddingRight,
                              double t, double tMin, double tMax) {
        double left = paddingLeft;
        double w = width - paddingLeft - paddingRight;
        if (w <= 0) return left;
        if (!(tMax > tMin)) return left + w / 2;
        return left + (t - tMin) / (tMax - tMin) * w;
    }

    /** Padded range aligned to whole hours. */
    public static double[] padRange(double tMin, double tMax) {
        if (!Double.isFinite(tMin) || !Double.isFinite(tMax)) {
            double now = System.currentTimeMillis();
            return new double[]{now - DAY_MS, now};
        }
        if (tMax <= tMin) {
            tMax = tMin + HOUR_MS;
        }
        double span = tMax - tMin;
        double lo = Math.floor((tMin - span * 0.05) / HOUR_MS) * HOUR_MS;
        double hi = Math.ceil((tMax + span * 0.05) / HOUR_MS) * HOUR_MS;
        return new double[]{lo, hi};
    }

    /** Calendar-aligned ticks: whole hours (span > 3 days uses whole days); cap count to avoid label overlap. */
    public static double[] ticks(double tMin, double tMax, int targetCount) {
        if (!(tMax > tMin) || targetCount < 2) {
            return new double[]{tMin, tMax};
        }
        // LOOP8: time labels are long — cap ticks to avoid "01-01 00:0001-01 06:00" overlap
        targetCount = Math.min(targetCount, 6);
        double span = tMax - tMin;
        double step;
        if (span > 3 * DAY_MS) {
            step = Math.max(DAY_MS, Math.floor(span / targetCount / DAY_MS) * DAY_MS);
        } else if (span > 6 * HOUR_MS) {
            step = Math.max(HOUR_MS, Math.floor(span / targetCount / HOUR_MS) * HOUR_MS);
        } else {
            step = Math.max(60_000.0, Math.floor(span / targetCount / 60_000.0) * 60_000.0);
        }
        if (step < HOUR_MS && span > 2 * HOUR_MS) {
            step = HOUR_MS;
        }
        double lo = Math.ceil(tMin / step) * step;
        List<Double> out = new ArrayList<>();
        for (double t = lo; t <= tMax + 1e-3 && out.size() < 8; t += step) {
            out.add(t);
        }
        if (out.isEmpty()) {
            out.add(tMin);
            out.add(tMax);
        }
        double[] r = new double[out.size()];
        for (int i = 0; i < r.length; i++) r[i] = out.get(i);
        return r;
    }

    /** Format epoch millis as "MM-dd HH:mm" (UTC). */
    public static String format(double epochMs) {
        return FMT.format(Instant.ofEpochMilli((long) epochMs));
    }
}