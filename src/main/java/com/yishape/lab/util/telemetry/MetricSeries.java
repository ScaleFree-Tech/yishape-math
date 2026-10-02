package com.yishape.lab.util.telemetry;

import java.util.ArrayList;
import java.util.List;

/**
 * Named time series of metric values with a ring-buffer cap.
 */
public final class MetricSeries {

    public static final int DEFAULT_CAPACITY = 100_000;

    private final String name;
    private final int capacity;
    private final List<MetricEvent> events = new ArrayList<>();

    public MetricSeries(String name) {
        this(name, DEFAULT_CAPACITY);
    }

    public MetricSeries(String name, int capacity) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("MetricSeries.name must be non-blank");
        }
        this.name = name;
        this.capacity = Math.max(16, capacity);
    }

    public String name() { return name; }

    public int size() { return events.size(); }

    public synchronized void add(MetricEvent e) {
        if (!name.equals(e.name())) {
            throw new IllegalArgumentException("Event name " + e.name() + " != series " + name);
        }
        if (events.size() >= capacity) {
            events.remove(0);
        }
        events.add(e);
    }

    public synchronized MetricEvent last() {
        return events.isEmpty() ? null : events.get(events.size() - 1);
    }

    public synchronized double lastValue() {
        MetricEvent e = last();
        return e == null ? Double.NaN : e.value();
    }

    public synchronized double max() {
        double m = Double.NEGATIVE_INFINITY;
        for (MetricEvent e : events) m = Math.max(m, e.value());
        return events.isEmpty() ? Double.NaN : m;
    }

    public synchronized double min() {
        double m = Double.POSITIVE_INFINITY;
        for (MetricEvent e : events) m = Math.min(m, e.value());
        return events.isEmpty() ? Double.NaN : m;
    }

    public synchronized double mean() {
        if (events.isEmpty()) return Double.NaN;
        double s = 0;
        for (MetricEvent e : events) s += e.value();
        return s / events.size();
    }

    /** Exponential moving average of the last value (0 if empty). */
    public synchronized double ema(double alpha) {
        if (events.isEmpty()) return Double.NaN;
        double a = Math.min(1.0, Math.max(0.0, alpha));
        double acc = events.get(0).value();
        for (int i = 1; i < events.size(); i++) {
            acc = acc * (1 - a) + events.get(i).value() * a;
        }
        return acc;
    }

    public synchronized double[] values() {
        double[] out = new double[events.size()];
        for (int i = 0; i < out.length; i++) out[i] = events.get(i).value();
        return out;
    }

    /** X-axis positions: epoch when >=0, else step. */
    public synchronized double[] xs() {
        double[] out = new double[events.size()];
        for (int i = 0; i < out.length; i++) {
            MetricEvent e = events.get(i);
            out[i] = e.epoch() >= 0 ? e.epoch() : e.step();
        }
        return out;
    }

    /** Downsample to at most {@code maxPoints} (stride sampling). */
    public synchronized double[][] downsampled(int maxPoints) {
        int n = events.size();
        if (n == 0 || maxPoints <= 0 || n <= maxPoints) {
            return new double[][]{xs(), values()};
        }
        int stride = (int) Math.ceil(n / (double) maxPoints);
        int m = (n + stride - 1) / stride;
        double[] x = new double[m];
        double[] y = new double[m];
        int o = 0;
        for (int i = 0; i < n; i += stride) {
            x[o] = events.get(i).epoch() >= 0 ? events.get(i).epoch() : events.get(i).step();
            y[o] = events.get(i).value();
            o++;
        }
        return new double[][]{x, y};
    }

    public synchronized List<MetricEvent> snapshot() {
        return List.copyOf(events);
    }

    @Override
    public String toString() {
        return "MetricSeries{" + name + ", n=" + size() + ", last=" + lastValue() + "}";
    }
}
