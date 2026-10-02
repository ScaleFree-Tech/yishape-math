package com.yishape.lab.util.telemetry;

import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Multi-series metric store for one training/optimization run.
 */
public final class MetricStore {

    private final Map<String, MetricSeries> series = new LinkedHashMap<>();
    private final int capacityPerSeries;

    public MetricStore() {
        this(MetricSeries.DEFAULT_CAPACITY);
    }

    public MetricStore(int capacityPerSeries) {
        this.capacityPerSeries = capacityPerSeries;
    }

    public synchronized MetricSeries series(String name) {
        return series.computeIfAbsent(name, n -> new MetricSeries(n, capacityPerSeries));
    }

    public synchronized Optional<MetricSeries> find(String name) {
        return Optional.ofNullable(series.get(name));
    }

    public synchronized Collection<String> names() {
        return List.copyOf(series.keySet());
    }

    public synchronized List<String> namesWithPrefix(String prefix) {
        return series.keySet().stream().filter(n -> n.startsWith(prefix)).toList();
    }

    public synchronized Map<String, Double> lastValues() {
        Map<String, Double> m = new LinkedHashMap<>();
        for (var e : series.entrySet()) {
            m.put(e.getKey(), e.getValue().lastValue());
        }
        return m;
    }

    public synchronized void add(MetricEvent e) {
        series(e.name()).add(e);
    }

    public synchronized void clear() {
        series.clear();
    }

    public synchronized boolean isEmpty() {
        return series.isEmpty();
    }

    @Override
    public String toString() {
        return "MetricStore{series=" + names() + "}";
    }
}
