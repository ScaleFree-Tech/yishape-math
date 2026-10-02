package com.yishape.lab.util.telemetry;

import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.nio.file.Files;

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

    /**
     * Export all series as JSON Lines: one metric event per line.
     * Format: {@code {"run":"id","series":"train/loss","epoch":0,"step":0,"value":0.5,"ts":...}}
     */
    public synchronized void exportJsonl(java.nio.file.Path file, String runId) throws java.io.IOException {
        try (var w = Files.newBufferedWriter(file, java.nio.charset.StandardCharsets.UTF_8)) {
            for (MetricSeries s : series.values()) {
                for (MetricEvent e : s.snapshot()) {
                    w.write(String.format(java.util.Locale.ROOT,
                            "{\"run\":%s,\"series\":%s,\"epoch\":%d,\"step\":%d,\"value\":%.8g,\"ts\":%d}",
                            jsonStr(runId), jsonStr(e.name()), e.epoch(), e.step(), e.value(), e.timestampMs()));
                    w.write('\n');
                }
            }
        }
    }

    private static String jsonStr(String s) {
        if (s == null) return "null";
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    @Override
    public String toString() {
        return "MetricStore{series=" + names() + "}";
    }
}
