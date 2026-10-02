package com.yishape.lab.util.telemetry;

import java.util.Map;

/**
 * Single metric sample from a training/optimization run.
 *
 * <p>Naming convention (authoritative):
 * {@code train/loss}, {@code train/loss_batch}, {@code val/loss},
 * {@code val/accuracy}, {@code lr}, {@code throughput/samples},
 * {@code time/epoch_sec}.</p>
 */
public record MetricEvent(
        long timestampMs,
        int epoch,
        long step,
        String name,
        double value,
        String split,
        Map<String, String> tags) {

    public MetricEvent {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("MetricEvent.name must be non-blank");
        }
        tags = tags == null ? Map.of() : Map.copyOf(tags);
    }

    /** Convenience: epoch-level event with current time. */
    public static MetricEvent ofEpoch(int epoch, String name, double value) {
        return new MetricEvent(System.currentTimeMillis(), epoch, epoch, name, value, splitOf(name), Map.of());
    }

    /** Convenience: named series value with explicit step. */
    public static MetricEvent ofStep(long step, String name, double value) {
        return new MetricEvent(System.currentTimeMillis(), -1, step, name, value, splitOf(name), Map.of());
    }

    static String splitOf(String name) {
        int i = name.indexOf('/');
        return i > 0 ? name.substring(0, i) : null;
    }
}
