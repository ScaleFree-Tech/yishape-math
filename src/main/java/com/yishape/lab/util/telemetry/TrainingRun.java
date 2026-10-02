package com.yishape.lab.util.telemetry;

import com.yishape.lab.util.IRichReport;
import com.yishape.lab.util.telemetry.report.TrainingReportRenderer;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;

/**
 * Full telemetry container for one training/optimization run.
 */
public final class TrainingRun implements IRichReport {

    private final String runId;
    private final RunConfig config = new RunConfig();
    private final RunEnvironment environment = RunEnvironment.detectCpu();
    private final MetricStore history = new MetricStore();
    private final Map<String, Double> summaryMetrics = new LinkedHashMap<>();
    private long startMs = System.currentTimeMillis();
    private long endMs;
    private String status = "running";
    private String title = "Training Run";

    public TrainingRun() {
        this(UUID.randomUUID().toString().substring(0, 8));
    }

    public TrainingRun(String runId) {
        this.runId = runId == null || runId.isBlank() ? UUID.randomUUID().toString().substring(0, 8) : runId;
    }

    public String runId() { return runId; }
    public RunConfig config() { return config; }
    public RunEnvironment environment() { return environment; }
    public MetricStore history() { return history; }

    public String title() { return title; }
    public TrainingRun title(String t) { if (t != null) this.title = t; return this; }

    public long startMs() { return startMs; }
    public long endMs() { return endMs; }
    public String status() { return status; }

    public Map<String, Double> summaryMetrics() { return summaryMetrics; }

    public void markStarted() {
        this.startMs = System.currentTimeMillis();
        this.endMs = 0;
        this.status = "running";
    }

    public void markCompleted() {
        this.endMs = System.currentTimeMillis();
        this.status = "completed";
    }

    public void markFailed(String reason) {
        this.endMs = System.currentTimeMillis();
        this.status = "failed";
        if (reason != null) summaryMetrics.put("error", Double.NaN);
        if (reason != null) config.put("error", reason);
    }

    public void markStopped() {
        this.endMs = System.currentTimeMillis();
        this.status = "stopped";
    }

    public void putSummary(String name, double value) {
        if (name != null) summaryMetrics.put(name, value);
    }

    public double durationSec() {
        long end = endMs > 0 ? endMs : System.currentTimeMillis();
        return Math.max(0, (end - startMs) / 1000.0);
    }

    @Override
    public String toReport() {
        return TrainingReportRenderer.toReport(this);
    }

    /** Write TensorBoard event files under {@code logdir}. Returns events file path. */
    public java.nio.file.Path saveTensorBoard(java.nio.file.Path logdir) throws java.io.IOException {
        return com.yishape.lab.util.telemetry.export.TensorBoardExporter.export(this, logdir);
    }

    /** Export metric history as JSON Lines. */
    public java.nio.file.Path saveJsonl(java.nio.file.Path file) throws java.io.IOException {
        history.exportJsonl(file, runId);
        return file;
    }

    @Override
    public String toString() {
        return toReport();
    }
}
