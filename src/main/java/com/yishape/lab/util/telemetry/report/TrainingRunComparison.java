package com.yishape.lab.util.telemetry.report;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.util.ReportBuilder;
import com.yishape.lab.util.telemetry.MetricSeries;
import com.yishape.lab.util.telemetry.TrainingRun;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Side-by-side comparison of multiple {@link TrainingRun}s (multi-run UX).
 *
 * <p>Aligns series by epoch and overlays curves; terminal/Markdown/HTML
 * presentations share the same layout language as single-run reports.</p>
 */
public final class TrainingRunComparison {

    private final List<TrainingRun> runs;

    private TrainingRunComparison(List<TrainingRun> runs) {
        this.runs = List.copyOf(runs);
    }

    public static TrainingRunComparison of(List<TrainingRun> runs) {
        if (runs == null || runs.isEmpty()) {
            throw new IllegalArgumentException("TrainingRunComparison requires at least one run");
        }
        List<TrainingRun> clean = new ArrayList<>();
        for (TrainingRun r : runs) {
            if (r != null) clean.add(r);
        }
        if (clean.isEmpty()) throw new IllegalArgumentException("No non-null runs");
        return new TrainingRunComparison(clean);
    }

    public List<TrainingRun> runs() { return runs; }

    public int size() { return runs.size(); }

    /** runId → key metrics (final loss, best val acc, duration, backend). */
    public Map<String, Map<String, Double>> finalMetrics() {
        Map<String, Map<String, Double>> out = new LinkedHashMap<>();
        for (TrainingRun r : runs) {
            Map<String, Double> m = new LinkedHashMap<>();
            MetricSeries loss = r.history().find("train/loss").orElse(null);
            if (loss != null && loss.size() > 0) {
                m.put("final/train/loss", loss.lastValue());
                m.put("best/train/loss", loss.min());
            }
            MetricSeries acc = r.history().find("val/accuracy").orElse(null);
            if (acc != null && acc.size() > 0) {
                m.put("best/val/accuracy", acc.max());
            }
            m.put("duration_sec", r.durationSec());
            out.put(r.runId(), m);
        }
        return out;
    }

    public String toReport() {
        ReportBuilder rb = new ReportBuilder("Training Run Comparison");
        rb.kv("Runs", runs.size());
        rb.blank();
        rb.h2("Final metrics");
        rb.tableHeader("Run", "Backend", "Final loss", "Best loss", "Best val acc", "Duration");
        for (TrainingRun r : runs) {
            Map<String, Double> m = finalMetrics().get(r.runId());
            rb.tableRow(
                    r.runId(),
                    r.environment().backend(),
                    fmt(m.get("final/train/loss")),
                    fmt(m.get("best/train/loss")),
                    fmt(m.get("best/val/accuracy")),
                    TrainingReportRenderer.formatDuration(r.durationSec()));
        }
        rb.blank();
        rb.h2("Per-run detail");
        for (TrainingRun r : runs) {
            rb.h2(r.runId() + " — " + r.title());
            rb.kv("Status", r.status());
            rb.kv("Backend", r.environment().backend() + " / " + r.environment().deviceName());
            if (!r.config().optimizer().isBlank()) rb.kv("Optimizer", r.config().optimizer());
            if (!Double.isNaN(r.config().learningRate())) {
                rb.kv("lr", String.format(Locale.ROOT, "%.6g", r.config().learningRate()));
            }
            for (String name : r.history().names()) {
                MetricSeries s = r.history().series(name);
                rb.kv("  " + name, String.format(Locale.ROOT, "n=%d last=%.6g min=%.6g max=%.6g",
                        s.size(), s.lastValue(), s.min(), s.max()));
            }
        }
        return rb.build();
    }

    public String toMarkdown() {
        StringBuilder sb = new StringBuilder();
        sb.append("# Training Run Comparison\n\n");
        sb.append("| Run | Backend | Final loss | Best loss | Best val acc | Duration |\n");
        sb.append("|---|---|---|---|---|---|\n");
        for (TrainingRun r : runs) {
            Map<String, Double> m = finalMetrics().get(r.runId());
            sb.append("| ").append(r.runId())
              .append(" | ").append(r.environment().backend())
              .append(" | ").append(fmt(m.get("final/train/loss")))
              .append(" | ").append(fmt(m.get("best/train/loss")))
              .append(" | ").append(fmt(m.get("best/val/accuracy")))
              .append(" | ").append(TrainingReportRenderer.formatDuration(r.durationSec()))
              .append(" |\n");
        }
        return sb.toString();
    }

    /** Overlay charts: train/loss and val/accuracy across runs. */
    public List<IPlot> charts() {
        List<IPlot> out = new ArrayList<>();
        IPlot loss = overlay("train/loss", "Train loss across runs", "Epoch", "Loss");
        if (loss != null) out.add(loss);
        IPlot acc = overlay("val/accuracy", "Val accuracy across runs", "Epoch", "Accuracy");
        if (acc != null) out.add(acc);
        IPlot lr = overlay("lr", "Learning rate across runs", "Epoch", "lr");
        if (lr != null) out.add(lr);
        return out;
    }

    /** Convenience: same as {@link #toHtml(Path)} with a string path. */
    public Path toHtml(String dirOrFile) throws IOException {
        return toHtml(Path.of(dirOrFile));
    }

    public Path toHtml(Path dirOrFile) throws IOException {
        Path htmlFile;
        if (dirOrFile != null && dirOrFile.toString().toLowerCase(Locale.ROOT).endsWith(".html")) {
            htmlFile = dirOrFile;
            if (htmlFile.getParent() != null) Files.createDirectories(htmlFile.getParent());
        } else {
            Path dir = dirOrFile != null ? dirOrFile : Path.of("training-comparison");
            Files.createDirectories(dir);
            htmlFile = dir.resolve("comparison.html");
        }
        StringBuilder sb = new StringBuilder();
        sb.append("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"/>");
        sb.append("<title>Training Run Comparison</title><style>\n");
        sb.append("body{font-family:Segoe UI,system-ui,sans-serif;margin:24px;background:#f6f7f9;color:#1a1d21;}\n");
        sb.append("h1{font-size:1.35rem;}\n");
        sb.append("table{border-collapse:collapse;background:#fff;border:1px solid #e2e5ea;margin:16px 0;}\n");
        sb.append("td,th{padding:8px 12px;border-bottom:1px solid #eef0f3;text-align:left;}\n");
        sb.append("th{background:#f0f2f5;}\n");
        sb.append(".chart\boxed{background:#fff;border:1px solid #e2e5ea;border-radius:10px;padding:12px;margin-bottom:16px;}\n");
        sb.append(".chartbox img{max-width:100%;height:auto;}\n");
        sb.append("</style></head><body>\n");
        sb.append("<h1>Training Run Comparison</h1>\n");
        sb.append("<table><tr><th>Run</th><th>Backend</th><th>Final loss</th><th>Best loss</th><th>Best val acc</th><th>Duration</th></tr>\n");
        for (TrainingRun r : runs) {
            Map<String, Double> m = finalMetrics().get(r.runId());
            sb.append("<tr><td>").append(escape(r.runId()))
              .append("</td><td>").append(escape(r.environment().backend()))
              .append("</td><td>").append(fmt(m.get("final/train/loss")))
              .append("</td><td>").append(fmt(m.get("best/train/loss")))
              .append("</td><td>").append(fmt(m.get("best/val/accuracy")))
              .append("</td><td>").append(escape(TrainingReportRenderer.formatDuration(r.durationSec())))
              .append("</td></tr>\n");
        }
        sb.append("</table>\n");
        for (IPlot p : charts()) {
            try {
                String b64 = p.toBase64Svg();
                if (b64 != null && !b64.isBlank()) {
                    sb.append("<div class=\"chartbox\"><img alt=\"compare\" src=\"data:image/svg+xml;base64,")
                      .append(b64).append("\"/></div>\n");
                }
            } catch (Throwable ignored) { }
        }
        sb.append("</body></html>\n");
        Files.writeString(htmlFile, sb.toString(), StandardCharsets.UTF_8);
        return htmlFile;
    }

    /** Distinct line styles so multi-run overlays are visually separable (legend via subtitle). */
    private static final String[] LINE_STYLES = {"b-", "r--", "g-.", "m:", "c-", "y--", "k-."};

    private IPlot overlay(String seriesName, String title, String x, String y) {
        List<double[][]> series = new ArrayList<>();
        List<String> labels = new ArrayList<>();
        List<String> styles = new ArrayList<>();
        for (TrainingRun r : runs) {
            MetricSeries s = r.history().find(seriesName).orElse(null);
            if (s != null && s.size() > 0) {
                series.add(s.downsampled(2000));
                labels.add(r.runId());
                styles.add(LINE_STYLES[labels.size() - 1 < LINE_STYLES.length
                        ? labels.size() - 1 : LINE_STYLES.length - 1]);
            }
        }
        if (series.isEmpty()) return null;
        IPlot p = Plots.of(760, 380);
        for (int i = 0; i < series.size(); i++) {
            double[][] d = series.get(i);
            // styleString: color+dash so each run is distinguishable; ids listed in subtitle
            p.line(Linalg.vector(d[0]), Linalg.vector(d[1]), styles.get(i));
        }
        // Subtitle acts as legend text: runId → line style
        StringBuilder sub = new StringBuilder();
        for (int i = 0; i < labels.size(); i++) {
            if (i > 0) sub.append("  ");
            sub.append(styles.get(i)).append("=").append(labels.get(i));
        }
        p.title(title, sub.toString());
        p.xlabel(x);
        p.ylabel(y);
        return p;
    }

    private static String fmt(Double v) {
        if (v == null || Double.isNaN(v)) return "—";
        return String.format(Locale.ROOT, "%.6g", v);
    }

    private static String escape(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
