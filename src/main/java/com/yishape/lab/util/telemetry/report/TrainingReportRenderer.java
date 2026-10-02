package com.yishape.lab.util.telemetry.report;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.util.ReportBuilder;
import com.yishape.lab.util.telemetry.MetricSeries;
import com.yishape.lab.util.telemetry.MetricStore;
import com.yishape.lab.util.telemetry.RunConfig;
import com.yishape.lab.util.telemetry.RunEnvironment;
import com.yishape.lab.util.telemetry.TrainingRun;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Terminal / Markdown / HTML presentation for {@link TrainingRun}.
 * Uses {@link ReportBuilder} and {@link Plots} (SVG default backend).
 */
public final class TrainingReportRenderer {

    private TrainingReportRenderer() {}

    public static String toReport(TrainingRun run) {
        if (run == null) return "TrainingRun{null}";
        ReportBuilder rb = new ReportBuilder(run.title() + "  [" + run.runId() + "]");
        rb.kv("Status", run.status());
        rb.kv("Duration", formatDuration(run.durationSec()));
        rb.kv("Backend", run.environment().backend());
        rb.kv("Device", run.environment().deviceName());
        if (!run.environment().precision().isBlank()) {
            rb.kv("Precision", run.environment().precision());
        }

        MetricStore h = run.history();
        Double trainLoss = last(h, "train/loss");
        Double valLoss = last(h, "val/loss");
        Double valAcc = last(h, "val/accuracy");
        Double lr = last(h, "lr");
        Integer epochs = run.config().epochs() > 0 ? run.config().epochs() : null;
        MetricSeries lossSeries = h.find("train/loss").orElse(null);
        int epochsRun = lossSeries != null ? lossSeries.size() : 0;

        rb.blank();
        rb.h2("Summary");
        rb.kv("Epochs run", epochsRun);
        if (epochs != null) rb.kv("Epochs configured", epochs);
        if (trainLoss != null && !Double.isNaN(trainLoss)) {
            rb.kv("Final train loss", String.format(Locale.ROOT, "%.6f", trainLoss));
        }
        if (lossSeries != null && lossSeries.size() > 0) {
            rb.kv("Best train loss", String.format(Locale.ROOT, "%.6f", lossSeries.min()));
        }
        if (valAcc != null && !Double.isNaN(valAcc)) {
            double best = h.find("val/accuracy").map(MetricSeries::max).orElse(valAcc);
            rb.kv("Best val accuracy", String.format(Locale.ROOT, "%.4f", best));
        }
        if (valLoss != null && !Double.isNaN(valLoss)) {
            rb.kv("Final val loss", String.format(Locale.ROOT, "%.6f", valLoss));
        }
        if (lr != null && !Double.isNaN(lr)) {
            rb.kv("Last lr", String.format(Locale.ROOT, "%.6g", lr));
        }
        for (Map.Entry<String, Double> e : run.summaryMetrics().entrySet()) {
            if (e.getValue() == null || Double.isNaN(e.getValue())) continue;
            if (e.getKey().startsWith("final/") || e.getKey().startsWith("best/")
                    || e.getKey().equals("gpu") || e.getKey().equals("epochsRun")) {
                if ("gpu".equals(e.getKey())) {
                    rb.kv("Used GPU", e.getValue() != 0);
                } else if ("epochsRun".equals(e.getKey())) {
                    // already shown
                } else {
                    rb.kv(e.getKey(), String.format(Locale.ROOT, "%.6f", e.getValue()));
                }
            }
        }

        rb.blank();
        rb.h2("Configuration");
        RunConfig cfg = run.config();
        if (!cfg.optimizer().isBlank()) rb.kv("Optimizer", cfg.optimizer());
        if (!Double.isNaN(cfg.learningRate())) {
            rb.kv("Learning rate", String.format(Locale.ROOT, "%.6g", cfg.learningRate()));
        }
        if (!Double.isNaN(cfg.weightDecay())) {
            rb.kv("Weight decay", String.format(Locale.ROOT, "%.6g", cfg.weightDecay()));
        }
        if (cfg.batchSize() > 0) rb.kv("Batch size", cfg.batchSize());
        if (!cfg.loss().isBlank()) rb.kv("Loss", cfg.loss());
        for (Map.Entry<String, String> e : cfg.extra().entrySet()) {
            if ("error".equals(e.getKey())) continue;
            rb.kv(e.getKey(), e.getValue());
        }

        rb.blank();
        rb.h2("Series");
        for (String name : h.names()) {
            MetricSeries s = h.series(name);
            rb.kv(name, String.format(Locale.ROOT, "n=%d last=%.6g min=%.6g max=%.6g",
                    s.size(), s.lastValue(), s.min(), s.max()));
        }
        return rb.build();
    }

    public static String toBrief(TrainingRun run) {
        if (run == null) return "run=null";
        Double train = last(run.history(), "train/loss");
        Double valAcc = last(run.history(), "val/accuracy");
        String lossPart = train == null || Double.isNaN(train)
                ? "" : String.format(Locale.ROOT, " loss=%.4f", train);
        String accPart = valAcc == null || Double.isNaN(valAcc)
                ? "" : String.format(Locale.ROOT, " val_acc=%.4f", valAcc);
        return String.format(Locale.ROOT, "%s %s %s%s%s %s",
                run.status(), run.environment().backend(),
                formatDuration(run.durationSec()), lossPart, accPart, run.runId());
    }

    public static String toMarkdown(TrainingRun run) {
        if (run == null) return "# Training Run\n\n(null)\n";
        StringBuilder sb = new StringBuilder();
        sb.append("# ").append(run.title()).append(" (").append(run.runId()).append(")\n\n");
        sb.append("| Field | Value |\n|---|---|\n");
        sb.append("| Status | ").append(run.status()).append(" |\n");
        sb.append("| Duration | ").append(formatDuration(run.durationSec())).append(" |\n");
        sb.append("| Backend | ").append(run.environment().backend()).append(" |\n");
        sb.append("| Device | ").append(run.environment().deviceName()).append(" |\n");
        MetricSeries loss = run.history().find("train/loss").orElse(null);
        if (loss != null && loss.size() > 0) {
            sb.append("| Final train loss | ").append(fmt6(loss.lastValue())).append(" |\n");
            sb.append("| Best train loss | ").append(fmt6(loss.min())).append(" |\n");
        }
        Double valAcc = last(run.history(), "val/accuracy");
        if (valAcc != null && !Double.isNaN(valAcc)) {
            sb.append("| Best val accuracy | ").append(String.format(Locale.ROOT, "%.4f",
                    run.history().find("val/accuracy").map(MetricSeries::max).orElse(valAcc))).append(" |\n");
        }
        sb.append("\n## Configuration\n\n");
        for (Map.Entry<String, String> e : run.config().toMap().entrySet()) {
            sb.append("- **").append(e.getKey()).append("**: ").append(e.getValue()).append('\n');
        }
        sb.append("\n## Series\n\n");
        for (String name : run.history().names()) {
            MetricSeries s = run.history().series(name);
            sb.append("- `").append(name).append("`: n=").append(s.size())
              .append(" last=").append(fmt6(s.lastValue())).append('\n');
        }
        return sb.toString();
    }

    /**
     * Build line charts for known series. Empty list when no data.
     */
    public static List<IPlot> charts(TrainingRun run) {
        List<IPlot> out = new ArrayList<>();
        if (run == null) return out;
        MetricStore h = run.history();

        IPlot loss = lineChart(h, "train/loss", "val/loss",
                "Train vs val loss", "Epoch", "Loss");
        if (loss != null) out.add(loss);

        IPlot acc = singleLine(h, "val/accuracy", "Val accuracy", "Epoch", "Accuracy");
        if (acc != null) out.add(acc);

        IPlot lr = singleLine(h, "lr", "Learning rate schedule", "Epoch", "lr");
        if (lr != null) out.add(lr);

        IPlot thr = singleLine(h, "throughput/samples", "Throughput", "Epoch", "samples/sec");
        if (thr != null) out.add(thr);
        return out;
    }

    /**
     * Write a self-contained HTML dashboard: KPI cards + summary table + SVG charts.
     *
     * @param dirOrFile target directory (report.html inside) or explicit .html file
     * @return path to the HTML file written
     */
    public static Path toHtml(TrainingRun run, Path dirOrFile) throws IOException {
        if (run == null) throw new IllegalArgumentException("run == null");
        Path htmlFile;
        if (dirOrFile != null && dirOrFile.toString().toLowerCase(Locale.ROOT).endsWith(".html")) {
            htmlFile = dirOrFile;
            if (htmlFile.getParent() != null) Files.createDirectories(htmlFile.getParent());
        } else {
            Path dir = dirOrFile != null ? dirOrFile : Path.of("training-report");
            Files.createDirectories(dir);
            htmlFile = dir.resolve("report.html");
        }

        List<IPlot> plots = charts(run);
        List<String> svgBlocks = new ArrayList<>();
        List<String> titles = new ArrayList<>();
        for (IPlot p : plots) {
            try {
                String b64 = p.toBase64Svg();
                if (b64 != null && !b64.isBlank()) {
                    svgBlocks.add("<img alt=\"chart\" src=\"data:image/svg+xml;base64," + b64 + "\" style=\"max-width:100%;height:auto\"/>");
                    titles.add("chart" + (titles.size() + 1));
                }
            } catch (Throwable ignored) {
                // chart backend may throw on empty series — skip
            }
        }

        StringBuilder sb = new StringBuilder();
        sb.append("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"/>");
        sb.append("<title>").append(escape(run.title())).append(" — ").append(escape(run.runId())).append("</title>");
        sb.append("<style>\n");
        sb.append("body{font-family:Segoe UI,system-ui,sans-serif;margin:24px;background:#f6f7f9;color:#1a1d21;}\n");
        sb.append("h1{font-size:1.4rem;margin:0 0 4px;}\n");
        sb.append(".sub{color:#5c6570;margin-bottom:16px;}\n");
        sb.append(".cards{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:20px;}\n");
        sb.append(".card{background:#fff;border:1px solid #e2e5ea;border-radius:10px;padding:12px 16px;min-width:140px;}\n");
        sb.append(".card .k{font-size:.75rem;color:#5c6570;text-transform:uppercase;letter-spacing:.04em;}\n");
        sb.append(".card .v{font-size:1.25rem;font-weight:600;margin-top:4px;}\n");
        sb.append("table{border-collapse:collapse;background:#fff;border:1px solid #e2e5ea;border-radius:8px;overflow:hidden;margin-bottom:20px;}\n");
        sb.append("td,th{padding:8px 12px;border-bottom:1px solid #eef0f3;text-align:left;font-size:.9rem;}\n");
        sb.append("th{background:#f0f2f5;font-weight:600;}\n");
        sb.append(".chartbox{background:#fff;border:1px solid #e2e5ea;border-radius:10px;padding:12px;margin-bottom:16px;}\n");
        sb.append(".chartbox svg{max-width:100%;height:auto;display:block;}\n");
        sb.append("footer{color:#8a919a;font-size:.8rem;margin-top:24px;}\n");
        sb.append("</style></head><body>\n");

        sb.append("<h1>").append(escape(run.title())).append("</h1>\n");
        sb.append("<div class=\"sub\">run ").append(escape(run.runId()))
          .append(" · generated ").append(escape(java.time.Instant.now().toString())).append("</div>\n");

        sb.append("<div class=\"cards\">\n");
        card(sb, "Status", run.status());
        card(sb, "Duration", formatDuration(run.durationSec()));
        card(sb, "Backend", run.environment().backend());
        card(sb, "Device", run.environment().deviceName());
        MetricSeries loss = run.history().find("train/loss").orElse(null);
        if (loss != null && loss.size() > 0) {
            card(sb, "Final loss", fmt6(loss.lastValue()));
            card(sb, "Best loss", fmt6(loss.min()));
        }
        Double valAcc = last(run.history(), "val/accuracy");
        if (valAcc != null && !Double.isNaN(valAcc)) {
            card(sb, "Best val acc", String.format(Locale.ROOT, "%.4f",
                    run.history().find("val/accuracy").map(MetricSeries::max).orElse(valAcc)));
        }
        sb.append("</div>\n");

        sb.append("<table>\n<tr><th>Field</th><th>Value</th></tr>\n");
        row(sb, "Status", run.status());
        row(sb, "Backend", run.environment().backend());
        row(sb, "Device", run.environment().deviceName());
        row(sb, "Precision", run.environment().precision());
        row(sb, "Duration", formatDuration(run.durationSec()));
        for (Map.Entry<String, String> e : run.config().toMap().entrySet()) {
            row(sb, e.getKey(), e.getValue());
        }
        for (String name : run.history().names()) {
            MetricSeries s = run.history().series(name);
            row(sb, name, "n=" + s.size() + " last=" + fmt6(s.lastValue()));
        }
        sb.append("</table>\n");

        for (int i = 0; i < svgBlocks.size(); i++) {
            sb.append("<div class=\"chartbox\"><div class=\"k\">").append(escape(titles.get(i)))
              .append("</div>").append(svgBlocks.get(i)).append("</div>\n");
        }

        sb.append("<footer>YiShape training report · status doc: design-training-ux-unified</footer>\n");
        sb.append("</body></html>\n");
        Files.writeString(htmlFile, sb.toString(), StandardCharsets.UTF_8);
        return htmlFile;
    }

    // ---- helpers ----

    private static void card(StringBuilder sb, String k, String v) {
        sb.append("<div class=\"card\"><div class=\"k\">").append(escape(k))
          .append("</div><div class=\"v\">").append(escape(v)).append("</div></div>\n");
    }

    private static void row(StringBuilder sb, String k, String v) {
        sb.append("<tr><td>").append(escape(k)).append("</td><td>").append(escape(v)).append("</td></tr>\n");
    }

    private static String escape(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }

    private static Double last(MetricStore h, String name) {
        return h.find(name).map(MetricSeries::lastValue).orElse(null);
    }

    private static IPlot lineChart(MetricStore h, String a, String b, String title, String x, String y) {
        MetricSeries sa = h.find(a).orElse(null);
        MetricSeries sb = h.find(b).orElse(null);
        if (sa == null || sa.size() == 0) return null;
        IPlot p = Plots.of(720, 360);
        double[][] da = sa.downsampled(2000);
        p.line(Linalg.vector(da[0]), Linalg.vector(da[1]));
        if (sb != null && sb.size() > 0) {
            double[][] db = sb.downsampled(2000);
            p.line(Linalg.vector(db[0]), Linalg.vector(db[1]));
        }
        p.title(title, sb != null && sb.size() > 0 ? a + " / " + b : a);
        p.xlabel(x);
        p.ylabel(y);
        return p;
    }

    private static IPlot singleLine(MetricStore h, String name, String title, String x, String y) {
        MetricSeries s = h.find(name).orElse(null);
        if (s == null || s.size() == 0) return null;
        double[][] d = s.downsampled(2000);
        IPlot p = Plots.of(720, 320);
        p.line(Linalg.vector(d[0]), Linalg.vector(d[1]));
        p.title(title, name);
        p.xlabel(x);
        p.ylabel(y);
        return p;
    }

    private static String fmt6(double v) {
        return Double.isNaN(v) || Double.isInfinite(v) ? "NaN" : String.format(Locale.ROOT, "%.6g", v);
    }

    static String formatDuration(double sec) {
        if (Double.isNaN(sec) || sec < 0) return "n/a";
        if (sec < 60) return String.format(Locale.ROOT, "%.1fs", sec);
        int m = (int) (sec / 60);
        double s = sec - m * 60;
        if (m < 60) return String.format(Locale.ROOT, "%dm %.1fs", m, s);
        int h = m / 60;
        m = m % 60;
        return String.format(Locale.ROOT, "%dh %dm", h, m);
    }
}
