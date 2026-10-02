package com.yishape.lab.util.telemetry;

import com.yishape.lab.util.telemetry.report.TrainingReportRenderer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class TrainingTelemetryTest {

    @Test
    void metricSeriesStats() {
        var s = new MetricSeries("train/loss");
        s.add(MetricEvent.ofEpoch(0, "train/loss", 1.0));
        s.add(MetricEvent.ofEpoch(1, "train/loss", 0.5));
        s.add(MetricEvent.ofEpoch(2, "train/loss", 0.25));
        assertEquals(3, s.size());
        assertEquals(0.25, s.lastValue(), 1e-12);
        assertEquals(1.0, s.max(), 1e-12);
        assertEquals(0.25, s.min(), 1e-12);
        assertEquals((1.0 + 0.5 + 0.25) / 3.0, s.mean(), 1e-12);
        assertArrayEquals(new double[]{0, 1, 2}, s.xs());
    }

    @Test
    void metricStoreAddAndLastValues() {
        var store = new MetricStore();
        store.add(MetricEvent.ofEpoch(0, "train/loss", 2.0));
        store.add(MetricEvent.ofEpoch(1, "train/loss", 1.0));
        store.add(MetricEvent.ofEpoch(0, "val/accuracy", 0.8));
        assertTrue(store.names().contains("train/loss"));
        assertTrue(store.namesWithPrefix("val/").contains("val/accuracy"));
        assertEquals(1.0, store.lastValues().get("train/loss"), 1e-12);
        assertEquals(0.8, store.lastValues().get("val/accuracy"), 1e-12);
    }

    @Test
    void trainingRunReportContainsKeyFields() {
        var run = new TrainingRun("test42");
        run.title("Unit Test Run");
        run.config().optimizer("AdamW").learningRate(0.001).batchSize(32).epochs(3).loss("CrossEntropy");
        run.environment().backend("CPU").deviceName("CPU");
        run.history().add(MetricEvent.ofEpoch(0, "train/loss", 1.2));
        run.history().add(MetricEvent.ofEpoch(1, "train/loss", 0.4));
        run.history().add(MetricEvent.ofEpoch(1, "val/accuracy", 0.9));
        run.putSummary("final/train/loss", 0.4);
        run.markCompleted();

        String report = run.toReport();
        assertTrue(report.contains("Unit Test Run"), report);
        assertTrue(report.contains("test42"), report);
        assertTrue(report.contains("AdamW"), report);
        assertTrue(report.contains("train/loss"), report);
        assertTrue(report.contains("val/accuracy"), report);
        assertTrue(report.contains("completed"), report);

        String brief = TrainingReportRenderer.toBrief(run);
        assertTrue(brief.contains("completed"), brief);
        assertTrue(brief.contains("CPU"), brief);

        String md = TrainingReportRenderer.toMarkdown(run);
        assertTrue(md.contains("# Unit Test Run"), md);
        assertTrue(md.contains("AdamW"), md);
    }

    @Test
    void chartsProducePlotsWhenSeriesPresent() {
        var run = new TrainingRun();
        for (int e = 0; e < 5; e++) {
            run.history().add(MetricEvent.ofEpoch(e, "train/loss", 1.0 / (e + 1)));
            run.history().add(MetricEvent.ofEpoch(e, "lr", 0.001 * Math.pow(0.9, e)));
        }
        var plots = TrainingReportRenderer.charts(run);
        assertFalse(plots.isEmpty());
    }

    @Test
    void htmlDashboardWritten(@TempDir Path tmp) throws Exception {
        var run = new TrainingRun("html1");
        run.title("HTML Dashboard Test");
        run.config().optimizer("SGD").learningRate(0.01).epochs(2);
        for (int e = 0; e < 2; e++) {
            run.history().add(MetricEvent.ofEpoch(e, "train/loss", 0.5 - e * 0.1));
        }
        run.markCompleted();
        Path html = TrainingReportRenderer.toHtml(run, tmp);
        assertTrue(Files.exists(html));
        String text = Files.readString(html);
        assertTrue(text.contains("<html"), text.substring(0, Math.min(200, text.length())));
        assertTrue(text.contains("train/loss"), "series name in dashboard");
        assertTrue(text.contains("HTML Dashboard Test"));
    }

    @Test
    void emptyRunDoesNotThrow() {
        var run = new TrainingRun();
        assertDoesNotThrow(run::toReport);
        assertDoesNotThrow(() -> TrainingReportRenderer.toBrief(run));
        assertDoesNotThrow(() -> TrainingReportRenderer.toMarkdown(run));
        assertDoesNotThrow(() -> TrainingReportRenderer.charts(run));
    }
}
