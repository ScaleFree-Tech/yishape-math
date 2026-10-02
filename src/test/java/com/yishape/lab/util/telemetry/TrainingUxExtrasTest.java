package com.yishape.lab.util.telemetry;

import com.yishape.lab.util.telemetry.export.TensorBoardExporter;
import com.yishape.lab.util.telemetry.export.TensorBoardEventDecoder;
import com.yishape.lab.util.telemetry.report.TrainingRunComparison;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TrainingUxExtrasTest {

    private static TrainingRun sampleRun(String id, double baseLoss) {
        var run = new TrainingRun(id);
        run.title("Run " + id);
        run.config().optimizer("AdamW").learningRate(0.001).epochs(4);
        run.environment().backend("CPU").deviceName("CPU");
        for (int e = 0; e < 4; e++) {
            run.history().add(MetricEvent.ofEpoch(e, "train/loss", baseLoss * Math.pow(0.7, e)));
            run.history().add(MetricEvent.ofEpoch(e, "val/accuracy", 0.5 + 0.1 * e));
            run.history().add(MetricEvent.ofEpoch(e, "lr", 0.001 * Math.pow(0.9, e)));
        }
        run.markCompleted();
        return run;
    }

    @Test
    void tensorBoardExportWritesEventFile(@TempDir Path tmp) throws Exception {
        var run = sampleRun("tb1", 1.0);
        Path events = run.saveTensorBoard(tmp);
        assertTrue(Files.exists(events));
        assertTrue(events.getFileName().toString().startsWith("events.out.tfevents."),
                events.toString());
        byte[] bytes = Files.readAllBytes(events);
        assertTrue(bytes.length > 32, "event file should contain records, len=" + bytes.length);
        long len = 0;
        for (int i = 7; i >= 0; i--) {
            len = (len << 8) | (bytes[i] & 0xFF);
        }
        assertTrue(len > 0 && len < 10_000, "first record length=" + len);
    }

    @Test
    void tensorBoardEventsDecodeIndependently(@TempDir Path tmp) throws Exception {
        // LOOP10 fix: cross-validate protobuf framing with an independent decoder
        var run = sampleRun("tb-deep", 1.0);
        Path events = run.saveTensorBoard(tmp);
        var decoded = TensorBoardEventDecoder.decodeScalars(events);
        assertFalse(decoded.isEmpty(), "decoder found no scalar events");

        boolean sawLoss = false, sawAcc = false, sawLr = false;
        for (var d : decoded) {
            if ("train/loss".equals(d.tag())) {
                sawLoss = true;
                // first epoch loss should be ~baseLoss 1.0
                if (d.step() == 0) {
                    assertEquals(1.0f, d.value(), 1e-5f);
                }
            } else if ("val/accuracy".equals(d.tag())) {
                sawAcc = true;
            } else if ("lr".equals(d.tag())) {
                sawLr = true;
            }
        }
        assertTrue(sawLoss, "decoded tags missing train/loss: " + decoded);
        assertTrue(sawAcc, "decoded tags missing val/accuracy");
        assertTrue(sawLr, "decoded tags missing lr");

        // CRC framing on first full record in file
        byte[] all = Files.readAllBytes(events);
        long recLen = 0;
        for (int i = 7; i >= 0; i--) recLen = (recLen << 8) | (all[i] & 0xFF);
        byte[] first = new byte[(int) (16 + recLen)];
        System.arraycopy(all, 0, first, 0, first.length);
        assertTrue(TensorBoardEventDecoder.tfRecordCrcOk(first), "TFRecord CRC mismatch");
    }

    @Test
    void tensorBoardExporterEncodesScalars() {
        byte[] ev = TensorBoardExporter.encodeScalarEvent("train/loss", 0.5f, 3, 1700000000.0);
        assertTrue(ev.length > 10);
        // contains tag bytes
        String asText = new String(ev, java.nio.charset.StandardCharsets.ISO_8859_1);
        assertTrue(asText.contains("train/loss"));
        int crc = TensorBoardExporter.crc32c(new byte[]{1, 2, 3});
        assertNotEquals(0, crc);
    }

    @Test
    void multiRunComparisonReportAndHtml(@TempDir Path tmp) throws Exception {
        var r1 = sampleRun("exp-a", 1.2);
        var r2 = sampleRun("exp-b", 0.8);
        var cmp = TrainingRunComparison.of(List.of(r1, r2));
        assertEquals(2, cmp.size());

        String report = cmp.toReport();
        assertTrue(report.contains("exp-a"), report);
        assertTrue(report.contains("exp-b"), report);
        assertTrue(report.contains("Comparison"), report);

        String md = cmp.toMarkdown();
        assertTrue(md.contains("| exp-a |"), md);
        assertFalse(cmp.charts().isEmpty());

        Path html = cmp.toHtml(tmp.resolve("cmp"));
        assertTrue(Files.exists(html));
        Path htmlStr = cmp.toHtml(tmp.resolve("cmp-str").toString());
        assertTrue(Files.exists(htmlStr));
        String text = Files.readString(html);
        assertTrue(text.contains("exp-a"));
        assertTrue(text.contains("Training Run Comparison"));

        var metrics = cmp.finalMetrics();
        assertTrue(metrics.containsKey("exp-a"));
        assertTrue(metrics.get("exp-b").containsKey("final/train/loss"));
    }

    @Test
    void jsonlExport(@TempDir Path tmp) throws Exception {
        var run = sampleRun("j1", 1.0);
        Path jsonl = tmp.resolve("metrics.jsonl");
        run.saveJsonl(jsonl);
        assertTrue(Files.exists(jsonl));
        List<String> lines = Files.readAllLines(jsonl);
        assertFalse(lines.isEmpty());
        assertTrue(lines.get(0).contains("train/loss"));
        assertTrue(lines.get(0).contains("\"run\":\"j1\""));
    }
}
