package com.yishape.lab.util.telemetry.export;

import com.yishape.lab.util.telemetry.MetricEvent;
import com.yishape.lab.util.telemetry.MetricSeries;
import com.yishape.lab.util.telemetry.TrainingRun;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Minimal TensorBoard event-file exporter (scalar summaries only).
 *
 * <p>Writes TFRecord-framed {@code Event} protobuf messages with
 * {@code Summary.value.simple_value} scalars — readable by TensorBoard's
 * standard event-file plugin. No external protobuf dependency: fields are
 * hand-encoded per the wire format.</p>
 *
 * <p><b>Scope:</b> scalars ({@code train/loss}, {@code val/*}, {@code lr}, …).
 * Histograms/images/hparams are not emitted; use plot HTML export for richer
 * visuals. Framing is cross-checked in tests by an independent decoder
 * ({@code TensorBoardEventDecoder}).</p>
 *
 * <p>Usage:
 * <pre>{@code
 * Path dir = TensorBoardExporter.export(run, Path.of("runs/logdir"));
 * // tensorboard --logdir runs/logdir
 * }</pre>
 */
public final class TensorBoardExporter {

    private TensorBoardExporter() {}

    /**
     * Export all scalar series of {@code run} into a TensorBoard logdir.
     *
     * @param run    training run
     * @param logdir TensorBoard logdir (created if missing); events go in a run subdirectory
     * @return path of the written events file
     */
    public static Path export(TrainingRun run, Path logdir) throws IOException {
        if (run == null) throw new IllegalArgumentException("run == null");
        if (logdir == null) throw new IllegalArgumentException("logdir == null");
        Path runDir = logdir.resolve(sanitize(run.runId()));
        Files.createDirectories(runDir);
        return exportToDirectory(run, runDir);
    }

    /**
     * Export into an existing directory (file name chosen automatically).
     */
    public static Path exportToDirectory(TrainingRun run, Path dir) throws IOException {
        if (run == null) throw new IllegalArgumentException("run == null");
        Files.createDirectories(dir);
        String name = String.format(Locale.ROOT, "events.out.tfevents.%d.%s.%d",
                System.currentTimeMillis() / 1000L,
                sanitize(host()),
                ProcessHandle.current().pid());
        Path file = dir.resolve(name);
        try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(file))) {
            writeAllScalars(run, out);
        }
        return file;
    }

    /** Write every series as scalar summaries. */
    static void writeAllScalars(TrainingRun run, OutputStream out) throws IOException {
        // File-level metadata event (empty summary) — optional but conventional
        out.write(tfRecord(encodeEventMeta(System.currentTimeMillis() / 1000.0)));
        for (String seriesName : run.history().names()) {
            MetricSeries s = run.history().series(seriesName);
            List<MetricEvent> events = s.snapshot();
            for (MetricEvent e : events) {
                if (Double.isNaN(e.value()) || Double.isInfinite(e.value())) continue;
                long step = e.epoch() >= 0 ? e.epoch() : e.step();
                double wall = e.timestampMs() > 0 ? e.timestampMs() / 1000.0 : System.currentTimeMillis() / 1000.0;
                out.write(tfRecord(encodeScalarEvent(seriesName, (float) e.value(), step, wall)));
            }
        }
    }

    // ---- protobuf / TFRecord encoding ----

    static byte[] tfRecord(byte[] payload) {
        byte[] len = longLe(payload.length & 0xFFFFFFFFL);
        byte[] crcLen = crc32cMasked(len);
        byte[] crcData = crc32cMasked(payload);
        byte[] out = new byte[8 + 4 + payload.length + 4];
        System.arraycopy(len, 0, out, 0, 8);
        System.arraycopy(crcLen, 0, out, 8, 4);
        System.arraycopy(payload, 0, out, 12, payload.length);
        System.arraycopy(crcData, 0, out, 12 + payload.length, 4);
        return out;
    }

    public static byte[] encodeScalarEvent(String tag, float value, long step, double wallTimeSec) {
        // Event { wall_time=1 (double), step=2 (varint), summary=5 (Summary) }
        byte[] summary = encodeSummary(tag, value);
        byte[] stepBytes = varint(step);
        int len = 1 + 8 + 1 + stepBytes.length + 1 + varintLen(summary.length) + summary.length;
        byte[] ev = new byte[len];
        int p = 0;
        ev[p++] = 0x09; // field 1, fixed64
        System.arraycopy(doubleLe(wallTimeSec), 0, ev, p, 8);
        p += 8;
        ev[p++] = 0x10; // field 2, varint
        System.arraycopy(stepBytes, 0, ev, p, stepBytes.length);
        p += stepBytes.length;
        ev[p++] = 0x2A; // field 5, length-delimited Summary
        p += writeVarintLen(ev, p, summary.length);
        System.arraycopy(summary, 0, ev, p, summary.length);
        return ev;
    }

    static byte[] encodeEventMeta(double wallTimeSec) {
        byte[] ev = new byte[9];
        ev[0] = 0x09;
        System.arraycopy(doubleLe(wallTimeSec), 0, ev, 1, 8);
        return ev;
    }

    /** Summary { value = 1 (Value) } ; Value { tag=1 string, simple_value=2 float }. */
    static byte[] encodeSummary(String tag, float value) {
        byte[] tagBytes = tag.getBytes(StandardCharsets.UTF_8);
        // Value message
        int valueLen = 1 + varintLen(tagBytes.length) + tagBytes.length + 1 + 4;
        byte[] valueMsg = new byte[valueLen];
        int p = 0;
        valueMsg[p++] = 0x0A; // field 1 string
        p += writeVarintLen(valueMsg, p, tagBytes.length);
        System.arraycopy(tagBytes, 0, valueMsg, p, tagBytes.length);
        p += tagBytes.length;
        valueMsg[p++] = 0x15; // field 2 float (wire type 5)
        System.arraycopy(floatLe(value), 0, valueMsg, p, 4);
        // Summary message
        int sumLen = 1 + varintLen(valueMsg.length) + valueMsg.length;
        byte[] sum = new byte[sumLen];
        sum[0] = 0x0A; // field 1 Value
        int q = 1;
        q += writeVarintLen(sum, q, valueMsg.length);
        System.arraycopy(valueMsg, 0, sum, q, valueMsg.length);
        return sum;
    }

    static byte[] doubleLe(double v) {
        long bits = Double.doubleToLongBits(v);
        byte[] b = new byte[8];
        for (int i = 0; i < 8; i++) b[i] = (byte) ((bits >>> (8 * i)) & 0xFF);
        return b;
    }

    static byte[] floatLe(float v) {
        int bits = Float.floatToIntBits(v);
        return new byte[]{(byte) bits, (byte) (bits >>> 8), (byte) (bits >>> 16), (byte) (bits >>> 24)};
    }

    static byte[] longLe(long v) {
        byte[] b = new byte[8];
        for (int i = 0; i < 8; i++) b[i] = (byte) ((v >>> (8 * i)) & 0xFF);
        return b;
    }

    static byte[] varint(long v) {
        byte[] tmp = new byte[10];
        int n = 0;
        while ((v & ~0x7FL) != 0) {
            tmp[n++] = (byte) ((v & 0x7F) | 0x80);
            v >>>= 7;
        }
        tmp[n++] = (byte) v;
        byte[] out = new byte[n];
        System.arraycopy(tmp, 0, out, 0, n);
        return out;
    }

    static int varintLen(long v) {
        return varint(v).length;
    }

    static int writeVarintLen(byte[] dest, int pos, int value) {
        byte[] v = varint(value);
        System.arraycopy(v, 0, dest, pos, v.length);
        return v.length;
    }

    /** CRC32C (Castagnoli) with TensorBoard mask — raw int form for tests. */
    public static int crc32cMaskedInt(byte[] data) {
        int crc = crc32c(data);
        return ((crc >>> 15) | (crc << 17)) + 0xa282ead8;
    }

    /** CRC32C (Castagnoli) with TensorBoard mask. */
    static byte[] crc32cMasked(byte[] data) {
        int masked = crc32cMaskedInt(data);
        return new byte[]{
                (byte) masked, (byte) (masked >>> 8),
                (byte) (masked >>> 16), (byte) (masked >>> 24)
        };
    }

    private static final int[] CRC_TABLE = buildTable();

    private static int[] buildTable() {
        int[] t = new int[256];
        for (int n = 0; n < 256; n++) {
            int c = n;
            for (int k = 0; k < 8; k++) {
                c = (c & 1) != 0 ? (0x82F63B78 ^ (c >>> 1)) : (c >>> 1);
            }
            t[n] = c;
        }
        return t;
    }

    public static int crc32c(byte[] data) {
        int crc = 0xFFFFFFFF;
        for (byte b : data) {
            crc = CRC_TABLE[(crc ^ (b & 0xFF)) & 0xFF] ^ (crc >>> 8);
        }
        return crc ^ 0xFFFFFFFF;
    }

    private static String sanitize(String s) {
        if (s == null || s.isBlank()) return "run";
        return s.replaceAll("[^A-Za-z0-9._-]", "_");
    }

    private static String host() {
        try {
            return java.net.InetAddress.getLocalHost().getHostName();
        } catch (Exception e) {
            return "host";
        }
    }
}
