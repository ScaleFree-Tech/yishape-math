package com.yishape.lab.util.telemetry.export;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Independent TFRecord + minimal Event/Summary protobuf decoder used ONLY by tests
 * to cross-validate {@link TensorBoardExporter} without a TensorBoard install.
 */
public final class TensorBoardEventDecoder {

    public record DecodedScalar(String tag, float value, long step) {}

    private TensorBoardEventDecoder() {}

    public static List<DecodedScalar> decodeScalars(Path eventsFile) throws IOException {
        byte[] all = Files.readAllBytes(eventsFile);
        List<DecodedScalar> out = new ArrayList<>();
        int pos = 0;
        while (pos + 16 <= all.length) {
            long len = 0;
            for (int i = 7; i >= 0; i--) len = (len << 8) | (all[pos + i] & 0xFF);
            pos += 8;
            pos += 4; // skip len CRC
            if (len < 0 || pos + len + 4 > all.length) break;
            byte[] payload = new byte[(int) len];
            System.arraycopy(all, pos, payload, 0, (int) len);
            pos += (int) len + 4; // data + CRC
            DecodedScalar s = decodeEvent(payload);
            if (s != null) out.add(s);
        }
        return out;
    }

    /** Parse Event; return first scalar summary value or null. */
    static DecodedScalar decodeEvent(byte[] ev) {
        int p = 0;
        double wall = 0;
        long step = 0;
        byte[] summary = null;
        while (p < ev.length) {
            int key = ev[p++] & 0xFF;
            int field = key >>> 3;
            int wire = key & 7;
            if (wire == 1) { // fixed64
                if (field == 1 && p + 8 <= ev.length) {
                    long bits = 0;
                    for (int i = 0; i < 8; i++) bits |= (long) (ev[p + i] & 0xFF) << (8 * i);
                    wall = Double.longBitsToDouble(bits);
                }
                p += 8;
            } else if (wire == 0) { // varint
                long v = 0;
                int shift = 0;
                while (p < ev.length) {
                    int b = ev[p++] & 0xFF;
                    v |= (long) (b & 0x7F) << shift;
                    if ((b & 0x80) == 0) break;
                    shift += 7;
                }
                if (field == 2) step = v;
            } else if (wire == 2) { // len-delim
                int slen = 0;
                int shift = 0;
                while (p < ev.length) {
                    int b = ev[p++] & 0xFF;
                    slen |= (b & 0x7F) << shift;
                    if ((b & 0x80) == 0) break;
                    shift += 7;
                }
                if (p + slen > ev.length) return null;
                if (field == 5) {
                    summary = new byte[slen];
                    System.arraycopy(ev, p, summary, 0, slen);
                }
                p += slen;
            } else {
                return null; // unsupported wire type
            }
        }
        if (summary == null) return null;
        return decodeSummary(summary, step);
    }

    static DecodedScalar decodeSummary(byte[] sum, long step) {
        int p = 0;
        while (p < sum.length) {
            int key = sum[p++] & 0xFF;
            int field = key >>> 3;
            int wire = key & 7;
            if (wire != 2) return null;
            int vlen = 0;
            int shift = 0;
            while (p < sum.length) {
                int b = sum[p++] & 0xFF;
                vlen |= (b & 0x7F) << shift;
                if ((b & 0x80) == 0) break;
                shift += 7;
            }
            if (field == 1 && p + vlen <= sum.length) {
                DecodedScalar s = decodeValue(sum, p, vlen, step);
                if (s != null) return s;
            }
            p += vlen;
        }
        return null;
    }

    static DecodedScalar decodeValue(byte[] val, int off, int len, long step) {
        int p = off;
        int end = off + len;
        String tag = null;
        float value = Float.NaN;
        while (p < end) {
            int key = val[p++] & 0xFF;
            int field = key >>> 3;
            int wire = key & 7;
            if (wire == 2) {
                int tlen = 0;
                int shift = 0;
                while (p < end) {
                    int b = val[p++] & 0xFF;
                    tlen |= (b & 0x7F) << shift;
                    if ((b & 0x80) == 0) break;
                    shift += 7;
                }
                if (field == 1 && p + tlen <= end) {
                    tag = new String(val, p, tlen, StandardCharsets.UTF_8);
                }
                p += tlen;
            } else if (wire == 5) { // fixed32 float
                int bits = (val[p] & 0xFF) | ((val[p + 1] & 0xFF) << 8)
                        | ((val[p + 2] & 0xFF) << 16) | ((val[p + 3] & 0xFF) << 24);
                if (field == 2) value = Float.intBitsToFloat(bits);
                p += 4;
            } else {
                return null;
            }
        }
        if (tag == null || Float.isNaN(value)) return null;
        return new DecodedScalar(tag, value, step);
    }

    /** Verify CRC32C masked framing on a raw TFRecord blob. */
    public static boolean tfRecordCrcOk(byte[] record) {
        if (record.length < 16) return false;
        byte[] lenBytes = new byte[8];
        System.arraycopy(record, 0, lenBytes, 0, 8);
        int crcLen = TensorBoardExporter.crc32cMaskedInt(lenBytes);
        int storedLenCrc = (record[8] & 0xFF) | ((record[9] & 0xFF) << 8)
                | ((record[10] & 0xFF) << 16) | ((record[11] & 0xFF) << 24);
        if (crcLen != storedLenCrc) return false;
        long len = 0;
        for (int i = 7; i >= 0; i--) len = (len << 8) | (lenBytes[i] & 0xFF);
        int total = 8 + 4 + (int) len + 4;
        if (record.length < total) return false;
        byte[] data = new byte[(int) len];
        System.arraycopy(record, 12, data, 0, (int) len);
        int crcData = TensorBoardExporter.crc32cMaskedInt(data);
        int storedDataCrc = (record[12 + (int) len] & 0xFF)
                | ((record[13 + (int) len] & 0xFF) << 8)
                | ((record[14 + (int) len] & 0xFF) << 16)
                | ((record[15 + (int) len] & 0xFF) << 24);
        return crcData == storedDataCrc;
    }
}
