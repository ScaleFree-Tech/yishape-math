package com.yishape.lab.math.data;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Bugfix tests for defect 15c: CSV read/write used {@code FileReader}/{@code FileWriter}
 * (platform default charset), so UTF-8 content was mangled on GBK platforms and
 * {@code toCsv} bytes were platform-dependent.
 */
class DataFrameCsvCharsetBugfixTest {

    private static DataFrame chineseFrame() {
        Column c1 = new Column();
        c1.setName("姓名");
        c1.setColumnType(ColumnType.String);
        c1.setData(Arrays.asList("张三", "李四", "王五"));

        Column c2 = new Column();
        c2.setName("数值");
        c2.setColumnType(ColumnType.Numeric);
        c2.setData(Arrays.asList(1.5, 2.5, 3.5));

        return new DataFrame(Arrays.asList(c1, c2));
    }

    @Test
    void toCsv_writesUtf8Bytes_noBom(@TempDir Path tempDir) throws IOException {
        DataFrame df = chineseFrame();
        Path out = tempDir.resolve("utf8.csv");
        df.toCsv(out.toString());

        byte[] bytes = Files.readAllBytes(out);
        // no UTF-8 BOM
        if (bytes.length >= 3) {
            assertFalse((bytes[0] & 0xFF) == 0xEF && (bytes[1] & 0xFF) == 0xBB
                            && (bytes[2] & 0xFF) == 0xBF,
                    "CSV must not contain a UTF-8 BOM");
        }
        String content = new String(bytes, StandardCharsets.UTF_8);
        assertTrue(content.contains("姓名"), "header must round-trip as UTF-8");
        assertTrue(content.contains("张三"), "value must round-trip as UTF-8");
    }

    @Test
    void toCsv_bytesMatchUtf8Encoding(@TempDir Path tempDir) throws IOException {
        DataFrame df = chineseFrame();
        Path out = tempDir.resolve("bytes.csv");
        df.toCsv(out.toString());

        byte[] bytes = Files.readAllBytes(out);
        String content = new String(bytes, StandardCharsets.UTF_8);
        assertArrayEquals(content.getBytes(StandardCharsets.UTF_8), bytes,
                "file bytes must be exactly the UTF-8 encoding of the content");
    }

    @Test
    void readCsv_toCsv_roundtrip_identical(@TempDir Path tempDir) throws IOException {
        DataFrame df = chineseFrame();
        Path first = tempDir.resolve("first.csv");
        Path second = tempDir.resolve("second.csv");

        df.toCsv(first.toString());
        DataFrame loaded = DataFrame.readCsv(first.toString());
        loaded.toCsv(second.toString());

        assertEquals(3, loaded.getRowCount());
        assertEquals(2, loaded.getColumnCount());
        assertEquals(Arrays.asList("姓名", "数值"), loaded.getColumnNames());
        assertEquals(Arrays.asList("张三", "李四", "王五"), loaded.get(0).getData());

        assertArrayEquals(Files.readAllBytes(first), Files.readAllBytes(second),
                "readCsv -> toCsv must be a byte-level roundtrip under UTF-8");
    }

    @Test
    void readCsv_readsUtf8FileWrittenExternally(@TempDir Path tempDir) throws IOException {
        String csv = "名称,值\n中文A,1.0\n中文B,2.0\n";
        Path src = tempDir.resolve("external.csv");
        Files.write(src, csv.getBytes(StandardCharsets.UTF_8));

        DataFrame df = DataFrame.readCsv(src.toString());
        assertEquals(Arrays.asList("名称", "值"), df.getColumnNames());
        assertEquals(Arrays.asList("中文A", "中文B"), df.get(0).getData());
    }

    @Test
    void toCsv_nullPath_stillThrows() {
        DataFrame df = chineseFrame();
        assertThrows(IllegalArgumentException.class, () -> df.toCsv(null));
    }

    @Test
    void readCsv_nullPath_stillThrows() {
        assertThrows(IllegalArgumentException.class, () -> DataFrame.readCsv(null));
    }
}
