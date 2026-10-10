package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.graph.binary.BinaryProtocol;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Protocol contract test: YSGP binary serialization firewall (pure Java).
 *
 * <p><b>WHY (2026-10, standing ruling):</b> the per-operator ↔ GPU interaction
 * tests that used to live here (CPU-vs-GPU per-op loss/grad comparison via
 * {@code GpuGraphExecutor}, plus the {@code YishapeGpu.roundtripGraphBinary}
 * Rust round-trip helpers that hard-referenced the GPU jar) were removed:
 * "逐算子和GPU交互（功能已取消，整图GPU归 yishape-dl）". Whole-graph GPU
 * execution is owned by yishape-dl now; this library keeps the pure YSGP
 * serialization/protocol round-trip coverage as the serialization firewall.
 *
 * <p>What remains encodes the YSGP binary format as executable specification:
 * header layout, field offsets, flag bit registry, version constants, the
 * flag-aware cached-graph scanner, and a pure-Java multi-op round-trip. These
 * tests run with no native library on the classpath and must keep passing with
 * or without the GPU jar present.</p>
 */
public class ProtocolContractTest {

    private static final Random RNG = new Random(0xCAFE_BEEF);

    private static double[] rand(int n) {
        double[] d = new double[n];
        for (int i = 0; i < n; i++) d[i] = RNG.nextDouble() * 2.0 - 1.0;
        return d;
    }

    // ═══════════════════════════════════════════════════════════════
    // Phase 2: Protocol field offset specification tests
    // These encode the YSGP binary format as executable specification.
    // If any field offset changes, these tests fail immediately.
    // ═══════════════════════════════════════════════════════════════

    @Test void testProtocolHeader() {
        RereDiffTensor x = (RereDiffTensor) AD.tensor(new double[]{1.0}, 1);
        x.setRequiresGrad(true);
        RereDiffTensor root = (RereDiffTensor) x.sum();

        List<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        root.buildTopo(order, visited);

        byte[] bytes = TensorBinaryProtocol.toByteArray(TensorBinaryProtocol.serializeGraph(root, order));

        // Header: magic(4) + version(4) + num_nodes(4) = 12 bytes
        assertEquals(12, bytes.length >= 12 ? 12 : bytes.length, "Header must be at least 12 bytes");

        int magic = ((bytes[3] & 0xFF) << 24) | ((bytes[2] & 0xFF) << 16) | ((bytes[1] & 0xFF) << 8) | (bytes[0] & 0xFF);
        assertEquals(TensorBinaryProtocol.MAGIC, magic, "Magic number mismatch");

        int version = ((bytes[7] & 0xFF) << 24) | ((bytes[6] & 0xFF) << 16) | ((bytes[5] & 0xFF) << 8) | (bytes[4] & 0xFF);
        assertEquals(TensorBinaryProtocol.WIRE_VERSION, version, "Version mismatch");

        int numNodes = ((bytes[11] & 0xFF) << 24) | ((bytes[10] & 0xFF) << 16) | ((bytes[9] & 0xFF) << 8) | (bytes[8] & 0xFF);
        assertEquals(order.size(), numNodes, "num_nodes mismatch");
    }

    @Test void testProtocolFieldOffsets_singleNode() {
        // Single node graph: one leaf [2] with data
        RereDiffTensor x = (RereDiffTensor) AD.tensor(new double[]{1.0, 2.0}, 2);
        x.setRequiresGrad(true);
        RereDiffTensor root = (RereDiffTensor) x.sum();

        List<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        root.buildTopo(order, visited);

        byte[] bytes = TensorBinaryProtocol.toByteArray(TensorBinaryProtocol.serializeGraph(root, order));
        int pos = 12; // skip header

        // Node header: flags(u16) + op_len(u16) + id(u32) = 8 bytes
        int flags = ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF); pos += 2;
        int opLen = ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF); pos += 2;
        int nodeId = ((bytes[pos + 3] & 0xFF) << 24) | ((bytes[pos + 2] & 0xFF) << 16)
                   | ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF); pos += 4;

        // Verify flags
        assertTrue((flags & TensorBinaryProtocol.FLAG_IS_LEAF) != 0, "Leaf node should have FLAG_IS_LEAF");
        assertTrue((flags & TensorBinaryProtocol.FLAG_HAS_DATA) != 0, "Leaf with data should have FLAG_HAS_DATA");

        // Op string
        String op = new String(bytes, pos, opLen, java.nio.charset.StandardCharsets.UTF_8);
        pos += opLen;
        assertTrue(op.equals("leaf") || op.equals("sum"), "Op should be leaf or sum, got: " + op);

        // Shape: num_dims(u16) + dims(u32[])
        int numDims = ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF); pos += 2;
        int[] shape = new int[numDims];
        for (int i = 0; i < numDims; i++) {
            shape[i] = ((bytes[pos + 3] & 0xFF) << 24) | ((bytes[pos + 2] & 0xFF) << 16)
                      | ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF);
            pos += 4;
        }
        assertEquals(1, numDims, "Shape should have 1 dim for vector");
        assertEquals(2, shape[0], "Shape[0] should be 2");

        // Inputs: num_inputs(u16) + input_ids(u32[])
        int numInputs = ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF); pos += 2;
        assertEquals(0, numInputs, "Leaf node should have 0 inputs");

        // Scalar params (none for this graph)
        assertTrue((flags & TensorBinaryProtocol.FLAG_HAS_SCALAR) == 0, "No scalar expected");

        // Data
        assertTrue((flags & TensorBinaryProtocol.FLAG_HAS_DATA) != 0, "Leaf should have data");
        int dataLen = ((bytes[pos + 3] & 0xFF) << 24) | ((bytes[pos + 2] & 0xFF) << 16)
                    | ((bytes[pos + 1] & 0xFF) << 8) | (bytes[pos] & 0xFF);
        pos += 4;
        assertEquals(2, dataLen, "Data length should be 2");
    }

    @Test void testProtocolFlagBits_matchRust() {
        // Verify Java flag bit values match Rust's constant definitions
        // Rust: const FLAG_HAS_DATA: u16 = 1 << 0;  // = 1
        //       const FLAG_HAS_SCALAR: u16 = 1 << 1; // = 2
        //       const FLAG_HAS_PARAM2: u16 = 1 << 2; // = 4
        //       const FLAG_HAS_INDICES: u16 = 1 << 3; // = 8
        //       const FLAG_IS_LEAF: u16 = 1 << 4;     // = 16
        //       const FLAG_HAS_INPUT_SHAPES: u16 = 1 << 5; // = 32

        assertEquals(1,    TensorBinaryProtocol.FLAG_HAS_DATA,    "FLAG_HAS_DATA should be 1");
        assertEquals(2,    TensorBinaryProtocol.FLAG_HAS_SCALAR,  "FLAG_HAS_SCALAR should be 2");
        assertEquals(4,    TensorBinaryProtocol.FLAG_HAS_PARAM2,  "FLAG_HAS_PARAM2 should be 4");
        assertEquals(8,    TensorBinaryProtocol.FLAG_HAS_INDICES, "FLAG_HAS_INDICES should be 8");
        assertEquals(16,   TensorBinaryProtocol.FLAG_IS_LEAF,     "FLAG_IS_LEAF should be 16");
        assertEquals(32,   TensorBinaryProtocol.FLAG_HAS_INPUT_SHAPES, "FLAG_HAS_INPUT_SHAPES should be 32");
        assertEquals(512,  TensorBinaryProtocol.FLAG_HAS_DATA_F32, "FLAG_HAS_DATA_F32 should be 512");
        assertEquals(1024, TensorBinaryProtocol.FLAG_IS_WEIGHT,   "FLAG_IS_WEIGHT should be 1024");
    }

    // ═══════════════════════════════════════════════════════════════
    // Protocol hardening tests (A7)
    // ═══════════════════════════════════════════════════════════════

    @Test void testFlagMetadata_complete() {
        // Every known flag bit must have a FlagMeta entry
        // (bit9 FLAG_HAS_DATA_F32 + bit10 FLAG_IS_WEIGHT added with the v2-f32 protocol)
        int[] knownBits = {1, 2, 4, 8, 16, 32, 512, 1024};
        for (int bit : knownBits) {
            assertNotNull(TensorBinaryProtocol.FLAG_METADATA.get(bit),
                () -> "FLAG_METADATA missing entry for bit 0x" + Integer.toHexString(bit));
        }
        // Verify the map size matches (no extra phantom entries)
        assertEquals(knownBits.length, TensorBinaryProtocol.FLAG_METADATA.size(),
            "FLAG_METADATA size should match known flag count");
    }

    @Test void testProtocolVersionConstants() {
        // VERSION defines what we can READ
        assertEquals(2, TensorBinaryProtocol.VERSION, "VERSION should be 2");
        assertEquals(1, TensorBinaryProtocol.MIN_SUPPORTED_VERSION, "MIN_SUPPORTED_VERSION should be 1");
        // WIRE_VERSION defaults to 1 for backward compat
        assertEquals(1, TensorBinaryProtocol.WIRE_VERSION,
            "Default WIRE_VERSION should be 1 (backward compat)");
        // Version range is non-empty
        assertTrue(TensorBinaryProtocol.VERSION >= TensorBinaryProtocol.MIN_SUPPORTED_VERSION);
    }

    @Test void testCachedGraphScanner_roundTripAllFlags() {
        // Build a graph that exercises as many flag types as possible:
        // FLAG_HAS_DATA (leaf), FLAG_HAS_SCALAR (pow), FLAG_HAS_PARAM2 (none in simple graph),
        // FLAG_HAS_INDICES (none), FLAG_IS_LEAF, FLAG_HAS_INPUT_SHAPES (broadcast add)
        double[] d1 = rand(6);  // [2, 3]
        double[] d2 = rand(3);  // [3] — broadcast
        RereDiffTensor a = (RereDiffTensor) AD.tensor(d1, 2, 3);
        a.setRequiresGrad(true);
        RereDiffTensor b = (RereDiffTensor) AD.tensor(d2, 3);
        b.setRequiresGrad(true);

        // add([2,3], [3]) → pow(2.0) → sum → scalar
        RereDiffTensor root = (RereDiffTensor) a.add(b).pow(2.0f).sum();

        ArrayList<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        root.buildTopo(order, visited);

        // Serialize + scan via CachedGraph (exercises the flag-aware scanner)
        TensorBinaryProtocol.CachedGraph cg =
            TensorBinaryProtocol.serializeGraphCached(root, order, 0);

        assertNotNull(cg, "CachedGraph should not be null");
        // Verify updateLeafData works (doesn't throw, produces non-empty buffer)
        byte[] updated = cg.updateLeafData(order);
        assertNotNull(updated);
        assertTrue(updated.length > 100, "Updated buffer should be >100 bytes, got " + updated.length);

        // Verify byte-identical round-trip: fresh serialize vs CachedGraph update
        java.nio.ByteBuffer freshBuf = TensorBinaryProtocol.serializeGraph(root, order);
        byte[] freshBytes = TensorBinaryProtocol.toByteArray(freshBuf);
        assertEquals(freshBytes.length, updated.length,
            "Round-trip: fresh serialize and CachedGraph update should have same length");
        for (int i = 0; i < freshBytes.length; i++) {
            final int idx = i;
            assertEquals(freshBytes[idx], updated[idx],
                () -> "Byte mismatch at offset " + idx);
        }
    }

    // V2 wire format removed (L1): the GPU/HPC Rust parsers reject version != 1,
    // so the V2 opt-in was a dead path that produced unparseable output. The former
    // testV2WireFormat_byteIdenticalToV1 asserted that dead V2 byte layout.

    @Test void testValidateHeader_rejectsBadMagic() {
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(12)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buf.putInt(0xDEADBEEF); // bad magic
        buf.putInt(1);
        buf.putInt(0);
        buf.flip();
        assertThrows(BinaryProtocol.ProtocolVersionException.class,
            () -> BinaryProtocol.validateHeader(buf));
    }

    @Test void testValidateHeader_rejectsUnsupportedVersion() {
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(12)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buf.putInt(TensorBinaryProtocol.MAGIC);
        buf.putInt(99); // unsupported version
        buf.putInt(0);
        buf.flip();
        assertThrows(BinaryProtocol.ProtocolVersionException.class,
            () -> BinaryProtocol.validateHeader(buf));
    }

    @Test void testValidateHeader_acceptsVersion1() {
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocate(12)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        buf.putInt(TensorBinaryProtocol.MAGIC);
        buf.putInt(1);
        buf.putInt(0);
        buf.flip();
        assertDoesNotThrow(() -> BinaryProtocol.validateHeader(buf));
    }

    // ═══════════════════════════════════════════════════════════════
    // B2: Pure-Java protocol round-trip (no native code)
    // ═══════════════════════════════════════════════════════════════

    /**
     * Build a multi-op tensor graph, serialize to binary, scan the bytes
     * with the flag registry, verify no overruns and all node IDs are valid.
     * Runs without any native code — catches protocol bugs early.
     */
    @Test void testPureJavaRoundTrip_multiOpGraph() {
        int B = 2, C = 4;
        double[] d1 = rand(B * C);
        double[] d2 = rand(B * C);

        RereDiffTensor a = (RereDiffTensor) AD.leafTensor(d1, B, C);
        RereDiffTensor b = (RereDiffTensor) AD.leafTensor(d2, B, C);

        // Chain: a + b → pow(2) → sum
        RereDiffTensor ab = (RereDiffTensor) a.add(b);
        RereDiffTensor pow = (RereDiffTensor) ab.pow(2.0f);
        RereDiffTensor loss = (RereDiffTensor) pow.sum();

        // Build topology
        ArrayList<RereDiffTensor> order = new ArrayList<>();
        HashSet<RereDiffTensor> visited = new HashSet<>();
        loss.buildTopo(order, visited);

        // Serialize and scan
        TensorBinaryProtocol.CachedGraph cg =
            TensorBinaryProtocol.serializeGraphCached(loss, order, 0xCAFE);
        assertNotNull(cg);
        byte[] data = cg.updateLeafData(order);
        assertNotNull(data);
        assertTrue(data.length > 12, "binary data too short: " + data.length);

        // Verify header
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.wrap(data)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        int magic = buf.getInt();
        assertEquals(TensorBinaryProtocol.MAGIC, magic, "bad magic");
        int version = buf.getInt();
        assertTrue(version >= 1 && version <= TensorBinaryProtocol.VERSION,
            "unsupported version: " + version);
        int numNodes = buf.getInt();
        assertEquals(order.size(), numNodes, "node count mismatch");

        // Scan each node's bytes manually, verifying no overrun
        java.util.Set<Integer> nodeIds = new java.util.HashSet<>();
        for (int n = 0; n < numNodes; n++) {
            int nodeStart = buf.position();
            int flags = buf.getShort() & 0xFFFF;
            int opLen = buf.getShort() & 0xFFFF;
            int id = buf.getInt();
            assertTrue(id >= 0 && id < numNodes, "invalid node id " + id + " at node " + n);
            nodeIds.add(id);

            // Read op tag
            byte[] opBytes = new byte[opLen];
            buf.get(opBytes);
            String op = new String(opBytes, java.nio.charset.StandardCharsets.UTF_8);
            assertNotNull(op);
            assertFalse(op.isEmpty(), "empty op tag at node " + n);

            // Read shape
            int ndim = buf.getShort() & 0xFFFF;
            int[] shape = new int[ndim];
            for (int d = 0; d < ndim; d++) shape[d] = buf.getInt();

            // Read inputs
            int numInputs = buf.getShort() & 0xFFFF;
            for (int i = 0; i < numInputs; i++) {
                int inputId = buf.getInt();
                assertTrue(nodeIds.contains(inputId) || inputId < numNodes,
                    "input " + inputId + " not yet seen at node " + n);
            }

            // Skip flag-dependent data using the registry (validates no overrun)
            for (int bit = 0; bit < 16; bit++) {
                int bitVal = 1 << bit;
                if ((flags & bitVal) != 0) {
                    buf.position(TensorBinaryProtocol.skipFlagData(
                        data, buf.position(), bitVal, flags, version));
                }
            }

            // V2 extension block
            if (version >= 2) {
                int extLen = buf.getShort() & 0xFFFF;
                buf.position(buf.position() + extLen);
            }

            // Safety: ensure we didn't overrun
            assertTrue(buf.position() <= data.length,
                "buffer overrun at node " + n);
        }

        // All nodes should have unique IDs
        assertEquals(numNodes, nodeIds.size(), "duplicate node IDs");
        // Verify we consumed most of the buffer (allow small implementation-dependent padding)
        assertTrue(buf.position() <= data.length,
            "buffer overrun: pos=" + buf.position() + " > len=" + data.length);
        int remaining = data.length - buf.position();
        assertTrue(remaining < 16,
            "too many unconsumed bytes: " + remaining + " (pos=" + buf.position()
            + " len=" + data.length + ")");
    }
}
