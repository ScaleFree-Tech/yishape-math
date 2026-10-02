package com.yishape.lab.util.telemetry;

/**
 * Execution environment snapshot for a run.
 *
 * <p>math does not hard-depend on GPU classes. Deep-learning callers inject
 * device facts via setters after {@link #detectCpu()} / builder-style methods.</p>
 */
public final class RunEnvironment {

    private String backend = "CPU";
    private String deviceName = "CPU";
    private String precision = "f32";
    private int threads = Math.max(1, Runtime.getRuntime().availableProcessors());
    private String libraryVersion = "";

    public static RunEnvironment detectCpu() {
        return new RunEnvironment();
    }

    public String backend() { return backend; }
    public RunEnvironment backend(String v) { this.backend = v == null ? "CPU" : v; return this; }

    public String deviceName() { return deviceName; }
    public RunEnvironment deviceName(String v) { this.deviceName = v == null ? "CPU" : v; return this; }

    public String precision() { return precision; }
    public RunEnvironment precision(String v) { this.precision = v == null ? "f32" : v; return this; }

    public int threads() { return threads; }
    public RunEnvironment threads(int v) { this.threads = v; return this; }

    public String libraryVersion() { return libraryVersion; }
    public RunEnvironment libraryVersion(String v) { this.libraryVersion = v == null ? "" : v; return this; }

    @Override
    public String toString() {
        return backend + " — " + deviceName;
    }
}
