package com.yishape.lab.math.plot;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Platform-neutral chart theme manager providing color palettes and theme configuration.
 * Extracted from {@code JavaFxThemeManager} to serve as shared infrastructure
 * for all plotting backends. JavaFX-specific color/font methods have been removed;
 * theme values are accessed as strings via the configuration map.
 *
 * @author lteb2
 */
public class ThemeManager implements Serializable {

    private static final long serialVersionUID = 1L;

    // ========== Built-in theme constants ==========
    public static final String THEME_DEFAULT = "default";
    public static final String THEME_LIGHT = "light";
    public static final String THEME_DARK = "dark";
    public static final String THEME_ACADEMIC = "academic";
    public static final String THEME_BUSINESS = "business";
    public static final String THEME_MINIMAL = "minimal";
    public static final String THEME_RAINBOW = "rainbow";
    public static final String THEME_VINTAGE = "vintage";
    public static final String THEME_FUTURISTIC = "futuristic";
    public static final String THEME_SEABORN = "seaborn";
    public static final String THEME_COLORBLIND = "colorblind";

    // ========== Theme registry ==========
    private static final Map<String, Theme> CUSTOM_THEMES = new java.util.concurrent.ConcurrentHashMap<>();

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(ThemeManager.class);

    // ========== Instance state ==========
    private String currentTheme = THEME_DEFAULT;
    private Map<String, Object> themeConfig;

    public ThemeManager() {
        this.themeConfig = getBuiltinTheme(THEME_DEFAULT);
    }

    public ThemeManager(String theme) {
        setTheme(theme);
    }

    /**
     * Set the current theme by name.
     * @param themeName theme name
     */
    public void setTheme(String themeName) {
        if (themeName == null) {
            log.warn("setTheme(null) ignored, keeping current theme '{}'", currentTheme);
            return;
        }
        if (CUSTOM_THEMES.containsKey(themeName)) {
            this.currentTheme = themeName;
            this.themeConfig = CUSTOM_THEMES.get(themeName).getConfig();
            return;
        }
        String key = themeName.toLowerCase();
        boolean known = false;
        for (String builtin : getBuiltinThemeNames()) {
            if (builtin.equals(key)) {
                known = true;
                break;
            }
        }
        if (!known) {
            // 未知主题：曾静默回退默认主题但 currentTheme 记为错误名，图与配置脱节
            log.warn("Unknown theme '{}', keeping current theme '{}'", themeName, currentTheme);
            return;
        }
        this.currentTheme = themeName;
        this.themeConfig = getBuiltinTheme(themeName);
    }

    /**
     * @return current theme name
     */
    public String getCurrentTheme() {
        return currentTheme;
    }

    /**
     * @return current theme configuration map
     */
    public Map<String, Object> getCurrentConfig() {
        return themeConfig;
    }

    /**
     * @return color palette as hex string array
     */
    public String[] getColorPalette() {
        // 返回克隆：调用方改写不得污染主题配置或全局 PREMIUM_CHART_COLORS
        if (themeConfig.containsKey("color")) {
            return ((String[]) themeConfig.get("color")).clone();
        }
        return ColorPalette.PREMIUM_CHART_COLORS.clone();
    }

    /**
     * Convenience: read a hex color string from the theme config.
     * @param key config key (e.g. "backgroundColor", "textColor")
     * @param defaultHex fallback hex string
     * @return hex color string
     */
    public String getColorHex(String key, String defaultHex) {
        if (themeConfig.containsKey(key)) {
            return (String) themeConfig.get(key);
        }
        return defaultHex;
    }

    // ========== Static: built-in themes ==========

    /**
     * Get built-in theme configuration.
     * @param themeName theme name
     * @return theme configuration map
     */
    public static Map<String, Object> getBuiltinTheme(String themeName) {
        Map<String, Object> theme = new HashMap<>();
        if (themeName == null) {
            themeName = THEME_DEFAULT;
        }

        switch (themeName.toLowerCase()) {
            case "dark":
                theme.put("backgroundColor", "#0f172a");
                theme.put("textColor", "#f1f5f9");
                theme.put("mutedTextColor", "#94a3b8");
                theme.put("color", new String[]{
                    "#60a5fa", "#34d399", "#fbbf24", "#fb7185", "#a78bfa",
                    "#22d3ee", "#f472b6", "#4ade80", "#fb923c", "#cbd5e1"
                });
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#1e293b");
                theme.put("axisColor", "#475569");
                break;

            case "light":
                theme.put("backgroundColor", "#ffffff");
                theme.put("textColor", "#111827");
                theme.put("mutedTextColor", "#6b7280");
                theme.put("color", ColorPalette.PREMIUM_CHART_COLORS.clone());
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#f1f5f9");
                theme.put("axisColor", "#cbd5e1");
                break;

            case "academic":
                theme.put("backgroundColor", "#fafaf9");
                theme.put("textColor", "#1c1917");
                theme.put("mutedTextColor", "#78716c");
                theme.put("color", new String[]{
                    "#1e40af", "#047857", "#b45309", "#b91c1c", "#6d28d9",
                    "#0f766e", "#a16207", "#be185d", "#4338ca", "#57534e"
                });
                theme.put("titleFontFamily", "Georgia");
                theme.put("titleFontSize", 19);
                theme.put("labelFontFamily", "Georgia");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#e7e5e4");
                theme.put("axisColor", "#a8a29e");
                theme.put("showGrid", true);
                break;

            case "business":
                theme.put("backgroundColor", "#f8fafc");
                theme.put("textColor", "#0f172a");
                theme.put("mutedTextColor", "#64748b");
                theme.put("color", new String[]{
                    "#0c4a6e", "#047857", "#b45309", "#a21caf", "#c2410c",
                    "#0369a1", "#15803d", "#7c2d12", "#5b21b6", "#9a3412"
                });
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#e2e8f0");
                theme.put("axisColor", "#94a3b8");
                break;

            case "minimal":
                theme.put("backgroundColor", "#ffffff");
                theme.put("textColor", "#1f2937");
                theme.put("mutedTextColor", "#9ca3af");
                theme.put("color", new String[]{
                    "#374151", "#6b7280", "#2563eb", "#059669", "#d97706",
                    "#7c3aed", "#db2777", "#0d9488", "#4b5563", "#525252"
                });
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 18);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("showGrid", false);
                theme.put("axisColor", "#d1d5db");
                break;

            case "rainbow":
                theme.put("backgroundColor", "#fafafa");
                theme.put("textColor", "#262626");
                theme.put("mutedTextColor", "#737373");
                theme.put("color", new String[]{
                    "#ef4444", "#f97316", "#eab308", "#22c55e", "#14b8a6",
                    "#3b82f6", "#8b5cf6", "#ec4899", "#6366f1", "#06b6d4"
                });
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#f5f5f5");
                theme.put("axisColor", "#d4d4d4");
                break;

            case "vintage":
                theme.put("backgroundColor", "#faf8f3");
                theme.put("textColor", "#3f372c");
                theme.put("mutedTextColor", "#7a6f63");
                theme.put("color", new String[]{
                    "#5c7c5c", "#c9a227", "#b8574e", "#4a5d78", "#8b7355",
                    "#6b9080", "#c17f59", "#7d6b91", "#a67c52", "#556270"
                });
                theme.put("titleFontFamily", "Georgia");
                theme.put("titleFontSize", 18);
                theme.put("labelFontFamily", "Georgia");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#ebe4d7");
                theme.put("axisColor", "#c9b89a");
                break;

            case "futuristic":
                theme.put("backgroundColor", "#0b1020");
                theme.put("textColor", "#e2e8f0");
                theme.put("mutedTextColor", "#7ec8e3");
                theme.put("color", new String[]{
                    "#38bdf8", "#4ade80", "#c084fc", "#fb923c", "#f472b6",
                    "#22d3ee", "#a3e635", "#facc15", "#94a3b8", "#e11d48"
                });
                theme.put("titleFontFamily", "Consolas");
                theme.put("titleFontSize", 18);
                theme.put("labelFontFamily", "Consolas");
                theme.put("labelFontSize", 10);
                theme.put("gridColor", "#1e293b");
                theme.put("axisColor", "#475569");
                break;

            case "seaborn":
                theme.put("backgroundColor", "#f4f6f9");
                theme.put("textColor", "#1e293b");
                theme.put("mutedTextColor", "#64748b");
                theme.put("color", ColorPalette.SEABORN_MUTED.clone());
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#e2e8f0");
                theme.put("axisColor", "#cbd5e1");
                break;

            case "colorblind":
                theme.put("backgroundColor", "#ffffff");
                theme.put("textColor", "#0a0a0a");
                theme.put("mutedTextColor", "#525252");
                theme.put("color", ColorPalette.COLORBLIND_FRIENDLY.clone());
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 18);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#e5e5e5");
                theme.put("axisColor", "#a3a3a3");
                break;

            default: // default — light report style
                theme.put("backgroundColor", "#f8fafc");
                theme.put("textColor", "#0f172a");
                theme.put("mutedTextColor", "#64748b");
                theme.put("color", ColorPalette.PREMIUM_CHART_COLORS.clone());
                theme.put("titleFontFamily", "Segoe UI");
                theme.put("titleFontSize", 20);
                theme.put("labelFontFamily", "Segoe UI");
                theme.put("labelFontSize", 11);
                theme.put("gridColor", "#e8edf3");
                theme.put("axisColor", "#94a3b8");
                break;
        }

        return theme;
    }

    /**
     * Register a custom theme.
     * @param name theme name
     * @param theme theme object
     */
    public static void registerCustomTheme(String name, Theme theme) {
        CUSTOM_THEMES.put(name, theme);
    }

    /**
     * Built-in theme names (matching {@link #getBuiltinTheme(String)} switch branches).
     * @return list of built-in theme identifiers
     */
    public static List<String> getBuiltinThemeNames() {
        List<String> names = new ArrayList<>();
        names.add(THEME_DEFAULT);
        names.add(THEME_LIGHT);
        names.add(THEME_DARK);
        names.add(THEME_ACADEMIC);
        names.add(THEME_BUSINESS);
        names.add(THEME_MINIMAL);
        names.add(THEME_RAINBOW);
        names.add(THEME_VINTAGE);
        names.add(THEME_FUTURISTIC);
        names.add(THEME_SEABORN);
        names.add(THEME_COLORBLIND);
        return names;
    }

    /**
     * Built-in theme names plus any custom themes registered via
     * {@link #registerCustomTheme(String, Theme)}.
     * @return all available theme names (built-in first, then registered keys)
     */
    public static List<String> getRegisteredThemeNames() {
        List<String> names = new ArrayList<>(getBuiltinThemeNames());
        names.addAll(CUSTOM_THEMES.keySet());
        return names;
    }

    /**
     * Create a gradient theme.
     * @param name theme name
     * @param startColor start color hex
     * @param endColor end color hex
     * @param backgroundColor background color hex
     * @return theme object
     */
    public static Theme createGradientTheme(String name, String startColor,
                                            String endColor, String backgroundColor) {
        String[] gradientColors = ColorPalette.generateAdvancedGradient(
            startColor, endColor, 10, "linear");

        Map<String, Object> config = new HashMap<>();
        config.put("backgroundColor", backgroundColor);
        config.put("textColor", getContrastColor(backgroundColor));
        config.put("color", gradientColors);

        return new Theme(name, config);
    }

    /**
     * Get a contrast color (black or white) for the given background hex.
     * @param backgroundColor background color hex
     * @return contrast color hex
     */
    private static String getContrastColor(String backgroundColor) {
        return ColorPalette.getContrastColor(backgroundColor);
    }

    // ========== Theme value object ==========

    /**
     * Immutable theme descriptor holding a name and configuration map.
     */
    public static class Theme implements Serializable {
        private static final long serialVersionUID = 1L;

        private final String name;
        private final Map<String, Object> config;

        public Theme(String name, Map<String, Object> config) {
            this.name = name;
            this.config = config;
        }

        public String getName() {
            return name;
        }

        public Map<String, Object> getConfig() {
            return config;
        }
    }
}
