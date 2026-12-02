// Sync persisted theme across all ROADNETRA AI pages before paint
try {
  var _t = new URLSearchParams(location.search).get("theme") || localStorage.getItem("rn_theme");
  if (_t === "dark" || _t === "light") {
    localStorage.setItem("rn_theme", _t);
    document.documentElement.dataset.theme = _t;
    document.documentElement.classList.toggle("dark", _t === "dark");
  }
} catch (e) {}
// Shared Tailwind (CDN) theme for ROADNETRA AI web suite — SENTRA Mist Stone & Apple SF Pro edition.
tailwind.config = {
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        canvas: "#d3dbde",
        panel: "#eeeff1",
        card: "#ffffff",
        raised: "#e3e6e9",
        line: "rgba(10, 10, 10, 0.09)",
        "line-strong": "rgba(10, 10, 10, 0.18)",
        ink: "#0a0a0a",
        muted: "#6b6f76",
        dim: "#8a8f96",
        brand: { DEFAULT: "#161616", strong: "#000000", soft: "#374151" },
        cyan: { DEFAULT: "#d97706", soft: "#b45309" },
        danger: { DEFAULT: "#b91c1c", soft: "#b91c1c" },
        warn: { DEFAULT: "#c2610c", soft: "#92400e" },
        ok: { DEFAULT: "#15803d", soft: "#15803d" },
        info: { DEFAULT: "#2563eb", soft: "#1d4ed8" },
      },
      fontFamily: {
        display: ['"-apple-system"', '"BlinkMacSystemFont"', '"SF Pro Display"', '"SF Pro Text"', '"Helvetica Neue"', "Arial", "sans-serif"],
        sans: ['"-apple-system"', '"BlinkMacSystemFont"', '"SF Pro Text"', '"SF Pro Display"', '"Helvetica Neue"', "Arial", "sans-serif"],
        mono: ['"SF Mono"', "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      boxShadow: {
        card: "0 1px 0 rgba(255,255,255,0.85) inset, 0 10px 28px -12px rgba(10,10,10,0.08)",
        glow: "0 0 0 1px rgba(10,10,10,0.08), 0 18px 42px -14px rgba(10,10,10,0.14)",
        "glow-red": "0 0 0 1px rgba(185,28,28,0.22), 0 14px 34px -14px rgba(185,28,28,0.16)",
      },
      borderRadius: { xl: "1rem", "2xl": "1.5rem" },
      keyframes: {
        "fade-up": { "0%": { opacity: 0, transform: "translateY(8px)" }, "100%": { opacity: 1, transform: "none" } },
        scan: { "0%": { transform: "translateY(-100%)" }, "100%": { transform: "translateY(100%)" } },
      },
      animation: { "fade-up": "fade-up .45s cubic-bezier(.22,1,.36,1) both", scan: "scan 4s linear infinite" },
    },
  },
};
