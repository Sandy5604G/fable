/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Warm graphite. No hue in the chrome — saturation is spent on data.
        ink: {
          950: "#0C0B0A",
          900: "#100F0E",
          800: "#131211",
          700: "#1A1817",
          600: "#221F1C",
        },
        // Slate is overridden with the same warm neutral ramp so existing
        // text-slate-* classes resolve to measured values instead of blue-grey.
        slate: {
          50: "#F7F5F2",
          100: "#EDEAE6",
          200: "#DCD7D1",
          300: "#C3BDB6",
          400: "#B0AAA3",
          500: "#A6A09A",
          600: "#8C867F",
          700: "#5F5A55",
          800: "#3A3632",
          900: "#221F1C",
          950: "#14120F",
        },
        // Single accent: plasma violet. Interaction and candidate series only.
        fable: {
          50: "#F5F1FF",
          100: "#E7DEFF",
          200: "#D8C9FF",
          300: "#C4B0FF",
          400: "#B9A2FF",
          500: "#9B7BFF",
          600: "#7A57E8",
        },
        plasma: { 400: "#C4B0FF", 500: "#9B7BFF" },
        lime: { 400: "#B9A2FF" },
        // Status is reserved: pass / caution / fail never double as brand.
        emerald: {
          100: "#D6F2E4",
          200: "#AEE7C9",
          300: "#7FDCAB",
          400: "#63D69B",
          500: "#3FBE80",
          600: "#2E9B67",
        },
        amber: {
          100: "#FBEFD6",
          200: "#F7DFAE",
          300: "#F5C34E",
          400: "#F0B429",
          500: "#D99A12",
          600: "#A87407",
        },
        rose: {
          100: "#FBDAD8",
          200: "#F7B7B3",
          300: "#F58E89",
          400: "#F0716B",
          500: "#DA4F49",
          600: "#B23732",
        },
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"],
      },
      boxShadow: {
        glass: "0 18px 50px -20px rgba(0,0,0,0.85), inset 0 1px 0 0 rgba(255,255,255,0.045)",
        glow: "0 0 28px -8px rgba(155,123,255,0.40)",
      },
    },
  },
  plugins: [],
};
