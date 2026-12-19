import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const API = process.env.ATE_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/v1/stream": { target: API.replace(/^http/, "ws"), ws: true },
      "/v1": API,
      "/healthz": API,
      "/readyz": API,
    },
  },
  build: { outDir: "dist", sourcemap: true },
});
