import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves on :5173 and forwards /api to the Python backend (python run_site.py, port 8000).
// `npm run build:static` builds the hosted version into site_static/: no server, all data read from the files that
// scripts/export_static.py wrote to web/static-data/. Relative paths, so it works in a sub-folder (GitHub Pages).
export default defineConfig(({ mode }) => ({
  base: mode === "static" ? "./" : "/",
  publicDir: mode === "static" ? "static-data" : false,
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: mode === "static" ? "../site_static" : "dist", emptyOutDir: true, chunkSizeWarningLimit: 1500 },
}));
