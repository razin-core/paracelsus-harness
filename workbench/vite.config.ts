import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const pkgJson = JSON.parse(
  readFileSync(resolve(__dirname, "package.json"), "utf-8")
) as { version?: string };
const uiVersion = typeof pkgJson.version === "string" ? pkgJson.version : "0.0.0";

let guardVersion = "0.0.0";
try {
  const initPy = readFileSync(
    resolve(__dirname, "../paracelsus_harness/__init__.py"),
    "utf-8"
  );
  const match = initPy.match(/GUARD_VERSION\s*=\s*"([^"]+)"/);
  if (match && match[1]) {
    guardVersion = match[1];
  }
} catch {
  // Fallback when built standalone outside the Python repo tree
}

export default defineConfig({
  plugins: [react()],
  define: {
    __PARACELSUS_UI_VERSION__: JSON.stringify(uiVersion),
    __PARACELSUS_GUARD_VERSION__: JSON.stringify(guardVersion),
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8080",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
