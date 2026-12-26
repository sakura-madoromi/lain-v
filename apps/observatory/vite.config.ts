import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: "127.0.0.1",
    proxy: {
      "/api": {
        target: "http://127.0.0.1:18765",
        changeOrigin: true,
      },
      "/ws": {
        target: "ws://127.0.0.1:18765",
        ws: true,
      },
    },
  },
  build: {
    target: ["es2022", "chrome111", "safari16.4"],
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
  },
});
