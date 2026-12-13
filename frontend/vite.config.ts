import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://localhost:8000",
      "/stats": "http://localhost:8000",
      "/documents": "http://localhost:8000",
      "/ingest": "http://localhost:8000",
      "/query": "http://localhost:8000",
      "/threads": "http://localhost:8000",
    },
  },
});
