import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiTarget = process.env.VITE_API_PROXY ?? "http://localhost:8001";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5176,
    host: "0.0.0.0",
    proxy: {
      "/api": apiTarget,
      "/metrics": apiTarget,
      "/drift": apiTarget,
      "/models": apiTarget,
    },
  },
});
