import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const proxy = { "/api": "http://127.0.0.1:8000" };

export default defineConfig({
  server: { proxy },
  preview: { proxy },
  plugins: [react()],
  test: { environment: "jsdom" },
});
