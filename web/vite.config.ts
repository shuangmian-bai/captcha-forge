import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 构建产物直接写 ../view：后端 webui.mount 挂载的就是这个目录，省掉一次同步。
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../view",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
