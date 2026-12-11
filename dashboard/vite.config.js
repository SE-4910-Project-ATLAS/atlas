import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// `npm run dev` forwards /api and /ws to the backend on port 8000 (BACKEND_PORT in .env),
// as Caddy does in Docker Compose, so the dashboard uses the same relative URLs in both.
const BACKEND = 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: BACKEND, rewrite: (path) => path.replace(/^\/api/, '') },
      '/ws': { target: BACKEND, ws: true },
    },
  },
});
