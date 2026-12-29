import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// `QUANT_API=http://localhost:8080 npm run dev` uses a real API during development.
const api = process.env.QUANT_API;

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: api ? { '/api': api, '/etrade': api, '/ws': { target: api, ws: true } } : undefined,
  },
});
