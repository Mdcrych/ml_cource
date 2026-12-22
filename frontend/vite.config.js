import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// VITE_APP = search | forecast | ocr selects which application is built.
// In dev the API is proxied from VITE_API (default: local backend on 8000).
const api = process.env.VITE_API || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/v1': api, '/health': api } },
  build: { chunkSizeWarningLimit: 1500 },
})
