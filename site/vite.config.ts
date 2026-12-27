import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  // The repo is called <organization>.github.io, so GitHub Pages serves the site from the top of the domain.
  // With any other repo name this would have to be '/<repo name>/'.
  base: '/',
  plugins: [react()],
})
