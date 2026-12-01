import { join } from 'node:path';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { labServer } from './lab-server.ts';

const ROOT = join(import.meta.dirname, '..');

// `pnpm lab` serves web/; the app imports the model core from ../src (D-2, D-12).
export default defineConfig({
  root: import.meta.dirname,
  plugins: [
    react(),
    labServer({
      checkpoints: join(ROOT, 'checkpoints'),
      runs: join(ROOT, 'runs'),
      experiments: join(ROOT, 'experiments'),
      data: join(ROOT, 'data', 'prepared'),
      project: ROOT,
    }),
  ],
  server: { fs: { allow: [ROOT] } },
  worker: { format: 'es' },
  build: { outDir: join(ROOT, 'web', 'dist'), emptyOutDir: true },
});
