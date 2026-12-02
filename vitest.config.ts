import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    // TINYGPT_BACKEND=wasm runs the suite on the WebAssembly SIMD backend (902).
    setupFiles: ['tests/setup/backend.ts'],
    tags: [
      {
        name: 'slow',
        description: 'Learning runs of several seconds; skipped by test:watch and test:fast',
        timeout: 60_000,
      },
    ],
  },
});
