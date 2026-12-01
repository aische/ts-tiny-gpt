import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    tags: [
      {
        name: 'slow',
        description: 'Learning runs of several seconds; skipped by test:watch and test:fast',
        timeout: 60_000,
      },
    ],
  },
});
