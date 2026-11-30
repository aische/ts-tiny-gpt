import { describe, expect, it } from 'vitest';
import { VERSION } from '../src/index';

describe('sanity', () => {
  it('exports a version string', () => {
    expect(VERSION).toMatch(/^\d+\.\d+\.\d+$/);
  });
});
