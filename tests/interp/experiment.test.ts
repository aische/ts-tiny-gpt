import { describe, expect, it } from 'vitest';
import { diffResults, runIdFor, toJson, validateManifest } from '../../src/interp/experiment';

const manifest = {
  format: 'tinygpt-experiment',
  version: 1,
  experiment: 'similarity',
  runId: '2026-12-01T17-59-31',
  createdAt: '2026-12-01T17:59:31.000Z',
  git: { sha: 'abc', dirty: false },
  command: 'pnpm exp run similarity',
  checkpoint: { path: 'checkpoints/x/step-000001', step: 1, modelSha256: 'f00' },
  config: { pairs: 400 },
};

describe('experiment records', () => {
  it('validates manifests and explains what is wrong', () => {
    expect(validateManifest(manifest).experiment).toBe('similarity');
    expect(() => validateManifest({ ...manifest, format: undefined })).toThrow(/pnpm exp migrate/);
    expect(() => validateManifest({ ...manifest, version: 2 })).toThrow(/version 2/);
    expect(() => validateManifest({ ...manifest, command: undefined })).toThrow(
      /"command" is missing/,
    );
    expect(() => validateManifest({ ...manifest, config: undefined })).toThrow(/"config"/);
    expect(() => validateManifest({ ...manifest, checkpoint: { path: 'x' } })).toThrow(
      /modelSha256/,
    );
  });

  it('makes sortable run ids', () => {
    expect(runIdFor(new Date('2026-12-01T18:18:29.123Z'))).toBe('2026-12-01T18-18-29');
  });

  it('finds every difference, exactly, except in ignored paths', () => {
    const stored = JSON.parse(
      toJson({
        seconds: 4.2,
        rows: [{ trainSeconds: 1, loss: 0.5, tokens: [1, 2] }],
        big: Number.POSITIVE_INFINITY,
        nan: null,
      }),
    );
    expect(
      diffResults(
        stored,
        {
          seconds: 9,
          rows: [{ trainSeconds: 3, loss: 0.5, tokens: [1, 2] }],
          big: Number.POSITIVE_INFINITY,
          nan: Number.NaN,
        },
        ['seconds', 'rows.*.trainSeconds'],
      ),
    ).toEqual([]);
    const diffs = diffResults(stored, {
      seconds: 4.2,
      rows: [{ trainSeconds: 1, loss: 0.5000000001, tokens: [1, 2, 3] }],
      big: 1,
      extra: true,
    });
    expect(diffs.map((d) => d.path)).toEqual([
      'rows.0.loss',
      'rows.0.tokens (length)',
      'big',
      'nan', // stored but missing from the new result
      'extra',
    ]);
    expect(diffs[0]).toEqual({ path: 'rows.0.loss', expected: 0.5, actual: 0.5000000001 });
    expect(diffResults({ a: 1 }, { a: 1 })).toEqual([]);
    expect(diffResults(Array(100).fill(0), Array(100).fill(1), [], 10)).toHaveLength(10);
  });
});
