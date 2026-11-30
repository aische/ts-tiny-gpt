import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { decodeSafetensors, encodeSafetensors, SafetensorsError } from '../../src/io/safetensors';
import { DEFAULT_CONFIG, TEST_TINY_CONFIG } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { loadSafetensors, saveSafetensors } from '../../src/node/fs-safetensors';
import { fromArray, type Tensor } from '../../src/tensor/tensor';

const FIXTURE = join(import.meta.dirname, '..', 'fixtures', 'python.safetensors');
const tmp = mkdtempSync(join(tmpdir(), 'safetensors-test-'));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

/** A file with a hand-written header, for testing the decoder's checks. */
function rawFile(header: object, dataBytes: number): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + dataBytes);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  return out;
}

describe('reading a file written by Python safetensors', () => {
  const { tensors, metadata } = decodeSafetensors(readFileSync(FIXTURE));

  it('decodes every tensor with its dtype, shape and values', () => {
    expect(Object.keys(tensors).sort()).toEqual(['bias', 'empty', 'scalar', 'weight']);
    const weight = tensors.weight as Tensor;
    expect([weight.dtype, weight.shape]).toEqual(['f32', [2, 3]]);
    expect(weight.toArray()).toEqual([
      [0, 0.25, 0.5],
      [0.75, 1, 1.25],
    ]);
    const bias = tensors.bias as Tensor;
    expect(bias.dtype).toBe('f64');
    expect(Array.from(bias.data)).toEqual([1.5, -2.25, 1e-300]);
    expect(tensors.scalar?.shape).toEqual([]);
    expect(tensors.scalar?.item()).toBe(3.25);
    expect(tensors.empty?.shape).toEqual([0]);
  });

  it('reads the metadata', () => {
    expect(metadata).toEqual({ purpose: 'fixture', source: 'python safetensors' });
  });
});

describe('encodeSafetensors', () => {
  it('writes a length-prefixed JSON header padded so the data starts at a multiple of 8', () => {
    const bytes = encodeSafetensors({ a: fromArray([1, 2, 3]) }, { k: 'v' });
    const n = Number(new DataView(bytes.buffer).getBigUint64(0, true));
    expect((8 + n) % 8).toBe(0);
    const header = new TextDecoder().decode(bytes.subarray(8, 8 + n));
    expect(
      header.startsWith(
        '{"__metadata__":{"k":"v"},"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}',
      ),
    ).toBe(true);
    expect(header.trimEnd().length).toBeLessThanOrEqual(n);
    expect(bytes.length).toBe(8 + n + 12);
  });

  it('round-trips the spec model bit-exactly, including f64 and scalars', () => {
    const model = new GPT(DEFAULT_CONFIG, { seed: 'save' });
    const extra = { scalar: fromArray(2.5, undefined, 'f64'), empty: fromArray([], [0]) };
    const { tensors, metadata } = decodeSafetensors(
      encodeSafetensors({ ...model.stateDict(), ...extra }, { step: '7' }),
    );
    expect(metadata).toEqual({ step: '7' });
    for (const [name, t] of [...Object.entries(model.stateDict()), ...Object.entries(extra)]) {
      const back = tensors[name] as Tensor;
      expect([back.dtype, back.shape]).toEqual([t.dtype, t.shape]);
      expect(back.data).toEqual(t.data);
    }
  });

  it('refuses the reserved name __metadata__', () => {
    expect(() => encodeSafetensors({ __metadata__: fromArray([1]) })).toThrow(/reserved/);
  });
});

describe('decodeSafetensors rejects malformed files with a clear reason', () => {
  const cases: [string, Uint8Array, RegExp][] = [
    ['too short', new Uint8Array(4), /only 4 bytes/],
    ['header longer than the file', rawFile({}, 0).slice(0, 9), /doesn't fit/],
    [
      'invalid JSON',
      (() => {
        const f = rawFile({ a: 1 }, 0);
        f[8] = 0x5b; // '['
        return f;
      })(),
      /not valid JSON|not a JSON object/,
    ],
    [
      'unsupported dtype',
      rawFile({ a: { dtype: 'BF16', shape: [1], data_offsets: [0, 2] } }, 2),
      /unsupported dtype "BF16"/,
    ],
    [
      'offsets outside the data',
      rawFile({ a: { dtype: 'F32', shape: [2], data_offsets: [0, 8] } }, 4),
      /outside the 4 data bytes/,
    ],
    [
      'size not matching the shape',
      rawFile({ a: { dtype: 'F32', shape: [3], data_offsets: [0, 8] } }, 8),
      /needs 12 bytes, offsets give 8/,
    ],
    [
      'a gap between tensors',
      rawFile({ a: { dtype: 'F32', shape: [1], data_offsets: [4, 8] } }, 8),
      /starts at byte 4, expected 0/,
    ],
    [
      'unused trailing bytes',
      rawFile({ a: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }, 8),
      /cover 4 of 8/,
    ],
  ];
  for (const [label, bytes, message] of cases) {
    it(label, () => {
      expect(() => decodeSafetensors(bytes)).toThrow(SafetensorsError);
      expect(() => decodeSafetensors(bytes)).toThrow(message);
    });
  }
});

describe('loadStateDict', () => {
  it('copies weights into the existing parameter tensors, converting dtype if needed', () => {
    const source = new GPT(TEST_TINY_CONFIG, { seed: 'a', dtype: 'f64' });
    const target = new GPT(TEST_TINY_CONFIG, { seed: 'b' });
    const wte = target.wte;
    target.loadStateDict(decodeSafetensors(encodeSafetensors(source.stateDict())).tensors);
    expect(target.wte).toBe(wte); // same object, so an optimizer holding it still works
    expect(target.wte.dtype).toBe('f32');
    expect(target.wte.get(3, 4)).toBe(Math.fround(source.wte.get(3, 4)));
  });

  it('lists every missing, unexpected and mismatched name when the configs differ', () => {
    const saved = new GPT({ ...TEST_TINY_CONFIG, vocabSize: 80, nLayer: 3 }).stateDict();
    const model = new GPT(TEST_TINY_CONFIG);
    const before = Array.from(model.wpe.data);
    let message = '';
    try {
      model.loadStateDict(saved);
    } catch (e) {
      message = (e as Error).message;
    }
    expect(message).toContain('Cannot load weights:');
    expect(message).toMatch(/unexpected: blocks\.2\.ln1\.g, .*blocks\.2\.mlp\.b_out/);
    expect(message).toContain('shape mismatch: wte: saved [80, 16], model [64, 16]');
    expect(Array.from(model.wpe.data)).toEqual(before); // nothing was loaded

    const fewer = new GPT({ ...TEST_TINY_CONFIG, nLayer: 1 }).stateDict();
    expect(() => model.loadStateDict(fewer)).toThrow(/missing: blocks\.1\.ln1\.g/);
  });
});

describe('files on disk', () => {
  it('saves and loads through the Node helpers', async () => {
    const model = new GPT(TEST_TINY_CONFIG);
    const path = join(tmp, 'nested', 'model.safetensors');
    await saveSafetensors(path, model.stateDict(), { config: JSON.stringify(TEST_TINY_CONFIG) });
    const { tensors, metadata } = await loadSafetensors(path);
    expect(JSON.parse(metadata.config ?? '{}')).toEqual(TEST_TINY_CONFIG);
    const copy = new GPT(TEST_TINY_CONFIG, { seed: 'other' });
    copy.loadStateDict(tensors);
    expect(copy.wte.data).toEqual(model.wte.data);
  });

  const python = spawnSync('python3', ['-c', 'import safetensors, numpy'], { encoding: 'utf8' });
  it.skipIf(python.status !== 0)(
    'writes files that Python safetensors reads (needs python3 + safetensors)',
    async () => {
      const model = new GPT(TEST_TINY_CONFIG);
      const path = join(tmp, 'for-python.safetensors');
      await saveSafetensors(
        path,
        { ...model.stateDict(), scalar: fromArray(2.5, undefined, 'f64') },
        { from: 'ts' },
      );
      const script = [
        'import json, sys',
        'from safetensors import safe_open',
        'with safe_open(sys.argv[1], framework="numpy") as f:',
        '    out = {"meta": f.metadata(), "tensors": {k: [str(f.get_tensor(k).dtype), list(f.get_tensor(k).shape), float(f.get_tensor(k).astype("float64").sum())] for k in f.keys()}}',
        'print(json.dumps(out))',
      ].join('\n');
      const result = spawnSync('python3', ['-c', script, path], { encoding: 'utf8' });
      expect(result.stderr).toBe('');
      const parsed = JSON.parse(result.stdout) as {
        meta: object;
        tensors: Record<string, [string, number[], number]>;
      };
      expect(parsed.meta).toEqual({ from: 'ts' });
      expect(parsed.tensors.scalar).toEqual(['float64', [], 2.5]);
      for (const [name, t] of Object.entries(model.stateDict())) {
        const [dtype, shape, total] = parsed.tensors[name] as [string, number[], number];
        expect([dtype, shape]).toEqual(['float32', [...t.shape]]);
        expect(total).toBeCloseTo(
          Array.from(t.data).reduce((s, v) => s + v, 0),
          9,
        );
      }
    },
  );
});
