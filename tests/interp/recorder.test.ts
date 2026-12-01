import { describe, expect, it, vi } from 'vitest';
import {
  allSites,
  decodeActivationStore,
  encodeActivationStore,
  estimateRecordingBytes,
  RecordingTooLargeError,
  type RecordOptions,
  record,
  siteAxes,
} from '../../src/interp/recorder';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { listHookPoints } from '../../src/nn/hooks';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { Tokenizer } from '../../src/tokenizer/tokenizer';

const tokenizer = new Tokenizer(
  trainBpe('But soft, what light through yonder window breaks? '.repeat(6), { vocabSize: 290 }),
);
const config = withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize);
const model = new GPT(config, { seed: 'recorder' });
const texts = ['But soft, what light', 'through yonder window breaks?', 'It is the east'];

/** Every activation of one forward pass, copied by a hand-written hook (batch axis included). */
function instrumented(m: GPT, ids: number[]) {
  const acts = new Map<string, { data: Float32Array | Float64Array; shape: readonly number[] }>();
  const { logits } = m.hooks.scoped(
    [
      [
        () => true,
        (act, ctx) => {
          acts.set(ctx.name, { data: act.data.slice(), shape: act.shape });
          return undefined;
        },
      ],
    ],
    () => m.forward(ids, { B: 1, T: ids.length }),
  );
  return { acts, logits: logits.data };
}

describe('record', () => {
  it('knows every hook site of the model, with its axes', () => {
    const points = listHookPoints(model.hooks, () => model.forward([1, 2, 3], { B: 1, T: 3 }));
    expect(allSites(config)).toEqual(points.map((p) => p.name));
    for (const p of points) {
      const axes = siteAxes(p.name);
      expect(axes, p.name).not.toBeNull();
      expect(axes).toHaveLength(p.shape.length - 1); // batch axis dropped
    }
    // Spec §9.1: embeddings, residual stream, attention outputs and probabilities, MLP hidden + outputs, logits.
    for (const kind of [
      'hook_embed',
      'hook_pos_embed',
      'hook_resid_post',
      'attn.hook_out',
      'attn.hook_pattern',
      'mlp.hook_post',
      'mlp.hook_out',
      'hook_logits',
    ]) {
      expect(allSites(config).some((s) => s.endsWith(kind))).toBe(true);
    }
  });

  it('records every site bit-exactly equal to the forward pass, and the logits equal forward()', () => {
    const store = record(model, tokenizer, texts, { sites: () => true, checkpoint: 'test' });
    expect(store.records).toHaveLength(texts.length * allSites(config).length);
    texts.forEach((_, i) => {
      const ids = store.inputs[i]?.tokenIds as number[];
      const { acts, logits } = instrumented(model, ids);
      for (const site of allSites(config)) {
        const r = store.get(site, i);
        const expected = acts.get(site);
        expect(Array.from(r.data), site).toEqual(Array.from(expected?.data ?? []));
        expect(r.shape).toEqual(expected?.shape.slice(1));
      }
      expect(Array.from(store.get('hook_logits', i).data)).toEqual(Array.from(logits));
    });
  });

  it('does not change the model outputs, and leaves no hooks behind', () => {
    const ids = tokenizer.encode(texts[1] as string);
    const before = Array.from(model.forward(ids, { B: 1, T: ids.length }).logits.data);
    record(model, tokenizer, texts, { sites: /./ });
    const after = Array.from(model.forward(ids, { B: 1, T: ids.length }).logits.data);
    expect(after).toEqual(before);
    expect(model.hooks.size).toBe(0);
  });

  it('keeps only the selected positions and heads (query rows of patterns, all keys)', () => {
    const store = record(model, tokenizer, texts, {
      sites: [/hook_pattern$/, /mlp\.hook_post$/, 'blocks.0.attn.hook_z'],
      positions: [0, -1],
      heads: [1],
    });
    texts.forEach((_, i) => {
      const ids = store.inputs[i]?.tokenIds as number[];
      const T = ids.length;
      const { acts } = instrumented(model, ids);
      const want = [0, T - 1];

      const pattern = store.get('blocks.1.attn.hook_pattern', i);
      expect(pattern.axes).toEqual(['head', 'position', 'key']);
      expect(pattern.shape).toEqual([1, 2, T]);
      expect(pattern.positions).toEqual(want);
      expect(pattern.heads).toEqual([1]);
      const full = acts.get('blocks.1.attn.hook_pattern')?.data as Float32Array; // [1, H, T, T]
      want.forEach((q, row) => {
        for (let k = 0; k < T; k++) {
          expect(pattern.data[row * T + k]).toBe(full[(1 * T + q) * T + k]);
        }
      });

      const neurons = store.get('blocks.0.mlp.hook_post', i);
      expect(neurons.heads).toBeNull();
      expect(neurons.shape).toEqual([2, config.dFF]);
      const fullN = acts.get('blocks.0.mlp.hook_post')?.data as Float32Array;
      want.forEach((p, row) => {
        expect(Array.from(neurons.data.subarray(row * config.dFF, (row + 1) * config.dFF))).toEqual(
          Array.from(fullN.subarray(p * config.dFF, (p + 1) * config.dFF)),
        );
      });
    });
    expect(store.sites()).toEqual([
      'blocks.0.attn.hook_pattern',
      'blocks.0.attn.hook_z',
      'blocks.0.mlp.hook_post',
      'blocks.1.attn.hook_pattern',
      'blocks.1.mlp.hook_post',
    ]);
  });

  it('records the context of every activation: text, tokens, positions, layer, head, checkpoint', () => {
    const store = record(model, tokenizer, texts, {
      sites: ['hook_embed', 'blocks.1.attn.hook_q'],
      positions: 'last',
      checkpoint: 'checkpoints/run/step-000250',
    });
    expect(store.checkpoint).toBe('checkpoints/run/step-000250');
    store.inputs.forEach((input, i) => {
      expect(input.text).toBe(texts[i]);
      expect(input.tokenIds).toEqual(tokenizer.encode(texts[i] as string));
      expect(input.tokenStrings.join('')).toBe(texts[i]);
    });
    const q = store.get('blocks.1.attn.hook_q', 2);
    expect(q).toMatchObject({
      layer: 1,
      heads: [0, 1],
      positions: [(store.inputs[2]?.tokenIds.length as number) - 1],
    });
    expect(store.get('hook_embed', 0).layer).toBeNull();
  });

  it('estimates the memory exactly, before running, and refuses recordings over maxBytes', () => {
    const counts = texts.map((t) => tokenizer.encode(t).length);
    const cases: RecordOptions[] = [
      { sites: () => true },
      { sites: /hook_pattern/, heads: [0], positions: 'last' },
      { sites: [/resid/, 'hook_logits'], positions: [0, 1, -1] },
    ];
    for (const options of cases) {
      const store = record(model, tokenizer, texts, options);
      expect(estimateRecordingBytes(config, counts, options)).toBe(store.byteSize());
    }
    const f64 = new GPT(config, { seed: 'recorder', dtype: 'f64' });
    const store64 = record(f64, tokenizer, texts, { sites: () => true });
    expect(estimateRecordingBytes(config, counts, { sites: () => true }, 8)).toBe(
      store64.byteSize(),
    );

    const spy = vi.spyOn(model, 'forward');
    expect(() => record(model, tokenizer, texts, { sites: () => true, maxBytes: 1000 })).toThrow(
      RecordingTooLargeError,
    );
    expect(spy).not.toHaveBeenCalled();
    spy.mockRestore();
  });

  it('looks up one neuron across all tokens, and one head’s pattern per input', () => {
    const store = record(model, tokenizer, texts, { sites: [/mlp\.hook_post/, /hook_pattern/] });
    const neuron = store.forNeuron(1, 7);
    expect(neuron).toHaveLength(texts.reduce((n, t) => n + tokenizer.encode(t).length, 0));
    for (const n of neuron) {
      const r = store.get('blocks.1.mlp.hook_post', n.inputIndex);
      expect(n.value).toBe(r.data[n.position * config.dFF + 7]);
      expect(n.token).toBe(store.inputs[n.inputIndex]?.tokenStrings[n.position]);
    }
    for (const { pattern, positions, tokens } of store.forHead(0, 1)) {
      const T = tokens.length;
      positions.forEach((q, row) => {
        const rowValues = Array.from(pattern.subarray(row * T, (row + 1) * T));
        expect(rowValues.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5); // a probability distribution
        expect(rowValues.slice(q + 1).every((v) => v === 0)).toBe(true); // causal: no future keys
      });
    }
    expect(() => store.forNeuron(1, config.dFF)).toThrow(/neuron/);
  });

  it('round-trips through safetensors + JSON', () => {
    const store = record(model, tokenizer, texts, {
      sites: [/hook_pattern/, 'hook_logits'],
      positions: [-1],
      heads: [0],
      checkpoint: 'step-1',
    });
    const loaded = decodeActivationStore(encodeActivationStore(store));
    expect(loaded.checkpoint).toBe('step-1');
    expect(loaded.inputs).toEqual(store.inputs);
    expect(loaded.records.map(({ data, ...r }) => ({ ...r, data: Array.from(data) }))).toEqual(
      store.records.map(({ data, ...r }) => ({ ...r, data: Array.from(data) })),
    );
  });

  it('rejects inputs and options it cannot honour', () => {
    expect(() => record(model, tokenizer, [''], { sites: /./ })).toThrow(/empty/);
    expect(() => record(model, tokenizer, ['x'.repeat(200)], { sites: /./ })).toThrow(
      /more than the context/,
    );
    expect(() => record(model, tokenizer, texts, { sites: 'hook_nope' })).toThrow(/no hook site/);
    expect(() => record(model, tokenizer, texts, { sites: /./, heads: [5] })).toThrow(/head 5/);
    expect(() => record(model, tokenizer, texts, { sites: /./, positions: [40] })).toThrow(
      /position 40/,
    );
  });
});
