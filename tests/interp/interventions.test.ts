/**
 * Intervention tests (spec §13, issue 806): ablation and steering change
 * exactly what they target, nothing upstream, nothing at earlier positions,
 * and leave no trace once their scope ends. Every comparison is bit for bit,
 * on a batch of several sequences, at every hook site of the model.
 */
import { describe, expect, it } from 'vitest';
import { noGrad } from '../../src/autograd/graph';
import { generate } from '../../src/inference/generate';
import {
  ablateHeads,
  ablateNeurons,
  compareNextToken,
  generationDiff,
  type HookSpec,
  meanLoss,
} from '../../src/interp/ablation';
import { ablationProbe, steeringProbe } from '../../src/interp/lab';
import { allSites, record, siteAxes } from '../../src/interp/recorder';
import {
  type Direction,
  meanDifferenceDirection,
  nextTokenMass,
  steer,
} from '../../src/interp/steering';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import type { Hook } from '../../src/nn/hooks';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import { Rng } from '../../src/util/rng';

const corpus = 'Now is the winter of our discontent made glorious summer by this sun of York. ';
const tokenizer = new Tokenizer(
  trainBpe(corpus.repeat(10), { vocabSize: 300, specialTokens: [END_OF_TEXT] }),
);
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'interventions' });
// Larger weights, so that every intervention visibly reaches the logits.
for (const p of model.parameters())
  if (p.shape.length === 2) for (let i = 0; i < p.numel; i++) p.data[i] = (p.data[i] as number) * 8;
const { nLayer, nHead, dModel, dFF, nCtx, vocabSize } = model.config;
const dHead = dModel / nHead;
const SITES = allSites(model.config);
const B = 3;
const T = 12;
const rng = new Rng('inputs');
const ids = Int32Array.from({ length: B * T }, () => Math.floor(rng.uniform() * vocabSize));
const tokens = Uint16Array.from(tokenizer.encode(corpus.repeat(4)));

interface Capture {
  /** Sites in the order their hooks fired. */
  order: string[];
  values: Map<string, { shape: number[]; data: Float32Array }>;
}

/** One forward pass of the batch with `hooks`, copying every site's activation as it flows on. */
function capture(hooks: readonly HookSpec[] = []): Capture {
  const order: string[] = [];
  const values: Capture['values'] = new Map();
  const reader: Hook = (act, ctx) => {
    order.push(ctx.name);
    values.set(ctx.name, { shape: [...act.shape], data: Float32Array.from(act.data) });
    return undefined;
  };
  noGrad(() =>
    model.hooks.scoped([...hooks, [() => true, reader]], () => model.forward(ids, { B, T })),
  );
  return { order, values };
}

const bytes = (a: Float32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
/** Bit-identical arrays (compares bytes, so 0 and −0 differ). */
function identical(a: Float32Array, b: Float32Array): boolean {
  const x = bytes(a);
  const y = bytes(b);
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}
const get = (c: Capture, site: string) =>
  c.values.get(site) as { shape: number[]; data: Float32Array };

/** Batch element and position of flat index `i` at a site ([B, T, …] or [B, H, T, …]). */
function locate(site: string, shape: number[], i: number): { b: number; t: number } {
  const perBatch = shape.slice(1).reduce((p, n) => p * n, 1);
  const tAxis = 1 + (siteAxes(site)?.indexOf('position') as number);
  const inner = shape.slice(tAxis + 1).reduce((p, n) => p * n, 1);
  return { b: Math.floor(i / perBatch), t: Math.floor(i / inner) % (shape[tAxis] as number) };
}

/** Every site that fires before `site` is bit-identical between the runs. */
function expectUpstreamUnchanged(base: Capture, run: Capture, site: string) {
  const upstream = base.order.slice(0, base.order.indexOf(site));
  expect(upstream.length).toBe(SITES.indexOf(site));
  for (const s of upstream) expect(identical(get(run, s).data, get(base, s).data), s).toBe(true);
}

/**
 * At `site`, the run differs from the base exactly where `target(i)` is
 * true, and there equals `expected(i)` bit for bit. Returns how many
 * elements were targeted.
 */
function expectOnlyTargets(
  base: Capture,
  run: Capture,
  site: string,
  target: (i: number) => boolean,
  expected: (i: number, before: number) => number,
): number {
  const before = get(base, site).data;
  const after = get(run, site).data;
  let targeted = 0;
  const wrong: string[] = [];
  for (let i = 0; i < before.length; i++) {
    const want = target(i) ? Math.fround(expected(i, before[i] as number)) : (before[i] as number);
    if (target(i)) targeted++;
    if (!Object.is(after[i], want) && wrong.length < 5)
      wrong.push(`${i}: ${after[i]} ≠ ${want}${target(i) ? '' : ' (not targeted)'}`);
  }
  expect(wrong, site).toEqual([]);
  return targeted;
}

const logitsChange = (base: Capture, run: Capture) =>
  !identical(get(run, 'hook_logits').data, get(base, 'hook_logits').data);

describe('ablation changes exactly the intended activations (806)', () => {
  const base = capture();
  const neuronMeans = Float64Array.from({ length: dFF }, (_, n) => Math.sin(n) / 3);
  const headMeans = Float64Array.from({ length: nHead * dHead }, (_, i) => Math.cos(i) / 2);

  it('neurons, in every layer and mode: only the chosen entries at hook_post change, nothing upstream', () => {
    const neurons = [0, 7, dFF - 1];
    for (let layer = 0; layer < nLayer; layer++) {
      const site = `blocks.${layer}.mlp.hook_post`;
      const modes = [
        ['zero', () => 0],
        ['mean', (n: number) => neuronMeans[n] as number],
        [{ value: 2.5 }, () => 2.5],
      ] as const;
      for (const [mode, value] of modes) {
        const run = capture([ablateNeurons(layer, neurons, mode, { means: neuronMeans })]);
        expectUpstreamUnchanged(base, run, site);
        const targeted = expectOnlyTargets(
          base,
          run,
          site,
          (i) => neurons.includes(i % dFF),
          (i) => value(i % dFF),
        );
        expect(targeted).toBe(B * T * neurons.length);
        expect(logitsChange(base, run), `${site} ${JSON.stringify(mode)}`).toBe(true);
      }
    }
  });

  it('heads, every head of every layer: only that head’s z changes; its pattern and everything upstream do not', () => {
    for (let layer = 0; layer < nLayer; layer++) {
      const site = `blocks.${layer}.attn.hook_z`;
      for (let head = 0; head < nHead; head++) {
        for (const mode of ['zero', 'mean'] as const) {
          const run = capture([ablateHeads(layer, [head], mode, { means: headMeans })]);
          expectUpstreamUnchanged(base, run, site);
          // [B, H, T, d_head]: the head index of flat index i.
          const headOf = (i: number) => Math.floor(i / (T * dHead)) % nHead;
          const targeted = expectOnlyTargets(
            base,
            run,
            site,
            (i) => headOf(i) === head,
            (i) => (mode === 'zero' ? 0 : (headMeans[head * dHead + (i % dHead)] as number)),
          );
          expect(targeted).toBe(B * T * dHead);
          expect(logitsChange(base, run)).toBe(true);
        }
      }
    }
  });

  it('ablating an empty selection changes no bit anywhere', () => {
    for (const hooks of [[ablateNeurons(1, [])], [ablateHeads(0, [])]] as HookSpec[][]) {
      const run = capture(hooks);
      for (const s of SITES) expect(identical(get(run, s).data, get(base, s).data), s).toBe(true);
    }
  });
});

/** A seeded direction at `site`, built by hand so every site can be steered. */
function directionAt(site: string, seed: string): Direction {
  const r = new Rng(seed);
  const vector = Float64Array.from({ length: dModel }, () => r.normal());
  return {
    site,
    vector,
    norm: Math.hypot(...vector),
    activationNorm: 1,
    nA: 1,
    nB: 1,
    position: 'mean',
  };
}

const STEERABLE = SITES.filter((s) => siteAxes(s)?.join() === 'position,d_model');

describe('steering modifies only the intended location (806)', () => {
  const base = capture();

  it('at every [position, d_model] site: + scale · direction exactly, everything upstream bit-identical', () => {
    expect(STEERABLE).toContain('hook_embed');
    expect(STEERABLE).toContain(`blocks.${nLayer - 1}.mlp.hook_out`);
    expect(STEERABLE).toContain('ln_f.hook_normalized');
    for (const site of STEERABLE) {
      const direction = directionAt(site, site);
      for (const scale of [1.7, -0.3]) {
        const run = capture([steer(direction, scale)]);
        expectUpstreamUnchanged(base, run, site);
        const targeted = expectOnlyTargets(
          base,
          run,
          site,
          () => true,
          (i, before) => before + scale * (direction.vector[i % dModel] as number),
        );
        expect(targeted).toBe(B * T * dModel);
        expect(logitsChange(base, run), site).toBe(true);
      }
    }
  });

  it('two steering hooks on different sites each add their own vector, in order', () => {
    const a = directionAt('blocks.0.hook_resid_mid', 'a');
    const b = directionAt('blocks.1.hook_resid_pre', 'b');
    const onlyA = capture([steer(a, 2)]);
    const both = capture([steer(a, 2), steer(b, -1)]);
    expectUpstreamUnchanged(onlyA, both, b.site);
    expectOnlyTargets(
      onlyA,
      both,
      b.site,
      () => true,
      (i, before) => before - (b.vector[i % dModel] as number),
    );
  });
});

describe('steering from a position preserves causality (806)', () => {
  const base = capture();

  it('positions before the start are bit-identical at every site downstream, up to the logits', () => {
    for (const site of [
      'hook_embed',
      'blocks.0.hook_resid_mid',
      `blocks.${nLayer - 1}.attn.hook_out`,
    ]) {
      const direction = directionAt(site, `causal ${site}`);
      for (const from of [1, 5, T - 1]) {
        const run = capture([steer(direction, 3, { from })]);
        expectUpstreamUnchanged(base, run, site);
        // At the steered site: positions ≥ from get + 3 · direction, earlier ones nothing.
        const { shape } = get(base, site);
        expectOnlyTargets(
          base,
          run,
          site,
          (i) => locate(site, shape, i).t >= from,
          (i, before) => before + 3 * (direction.vector[i % dModel] as number),
        );
        // Downstream (every later site, including attention patterns and logits):
        // each element at a position < from is unchanged.
        const downstream = base.order.slice(base.order.indexOf(site) + 1);
        let changedLater = 0;
        for (const s of downstream) {
          const before = get(base, s).data;
          const after = get(run, s).data;
          const sh = get(base, s).shape;
          for (let i = 0; i < before.length; i++) {
            const { t } = locate(s, sh, i);
            if (t < from) {
              if (!Object.is(after[i], before[i]))
                throw new Error(`${s}[${i}] at position ${t} < ${from} changed`);
            } else if (!Object.is(after[i], before[i])) changedLater++;
          }
        }
        expect(changedLater, `${site} from ${from}`).toBeGreaterThan(0);
        // The logits at the last earlier position are therefore the same next-token prediction.
        expect(logitsChange(base, run)).toBe(true);
      }
    }
  });

  it('steering from position 0 is the same as steering everywhere', () => {
    const direction = directionAt('blocks.1.hook_resid_pre', 'zero');
    const a = capture([steer(direction, 2)]);
    const b = capture([steer(direction, 2, { from: 0 })]);
    for (const s of SITES) expect(identical(get(a, s).data, get(b, s).data), s).toBe(true);
  });
});

describe('hooks are fully removed after their scope (806)', () => {
  const text = 'Now is the winter of our';
  const genOptions = { maxNewTokens: 10, temperature: 1, seed: 4, stopAtEot: false };
  const clean = () => ({
    run: capture(),
    gen: generate(model, tokenizer, text, genOptions).ids,
    rec: record(model, tokenizer, [text], { sites: () => true }),
  });
  const expectSameAsBefore = (
    before: ReturnType<typeof clean>,
    after: ReturnType<typeof clean>,
  ) => {
    expect(model.hooks.size).toBe(0);
    for (const s of SITES) {
      expect(identical(get(after.run, s).data, get(before.run, s).data), s).toBe(true);
      expect(
        identical(
          Float32Array.from(after.rec.get(s, 0).data),
          Float32Array.from(before.rec.get(s, 0).data),
        ),
        s,
      ).toBe(true);
    }
    expect(after.gen).toEqual(before.gen);
  };
  const interventions: HookSpec[] = [
    ablateNeurons(0, [3, 9]),
    ablateHeads(1, [0], 'mean', { means: new Float64Array(nHead * dHead).fill(0.25) }),
    steer(directionAt('blocks.0.hook_resid_post', 'scope'), 2, { from: 2 }),
  ];

  it('a clean run after scoped interventions is bit-identical to one before any hook was added', () => {
    expect(model.hooks.size).toBe(0);
    const before = clean();
    const during = model.hooks.scoped(interventions, () => {
      expect(model.hooks.size).toBe(interventions.length);
      return capture();
    });
    expect(logitsChange(before.run, during)).toBe(true); // the hooks were active inside
    expectSameAsBefore(before, clean());
  });

  it('every analysis that takes hooks removes them again, also when a hook throws', () => {
    const before = clean();
    const direction = meanDifferenceDirection(
      model,
      tokenizer,
      'blocks.0.hook_resid_post',
      ['summer by this sun'],
      ['winter of our discontent'],
    );
    generate(model, tokenizer, text, { ...genOptions, hooks: interventions });
    compareNextToken(model, tokenizer, text, interventions, { targets: [' of'] });
    generationDiff(model, tokenizer, text, interventions, genOptions);
    meanLoss(model, tokens, interventions, { seqLen: nCtx, maxBatches: 1 });
    nextTokenMass(model, tokenizer, [text], [' of'], [steer(direction, 4)]);
    record(model, tokenizer, [text], { sites: /hook_resid/ });
    ablationProbe(model, tokenizer, tokens, {
      prompt: text,
      layer: 1,
      component: 'neurons',
      indices: [1],
      mode: 'mean',
      targets: [],
      generation: { maxNewTokens: 4, temperature: 1, topK: 10, seed: 1 },
      meanBatches: 1,
    });
    steeringProbe(model, tokenizer, {
      layer: 0,
      groupA: ['summer by this sun'],
      groupB: ['winter of our discontent'],
      scale: 2,
      prompt: text,
      generation: { maxNewTokens: 4, temperature: 1, topK: 10, seed: 1 },
      controlSeed: 'c',
    });
    let calls = 0;
    const failing: HookSpec = [
      /hook_resid_post/,
      () => {
        if (++calls === 3) throw new Error('hook failed');
        return undefined;
      },
    ];
    expect(() =>
      generate(model, tokenizer, text, { ...genOptions, hooks: [...interventions, failing] }),
    ).toThrow('hook failed');
    expect(() =>
      model.hooks.scoped(interventions, () => {
        throw new Error('analysis failed');
      }),
    ).toThrow('analysis failed');
    expectSameAsBefore(before, clean());
  });
});
