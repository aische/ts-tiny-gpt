import { describe, expect, it } from 'vitest';
import { generate } from '../../src/inference/generate';
import { argmax, distribution, sample } from '../../src/inference/sampling';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import type { Hook } from '../../src/nn/hooks';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import { Rng } from '../../src/util/rng';

const tokenizer = new Tokenizer(
  trainBpe('Now is the winter of our discontent, made glorious summer. '.repeat(10), {
    vocabSize: 280,
    specialTokens: [END_OF_TEXT],
  }),
);
// nCtx 16: long prompts and generations cross the context limit quickly.
const model = new GPT(withVocab(TEST_TINY_CONFIG, tokenizer.vocabSize), { seed: 'generate' });
const nCtx = model.config.nCtx;
const eot = tokenizer.eotId as number;

describe('generate', () => {
  it('follows the spec loop: last nCtx tokens → logits → sampling → append (reference loop)', () => {
    const prompt = 'Now is the winter of our discontent, made glorious summer by this sun';
    const promptIds = tokenizer.encode(prompt);
    expect(promptIds.length).toBeGreaterThan(nCtx); // the prompt alone is cropped
    const options = { temperature: 0.9, topK: 50, topP: 0.95, maxNewTokens: 40, stopAtEot: false };
    const result = generate(model, tokenizer, prompt, { ...options, seed: 7 });

    // The same loop written out by hand.
    const rng = new Rng(7).fork('sample');
    const context = [...promptIds];
    const expected: number[] = [];
    for (let i = 0; i < options.maxNewTokens; i++) {
      const id = sample(model.predictNext(context.slice(-nCtx)), { ...options, rng });
      expected.push(id);
      context.push(id);
    }
    expect(result.ids).toEqual(expected);
    expect(result.promptIds).toEqual(promptIds);
    expect(result.text).toBe(tokenizer.decode(expected));
    expect(result.stopReason).toBe('length');
    expect(promptIds.length + result.ids.length).toBeGreaterThan(2 * nCtx);
    expect(result.steps.every((s) => s.contextLength === nCtx)).toBe(true);
  });

  it('never shows the model more than nCtx tokens (checked through a hook)', () => {
    const lengths: number[] = [];
    generate(model, tokenizer, 'Now', {
      maxNewTokens: 30,
      stopAtEot: false,
      hooks: [
        [
          'hook_embed',
          (x) => {
            lengths.push(x.shape[1] as number);
            return undefined;
          },
        ],
      ],
    });
    expect(lengths[0]).toBe(tokenizer.encode('Now').length);
    expect(Math.max(...lengths)).toBe(nCtx);
    expect(lengths).toHaveLength(30);
    expect(model.hooks.size).toBe(0); // the hooks were only active during generation
  });

  it('is reproducible: same seed and settings give the same text', () => {
    const run = (seed: number) =>
      generate(model, tokenizer, 'Now is', {
        maxNewTokens: 25,
        temperature: 1.2,
        seed,
        stopAtEot: false,
      }).ids;
    expect(run(1)).toEqual(run(1));
    expect(run(1)).not.toEqual(run(2));
  });

  it('greedy (temperature 0) picks the argmax every step', () => {
    const result = generate(model, tokenizer, 'Now is', {
      maxNewTokens: 20,
      temperature: 0,
      stopAtEot: false,
    });
    const context = tokenizer.encode('Now is');
    for (const id of result.ids) {
      expect(id).toBe(argmax(model.predictNext(context.slice(-nCtx))));
      context.push(id);
    }
    expect(result.steps.every((s) => s.sampledProb === 1)).toBe(true);
  });

  it('records each token’s probability and the model’s top alternatives', () => {
    const result = generate(model, tokenizer, 'Now is', {
      maxNewTokens: 10,
      topK: 5,
      alternatives: 3,
      stopAtEot: false,
    });
    const context = tokenizer.encode('Now is');
    for (const step of result.steps) {
      const p = distribution(model.predictNext(context.slice(-nCtx)));
      expect(step.prob).toBeCloseTo(p[step.id] as number, 12);
      expect(step.sampledProb).toBeGreaterThanOrEqual(step.prob); // top-k renormalizes upward
      expect(step.alternatives.map((a) => a.id)).toEqual(
        [...p.keys()].sort((a, b) => (p[b] as number) - (p[a] as number) || a - b).slice(0, 3),
      );
      context.push(step.id);
    }
  });

  it('stops at <|endoftext|> when asked, and generates through it otherwise', () => {
    // A hook that makes <|endoftext|> by far the most likely token once 4 tokens are generated.
    let calls = 0;
    const forceEot = (): readonly [string, Hook] => [
      'hook_logits',
      (logits) => {
        calls++;
        if (calls <= 4) return undefined;
        const out = logits.clone();
        out.data[eot] = 100;
        return out;
      },
    ];
    calls = 0;
    const stopped = generate(model, tokenizer, 'Now', { maxNewTokens: 20, hooks: [forceEot()] });
    expect(stopped.stopReason).toBe('eot');
    expect(stopped.ids).toHaveLength(4);
    expect(stopped.ids).not.toContain(eot);
    expect(stopped.steps.at(-1)?.id).toBe(eot);

    calls = 0;
    const through = generate(model, tokenizer, 'Now', {
      maxNewTokens: 8,
      stopAtEot: false,
      hooks: [forceEot()],
    });
    expect(through.stopReason).toBe('length');
    expect(through.ids.slice(4)).toEqual([eot, eot, eot, eot]);
  });

  it('streams text deltas that add up to the decoded text, even through broken UTF-8', () => {
    // An untrained model emits arbitrary bytes, so characters are often split or invalid.
    for (const seed of [1, 2, 3]) {
      const deltas: string[] = [];
      const result = generate(model, tokenizer, 'Now', {
        maxNewTokens: 60,
        temperature: 2,
        seed,
        stopAtEot: false,
        onToken: (delta) => deltas.push(delta),
      });
      expect(deltas.join('')).toBe(result.text);
    }
  });

  it('handles edge cases', () => {
    expect(generate(model, tokenizer, 'Now', { maxNewTokens: 0 }).ids).toEqual([]);
    expect(
      generate(model, tokenizer, [5, 6, 7], { maxNewTokens: 2, stopAtEot: false }).promptIds,
    ).toEqual([5, 6, 7]);
    expect(() => generate(model, tokenizer, '', { maxNewTokens: 5 })).toThrow(/prompt is empty/);
    expect(() => generate(model, tokenizer, 'Now', { maxNewTokens: -1 })).toThrow(/maxNewTokens/);
    const other = new Tokenizer({ merges: [] });
    expect(() => generate(model, other, 'Now', { maxNewTokens: 1 })).toThrow(/tokenizer has 256/);
  });
});
