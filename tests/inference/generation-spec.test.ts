/**
 * Spec §13 "Generation tests" (issue 604), one block per requirement:
 * valid token ids, context limits, temperature, decoding.
 */
import { describe, expect, it, vi } from 'vitest';
import { generate } from '../../src/inference/generate';
import { distribution } from '../../src/inference/sampling';
import { TEST_TINY_CONFIG, withVocab } from '../../src/model/config';
import { GPT } from '../../src/model/gpt';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';

const tokenizer = new Tokenizer(
  trainBpe('Thou art more lovely and more temperate: ünïcödé and 😀 too. '.repeat(8), {
    vocabSize: 300,
    specialTokens: [END_OF_TEXT],
  }),
);
const V = tokenizer.vocabSize;
const model = new GPT(withVocab(TEST_TINY_CONFIG, V), { seed: 'spec-13' });
// Untrained logits are nearly flat (init std 0.02). Scaling the tied embedding
// makes them peaked, like a trained model's, so temperature has something to change.
for (let i = 0; i < model.wte.numel; i++) model.wte.data[i] = (model.wte.data[i] as number) * 40;
const nCtx = model.config.nCtx;

const settings = [
  { temperature: 0 },
  { temperature: 0.5 },
  { temperature: 1 },
  { temperature: 3 },
  { temperature: 1, topK: 5 },
  { temperature: 1, topP: 0.5 },
  { temperature: 2, topK: 50, topP: 0.9 },
];

describe('spec §13: generated token ids are valid', () => {
  it('are integers in [0, V) for every sampling setting and seed', () => {
    let total = 0;
    for (const s of settings) {
      for (const seed of [1, 2, 3]) {
        const { ids, steps } = generate(model, tokenizer, 'Thou', {
          ...s,
          seed,
          maxNewTokens: 40,
          stopAtEot: false,
        });
        for (const id of ids) {
          expect(Number.isInteger(id) && id >= 0 && id < V).toBe(true);
        }
        expect(steps.map((st) => st.id)).toEqual(ids);
        total += ids.length;
      }
    }
    expect(total).toBe(settings.length * 3 * 40);
  });

  it('never include a token whose logit a hook masks with -Infinity', () => {
    // Allow only the 256 byte tokens: every merged token and <|endoftext|> is masked.
    const { ids } = generate(model, tokenizer, 'Thou', {
      maxNewTokens: 100,
      temperature: 3,
      seed: 4,
      hooks: [
        [
          'hook_logits',
          (logits) => {
            const out = logits.clone();
            for (let id = 256; id < V; id++) out.data[id] = Number.NEGATIVE_INFINITY;
            return out;
          },
        ],
      ],
    });
    expect(ids).toHaveLength(100);
    expect(ids.every((id) => id < 256)).toBe(true);
  });
});

describe('spec §13: generation respects context limits', () => {
  it('never passes more than nCtx positions to the model, however long prompt and output get', () => {
    const spy = vi.spyOn(model, 'predictNext');
    try {
      const prompt = Array.from({ length: 3 * nCtx }, (_, i) => (i * 7) % 256);
      const maxNewTokens = 2 * nCtx;
      const { ids } = generate(model, tokenizer, prompt, {
        maxNewTokens,
        stopAtEot: false,
        seed: 5,
      });
      const lengths = spy.mock.calls.map(([context]) => context.length);
      expect(lengths).toEqual(new Array(maxNewTokens).fill(nCtx));
      // …and the context is always the most recent tokens.
      const all = [...prompt, ...ids];
      spy.mock.calls.forEach(([context], step) => {
        const end = prompt.length + step;
        expect(Array.from(context)).toEqual(all.slice(end - nCtx, end));
      });

      spy.mockClear();
      generate(model, tokenizer, [1, 2, 3], { maxNewTokens: nCtx + 5, stopAtEot: false, seed: 6 });
      expect(spy.mock.calls.map(([c]) => c.length)).toEqual(
        Array.from({ length: nCtx + 5 }, (_, i) => Math.min(3 + i, nCtx)),
      );
    } finally {
      spy.mockRestore();
    }
  });
});

describe('spec §13: temperature changes sampling behaviour', () => {
  /** Mean entropy of the sampling distribution, and mean model surprisal of the chosen tokens. */
  function stats(temperature: number) {
    let entropy = 0;
    let surprisal = 0;
    let n = 0;
    for (const seed of [1, 2, 3, 4, 5]) {
      const { promptIds, ids, steps } = generate(model, tokenizer, 'Thou art', {
        temperature,
        seed,
        maxNewTokens: 30,
        stopAtEot: false,
      });
      const context = [...promptIds];
      ids.forEach((id, i) => {
        const p = distribution(model.predictNext(context.slice(-nCtx)), { temperature });
        entropy -= p.reduce((s, x) => (x > 0 ? s + x * Math.log(x) : s), 0);
        surprisal -= Math.log((steps[i] as { prob: number }).prob);
        context.push(id);
        n++;
      });
    }
    return { entropy: entropy / n, surprisal: surprisal / n };
  }

  it('raises the entropy of the sampling distribution and the surprisal of chosen tokens', () => {
    const results = [0.25, 0.5, 1, 2, 4].map(stats);
    for (let i = 1; i < results.length; i++) {
      expect(results[i]?.entropy).toBeGreaterThan(results[i - 1]?.entropy as number);
      // At low temperatures the same tokens may be chosen, so surprisal can stay equal.
      expect(results[i]?.surprisal).toBeGreaterThanOrEqual(results[i - 1]?.surprisal as number);
    }
    const [coldest, hottest] = [results[0], results.at(-1)] as { surprisal: number }[];
    expect(hottest?.surprisal).toBeGreaterThan(2 * (coldest?.surprisal as number));
  });

  it('approaches greedy as the temperature goes to 0', () => {
    const run = (temperature: number) =>
      generate(model, tokenizer, 'Thou art', {
        temperature,
        seed: 9,
        maxNewTokens: 40,
        stopAtEot: false,
      }).ids;
    const greedy = run(0);
    expect(run(1e-3)).toEqual(greedy);
    expect(run(1.5)).not.toEqual(greedy);
  });
});

describe('spec §13: output can be decoded correctly', () => {
  it('returns text equal to decode(ids), well-formed, and stable under re-encoding', () => {
    for (const s of settings) {
      for (const seed of [1, 2]) {
        const { ids, text } = generate(model, tokenizer, 'Thou', { ...s, seed, maxNewTokens: 60 });
        expect(text).toBe(tokenizer.decode(ids));
        // Byte-level tokens can split or garble characters; decoding still gives a
        // well-formed string (invalid bytes become U+FFFD, never lone surrogates)…
        expect(text.isWellFormed()).toBe(true);
        // …that the tokenizer reproduces exactly.
        expect(tokenizer.decode(tokenizer.encode(text))).toBe(text);
      }
    }
  });

  it('keeps a prompt with accents and emoji intact', () => {
    const prompt = 'ünïcödé 😀\n';
    const { promptIds, text } = generate(model, tokenizer, prompt, { maxNewTokens: 10, seed: 1 });
    expect(tokenizer.decode(promptIds)).toBe(prompt);
    expect(tokenizer.decode([...promptIds, ...tokenizer.encode(text)])).toBe(prompt + text);
  });
});
