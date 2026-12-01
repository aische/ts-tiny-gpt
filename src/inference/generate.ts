/**
 * Autoregressive text generation (spec §8):
 *
 *   1. tokenize the prompt
 *   2. take the last nCtx tokens as context (learned position embeddings
 *      exist only for positions 0 … nCtx − 1, so older tokens drop out)
 *   3. compute the next-token logits
 *   4. turn them into probabilities (temperature, top-k, top-p)
 *   5. draw or pick the next token
 *   6. append it to the context
 *   7. repeat until `maxNewTokens`, or until <|endoftext|> if `stopAtEot`
 *
 * Each step recomputes the whole context (at most 128 tokens). A KV cache
 * would avoid that, but it isn't needed at this size.
 *
 * Every step records the token's probability and the model's top
 * alternatives, so a UI can show what else could have come next. Hooks are
 * active for the whole generation, so ablation and steering (802, 803)
 * reuse this function.
 */
import type { GPT } from '../model/gpt';
import type { Hook, SiteMatcher } from '../nn/hooks';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { Rng, type Seed } from '../util/rng';
import { argmax, distribution, type SamplingOptions } from './sampling';

export interface GenerateOptions extends SamplingOptions {
  /** Number of tokens to generate (at most). */
  maxNewTokens: number;
  /** Seed of the sampling Rng (its "sample" stream, D-9). Default 0. Ignored if `rng` is given. */
  seed?: Seed;
  /** Use this Rng instead (e.g. to continue a sequence of generations). */
  rng?: Rng;
  /** Stop when the model produces <|endoftext|> (default true). */
  stopAtEot?: boolean;
  /** Hooks active during the whole generation (e.g. an ablation). */
  hooks?: readonly (readonly [SiteMatcher, Hook])[];
  /** Called after each token with the text it completes (may be empty mid-character). */
  onToken?: (textDelta: string, step: GenerationStep) => void;
  /** How many of the model's most likely tokens to record per step (default 5). */
  alternatives?: number;
}

export interface GenerationStep {
  id: number;
  /** The model's probability of this token (softmax of the raw logits, temperature 1). */
  prob: number;
  /** Its probability in the distribution it was drawn from (after temperature, top-k, top-p). */
  sampledProb: number;
  /** The model's most likely tokens at this step, most likely first. */
  alternatives: { id: number; prob: number }[];
  /** Tokens of context the model saw (≤ nCtx). */
  contextLength: number;
}

export interface GenerationResult {
  promptIds: number[];
  /** Generated token ids (without a final <|endoftext|> when generation stopped on it). */
  ids: number[];
  /** Generated text (not including the prompt). */
  text: string;
  steps: GenerationStep[];
  stopReason: 'length' | 'eot';
}

export function generate(
  model: GPT,
  tokenizer: Tokenizer,
  prompt: string | readonly number[],
  options: GenerateOptions,
): GenerationResult {
  const {
    maxNewTokens,
    seed = 0,
    stopAtEot = true,
    hooks = [],
    onToken,
    alternatives = 5,
  } = options;
  if (!(Number.isInteger(maxNewTokens) && maxNewTokens >= 0)) {
    throw new RangeError(`generate: maxNewTokens must be an integer >= 0, got ${maxNewTokens}`);
  }
  if (tokenizer.vocabSize !== model.config.vocabSize) {
    throw new RangeError(
      `generate: tokenizer has ${tokenizer.vocabSize} tokens, model ${model.config.vocabSize}`,
    );
  }
  const promptIds = typeof prompt === 'string' ? tokenizer.encode(prompt) : [...prompt];
  if (promptIds.length === 0) {
    throw new RangeError(
      'generate: the prompt is empty; the model needs at least one token of context',
    );
  }
  const rng = options.rng ?? new Rng(seed).fork('sample');
  const sampling: SamplingOptions = {
    ...(options.temperature !== undefined ? { temperature: options.temperature } : {}),
    ...(options.topK !== undefined ? { topK: options.topK } : {}),
    ...(options.topP !== undefined ? { topP: options.topP } : {}),
  };
  const { nCtx } = model.config;
  const eot = tokenizer.eotId;
  const context = [...promptIds];
  const ids: number[] = [];
  const steps: GenerationStep[] = [];
  const stream = tokenizer.decodeStream();
  let stopReason: GenerationResult['stopReason'] = 'length';

  model.hooks.scoped(hooks, () => {
    while (ids.length < maxNewTokens) {
      const window = context.slice(-nCtx);
      const logits = model.predictNext(window);
      const modelProbs = distribution(logits);
      const sampled = distribution(logits, sampling);
      // The same choice `sample()` makes: argmax when greedy, else one draw from the Rng.
      const id = sampling.temperature === 0 ? argmax(sampled) : rng.choiceWeighted(sampled);
      const step: GenerationStep = {
        id,
        prob: modelProbs[id] as number,
        sampledProb: sampled[id] as number,
        alternatives: topAlternatives(modelProbs, alternatives),
        contextLength: window.length,
      };
      steps.push(step);
      if (stopAtEot && id === eot) {
        stopReason = 'eot';
        break;
      }
      ids.push(id);
      context.push(id);
      onToken?.(stream.push(id), step);
    }
  });
  const rest = stream.flush();
  if (rest && onToken) onToken(rest, steps.at(-1) as GenerationStep);
  return { promptIds, ids, text: tokenizer.decode(ids), steps, stopReason };
}

function topAlternatives(p: Float64Array, n: number): { id: number; prob: number }[] {
  const best: { id: number; prob: number }[] = [];
  for (let id = 0; id < p.length; id++) {
    const prob = p[id] as number;
    if (best.length < n || prob > (best.at(-1) as { prob: number }).prob) {
      best.push({ id, prob });
      best.sort((a, b) => b.prob - a.prob || a.id - b.id);
      if (best.length > n) best.pop();
    }
  }
  return best;
}
