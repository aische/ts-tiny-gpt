/**
 * Ablation (spec §9.5, issue 802): switch components off and measure what
 * changes. Recording shows what correlates with an output; ablation tests
 * whether a component causes it.
 *
 * A neuron is ablated at `blocks.<l>.mlp.hook_post` (after GELU), a head at
 * `blocks.<l>.attn.hook_z` (its weighted values, before the output
 * projection mixes the heads). Modes:
 *   - 'zero':  set it to 0
 *   - 'mean':  set it to its mean activation over a dataset (removes the
 *              information it carries while keeping its average contribution,
 *              usually the fairer test, since 0 can itself be an unusual value)
 *   - { value }: set it to a fixed value
 *
 * The hooks copy the activation and change only the chosen entries. They are
 * meant for inference: no gradient flows through an ablated site.
 */
import { noGrad } from '../autograd/graph';
import { type GenerateOptions, generate } from '../inference/generate';
import { distribution } from '../inference/sampling';
import type { GPT } from '../model/gpt';
import type { Hook, SiteMatcher } from '../nn/hooks';
import type { Tensor } from '../tensor/tensor';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { evalBatches } from '../training/batching';

export type AblationMode = 'zero' | 'mean' | { value: number };
export type HookSpec = readonly [SiteMatcher, Hook];

function valueFor(mode: AblationMode, mean: (() => number) | undefined, what: string): number {
  if (mode === 'zero') return 0;
  if (mode === 'mean') {
    if (!mean) throw new RangeError(`mean ablation of ${what} needs mean activations`);
    return mean();
  }
  return mode.value;
}

/**
 * Hook that sets MLP neurons of one layer to 0, their mean, or a value.
 * `means` (length d_ff) are the layer's mean activations, e.g. from a neuron sweep.
 */
export function ablateNeurons(
  layer: number,
  neurons: readonly number[],
  mode: AblationMode = 'zero',
  options: { means?: ArrayLike<number> } = {},
): HookSpec {
  const site = `blocks.${layer}.mlp.hook_post`;
  const hook: Hook = (act) => {
    const dFF = act.shape.at(-1) as number;
    for (const n of neurons) {
      if (!Number.isInteger(n) || n < 0 || n >= dFF)
        throw new RangeError(`neuron ${n} not in 0..${dFF - 1}`);
    }
    const values = neurons.map((n) =>
      valueFor(
        mode,
        options.means ? () => options.means?.[n] as number : undefined,
        `neuron ${layer}.${n}`,
      ),
    );
    const out = act.clone();
    const rows = act.numel / dFF;
    for (let r = 0; r < rows; r++) {
      neurons.forEach((n, j) => {
        out.data[r * dFF + n] = values[j] as number;
      });
    }
    return out;
  };
  return [site, hook];
}

/**
 * Hook that ablates attention heads of one layer at `hook_z` ([B, H, T, d_head]).
 * `means` (length H · d_head) is each head's mean z vector.
 */
export function ablateHeads(
  layer: number,
  heads: readonly number[],
  mode: AblationMode = 'zero',
  options: { means?: ArrayLike<number> } = {},
): HookSpec {
  const site = `blocks.${layer}.attn.hook_z`;
  const hook: Hook = (act) => {
    const [B, H, T, D] = act.shape as [number, number, number, number];
    for (const h of heads)
      if (!Number.isInteger(h) || h < 0 || h >= H)
        throw new RangeError(`head ${h} not in 0..${H - 1}`);
    if (mode === 'mean' && !options.means)
      throw new RangeError(`mean ablation of heads needs mean activations`);
    const out = act.clone();
    for (let b = 0; b < B; b++) {
      for (const h of heads) {
        for (let t = 0; t < T; t++) {
          const base = ((b * H + h) * T + t) * D;
          for (let i = 0; i < D; i++) {
            out.data[base + i] =
              mode === 'zero'
                ? 0
                : mode === 'mean'
                  ? (options.means?.[h * D + i] as number)
                  : mode.value;
          }
        }
      }
    }
    return out;
  };
  return [site, hook];
}

/**
 * Mean activation of a site over a token stream (non-overlapping windows), per
 * entry of its last axis, and per head for per-head sites: length d_ff for
 * `mlp.hook_post`, H · d_head for `attn.hook_z`.
 */
export function siteMeans(
  model: GPT,
  tokens: ArrayLike<number>,
  site: string,
  options: { seqLen?: number; maxBatches?: number; batchSize?: number } = {},
): Float64Array {
  const { seqLen = model.config.nCtx, maxBatches = 4, batchSize = 8 } = options;
  let sums: Float64Array | null = null;
  let count = 0;
  noGrad(() => {
    for (const batch of evalBatches(tokens, batchSize, seqLen, maxBatches)) {
      model.hooks.scoped(
        [
          [
            site,
            (act) => {
              const perHead = act.shape.length === 4;
              const [B, H, T, D] = perHead
                ? (act.shape as number[])
                : [act.shape[0], 1, act.shape[1], act.shape[2]];
              const width = (H as number) * (D as number);
              sums ??= new Float64Array(width);
              const s = sums;
              for (let b = 0; b < (B as number); b++) {
                for (let h = 0; h < (H as number); h++) {
                  for (let t = 0; t < (T as number); t++) {
                    const base = ((b * (H as number) + h) * (T as number) + t) * (D as number);
                    for (let i = 0; i < (D as number); i++)
                      s[h * (D as number) + i] =
                        (s[h * (D as number) + i] as number) + (act.data[base + i] as number);
                  }
                }
              }
              count += (B as number) * (T as number);
              return undefined;
            },
          ],
        ],
        () => model.forward(batch.inputs, { B: batch.batchSize, T: batch.seqLen }),
      );
    }
  });
  if (!sums) throw new RangeError(`no activations recorded at ${site}`);
  return (sums as Float64Array).map((v) => v / count);
}

export interface TokenChange {
  token: string;
  id: number;
  base: number;
  ablated: number;
}

export interface NextTokenComparison {
  /** KL(base ‖ ablated) in nats: how much the ablated distribution misses the original. */
  kl: number;
  /** Whether the most likely next token changed. */
  argmaxChanged: boolean;
  baseTop: TokenChange[];
  ablatedTop: TokenChange[];
  /** Tokens whose probability changed most (either way). */
  biggestChanges: TokenChange[];
  /** Requested target tokens: probabilities, logits and ranks before and after. */
  targets: (TokenChange & {
    logitBase: number;
    logitAblated: number;
    rankBase: number;
    rankAblated: number;
  })[];
}

const rankOf = (p: ArrayLike<number>, id: number) => {
  let rank = 1;
  for (let i = 0; i < p.length; i++) if ((p[i] as number) > (p[id] as number)) rank++;
  return rank;
};

/** Next-token prediction after `prompt`, with and without the hooks. */
export function compareNextToken(
  model: GPT,
  tokenizer: Tokenizer,
  prompt: string,
  hooks: readonly HookSpec[],
  options: { targets?: string[]; k?: number } = {},
): NextTokenComparison {
  const { targets = [], k = 10 } = options;
  const ids = tokenizer.encode(prompt).slice(-model.config.nCtx);
  const baseLogits = model.predictNext(ids);
  const ablLogits = model.hooks.scoped(hooks, () => model.predictNext(ids));
  const p = distribution(baseLogits);
  const q = distribution(ablLogits);
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = p[i] as number;
    if (pi > 0) kl += pi * Math.log(pi / (q[i] as number));
  }
  const change = (id: number): TokenChange => ({
    token: tokenizer.decode([id]),
    id,
    base: p[id] as number,
    ablated: q[id] as number,
  });
  const top = (d: Float64Array) =>
    [...d.keys()]
      .sort((a, b) => (d[b] as number) - (d[a] as number) || a - b)
      .slice(0, k)
      .map(change);
  const baseTop = top(p);
  const ablatedTop = top(q);
  const biggestChanges = [...p.keys()]
    .sort(
      (a, b) =>
        Math.abs((q[b] as number) - (p[b] as number)) -
          Math.abs((q[a] as number) - (p[a] as number)) || a - b,
    )
    .slice(0, k)
    .map(change);
  return {
    kl: Math.max(0, kl),
    argmaxChanged: baseTop[0]?.id !== ablatedTop[0]?.id,
    baseTop,
    ablatedTop,
    biggestChanges,
    targets: targets.map((t) => {
      const tid = tokenizer.encode(t, { allowSpecial: false });
      if (tid.length !== 1)
        throw new RangeError(`target "${t}" is ${tid.length} tokens; use a single token`);
      const id = tid[0] as number;
      return {
        ...change(id),
        logitBase: baseLogits[id] as number,
        logitAblated: ablLogits[id] as number,
        rankBase: rankOf(p, id),
        rankAblated: rankOf(q, id),
      };
    }),
  };
}

type LossOptions = { seqLen?: number; batchSize?: number; maxBatches?: number };

/** Mean next-token loss over evaluation windows of `tokens` with the given hooks active. */
export function meanLoss(
  model: GPT,
  tokens: ArrayLike<number>,
  hooks: readonly HookSpec[],
  options: LossOptions = {},
): { loss: number; tokens: number } {
  const { seqLen = model.config.nCtx, batchSize = 8, maxBatches = 4 } = options;
  let sum = 0;
  let n = 0;
  noGrad(() =>
    model.hooks.scoped(hooks, () => {
      for (const batch of evalBatches(tokens, batchSize, seqLen, maxBatches)) {
        const { loss } = model.forward(batch.inputs, {
          B: batch.batchSize,
          T: batch.seqLen,
          targets: batch.targets,
        });
        const count = batch.batchSize * batch.seqLen;
        sum += (loss as Tensor).item() * count;
        n += count;
      }
    }),
  );
  return { loss: sum / n, tokens: n };
}

/** Mean next-token loss with and without the hooks. */
export function lossDiff(
  model: GPT,
  tokens: ArrayLike<number>,
  hooks: readonly HookSpec[],
  options: LossOptions = {},
): { base: number; ablated: number; diff: number; tokens: number } {
  const base = meanLoss(model, tokens, [], options);
  const ablated = meanLoss(model, tokens, hooks, options);
  return {
    base: base.loss,
    ablated: ablated.loss,
    diff: ablated.loss - base.loss,
    tokens: base.tokens,
  };
}

/** The same generation (same prompt, settings and seed) with and without the hooks. */
export function generationDiff(
  model: GPT,
  tokenizer: Tokenizer,
  prompt: string,
  hooks: readonly HookSpec[],
  options: Omit<GenerateOptions, 'hooks' | 'rng' | 'onToken'>,
): { base: string; ablated: string; sameTokens: number; total: number; identical: boolean } {
  const base = generate(model, tokenizer, prompt, options);
  const ablated = generate(model, tokenizer, prompt, { ...options, hooks });
  let same = 0;
  while (same < base.ids.length && base.ids[same] === ablated.ids[same]) same++;
  return {
    base: base.text,
    ablated: ablated.text,
    sameTokens: same,
    total: Math.max(base.ids.length, ablated.ids.length),
    identical: same === base.ids.length && base.ids.length === ablated.ids.length,
  };
}

/** Rank candidate ablations by how much they raise the loss on `tokens` (largest effect first). */
export function rankAblations(
  model: GPT,
  tokens: ArrayLike<number>,
  candidates: { label: string; hooks: readonly HookSpec[] }[],
  options: {
    seqLen?: number;
    batchSize?: number;
    maxBatches?: number;
    onProgress?: (done: number) => void;
  } = {},
): { label: string; lossIncrease: number }[] {
  const base = meanLoss(model, tokens, [], options).loss;
  const results = candidates.map((c, i) => {
    const loss = meanLoss(model, tokens, c.hooks, options).loss;
    options.onProgress?.(i + 1);
    return { label: c.label, lossIncrease: loss - base };
  });
  return results.sort((a, b) => b.lossIncrease - a.lossIncrease);
}
