/**
 * Activation steering (spec §9.6, issue 803): add a direction to the
 * residual stream and see whether the model's writing follows it.
 *
 * The direction is the simplest kind: the mean activation on texts of group
 * A minus the mean on group B (e.g. lines about love minus lines about war),
 * at one site. Steering adds `scale × direction` to that site's activation.
 *
 * Every steering result needs a control: a random direction with the same
 * norm. Pushing the residual stream anywhere changes the output; only an
 * effect that the random direction doesn't produce says something about the
 * direction itself.
 */

import { distribution } from '../inference/sampling';
import { decodeSafetensors, encodeSafetensors } from '../io/safetensors';
import type { GPT } from '../model/gpt';
import type { Hook } from '../nn/hooks';
import { Tensor } from '../tensor/tensor';
import type { Tokenizer } from '../tokenizer/tokenizer';
import { Rng } from '../util/rng';
import type { HookSpec } from './ablation';
import { record, siteAxes } from './recorder';

export interface Direction {
  site: string;
  /** groupA mean − groupB mean (not normalized; `scale` multiplies this). */
  vector: Float64Array;
  norm: number;
  /** Mean norm of the site's activation on the examples, for judging how big a push is. */
  activationNorm: number;
  /** Sizes of the two groups, and how each text was summarized. */
  nA: number;
  nB: number;
  position: 'last' | 'mean';
  label?: string;
}

function checkResidualSite(site: string): void {
  const axes = siteAxes(site);
  if (axes?.join() !== 'position,d_model') {
    throw new RangeError(
      `steering needs a [position, d_model] site (residual stream, attn/mlp output), got ${site}`,
    );
  }
}

/** Mean activation of group A minus group B at `site` (each text: its last position or the mean over positions). */
export function meanDifferenceDirection(
  model: GPT,
  tokenizer: Tokenizer,
  site: string,
  groupA: string[],
  groupB: string[],
  options: { position?: 'last' | 'mean'; label?: string } = {},
): Direction {
  checkResidualSite(site);
  const { position = 'mean', label } = options;
  if (groupA.length === 0 || groupB.length === 0)
    throw new RangeError('both groups need at least one text');
  const d = model.config.dModel;
  let normSum = 0;
  let normCount = 0;
  const meanOf = (texts: string[]) => {
    const store = record(model, tokenizer, texts, {
      sites: site,
      positions: position === 'last' ? 'last' : 'all',
    });
    const mean = new Float64Array(d);
    texts.forEach((_, i) => {
      const r = store.get(site, i);
      const rows = r.positions.length;
      for (let p = 0; p < rows; p++) {
        let sq = 0;
        for (let j = 0; j < d; j++) {
          const v = r.data[p * d + j] as number;
          mean[j] = (mean[j] as number) + v / rows / texts.length;
          sq += v * v;
        }
        normSum += Math.sqrt(sq);
        normCount++;
      }
    });
    return mean;
  };
  const a = meanOf(groupA);
  const b = meanOf(groupB);
  const vector = a.map((x, j) => x - (b[j] as number));
  return {
    site,
    vector,
    norm: Math.hypot(...vector),
    activationNorm: normSum / normCount,
    nA: groupA.length,
    nB: groupB.length,
    position,
    ...(label ? { label } : {}),
  };
}

/** A random direction (Gaussian, seeded) with the same site and norm: the control for `direction`. */
export function randomDirection(direction: Direction, seed = 'random-direction'): Direction {
  const rng = new Rng(seed);
  const v = Float64Array.from(direction.vector, () => rng.normal());
  const n = Math.hypot(...v);
  return {
    ...direction,
    vector: v.map((x) => (x / n) * direction.norm),
    label: `random (${direction.label ?? direction.site})`,
  };
}

/**
 * Hook adding `scale × direction.vector` to the direction's site, at every
 * position or only from position `from` on (e.g. the end of the prompt).
 */
export function steer(
  direction: Direction,
  scale: number,
  options: { from?: number } = {},
): HookSpec {
  checkResidualSite(direction.site);
  const { from = 0 } = options;
  const hook: Hook = (act) => {
    const d = act.shape.at(-1) as number;
    if (d !== direction.vector.length)
      throw new RangeError(`direction has ${direction.vector.length} dims, site has ${d}`);
    if (scale === 0) return undefined; // nothing to add
    const [B, T] = act.shape as [number, number, number];
    const out = act.clone();
    for (let b = 0; b < B; b++) {
      for (let t = from; t < T; t++) {
        const base = (b * T + t) * d;
        for (let i = 0; i < d; i++)
          out.data[base + i] =
            (out.data[base + i] as number) + scale * (direction.vector[i] as number);
      }
    }
    return out;
  };
  return [direction.site, hook];
}

/** Mean probability (over prompts) that the next token is one of `targets`, with the hooks active. */
export function nextTokenMass(
  model: GPT,
  tokenizer: Tokenizer,
  prompts: string[],
  targets: string[],
  hooks: readonly HookSpec[] = [],
): number {
  const ids = targets.map((t) => {
    const enc = tokenizer.encode(t, { allowSpecial: false });
    if (enc.length !== 1)
      throw new RangeError(`target "${t}" is ${enc.length} tokens; use single tokens`);
    return enc[0] as number;
  });
  let total = 0;
  for (const prompt of prompts) {
    const ctx = tokenizer.encode(prompt).slice(-model.config.nCtx);
    const p = distribution(model.hooks.scoped(hooks, () => model.predictNext(ctx)));
    for (const id of new Set(ids)) total += p[id] as number;
  }
  return total / prompts.length;
}

/** Save a direction: its vector as safetensors, everything else as JSON. */
export function encodeDirection(direction: Direction): {
  'direction.json': string;
  'direction.safetensors': Uint8Array;
} {
  const { vector, ...meta } = direction;
  return {
    'direction.json': `${JSON.stringify({ version: 1, ...meta }, null, 2)}\n`,
    'direction.safetensors': encodeSafetensors({
      vector: new Tensor(Float64Array.from(vector), [vector.length]),
    }),
  };
}

export function decodeDirection(files: {
  'direction.json': string;
  'direction.safetensors': Uint8Array | ArrayBuffer;
}): Direction {
  const { version, ...meta } = JSON.parse(files['direction.json']) as Omit<Direction, 'vector'> & {
    version: number;
  };
  if (version !== 1) throw new RangeError(`direction.json: version ${version} is not supported`);
  const t = decodeSafetensors(files['direction.safetensors']).tensors.vector;
  if (!t) throw new RangeError('direction.safetensors has no "vector"');
  return { ...meta, vector: Float64Array.from(t.data) };
}
